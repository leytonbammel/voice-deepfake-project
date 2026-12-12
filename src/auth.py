"""Unified voice authentication pipeline combining verification, deepfake detection, and liveness.

All three checks operate on the exact same login waveform and return full numeric scores
along with one of three required outcomes:
  - Accept
  - Reject (wrong person)
  - Reject (suspected fake or spoof)
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from src.detector import MODEL_ID as DETECTOR_MODEL_ID
from src.detector import load_detector, score_waveform
from src.liveness import ChallengeStore, LivenessChecker, score_phrase_match
from src.preprocess import AudioSource, AudioValidationError, load_audio, validate_audio
from src.verifier import (
    MAX_ENROLL_CLIPS,
    MIN_ENROLL_CLIPS,
    MODEL_ID as VERIFIER_MODEL_ID,
    SpeakerVerifier,
    UserExistsError,
    sanitize_username,
)

OUTCOME_ACCEPT = "Accept"
OUTCOME_REJECT_SPEAKER = "Reject (wrong person)"
OUTCOME_REJECT_SPOOF = "Reject (suspected fake or spoof)"

# AntiDeepfake model card In-the-Wild EER threshold (P(real) >= 0.8128)
DEFAULT_DETECTION_THRESHOLD = float(os.getenv("VOICE_AUTH_DETECT_THRESHOLD", "0.8128"))


class VoiceAuthenticator:
    """Thread-safe orchestrator for enrollment and three-stage voice authentication."""

    def __init__(
        self,
        device: str = "cpu",
        detection_threshold: float = DEFAULT_DETECTION_THRESHOLD,
        enrollments_dir: Path | None = None,
    ) -> None:
        self.device = device
        self.detection_threshold = float(detection_threshold)
        self._infer_lock = threading.Lock()

        verifier_kwargs = {"device": device}
        if enrollments_dir is not None:
            verifier_kwargs["enrollments_dir"] = enrollments_dir
        self.verifier = SpeakerVerifier(**verifier_kwargs)
        self.detector = load_detector(device=device)
        self.liveness = LivenessChecker(device=device)
        self.challenges = ChallengeStore()

    def info(self) -> dict:
        return {
            "status": "ok",
            "device": self.device,
            "models": {
                "verification": VERIFIER_MODEL_ID,
                "detection": DETECTOR_MODEL_ID,
                "liveness": self.liveness.model_id,
            },
            "thresholds": {
                "verification_cosine": self.verifier.threshold,
                "detection_prob_real": self.detection_threshold,
                "liveness_word_recall": self.liveness.threshold,
                "liveness_max_wer": self.liveness.max_wer,
            },
        }

    def _score_detection(self, wav) -> dict:
        """Score a preprocessed 1-D waveform with the deepfake detector (seam for unit tests)."""
        return score_waveform(self.detector, wav)

    def enroll_user(
        self,
        username: str,
        audio_sources: list[AudioSource],
        min_clips: int = MIN_ENROLL_CLIPS,
        max_clips: int = MAX_ENROLL_CLIPS,
        overwrite: bool = False,
    ) -> dict:
        """Validate, screen for deepfakes, and enroll a user's averaged speaker template."""
        _, display = sanitize_username(username)
        if len(audio_sources) < min_clips or len(audio_sources) > max_clips:
            raise ValueError(
                f"Enrollment requires between {min_clips} and {max_clips} voice clips (got {len(audio_sources)})."
            )
        if not overwrite and self.verifier.user_exists(username):
            raise UserExistsError(
                f"User '{display}' is already enrolled. Confirm overwrite to replace the existing voice template."
            )

        processed_wavs = []
        clip_reports = []
        for idx, src in enumerate(audio_sources, 1):
            try:
                raw_wav = load_audio(src)
                info = validate_audio(raw_wav)
            except AudioValidationError as exc:
                raise AudioValidationError(f"Clip {idx}: {exc}") from exc

            with self._infer_lock:
                probs = self._score_detection(info["trimmed"])

            if probs["real"] < self.detection_threshold:
                raise AudioValidationError(
                    f"Clip {idx} was rejected as suspected synthetic/spoof audio "
                    f"(P(real) = {probs['real']:.4f} < {self.detection_threshold:.4f})."
                )

            processed_wavs.append(info["preprocessed"])
            clip_reports.append(
                {
                    "index": idx,
                    "raw_duration_sec": info["raw_duration_sec"],
                    "voiced_duration_sec": info["voiced_duration_sec"],
                    "prob_real": round(probs["real"], 4),
                    "prob_fake": round(probs["fake"], 4),
                }
            )

        with self._infer_lock:
            summary = self.verifier.enroll(
                username,
                processed_wavs,
                min_clips=min_clips,
                max_clips=max_clips,
                overwrite=overwrite,
            )
        summary["clips"] = clip_reports
        return summary

    def authenticate(
        self,
        username: str,
        audio_source: AudioSource,
        expected_phrase: str | None = None,
        enforce_liveness: bool = True,
    ) -> dict:
        """Run deepfake detection, liveness phrase check, and speaker verification on one clip."""
        t0 = time.perf_counter()

        sanitize_username(username)
        if not self.verifier.user_exists(username):
            raise KeyError(f"User '{username}' is not enrolled.")
        if enforce_liveness and not expected_phrase:
            raise ValueError("A liveness challenge phrase is required when liveness enforcement is enabled.")

        raw_wav = load_audio(audio_source)
        audio_info = validate_audio(raw_wav)
        trimmed_wav = audio_info["trimmed"]
        proc_wav = audio_info["preprocessed"]

        with self._infer_lock:
            det_probs = self._score_detection(trimmed_wav)
            if enforce_liveness:
                live_res = self.liveness.verify_phrase(trimmed_wav, expected_phrase)
            else:
                transcript = self.liveness.transcribe(trimmed_wav)
                if expected_phrase:
                    scored = score_phrase_match(
                        expected_phrase,
                        transcript,
                        threshold=self.liveness.threshold,
                        max_wer=self.liveness.max_wer,
                    )
                    live_res = {
                        "enabled": False,
                        "bypassed": True,
                        "model_id": self.liveness.model_id,
                        **scored,
                        "passed": True,
                    }
                else:
                    live_res = {
                        "enabled": False,
                        "bypassed": True,
                        "model_id": self.liveness.model_id,
                        "expected_phrase": None,
                        "transcript": transcript,
                        "word_recall": None,
                        "wer": None,
                        "threshold": self.liveness.threshold,
                        "max_wer": self.liveness.max_wer,
                        "passed": True,
                    }
            ver_res = self.verifier.verify(username, proc_wav)

        prob_real = det_probs["real"]
        prob_fake = det_probs["fake"]
        det_passed = prob_real >= self.detection_threshold
        det_res = {
            "model_id": DETECTOR_MODEL_ID,
            "prob_real": round(prob_real, 4),
            "prob_fake": round(prob_fake, 4),
            "threshold": self.detection_threshold,
            "passed": det_passed,
            "label": "BONA FIDE" if det_passed else "SPOOF",
        }

        # Decision priority: spoof/liveness first, then speaker identity.
        if not det_passed:
            outcome = OUTCOME_REJECT_SPOOF
            accepted = False
            reason = (
                f"AntiDeepfake flagged the audio as synthetic/spoofed "
                f"(P(real) = {prob_real:.4f} < {self.detection_threshold:.4f})."
            )
        elif enforce_liveness and not live_res["passed"]:
            outcome = OUTCOME_REJECT_SPOOF
            accepted = False
            reason = (
                f"Liveness challenge failed — spoken phrase matched "
                f"{live_res['word_recall'] * 100:.0f}% (WER {live_res['wer'] * 100:.0f}%), "
                "indicating a possible replay attack."
            )
        elif not ver_res["passed"]:
            outcome = OUTCOME_REJECT_SPEAKER
            accepted = False
            reason = (
                f"Speaker cosine similarity fell below threshold "
                f"({ver_res['score']:.4f} < {ver_res['threshold']:.4f})."
            )
        else:
            outcome = OUTCOME_ACCEPT
            accepted = True
            if enforce_liveness:
                reason = "Live speech verified: authenticity, random-phrase liveness, and speaker identity all passed."
            else:
                reason = "Authenticity and speaker identity passed (liveness check bypassed for file test)."

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "outcome": outcome,
            "accepted": accepted,
            "reason": reason,
            "latency_ms": latency_ms,
            "audio": {
                "raw_duration_sec": audio_info["raw_duration_sec"],
                "voiced_duration_sec": audio_info["voiced_duration_sec"],
            },
            "verification": ver_res,
            "detection": det_res,
            "liveness": live_res,
        }
