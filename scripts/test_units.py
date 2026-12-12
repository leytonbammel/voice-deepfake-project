"""Fast, model-free unit tests for preprocessing, verification, liveness logic, decision order, and HTTP validation.

Loads zero ML weights and finishes in a few seconds.

Usage:
  python scripts/test_units.py
"""
from __future__ import annotations

import io
import logging
import sys
import threading
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.getLogger("fairseq").setLevel(logging.ERROR)
logging.getLogger("speechbrain").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import src.app as app_module  # noqa: E402
from src.auth import (  # noqa: E402
    OUTCOME_ACCEPT,
    OUTCOME_REJECT_SPEAKER,
    OUTCOME_REJECT_SPOOF,
    VoiceAuthenticator,
)
from src.liveness import ChallengeStore, score_phrase_match  # noqa: E402
from src.preprocess import AudioValidationError, TARGET_SR, validate_audio  # noqa: E402
from src.verifier import (  # noqa: E402
    MAX_ENROLL_CLIPS,
    MIN_ENROLL_CLIPS,
    UserExistsError,
    sanitize_username,
)


def make_sine_tensor(duration_sec: float, freq: float = 440.0, amp: float = 0.1, sr: int = TARGET_SR) -> torch.Tensor:
    n = int(round(duration_sec * sr))
    t = torch.arange(n, dtype=torch.float32) / sr
    return amp * torch.sin(2.0 * np.pi * freq * t)


def make_wav_bytes(duration_sec: float = 1.5, freq: float = 440.0, amp: float = 0.1, sr: int = TARGET_SR) -> bytes:
    wav = make_sine_tensor(duration_sec=duration_sec, freq=freq, amp=amp, sr=sr).numpy()
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV")
    return buf.getvalue()


def expect_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    except Exception as exc:
        raise AssertionError(f"Expected {exc_type.__name__}, got {type(exc).__name__}: {exc}") from exc
    raise AssertionError(f"Expected {exc_type.__name__}, but call succeeded")


# ------------------------- 1. sanitize_username -------------------------
def test_sanitize_username() -> None:
    assert sanitize_username("leyton") == ("leyton", "leyton")
    assert sanitize_username("  Alice   Smith-- ") == ("alice_smith", "Alice   Smith--")
    assert sanitize_username("Bob_123-Test") == ("bob_123-test", "Bob_123-Test")
    assert sanitize_username("a" * 40) == ("a" * 40, "a" * 40)

    for bad in ("", "   ", "---", "___", "_ - _", "../etc/passwd", "alice/bob", "user@host", "bob$1", "a" * 41):
        expect_raises(ValueError, sanitize_username, bad)
    print("[PASS] sanitize_username: valid inputs, slug normalization, and invalid inputs")


# ------------------------- 2. score_phrase_match -------------------------
def test_score_phrase_match() -> None:
    phrase = "anchor bamboo canyon desert falcon"

    exact = score_phrase_match(phrase, phrase)
    assert exact["passed"] is True
    assert exact["word_recall"] == 1.0
    assert exact["wer"] == 0.0

    punct_case = score_phrase_match(phrase, "Anchor, BAMBOO! Canyon... desert? FALCON.")
    assert punct_case["passed"] is True
    assert punct_case["word_recall"] == 1.0
    assert punct_case["wer"] == 0.0

    # Partial match meeting default recall >= 0.75 and WER <= 0.60 (4 of 5 words)
    partial_ok = score_phrase_match(phrase, "anchor bamboo canyon desert")
    assert partial_ok["passed"] is True
    assert partial_ok["word_recall"] == 0.8
    assert partial_ok["wer"] == 0.2

    # Partial match failing recall (3 of 5 words = 0.60 < 0.75)
    partial_fail = score_phrase_match(phrase, "anchor bamboo canyon")
    assert partial_fail["passed"] is False
    assert partial_fail["word_recall"] == 0.6

    # Word stuffing: all 5 words present in order, but 4 extra words -> WER = 0.80 > 0.60
    stuffed = score_phrase_match(phrase, "extra1 anchor extra2 bamboo extra3 canyon extra4 desert falcon")
    assert stuffed["word_recall"] == 1.0
    assert stuffed["wer"] == 0.8
    assert stuffed["passed"] is False

    # Reordered words: reversed sequence has LCS = 1 -> recall = 0.20 < 0.75
    reordered = score_phrase_match(phrase, "falcon desert canyon bamboo anchor")
    assert reordered["word_recall"] == 0.2
    assert reordered["passed"] is False

    # Empty transcript
    empty = score_phrase_match(phrase, "   ")
    assert empty["word_recall"] == 0.0
    assert empty["wer"] == 1.0
    assert empty["passed"] is False

    # Exact inclusive boundaries: recall == 0.75 and wer == 0.50 (at threshold=0.75, max_wer=0.50)
    boundary = score_phrase_match("alpha bravo charlie delta", "alpha bravo charlie echo foxtrot", threshold=0.75, max_wer=0.50)
    assert boundary["word_recall"] == 0.75
    assert boundary["wer"] == 0.50
    assert boundary["passed"] is True

    expect_raises(ValueError, score_phrase_match, "   ", "hello")
    print("[PASS] score_phrase_match: exact, punct/case, partial, stuffing, reordered, empty, boundary")


# ------------------------- 3. ChallengeStore -------------------------
def test_challenge_store() -> None:
    store = ChallengeStore(ttl_sec=60)
    ch = store.create(num_words=5)
    assert len(ch["phrase"].split()) == 5
    assert ch["expires_in_sec"] == 60

    # Consume once succeeds
    consumed = store.consume(ch["challenge_id"])
    assert consumed == ch["phrase"]

    # Reuse rejected
    err = expect_raises(ValueError, store.consume, ch["challenge_id"])
    assert "already used" in str(err).lower()

    # Unknown and missing IDs rejected
    expect_raises(ValueError, store.consume, "does-not-exist-id")
    expect_raises(ValueError, store.consume, None)
    expect_raises(ValueError, store.consume, "")

    # Short TTL expiry rejected
    short_store = ChallengeStore(ttl_sec=1)
    short_ch = short_store.create(num_words=5)
    assert short_store.peek(short_ch["challenge_id"]) == short_ch["phrase"]
    time.sleep(1.05)
    err_exp = expect_raises(ValueError, short_store.consume, short_ch["challenge_id"])
    assert "expired" in str(err_exp).lower()
    print("[PASS] ChallengeStore: create/consume, reuse rejected, short-TTL expiry, unknown ID")


# ------------------------- 4. validate_audio -------------------------
def test_validate_audio() -> None:
    # Empty & wrong rank
    expect_raises(AudioValidationError, validate_audio, torch.zeros(0))
    expect_raises(AudioValidationError, validate_audio, torch.zeros(2, TARGET_SR))

    # NaN and Inf
    nan_wav = make_sine_tensor(1.5)
    nan_wav[100] = float("nan")
    expect_raises(AudioValidationError, validate_audio, nan_wav)

    inf_wav = make_sine_tensor(1.5)
    inf_wav[200] = float("inf")
    expect_raises(AudioValidationError, validate_audio, inf_wav)

    # Silent
    expect_raises(AudioValidationError, validate_audio, torch.zeros(TARGET_SR * 2))
    expect_raises(AudioValidationError, validate_audio, torch.full((TARGET_SR * 2,), 1e-6))

    # Too short voiced speech (0.3s tone inside 2.0s clip -> trimmed voiced < 0.8s)
    short_voiced = torch.cat([torch.zeros(TARGET_SR), make_sine_tensor(0.3), torch.zeros(TARGET_SR)])
    expect_raises(AudioValidationError, validate_audio, short_voiced)

    # Too long raw duration (> 30s)
    too_long = make_sine_tensor(31.0)
    err_long = expect_raises(AudioValidationError, validate_audio, too_long)
    assert "too long" in str(err_long).lower()

    # Valid synthetic waveform with leading/trailing silence
    valid_wav = torch.cat([torch.zeros(TARGET_SR // 2), make_sine_tensor(1.8), torch.zeros(TARGET_SR // 2)])
    info = validate_audio(valid_wav)
    assert info["raw_duration_sec"] == 2.8
    assert info["voiced_duration_sec"] >= 0.8
    assert info["trimmed"].ndim == 1 and info["preprocessed"].ndim == 1
    assert torch.isfinite(info["preprocessed"]).all()
    print("[PASS] validate_audio: empty, NaN/Inf, silent, too short, too long (>30s), valid synthetic tensor")


# ------------------------- 5. VoiceAuthenticator decision ordering -------------------------
class _StubVerifier:
    def __init__(self, threshold: float = 0.40, score: float = 0.80, users: set[str] | None = None) -> None:
        self.threshold = threshold
        self.score = score
        self.users = set(users or {"alice"})

    def user_exists(self, username: str) -> bool:
        try:
            slug, _ = sanitize_username(username)
        except ValueError:
            return False
        return slug in self.users

    def verify(self, username: str, wav: torch.Tensor, threshold: float | None = None) -> dict:
        slug, display = sanitize_username(username)
        if slug not in self.users:
            raise KeyError(f"User '{username}' is not enrolled.")
        thr = self.threshold if threshold is None else float(threshold)
        return {
            "username": slug,
            "display_name": display,
            "score": round(self.score, 4),
            "threshold": thr,
            "passed": self.score >= thr,
            "num_enrolled_clips": 3,
            "model_id": "stub/ecapa",
        }

    def list_users(self) -> list[dict]:
        return [{"username": u, "display_name": u, "num_clips": 3, "consistency_mean": 0.8} for u in sorted(self.users)]

    def delete_user(self, username: str) -> bool:
        slug, _ = sanitize_username(username)
        if slug not in self.users:
            return False
        self.users.remove(slug)
        return True


class _StubLiveness:
    def __init__(self, transcript: str = "anchor bamboo canyon desert falcon", threshold: float = 0.75, max_wer: float = 0.60) -> None:
        self.model_id = "stub/whisper-tiny.en"
        self.threshold = threshold
        self.max_wer = max_wer
        self.transcript = transcript

    def transcribe(self, wav: torch.Tensor) -> str:
        return self.transcript

    def verify_phrase(self, wav: torch.Tensor, expected_phrase: str, threshold: float | None = None) -> dict:
        thr = self.threshold if threshold is None else float(threshold)
        scored = score_phrase_match(expected_phrase, self.transcript, threshold=thr, max_wer=self.max_wer)
        return {"enabled": True, "bypassed": False, "model_id": self.model_id, **scored}


def build_stub_authenticator(
    prob_real: float = 0.99,
    speaker_score: float = 0.80,
    transcript: str = "anchor bamboo canyon desert falcon",
    det_thr: float = 0.8128,
    ver_thr: float = 0.40,
    live_thr: float = 0.75,
    live_max_wer: float = 0.60,
) -> VoiceAuthenticator:
    auth = object.__new__(VoiceAuthenticator)
    auth.device = "cpu"
    auth.detection_threshold = det_thr
    auth._infer_lock = threading.Lock()
    auth.verifier = _StubVerifier(threshold=ver_thr, score=speaker_score, users={"alice"})
    auth.liveness = _StubLiveness(transcript=transcript, threshold=live_thr, max_wer=live_max_wer)
    auth.challenges = ChallengeStore(ttl_sec=60)
    auth._score_detection = lambda wav: {"real": prob_real, "fake": round(1.0 - prob_real, 6)}
    return auth


def test_decision_ordering_and_boundaries() -> None:
    wav_bytes = make_wav_bytes(1.5)
    phrase = "anchor bamboo canyon desert falcon"

    # Spoof beats everything (even when liveness and speaker both pass)
    auth = build_stub_authenticator(prob_real=0.20, speaker_score=0.92, transcript=phrase)
    res = auth.authenticate("alice", wav_bytes, expected_phrase=phrase, enforce_liveness=True)
    assert res["outcome"] == OUTCOME_REJECT_SPOOF and res["accepted"] is False
    assert "antideepfake" in res["reason"].lower()

    # Spoof beats everything (even when liveness and speaker also fail)
    auth = build_stub_authenticator(prob_real=0.10, speaker_score=0.05, transcript="wrong words")
    res = auth.authenticate("alice", wav_bytes, expected_phrase=phrase, enforce_liveness=True)
    assert res["outcome"] == OUTCOME_REJECT_SPOOF and res["accepted"] is False
    assert "antideepfake" in res["reason"].lower()

    # Liveness failure -> Reject (suspected fake or spoof), even if speaker passes or fails
    for spk_score in (0.85, 0.10):
        auth = build_stub_authenticator(prob_real=0.95, speaker_score=spk_score, transcript="completely different")
        res = auth.authenticate("alice", wav_bytes, expected_phrase=phrase, enforce_liveness=True)
        assert res["outcome"] == OUTCOME_REJECT_SPOOF and res["accepted"] is False
        assert "liveness" in res["reason"].lower()

    # Speaker failure -> Reject (wrong person)
    auth = build_stub_authenticator(prob_real=0.95, speaker_score=0.25, transcript=phrase)
    res = auth.authenticate("alice", wav_bytes, expected_phrase=phrase, enforce_liveness=True)
    assert res["outcome"] == OUTCOME_REJECT_SPEAKER and res["accepted"] is False
    assert "cosine" in res["reason"].lower()

    # All pass -> Accept
    auth = build_stub_authenticator(prob_real=0.95, speaker_score=0.72, transcript=phrase)
    res = auth.authenticate("alice", wav_bytes, expected_phrase=phrase, enforce_liveness=True)
    assert res["outcome"] == OUTCOME_ACCEPT and res["accepted"] is True

    # Inclusive threshold boundaries (>= for detection, speaker, recall; <= for WER)
    # 4-word phrase with 3 matches + 2 substitutions/insertions -> recall=0.75, wer=0.50
    auth = build_stub_authenticator(
        prob_real=0.8128,
        speaker_score=0.40,
        transcript="alpha bravo charlie echo foxtrot",
        det_thr=0.8128,
        ver_thr=0.40,
        live_thr=0.75,
        live_max_wer=0.50,
    )
    res = auth.authenticate("alice", wav_bytes, expected_phrase="alpha bravo charlie delta", enforce_liveness=True)
    assert res["detection"]["passed"] is True
    assert res["liveness"]["passed"] is True
    assert res["verification"]["passed"] is True
    assert res["outcome"] == OUTCOME_ACCEPT and res["accepted"] is True

    # Just below detection threshold rejects as spoof
    auth_low_det = build_stub_authenticator(prob_real=0.8127, speaker_score=0.40, transcript=phrase)
    res_low_det = auth_low_det.authenticate("alice", wav_bytes, expected_phrase=phrase, enforce_liveness=True)
    assert res_low_det["outcome"] == OUTCOME_REJECT_SPOOF

    # Just below speaker threshold rejects as wrong person
    auth_low_spk = build_stub_authenticator(prob_real=0.8128, speaker_score=0.3999, transcript=phrase)
    res_low_spk = auth_low_spk.authenticate("alice", wav_bytes, expected_phrase=phrase, enforce_liveness=True)
    assert res_low_spk["outcome"] == OUTCOME_REJECT_SPEAKER

    print("[PASS] VoiceAuthenticator.authenticate: decision ordering and inclusive threshold boundaries")


# ------------------------- 6. HTTP layer gate & validation status codes -------------------------
class _HttpStubAuthenticator:
    def __init__(self) -> None:
        self.device = "cpu"
        self.detection_threshold = 0.8128
        self.verifier = _StubVerifier(threshold=0.40, score=0.82, users={"alice"})
        self.liveness = _StubLiveness()
        self.challenges = ChallengeStore(ttl_sec=60)
        self.explode_on_list = False

    def info(self) -> dict:
        return {
            "status": "ok",
            "device": self.device,
            "models": {"verification": "stub/ecapa", "detection": "stub/det", "liveness": self.liveness.model_id},
            "thresholds": {
                "verification_cosine": self.verifier.threshold,
                "detection_prob_real": self.detection_threshold,
                "liveness_word_recall": self.liveness.threshold,
                "liveness_max_wer": self.liveness.max_wer,
            },
        }

    def enroll_user(
        self,
        username: str,
        audio_sources: list[bytes],
        min_clips: int = MIN_ENROLL_CLIPS,
        max_clips: int = MAX_ENROLL_CLIPS,
        overwrite: bool = False,
    ) -> dict:
        slug, display = sanitize_username(username)
        if len(audio_sources) < min_clips or len(audio_sources) > max_clips:
            raise ValueError(f"Need between {min_clips} and {max_clips} clips.")
        if not overwrite and slug in self.verifier.users:
            raise UserExistsError(f"User '{display}' is already enrolled.")
        clips = []
        from src.preprocess import load_audio
        for idx, raw in enumerate(audio_sources, 1):
            info = validate_audio(load_audio(raw))
            clips.append({
                "index": idx,
                "raw_duration_sec": info["raw_duration_sec"],
                "voiced_duration_sec": info["voiced_duration_sec"],
                "prob_real": 0.99,
                "prob_fake": 0.01,
            })
        self.verifier.users.add(slug)
        return {
            "username": slug,
            "display_name": display,
            "num_clips": len(clips),
            "consistency_mean": 0.85,
            "consistency_min": 0.80,
            "clips": clips,
        }

    def authenticate(
        self,
        username: str,
        audio_source: bytes,
        expected_phrase: str | None = None,
        enforce_liveness: bool = True,
    ) -> dict:
        from src.preprocess import load_audio

        sanitize_username(username)
        if not self.verifier.user_exists(username):
            raise KeyError(f"User '{username}' is not enrolled.")
        info = validate_audio(load_audio(audio_source))
        return {
            "outcome": OUTCOME_ACCEPT,
            "accepted": True,
            "reason": "stub ok",
            "latency_ms": 1.0,
            "audio": {"raw_duration_sec": info["raw_duration_sec"], "voiced_duration_sec": info["voiced_duration_sec"]},
            "verification": self.verifier.verify(username, info["preprocessed"]),
            "detection": {"passed": True, "prob_real": 0.99, "prob_fake": 0.01, "threshold": 0.8128, "label": "BONA FIDE"},
            "liveness": {"passed": True, "bypassed": not enforce_liveness, "expected_phrase": expected_phrase, "transcript": "ok", "word_recall": 1.0, "wer": 0.0, "threshold": 0.75, "max_wer": 0.60},
        }


class _ExplodingVerifier(_StubVerifier):
    def list_users(self) -> list[dict]:
        raise RuntimeError("boom disk read failed\nTraceback (most recent call last): fake")


def test_http_layer() -> None:
    wav_bytes = make_wav_bytes(1.5)
    stub_auth = _HttpStubAuthenticator()
    prev_auth = getattr(app_module.app.state, "auth", None)
    prev_bypass = getattr(app_module.app.state, "allow_liveness_bypass", False)

    app_module.app.state.auth = stub_auth
    app_module.app.state.allow_liveness_bypass = False

    try:
        with TestClient(app_module.app) as client:
            # Health reports liveness_bypass_allowed=False when off, True when on
            r = client.get("/api/health")
            assert r.status_code == 200 and r.json()["liveness_bypass_allowed"] is False

            # 403 when bypass is off and client sends enforce_liveness=false
            r = client.post(
                "/api/login",
                data={"username": "alice", "enforce_liveness": "false"},
                files={"file": ("clip.wav", wav_bytes, "audio/wav")},
            )
            assert r.status_code == 403, f"Expected 403, got {r.status_code}: {r.text}"
            assert "detail" in r.json() and r.json()["detail"]

            # 200 when server enables bypass
            app_module.app.state.allow_liveness_bypass = True
            assert client.get("/api/health").json()["liveness_bypass_allowed"] is True
            r = client.post(
                "/api/login",
                data={"username": "alice", "enforce_liveness": "false"},
                files={"file": ("clip.wav", wav_bytes, "audio/wav")},
            )
            assert r.status_code == 200, f"Expected 200 with bypass enabled, got {r.status_code}: {r.text}"
            app_module.app.state.allow_liveness_bypass = False

            # 409 when re-enrolling existing user without overwrite=true
            r = client.post(
                "/api/enroll",
                data={"username": "alice"},
                files=[
                    ("files", ("c1.wav", wav_bytes, "audio/wav")),
                    ("files", ("c2.wav", wav_bytes, "audio/wav")),
                ],
            )
            assert r.status_code == 409, f"Expected 409, got {r.status_code}: {r.text}"

            # 200 when re-enrolling existing user WITH overwrite=true
            r = client.post(
                "/api/enroll",
                data={"username": "alice", "overwrite": "true"},
                files=[
                    ("files", ("c1.wav", wav_bytes, "audio/wav")),
                    ("files", ("c2.wav", wav_bytes, "audio/wav")),
                ],
            )
            assert r.status_code == 200, f"Expected 200 with overwrite=true, got {r.status_code}: {r.text}"

            # 400 on enrollment clip count outside [2, 5]: 0, 1, and 6 clips
            r0 = client.post("/api/enroll", data={"username": "bob"})
            assert r0.status_code == 400, f"Expected 400 for 0 clips, got {r0.status_code}: {r0.text}"

            r1 = client.post(
                "/api/enroll",
                data={"username": "bob"},
                files=[("files", ("c1.wav", wav_bytes, "audio/wav"))],
            )
            assert r1.status_code == 400, f"Expected 400 for 1 clip, got {r1.status_code}: {r1.text}"

            r6 = client.post(
                "/api/enroll",
                data={"username": "bob"},
                files=[("files", (f"c{i}.wav", wav_bytes, "audio/wav")) for i in range(6)],
            )
            assert r6.status_code == 400, f"Expected 400 for 6 clips, got {r6.status_code}: {r6.text}"

            # 200 for 5 clips (upper bound inclusive)
            r5 = client.post(
                "/api/enroll",
                data={"username": "bob"},
                files=[("files", (f"c{i}.wav", wav_bytes, "audio/wav")) for i in range(5)],
            )
            assert r5.status_code == 200, f"Expected 200 for 5 clips, got {r5.status_code}: {r5.text}"

            # 413 on upload exceeding 10 MiB cap (login and enroll)
            oversized = b"\x00" * (app_module.MAX_UPLOAD_BYTES + 1)
            ch = client.get("/api/challenge").json()
            r413_login = client.post(
                "/api/login",
                data={"username": "alice", "challenge_id": ch["challenge_id"], "enforce_liveness": "true"},
                files={"file": ("huge.wav", oversized, "audio/wav")},
            )
            assert r413_login.status_code == 413, f"Expected 413 on login, got {r413_login.status_code}"
            # Verify challenge was NOT burned by the rejected 413 upload
            assert stub_auth.challenges.peek(ch["challenge_id"]) == ch["phrase"]

            r413_enroll = client.post(
                "/api/enroll",
                data={"username": "charlie"},
                files=[
                    ("files", ("c1.wav", wav_bytes, "audio/wav")),
                    ("files", ("huge.wav", oversized, "audio/wav")),
                ],
            )
            assert r413_enroll.status_code == 413, f"Expected 413 on enroll, got {r413_enroll.status_code}"

            # 400 (not 404) on invalid username for login, delete, and enroll
            r_inv_enroll = client.post(
                "/api/enroll",
                data={"username": "bad/user!"},
                files=[
                    ("files", ("c1.wav", wav_bytes, "audio/wav")),
                    ("files", ("c2.wav", wav_bytes, "audio/wav")),
                ],
            )
            assert r_inv_enroll.status_code == 400, f"Expected 400 on invalid enroll username, got {r_inv_enroll.status_code}"

            r_inv_login = client.post(
                "/api/login",
                data={"username": "../bad!user", "challenge_id": ch["challenge_id"], "enforce_liveness": "true"},
                files={"file": ("clip.wav", wav_bytes, "audio/wav")},
            )
            assert r_inv_login.status_code == 400, f"Expected 400 on invalid login username, got {r_inv_login.status_code}"

            r_inv_del = client.delete("/api/users/bad!name")
            assert r_inv_del.status_code == 400, f"Expected 400 on invalid delete username, got {r_inv_del.status_code}"

            r_inv_del2 = client.delete("/api/users/___")
            assert r_inv_del2.status_code == 400, f"Expected 400 on underscore-only delete username, got {r_inv_del2.status_code}"

            # 404 on valid but unenrolled username for login and delete
            r_miss_login = client.post(
                "/api/login",
                data={"username": "not_enrolled_user", "challenge_id": ch["challenge_id"], "enforce_liveness": "true"},
                files={"file": ("clip.wav", wav_bytes, "audio/wav")},
            )
            assert r_miss_login.status_code == 404, f"Expected 404 on missing user login, got {r_miss_login.status_code}"
            assert client.delete("/api/users/not_enrolled_user").status_code == 404

            # 400 when raw audio duration exceeds 30s
            long_wav = make_wav_bytes(31.0)
            r_long = client.post(
                "/api/login",
                data={"username": "alice", "challenge_id": ch["challenge_id"], "enforce_liveness": "true"},
                files={"file": ("long.wav", long_wav, "audio/wav")},
            )
            assert r_long.status_code == 400, f"Expected 400 for >30s audio, got {r_long.status_code}: {r_long.text}"
            assert "too long" in r_long.json()["detail"].lower()

        # 500 global exception handler: JSON detail without stack trace, traceback logged on server
        stub_auth.verifier = _ExplodingVerifier()
        captured_records: list[logging.LogRecord] = []

        class _ListHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                captured_records.append(record)

        handler = _ListHandler()
        app_logger = logging.getLogger("voice_auth")
        prev_propagate = app_logger.propagate
        app_logger.addHandler(handler)
        app_logger.propagate = False
        try:
            with TestClient(app_module.app, raise_server_exceptions=False) as client_500:
                r500 = client_500.get("/api/users")
                assert r500.status_code == 500, f"Expected 500, got {r500.status_code}: {r500.text}"
                body = r500.json()
                assert body["detail"] == "Internal error: boom disk read failed", body
                assert "Traceback" not in r500.text
                assert any(rec.exc_info is not None for rec in captured_records), "Expected server to log traceback"
        finally:
            app_logger.removeHandler(handler)
            app_logger.propagate = prev_propagate

    finally:
        app_module.app.state.auth = prev_auth
        app_module.app.state.allow_liveness_bypass = prev_bypass

    print("[PASS] HTTP layer: 403 bypass gate, 409 overwrite, 413 size cap, 400 validation, 404 missing user, 500 handler")


def main() -> None:
    t0 = time.perf_counter()
    test_sanitize_username()
    test_score_phrase_match()
    test_challenge_store()
    test_validate_audio()
    test_decision_ordering_and_boundaries()
    test_http_layer()
    dt = time.perf_counter() - t0
    print(f"\nAll unit tests PASSED in {dt:.2f}s (no ML models loaded).")


if __name__ == "__main__":
    main()
