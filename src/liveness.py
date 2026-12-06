"""Random-phrase liveness challenge and faster-whisper speech-to-text verification.

Designed to prevent replay attacks of pre-recorded audio: at login, the user must
speak a freshly generated, single-use random phrase. Whisper transcribes the same
waveform sent to verification and deepfake detection, and ordered word recall + WER
determine whether the spoken words match the challenge.
"""
from __future__ import annotations

import os
import re
import secrets
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WHISPER_DIR = ROOT / "pretrained_models" / "whisper"
DEFAULT_WHISPER_MODEL = os.getenv("VOICE_AUTH_WHISPER_MODEL", "tiny.en")
DEFAULT_WORD_MATCH_THRESHOLD = float(os.getenv("VOICE_AUTH_LIVENESS_THRESHOLD", "0.75"))
DEFAULT_MAX_WER = float(os.getenv("VOICE_AUTH_LIVENESS_MAX_WER", "0.60"))
DEFAULT_CHALLENGE_TTL_SEC = 180

# Common, concrete, phonetically distinct English words (avoiding homophones).
CHALLENGE_WORDS: tuple[str, ...] = (
    "anchor", "apple", "apron", "arrow", "autumn",
    "bamboo", "banana", "barrel", "basket", "beacon",
    "blanket", "blossom", "boulder", "bridge", "bucket",
    "butter", "cabin", "cactus", "camera", "candle",
    "canyon", "carpet", "castle", "cedar", "cherry",
    "clover", "cobalt", "coffee", "compass", "copper",
    "cotton", "crystal", "curtain", "desert", "diamond",
    "dolphin", "dragon", "emerald", "engine", "falcon",
    "feather", "fiddle", "forest", "fountain", "garden",
    "garnet", "ginger", "glacier", "granite", "hammer",
    "harbor", "harvest", "helmet", "horizon", "island",
    "jacket", "jasper", "jungle", "kettle", "kingdom",
    "ladder", "lantern", "laurel", "lemon", "leopard",
    "locket", "magnet", "mango", "marble", "meadow",
    "melon", "mirror", "mitten", "mountain", "mustard",
    "napkin", "nectar", "needle", "nutmeg", "ocean",
    "olive", "orange", "orchard", "otter", "paddle",
    "palace", "panda", "paper", "pebble", "pepper",
    "pillow", "planet", "pocket", "pretzel", "pumpkin",
    "puzzle", "quartz", "rabbit", "rainbow", "ribbon",
    "river", "rocket", "saddle", "saffron", "salmon",
    "sandal", "shadow", "silver", "sparrow", "spindle",
    "summit", "sunset", "temple", "thimble", "thunder",
    "ticket", "tiger", "timber", "topaz", "tunnel",
    "turtle", "umbrella", "valley", "velvet", "village",
    "violin", "walnut", "window", "winter", "yellow",
    "zebra",
)

_RNG = secrets.SystemRandom()
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")


def normalize_tokens(text: str) -> list[str]:
    cleaned = _NON_ALNUM_RE.sub(" ", text.lower())
    return [tok for tok in cleaned.split() if tok]


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            curr[j] = prev[j - 1] + 1 if x == y else max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


def _word_edit_distance(ref: list[str], hyp: list[str]) -> int:
    dp = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev = dp[0]
        dp[0] = i
        for j, h in enumerate(hyp, 1):
            temp = dp[j]
            cost = 0 if r == h else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[-1]


def score_phrase_match(
    expected_phrase: str,
    transcript: str,
    threshold: float = DEFAULT_WORD_MATCH_THRESHOLD,
    max_wer: float = DEFAULT_MAX_WER,
) -> dict:
    """Compare expected challenge words against Whisper transcript."""
    expected_tokens = normalize_tokens(expected_phrase)
    spoken_tokens = normalize_tokens(transcript)

    if not expected_tokens:
        raise ValueError("Expected challenge phrase cannot be empty.")

    matched = _lcs_length(expected_tokens, spoken_tokens)
    word_recall = matched / len(expected_tokens)
    wer = _word_edit_distance(expected_tokens, spoken_tokens) / len(expected_tokens)
    passed = (word_recall >= threshold) and (wer <= max_wer)

    return {
        "expected_phrase": expected_phrase,
        "transcript": transcript.strip(),
        "expected_words": expected_tokens,
        "spoken_words": spoken_tokens,
        "matched_words": matched,
        "word_recall": round(word_recall, 4),
        "wer": round(wer, 4),
        "threshold": float(threshold),
        "max_wer": float(max_wer),
        "passed": passed,
    }


class ChallengeStore:
    """Thread-safe in-memory store for short-lived, single-use liveness phrases."""

    def __init__(self, ttl_sec: int = DEFAULT_CHALLENGE_TTL_SEC) -> None:
        self.ttl_sec = int(ttl_sec)
        self._lock = threading.Lock()
        self._items: dict[str, dict] = {}

    def _prune_locked(self, now: float) -> None:
        expired = [cid for cid, entry in self._items.items() if entry["expires_at"] <= now]
        for cid in expired:
            del self._items[cid]

    def create(self, num_words: int = 5) -> dict:
        if num_words < 3 or num_words > 10:
            raise ValueError("num_words must be between 3 and 10.")
        words = _RNG.sample(CHALLENGE_WORDS, k=num_words)
        phrase = " ".join(words)
        return self.register_phrase(phrase)

    def register_phrase(self, phrase: str) -> dict:
        now = time.time()
        cid = secrets.token_urlsafe(12)
        with self._lock:
            self._prune_locked(now)
            self._items[cid] = {
                "phrase": phrase,
                "created_at": now,
                "expires_at": now + self.ttl_sec,
                "used": False,
            }
        return {
            "challenge_id": cid,
            "phrase": phrase,
            "expires_in_sec": self.ttl_sec,
        }

    def consume(self, challenge_id: str | None) -> str:
        if not challenge_id:
            raise ValueError("Missing liveness challenge_id. Request a new phrase and try again.")
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            entry = self._items.get(challenge_id)
            if entry is None:
                raise ValueError("Liveness challenge expired or invalid. Generate a new phrase and retry.")
            if entry["used"]:
                raise ValueError("Liveness challenge was already used. Generate a new phrase and retry.")
            entry["used"] = True
            return entry["phrase"]

    def peek(self, challenge_id: str | None) -> str | None:
        if not challenge_id:
            return None
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            entry = self._items.get(challenge_id)
            return entry["phrase"] if entry else None


class LivenessChecker:
    """CPU Whisper transcription and challenge-phrase verification via faster-whisper."""

    def __init__(
        self,
        model_size: str = DEFAULT_WHISPER_MODEL,
        device: str = "cpu",
        compute_type: str = "int8",
        download_root: Path = DEFAULT_WHISPER_DIR,
        threshold: float = DEFAULT_WORD_MATCH_THRESHOLD,
        max_wer: float = DEFAULT_MAX_WER,
    ) -> None:
        from faster_whisper import WhisperModel

        self.model_size = model_size
        self.model_id = f"faster-whisper/{model_size}"
        self.threshold = float(threshold)
        self.max_wer = float(max_wer)
        Path(download_root).mkdir(parents=True, exist_ok=True)
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            download_root=str(download_root),
        )

    def transcribe(self, wav: torch.Tensor) -> str:
        """Transcribe a 1-D 16 kHz float32 tensor directly without ffmpeg."""
        audio_np = np.ascontiguousarray(wav.detach().cpu().numpy(), dtype=np.float32)
        segments, _ = self.model.transcribe(
            audio_np,
            language="en",
            beam_size=3,
            vad_filter=False,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

    def verify_phrase(
        self,
        wav: torch.Tensor,
        expected_phrase: str,
        threshold: float | None = None,
    ) -> dict:
        transcript = self.transcribe(wav)
        thr = self.threshold if threshold is None else float(threshold)
        scored = score_phrase_match(expected_phrase, transcript, threshold=thr, max_wer=self.max_wer)
        return {
            "enabled": True,
            "bypassed": False,
            "model_id": self.model_id,
            **scored,
        }
