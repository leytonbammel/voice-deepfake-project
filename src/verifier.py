"""Speaker enrollment and verification using SpeechBrain ECAPA-TDNN.

Stores only L2-normalized 192-D speaker embedding templates (no raw biometric audio)
under enrollments/<username>.json.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from speechbrain.inference.speaker import SpeakerRecognition

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"
DEFAULT_SAVEDIR = ROOT / "pretrained_models" / "ecapa"
DEFAULT_ENROLLMENTS_DIR = ROOT / "enrollments"
DEFAULT_VERIFICATION_THRESHOLD = float(os.getenv("VOICE_AUTH_VERIFY_THRESHOLD", "0.40"))
MIN_ENROLL_CLIPS = 2
MAX_ENROLL_CLIPS = 5

_USERNAME_RE = re.compile(r"^[A-Za-z0-9 _-]{1,40}$")


class UserExistsError(Exception):
    """Raised when enrolling an existing username without overwrite=True."""


def sanitize_username(username: str) -> tuple[str, str]:
    """Validate and normalize a username into (filesystem_slug, display_name)."""
    display = username.strip()
    if not display or not _USERNAME_RE.match(display):
        raise ValueError(
            "Username must be 1–40 characters and contain only letters, digits, spaces, hyphens, or underscores."
        )
    slug = re.sub(r"\s+", "_", display.lower()).strip("_-")
    if not slug:
        raise ValueError("Username must contain at least one letter or digit.")
    return slug, display


class SpeakerVerifier:
    """ECAPA-TDNN speaker embedding extractor, template store, and cosine verifier."""

    def __init__(
        self,
        device: str = "cpu",
        savedir: Path = DEFAULT_SAVEDIR,
        enrollments_dir: Path = DEFAULT_ENROLLMENTS_DIR,
        threshold: float = DEFAULT_VERIFICATION_THRESHOLD,
    ) -> None:
        self.device = device
        self.savedir = Path(savedir)
        self.enrollments_dir = Path(enrollments_dir)
        self.enrollments_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = float(threshold)
        self.model = SpeakerRecognition.from_hparams(
            source=MODEL_ID,
            savedir=str(self.savedir),
            run_opts={"device": device},
        )

    @torch.no_grad()
    def extract_embedding(self, wav: torch.Tensor) -> torch.Tensor:
        """Extract an L2-normalized 192-D ECAPA-TDNN embedding from a 1-D 16 kHz tensor."""
        if wav.ndim != 1 or wav.numel() == 0:
            raise ValueError("Expected non-empty 1-D waveform tensor.")
        batch = wav.to(self.device).unsqueeze(0)
        emb = self.model.encode_batch(batch).squeeze()
        if emb.ndim != 1:
            emb = emb.reshape(-1)
        return F.normalize(emb.detach().cpu().float(), p=2, dim=0)

    def _template_path(self, slug: str) -> Path:
        return self.enrollments_dir / f"{slug}.json"

    def user_exists(self, username: str) -> bool:
        try:
            slug, _ = sanitize_username(username)
        except ValueError:
            return False
        return self._template_path(slug).exists()

    def enroll(
        self,
        username: str,
        wavs: list[torch.Tensor],
        min_clips: int = MIN_ENROLL_CLIPS,
        max_clips: int = MAX_ENROLL_CLIPS,
        overwrite: bool = False,
    ) -> dict:
        """Enroll a user by averaging L2-normalized embeddings across multiple clips."""
        slug, display = sanitize_username(username)
        if len(wavs) < min_clips or len(wavs) > max_clips:
            raise ValueError(
                f"Enrollment requires between {min_clips} and {max_clips} audio clips (got {len(wavs)})."
            )

        dst = self._template_path(slug)
        if not overwrite and dst.exists():
            raise UserExistsError(
                f"User '{display}' is already enrolled. Set overwrite=true to replace the existing voice template."
            )

        embs = [self.extract_embedding(w) for w in wavs]
        pair_scores: list[float] = []
        for i in range(len(embs)):
            for j in range(i + 1, len(embs)):
                pair_scores.append(float(torch.dot(embs[i], embs[j]).item()))

        consistency_min = min(pair_scores) if pair_scores else 1.0
        consistency_mean = sum(pair_scores) / len(pair_scores) if pair_scores else 1.0

        centroid = F.normalize(torch.stack(embs, dim=0).mean(dim=0), p=2, dim=0)
        created_at = datetime.now(timezone.utc).isoformat()

        record = {
            "username": slug,
            "display_name": display,
            "model_id": MODEL_ID,
            "num_clips": len(embs),
            "created_at": created_at,
            "consistency_mean": round(consistency_mean, 4),
            "consistency_min": round(consistency_min, 4),
            "embedding": [float(x) for x in centroid.tolist()],
        }

        tmp = dst.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(tmp, dst)

        summary = {k: v for k, v in record.items() if k != "embedding"}
        if consistency_min < 0.35:
            summary["warning"] = (
                f"Low consistency across enrollment clips (min cosine = {consistency_min:.3f}). "
                "Make sure all clips are recorded by the same speaker."
            )
        return summary

    def get_template(self, username: str) -> tuple[torch.Tensor, dict]:
        slug, _ = sanitize_username(username)
        path = self._template_path(slug)
        if not path.exists():
            raise KeyError(f"User '{username}' is not enrolled.")
        data = json.loads(path.read_text(encoding="utf-8"))
        emb = torch.tensor(data["embedding"], dtype=torch.float32)
        emb = F.normalize(emb, p=2, dim=0)
        meta = {k: v for k, v in data.items() if k != "embedding"}
        return emb, meta

    def list_users(self) -> list[dict]:
        users: list[dict] = []
        for path in sorted(self.enrollments_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                users.append({k: v for k, v in data.items() if k != "embedding"})
            except Exception:
                continue
        return users

    def delete_user(self, username: str) -> bool:
        slug, _ = sanitize_username(username)
        path = self._template_path(slug)
        if not path.exists():
            return False
        path.unlink()
        return True

    def verify(self, username: str, wav: torch.Tensor, threshold: float | None = None) -> dict:
        """Compare a login waveform against an enrolled user's template."""
        template_emb, meta = self.get_template(username)
        login_emb = self.extract_embedding(wav)
        score = float(torch.dot(login_emb, template_emb).item())
        thr = self.threshold if threshold is None else float(threshold)
        return {
            "username": meta["username"],
            "display_name": meta.get("display_name", meta["username"]),
            "score": round(score, 4),
            "threshold": thr,
            "passed": score >= thr,
            "num_enrolled_clips": meta.get("num_clips", 0),
            "model_id": MODEL_ID,
        }
