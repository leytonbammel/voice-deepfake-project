"""Audio preprocessing and validation shared by verification, detection, and liveness.

load_audio():        path or bytes -> 16 kHz mono float32 tensor (torchaudio + PyAV fallback)
trim_silence():      energy-based voice activity trimming of leading/trailing silence
normalize_loudness(): RMS normalisation to a target dBFS (peak-limited)
validate_audio():    checks non-silence and minimum voiced duration; returns trimmed + preprocessed
preprocess():        load_audio -> trim_silence -> normalize_loudness
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Union

import numpy as np
import torch
import torchaudio

TARGET_SR = 16_000
MAX_RAW_DURATION_SEC = 30.0
AudioSource = Union[str, Path, bytes, bytearray]


class AudioValidationError(ValueError):
    """Raised when uploaded or recorded audio is unreadable, silent, or too short."""


def _load_with_av(source: AudioSource, target_sr: int = TARGET_SR) -> torch.Tensor:
    import av

    bio = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
    chunks: list[np.ndarray] = []
    try:
        with av.open(bio) as container:
            if not container.streams.audio:
                raise AudioValidationError("No audio stream found in input.")
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
            for frame in container.decode(audio=0):
                for out_frame in resampler.resample(frame):
                    arr = out_frame.to_ndarray()
                    if arr.size:
                        chunks.append(arr[0].astype(np.float32, copy=False))
            for out_frame in resampler.resample(None):
                arr = out_frame.to_ndarray()
                if arr.size:
                    chunks.append(arr[0].astype(np.float32, copy=False))
    except AudioValidationError:
        raise
    except Exception as exc:
        raise AudioValidationError(f"Could not decode audio file: {exc}") from exc

    if not chunks:
        raise AudioValidationError("Audio file contained no decodable samples.")
    merged = np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)
    return torch.from_numpy(merged)


def load_audio(source: AudioSource, target_sr: int = TARGET_SR) -> torch.Tensor:
    """Decode audio from a file path or raw bytes into a 1-D 16 kHz mono float32 tensor."""
    if isinstance(source, (bytes, bytearray)):
        if len(source) == 0:
            raise AudioValidationError("Uploaded audio is empty.")
        try:
            wav, sr = torchaudio.load(io.BytesIO(source))
        except Exception:
            return _load_with_av(source, target_sr=target_sr)
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        try:
            wav, sr = torchaudio.load(str(path))
        except Exception:
            return _load_with_av(path, target_sr=target_sr)

    if wav.ndim > 1:
        wav = wav.mean(dim=0)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.float().contiguous()


def trim_silence(wav: torch.Tensor, sr: int = TARGET_SR, frame_ms: float = 25.0,
                 threshold_db: float = -40.0, pad_ms: float = 100.0) -> torch.Tensor:
    """Drop leading/trailing frames whose energy is threshold_db below the loudest frame."""
    frame = int(sr * frame_ms / 1000)
    if wav.numel() < frame:
        return wav
    frames = wav[: wav.numel() // frame * frame].reshape(-1, frame)
    energy_db = 10 * torch.log10(frames.pow(2).mean(dim=1) + 1e-10)
    voiced = torch.nonzero(energy_db > energy_db.max() + threshold_db).flatten()
    if voiced.numel() == 0:
        return wav
    pad = int(sr * pad_ms / 1000)
    start = max(0, int(voiced[0]) * frame - pad)
    end = min(wav.numel(), (int(voiced[-1]) + 1) * frame + pad)
    return wav[start:end]


def normalize_loudness(wav: torch.Tensor, target_dbfs: float = -20.0) -> torch.Tensor:
    rms = wav.pow(2).mean().sqrt()
    if rms < 1e-8:
        return wav
    gain = 10 ** (target_dbfs / 20) / rms
    out = wav * gain
    peak = out.abs().max()
    return out / peak * 0.99 if peak > 0.99 else out


def validate_audio(
    wav: torch.Tensor,
    sr: int = TARGET_SR,
    min_duration_sec: float = 0.8,
    min_rms: float = 1e-4,
    max_duration_sec: float = MAX_RAW_DURATION_SEC,
) -> dict:
    """Validate a 1-D waveform and return trimmed + loudness-normalised tensors with stats."""
    if wav.ndim != 1 or wav.numel() == 0:
        raise AudioValidationError("Audio waveform is empty.")
    if not torch.isfinite(wav).all():
        raise AudioValidationError("Audio waveform contains invalid (NaN/Inf) samples.")

    raw_duration_sec = wav.numel() / sr
    if raw_duration_sec > max_duration_sec:
        raise AudioValidationError(
            f"Recording is too long ({raw_duration_sec:.1f}s; maximum allowed is {max_duration_sec:.0f}s)."
        )
    rms = float(wav.pow(2).mean().sqrt().item())
    if rms < min_rms:
        raise AudioValidationError(
            "Recording appears silent or microphone volume is too low. Please speak closer to the mic."
        )

    trimmed = trim_silence(wav, sr=sr)
    voiced_duration_sec = trimmed.numel() / sr
    if voiced_duration_sec < min_duration_sec:
        raise AudioValidationError(
            f"Too little speech detected ({voiced_duration_sec:.2f}s; need at least {min_duration_sec:.1f}s)."
        )

    return {
        "raw_duration_sec": round(raw_duration_sec, 3),
        "voiced_duration_sec": round(voiced_duration_sec, 3),
        "rms": round(rms, 6),
        "trimmed": trimmed,
        "preprocessed": normalize_loudness(trimmed),
    }


def preprocess(source: AudioSource) -> torch.Tensor:
    return normalize_loudness(trim_silence(load_audio(source)))
