"""Calibrate the ECAPA-TDNN speaker-verification cosine threshold on local + public clips.

Evaluates all same-speaker and known different-speaker pairs after preprocessing,
then reports min same-speaker cosine, max different-speaker cosine, EER, and the
midpoint threshold.

Usage:
  python scripts/calibrate_threshold.py
"""
from __future__ import annotations

import logging
import sys
import warnings
from collections import defaultdict
from itertools import combinations
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.preprocess import preprocess  # noqa: E402
from src.verifier import DEFAULT_VERIFICATION_THRESHOLD, MODEL_ID, SpeakerVerifier  # noqa: E402


def rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def collect_clips() -> tuple[dict[str, list[Path]], list[Path]]:
    """Return (known_speaker_groups, out_of_set_real_clips)."""
    groups: dict[str, list[Path]] = defaultdict(list)

    rec_dir = ROOT / "data" / "recordings"
    if rec_dir.exists():
        for wav in sorted(rec_dir.glob("*.wav")):
            speaker = wav.stem.split("_")[0].lower()
            groups[f"rec:{speaker}"].append(wav)

    libri_dir = ROOT / "data" / "samples" / "librispeech"
    if libri_dir.exists():
        for wav in sorted(libri_dir.glob("*.wav")):
            speaker = wav.stem.split("_")[0].lower()
            groups[f"libri:{speaker}"].append(wav)

    itw_reals: list[Path] = []
    itw_dir = ROOT / "data" / "samples" / "itw"
    if itw_dir.exists():
        itw_reals = sorted(itw_dir.glob("real_*.wav"))

    return dict(groups), itw_reals


def compute_eer(same_scores: list[float], diff_scores: list[float]) -> tuple[float, float]:
    """Compute approximate EER and threshold over all candidate split points."""
    candidates = sorted(set(same_scores + diff_scores))
    best_diff = 2.0
    best_eer = 1.0
    best_thr = 0.25
    for thr in candidates:
        frr = sum(s < thr for s in same_scores) / len(same_scores)
        far = sum(s >= thr for s in diff_scores) / len(diff_scores)
        gap = abs(frr - far)
        if gap < best_diff:
            best_diff = gap
            best_eer = 0.5 * (frr + far)
            best_thr = thr
    return best_eer, best_thr


def main() -> None:
    groups, itw_reals = collect_clips()
    all_paths = [p for paths in groups.values() for p in paths] + itw_reals
    if not all_paths:
        print("No audio clips found in data/. Run `python scripts/fetch_samples.py` first.")
        sys.exit(1)

    print(f"Loading speaker verification model: {MODEL_ID}")
    verifier = SpeakerVerifier(device="cpu")

    embs: dict[Path, torch.Tensor] = {}
    for p in all_paths:
        embs[p] = verifier.extract_embedding(preprocess(p))

    same_pairs: list[tuple[str, str, float]] = []
    diff_pairs: list[tuple[str, str, float]] = []

    # Same-speaker pairs within each labelled group
    for spk, paths in sorted(groups.items()):
        for a, b in combinations(paths, 2):
            score = float(torch.dot(embs[a], embs[b]).item())
            same_pairs.append((rel(a), rel(b), score))

    # Known different-speaker pairs across distinct labelled groups
    group_names = sorted(groups.keys())
    for g1, g2 in combinations(group_names, 2):
        for a in groups[g1]:
            for b in groups[g2]:
                score = float(torch.dot(embs[a], embs[b]).item())
                diff_pairs.append((rel(a), rel(b), score))

    # Cross-domain impostors: labelled speakers vs bona fide In-the-Wild clips
    for g in group_names:
        for a in groups[g]:
            for b in itw_reals:
                score = float(torch.dot(embs[a], embs[b]).item())
                diff_pairs.append((rel(a), rel(b), score))

    print(f"\n{'pair type':<14}{'clip 1':<40}{'clip 2':<40}{'cosine':>8}")
    print("-" * 104)
    for a, b, s in same_pairs:
        print(f"{'SAME':<14}{a:<40}{b:<40}{s:>8.4f}")
    for a, b, s in diff_pairs:
        print(f"{'DIFFERENT':<14}{a:<40}{b:<40}{s:>8.4f}")

    same_scores = [s for _, _, s in same_pairs]
    diff_scores = [s for _, _, s in diff_pairs]
    if not same_scores or not diff_scores:
        print("\nNeed at least one same-speaker pair and one different-speaker pair to calibrate.")
        sys.exit(1)

    min_same = min(same_scores)
    max_diff = max(diff_scores)
    midpoint = 0.5 * (min_same + max_diff)
    eer, eer_thr = compute_eer(same_scores, diff_scores)

    print("\nCalibration summary")
    print("-" * 48)
    print(f"Same-speaker pairs ({len(same_scores)}):      min = {min_same:+.4f}, max = {max(same_scores):+.4f}")
    print(f"Different-speaker pairs ({len(diff_scores)}): min = {min(diff_scores):+.4f}, max = {max_diff:+.4f}")
    print(f"Separation margin (min_same - max_diff): {min_same - max_diff:.4f}")
    print(f"Equal Error Rate (EER):                  {eer * 100:.2f}% (at threshold {eer_thr:.4f})")
    print(f"Midpoint threshold:                      {midpoint:.4f}")
    print(f"Configured app threshold:                {DEFAULT_VERIFICATION_THRESHOLD:.4f}")


if __name__ == "__main__":
    main()
