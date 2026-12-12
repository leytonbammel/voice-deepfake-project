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
            speaker = wav.stem.rsplit("_", 1)[0].lower()
            groups[f"rec:{speaker}"].append(wav)

    libri_dir = ROOT / "data" / "samples" / "librispeech"
    if libri_dir.exists():
        for wav in sorted(libri_dir.glob("*.wav")):
            speaker = wav.stem.rsplit("_", 1)[0].lower()
            groups[f"libri:{speaker}"].append(wav)

    calib_dir = ROOT / "data" / "samples" / "calib"
    if calib_dir.exists():
        for wav in sorted(calib_dir.glob("*.wav")):
            speaker = wav.stem.rsplit("_", 1)[0].lower()
            groups[f"calib:{speaker}"].append(wav)

    itw_reals: list[Path] = []
    itw_dir = ROOT / "data" / "samples" / "itw"
    if itw_dir.exists():
        itw_reals = sorted(itw_dir.glob("real_*.wav"))

    return dict(groups), itw_reals


def compute_eer(same_scores: list[float], diff_scores: list[float]) -> tuple[float, float]:
    """Compute EER and threshold over observed scores and consecutive midpoints."""
    pts = sorted(set(same_scores + diff_scores))
    candidates = sorted(set(pts + [0.5 * (a + b) for a, b in zip(pts, pts[1:])]))

    best_key = (2.0, 2.0)
    best_eer = 1.0
    tied_thresholds: list[float] = []

    for thr in candidates:
        frr = sum(s < thr for s in same_scores) / len(same_scores)
        far = sum(s >= thr for s in diff_scores) / len(diff_scores)
        key = (round(abs(frr - far), 12), round(0.5 * (frr + far), 12))
        if key < best_key:
            best_key = key
            best_eer = 0.5 * (frr + far)
            tied_thresholds = [thr]
        elif key == best_key:
            tied_thresholds.append(thr)

    best_thr = sum(tied_thresholds) / len(tied_thresholds) if tied_thresholds else 0.25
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

    # Cross-domain impostors: non-ITW labelled speakers vs unlabelled bona fide In-the-Wild clips.
    # Skip calib:* groups because calib/* also comes from ITW and may share speakers with itw/real_*.wav.
    for g in group_names:
        if g.startswith("calib:"):
            continue
        for a in groups[g]:
            for b in itw_reals:
                score = float(torch.dot(embs[a], embs[b]).item())
                diff_pairs.append((rel(a), rel(b), score))

    same_scores = [s for _, _, s in same_pairs]
    diff_scores = [s for _, _, s in diff_pairs]
    if not same_scores or not diff_scores:
        print("\nNeed at least one same-speaker pair and one different-speaker pair to calibrate.")
        sys.exit(1)

    min_same = min(same_scores)
    mean_same = sum(same_scores) / len(same_scores)
    max_same = max(same_scores)

    min_diff = min(diff_scores)
    mean_diff = sum(diff_scores) / len(diff_scores)
    max_diff = max(diff_scores)

    midpoint = 0.5 * (min_same + max_diff)
    eer, eer_thr = compute_eer(same_scores, diff_scores)

    cfg_thr = DEFAULT_VERIFICATION_THRESHOLD
    false_accepts = sum(s >= cfg_thr for s in diff_scores)
    false_rejects = sum(s < cfg_thr for s in same_scores)
    far_at_cfg = false_accepts / len(diff_scores)
    frr_at_cfg = false_rejects / len(same_scores)

    print(f"\nLabelled speaker groups ({len(group_names)}):")
    for g in group_names:
        print(f"  - {g} ({len(groups[g])} clips)")
    if itw_reals:
        print(f"  - unlabelled ITW bona-fide impostors ({len(itw_reals)} clips, compared vs non-ITW groups)")

    lowest_same = sorted(same_pairs, key=lambda x: x[2])[:5]
    highest_diff = sorted(diff_pairs, key=lambda x: -x[2])[:5]

    print(f"\nLowest same-speaker pairs (showing up to {len(lowest_same)} of {len(same_pairs)}):")
    for a, b, s in lowest_same:
        print(f"  SAME       {a:<42} {b:<42} {s:+.4f}")

    print(f"\nHighest different-speaker pairs (showing up to {len(highest_diff)} of {len(diff_pairs)}):")
    for a, b, s in highest_diff:
        print(f"  DIFFERENT  {a:<42} {b:<42} {s:+.4f}")

    print("\nCalibration summary")
    print("-" * 64)
    print(
        f"Same-speaker pairs ({len(same_scores)}):      "
        f"min = {min_same:+.4f}, mean = {mean_same:+.4f}, max = {max_same:+.4f}"
    )
    print(
        f"Different-speaker pairs ({len(diff_scores)}): "
        f"min = {min_diff:+.4f}, mean = {mean_diff:+.4f}, max = {max_diff:+.4f}"
    )
    print(f"Separation margin (min_same - max_diff): {min_same - max_diff:+.4f}")
    print(f"Equal Error Rate (EER):                  {eer * 100:.2f}% (at threshold {eer_thr:.4f})")
    print(f"Midpoint threshold:                      {midpoint:.4f}")
    print(f"Configured app threshold:                {cfg_thr:.4f}")
    print(f"FAR at {cfg_thr:.4f}:                          {far_at_cfg * 100:.2f}% ({false_accepts}/{len(diff_scores)})")
    print(f"FRR at {cfg_thr:.4f}:                          {frr_at_cfg * 100:.2f}% ({false_rejects}/{len(same_scores)})")

    md_lines = [
        "# ECAPA-TDNN Speaker Verification Threshold Calibration",
        "",
        f"- Model: `{MODEL_ID}`",
        f"- Labelled speaker groups: {len(group_names)} ({sum(len(v) for v in groups.values())} clips)",
        f"- Unlabelled ITW bona-fide impostors: {len(itw_reals)} clips (compared against non-ITW groups only)",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Same-speaker pairs | {len(same_scores)} |",
        f"| Same-speaker cosine (min / mean / max) | {min_same:+.4f} / {mean_same:+.4f} / {max_same:+.4f} |",
        f"| Different-speaker pairs | {len(diff_scores)} |",
        f"| Different-speaker cosine (min / mean / max) | {min_diff:+.4f} / {mean_diff:+.4f} / {max_diff:+.4f} |",
        f"| Separation margin (`min_same - max_diff`) | {min_same - max_diff:+.4f} |",
        f"| Equal Error Rate (EER) | {eer * 100:.2f}% (at threshold {eer_thr:.4f}) |",
        f"| Midpoint threshold | {midpoint:.4f} |",
        f"| Configured app threshold | {cfg_thr:.4f} |",
        f"| FAR at {cfg_thr:.4f} | {far_at_cfg * 100:.2f}% ({false_accepts}/{len(diff_scores)}) |",
        f"| FRR at {cfg_thr:.4f} | {frr_at_cfg * 100:.2f}% ({false_rejects}/{len(same_scores)}) |",
        "",
        "## Speaker Groups Included",
        "",
        "| Group | Clips |",
        "|---|---:|",
    ]
    for g in group_names:
        md_lines.append(f"| `{g}` | {len(groups[g])} |")

    md_lines.extend([
        "",
        "## Boundary Pairs",
        "",
        "### Lowest Same-Speaker Pairs",
        "",
        "| Clip 1 | Clip 2 | Cosine |",
        "|---|---|---:|",
    ])
    for a, b, s in lowest_same:
        md_lines.append(f"| `{a}` | `{b}` | {s:+.4f} |")

    md_lines.extend([
        "",
        "### Highest Different-Speaker Pairs",
        "",
        "| Clip 1 | Clip 2 | Cosine |",
        "|---|---|---:|",
    ])
    for a, b, s in highest_diff:
        md_lines.append(f"| `{a}` | `{b}` | {s:+.4f} |")

    out_md = ROOT / "data" / "calibration_results.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nWrote calibration summary to {rel(out_md)}")


if __name__ == "__main__":
    main()
