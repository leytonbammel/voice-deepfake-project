"""Offline evaluation of consented local replay clips and public benchmark fakes."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--username', default='connor')
    args = parser.parse_args()
    from src.auth import VoiceAuthenticator
    replay_dir = ROOT / 'data/recordings/replays'
    fake_dir = ROOT / 'data/samples/itw'
    extensions = {'.wav', '.m4a', '.mp3', '.webm', '.flac', '.ogg'}
    replays = sorted(p for p in replay_dir.glob('*') if p.is_file() and p.suffix.lower() in extensions)
    fakes = sorted(fake_dir.glob('fake_*.wav'))
    if not replays and not fakes:
        parser.error('No replay or benchmark fake clips found. See README.')
    auth = VoiceAuthenticator(device='cpu')
    if not auth.verifier.user_exists(args.username):
        parser.error('Enroll the requested user in the web app first.')
    rows = ['| Test | Clip | Liveness | ECAPA cosine | P(real) | Recall / WER | Verdict |',
            '|---|---|---|---:|---:|---|---|']
    failures = 0
    for label, paths, enabled in [('Level 1 replay', replays, True), ('Level 2 replay', replays, False), ('AI deepfake', fakes, False)]:
        for path in paths:
            try:
                phrase = auth.challenges.create(num_words=5)['phrase'] if enabled else None
                result = auth.authenticate(args.username, path, expected_phrase=phrase, enforce_liveness=enabled)
                live = result['liveness']
                match = f"{live['word_recall']:.1%} / {live['wer']:.1%}" if enabled else 'Bypassed'
                rows.append(f"| {label} | {path.name.replace('|', '/')} | {'ON' if enabled else 'OFF'} | {result['verification']['score']:.4f} | {result['detection']['prob_real']:.4f} | {match} | {result['outcome']} |")
            except Exception as exc:
                failures += 1
                print(f'Failed to score {path.name}: {exc}', file=sys.stderr)
    output = ROOT / 'data/attack_results.md'
    output.parent.mkdir(parents=True, exist_ok=True)
    report = '# Offline attack evaluation\n\n' + '\n'.join(rows) + f'\n\nFailed evaluations: {failures}. Offline scoring does not replace live browser tests.\n'
    output.write_text(report, encoding='utf-8')
    print(report)
    print(f'Saved locally: {output}')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
