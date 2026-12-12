"""End-to-end HTTP + ML verification test for the Dec 6 voice-auth prototype.

Exercises the FastAPI endpoints with real ECAPA-TDNN, NII AntiDeepfake, and
faster-whisper (tiny.en) models across all required outcomes:
  1. Enrollment succeeds (and synthetic fake enrollment is rejected with 400)
  2. Genuine held-out speaker login (file test mode) -> Accept
  3. Live-phrase match with Whisper liveness enforced -> Accept
  4. Replay / phrase mismatch with genuine speaker clip -> Reject (suspected fake or spoof)
  5. Different real speaker -> Reject (wrong person)
  6. Deepfake spoof clip -> Reject (suspected fake or spoof)
  7. PyAV container fallback check on .m4a (if present)

Works with local data/recordings/ if present, or falls back to data/samples/
from scripts/fetch_samples.py.

Usage:
  python scripts/test_prototype.py
"""
from __future__ import annotations

import io
import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import soundfile as sf  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.app import app  # noqa: E402
from src.auth import OUTCOME_ACCEPT, OUTCOME_REJECT_SPEAKER, OUTCOME_REJECT_SPOOF  # noqa: E402
from src.preprocess import load_audio, validate_audio  # noqa: E402


def wav_bytes_from_slice(path: Path, half: int) -> bytes:
    """Split a clip cleanly into first (0) or second (1) half as in-memory WAV bytes."""
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    mid = len(wav) // 2
    chunk = wav[:mid] if half == 0 else wav[mid:]
    buf = io.BytesIO()
    sf.write(buf, chunk, sr, format="WAV")
    return buf.getvalue()


def select_clips() -> dict:
    rec = ROOT / "data" / "recordings"
    samples = ROOT / "data" / "samples"
    fake_clip = samples / "itw" / "fake_1.wav"
    if not fake_clip.exists():
        raise FileNotFoundError("Missing data/samples/itw/fake_1.wav — run `python scripts/fetch_samples.py`.")

    if (rec / "leyton_1.wav").exists() and (rec / "leyton_2.wav").exists():
        # Split leyton_1.wav into 2 enrollment clips so leyton_2.wav stays 100% held out for login
        enroll_clips = [
            ("enroll_1.wav", wav_bytes_from_slice(rec / "leyton_1.wav", 0)),
            ("enroll_2.wav", wav_bytes_from_slice(rec / "leyton_1.wav", 1)),
        ]
        genuine_login = rec / "leyton_2.wav"
        impostor_clip = samples / "librispeech" / "spk1272_1.wav"
        if not impostor_clip.exists():
            impostor_clip = samples / "itw" / "real_1.wav"
        m4a_clip = rec / "leyton_1.m4a" if (rec / "leyton_1.m4a").exists() else None
        source_note = "local recordings (leyton_1 split for enrollment, leyton_2 held out)"
    else:
        spk1 = samples / "librispeech" / "spk1272_1.wav"
        spk2 = samples / "librispeech" / "spk1272_2.wav"
        if not (spk1.exists() and spk2.exists()):
            raise FileNotFoundError("Missing LibriSpeech clips — run `python scripts/fetch_samples.py`.")
        enroll_clips = [
            ("enroll_1.wav", wav_bytes_from_slice(spk1, 0)),
            ("enroll_2.wav", wav_bytes_from_slice(spk1, 1)),
        ]
        genuine_login = spk2
        impostor_clip = samples / "itw" / "real_1.wav"
        m4a_clip = None
        source_note = "public LibriSpeech/In-the-Wild clips"

    return {
        "enroll_clips": enroll_clips,
        "genuine_login": genuine_login,
        "impostor_clip": impostor_clip,
        "fake_clip": fake_clip,
        "m4a_clip": m4a_clip,
        "source_note": source_note,
    }


def main() -> None:
    clips = select_clips()
    print(f"Test dataset: {clips['source_note']}")

    # Optional PyAV fallback verification on .m4a
    if clips["m4a_clip"] is not None:
        m4a_wav = load_audio(clips["m4a_clip"])
        m4a_info = validate_audio(m4a_wav)
        print(
            f"[PASS] PyAV fallback decoded {clips['m4a_clip'].name}: "
            f"{m4a_info['raw_duration_sec']:.2f}s raw, {m4a_info['voiced_duration_sec']:.2f}s voiced"
        )

    test_user = "prototype_test_user"
    prev_bypass = getattr(app.state, "allow_liveness_bypass", False)
    app.state.allow_liveness_bypass = False
    with TestClient(app) as client:
        try:
            # 0. Health check
            r = client.get("/api/health")
            assert r.status_code == 200, r.text
            health = r.json()
            assert health.get("liveness_bypass_allowed") is False, health
            print(
                f"[PASS] GET /api/health -> liveness_bypass_allowed={health['liveness_bypass_allowed']}, "
                f"models={health['models']}, thresholds={health['thresholds']}"
            )

            # 1a. Reject synthetic spoof audio during enrollment
            fake_bytes = clips["fake_clip"].read_bytes()
            r = client.post(
                "/api/enroll",
                data={"username": test_user},
                files=[
                    ("files", ("f1.wav", fake_bytes, "audio/wav")),
                    ("files", ("f2.wav", fake_bytes, "audio/wav")),
                ],
            )
            assert r.status_code == 400, f"Expected 400 rejecting spoof enrollment, got {r.status_code}: {r.text}"
            print(f"[PASS] Spoof enrollment rejected (400): {r.json()['detail']}")

            # 1b. Enroll genuine user
            r = client.post(
                "/api/enroll",
                data={"username": test_user},
                files=[("files", (name, data, "audio/wav")) for name, data in clips["enroll_clips"]],
            )
            assert r.status_code == 200, f"Enroll failed: {r.status_code} {r.text}"
            enr = r.json()
            print(
                f"[PASS] Enrolled '{enr['username']}' ({enr['num_clips']} clips, "
                f"consistency={enr['consistency_mean']:.4f}, "
                f"P(real)={[c['prob_real'] for c in enr['clips']]})"
            )

            # 1c. Duplicate enrollment without overwrite=true -> 409 Conflict
            r = client.post(
                "/api/enroll",
                data={"username": test_user},
                files=[("files", (name, data, "audio/wav")) for name, data in clips["enroll_clips"]],
            )
            assert r.status_code == 409, f"Expected 409 on duplicate enroll, got {r.status_code}: {r.text}"
            print(f"[PASS] Duplicate enrollment rejected (409): {r.json()['detail']}")

            genuine_bytes = clips["genuine_login"].read_bytes()

            # 2a. Client liveness bypass must be rejected with 403 when server setting is off
            r = client.post(
                "/api/login",
                data={"username": test_user, "enforce_liveness": "false"},
                files={"file": (clips["genuine_login"].name, genuine_bytes, "audio/wav")},
            )
            assert r.status_code == 403, f"Expected 403 blocking liveness bypass, got {r.status_code}: {r.text}"
            print(f"[PASS] Client liveness bypass blocked (403): {r.json()['detail']}")

            # 2b. Genuine held-out login (explicitly enable server bypass for pre-recorded test clip) -> Accept
            app.state.allow_liveness_bypass = True
            try:
                r = client.post(
                    "/api/login",
                    data={"username": test_user, "enforce_liveness": "false"},
                    files={"file": (clips["genuine_login"].name, genuine_bytes, "audio/wav")},
                )
            finally:
                app.state.allow_liveness_bypass = False
            assert r.status_code == 200, r.text
            res_accept = r.json()
            assert res_accept["outcome"] == OUTCOME_ACCEPT, res_accept
            transcript = res_accept["liveness"]["transcript"]
            print(
                f"[PASS] Genuine login (bypassed liveness) -> {res_accept['outcome']} | "
                f"cos={res_accept['verification']['score']:.4f} | "
                f"P(real)={res_accept['detection']['prob_real']:.4f} | "
                f"latency={res_accept['latency_ms']:.0f}ms | transcript='{transcript[:60]}'"
            )

            # 3. Live-phrase match with Whisper liveness ENFORCED -> Accept
            # Register the actual spoken words from the genuine clip as a valid challenge nonce
            assert transcript, "Whisper produced an empty transcript on genuine clip"
            matching_challenge = app.state.auth.challenges.register_phrase(transcript)
            r = client.post(
                "/api/login",
                data={
                    "username": test_user,
                    "challenge_id": matching_challenge["challenge_id"],
                    "enforce_liveness": "true",
                },
                files={"file": (clips["genuine_login"].name, genuine_bytes, "audio/wav")},
            )
            assert r.status_code == 200, r.text
            res_live_ok = r.json()
            assert res_live_ok["outcome"] == OUTCOME_ACCEPT, res_live_ok
            assert res_live_ok["liveness"]["passed"] is True, res_live_ok
            print(
                f"[PASS] Genuine login (liveness ENFORCED, matching phrase) -> {res_live_ok['outcome']} | "
                f"word_recall={res_live_ok['liveness']['word_recall']:.2f} | "
                f"WER={res_live_ok['liveness']['wer']:.2f}"
            )

            # 4. Replay / phrase-mismatch simulation: genuine voice vs fresh random challenge -> Reject (spoof)
            ch = client.get("/api/challenge").json()
            r = client.post(
                "/api/login",
                data={
                    "username": test_user,
                    "challenge_id": ch["challenge_id"],
                    "enforce_liveness": "true",
                },
                files={"file": (clips["genuine_login"].name, genuine_bytes, "audio/wav")},
            )
            assert r.status_code == 200, r.text
            res_replay = r.json()
            assert res_replay["outcome"] == OUTCOME_REJECT_SPOOF, res_replay
            assert res_replay["verification"]["passed"] is True, res_replay
            assert res_replay["liveness"]["passed"] is False, res_replay
            print(
                f"[PASS] Replay / wrong-phrase attack -> {res_replay['outcome']} | "
                f"cos={res_replay['verification']['score']:.4f} (passed) | "
                f"prompt='{ch['phrase']}' | recall={res_replay['liveness']['word_recall']:.2f}"
            )

            # 5. Wrong real speaker (file-mode bypass explicitly enabled) -> Reject (wrong person)
            impostor_bytes = clips["impostor_clip"].read_bytes()
            app.state.allow_liveness_bypass = True
            try:
                r = client.post(
                    "/api/login",
                    data={"username": test_user, "enforce_liveness": "false"},
                    files={"file": (clips["impostor_clip"].name, impostor_bytes, "audio/wav")},
                )
            finally:
                app.state.allow_liveness_bypass = False
            assert r.status_code == 200, r.text
            res_wrong = r.json()
            assert res_wrong["outcome"] == OUTCOME_REJECT_SPEAKER, res_wrong
            print(
                f"[PASS] Wrong speaker ({clips['impostor_clip'].name}) -> {res_wrong['outcome']} | "
                f"cos={res_wrong['verification']['score']:.4f} | "
                f"P(real)={res_wrong['detection']['prob_real']:.4f}"
            )

            # 6. Deepfake spoof clip (file-mode bypass explicitly enabled) -> Reject (suspected fake or spoof)
            app.state.allow_liveness_bypass = True
            try:
                r = client.post(
                    "/api/login",
                    data={"username": test_user, "enforce_liveness": "false"},
                    files={"file": (clips["fake_clip"].name, fake_bytes, "audio/wav")},
                )
            finally:
                app.state.allow_liveness_bypass = False
            assert r.status_code == 200, r.text
            res_fake = r.json()
            assert res_fake["outcome"] == OUTCOME_REJECT_SPOOF, res_fake
            assert res_fake["detection"]["passed"] is False, res_fake
            print(
                f"[PASS] Deepfake clip ({clips['fake_clip'].name}) -> {res_fake['outcome']} | "
                f"P(real)={res_fake['detection']['prob_real']:.4f} | "
                f"P(fake)={res_fake['detection']['prob_fake']:.4f}"
            )
        finally:
            app.state.allow_liveness_bypass = prev_bypass
            client.delete(f"/api/users/{test_user}")

    print("\nAll prototype end-to-end tests PASSED.")


if __name__ == "__main__":
    main()
