# Deepfake-Resistant Voice Authentication

**DSC 4354 - Project 3 - Modality: Voice authentication**
Team: Leyton Bammel, Connor Hurst

## Setup (Clean Clone)

Requires **Python 3.9**, which `fairseq==0.12.2` needs. Runs on CPU with no GPU, no Conda requirement, and no system `ffmpeg` (`av` decodes non-WAV audio containers such as `.m4a`, `.mp3`, `.ogg`, and `.webm`).

```bash
# 1. Clone and enter the project directory
git clone <repo-url>
cd voice-auth

# 2. Create and activate a Python 3.9 virtual environment
uv venv --python 3.9 --seed .venv          # or: python3.9 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies (pip 24.0 is required: newer pip rejects fairseq's omegaconf 2.0.6 metadata)
python -m pip install "pip==24.0"
pip install -r requirements.txt

# 4. Fetch public benchmark samples (stored in gitignored data/samples/)
python scripts/fetch_samples.py

# Optional: also pull bona-fide multi-speaker In-the-Wild clips for threshold calibration
# (uses HTTP range reads; never downloads the full archive)
python scripts/fetch_samples.py --calib-speakers 8 --calib-per-speaker 3

# 5. Launch the web application (first run downloads model weights into gitignored pretrained_models/)
uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` (or `http://localhost:8000` — required by browsers for microphone access) to enroll speakers with 2–5 voice clips via microphone or audio upload and authenticate against live random-phrase liveness challenges, AntiDeepfake spoof screening, and ECAPA-TDNN speaker verification. The browser UI polls `/api/health` while CPU models initialize and unlocks controls automatically once ready.

## System Architecture

Each login evaluates a single recording across all three ML models (deepfake detection, random-phrase ASR liveness, and speaker verification) and returns full numeric scores together with one of three required verdicts:
- **`Accept`** — bona fide speech, matching single-use liveness phrase, and ECAPA-TDNN cosine similarity at or above threshold.
- **`Reject (suspected fake or spoof)`** — AntiDeepfake `P(real)` below threshold (`0.8128` default), or random-phrase liveness mismatch (replay defense).
- **`Reject (wrong person)`** — genuine live speech whose ECAPA-TDNN cosine similarity falls below threshold (`0.40` default).

```mermaid
flowchart TD
    in["Login Audio Clip (16 kHz PCM WAV mic or upload)"]
    gate["HTTP Gate: liveness bypass allowed? (403 if false & disabled)"]
    val["Upload <= 10 MB, Username Check, Single-Use Nonce"]
    prep["preprocess.py: decode (torchaudio/PyAV), validate (0.8s-30s, non-silent), trim, normalize"]
    det{"1. AntiDeepfake: P(real) >= 0.8128?"}
    live{"2. Liveness (Whisper tiny.en): recall >= 0.75 & WER <= 0.60?"}
    ver{"3. Speaker Verification (ECAPA-TDNN): cosine >= 0.40?"}
    rej_spoof["Reject (suspected fake or spoof)"]
    rej_spk["Reject (wrong person)"]
    acc["Accept"]

    in --> gate --> val --> prep --> det
    det -- "No" --> rej_spoof
    det -- "Yes" --> live
    live -- "No" --> rej_spoof
    live -- "Yes" --> ver
    ver -- "No" --> rej_spk
    ver -- "Yes" --> acc
```

Decision priority is strictly enforced in `src/auth.py`: **spoof detection first**, then **liveness challenge**, then **speaker identity**, with inclusive (`>=` / `<=`) boundary checks. The app never stores raw audio. It is decoded in memory and only the 192-D embedding template is persisted; uploads over 1 MB may be spooled by the web framework to a temporary file that is deleted after the request. All frontend assets (`src/static/`) are vanilla HTML, CSS, and JavaScript with no build step or external CDN dependencies so live demonstrations work offline once models are cached.

## Models

| Role | Model | Checkpoint |
|---|---|---|
| Speaker verification | ECAPA-TDNN (SpeechBrain) | [`speechbrain/spkrec-ecapa-voxceleb`](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) |
| Deepfake detection | NII AntiDeepfake, wav2vec 2.0 Small | [`nii-yamagishilab/wav2vec-small-anti-deepfake`](https://huggingface.co/nii-yamagishilab/wav2vec-small-anti-deepfake) |
| Liveness ASR | OpenAI Whisper (`tiny.en` via `faster-whisper`) | [`Systran/faster-whisper-tiny.en`](https://huggingface.co/Systran/faster-whisper-tiny.en) |

### How NII AntiDeepfake Works

`src/detector.py` runs NII Yamagishi Lab's `wav2vec-small-anti-deepfake` checkpoint on the silence-trimmed 16 kHz mono login waveform after per-utterance `layer_norm`, matching the official Hugging Face model card. The front end is a wav2vec 2.0 Base self-supervised speech encoder (7-layer convolutional feature extractor followed by 12 Transformer encoder layers, producing 768-D frame representations), followed by temporal `AdaptiveAvgPool1d` and a 2-class linear projection head outputting `[fake, real]` logits converted via softmax to `P(fake)` and `P(real)`.

Because the wav2vec 2.0 backbone is pretrained on large corpora of natural speech and post-trained across diverse text-to-speech (TTS) and voice-conversion (VC) anti-spoofing benchmarks (Ge et al., IEEE ASRU 2025), the classifier captures subtle vocoder spectral artifacts, phase/micro-prosody irregularities, and unnatural silence transitions that distinguish neural speech synthesis from live human vocal tract production.

**Citations**

- B. Desplanques, J. Thienpondt, K. Demuynck, "ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification," *Proc. Interspeech 2020*, pp. 3830–3834. arXiv:2005.07143.
- M. Ravanelli et al., "SpeechBrain: A General-Purpose Speech Toolkit," arXiv:2106.04624, 2021.
- W. Ge, X. Wang, X. Liu, J. Yamagishi, "Post-training for Deepfake Speech Detection," *2025 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)*. arXiv:2506.21090. Code: https://github.com/nii-yamagishilab/AntiDeepfake. Weights © NII Yamagishi Lab, CC BY-NC-SA 4.0. `src/detector.py` follows the model card's inference code.
- A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, I. Sutskever, "Robust Speech Recognition via Large-Scale Weak Supervision," *Proc. ICML 2023*. arXiv:2212.04356.
- Test clips: In-the-Wild (N. Müller et al., "Does Audio Deepfake Detection Generalize?," *Proc. Interspeech 2022*, arXiv:2203.16263) and LibriSpeech (V. Panayotov et al., *Proc. ICASSP 2015*). Neither is redistributed in this repo.

## Decision Thresholds & Multi-Speaker Calibration

| Check | Default Threshold | Rationale |
|---|---|---|
| Speaker verification (`ECAPA-TDNN`) | Cosine `>= 0.40` | Set at `0.40` on Dec 6 from a 5-pair check. The Dec 11 calibration (10 speakers, 26 same / 360 different pairs) supports it: FRR `0.00%` (`0/26`) and FAR `0.83%` (`3/360`). On this cohort, `0.45` would give `0/360` FAR with `0/26` FRR. We kept `0.40` to leave margin for on-the-spot enrollment in a noisy room. |
| Deepfake detection (`NII AntiDeepfake`) | `P(real) >= 0.8128` | Published In-the-Wild Equal Error Rate (EER) operating point from the official `nii-yamagishilab/wav2vec-small-anti-deepfake` model card. Applied during both enrollment screening and login. |
| Liveness phrase match (`faster-whisper tiny.en`) | Ordered word recall `>= 0.75` and `WER <= 0.60` | Uses longest common subsequence (LCS) recall over 5 phonetically distinct words (`>= 4/5` words in order) so one minor `tiny.en` ASR slip does not falsely reject a live user, while `WER <= 0.60` blocks word-stuffing and random pre-recorded replays. |

### Multi-Speaker Calibration Summary (Dec 11)

Running `python scripts/fetch_samples.py --calib-speakers 8 --calib-per-speaker 3` followed by `python scripts/calibrate_threshold.py` evaluates 10 labelled speakers (8 bona-fide In-the-Wild speakers × 3 clips, LibriSpeech `spk1272` × 2 clips, and local recordings × 2 clips) plus 2 unlabelled ITW bona-fide impostors compared against non-ITW groups (full details written to gitignored `data/calibration_results.md`):

| Metric | Measured Value |
|---|---:|
| Same-speaker pairs (`26`) cosine (min / mean / max) | `+0.5072` / `+0.6779` / `+0.8319` |
| Different-speaker pairs (`360`) cosine (min / mean / max) | `-0.2249` / `+0.0472` / `+0.4435` |
| Separation margin (`min_same - max_diff`) | `+0.0637` |
| Equal Error Rate (EER) | `0.00%` (at threshold `0.4913`) |
| Midpoint threshold (`0.5 * (min_same + max_diff)`) | `0.4753` |
| Configured app threshold | `0.4000` |
| FAR / FRR at `0.4000` | `0.83%` (`3/360`) / `0.00%` (`0/26`) |

All 3 false accepts at `0.40` occurred between archival British recordings of two distinct public figures (`alec_guinness` vs `winston_churchill`, cosines `0.4057`–`0.4435`). The Dec 11 calibration checks the `0.40` threshold set on Dec 6: on this cohort, `0.45` would achieve `0/360` FAR with `0/26` FRR, while we kept `0.40` as the default to leave margin for on-the-spot enrollment in a noisy room (configurable via `VOICE_AUTH_VERIFY_THRESHOLD`).

## Security Model

- **Single-use, expiring liveness challenges:** `GET /api/challenge` draws 5 concrete, phonetically distinct words via `secrets.SystemRandom` and stores a token in `ChallengeStore` with a 180-second TTL. `POST /api/login` consumes the nonce on use; replays, reused IDs, unknown IDs, and expired tokens return HTTP `400`.
- **Server-side liveness bypass gate:** Clients cannot silently disable liveness. By default (`VOICE_AUTH_ALLOW_LIVENESS_BYPASS` unset/off), sending `enforce_liveness=false` to `POST /api/login` returns HTTP `403`, and the UI locks the liveness checkbox on. Setting `VOICE_AUTH_ALLOW_LIVENESS_BYPASS=1` on the server explicitly enables file-mode testing.
- **Biometric data minimization:** The app never stores raw audio. It is decoded in memory and only the 192-D embedding template is persisted under gitignored `enrollments/<slug>.json`; uploads over 1 MB may be spooled by the web framework to a temporary file that is deleted after the request.
- **Input validation & error handling:** Uploads are capped at 10 MiB per file (HTTP `413`), raw audio duration is capped at 30 s (`AudioValidationError` -> HTTP `400`), enrollment requires 2–5 clips (HTTP `400`), re-enrolling an existing user returns HTTP `409` unless `overwrite=true` is explicitly confirmed, invalid usernames return HTTP `400`, and an application-wide exception handler logs full server tracebacks while returning sanitized HTTP `500` JSON (`{"detail": "Internal error: ..."}`).

## Configuration

All runtime environment variables are optional and read at startup:

| Variable | Default | Where Read | Purpose |
|---|---|---|---|
| `VOICE_AUTH_ALLOW_LIVENESS_BYPASS` | `0` (off) | `src/app.py` | Set to `1`/`true` to allow `enforce_liveness=false` on `POST /api/login` for offline file testing. When off, bypass requests return HTTP `403`. |
| `VOICE_AUTH_VERIFY_THRESHOLD` | `0.40` | `src/verifier.py` | Minimum ECAPA-TDNN cosine similarity required to pass speaker verification. |
| `VOICE_AUTH_DETECT_THRESHOLD` | `0.8128` | `src/auth.py` | Minimum NII AntiDeepfake `P(real)` required for enrollment screening and login. |
| `VOICE_AUTH_WHISPER_MODEL` | `tiny.en` | `src/liveness.py` | `faster-whisper` model size used for liveness transcription. |
| `VOICE_AUTH_LIVENESS_THRESHOLD` | `0.75` | `src/liveness.py` | Minimum ordered word recall (LCS / phrase length) for liveness challenge pass. |
| `VOICE_AUTH_LIVENESS_MAX_WER` | `0.60` | `src/liveness.py` | Maximum allowed word error rate (edit distance / phrase length) for liveness challenge pass. |

## Running the Test & Evaluation Scripts

Run all commands from `voice-auth/` with the Python 3.9 virtual environment activated:

```bash
# Fast model-free unit tests (~1-2s; validates sanitize_username, phrase scoring, ChallengeStore,
# validate_audio, decision ordering & boundaries, and HTTP 400/403/404/409/413/500 behavior)
python scripts/test_units.py

# End-to-end FastAPI + real ML models across enrollment, 403 bypass gate, 409 conflict,
# live liveness accept, replay reject, wrong speaker reject, and deepfake reject
python scripts/test_prototype.py

# Standalone model inference tests (also accept custom audio paths)
python scripts/test_verification.py        # or: --same a1.wav a2.wav --diff a1.wav b1.wav
python scripts/test_detection.py           # or: real.wav fake.wav

# Multi-speaker ECAPA-TDNN threshold calibration (writes gitignored data/calibration_results.md)
python scripts/calibrate_threshold.py

# Batch offline replay & deepfake attack evaluation (writes gitignored data/attack_results.md)
python scripts/evaluate_attacks.py --username <enrolled_user>
```

## Labor division

| Member | Responsibilities |
|---|---|
| **Leyton Bammel** | Environment and repository setup. Audio preprocessing. Speaker verification with ECAPA-TDNN: enrollment flow, template averaging, threshold calibration. Web application. Final accept/reject decision logic. |
| **Connor Hurst** | Deepfake detection with AntiDeepfake: integration, threshold tuning. Liveness challenge (random phrase + Whisper transcription). Attack evaluation: replays, TTS / voice-clone attacks, benchmark runs, failure-case analysis. |
| **Shared** | Consent forms and data collection, README and AI usage log, prototype submission, presentation and live demo. |

## Offline Attack Evaluation (Dec 6)

Implemented `scripts/evaluate_attacks.py` to batch-evaluate physical replay recordings and public benchmark deepfakes with liveness enabled and disabled.

```bash
python scripts/evaluate_attacks.py --username connor
python scripts/calibrate_threshold.py
python scripts/test_prototype.py
```

The evaluation script writes measured scores to `data/attack_results.md`. All voice recordings, biometric templates, and consent forms must remain local and excluded from Git.

## Preliminary Experimental Results (Dec 6)

| Test | ECAPA Cosine | P(real) | Liveness | Verdict |
|---|---:|---:|---|---|
| Genuine login | 0.7711 | 0.9985 | ON | Accept |
| Wrong speaker | 0.2177 | 1.0000 | OFF | Reject (wrong person) |
| Level 1 replay | 0.3359 | 0.8244 | ON | Reject (suspected fake or spoof) |
| Level 2 replay | 0.3359 | 0.8244 | OFF | Reject (wrong person) |
| AI deepfake 1 | -0.0104 | 0.0000 | OFF | Reject (suspected fake or spoof) |
| AI deepfake 2 | -0.0519 | 0.0000 | OFF | Reject (suspected fake or spoof) |

All six preliminary browser trials produced the desired accept-or-reject decision. AntiDeepfake alone did not detect the physical replay, demonstrating the importance of combining multiple authentication mechanisms. The genuine login achieved 100% phrase recall, 0% WER, and 586 ms CPU inference time.

The prototype was successfully tested using WSL2 Ubuntu, Python 3.9.25, and pip 24.0. The automated prototype test suite passed. These preliminary results are not sufficient to establish general detection accuracy. Runtime validation of the batch evaluation script and multi-speaker calibration was completed on Dec 11 (see Multi-Speaker Calibration Summary and Final Attack Evaluation).

### Threshold Calibration Results (Dec 6)

The speaker verification calibration script completed successfully using public benchmark audio. The same-speaker cosine similarity was 0.7748, while four different-speaker comparisons ranged from -0.0048 to 0.0822. The separation margin was 0.6926, with an observed EER of 0.00% and a midpoint threshold of 0.4285. The configured threshold of 0.4000 correctly separated all five benchmark comparisons and was retained. These results are preliminary and do not establish population-level performance.

## Final Attack Evaluation (Dec 12)

The final offline attack evaluation was conducted using the enrolled user `connor`, three prerecorded genuine voice clips, and 25 synthetic speech samples from the In-the-Wild benchmark dataset. The genuine recordings included an original recording and two physical loudspeaker replays at different distances.

The speaker verification threshold was 0.40, and the AntiDeepfake P(real) threshold was 0.8128.

| Attack | Trials | Verdicts | Key scores |
|---|---:|---|---|
| Replay, liveness enabled | 3 | 3 rejected | P(real): 0.9899–0.9999 |
| Replay, liveness disabled | 3 | 3 accepted | Cosine: 0.5288–0.5672 |
| AI deepfakes (In-the-Wild) | 25 | 25 rejected | Maximum P(real): 0.3370 |
| Targeted voice clone, live phrase | 0 | Not tested | N/A |

### Replay Attacks

All three prerecorded genuine voice samples were rejected when liveness detection was enabled. Each produced 0% word recall, with word error rates ranging from 100% to 140%.

When liveness was disabled, all three recordings were accepted. Each exceeded both the speaker verification and deepfake detection thresholds. These results demonstrate that genuine prerecorded speech can satisfy identity verification and synthetic speech detection without establishing that the speaker is physically present.

### AI Deepfake Attacks

All 25 In-the-Wild synthetic speech samples were rejected with liveness disabled. The maximum P(real) score was 0.3370, substantially below the acceptance threshold of 0.8128. This represents a 100% observed detection rate on the evaluated benchmark subset, rather than a guarantee of generalization to unseen attacks.

### Failure Cases

The most significant failure was the acceptance of all three prerecorded genuine voice samples when liveness was disabled. AntiDeepfake assigned the physical replay recordings P(real) scores of 0.9999 and 0.9996, indicating that it did not distinguish these recordings from genuine speech.

The randomized phrase challenge prevented these attacks when enabled. These findings demonstrate the importance of layered authentication and support the decision to disable client-side liveness bypass in the final application.

The benchmark deepfakes did not impersonate the enrolled user. Targeted voice cloning and real-time voice conversion remain untested limitations.

### System Validation

All six unit test groups and all reported prototype end-to-end checks passed. These checks included genuine authentication, incorrect speaker rejection, deepfake rejection, replay rejection, challenge expiration, and prevention of unauthorized liveness bypass.

The offline evaluation completed 31 trials with zero execution errors. Offline evaluation does not replace live browser testing.

## Limitations

- **Unauthenticated user deletion:** `DELETE /api/users/{username}` has no administrative authentication; this is an intentionally local classroom/demo application, not a production IAM system.
- **Small calibration cohort:** Multi-speaker calibration covers 10 labelled speakers (26 same-speaker and 360 different-speaker pairs), which is far smaller than population-scale speaker-verification benchmarks such as VoxCeleb.
- **Non-targeted benchmark deepfakes:** The public In-the-Wild spoof clips imitate public figures rather than cloning the enrolled user's voice; real-time targeted voice cloning against a live challenge phrase remains a harder threat model.
- **CPU-only inference latency:** Loading all three models on CPU takes ~15–25 seconds at server startup, and each login evaluates all three models sequentially in ~0.6–2.0 seconds depending on clip length and CPU speed.

## Troubleshooting

- **`pip install -r requirements.txt` fails on `omegaconf==2.0.6` / `fairseq==0.12.2`:** Newer pip versions (`>= 24.1`) reject `omegaconf 2.0.6` metadata. Ensure Python is **3.9** and run `python -m pip install "pip==24.0"` before installing requirements.
- **Browser microphone permission denied or unavailable:** Modern browsers restrict `navigator.mediaDevices.getUserMedia` to secure origins. Open `http://127.0.0.1:8000` or `http://localhost:8000` (not a LAN IP over plain HTTP), allow microphone access in site settings, or use the file upload button.
- **First-run startup takes a long time:** On the very first launch, `pretrained_models/` and the Hugging Face cache download the ECAPA-TDNN, NII AntiDeepfake, and `faster-whisper` `tiny.en` checkpoints (~500 MB total). The web UI displays a startup banner while polling `/api/health` and unlocks automatically once models finish loading.

## AI tool usage log

| Date | Tool | What it was used for | Human review |
|---|---|---|---|
| 2026-11-22 | Claude Code (Claude Opus 5.5) | Model research and comparison. Python 3.9 / fairseq environment setup. Wrote `src/preprocess.py`, `src/detector.py` (adapted from the AntiDeepfake model card), `scripts/fetch_samples.py` and the two inference test scripts. Checked citation metadata. Drafted this README and the Nov 22 report. | Ran the scripts and checked the outputs. Reviewed the model choices, citations and labor division. |
| 2026-12-06 | Antigravity (Gemini 4 Carbon) | Planned and implemented the Dec 6 functional prototype: PyAV fallback & validation in `src/preprocess.py`, ECAPA-TDNN enrollment/verification in `src/verifier.py`, threshold calibration in `scripts/calibrate_threshold.py`, random-phrase + `faster-whisper` liveness in `src/liveness.py`, 3-way decision pipeline in `src/auth.py`, FastAPI server + 16 kHz PCM WAV browser UI (`src/app.py`, `src/static/`), and end-to-end HTTP test (`scripts/test_prototype.py`). | Reviewed plan, confirmed liveness and UI architecture, and verified calibration and end-to-end test outputs. |
| 2026-12-06 | ChatGPT (GPT-6.2) | Inspected prototype source, implemented the batch attack evaluation script, assisted with WSL2 and Python environment setup, documented experimental results, updated README, and drafted the functional prototype report. | Connor successfully configured the environment, passed the automated prototype tests, performed voice enrollment and six authentication trials, and captured screenshots of measured results. Batch evaluation and local calibration runtime verification were completed on Dec 11. |
| 2026-12-11 | Antigravity (Orchestrator: Gemini 4 Carbon planner, Gemini 4 Neon executor), dispatched and reviewed by Claude Code (Claude Opus 5.5) | Closed client-side liveness bypass with server-side `VOICE_AUTH_ALLOW_LIVENESS_BYPASS` gate and HTTP 403 enforcement (`src/app.py`, `scripts/test_prototype.py`); added bounded 10 MiB upload limits (413), 30 s max audio duration validation (`src/preprocess.py`), 2–5 clip enrollment range and 409 overwrite protection (`src/verifier.py`, `src/auth.py`, `src/app.py`), invalid-username 400 checks, and sanitized 500 error handler; wrote fast model-free unit test suite (`scripts/test_units.py`); extended `scripts/fetch_samples.py` and `scripts/calibrate_threshold.py` for multi-speaker ITW bona-fide calibration (`data/calibration_results.md`); polished live-demo UI startup state, mic error guidance, challenge countdown/auto-refresh, failed-check banner, and error surfacing (`src/static/`); finalized `README.md`. | Leyton reviewed the changes after a Claude Code review pass, confirmed `scripts/test_units.py` (6/6) and `scripts/test_prototype.py` passed, kept the 0.40 threshold after reviewing the calibration results, and merged via PR #2. |
