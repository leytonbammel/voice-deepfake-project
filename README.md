# Deepfake-Resistant Voice Authentication

**DSC 4354 - Project 3 - Modality: Voice authentication**
Team: Leyton Bammel, Connor Hurst

## Setup

Requires **Python 3.9**, which fairseq 0.12.2 needs. Runs on CPU (no system `ffmpeg` required; `av` handles non-WAV audio decoding).

```bash
# 1. Create the environment
uv venv --python 3.9 --seed .venv          # or: conda create -n voiceauth python=3.9
source .venv/bin/activate

# 2. Install (pip 24.0 is needed: newer pip rejects fairseq's omegaconf 2.0.6 dependency)
python -m pip install "pip==24.0"
pip install -r requirements.txt

# 3. Fetch public benchmark samples (stored in gitignored data/)
python scripts/fetch_samples.py

# 4. Run standalone model tests, threshold calibration, and full prototype test
python scripts/test_verification.py        # ECAPA-TDNN: same- vs different-speaker cosine scores
python scripts/test_detection.py           # AntiDeepfake: P(real) / P(fake) per clip
python scripts/calibrate_threshold.py      # Calibrate ECAPA cosine threshold on local + public clips
python scripts/test_prototype.py           # End-to-end FastAPI + ML verification across all 3 outcomes

# 5. Launch the web application
uvicorn src.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser to enroll speakers (2–3 voice clips via microphone or audio upload) and authenticate against live random-phrase liveness challenges, AntiDeepfake spoof screening, and ECAPA-TDNN speaker verification.

Both standalone test scripts also accept your own files:
`test_verification.py --same a1.wav a2.wav --diff a1.wav b1.wav` and `test_detection.py real.wav fake.wav`.

## System Architecture

Each login evaluates one recording across all three models and produces one of three verdicts:
- **`Accept`** — bona fide speech, matching random liveness phrase, and cosine similarity above threshold.
- **`Reject (suspected fake or spoof)`** — AntiDeepfake `P(real)` below threshold (`0.8128` default), or random-phrase liveness mismatch (replay defense).
- **`Reject (wrong person)`** — genuine live speech whose ECAPA-TDNN cosine similarity falls below threshold (`0.40` default).

Only L2-normalized 192-D speaker embedding templates are stored locally under gitignored `enrollments/`; raw audio is never saved to disk.

## Models

| Role | Model | Checkpoint |
|---|---|---|
| Speaker verification | ECAPA-TDNN (SpeechBrain) | [`speechbrain/spkrec-ecapa-voxceleb`](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) |
| Deepfake detection | NII AntiDeepfake, wav2vec 2.0 Small | [`nii-yamagishilab/wav2vec-small-anti-deepfake`](https://huggingface.co/nii-yamagishilab/wav2vec-small-anti-deepfake) |
| Liveness ASR | OpenAI Whisper (`tiny.en` via `faster-whisper`) | [`Systran/faster-whisper-tiny.en`](https://huggingface.co/Systran/faster-whisper-tiny.en) |

**Citations**

- B. Desplanques, J. Thienpondt, K. Demuynck, "ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification," *Proc. Interspeech 2020*, pp. 3830–3834. arXiv:2005.07143.
- M. Ravanelli et al., "SpeechBrain: A General-Purpose Speech Toolkit," arXiv:2106.04624, 2021.
- W. Ge, X. Wang, X. Liu, J. Yamagishi, "Post-training for Deepfake Speech Detection," *2025 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)*. arXiv:2506.21090. Code: https://github.com/nii-yamagishilab/AntiDeepfake. Weights © NII Yamagishi Lab, CC BY-NC-SA 4.0. `src/detector.py` follows the model card's inference code.
- A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, I. Sutskever, "Robust Speech Recognition via Large-Scale Weak Supervision," *Proc. ICML 2023*. arXiv:2212.04356.
- Test clips: In-the-Wild (N. Müller et al., "Does Audio Deepfake Detection Generalize?," *Proc. Interspeech 2022*, arXiv:2203.16263) and LibriSpeech (V. Panayotov et al., *Proc. ICASSP 2015*). Neither is redistributed in this repo.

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

The prototype was successfully tested using WSL2 Ubuntu, Python 3.9.25, and pip 24.0. The automated prototype test suite passed. These preliminary results are not sufficient to establish general detection accuracy. Runtime validation of the new batch evaluation script and local calibration remains pending.

### Threshold Calibration Results (Dec 6)

The speaker verification calibration script completed successfully using public benchmark audio. The same-speaker cosine similarity was 0.7748, while four different-speaker comparisons ranged from -0.0048 to 0.0822. The separation margin was 0.6926, with an observed EER of 0.00% and a midpoint threshold of 0.4285. The configured threshold of 0.4000 correctly separated all five benchmark comparisons and was retained. These results are preliminary and do not establish population-level performance.

## AI tool usage log

| Date | Tool | What it was used for | Human review |
|---|---|---|---|
| 2026-11-22 | Claude Code (Claude Opus 5.5) | Model research and comparison. Python 3.9 / fairseq environment setup. Wrote `src/preprocess.py`, `src/detector.py` (adapted from the AntiDeepfake model card), `scripts/fetch_samples.py` and the two inference test scripts. Checked citation metadata. Drafted this README and the Nov 22 report. | Ran the scripts and checked the outputs. Reviewed the model choices, citations and labor division. |
| 2026-12-06 | Antigravity (Gemini 4 Carbon) | Planned and implemented the Dec 6 functional prototype: PyAV fallback & validation in `src/preprocess.py`, ECAPA-TDNN enrollment/verification in `src/verifier.py`, threshold calibration in `scripts/calibrate_threshold.py`, random-phrase + `faster-whisper` liveness in `src/liveness.py`, 3-way decision pipeline in `src/auth.py`, FastAPI server + 16 kHz PCM WAV browser UI (`src/app.py`, `src/static/`), and end-to-end HTTP test (`scripts/test_prototype.py`). | Reviewed plan, confirmed liveness and UI architecture, and verified calibration and end-to-end test outputs. |
| 2026-12-06 | ChatGPT (GPT-6.2) | Inspected prototype source, implemented the batch attack evaluation script, assisted with WSL2 and Python environment setup, documented experimental results, updated README, and drafted the functional prototype report. | Connor successfully configured the environment, passed the automated prototype tests, performed voice enrollment and six authentication trials, and captured screenshots of measured results. Batch evaluation and local calibration runtime verification remain pending. |
