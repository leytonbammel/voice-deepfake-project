// In-browser 16 kHz mono PCM WAV recorder + Voice Authentication UI controller.
// Note: echoCancellation, noiseSuppression, and autoGainControl are explicitly
// disabled so browser WebRTC DSP does not introduce artifacts that mimic vocoders.

const TARGET_SR = 16000;
const ENROLL_PROMPTS = [
  "Clip 1: \"My voice is my passport, verify me today.\"",
  "Clip 2: \"The silver lantern glows beside the quiet mountain river.\"",
  "Clip 3: \"Fresh morning coffee warms the winter garden table.\"",
];

const state = {
  challenge: null,
  loginBlob: null,
  loginFilename: "recording.wav",
  enrollBlobs: [null, null, null],
  enrollNames: ["clip1.wav", "clip2.wav", "clip3.wav"],
  activeRecorder: null,
  users: [],
};

// ------------------------- WAV PCM Encoder -------------------------
function downsampleLinear(samples, srcRate, dstRate) {
  if (srcRate === dstRate) return samples;
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(samples.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = samples[i0] * (1 - frac) + samples[i1] * frac;
  }
  return out;
}

function encodeWav16kMono(chunks, srcSampleRate) {
  let totalLen = 0;
  for (const c of chunks) totalLen += c.length;
  const merged = new Float32Array(totalLen);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.length;
  }
  const pcm = downsampleLinear(merged, srcSampleRate, TARGET_SR);
  const buffer = new ArrayBuffer(44 + pcm.length * 2);
  const view = new DataView(buffer);

  const writeStr = (pos, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(pos + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + pcm.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true);  // PCM format
  view.setUint16(22, 1, true);  // mono
  view.setUint32(24, TARGET_SR, true);
  view.setUint32(28, TARGET_SR * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, pcm.length * 2, true);

  let idx = 44;
  for (let i = 0; i < pcm.length; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i]));
    view.setInt16(idx, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    idx += 2;
  }
  return new Blob([view], { type: "audio/wav" });
}

class WavMicRecorder {
  constructor({ onLevel, onTick, onDone, onError }) {
    this.onLevel = onLevel;
    this.onTick = onTick;
    this.onDone = onDone;
    this.onError = onError;
    this.chunks = [];
    this.recording = false;
  }

  async start() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Microphone API unavailable in this browser context. Use localhost or file upload.");
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AudioCtx({ sampleRate: TARGET_SR });
    if (this.ctx.state === "suspended") await this.ctx.resume();

    this.source = this.ctx.createMediaStreamSource(this.stream);
    this.processor = this.ctx.createScriptProcessor(4096, 1, 1);
    this.chunks = [];
    this.startTime = performance.now();
    this.recording = true;

    this.processor.onaudioprocess = (ev) => {
      if (!this.recording) return;
      const data = ev.inputBuffer.getChannelData(0);
      this.chunks.push(new Float32Array(data));
      let sum = 0;
      for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
      const rms = Math.sqrt(sum / data.length);
      this.onLevel(Math.min(100, rms * 350));
    };

    // Route through a muted gain node so ScriptProcessorNode ticks without feedback.
    this.silentGain = this.ctx.createGain();
    this.silentGain.gain.value = 0;
    this.source.connect(this.processor);
    this.processor.connect(this.silentGain);
    this.silentGain.connect(this.ctx.destination);

    this.timerId = setInterval(() => {
      const sec = (performance.now() - this.startTime) / 1000;
      this.onTick(sec);
    }, 100);
  }

  stop() {
    if (!this.recording) return;
    this.recording = false;
    clearInterval(this.timerId);
    const dur = (performance.now() - this.startTime) / 1000;
    const sr = this.ctx ? this.ctx.sampleRate : TARGET_SR;
    try { this.processor.disconnect(); } catch (_) {}
    try { this.source.disconnect(); } catch (_) {}
    try { this.silentGain.disconnect(); } catch (_) {}
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    if (this.ctx) this.ctx.close();
    this.onLevel(0);
    const blob = encodeWav16kMono(this.chunks, sr);
    this.onDone(blob, dur);
  }
}

// ------------------------- UI Helpers -------------------------
const $ = (id) => document.getElementById(id);

function switchTab(tabName) {
  document.querySelectorAll(".tab").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });
}

function showError(id, msg) {
  const el = $(id);
  el.textContent = msg;
  el.hidden = !msg;
}

function updateLoginButton() {
  const hasUser = Boolean($("login-user").value);
  const hasAudio = Boolean(state.loginBlob);
  $("btn-login").disabled = !(hasUser && hasAudio);
}

function updateEnrollButton() {
  const hasName = $("enroll-username").value.trim().length > 0;
  const readyClips = state.enrollBlobs.filter(Boolean).length;
  $("btn-enroll").disabled = !(hasName && readyClips >= 2);
}

// ------------------------- API Calls -------------------------
async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) return;
    const data = await res.json();
    $("model-badges").innerHTML = `
      <span class="badge">Verify: ECAPA-TDNN (&ge; ${data.thresholds.verification_cosine.toFixed(2)})</span>
      <span class="badge">Detect: AntiDeepfake (&ge; ${data.thresholds.detection_prob_real.toFixed(2)})</span>
      <span class="badge">Liveness: ${data.models.liveness}</span>
    `;
  } catch (_) {}
}

async function fetchUsers(selectUsername = null) {
  const res = await fetch("/api/users");
  const data = await res.json();
  state.users = data.users || [];

  const sel = $("login-user");
  const prev = selectUsername || sel.value;
  sel.innerHTML = "";
  if (state.users.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "-- No enrolled users yet --";
    sel.appendChild(opt);
  } else {
    state.users.forEach((u) => {
      const opt = document.createElement("option");
      opt.value = u.username;
      opt.textContent = `${u.display_name || u.username} (${u.num_clips} clips)`;
      sel.appendChild(opt);
    });
    if (prev && state.users.some((u) => u.username === prev)) {
      sel.value = prev;
    }
  }
  updateLoginButton();

  const list = $("users-list");
  if (state.users.length === 0) {
    list.innerHTML = `<div class="empty-state">No users enrolled yet. Record 2–3 clips on the left to enroll.</div>`;
    return;
  }
  list.innerHTML = "";
  state.users.forEach((u) => {
    const row = document.createElement("div");
    row.className = "user-row";
    row.innerHTML = `
      <div class="user-info">
        <strong>${escapeHtml(u.display_name || u.username)}</strong>
        <small>${u.num_clips} clips &middot; template consistency: ${Number(u.consistency_mean).toFixed(3)}</small>
      </div>
      <div class="user-actions">
        <button type="button" class="btn btn-secondary btn-sm">Login</button>
        <button type="button" class="btn btn-danger btn-sm">Delete</button>
      </div>
    `;
    const [loginBtn, delBtn] = row.querySelectorAll("button");
    loginBtn.onclick = () => {
      $("login-user").value = u.username;
      updateLoginButton();
      switchTab("login");
    };
    delBtn.onclick = async () => {
      await fetch(`/api/users/${encodeURIComponent(u.username)}`, { method: "DELETE" });
      await fetchUsers();
    };
    list.appendChild(row);
  });
}

async function fetchChallenge() {
  $("challenge-phrase").textContent = "Generating...";
  try {
    const res = await fetch("/api/challenge");
    const data = await res.json();
    state.challenge = data;
    $("challenge-phrase").textContent = data.phrase;
    $("challenge-meta").textContent = `Single-use challenge (expires in ${data.expires_in_sec}s). Read clearly in order.`;
  } catch (err) {
    $("challenge-phrase").textContent = "Error loading challenge";
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

// ------------------------- Recording Helpers -------------------------
function stopActiveRecorderIfAny() {
  if (state.activeRecorder) {
    state.activeRecorder.stop();
    state.activeRecorder = null;
  }
}

function attachRecorder({ btn, timerEl, meterEl, statusEl, previewEl, fileInput, onClipReady }) {
  let rec = null;

  btn.addEventListener("click", async () => {
    if (rec && rec.recording) {
      rec.stop();
      return;
    }
    stopActiveRecorderIfAny();
    rec = new WavMicRecorder({
      onLevel: (pct) => { meterEl.style.width = `${pct}%`; },
      onTick: (sec) => { timerEl.textContent = `${sec.toFixed(1)}s`; },
      onDone: (blob, dur) => {
        state.activeRecorder = null;
        btn.textContent = "Record Microphone";
        btn.classList.remove("recording");
        const url = URL.createObjectURL(blob);
        previewEl.src = url;
        previewEl.hidden = false;
        statusEl.textContent = `Recorded 16 kHz WAV (${dur.toFixed(1)}s, ${(blob.size / 1024).toFixed(0)} KB)`;
        statusEl.classList.add("ready");
        onClipReady(blob, "recording.wav");
      },
      onError: () => {},
    });
    try {
      await rec.start();
      state.activeRecorder = rec;
      btn.textContent = "Stop Recording";
      btn.classList.add("recording");
      statusEl.textContent = "Recording live microphone...";
      statusEl.classList.remove("ready");
    } catch (err) {
      statusEl.textContent = err.message || "Microphone access denied.";
      statusEl.classList.remove("ready");
    }
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    if (!file) return;
    stopActiveRecorderIfAny();
    const url = URL.createObjectURL(file);
    previewEl.src = url;
    previewEl.hidden = false;
    timerEl.textContent = "file";
    statusEl.textContent = `Loaded file: ${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
    statusEl.classList.add("ready");
    onClipReady(file, file.name);
  });
}

// ------------------------- Build Enroll Slots -------------------------
function buildEnrollSlots() {
  const wrap = $("enroll-slots");
  wrap.innerHTML = "";
  ENROLL_PROMPTS.forEach((promptText, idx) => {
    const slot = document.createElement("div");
    slot.className = "slot-card";
    slot.innerHTML = `
      <div class="slot-header">
        <span class="slot-title">Enrollment Sample ${idx + 1}${idx === 2 ? " (Recommended)" : " (Required)"}</span>
        <span class="rec-timer" id="enr-timer-${idx}">0.0s</span>
      </div>
      <div class="slot-prompt">${promptText}</div>
      <div class="recorder-controls">
        <button type="button" class="btn btn-record btn-sm" id="enr-rec-${idx}">Record Microphone</button>
        <label class="btn btn-secondary btn-sm upload-label">
          Upload File
          <input type="file" id="enr-file-${idx}" accept="audio/*,.wav,.m4a,.mp3,.flac,.ogg,.webm" hidden />
        </label>
      </div>
      <div class="meter-track"><div class="meter-fill" id="enr-meter-${idx}"></div></div>
      <div class="clip-status" id="enr-status-${idx}">Waiting for sample...</div>
      <audio id="enr-audio-${idx}" controls hidden></audio>
    `;
    wrap.appendChild(slot);

    attachRecorder({
      btn: $(`enr-rec-${idx}`),
      timerEl: $(`enr-timer-${idx}`),
      meterEl: $(`enr-meter-${idx}`),
      statusEl: $(`enr-status-${idx}`),
      previewEl: $(`enr-audio-${idx}`),
      fileInput: $(`enr-file-${idx}`),
      onClipReady: (blob, name) => {
        state.enrollBlobs[idx] = blob;
        state.enrollNames[idx] = name;
        updateEnrollButton();
      },
    });
  });
}

// ------------------------- Submit Handlers -------------------------
async function handleEnroll() {
  showError("enroll-error", "");
  $("enroll-success").hidden = true;

  const username = $("enroll-username").value.trim();
  const fd = new FormData();
  fd.append("username", username);
  state.enrollBlobs.forEach((blob, idx) => {
    if (blob) fd.append("files", blob, state.enrollNames[idx] || `clip_${idx + 1}.wav`);
  });

  const btn = $("btn-enroll");
  btn.disabled = true;
  btn.textContent = "Extracting ECAPA Template & Screening Clips...";
  try {
    const res = await fetch("/api/enroll", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Enrollment failed.");

    const clipLines = (data.clips || [])
      .map((c) => `Clip ${c.index}: ${c.voiced_duration_sec.toFixed(1)}s, P(real)=${c.prob_real.toFixed(4)}`)
      .join(" | ");
    const warn = data.warning ? ` Warning: ${data.warning}` : "";
    $("enroll-success").textContent =
      `Enrolled "${data.display_name}" with ${data.num_clips} clips ` +
      `(consistency cosine = ${data.consistency_mean.toFixed(3)}). ${clipLines}.${warn}`;
    $("enroll-success").hidden = false;
    await fetchUsers(data.username);
  } catch (err) {
    showError("enroll-error", err.message);
  } finally {
    btn.textContent = "Enroll Speaker Template";
    updateEnrollButton();
  }
}

function renderLoginResult(data) {
  $("login-empty").hidden = true;
  $("login-result").hidden = false;

  const banner = $("verdict-banner");
  banner.className = "verdict-banner " + (
    data.outcome === "Accept"
      ? "accept"
      : data.outcome === "Reject (wrong person)"
        ? "reject-speaker"
        : "reject-spoof"
  );
  $("verdict-title").textContent = data.outcome;
  $("verdict-reason").textContent = data.reason;
  $("verdict-meta").textContent =
    `User: ${data.verification.display_name} · Voiced audio: ${data.audio.voiced_duration_sec.toFixed(2)}s · ` +
    `CPU inference: ${data.latency_ms.toFixed(0)} ms`;

  // Speaker Verification card
  const v = data.verification;
  $("m-ver-score").textContent = v.score.toFixed(4);
  $("m-ver-thr").textContent = v.threshold.toFixed(4);
  const vPill = $("m-ver-pill");
  vPill.textContent = v.passed ? "PASS" : "FAIL";
  vPill.className = `pill ${v.passed ? "pass" : "fail"}`;
  const vBar = $("m-ver-bar");
  vBar.style.width = `${Math.max(0, Math.min(100, v.score * 100))}%`;
  vBar.className = `bar-fill ${v.passed ? "pass" : "fail"}`;
  $("m-ver-mark").style.left = `${Math.max(0, Math.min(100, v.threshold * 100))}%`;

  // Deepfake Detection card
  const d = data.detection;
  $("m-det-real").textContent = d.prob_real.toFixed(4);
  $("m-det-fake").textContent = d.prob_fake.toFixed(4);
  $("m-det-thr").textContent = d.threshold.toFixed(4);
  const dPill = $("m-det-pill");
  dPill.textContent = d.label;
  dPill.className = `pill ${d.passed ? "pass" : "fail"}`;
  const dBar = $("m-det-bar");
  dBar.style.width = `${Math.max(0, Math.min(100, d.prob_real * 100))}%`;
  dBar.className = `bar-fill ${d.passed ? "pass" : "fail"}`;
  $("m-det-mark").style.left = `${Math.max(0, Math.min(100, d.threshold * 100))}%`;

  // Liveness card
  const l = data.liveness;
  const lPill = $("m-live-pill");
  if (l.bypassed) {
    lPill.textContent = "BYPASSED";
    lPill.className = "pill bypass";
  } else {
    lPill.textContent = l.passed ? "PASS" : "FAIL";
    lPill.className = `pill ${l.passed ? "pass" : "fail"}`;
  }
  $("m-live-recall").textContent = l.word_recall !== null && l.word_recall !== undefined
    ? `${(l.word_recall * 100).toFixed(0)}%`
    : "N/A";
  $("m-live-wer").textContent = l.wer !== null && l.wer !== undefined
    ? `${(l.wer * 100).toFixed(0)}%`
    : "N/A";
  $("m-live-thr").textContent = `${(l.threshold * 100).toFixed(0)}%`;
  $("m-live-expected").textContent = l.expected_phrase || "(none)";
  $("m-live-transcript").textContent = l.transcript || "(no speech transcribed)";
}

async function handleLogin() {
  showError("login-error", "");
  const username = $("login-user").value;
  const enforce = $("enforce-liveness").checked;
  if (!username || !state.loginBlob) return;

  const fd = new FormData();
  fd.append("username", username);
  fd.append("file", state.loginBlob, state.loginFilename || "recording.wav");
  fd.append("enforce_liveness", enforce ? "true" : "false");
  if (state.challenge && state.challenge.challenge_id) {
    fd.append("challenge_id", state.challenge.challenge_id);
  }

  const btn = $("btn-login");
  btn.disabled = true;
  btn.textContent = "Running ECAPA + AntiDeepfake + Whisper...";
  try {
    const res = await fetch("/api/login", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Authentication request failed.");
    renderLoginResult(data);
    // Challenge is single-use when enforced; always refresh for next attempt.
    await fetchChallenge();
  } catch (err) {
    showError("login-error", err.message);
    if (String(err.message).toLowerCase().includes("challenge")) {
      await fetchChallenge();
    }
  } finally {
    btn.textContent = "Verify & Authenticate";
    updateLoginButton();
  }
}

// ------------------------- Init -------------------------
document.addEventListener("DOMContentLoaded", async () => {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  $("btn-go-enroll").addEventListener("click", () => switchTab("enroll"));
  $("btn-new-challenge").addEventListener("click", fetchChallenge);
  $("login-user").addEventListener("change", updateLoginButton);
  $("enroll-username").addEventListener("input", updateEnrollButton);
  $("btn-enroll").addEventListener("click", handleEnroll);
  $("btn-login").addEventListener("click", handleLogin);

  buildEnrollSlots();
  attachRecorder({
    btn: $("login-rec-btn"),
    timerEl: $("login-timer"),
    meterEl: $("login-meter"),
    statusEl: $("login-clip-status"),
    previewEl: $("login-audio-preview"),
    fileInput: $("login-file-input"),
    onClipReady: (blob, name) => {
      state.loginBlob = blob;
      state.loginFilename = name;
      updateLoginButton();
    },
  });

  await Promise.all([fetchHealth(), fetchUsers(), fetchChallenge()]);
});
