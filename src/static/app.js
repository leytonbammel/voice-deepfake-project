// In-browser 16 kHz mono PCM WAV recorder + Voice Authentication UI controller.
// Note: echoCancellation, noiseSuppression, and autoGainControl are explicitly
// disabled so browser WebRTC DSP does not introduce artifacts that mimic vocoders.

const TARGET_SR = 16000;
const MAX_RECORD_SEC = 30;
const INITIAL_ENROLL_SLOTS = 3;
const MAX_ENROLL_SLOTS = 5;
const ENROLL_PROMPTS = [
  "My voice is my passport, verify me today.",
  "The silver lantern glows beside the quiet mountain river.",
  "Fresh morning coffee warms the winter garden table.",
  "Golden autumn leaves drift across the stone bridge.",
  "Clear signals travel smoothly through the evening harbor.",
];

const state = {
  backendReady: false,
  livenessBypassAllowed: false,
  loginBusy: false,
  enrollBusy: false,
  challenge: null,
  challengeExpiresAt: null,
  challengeTimerId: null,
  loginBlob: null,
  loginFilename: "recording.wav",
  enrollSlotCount: INITIAL_ENROLL_SLOTS,
  enrollBlobs: new Array(MAX_ENROLL_SLOTS).fill(null),
  enrollNames: Array.from({ length: MAX_ENROLL_SLOTS }, (_, i) => `clip${i + 1}.wav`),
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
  const rawPcm = downsampleLinear(merged, srcSampleRate, TARGET_SR);
  const maxPcmSamples = TARGET_SR * MAX_RECORD_SEC;
  const pcm = rawPcm.length > maxPcmSamples ? rawPcm.subarray(0, maxPcmSamples) : rawPcm;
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

function formatMicError(err) {
  if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    return (
      "Microphone access is blocked on insecure origins. Open the app at " +
      "http://127.0.0.1:8000 or http://localhost:8000 (or upload an audio file)."
    );
  }
  const name = (err && err.name) || "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") {
    return (
      "Microphone permission was denied. Allow microphone access for localhost / 127.0.0.1 " +
      "in your browser address-bar site settings and try again, or upload an audio file."
    );
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return (
      "No microphone device was found. Connect or enable an input microphone in your OS sound " +
      "settings (and ensure you are on localhost or 127.0.0.1), or upload an audio file."
    );
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return (
      "Could not start the microphone because it is busy or locked by another app. " +
      "Close other audio apps and retry on localhost / 127.0.0.1, or upload an audio file."
    );
  }
  if (name === "OverconstrainedError") {
    return "Microphone rejected the requested recording format. Try another mic or upload an audio file.";
  }
  const msg = (err && err.message) ? err.message : "Could not access microphone.";
  return `${msg} Ensure you opened http://127.0.0.1:8000 or http://localhost:8000 and allowed mic access.`;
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
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const err = new Error(formatMicError(null));
      err.name = "SecurityError";
      throw err;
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
    this.totalSamples = 0;
    this.maxSrcSamples = Math.floor(MAX_RECORD_SEC * this.ctx.sampleRate);
    this.startTime = performance.now();
    this.recording = true;

    this.processor.onaudioprocess = (ev) => {
      if (!this.recording) return;
      const data = ev.inputBuffer.getChannelData(0);
      const remaining = this.maxSrcSamples - this.totalSamples;
      if (remaining <= 0) {
        this.stop(true);
        return;
      }
      const slice = data.length > remaining
        ? new Float32Array(data.subarray(0, remaining))
        : new Float32Array(data);
      this.chunks.push(slice);
      this.totalSamples += slice.length;
      let sum = 0;
      for (let i = 0; i < slice.length; i++) sum += slice[i] * slice[i];
      const rms = Math.sqrt(sum / slice.length);
      this.onLevel(Math.min(100, rms * 350));
      if (this.totalSamples >= this.maxSrcSamples) {
        this.stop(true);
      }
    };

    // Route through a muted gain node so ScriptProcessorNode ticks without feedback.
    this.silentGain = this.ctx.createGain();
    this.silentGain.gain.value = 0;
    this.source.connect(this.processor);
    this.processor.connect(this.silentGain);
    this.silentGain.connect(this.ctx.destination);

    this.timerId = setInterval(() => {
      const elapsed = (performance.now() - this.startTime) / 1000;
      this.onTick(Math.min(MAX_RECORD_SEC, elapsed));
      if (elapsed >= MAX_RECORD_SEC) {
        this.stop(true);
      }
    }, 100);
  }

  stop(autoStopped = false) {
    if (!this.recording) return;
    this.recording = false;
    clearInterval(this.timerId);
    const sr = this.ctx ? this.ctx.sampleRate : TARGET_SR;
    try { this.processor.disconnect(); } catch (_) {}
    try { this.source.disconnect(); } catch (_) {}
    try { this.silentGain.disconnect(); } catch (_) {}
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    if (this.ctx) this.ctx.close();
    this.onLevel(0);
    const blob = encodeWav16kMono(this.chunks, sr);
    const pcmSamples = Math.max(0, (blob.size - 44) / 2);
    const dur = Math.min(MAX_RECORD_SEC, pcmSamples / TARGET_SR);
    this.onTick(dur);
    this.onDone(blob, dur, autoStopped);
  }
}

// ------------------------- UI Helpers -------------------------
const $ = (id) => document.getElementById(id);

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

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
  if (!el) return;
  el.textContent = msg || "";
  el.hidden = !msg;
}

function formatDurationMMSS(totalSec) {
  const s = Math.max(0, Math.floor(totalSec));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return mins > 0 ? `${mins}m ${String(rem).padStart(2, "0")}s` : `${rem}s`;
}

function updateLoginButton() {
  const hasUser = Boolean($("login-user").value);
  const hasAudio = Boolean(state.loginBlob);
  $("btn-login").disabled = !state.backendReady || state.loginBusy || !(hasUser && hasAudio);
}

function updateEnrollButton() {
  const hasName = $("enroll-username").value.trim().length > 0;
  const readyClips = state.enrollBlobs.slice(0, state.enrollSlotCount).filter(Boolean).length;
  $("btn-enroll").disabled = !state.backendReady || state.enrollBusy || !(hasName && readyClips >= 2);
}

function updateAddSlotButton() {
  const btn = $("btn-add-slot");
  if (!btn) return;
  const atMax = state.enrollSlotCount >= MAX_ENROLL_SLOTS;
  btn.hidden = atMax;
  btn.disabled = !state.backendReady || state.enrollBusy || atMax;
}

function setInteractiveControlsReady(ready) {
  $("btn-new-challenge").disabled = !ready;
  $("login-rec-btn").disabled = !ready;
  $("login-file-input").disabled = !ready;
  $("login-upload-label").classList.toggle("disabled", !ready);

  for (let i = 0; i < state.enrollSlotCount; i++) {
    const recBtn = $(`enr-rec-${i}`);
    const fileInput = $(`enr-file-${i}`);
    const uploadLabel = $(`enr-upload-label-${i}`);
    if (recBtn) recBtn.disabled = !ready;
    if (fileInput) fileInput.disabled = !ready;
    if (uploadLabel) uploadLabel.classList.toggle("disabled", !ready);
  }
  updateAddSlotButton();
  updateLoginButton();
  updateEnrollButton();
}

function applyLivenessPolicyUI(bypassAllowed) {
  state.livenessBypassAllowed = Boolean(bypassAllowed);
  const checkbox = $("enforce-liveness");
  const row = $("liveness-toggle-row");
  const note = $("liveness-toggle-note");
  if (state.livenessBypassAllowed) {
    checkbox.disabled = !state.backendReady;
    row.classList.remove("locked");
    note.textContent =
      "Uncheck only when uploading pre-recorded benchmark clips that do not speak the phrase above (server bypass enabled).";
  } else {
    checkbox.checked = true;
    checkbox.disabled = true;
    row.classList.add("locked");
    note.innerHTML =
      "Locked on by server policy to prevent replay attacks (set <code>VOICE_AUTH_ALLOW_LIVENESS_BYPASS=1</code> on server for offline file tests).";
  }
}

// ------------------------- Unified Fetch Helper -------------------------
async function apiFetch(url, options = {}) {
  let res;
  try {
    res = await fetch(url, options);
  } catch (_) {
    const err = new Error(
      "Network error: could not reach the voice authentication server. Check that uvicorn is running."
    );
    err.status = 0;
    throw err;
  }

  const rawText = await res.text();
  let data = null;
  let parsedJson = false;
  if (rawText) {
    try {
      data = JSON.parse(rawText);
      parsedJson = true;
    } catch (_) {
      parsedJson = false;
    }
  }

  if (!res.ok) {
    let message = `Request failed (HTTP ${res.status}${res.statusText ? ` ${res.statusText}` : ""}).`;
    if (parsedJson && data && typeof data === "object") {
      if (typeof data.detail === "string" && data.detail.trim()) {
        message = data.detail.trim();
      } else if (Array.isArray(data.detail)) {
        message = data.detail.map((item) => item.msg || JSON.stringify(item)).join("; ");
      }
    } else if (rawText && rawText.trim()) {
      const cleaned = rawText.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
      if (cleaned) {
        const snippet = cleaned.length > 160 ? `${cleaned.slice(0, 157)}...` : cleaned;
        message = `Server returned HTTP ${res.status}: ${snippet}`;
      }
    }
    const err = new Error(message);
    err.status = res.status;
    err.data = data;
    throw err;
  }

  if (!parsedJson) {
    const err = new Error("Server returned an unexpected non-JSON response.");
    err.status = res.status;
    throw err;
  }

  return data;
}

// ------------------------- Backend Health Polling -------------------------
async function pollHealthUntilReady() {
  const startedAt = Date.now();
  const banner = $("startup-banner");
  const textEl = $("startup-text");
  banner.hidden = false;
  setInteractiveControlsReady(false);

  while (!state.backendReady) {
    try {
      const data = await apiFetch("/api/health");
      if (data && data.status === "ok") {
        state.backendReady = true;
        banner.hidden = true;
        $("model-badges").innerHTML = `
          <span class="badge">Verify: ECAPA-TDNN (&ge; ${data.thresholds.verification_cosine.toFixed(2)})</span>
          <span class="badge">Detect: AntiDeepfake (&ge; ${data.thresholds.detection_prob_real.toFixed(2)})</span>
          <span class="badge">Liveness: ${escapeHtml(data.models.liveness)}</span>
        `;
        applyLivenessPolicyUI(data.liveness_bypass_allowed);
        setInteractiveControlsReady(true);
        await Promise.all([fetchUsers(), fetchChallenge()]);
        return;
      }
    } catch (_) {
      const elapsedSec = Math.round((Date.now() - startedAt) / 1000);
      if (elapsedSec >= 3) {
        textEl.textContent =
          `Waiting for backend to finish loading ML models on CPU (${elapsedSec}s elapsed; first run may take 15–30s)...`;
      }
    }
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
}

// ------------------------- Users & Challenge API -------------------------
async function fetchUsers(selectUsername = null) {
  let data;
  try {
    data = await apiFetch("/api/users");
  } catch (err) {
    showError("enroll-error", `Could not load enrolled users: ${err.message}`);
    if (!$("login-error").textContent) {
      showError("login-error", `Could not load enrolled users: ${err.message}`);
    }
    return;
  }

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
    list.innerHTML = `<div class="empty-state">No users enrolled yet. Record 2–5 clips on the left to enroll.</div>`;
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
      showError("enroll-error", "");
      delBtn.disabled = true;
      delBtn.textContent = "Deleting...";
      try {
        await apiFetch(`/api/users/${encodeURIComponent(u.username)}`, { method: "DELETE" });
        await fetchUsers();
      } catch (err) {
        showError("enroll-error", `Could not delete "${u.display_name || u.username}": ${err.message}`);
        delBtn.disabled = false;
        delBtn.textContent = "Delete";
      }
    };
    list.appendChild(row);
  });
}

function updateChallengeCountdown() {
  const metaEl = $("challenge-meta");
  if (!state.challengeExpiresAt) {
    metaEl.className = "challenge-meta";
    metaEl.textContent = "Read all 5 words clearly in order. Single-use nonce.";
    return;
  }
  const remainingSec = Math.max(0, Math.ceil((state.challengeExpiresAt - Date.now()) / 1000));
  if (remainingSec <= 0) {
    metaEl.className = "challenge-meta expired";
    metaEl.textContent = "Challenge expired (0s remaining) — click New Phrase before authenticating.";
  } else if (remainingSec <= 20) {
    metaEl.className = "challenge-meta expiring";
    metaEl.textContent = `Single-use nonce · Expiring soon (${formatDurationMMSS(remainingSec)} left) — read all 5 words clearly in order.`;
  } else {
    metaEl.className = "challenge-meta";
    metaEl.textContent = `Single-use nonce · Expires in ${formatDurationMMSS(remainingSec)} — read all 5 words clearly in order.`;
  }
}

function startChallengeCountdown(expiresInSec) {
  if (state.challengeTimerId) {
    clearInterval(state.challengeTimerId);
    state.challengeTimerId = null;
  }
  state.challengeExpiresAt = Date.now() + Number(expiresInSec || 180) * 1000;
  updateChallengeCountdown();
  state.challengeTimerId = setInterval(updateChallengeCountdown, 1000);
}

async function fetchChallenge({ preserveError = false } = {}) {
  if (!preserveError) showError("login-error", "");
  $("challenge-phrase").textContent = "Generating...";
  try {
    const data = await apiFetch("/api/challenge");
    state.challenge = data;
    $("challenge-phrase").textContent = data.phrase;
    startChallengeCountdown(data.expires_in_sec);
  } catch (err) {
    state.challenge = null;
    state.challengeExpiresAt = null;
    if (state.challengeTimerId) {
      clearInterval(state.challengeTimerId);
      state.challengeTimerId = null;
    }
    $("challenge-phrase").textContent = "Unavailable";
    $("challenge-meta").className = "challenge-meta expired";
    $("challenge-meta").textContent = "Failed to load challenge phrase.";
    if (!preserveError || !$("login-error").textContent) {
      showError("login-error", `Could not load liveness challenge: ${err.message}`);
    }
  }
}

// ------------------------- Recording Helpers -------------------------
function stopActiveRecorderIfAny() {
  if (state.activeRecorder) {
    state.activeRecorder.stop();
    state.activeRecorder = null;
  }
}

function formatRecTimer(sec) {
  return `${sec.toFixed(1)}s / ${MAX_RECORD_SEC}s`;
}

function attachRecorder({ btn, timerEl, meterEl, statusEl, previewEl, fileInput, errorBannerId, onClipReady }) {
  let rec = null;
  timerEl.textContent = formatRecTimer(0);

  btn.addEventListener("click", async () => {
    if (!state.backendReady) return;
    if (rec && rec.recording) {
      rec.stop();
      return;
    }
    stopActiveRecorderIfAny();
    showError(errorBannerId, "");
    timerEl.textContent = formatRecTimer(0);
    rec = new WavMicRecorder({
      onLevel: (pct) => { meterEl.style.width = `${pct}%`; },
      onTick: (sec) => { timerEl.textContent = formatRecTimer(sec); },
      onDone: (blob, dur, autoStopped) => {
        state.activeRecorder = null;
        btn.textContent = "Record Microphone";
        btn.classList.remove("recording");
        const url = URL.createObjectURL(blob);
        previewEl.src = url;
        previewEl.hidden = false;
        const prefix = autoStopped ? `Auto-stopped at ${MAX_RECORD_SEC}s limit — recorded` : "Recorded";
        statusEl.textContent = `${prefix} 16 kHz WAV (${dur.toFixed(1)}s, ${(blob.size / 1024).toFixed(0)} KB)`;
        statusEl.classList.remove("error");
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
      statusEl.textContent = "Recording live microphone... Click Stop when finished.";
      statusEl.classList.remove("ready", "error");
    } catch (err) {
      const msg = formatMicError(err);
      statusEl.textContent = msg;
      statusEl.classList.remove("ready");
      statusEl.classList.add("error");
      showError(errorBannerId, msg);
    }
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    if (!file) return;
    stopActiveRecorderIfAny();
    showError(errorBannerId, "");
    const url = URL.createObjectURL(file);
    previewEl.src = url;
    previewEl.hidden = false;
    timerEl.textContent = "file";
    statusEl.textContent = `Loaded file: ${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
    statusEl.classList.remove("error");
    statusEl.classList.add("ready");
    onClipReady(file, file.name);
  });
}

// ------------------------- Build Enroll Slots -------------------------
function appendEnrollSlot(idx) {
  const wrap = $("enroll-slots");
  const promptText = ENROLL_PROMPTS[idx] || ENROLL_PROMPTS[ENROLL_PROMPTS.length - 1];
  const reqLabel = idx < 2 ? " (Required)" : idx === 2 ? " (Recommended)" : " (Optional)";
  const slot = document.createElement("div");
  slot.className = "slot-card";
  slot.innerHTML = `
    <div class="slot-header">
      <span class="slot-title">Enrollment Sample ${idx + 1}${reqLabel}</span>
      <span class="rec-timer" id="enr-timer-${idx}">${formatRecTimer(0)}</span>
    </div>
    <div class="slot-prompt"><span class="slot-prompt-label">Read aloud:</span>"${escapeHtml(promptText)}"</div>
    <div class="recorder-controls">
      <button type="button" class="btn btn-record btn-sm" id="enr-rec-${idx}" ${state.backendReady ? "" : "disabled"}>Record Microphone</button>
      <label class="btn btn-secondary btn-sm upload-label ${state.backendReady ? "" : "disabled"}" id="enr-upload-label-${idx}">
        Upload File
        <input type="file" id="enr-file-${idx}" accept="audio/*,.wav,.m4a,.mp3,.flac,.ogg,.webm" hidden ${state.backendReady ? "" : "disabled"} />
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
    errorBannerId: "enroll-error",
    onClipReady: (blob, name) => {
      state.enrollBlobs[idx] = blob;
      state.enrollNames[idx] = name;
      updateEnrollButton();
    },
  });
}

function buildEnrollSlots() {
  $("enroll-slots").innerHTML = "";
  for (let i = 0; i < state.enrollSlotCount; i++) {
    appendEnrollSlot(i);
  }
  updateAddSlotButton();
}

// ------------------------- Submit Handlers -------------------------
function renderEnrollSuccess(data) {
  const box = $("enroll-success");
  const clipsHtml = (data.clips || [])
    .map(
      (c) =>
        `<li>Clip ${c.index}: P(real) = <strong>${Number(c.prob_real).toFixed(4)}</strong> ` +
        `(voiced ${Number(c.voiced_duration_sec).toFixed(1)}s)</li>`
    )
    .join("");

  box.innerHTML = `
    <div class="enroll-summary-title">
      Enrolled &ldquo;${escapeHtml(data.display_name || data.username)}&rdquo; (${data.num_clips} clips)
    </div>
    <div>
      Template consistency cosine: <strong>${Number(data.consistency_mean).toFixed(3)}</strong>
      (min pairwise: ${Number(data.consistency_min).toFixed(3)})
    </div>
    ${clipsHtml ? `<ul class="enroll-clip-list">${clipsHtml}</ul>` : ""}
  `;
  box.hidden = false;

  const warnBox = $("enroll-warning");
  if (data.warning) {
    warnBox.textContent = `Warning: ${data.warning}`;
    warnBox.hidden = false;
  } else {
    warnBox.textContent = "";
    warnBox.hidden = true;
  }
}

async function handleEnroll(overwrite = false) {
  if (!state.backendReady || state.enrollBusy) return;

  showError("enroll-error", "");
  $("enroll-success").hidden = true;
  $("enroll-warning").hidden = true;

  const username = $("enroll-username").value.trim();
  const fd = new FormData();
  fd.append("username", username);
  fd.append("overwrite", overwrite ? "true" : "false");
  state.enrollBlobs.slice(0, state.enrollSlotCount).forEach((blob, idx) => {
    if (blob) fd.append("files", blob, state.enrollNames[idx] || `clip_${idx + 1}.wav`);
  });

  state.enrollBusy = true;
  const btn = $("btn-enroll");
  btn.disabled = true;
  btn.textContent = overwrite
    ? "Replacing Template & Screening Clips..."
    : "Extracting ECAPA Template & Screening Clips...";
  updateAddSlotButton();

  let shouldRetryOverwrite = false;
  try {
    const data = await apiFetch("/api/enroll", { method: "POST", body: fd });
    renderEnrollSuccess(data);
    await fetchUsers(data.username);
  } catch (err) {
    if (err.status === 409 && !overwrite) {
      const confirmed = window.confirm(
        `${err.message}\n\nReplace the existing voice template for "${username}"?`
      );
      if (confirmed) {
        shouldRetryOverwrite = true;
      } else {
        showError("enroll-error", "Re-enrollment cancelled — kept existing speaker template.");
      }
    } else {
      showError("enroll-error", err.message);
    }
  } finally {
    state.enrollBusy = false;
    btn.textContent = "Enroll Speaker Template";
    updateEnrollButton();
    updateAddSlotButton();
  }

  if (shouldRetryOverwrite) {
    await handleEnroll(true);
  }
}

function getFailedCheckLabel(data) {
  if (data.accepted) return "";
  if (data.detection && data.detection.passed === false) {
    return "Failed check: Deepfake Detection (NII AntiDeepfake)";
  }
  if (data.liveness && !data.liveness.bypassed && data.liveness.passed === false) {
    return "Failed check: Random-Phrase Liveness (Whisper ASR)";
  }
  if (data.verification && data.verification.passed === false) {
    return "Failed check: Speaker Verification (ECAPA-TDNN)";
  }
  return "Failed check: Authentication Policy";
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

  const failedEl = $("verdict-failed-check");
  const failedLabel = getFailedCheckLabel(data);
  failedEl.textContent = failedLabel;
  failedEl.hidden = !failedLabel;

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
  if (!state.backendReady || state.loginBusy) return;

  showError("login-error", "");
  const username = $("login-user").value;
  const enforce = state.livenessBypassAllowed ? $("enforce-liveness").checked : true;
  if (!username || !state.loginBlob) return;

  const fd = new FormData();
  fd.append("username", username);
  fd.append("file", state.loginBlob, state.loginFilename || "recording.wav");
  fd.append("enforce_liveness", enforce ? "true" : "false");
  if (state.challenge && state.challenge.challenge_id) {
    fd.append("challenge_id", state.challenge.challenge_id);
  }

  state.loginBusy = true;
  const btn = $("btn-login");
  btn.disabled = true;
  btn.textContent = "Running ECAPA + AntiDeepfake + Whisper...";
  try {
    const data = await apiFetch("/api/login", { method: "POST", body: fd });
    renderLoginResult(data);
  } catch (err) {
    showError("login-error", err.message);
  } finally {
    // Challenges are single-use; automatically fetch a fresh phrase after every login attempt.
    await fetchChallenge({ preserveError: true });
    state.loginBusy = false;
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
  $("btn-new-challenge").addEventListener("click", () => fetchChallenge({ preserveError: false }));
  $("login-user").addEventListener("change", updateLoginButton);
  $("enroll-username").addEventListener("input", updateEnrollButton);
  $("btn-enroll").addEventListener("click", () => handleEnroll(false));
  $("btn-login").addEventListener("click", handleLogin);
  $("btn-add-slot").addEventListener("click", () => {
    if (state.enrollSlotCount >= MAX_ENROLL_SLOTS) return;
    const idx = state.enrollSlotCount;
    state.enrollSlotCount += 1;
    appendEnrollSlot(idx);
    updateAddSlotButton();
  });

  buildEnrollSlots();
  attachRecorder({
    btn: $("login-rec-btn"),
    timerEl: $("login-timer"),
    meterEl: $("login-meter"),
    statusEl: $("login-clip-status"),
    previewEl: $("login-audio-preview"),
    fileInput: $("login-file-input"),
    errorBannerId: "login-error",
    onClipReady: (blob, name) => {
      state.loginBlob = blob;
      state.loginFilename = name;
      updateLoginButton();
    },
  });

  await pollHealthUntilReady();
});
