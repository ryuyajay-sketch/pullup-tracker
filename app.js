import {
  PoseLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

// MediaPipe pose landmark indices
const NOSE = 0, L_EAR = 7, R_EAR = 8,
  L_SHOULDER = 11, R_SHOULDER = 12, L_ELBOW = 13, R_ELBOW = 14,
  L_WRIST = 15, R_WRIST = 16, L_HIP = 23, R_HIP = 24;

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), ctx = overlay.getContext("2d");

const state = {
  facing: "user",
  running: false,
  landmarker: null,
  stream: null,
  // rep state machine: "off-bar" | "hang" | "pulling"
  phase: "off-bar",
  chinOver: false,
  maxBackAngle: 0,
  good: 0,
  bad: 0,
  smooth: null, // smoothed landmark positions
  settings: {
    maxBackAngle: 30,
    extensionAngle: 155,
    sound: true,
    voice: false,
  },
};

// ---------- persistence ----------
const today = new Date().toISOString().slice(0, 10);
function loadSaved() {
  try {
    const s = JSON.parse(localStorage.getItem("pullup-settings") || "{}");
    Object.assign(state.settings, s);
    const t = JSON.parse(localStorage.getItem("pullup-tally") || "{}");
    if (t.date === today) { state.good = t.good || 0; state.bad = t.bad || 0; }
  } catch {}
}
function saveTally() {
  localStorage.setItem("pullup-tally", JSON.stringify({ date: today, good: state.good, bad: state.bad }));
}
function saveSettings() {
  localStorage.setItem("pullup-settings", JSON.stringify(state.settings));
}

// ---------- audio ----------
let audioCtx = null;
function beep(freq, dur, type = "sine", gain = 0.25) {
  if (!state.settings.sound) return;
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume();
    const o = audioCtx.createOscillator(), g = audioCtx.createGain();
    o.type = type; o.frequency.value = freq;
    g.gain.setValueAtTime(gain, audioCtx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + dur);
    o.connect(g).connect(audioCtx.destination);
    o.start(); o.stop(audioCtx.currentTime + dur);
  } catch {}
}
function say(text) {
  if (!state.settings.voice || !window.speechSynthesis) return;
  const u = new SpeechSynthesisUtterance(text);
  u.rate = 1.1;
  speechSynthesis.speak(u);
}

// ---------- geometry ----------
function mid(a, b) { return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }; }

// Torso lean from vertical, in degrees. 0 = perfectly upright.
function backAngle(lm) {
  const sh = mid(lm[L_SHOULDER], lm[R_SHOULDER]);
  const hip = mid(lm[L_HIP], lm[R_HIP]);
  const dx = sh.x - hip.x, dy = sh.y - hip.y; // image coords: y grows downward
  const len = Math.hypot(dx, dy);
  if (len < 1e-6) return 0;
  return (Math.acos(Math.min(1, Math.max(-1, -dy / len))) * 180) / Math.PI;
}

// Interior angle at vertex b for points a-b-c, in degrees.
function jointAngle(a, b, c) {
  const v1 = { x: a.x - b.x, y: a.y - b.y }, v2 = { x: c.x - b.x, y: c.y - b.y };
  const d = v1.x * v2.x + v1.y * v2.y;
  const m = Math.hypot(v1.x, v1.y) * Math.hypot(v2.x, v2.y);
  if (m < 1e-6) return 180;
  return (Math.acos(Math.min(1, Math.max(-1, d / m))) * 180) / Math.PI;
}

function elbowAngle(lm) {
  const l = jointAngle(lm[L_SHOULDER], lm[L_ELBOW], lm[L_WRIST]);
  const r = jointAngle(lm[R_SHOULDER], lm[R_ELBOW], lm[R_WRIST]);
  return (l + r) / 2;
}

function visible(lm, indices, min = 0.5) {
  return indices.every((i) => (lm[i].visibility ?? 1) >= min);
}

// Exponential smoothing across frames to stop the counters jittering
function smoothLandmarks(lm) {
  const alpha = 0.5;
  if (!state.smooth || state.smooth.length !== lm.length) {
    state.smooth = lm.map((p) => ({ ...p }));
    return state.smooth;
  }
  for (let i = 0; i < lm.length; i++) {
    const s = state.smooth[i];
    s.x += alpha * (lm[i].x - s.x);
    s.y += alpha * (lm[i].y - s.y);
    s.visibility = lm[i].visibility;
  }
  return state.smooth;
}

// ---------- rep state machine ----------
const KEY_POINTS = [NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_HIP, R_HIP];

function updateReps(lm) {
  const hint = $("hint");

  if (!visible(lm, KEY_POINTS, 0.4)) {
    state.phase = "off-bar";
    hint.textContent = "Step back — I can't see your whole body";
    return { angle: null };
  }

  const wristY = (lm[L_WRIST].y + lm[R_WRIST].y) / 2;
  const earY = (lm[L_EAR].y + lm[R_EAR].y) / 2;
  const onBar = wristY < earY; // hands overhead = hanging on the bar
  const ext = elbowAngle(lm);
  const angle = backAngle(lm);
  const chinAboveHands = lm[NOSE].y < wristY;

  if (!onBar) {
    state.phase = "off-bar";
    hint.textContent = "Grab the bar to start";
    return { angle };
  }

  switch (state.phase) {
    case "off-bar":
      if (ext >= state.settings.extensionAngle) {
        state.phase = "hang";
        hint.textContent = "Ready — pull!";
      } else {
        hint.textContent = "Lower to a dead hang";
      }
      break;

    case "hang":
      if (ext < state.settings.extensionAngle - 10) {
        state.phase = "pulling";
        state.chinOver = false;
        state.maxBackAngle = angle;
      }
      break;

    case "pulling":
      state.maxBackAngle = Math.max(state.maxBackAngle, angle);
      if (chinAboveHands) state.chinOver = true;
      hint.textContent = state.chinOver ? "Chin over — lower with control" : "Pull — chin over the bar";

      if (ext >= state.settings.extensionAngle) {
        // back at full extension: score the rep
        if (state.chinOver) {
          if (state.maxBackAngle <= state.settings.maxBackAngle) {
            state.good++;
            flash("good");
            beep(880, 0.15); setTimeout(() => beep(1320, 0.2), 130);
            say(String(state.good));
            hint.textContent = `Good rep! Max lean ${Math.round(state.maxBackAngle)}°`;
          } else {
            state.bad++;
            flash("bad");
            beep(220, 0.35, "square", 0.18);
            say("too much swing");
            hint.textContent = `Too much swing — hit ${Math.round(state.maxBackAngle)}°`;
          }
          saveTally();
          renderTally();
        } else {
          beep(330, 0.2, "square", 0.12);
          hint.textContent = "No rep — chin didn't clear the bar";
        }
        state.phase = "hang";
      }
      break;
  }
  return { angle };
}

// ---------- UI ----------
function renderTally() {
  $("goodNum").textContent = state.good;
  $("badNum").textContent = state.bad;
}
function flash(kind) {
  const f = $("flash");
  f.className = `${kind} show`;
  requestAnimationFrame(() => requestAnimationFrame(() => f.classList.remove("show")));
}
function renderAngle(angle) {
  const box = $("angleBox"), num = $("angleNum");
  if (angle == null) { num.textContent = "–"; box.className = "counter"; return; }
  num.textContent = `${Math.round(angle)}°`;
  box.className = "counter " + (angle <= state.settings.maxBackAngle ? "ok" : "over");
}

const BONES = [
  [L_SHOULDER, R_SHOULDER], [L_SHOULDER, L_ELBOW], [L_ELBOW, L_WRIST],
  [R_SHOULDER, R_ELBOW], [R_ELBOW, R_WRIST], [L_SHOULDER, L_HIP],
  [R_SHOULDER, R_HIP], [L_HIP, R_HIP], [L_HIP, 25], [R_HIP, 26], [25, 27], [26, 28],
];

function drawSkeleton(lm, angle) {
  const w = overlay.width, h = overlay.height;
  ctx.clearRect(0, 0, w, h);
  if (!lm) return;
  const over = angle != null && angle > state.settings.maxBackAngle;
  ctx.lineWidth = 4;
  ctx.strokeStyle = over ? "rgba(248,113,113,0.9)" : "rgba(52,211,153,0.9)";
  ctx.lineCap = "round";
  for (const [a, b] of BONES) {
    if ((lm[a].visibility ?? 1) < 0.4 || (lm[b].visibility ?? 1) < 0.4) continue;
    ctx.beginPath();
    ctx.moveTo(lm[a].x * w, lm[a].y * h);
    ctx.lineTo(lm[b].x * w, lm[b].y * h);
    ctx.stroke();
  }
  // torso line emphasised
  const sh = mid(lm[L_SHOULDER], lm[R_SHOULDER]), hip = mid(lm[L_HIP], lm[R_HIP]);
  ctx.lineWidth = 7;
  ctx.beginPath();
  ctx.moveTo(sh.x * w, sh.y * h);
  ctx.lineTo(hip.x * w, hip.y * h);
  ctx.stroke();
}

// ---------- camera & main loop ----------
async function startCamera() {
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  state.stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: state.facing, width: { ideal: 1280 }, height: { ideal: 720 } },
  });
  video.srcObject = state.stream;
  await video.play();
  const mirror = state.facing === "user";
  video.classList.toggle("mirror", mirror);
  overlay.classList.toggle("mirror", mirror);
  overlay.width = video.videoWidth;
  overlay.height = video.videoHeight;
}

let lastVideoTime = -1;
function loop() {
  if (!state.running) return;
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const result = state.landmarker.detectForVideo(video, performance.now());
    if (result.landmarks && result.landmarks.length > 0) {
      const lm = smoothLandmarks(result.landmarks[0]);
      const { angle } = updateReps(lm);
      renderAngle(angle);
      drawSkeleton(lm, angle);
    } else {
      renderAngle(null);
      drawSkeleton(null);
      $("hint").textContent = "No one in frame";
    }
  }
  requestAnimationFrame(loop);
}

async function keepAwake() {
  try { await navigator.wakeLock?.request("screen"); } catch {}
}
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && state.running) keepAwake();
});

async function start() {
  const btn = $("startBtn");
  btn.disabled = true;
  btn.firstChild.textContent = "Loading model…";
  try {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    state.landmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numPoses: 1,
    });
    await startCamera();
  } catch (err) {
    btn.disabled = false;
    btn.firstChild.textContent = "Start workout";
    alert("Couldn't start: " + err.message + "\n\nCheck camera permission and internet connection (needed once to download the model).");
    return;
  }
  btn.hidden = true;
  $("hud").hidden = false;
  $("hint").hidden = false;
  $("controls").hidden = false;
  state.running = true;
  keepAwake();
  beep(660, 0.1); // unlock audio on this user gesture
  loop();
}

// ---------- controls ----------
$("startBtn").addEventListener("click", start);
$("flipBtn").addEventListener("click", async () => {
  state.facing = state.facing === "user" ? "environment" : "user";
  try { await startCamera(); } catch {}
});
$("resetBtn").addEventListener("click", () => {
  state.good = 0; state.bad = 0;
  saveTally(); renderTally();
  $("hint").textContent = "Counters reset";
});
$("settingsBtn").addEventListener("click", () => $("settings").classList.add("open"));
$("doneBtn").addEventListener("click", () => $("settings").classList.remove("open"));
$("settings").addEventListener("click", (e) => {
  if (e.target === $("settings")) $("settings").classList.remove("open");
});

const threshSlider = $("threshSlider"), extSlider = $("extSlider");
threshSlider.addEventListener("input", () => {
  state.settings.maxBackAngle = +threshSlider.value;
  $("threshVal").textContent = `${threshSlider.value}°`;
  saveSettings();
});
extSlider.addEventListener("input", () => {
  state.settings.extensionAngle = +extSlider.value;
  $("extVal").textContent = `${extSlider.value}°`;
  saveSettings();
});
$("soundToggle").addEventListener("change", (e) => { state.settings.sound = e.target.checked; saveSettings(); });
$("voiceToggle").addEventListener("change", (e) => { state.settings.voice = e.target.checked; saveSettings(); });

// ---------- init ----------
loadSaved();
renderTally();
threshSlider.value = state.settings.maxBackAngle;
$("threshVal").textContent = `${state.settings.maxBackAngle}°`;
extSlider.value = state.settings.extensionAngle;
$("extVal").textContent = `${state.settings.extensionAngle}°`;
$("soundToggle").checked = state.settings.sound;
$("voiceToggle").checked = state.settings.voice;

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("sw.js").catch(() => {});
}
