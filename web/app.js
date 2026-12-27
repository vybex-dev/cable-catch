import { RealisticScene } from "./scene.js";
import { drawTopDown } from "./topdown.js";

const PYODIDE_BASE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const CABLE_NAMES = ["+x", "-x", "+y", "-y"];
const OUTWARD = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
];

const $ = (id) => document.getElementById(id);

const ui = {
  loader: $("loader"),
  loaderMsg: $("loader-msg"),
  loaderFill: $("loader-fill"),
  statusPill: $("status-pill"),
  clock: $("clock"),
  fps: $("fps"),
  facts: $("facts"),
  preset: $("preset-select"),
  controller: $("controller-select"),
  seed: $("seed-input"),
  newCatchBtn: $("new-catch-btn"),
  replayBtn: $("replay-btn"),
  playBtn: $("play-btn"),
  speedBtn: $("speed-btn"),
  sceneCanvas: $("scene-canvas"),
  topdownCanvas: $("topdown-canvas"),
  cablesBody: $("cables-body"),
  camButtons: Array.from(document.querySelectorAll("[data-cam]")),
  modeButtons: Array.from(document.querySelectorAll("[data-mode]")),
  breakCard: $("break-card"),
  slHeave: $("sl-heave"),
  slRoll: $("sl-roll"),
  slPitch: $("sl-pitch"),
  slWind: $("sl-wind"),
  slDelay: $("sl-delay"),
  valHeave: $("val-heave"),
  valRoll: $("val-roll"),
  valPitch: $("val-pitch"),
  valWind: $("val-wind"),
  valDelay: $("val-delay"),
  chkNoise: $("chk-noise"),
  chkDropout: $("chk-dropout"),
  faultSelects: Array.from(document.querySelectorAll("[data-fault-cable]")),
  btnBlackout: $("btn-blackout"),
  btnClearFaults: $("btn-clear-faults"),
};

const state = {
  ready: false,
  mode: "watch",
  geometry: null,
  presets: null,
  playing: true,
  speed: 1.0,
  seed: 0,
  preset: "calm",
  controllerId: "ours_seed2",
  latestEnv: null,
  stepInFlight: false,
  simAcc: 0,
  lastFrameTime: null,
  fpsFrames: 0,
  fpsLastSample: performance.now(),
  fpsValue: 0,
  breakCfg: {
    heave: 0,
    rollDeg: 0,
    pitchDeg: 0,
    meanWind: 0,
    delaySeconds: 0,
    noiseEnabled: true,
    dropoutEnabled: false,
    cableFaults: [0, 0, 0, 0],
  },
};

let scene3d = null;
const worker = new Worker("sim_worker.js", { type: "module" });

function buildCableRows() {
  const rows = CABLE_NAMES.map((name, idx) => {
    const tr = document.createElement("tr");
    const tdName = document.createElement("td");
    tdName.textContent = name;

    const tdDist = document.createElement("td");
    tdDist.className = "num";
    tdDist.id = `dist-${idx}`;
    tdDist.textContent = "—";

    const tdLoad = document.createElement("td");
    const bar = document.createElement("div");
    bar.className = "load-bar";
    const fill = document.createElement("i");
    fill.id = `load-bar-${idx}`;
    bar.appendChild(fill);
    const val = document.createElement("span");
    val.className = "num";
    val.id = `load-val-${idx}`;
    val.textContent = "0 kN";
    tdLoad.append(bar, val);

    tr.append(tdName, tdDist, tdLoad);
    return tr;
  });
  ui.cablesBody.replaceChildren(...rows);
}

function populateControllers(controllers) {
  const options = controllers.map((c) => new Option(c.label, c.id));
  ui.controller.replaceChildren(...options);
  ui.controller.value = state.controllerId;
}

function syncPlayButton() {
  if (!state.ready) {
    ui.playBtn.textContent = "Pause";
    ui.playBtn.disabled = true;
    return;
  }
  const ended = Boolean(state.latestEnv && state.latestEnv.outcome !== 0);
  ui.playBtn.disabled = ended;
  ui.playBtn.textContent = state.playing && !ended ? "Pause" : "Play";
}

function setControlsEnabled(enabled) {
  for (const el of [ui.preset, ui.controller, ui.seed, ui.newCatchBtn, ui.replayBtn, ui.playBtn, ui.speedBtn]) {
    el.disabled = !enabled;
  }
  if (enabled) syncPlayButton();
}

function syncBreakInputsFromPreset(presetName) {
  const p = state.presets?.[presetName];
  if (!p) return;
  state.breakCfg.heave = p.heave;
  state.breakCfg.rollDeg = p.roll_deg;
  state.breakCfg.pitchDeg = p.pitch_deg;
  state.breakCfg.meanWind = p.mean_wind;
  state.breakCfg.noiseEnabled = true;
  state.breakCfg.delaySeconds = presetName === "calm" ? 0 : 0.15;
  renderBreakControls();
}

function renderBreakControls() {
  const b = state.breakCfg;
  ui.slHeave.value = String(b.heave);
  ui.slRoll.value = String(b.rollDeg);
  ui.slPitch.value = String(b.pitchDeg);
  ui.slWind.value = String(b.meanWind);
  ui.slDelay.value = String(Math.round(b.delaySeconds * 1000));
  ui.valHeave.textContent = `${b.heave.toFixed(1)} m`;
  ui.valRoll.textContent = `${b.rollDeg.toFixed(1)}°`;
  ui.valPitch.textContent = `${b.pitchDeg.toFixed(1)}°`;
  ui.valWind.textContent = `${b.meanWind.toFixed(0)} m/s`;
  ui.valDelay.textContent = `${Math.round(b.delaySeconds * 1000)} ms`;
  ui.chkNoise.checked = b.noiseEnabled;
  ui.chkDropout.checked = b.dropoutEnabled;
  ui.faultSelects.forEach((sel, i) => {
    sel.value = String(b.cableFaults[i]);
  });
}

function startScenario(seed) {
  if (!state.ready) return;
  state.seed = Math.max(0, Math.floor(Number(seed) || 0));
  ui.seed.value = String(state.seed);
  ui.preset.value = state.preset;
  state.playing = true;
  state.simAcc = 0;
  state.stepInFlight = false;
  if (scene3d) {
    if (state.mode === "break") {
      scene3d.setWaveParams(state.breakCfg.heave, state.breakCfg.meanWind);
    } else {
      scene3d.setSeaPreset(state.preset);
    }
  }
  syncPlayButton();
  const overrides = state.mode === "break" ? { ...state.breakCfg } : {};
  worker.postMessage({
    type: "reset",
    seed: state.seed,
    preset: state.preset,
    controllers: [state.controllerId],
    overrides,
  });
}

function updateTelemetry(env) {
  state.latestEnv = env;
  const g = state.geometry;
  if (!env || !g) return;

  const limitKn = g.load_limit / 1000;
  const [cx, cy, spans] = env.axisAtPlane;

  for (let i = 0; i < 4; i++) {
    const [nx, ny] = OUTWARD[i];
    const d = env.cables[i] - (nx * cx + ny * cy);
    const tip = env.hookTipsDeck[i];
    const reach = nx * (tip[0] - cx) + ny * (tip[1] - cy);
    const word = d < g.radius ? (spans ? "body" : "inside") : d <= reach ? "window" : "wide";

    const distEl = $(`dist-${i}`);
    distEl.textContent = `${d.toFixed(2)} m · ${word}`;
    distEl.style.color = d < g.radius && spans ? "var(--bad)" : env.engaged[i] ? "var(--ok)" : "";

    const loadKn = env.tensions[i];
    const barEl = $(`load-bar-${i}`);
    barEl.style.width = `${Math.min(100, (loadKn / limitKn) * 100)}%`;
    barEl.style.background = loadKn > limitKn * 0.8 ? "var(--bad)" : env.engaged[i] ? "var(--ok)" : "var(--accent)";
    $(`load-val-${i}`).textContent = `${loadKn.toFixed(0)} kN`;
  }

  const engagedCount = env.engaged.filter(Boolean).length;
  if (env.outcome !== 0) {
    const label = env.outcomeName.toUpperCase();
    ui.statusPill.textContent = `${label} · ${env.t.toFixed(2)} s`;
    ui.statusPill.dataset.tone = env.outcome === 1 ? "ok" : "bad";
  } else if (engagedCount === 4) {
    ui.statusPill.textContent = "4/4 HOOKS ENGAGED · SETTLING";
    ui.statusPill.dataset.tone = "ok";
  } else if (engagedCount > 0) {
    ui.statusPill.textContent = `${engagedCount}/4 HOOKS ENGAGED`;
    ui.statusPill.dataset.tone = "";
  } else {
    ui.statusPill.textContent = "DESCENDING";
    ui.statusPill.dataset.tone = "";
  }

  ui.clock.textContent = `t = ${env.t.toFixed(2)} s`;
  const sink = Math.max(0, -env.vel[2]);
  const valStr = env.value !== null && env.value !== undefined ? ` · V=${env.value.toFixed(2)}` : "";
  ui.facts.textContent =
    `Hooks ${Math.abs(env.hookHeight).toFixed(1)} m ${env.hookHeight < 0 ? "below" : "above"} plane · ` +
    `Sink ${sink.toFixed(2)} m/s · Peak ${env.peakLoad.toFixed(0)} kN · Engine ${env.engineOn ? "ON" : "OFF"}${valStr}`;
}

worker.onerror = (err) => {
  ui.loader.hidden = false;
  ui.loaderMsg.textContent = `Worker failed: ${err.message}`;
};

worker.onmessage = ({ data }) => {
  if (data.type === "status") {
    ui.loaderMsg.textContent = data.message;
    ui.loaderFill.style.width = `${Math.round((data.progress ?? 0) * 100)}%`;
    return;
  }

  if (data.type === "error") {
    ui.loader.hidden = false;
    ui.loaderMsg.textContent = `Error: ${data.message}`;
    state.playing = false;
    state.stepInFlight = false;
    return;
  }

  if (data.type === "ready") {
    state.geometry = data.geometry;
    state.presets = data.presets;
    state.ready = true;
    syncBreakInputsFromPreset(state.preset);
    populateControllers(data.controllers);
    scene3d = new RealisticScene(ui.sceneCanvas, data.geometry);
    scene3d.setSeaPreset(state.preset);
    window.addEventListener("resize", () => scene3d.resize());
    ui.loader.hidden = true;
    setControlsEnabled(true);
    startScenario(state.seed);
    return;
  }

  if (data.type === "state") {
    state.stepInFlight = false;
    const env = data.envs[0];
    updateTelemetry(env);
    if (scene3d) scene3d.update(env);
    drawTopDown(ui.topdownCanvas, env, state.geometry);
    if (data.allDone) {
      state.playing = false;
    }
    syncPlayButton();
    return;
  }

  if (data.type === "done") {
    state.stepInFlight = false;
    state.playing = false;
    syncPlayButton();
  }
};

function loop(now) {
  if (state.lastFrameTime === null) state.lastFrameTime = now;
  const dt = Math.min(0.1, (now - state.lastFrameTime) / 1000);
  state.lastFrameTime = now;

  state.fpsFrames += 1;
  if (now - state.fpsLastSample >= 500) {
    state.fpsValue = Math.round((state.fpsFrames * 1000) / (now - state.fpsLastSample));
    state.fpsFrames = 0;
    state.fpsLastSample = now;
    ui.fps.textContent = `${state.fpsValue} FPS`;
  }

  if (state.ready && state.playing && state.latestEnv?.outcome === 0) {
    const dtCtrl = state.geometry.dt_ctrl;
    state.simAcc = Math.min(state.simAcc + dt * state.speed, dtCtrl * 3);
    if (state.simAcc >= dtCtrl && !state.stepInFlight) {
      state.simAcc -= dtCtrl;
      state.stepInFlight = true;
      worker.postMessage({ type: "step" });
    }
  }

  if (scene3d) {
    const simActive = state.ready && state.playing && state.latestEnv?.outcome === 0;
    scene3d.render(dt * (simActive ? state.speed : 1), simActive);
  }
  requestAnimationFrame(loop);
}

ui.newCatchBtn.addEventListener("click", () => {
  const nextSeed = (state.seed + 1) % 100000;
  startScenario(nextSeed);
});

ui.replayBtn.addEventListener("click", () => {
  startScenario(state.seed);
});

ui.playBtn.addEventListener("click", () => {
  if (!state.ready || (state.latestEnv && state.latestEnv.outcome !== 0)) return;
  state.playing = !state.playing;
  syncPlayButton();
});

ui.speedBtn.addEventListener("click", () => {
  const next = { 1: 0.25, 0.25: 0.5, 0.5: 2, 2: 1 };
  state.speed = next[state.speed] ?? 1;
  ui.speedBtn.textContent = `Speed ${state.speed}x`;
});

ui.preset.addEventListener("change", (e) => {
  state.preset = e.target.value;
  if (state.mode === "break") syncBreakInputsFromPreset(state.preset);
  startScenario(state.seed);
});

for (const btn of ui.modeButtons) {
  btn.addEventListener("click", () => {
    if (btn.disabled) return;
    state.mode = btn.dataset.mode;
    for (const b of ui.modeButtons) {
      b.setAttribute("aria-pressed", String(b === btn));
    }
    ui.breakCard.hidden = state.mode !== "break";
    if (state.mode === "break") {
      syncBreakInputsFromPreset(state.preset);
    }
    startScenario(state.seed);
  });
}

function sendLiveFault(payload) {
  if (!state.ready) return;
  worker.postMessage({ type: "fault", ...payload });
}

for (const [el, key] of [
  [ui.slHeave, "heave"],
  [ui.slRoll, "rollDeg"],
  [ui.slPitch, "pitchDeg"],
  [ui.slWind, "meanWind"],
]) {
  el.addEventListener("input", () => {
    state.breakCfg[key] = Number(el.value);
    renderBreakControls();
    if (scene3d) scene3d.setWaveParams(state.breakCfg.heave, state.breakCfg.meanWind);
    sendLiveFault({ [key]: state.breakCfg[key] });
  });
}

ui.slDelay.addEventListener("input", () => {
  state.breakCfg.delaySeconds = Number(ui.slDelay.value) / 1000;
  renderBreakControls();
  sendLiveFault({ delaySeconds: state.breakCfg.delaySeconds });
});

ui.chkNoise.addEventListener("change", () => {
  state.breakCfg.noiseEnabled = ui.chkNoise.checked;
  sendLiveFault({ noiseEnabled: state.breakCfg.noiseEnabled });
});

ui.chkDropout.addEventListener("change", () => {
  state.breakCfg.dropoutEnabled = ui.chkDropout.checked;
  sendLiveFault({ dropoutEnabled: state.breakCfg.dropoutEnabled });
});

ui.faultSelects.forEach((sel, idx) => {
  sel.addEventListener("change", () => {
    const ft = Number(sel.value);
    state.breakCfg.cableFaults[idx] = ft;
    sendLiveFault({ cableIndex: idx, faultType: ft, allEnvs: true });
  });
});

ui.btnBlackout.addEventListener("click", () => {
  sendLiveFault({ blackoutSeconds: 1.0 });
});

ui.btnClearFaults.addEventListener("click", () => {
  state.breakCfg.cableFaults = [0, 0, 0, 0];
  state.breakCfg.delaySeconds = 0;
  state.breakCfg.dropoutEnabled = false;
  renderBreakControls();
  for (let i = 0; i < 4; i++) {
    sendLiveFault({ cableIndex: i, faultType: 0, allEnvs: true });
  }
  sendLiveFault({ delaySeconds: 0, dropoutEnabled: false });
});

ui.controller.addEventListener("change", (e) => {
  state.controllerId = e.target.value;
  startScenario(state.seed);
});

ui.seed.addEventListener("change", (e) => {
  startScenario(e.target.value);
});

for (const btn of ui.camButtons) {
  btn.addEventListener("click", () => {
    if (scene3d) scene3d.setCameraPreset(btn.dataset.cam);
    for (const b of ui.camButtons) {
      b.setAttribute("aria-pressed", String(b === btn));
    }
  });
}

ui.preset.value = state.preset;
buildCableRows();
setControlsEnabled(false);
worker.postMessage({ type: "init", base: PYODIDE_BASE });
requestAnimationFrame(loop);
