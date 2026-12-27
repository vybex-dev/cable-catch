import { SoundEngine } from "./audio.js";
import { RealisticScene } from "./scene.js";
import { drawTopDown, topdownPointerToDeck } from "./topdown.js";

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
  muteBtn: $("mute-btn"),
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
  playCard: $("play-card"),
  chkFairView: $("chk-fair-view"),
  playReadout: $("play-readout"),
  scorecard: $("scorecard"),
  splitDivider: $("split-divider"),
  splitLabels: $("split-labels"),
  labelLeft: $("label-left"),
  labelRight: $("label-right"),
  compareCard: $("compare-card"),
  cmpLeft: $("cmp-left-select"),
  cmpRight: $("cmp-right-select"),
  compareBody: $("compare-body"),
  ctrlSummary: $("ctrl-summary"),
  decideInputs: $("decide-inputs"),
  cmdBars: $("cmd-bars"),
  formulaBox: $("formula-box"),
  rewardBox: $("reward-box"),
  controllerLabel: $("controller-label"),
  ctrlRows: Array.from(document.querySelectorAll(".ctrl-row")),
};

const CONTROLLER_EXPLANATIONS = {
  ours_seed2: "2x256 tanh PPO policy trained 4.92M calm steps; maps 35 normalized obs to 4 cable accelerations.",
  ours_seed2_early: "Early PPO checkpoint (update 10): still exploring cable travel before reliable catches.",
  ours_seed2_middle: "Mid-training PPO checkpoint (update 45): catches ~50% while refining touchdown timing.",
  predictive: "PD tracker steering cables to predicted booster axis at t_lead = min(t_impact, 0.25 s) with height-tapered clearance.",
  human: "Your mouse moves catch center (cx, cy); W/S widens or narrows opening under identical +/-3 m/s, +/-3 m/s^2 limits.",
};

const state = {
  ready: false,
  mode: "watch",
  geometry: null,
  presets: null,
  controllers: [],
  playing: true,
  speed: 1.0,
  seed: 0,
  preset: "calm",
  controllerId: "ours_seed2",
  compareLeft: "ours_seed2",
  compareRight: "predictive",
  latestEnv: null,
  latestEnvs: [],
  stepInFlight: false,
  simAcc: 0,
  lastFrameTime: null,
  fpsFrames: 0,
  fpsLastSample: performance.now(),
  fpsValue: 0,
  cumReward: { shaping: 0, hook_event: 0, end: 0, overload: 0, action_smooth: 0 },
  fairView: false,
  usedSlowMo: false,
  roundRecorded: false,
  humanTarget: { cx: 0, cy: 0, gap: 6.0 },
  keysDown: new Set(),
  scores: [],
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
const sound = new SoundEngine();
const worker = new Worker("sim_worker.js", { type: "module" });

function buildCmdRows() {
  const rows = CABLE_NAMES.map((name, idx) => {
    const row = document.createElement("div");
    row.className = "cmd-row";
    const lbl = document.createElement("span");
    lbl.textContent = name;
    const track = document.createElement("div");
    track.className = "cmd-track";
    const fill = document.createElement("div");
    fill.className = "cmd-fill";
    fill.id = `cmd-fill-${idx}`;
    track.appendChild(fill);
    const val = document.createElement("span");
    val.id = `cmd-val-${idx}`;
    val.style.textAlign = "right";
    val.textContent = "+0.00";
    row.append(lbl, track, val);
    return row;
  });
  ui.cmdBars.replaceChildren(...rows);
}

function kvItem(label, value) {
  const box = document.createElement("div");
  box.className = "decide-kv";
  const s = document.createElement("span");
  s.textContent = label;
  const strong = document.createElement("strong");
  strong.textContent = value;
  box.append(s, strong);
  return box;
}

function updateHowItDecides(env) {
  if (!env || !state.geometry) return;
  const g = state.geometry;
  const obs = env.obs || [];
  const ctrlId = env.controller || state.controllerId;
  ui.ctrlSummary.textContent = CONTROLLER_EXPLANATIONS[ctrlId] || "Learned neural controller running in NumPy.";

  const pred = env.predictedPlane || [0, 0, 0];
  const rollRad = Math.atan2(obs[8] ?? 0, obs[9] ?? 1);
  const inputs = [
    ["Hook Pos", `${(obs[0] ?? 0).toFixed(2)}, ${(obs[1] ?? 0).toFixed(2)}, ${(obs[2] ?? 0).toFixed(1)} m`],
    ["Hook Vel", `${(obs[3] ?? 0).toFixed(2)}, ${(obs[4] ?? 0).toFixed(2)}, ${(obs[5] ?? 0).toFixed(2)} m/s`],
    ["Tilt / Roll", `${((obs[6] ?? 0) * 57.3).toFixed(1)}°, ${((obs[7] ?? 0) * 57.3).toFixed(1)}° / ${(rollRad * 57.3).toFixed(1)}°`],
    ["Ship R/P/H", `${((obs[13] ?? 0) * 57.3).toFixed(1)}°, ${((obs[14] ?? 0) * 57.3).toFixed(1)}°, ${(obs[15] ?? 0).toFixed(2)} m`],
    ["Pred Cross", `(${pred[0].toFixed(2)}, ${pred[1].toFixed(2)}) m @ ${pred[2].toFixed(2)} s`],
    ["Axis Now", `(${env.axisAtPlane[0].toFixed(2)}, ${env.axisAtPlane[1].toFixed(2)}) m`],
  ];
  ui.decideInputs.replaceChildren(...inputs.map(([k, v]) => kvItem(k, v)));

  const acts = env.actions || [0, 0, 0, 0];
  for (let i = 0; i < 4; i++) {
    const a = Math.max(-1, Math.min(1, acts[i] ?? 0));
    const fill = $(`cmd-fill-${i}`);
    if (a >= 0) {
      fill.style.left = "50%";
      fill.style.width = `${a * 50}%`;
      fill.style.background = "var(--accent)";
    } else {
      fill.style.left = `${50 + a * 50}%`;
      fill.style.width = `${-a * 50}%`;
      fill.style.background = "var(--cable)";
    }
    $(`cmd-val-${i}`).textContent = `${a >= 0 ? "+" : ""}${a.toFixed(2)}`;
  }

  // Clearance & Hook load formula readouts with current numbers
  const [cx, cy] = env.axisAtPlane;
  let focusIdx = 0;
  let maxLoad = -1;
  for (let i = 0; i < 4; i++) {
    if (env.tensions[i] > maxLoad) {
      maxLoad = env.tensions[i];
      focusIdx = i;
    }
  }
  const [nx, ny] = OUTWARD[focusIdx];
  const dFocus = env.cables[focusIdx] - (nx * cx + ny * cy);
  const winMax = g.hook_tip_radius * Math.cos(rollRad);
  const kKn = (g.stiffness ?? 250000) / 1000;
  const cKn = (g.damping ?? 67000) / 1000;
  const delta = Math.max(0, (env.hookDepths?.[focusIdx]) ?? 0);
  const vz = (env.hookRelVz?.[focusIdx]) ?? 0;
  const springKn = env.engaged[focusIdx] ? Math.max(0, kKn * delta - cKn * vz) : 0;

  ui.formulaBox.textContent =
    `Clearance (${CABLE_NAMES[focusIdx]}): d = c - n·axis = ${env.cables[focusIdx].toFixed(2)} - (${(nx * cx + ny * cy).toFixed(2)}) = ${dFocus.toFixed(2)} m\n` +
    `Window: ${g.radius.toFixed(1)} <= d <= ${winMax.toFixed(2)} m  |  Hook tip: ${g.hook_tip_radius.toFixed(1)}*cos(${(rollRad * 57.3).toFixed(0)}°)\n` +
    `Load (${CABLE_NAMES[focusIdx]}): F = max(0, k*δ - c*v_z) = ${kKn.toFixed(0)}*${delta.toFixed(3)} - ${cKn.toFixed(0)}*(${vz.toFixed(2)}) = ${springKn.toFixed(1)} kN (limit ${(g.load_limit / 1000).toFixed(0)} kN)`;

  const rt = env.rewardTerms || {};
  const rewPairs = [
    ["shaping", `${(rt.shaping ?? 0).toFixed(3)} / ${state.cumReward.shaping.toFixed(2)}`],
    ["hook_event", `${(rt.hook_event ?? 0).toFixed(2)} / ${state.cumReward.hook_event.toFixed(1)}`],
    ["end", `${(rt.end ?? 0).toFixed(1)} / ${state.cumReward.end.toFixed(1)}`],
    ["overload", `${(rt.overload ?? 0).toFixed(3)} / ${state.cumReward.overload.toFixed(2)}`],
    ["smooth", `${(rt.action_smooth ?? 0).toFixed(3)} / ${state.cumReward.action_smooth.toFixed(2)}`],
    ["critic V(s)", env.value !== null && env.value !== undefined ? env.value.toFixed(2) : "—"],
  ];
  ui.rewardBox.replaceChildren(...rewPairs.map(([k, v]) => kvItem(k, v)));
}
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
  state.controllers = controllers;
  const fill = (sel, val) => {
    sel.replaceChildren(...controllers.map((c) => new Option(c.label, c.id)));
    sel.value = val;
  };
  fill(ui.controller, state.controllerId);
  fill(ui.cmpLeft, state.compareLeft);
  fill(ui.cmpRight, state.compareRight);
}

function controllerLabel(id) {
  return state.controllers.find((c) => c.id === id)?.label ?? id;
}

function allEnvsEnded() {
  return state.latestEnvs.length > 0 && state.latestEnvs.every((e) => e.outcome !== 0);
}

function syncPlayButton() {
  if (!state.ready) {
    ui.playBtn.textContent = "Pause";
    ui.playBtn.disabled = true;
    return;
  }
  const ended = allEnvsEnded();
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

function activeControllers() {
  if (state.mode === "play") {
    return ["human", state.controllerId];
  }
  if (state.mode === "compare") {
    return [state.compareLeft, state.compareRight];
  }
  return [state.controllerId];
}

function updateCompareTable(e0, e1) {
  if (!e0 || !e1) return;
  const fmtSettle = (e) => (e.settleTime !== null && e.settleTime !== undefined ? `${e.settleTime.toFixed(2)} s` : "—");
  const rows = [
    ["Status", e0.outcomeName.toUpperCase(), e1.outcomeName.toUpperCase()],
    ["Hooks", `${e0.engaged.filter(Boolean).length}/4`, `${e1.engaged.filter(Boolean).length}/4`],
    ["Peak Load", `${e0.peakLoad.toFixed(1)} kN`, `${e1.peakLoad.toFixed(1)} kN`],
    ["Offset", `${e0.finalOffset.toFixed(2)} m`, `${e1.finalOffset.toFixed(2)} m`],
    ["Settle", fmtSettle(e0), fmtSettle(e1)],
    ["Effort", `${e0.cableEffort.toFixed(2)}`, `${e1.cableEffort.toFixed(2)}`],
  ].map(([k, a, b]) => {
    const tr = document.createElement("tr");
    for (const txt of [k, a, b]) {
      const td = document.createElement("td");
      td.textContent = txt;
      tr.appendChild(td);
    }
    return tr;
  });
  ui.compareBody.replaceChildren(...rows);
}

function renderScorecard() {
  const rows = state.scores.map((s) => {
    const row = document.createElement("div");
    row.className = "score-row";
    const left = document.createElement("span");
    left.textContent = `#${s.seed} ${s.preset} | You: ${s.youOutcome} (${s.youPeak}kN) vs AI: ${s.aiOutcome} (${s.aiPeak}kN)`;
    const right = document.createElement("span");
    const tags = [s.fairView ? "Fair" : "True", s.slowMo ? "Slow-mo" : "1x+"];
    right.textContent = tags.join("·");
    row.append(left, right);
    return row;
  });
  ui.scorecard.replaceChildren(...rows);
}

function startScenario(seed) {
  if (!state.ready) return;
  state.seed = Math.max(0, Math.floor(Number(seed) || 0));
  ui.seed.value = String(state.seed);
  ui.preset.value = state.preset;
  state.playing = true;
  state.simAcc = 0;
  state.stepInFlight = false;
  state.latestEnv = null;
  state.latestEnvs = [];
  state.cumReward = { shaping: 0, hook_event: 0, end: 0, overload: 0, action_smooth: 0 };
  state.roundRecorded = false;
  sound.resetScenario();
  state.usedSlowMo = state.speed < 1.0;
  state.humanTarget = { cx: 0, cy: 0, gap: 6.0 };
  ui.playReadout.textContent = `Target: (0.00, 0.00) m · Opening ±6.00 m`;

  const ctrls = activeControllers();
  const isSplit = ctrls.length > 1;
  ui.splitDivider.hidden = !isSplit;
  ui.splitLabels.hidden = !isSplit;
  if (scene3d) {
    scene3d.setSplitMode(isSplit);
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
    controllers: ctrls,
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
    state.latestEnvs = data.envs;
    const env = data.envs[0];
    if (env?.rewardTerms) {
      for (const k of Object.keys(state.cumReward)) {
        state.cumReward[k] += env.rewardTerms[k] ?? 0;
      }
    }
    updateTelemetry(env);
    updateHowItDecides(env);
    const waveWind = state.mode === "break"
      ? { heave: state.breakCfg.heave, windSpeed: state.breakCfg.meanWind }
      : { heave: state.presets?.[state.preset]?.heave ?? 0, windSpeed: state.presets?.[state.preset]?.mean_wind ?? 0 };
    sound.update(env, { playing: state.playing, ...waveWind });
    if (scene3d) {
      scene3d.update(data.envs, {
        fairView: state.mode === "play" && state.fairView,
        humanTarget: state.mode === "play" ? state.humanTarget : null,
      });
    }
    drawTopDown(ui.topdownCanvas, env, state.geometry, {
      fairView: state.mode === "play" && state.fairView,
      humanTarget: state.mode === "play" ? state.humanTarget : null,
    });
    if (data.envs.length > 1) {
      const e0 = data.envs[0];
      const e1 = data.envs[1];
      const name0 = state.mode === "play" ? "YOU" : controllerLabel(e0.controller);
      const name1 = state.mode === "play" ? "AI" : controllerLabel(e1.controller);
      ui.labelLeft.textContent = `${name0} · ${e0.outcome === 0 ? `${e0.engaged.filter(Boolean).length}/4` : e0.outcomeName.toUpperCase()}`;
      ui.labelRight.textContent = `${name1} · ${e1.outcome === 0 ? `${e1.engaged.filter(Boolean).length}/4` : e1.outcomeName.toUpperCase()}`;
      if (state.mode === "compare") {
        updateCompareTable(e0, e1);
      }
    }
    if (data.allDone) {
      state.playing = false;
      if (state.mode === "play" && !state.roundRecorded && data.envs.length >= 2) {
        state.roundRecorded = true;
        state.scores.unshift({
          seed: state.seed,
          preset: state.preset,
          youOutcome: data.envs[0].outcomeName,
          youPeak: data.envs[0].peakLoad.toFixed(0),
          aiOutcome: data.envs[1].outcomeName,
          aiPeak: data.envs[1].peakLoad.toFixed(0),
          fairView: state.fairView,
          slowMo: state.usedSlowMo,
        });
        state.scores = state.scores.slice(0, 10);
        renderScorecard();
      }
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

  if (state.mode === "play" && state.ready && state.playing) {
    const gapRate = 5.5;
    if (state.keysDown.has("KeyW") || state.keysDown.has("ArrowUp") || state.keysDown.has("Equal")) {
      state.humanTarget.gap = Math.min(10.0, state.humanTarget.gap + gapRate * dt);
    }
    if (state.keysDown.has("KeyS") || state.keysDown.has("ArrowDown") || state.keysDown.has("Minus")) {
      state.humanTarget.gap = Math.max(1.2, state.humanTarget.gap - gapRate * dt);
    }
    ui.playReadout.textContent = `Target: (${state.humanTarget.cx.toFixed(2)}, ${state.humanTarget.cy.toFixed(2)}) m · Opening ±${state.humanTarget.gap.toFixed(2)} m`;
  }

  const anyRunning = state.latestEnvs.some((e) => e.outcome === 0);
  if (state.ready && state.playing && anyRunning) {
    if (state.speed < 1.0) state.usedSlowMo = true;
    const dtCtrl = state.geometry.dt_ctrl;
    state.simAcc = Math.min(state.simAcc + dt * state.speed, dtCtrl * 3);
    if (state.simAcc >= dtCtrl && !state.stepInFlight) {
      state.simAcc -= dtCtrl;
      state.stepInFlight = true;
      worker.postMessage({
        type: "step",
        humanInput: state.mode === "play" ? state.humanTarget : null,
      });
    }
  }

  if (scene3d) {
    const simActive = state.ready && state.playing && anyRunning;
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
  if (!state.ready || allEnvsEnded()) return;
  state.playing = !state.playing;
  syncPlayButton();
  if (state.latestEnv) {
    sound.update(state.latestEnv, { playing: state.playing });
  }
});

ui.speedBtn.addEventListener("click", () => {
  const next = { 1: 0.25, 0.25: 0.5, 0.5: 2, 2: 1 };
  state.speed = next[state.speed] ?? 1;
  ui.speedBtn.textContent = `Speed ${state.speed}x`;
});

function syncAudioNow() {
  if (!state.latestEnv) return;
  const waveWind = state.mode === "break"
    ? { heave: state.breakCfg.heave, windSpeed: state.breakCfg.meanWind }
    : { heave: state.presets?.[state.preset]?.heave ?? 0, windSpeed: state.presets?.[state.preset]?.mean_wind ?? 0 };
  sound.update(state.latestEnv, { playing: state.playing, ...waveWind });
}

function tryUnlockAudio() {
  const running = sound.unlock(syncAudioNow);
  if (running) syncAudioNow();
}

ui.muteBtn.addEventListener("click", () => {
  tryUnlockAudio();
  const nextMuted = !sound.muted;
  sound.setMuted(nextMuted);
  ui.muteBtn.setAttribute("aria-pressed", String(nextMuted));
  ui.muteBtn.textContent = nextMuted ? "Muted" : "Sound On";
});

tryUnlockAudio();
for (const evName of ["pointerdown", "keydown"]) {
  window.addEventListener(evName, tryUnlockAudio);
}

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
    ui.playCard.hidden = state.mode !== "play";
    ui.compareCard.hidden = state.mode !== "compare";
    if (state.mode === "break") ui.breakCard.open = true;
    if (state.mode === "play") ui.playCard.open = true;
    if (state.mode === "compare") ui.compareCard.open = true;
    for (const el of ui.ctrlRows) {
      el.hidden = state.mode === "compare";
    }
    ui.controllerLabel.textContent = state.mode === "play" ? "AI Opponent" : "Controller";
    if (state.mode === "break") {
      syncBreakInputsFromPreset(state.preset);
    }
    startScenario(state.seed);
  });
}

ui.cmpLeft.addEventListener("change", (e) => {
  state.compareLeft = e.target.value;
  if (state.mode === "compare") startScenario(state.seed);
});

ui.cmpRight.addEventListener("change", (e) => {
  state.compareRight = e.target.value;
  if (state.mode === "compare") startScenario(state.seed);
});

ui.chkFairView.addEventListener("change", () => {
  state.fairView = ui.chkFairView.checked;
});

ui.sceneCanvas.addEventListener("pointermove", (e) => {
  if (state.mode !== "play" || !scene3d) return;
  const pt = scene3d.screenToCablePlane(e.clientX, e.clientY);
  if (pt) {
    state.humanTarget.cx = pt.cx;
    state.humanTarget.cy = pt.cy;
  }
});

ui.topdownCanvas.addEventListener("pointermove", (e) => {
  if (state.mode !== "play") return;
  const pt = topdownPointerToDeck(ui.topdownCanvas, e.clientX, e.clientY);
  if (pt) {
    state.humanTarget.cx = pt.cx;
    state.humanTarget.cy = pt.cy;
  }
});

window.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
  state.keysDown.add(e.code);
});

window.addEventListener("keyup", (e) => {
  state.keysDown.delete(e.code);
});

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
buildCmdRows();
setControlsEnabled(false);
worker.postMessage({ type: "init", base: PYODIDE_BASE });
requestAnimationFrame(loop);
