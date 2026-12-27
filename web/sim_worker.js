// Web Worker running sim/, env/core.py, baselines/predictive.py, and .npz policy inference in Pyodide.
const PY_FILES = [
  "configs/physics.toml",
  "sim/__init__.py",
  "sim/config.py",
  "sim/quat.py",
  "sim/state.py",
  "sim/deck.py",
  "sim/booster.py",
  "sim/autopilot.py",
  "sim/cables.py",
  "sim/contact.py",
  "sim/scenarios.py",
  "sim/wind.py",
  "sim/sensors.py",
  "sim/world.py",
  "env/__init__.py",
  "env/core.py",
  "baselines/__init__.py",
  "baselines/oracle.py",
  "baselines/predictive.py",
  "baselines/static.py",
];

let py = null;
let initialized = false;

const BRIDGE_PY = `
import json
import numpy as np
from sim import contact, deck as deck_module, quat
from sim.config import load_config
from sim.state import CAUGHT, OUTCOME_NAMES, OUTWARD, RUNNING
from env.core import CableCatchVecEnv, condition_kwargs
from baselines.predictive import PredictiveController

_cfg = load_config()
_weights = {}
_predictive = PredictiveController(_cfg)
_vec = None
_obs = None
_controllers = ["ours_seed2"]
_done_sent = False
_last_actions = None
_last_hook_load = None
_last_reward_terms = None
_last_values = None

def load_npz_weights(ckpt_id, raw_bytes):
    import io
    buf = io.BytesIO(bytes(raw_bytes))
    with np.load(buf) as data:
        _weights[ckpt_id] = {k: data[k] for k in data.files}

def _actor_forward(obs_row, w):
    x = obs_row.astype(np.float32)
    if "obs_mean" in w and "obs_std" in w:
        clip = float(w.get("obs_clip", 10.0))
        x = np.clip((x - w["obs_mean"]) / w["obs_std"], -clip, clip).astype(np.float32)
    n = int(w["num_layers"])
    for i in range(n):
        x = x @ w[f"W{i}"].T + w[f"b{i}"]
        if i < n - 1:
            x = np.tanh(x)
    return x

def _critic_value(obs_row, w):
    if "c_num_layers" not in w:
        return None
    prefix = "critic_obs" if "critic_obs_mean" in w else "obs"
    x = obs_row.astype(np.float32)
    if f"{prefix}_mean" in w and f"{prefix}_std" in w:
        clip = float(w.get(f"{prefix}_clip", 10.0))
        x = np.clip((x - w[f"{prefix}_mean"]) / w[f"{prefix}_std"], -clip, clip).astype(np.float32)
    n = int(w["c_num_layers"])
    for i in range(n):
        x = x @ w[f"cW{i}"].T + w[f"cb{i}"]
        if i < n - 1:
            x = np.tanh(x)
    return float(np.squeeze(x))

def _geometry():
    b = _cfg["booster"]
    c = _cfg["cables"]
    ct = _cfg["contact"]
    return {
        "length": float(b["length"]),
        "radius": float(b["radius"]),
        "com_height": float(b["com_height"]),
        "hook_height": float(b["hook_height"]),
        "hook_tip_radius": float(b["hook_tip_radius"]),
        "plane_height": float(c["plane_height"]),
        "travel_min": float(c["travel_min"]),
        "travel_max": float(c["travel_max"]),
        "min_separation": float(c["min_separation"]),
        "load_limit": float(ct["hook_load_limit"]),
        "dt_ctrl": 1.0 / float(_cfg["time"]["control_rate_hz"]),
    }

def _presets():
    return {k: {pk: float(pv) for pk, pv in v.items()} for k, v in _cfg["presets"].items()}

def _build_state_payload():
    st = _vec.state
    n = _vec.num_envs
    pose = _vec.deck(st.t)
    deck_rot = quat.to_matrix(pose.quat)
    rot = quat.to_matrix(st.quat)
    b = _cfg["booster"]
    plane = _cfg["cables"]["plane_height"]

    tips_world = st.pos[:, None, :] + np.einsum("nij,kj->nki", rot, _vec.sim.offsets)
    tips_deck = np.einsum("nij,nki->nkj", deck_rot, tips_world - pose.pos[:, None, :])

    axis_world = rot[:, :, 2]
    base_world = st.pos - b["com_height"] * axis_world
    base_deck = np.einsum("nij,ni->nj", deck_rot, base_world - pose.pos)
    axis_deck = np.einsum("nij,ni->nj", deck_rot, axis_world)
    along = (plane - base_deck[:, 2]) / np.maximum(axis_deck[:, 2], 0.5)
    axis_xy = base_deck[:, :2] + along[:, None] * axis_deck[:, :2]
    spans = (along >= 0.0) & (along <= b["length"])
    hook_h = tips_deck[:, :, 2].mean(axis=1) - plane

    omega_w = np.einsum("nij,nj->ni", rot, st.omega)
    _, _, live_load, _ = contact.hook_forces(
        st.pos, st.vel, omega_w, rot, _vec.sim.offsets,
        st.cable_pos, st.cable_vel, st.engaged, pose, deck_rot, _cfg,
        stiffness_scale=st.stiffness_scale[:, None],
        damping_scale=st.damping_scale[:, None],
    )

    envs = []
    for i in range(n):
        code = int(st.outcome[i])
        terms = {}
        if _last_reward_terms is not None:
            terms = {k: float(v[i]) for k, v in _last_reward_terms.items()}
        hook_load_n = live_load[i] if (code != RUNNING and st.engaged[i].any()) else (
            _last_hook_load[i] if _last_hook_load is not None else live_load[i]
        )
        envs.append({
            "t": float(st.t[i]),
            "outcome": code,
            "outcomeName": "timeout" if (code == RUNNING and st.t[i] >= _cfg["env"]["episode_time_limit"]) else OUTCOME_NAMES[code],
            "pos": st.pos[i].tolist(),
            "vel": st.vel[i].tolist(),
            "quat": st.quat[i].tolist(),
            "engineOn": bool(st.engine_on[i]),
            "cables": st.cable_pos[i].tolist(),
            "cableVel": st.cable_vel[i].tolist(),
            "engaged": st.engaged[i].astype(bool).tolist(),
            "tensions": (hook_load_n / 1000.0).tolist(),
            "peakLoad": float(_vec.ep_peak_load[i] / 1000.0),
            "actions": _last_actions[i].tolist() if _last_actions is not None else [0.0, 0.0, 0.0, 0.0],
            "rewardTerms": terms,
            "value": _last_values[i] if _last_values is not None else None,
            "deckPos": pose.pos[i].tolist(),
            "deckQuat": pose.quat[i].tolist(),
            "axisAtPlane": [float(axis_xy[i, 0]), float(axis_xy[i, 1]), bool(spans[i])],
            "hookTipsDeck": tips_deck[i].tolist(),
            "hookHeight": float(hook_h[i]),
            "finalOffset": float(_vec._hook_offset_xy(st)[i]),
            "settleTime": None if np.isnan(_vec.ep_settle_time[i]) else float(_vec.ep_settle_time[i]),
            "cableEffort": float(_vec.ep_cable_effort[i]),
        })
    return {"envs": envs, "allDone": bool(_done_sent)}

def _sync_wave_wind(overrides):
    if _vec is None:
        return
    heave = float(overrides["heave"]) if "heave" in overrides else None
    roll_deg = float(overrides["rollDeg"]) if "rollDeg" in overrides else None
    pitch_deg = float(overrides["pitchDeg"]) if "pitchDeg" in overrides else None
    mean_wind = float(overrides["meanWind"]) if "meanWind" in overrides else None

    if heave is not None or roll_deg is not None or pitch_deg is not None:
        h = heave if heave is not None else _vec.preset["heave"]
        r = roll_deg if roll_deg is not None else _vec.preset["roll_deg"]
        p = pitch_deg if pitch_deg is not None else _vec.preset["pitch_deg"]
        if h > 0.0 or r > 0.0 or p > 0.0:
            if not hasattr(_vec.deck, "amps"):
                _vec.deck = deck_module.WaveDeck(_vec.num_envs, _vec.rng, _cfg, h, r, p)
                _vec.sim.deck = _vec.deck
                if _vec.num_envs > 1:
                    _vec.deck.phases[:] = _vec.deck.phases[:1]
                    _vec.deck.omega_grid[:] = _vec.deck.omega_grid[:1]
            else:
                targets = np.array([h * _vec.deck.drift_scale, h * _vec.deck.drift_scale, h, np.radians(r), np.radians(p)])
                _vec.deck.amps[:] = targets[None, :, None] * _vec.deck.amp_scale[None, None, :]
        elif hasattr(_vec.deck, "amps"):
            _vec.deck.amps[:] = 0.0

    if mean_wind is not None:
        _vec.wind.enabled = mean_wind > 0.0
        _vec.wind.gusts_enabled = mean_wind > 0.0 and _vec.gusts_enabled
        _vec.wind.mean_speed[:] = mean_wind
        _vec.wind._update_params(np.ones(_vec.num_envs, dtype=bool))
        if mean_wind <= 0.0:
            _vec.wind.mean[:] = 0.0
            _vec.wind.gust[:] = 0.0
        elif not np.any(_vec.wind.mean):
            _vec.wind.reset(np.ones(_vec.num_envs, dtype=bool), mean_speed=mean_wind)
        else:
            # Rescale existing wind direction smoothly to the new mean speed
            cur_norm = np.linalg.norm(_vec.wind.mean[:, :2], axis=1, keepdims=True)
            dir_xy = np.where(cur_norm > 1e-6, _vec.wind.mean[:, :2] / np.maximum(cur_norm, 1e-6), np.array([[1.0, 0.0]]))
            _vec.wind.mean[:, :2] = dir_xy * mean_wind

def reset_sim(seed, preset, controllers_json, overrides_json="{}"):
    global _vec, _obs, _controllers, _done_sent, _last_actions, _last_hook_load, _last_reward_terms, _last_values
    overrides = json.loads(overrides_json)
    _controllers = list(json.loads(controllers_json))
    num_envs = len(_controllers)
    kwargs = condition_kwargs(preset if preset in ("calm", "moderate", "rough", "extreme", "faults") else "calm")
    if "noiseEnabled" in overrides:
        kwargs["noise_enabled"] = bool(overrides["noiseEnabled"])
    if "delayEnabled" in overrides:
        kwargs["delay_enabled"] = bool(overrides["delayEnabled"])
    if "dropoutEnabled" in overrides:
        kwargs["dropout_enabled"] = bool(overrides["dropoutEnabled"])
    if "faultsEnabled" in overrides:
        kwargs["faults_enabled"] = bool(overrides["faultsEnabled"])
    if "shipMotion" in overrides:
        kwargs["ship_motion"] = bool(overrides["shipMotion"])
    if "windEnabled" in overrides:
        kwargs["wind_enabled"] = bool(overrides["windEnabled"])
    if any(float(overrides.get(k, 0.0)) > 0.0 for k in ("heave", "rollDeg", "pitchDeg")):
        kwargs["ship_motion"] = True
    if float(overrides.get("meanWind", 0.0)) > 0.0:
        kwargs["wind_enabled"] = True

    _vec = CableCatchVecEnv(
        num_envs=num_envs,
        cfg=_cfg,
        seed=int(seed),
        history_len=1,
        auto_reset=False,
        **kwargs,
    )
    # Force identical initial scenario across side-by-side envs when num_envs > 1.
    if num_envs > 1:
        _vec.rng = np.random.default_rng(int(seed))
        single = CableCatchVecEnv(num_envs=1, cfg=_cfg, seed=int(seed), history_len=1, auto_reset=False, **kwargs)
        s0, _ = single.reset()
        st1 = single.state
        for attr in (
            "pos", "vel", "quat", "omega", "fuel", "cable_pos", "cable_vel", "engaged",
            "engine_on", "outcome", "t", "settle_clock", "settled_for", "drag_est",
            "aim", "final_speed", "mass_scale", "drag_scale", "stiffness_scale",
            "damping_scale", "cable_speed_scale", "cable_accel_scale",
        ):
            arr = getattr(st1, attr)
            setattr(_vec.state, attr, np.repeat(arr, num_envs, axis=0).copy())
        if hasattr(_vec.deck, "phases") and hasattr(single.deck, "phases"):
            _vec.deck.phases[:] = single.deck.phases
            _vec.deck.omega_grid[:] = single.deck.omega_grid
        _vec.wind.mean[:] = single.wind.mean
        _vec.wind.gust[:] = single.wind.gust
        _vec.sensors.delay_steps[:] = single.sensors.delay_steps
        _vec.sensors.buffer[:] = single.sensors.buffer
        _vec.sensors.last_valid[:] = single.sensors.last_valid
        _vec.sensors.initialized[:] = single.sensors.initialized
        _obs = np.repeat(s0, num_envs, axis=0).copy()
        _vec.obs_history[:, -1, :] = _obs
        _vec.prev_potential[:] = single.prev_potential
    else:
        _obs, _ = _vec.reset()

    _blackout_steps = 0
    _saved_dropout_enabled = bool(kwargs.get("dropout_enabled", False))
    _sync_wave_wind(overrides)
    if "cableFaults" in overrides:
        for ci, ft in enumerate(overrides["cableFaults"]):
            apply_fault(json.dumps({"cableIndex": ci, "faultType": int(ft), "allEnvs": True}))
    if "delaySeconds" in overrides and overrides["delaySeconds"] is not None:
        apply_fault(json.dumps({"delaySeconds": float(overrides["delaySeconds"])}))

    _done_sent = False
    _last_actions = np.zeros((num_envs, 4))
    _last_hook_load = np.zeros((num_envs, 4))
    _last_reward_terms = None
    _last_values = [
        _critic_value(_obs[i], _weights[c]) if c in _weights else None
        for i, c in enumerate(_controllers)
    ]
    return json.dumps(_build_state_payload())

_blackout_steps = 0

def step_sim(human_actions_json="null"):
    global _obs, _done_sent, _last_actions, _last_hook_load, _last_reward_terms, _last_values, _blackout_steps
    if _vec is None:
        return json.dumps({"error": "Simulation not initialized"})
    if _blackout_steps > 0:
        _blackout_steps -= 1
        if _blackout_steps == 0:
            _vec.sensors.dropout_prob = float(_cfg["sensors"]["dropout_prob"])
            _vec.sensors.dropout_enabled = bool(_saved_dropout_enabled)
            _vec.sensors.env_dropout[:] = bool(_saved_dropout_enabled)
    human_actions = json.loads(human_actions_json)
    n = _vec.num_envs
    actions = np.zeros((n, 4), dtype=np.float64)
    values = []
    for i, ctrl in enumerate(_controllers):
        if ctrl == "human":
            act = human_actions[i] if (human_actions and human_actions[i] is not None) else [0.0, 0.0, 0.0, 0.0]
            actions[i] = np.clip(np.asarray(act, dtype=np.float64), -1.0, 1.0)
            values.append(None)
        elif ctrl == "predictive":
            actions[i] = _predictive.act(_obs[i:i+1])[0]
            values.append(None)
        elif ctrl in _weights:
            w = _weights[ctrl]
            actions[i] = np.clip(_actor_forward(_obs[i], w), -1.0, 1.0)
            values.append(_critic_value(_obs[i], w))
        else:
            values.append(None)

    _obs, _, term, trunc, info = _vec.step(actions)
    _last_actions = actions
    _last_hook_load = info["hook_load"]
    _last_reward_terms = info["reward_terms"]
    _last_values = values
    done_all = bool((term | trunc).all())
    _done_sent = done_all
    return json.dumps(_build_state_payload())

_saved_dropout_enabled = False

def apply_fault(payload_json):
    global _blackout_steps, _saved_dropout_enabled
    if _vec is None:
        return
    p = json.loads(payload_json)
    if "cableIndex" in p and "faultType" in p:
        ci = int(p["cableIndex"])
        ft = int(p["faultType"])
        targets = range(_vec.num_envs) if p.get("allEnvs", True) else [int(p.get("envIndex", 0))]
        _vec.faults.enabled = True
        for env_idx in targets:
            _vec.faults.env_enabled[env_idx] = True
            _vec.faults.fault_type[env_idx, ci] = ft
            if ft == 1:
                _vec.faults.speed_scale[env_idx, ci] = _vec.faults.speed_scale_val
            elif ft == 3:
                _vec.faults.speed_scale[env_idx, ci] = 0.0
            else:
                _vec.faults.speed_scale[env_idx, ci] = 1.0
    if "delaySeconds" in p:
        hz = _cfg["time"]["control_rate_hz"]
        steps = max(0, min(_vec.sensors.max_steps, int(round(float(p["delaySeconds"]) * hz))))
        _vec.sensors.delay_enabled = steps > 0
        _vec.sensors.env_delay[:] = steps > 0
        _vec.sensors.delay_steps[:] = steps
    if "noiseEnabled" in p:
        en = bool(p["noiseEnabled"])
        _vec.sensors.noise_enabled = en
        _vec.sensors.env_noise[:] = en
    if "dropoutEnabled" in p:
        en = bool(p["dropoutEnabled"])
        _saved_dropout_enabled = en
        if _blackout_steps == 0:
            _vec.sensors.dropout_prob = float(_cfg["sensors"]["dropout_prob"])
            _vec.sensors.dropout_enabled = en
            _vec.sensors.env_dropout[:] = en
    if "blackoutSeconds" in p:
        hz = _cfg["time"]["control_rate_hz"]
        _saved_dropout_enabled = bool(_vec.sensors.dropout_enabled)
        _blackout_steps = max(1, int(round(float(p["blackoutSeconds"]) * hz)))
        _vec.sensors.dropout_enabled = True
        _vec.sensors.env_dropout[:] = True
        _vec.sensors.dropout_prob = 1.0
    if any(k in p for k in ("heave", "rollDeg", "pitchDeg", "meanWind")):
        _sync_wave_wind(p)
`;

async function fetchCheckpoint(ctrl) {
  const urls = [ctrl.path, ctrl.fallbackPath].filter(Boolean);
  for (const rel of urls) {
    const res = await fetch(new URL(rel, self.location.href), { cache: "no-store" });
    if (res.ok) return new Uint8Array(await res.arrayBuffer());
  }
  throw new Error(`Could not load checkpoint ${ctrl.id}`);
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "init") {
      const say = (progress, message) => postMessage({ type: "status", progress, message });
      say(0.1, "Loading Pyodide runtime…");
      const { loadPyodide } = await import(data.base + "pyodide.mjs");
      py = await loadPyodide({ indexURL: data.base });

      say(0.45, "Loading NumPy…");
      await py.loadPackage("numpy", { messageCallback: () => {} });

      say(0.7, "Loading simulator modules…");
      for (const dir of ["/app", "/app/configs", "/app/sim", "/app/env", "/app/baselines"]) {
        py.FS.mkdirTree(dir);
      }
      for (const file of PY_FILES) {
        const res = await fetch(new URL("../" + file, self.location.href), { cache: "no-store" });
        if (!res.ok) throw new Error(`${file}: HTTP ${res.status}`);
        py.FS.writeFile("/app/" + file, await res.text());
      }
      py.runPython("import sys; sys.path.insert(0, '/app')");
      py.runPython(BRIDGE_PY);

      say(0.88, "Loading trained policy weights…");
      const manifestRes = await fetch(new URL("checkpoints/manifest.json", self.location.href), { cache: "no-store" });
      if (!manifestRes.ok) throw new Error(`manifest.json: HTTP ${manifestRes.status}`);
      const manifest = await manifestRes.json();
      const loadFn = py.globals.get("load_npz_weights");
      for (const ctrl of manifest.controllers) {
        if (ctrl.type === "npz") {
          const bytes = await fetchCheckpoint(ctrl);
          loadFn(ctrl.id, bytes);
        }
      }

      const meta = JSON.parse(py.runPython(`
import json, numpy, sys
json.dumps({
    "geometry": _geometry(),
    "presets": _presets(),
    "python": sys.version.split()[0],
    "numpy": numpy.__version__,
})
`));
      initialized = true;
      say(1.0, "Ready");
      postMessage({ type: "ready", controllers: manifest.controllers, ...meta });
      return;
    }

    if (!initialized) throw new Error("Worker not initialized");

    if (data.type === "reset") {
      const resetFn = py.globals.get("reset_sim");
      const payload = JSON.parse(
        resetFn(
          data.seed ?? 0,
          data.preset ?? "calm",
          JSON.stringify(data.controllers ?? ["ours_seed2"]),
          JSON.stringify(data.overrides ?? {}),
        ),
      );
      postMessage({ type: "state", ...payload });
      return;
    }

    if (data.type === "step") {
      const stepFn = py.globals.get("step_sim");
      const payload = JSON.parse(stepFn(JSON.stringify(data.humanActions ?? null)));
      if (payload.error) throw new Error(payload.error);
      postMessage({ type: "state", ...payload });
      if (payload.allDone) {
        postMessage({ type: "done", envs: payload.envs });
      }
      return;
    }

    if (data.type === "fault") {
      const faultFn = py.globals.get("apply_fault");
      faultFn(JSON.stringify(data));
      return;
    }
  } catch (err) {
    postMessage({ type: "error", message: String(err && err.message ? err.message : err) });
  }
};
