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
_vecs = []
_obs_list = []
_predictives = []
_controllers = ["ours_seed2"]
_done_sent = False
_last_actions = []
_last_hook_load = []
_last_reward_terms = []
_last_values = []
_blackout_steps = 0
_saved_dropout_enabled = False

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
        "stiffness": float(ct["vertical_stiffness"]),
        "damping": float(ct["damping"]),
        "max_accel": float(c["max_accel"]),
        "max_speed": float(c["max_speed"]),
        "dt_ctrl": 1.0 / float(_cfg["time"]["control_rate_hz"]),
    }

def _presets():
    return {k: {pk: float(pv) for pk, pv in v.items()} for k, v in _cfg["presets"].items()}

def _sensed_pose(obs_row):
    b = _cfg["booster"]
    plane = float(_cfg["cables"]["plane_height"])
    s = obs_row[:19].astype(np.float64)
    rel_pos = s[0:3]
    tx, ty = float(s[6]), float(s[7])
    sin_r, cos_r = float(s[8]), float(s[9])
    roll_d, pitch_d, heave_d = float(s[13]), float(s[14]), float(s[15])

    qx = quat.from_rotation_vector(np.array([[roll_d, 0.0, 0.0]]))
    qy = quat.from_rotation_vector(np.array([[0.0, pitch_d, 0.0]]))
    s_deck_quat = quat.multiply(qy, qx)[0]
    s_deck_rot = quat.to_matrix(s_deck_quat[None, :])[0]
    s_deck_pos = np.array([0.0, 0.0, heave_d])

    az = float(np.sqrt(max(1.0 - tx * tx - ty * ty, 0.05)))
    axis_d = np.array([tx, ty, az])
    axis_d /= np.linalg.norm(axis_d)
    # Tilt quaternion mapping [0,0,1] -> axis_d, composed with body roll around z
    tilt_ang = float(np.arccos(np.clip(axis_d[2], -1.0, 1.0)))
    if tilt_ang > 1e-6:
        k = np.array([-axis_d[1], axis_d[0], 0.0])
        k /= np.linalg.norm(k)
        q_tilt = quat.from_rotation_vector((k * tilt_ang)[None, :])
    else:
        q_tilt = quat.identity(1)
    q_roll = quat.from_rotation_vector(np.array([[0.0, 0.0, float(np.arctan2(sin_r, cos_r))]]))
    q_deck_body = quat.multiply(q_tilt, q_roll)[0]
    rot_d = quat.to_matrix(q_deck_body[None, :])[0]

    hook_deck = np.array([rel_pos[0], rel_pos[1], rel_pos[2] + plane])
    com_deck = hook_deck - (b["hook_height"] - b["com_height"]) * axis_d
    s_pos = s_deck_pos + s_deck_rot @ com_deck
    s_quat = quat.multiply(s_deck_quat[None, :], q_deck_body[None, :])[0]

    base_d = com_deck - b["com_height"] * axis_d
    along = (plane - base_d[2]) / max(axis_d[2], 0.5)
    axis_xy = base_d[:2] + along * axis_d[:2]
    spans = bool((along >= 0.0) and (along <= b["length"]))
    tips_body = np.column_stack([OUTWARD * b["hook_tip_radius"], np.full(4, b["hook_height"] - b["com_height"])])
    tips_deck = com_deck[None, :] + (rot_d @ tips_body.T).T
    return {
        "pos": s_pos.tolist(),
        "quat": s_quat.tolist(),
        "deckPos": s_deck_pos.tolist(),
        "deckQuat": s_deck_quat.tolist(),
        "axisAtPlane": [float(axis_xy[0]), float(axis_xy[1]), spans],
        "hookTipsDeck": tips_deck.tolist(),
    }

def _predict_crossing(obs_row):
    s = obs_row[:19].astype(np.float64)
    z_hook = float(s[2])
    vz = float(s[5])
    t_impact = float(np.clip(z_hook / max(-vz, 0.5), 0.0, 0.35))
    t_lead = min(t_impact, 0.25)
    tx, ty = float(s[6]), float(s[7])
    az = float(np.sqrt(max(1.0 - tx * tx - ty * ty, 0.25)))
    pred_hook_xy = s[0:2] + s[3:5] * t_lead
    pred_z = max(z_hook + vz * t_lead, 0.0)
    lever = min(pred_z / az, float(_cfg["booster"]["hook_height"]))
    centre_xy = pred_hook_xy - lever * np.array([tx, ty])
    return [float(centre_xy[0]), float(centre_xy[1]), float(t_lead)]

def _build_state_payload():
    b = _cfg["booster"]
    plane = float(_cfg["cables"]["plane_height"])
    envs = []
    for i, vec in enumerate(_vecs):
        st = vec.state
        pose = vec.deck(st.t)
        deck_rot = quat.to_matrix(pose.quat)
        rot = quat.to_matrix(st.quat)

        tips_world = st.pos[:, None, :] + np.einsum("nij,kj->nki", rot, vec.sim.offsets)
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
        _, _, live_load, live_depth = contact.hook_forces(
            st.pos, st.vel, omega_w, rot, vec.sim.offsets,
            st.cable_pos, st.cable_vel, st.engaged, pose, deck_rot, _cfg,
            stiffness_scale=st.stiffness_scale[:, None],
            damping_scale=st.damping_scale[:, None],
        )
        arm = np.einsum("nij,kj->nki", rot, vec.sim.offsets)
        tip = st.pos[:, None, :] + arm
        tip_vel = st.vel[:, None, :] + quat.cross(omega_w[:, None, :], arm)
        frame_vel = pose.vel[:, None, :] + quat.cross(pose.omega[:, None, :], tip - pose.pos[:, None, :])
        tip_rel_deck = np.einsum("nij,nki->nkj", deck_rot, tip_vel - frame_vel)

        code = int(st.outcome[0])
        terms = {}
        if i < len(_last_reward_terms) and _last_reward_terms[i] is not None:
            terms = {k: float(v[0]) for k, v in _last_reward_terms[i].items()}
        hook_load_n = live_load[0] if (code != RUNNING and st.engaged[0].any()) else (
            _last_hook_load[i][0] if i < len(_last_hook_load) and _last_hook_load[i] is not None else live_load[0]
        )
        envs.append({
            "controller": _controllers[i],
            "t": float(st.t[0]),
            "outcome": code,
            "outcomeName": "timeout" if (code == RUNNING and st.t[0] >= _cfg["env"]["episode_time_limit"]) else OUTCOME_NAMES[code],
            "pos": st.pos[0].tolist(),
            "vel": st.vel[0].tolist(),
            "quat": st.quat[0].tolist(),
            "engineOn": bool(st.engine_on[0]),
            "cables": st.cable_pos[0].tolist(),
            "cableVel": st.cable_vel[0].tolist(),
            "engaged": st.engaged[0].astype(bool).tolist(),
            "tensions": (hook_load_n / 1000.0).tolist(),
            "hookDepths": live_depth[0].tolist(),
            "hookRelVz": tip_rel_deck[0, :, 2].tolist(),
            "peakLoad": float(vec.ep_peak_load[0] / 1000.0),
            "actions": _last_actions[i].tolist() if i < len(_last_actions) else [0.0, 0.0, 0.0, 0.0],
            "rewardTerms": terms,
            "value": _last_values[i] if i < len(_last_values) else None,
            "deckPos": pose.pos[0].tolist(),
            "deckQuat": pose.quat[0].tolist(),
            "axisAtPlane": [float(axis_xy[0, 0]), float(axis_xy[0, 1]), bool(spans[0])],
            "predictedPlane": _predict_crossing(_obs_list[i][0]),
            "hookTipsDeck": tips_deck[0].tolist(),
            "hookHeight": float(hook_h[0]),
            "finalOffset": float(vec._hook_offset_xy(st)[0]),
            "settleTime": None if np.isnan(vec.ep_settle_time[0]) else float(vec.ep_settle_time[0]),
            "cableEffort": float(vec.ep_cable_effort[0]),
            "obs": _obs_list[i][0].tolist(),
            "sensed": _sensed_pose(_obs_list[i][0]),
        })
    return {"envs": envs, "allDone": bool(_done_sent)}

def _sync_wave_wind(overrides):
    if not _vecs:
        return
    heave = float(overrides["heave"]) if "heave" in overrides else None
    roll_deg = float(overrides["rollDeg"]) if "rollDeg" in overrides else None
    pitch_deg = float(overrides["pitchDeg"]) if "pitchDeg" in overrides else None
    mean_wind = float(overrides["meanWind"]) if "meanWind" in overrides else None

    for vec in _vecs:
        if heave is not None or roll_deg is not None or pitch_deg is not None:
            h = heave if heave is not None else vec.preset["heave"]
            r = roll_deg if roll_deg is not None else vec.preset["roll_deg"]
            p = pitch_deg if pitch_deg is not None else vec.preset["pitch_deg"]
            if h > 0.0 or r > 0.0 or p > 0.0:
                if not hasattr(vec.deck, "amps"):
                    vec.deck = deck_module.WaveDeck(1, vec.rng, _cfg, h, r, p)
                    vec.sim.deck = vec.deck
                else:
                    targets = np.array([h * vec.deck.drift_scale, h * vec.deck.drift_scale, h, np.radians(r), np.radians(p)])
                    vec.deck.amps[:] = targets[None, :, None] * vec.deck.amp_scale[None, None, :]
            elif hasattr(vec.deck, "amps"):
                vec.deck.amps[:] = 0.0

        if mean_wind is not None:
            vec.wind.enabled = mean_wind > 0.0
            vec.wind.gusts_enabled = mean_wind > 0.0 and vec.gusts_enabled
            vec.wind.mean_speed[:] = mean_wind
            vec.wind._update_params(np.ones(1, dtype=bool))
            if mean_wind <= 0.0:
                vec.wind.mean[:] = 0.0
                vec.wind.gust[:] = 0.0
            elif not np.any(vec.wind.mean):
                vec.wind.reset(np.ones(1, dtype=bool), mean_speed=mean_wind)
            else:
                cur_norm = np.linalg.norm(vec.wind.mean[:, :2], axis=1, keepdims=True)
                dir_xy = np.where(cur_norm > 1e-6, vec.wind.mean[:, :2] / np.maximum(cur_norm, 1e-6), np.array([[1.0, 0.0]]))
                vec.wind.mean[:, :2] = dir_xy * mean_wind

def reset_sim(seed, preset, controllers_json, overrides_json="{}"):
    global _vecs, _obs_list, _predictives, _controllers, _done_sent, _last_actions, _last_hook_load, _last_reward_terms, _last_values, _blackout_steps, _saved_dropout_enabled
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

    _vecs = []
    _obs_list = []
    _predictives = []
    for _ in _controllers:
        vec = CableCatchVecEnv(num_envs=1, cfg=_cfg, seed=int(seed), history_len=1, auto_reset=False, **kwargs)
        obs, _ = vec.reset()
        _vecs.append(vec)
        _obs_list.append(obs)
        _predictives.append(PredictiveController(_cfg))

    _blackout_steps = 0
    _saved_dropout_enabled = bool(kwargs.get("dropout_enabled", False))
    _sync_wave_wind(overrides)
    if "cableFaults" in overrides:
        for ci, ft in enumerate(overrides["cableFaults"]):
            apply_fault(json.dumps({"cableIndex": ci, "faultType": int(ft), "allEnvs": True}))
    if "delaySeconds" in overrides and overrides["delaySeconds"] is not None:
        apply_fault(json.dumps({"delaySeconds": float(overrides["delaySeconds"])}))

    _done_sent = False
    _last_actions = [np.zeros(4) for _ in range(num_envs)]
    _last_hook_load = [None for _ in range(num_envs)]
    _last_reward_terms = [None for _ in range(num_envs)]
    _last_values = [
        _critic_value(_obs_list[i][0], _weights[c]) if c in _weights else None
        for i, c in enumerate(_controllers)
    ]
    return json.dumps(_build_state_payload())

def step_sim(human_input_json="null"):
    global _done_sent, _blackout_steps
    if not _vecs:
        return json.dumps({"error": "Simulation not initialized"})
    if _blackout_steps > 0:
        _blackout_steps -= 1
        if _blackout_steps == 0:
            for vec in _vecs:
                vec.sensors.dropout_prob = float(_cfg["sensors"]["dropout_prob"])
                vec.sensors.dropout_enabled = bool(_saved_dropout_enabled)
                vec.sensors.env_dropout[:] = bool(_saved_dropout_enabled)

    human_input = json.loads(human_input_json)
    all_done = True
    for i, (vec, ctrl) in enumerate(zip(_vecs, _controllers)):
        if vec.state.outcome[0] != RUNNING or vec.state.t[0] >= _cfg["env"]["episode_time_limit"]:
            continue
        if ctrl == "human":
            # human_input is either {cx, cy, gap} target or direct 4-action array
            if isinstance(human_input, dict):
                cx = float(human_input.get("cx", 0.0))
                cy = float(human_input.get("cy", 0.0))
                gap = float(human_input.get("gap", 3.0))
                target = gap + OUTWARD[:, 0] * cx + OUTWARD[:, 1] * cy
                cpos = vec.state.cable_pos[0]
                cvel = vec.state.cable_vel[0]
                act = np.clip(4.0 * (target - cpos) + 3.0 * (0.0 - cvel), -1.0, 1.0)
            elif isinstance(human_input, list) and len(human_input) == 4:
                act = np.clip(np.asarray(human_input, dtype=np.float64), -1.0, 1.0)
            else:
                act = np.zeros(4, dtype=np.float64)
            _last_values[i] = None
        elif ctrl == "predictive":
            act = _predictives[i].act(_obs_list[i])[0]
            _last_values[i] = None
        elif ctrl in _weights:
            w = _weights[ctrl]
            act = np.clip(_actor_forward(_obs_list[i][0], w), -1.0, 1.0)
            _last_values[i] = _critic_value(_obs_list[i][0], w)
        else:
            act = np.zeros(4, dtype=np.float64)
            _last_values[i] = None

        obs, _, term, trunc, info = vec.step(act[None, :])
        _obs_list[i] = obs
        _last_actions[i] = act
        _last_hook_load[i] = info["hook_load"]
        _last_reward_terms[i] = info["reward_terms"]
        if not bool(term[0] or trunc[0]):
            all_done = False

    if all(_vecs[i].state.outcome[0] != RUNNING or _vecs[i].state.t[0] >= _cfg["env"]["episode_time_limit"] for i in range(len(_vecs))):
        all_done = True
    _done_sent = all_done
    return json.dumps(_build_state_payload())

def apply_fault(payload_json):
    global _blackout_steps, _saved_dropout_enabled
    if not _vecs:
        return
    p = json.loads(payload_json)
    if "cableIndex" in p and "faultType" in p:
        ci = int(p["cableIndex"])
        ft = int(p["faultType"])
        targets = range(len(_vecs)) if p.get("allEnvs", True) else [int(p.get("envIndex", 0))]
        for env_idx in targets:
            vec = _vecs[env_idx]
            vec.faults.enabled = True
            vec.faults.env_enabled[0] = True
            vec.faults.fault_type[0, ci] = ft
            if ft == 1:
                vec.faults.speed_scale[0, ci] = vec.faults.speed_scale_val
            elif ft == 3:
                vec.faults.speed_scale[0, ci] = 0.0
            else:
                vec.faults.speed_scale[0, ci] = 1.0
    if "delaySeconds" in p:
        hz = _cfg["time"]["control_rate_hz"]
        for vec in _vecs:
            steps = max(0, min(vec.sensors.max_steps, int(round(float(p["delaySeconds"]) * hz))))
            vec.sensors.delay_enabled = steps > 0
            vec.sensors.env_delay[:] = steps > 0
            vec.sensors.delay_steps[:] = steps
    if "noiseEnabled" in p:
        en = bool(p["noiseEnabled"])
        for vec in _vecs:
            vec.sensors.noise_enabled = en
            vec.sensors.env_noise[:] = en
    if "dropoutEnabled" in p:
        en = bool(p["dropoutEnabled"])
        _saved_dropout_enabled = en
        if _blackout_steps == 0:
            for vec in _vecs:
                vec.sensors.dropout_prob = float(_cfg["sensors"]["dropout_prob"])
                vec.sensors.dropout_enabled = en
                vec.sensors.env_dropout[:] = en
    if "blackoutSeconds" in p:
        hz = _cfg["time"]["control_rate_hz"]
        _saved_dropout_enabled = bool(_vecs[0].sensors.dropout_enabled)
        _blackout_steps = max(1, int(round(float(p["blackoutSeconds"]) * hz)))
        for vec in _vecs:
            vec.sensors.dropout_enabled = True
            vec.sensors.env_dropout[:] = True
            vec.sensors.dropout_prob = 1.0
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
      const pyBase = self.location.pathname.includes("/web/") ? "../" : "./";
      for (const dir of ["/app", "/app/configs", "/app/sim", "/app/env", "/app/baselines"]) {
        py.FS.mkdirTree(dir);
      }
      for (const file of PY_FILES) {
        const res = await fetch(new URL(pyBase + file, self.location.href), { cache: "no-store" });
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
      const loadedControllers = [];
      for (const ctrl of manifest.controllers) {
        if (ctrl.type === "npz") {
          try {
            const bytes = await fetchCheckpoint(ctrl);
            loadFn(ctrl.id, bytes);
            loadedControllers.push(ctrl);
          } catch (err) {
            if (!ctrl.optional) throw err;
          }
        } else {
          loadedControllers.push(ctrl);
        }
      }

      // In local repo dev (/web/), also probe optional Phase 3 early/middle checkpoints if generated.
      if (pyBase === "../") {
        const seen = new Set(loadedControllers.map((c) => c.id));
        for (const opt of [
          { id: "ours_seed2_early", label: "Phase 3 Early AI (Seed 2)", path: "../results/phase3/checkpoints/ours_seed2_early.npz" },
          { id: "ours_seed2_middle", label: "Phase 3 Middle AI (Seed 2)", path: "../results/phase3/checkpoints/ours_seed2_middle.npz" },
        ]) {
          if (seen.has(opt.id)) continue;
          try {
            const res = await fetch(new URL(opt.path, self.location.href), { cache: "no-store" });
            if (res.ok) {
              loadFn(opt.id, new Uint8Array(await res.arrayBuffer()));
              loadedControllers.push({ id: opt.id, label: opt.label, type: "npz", historyLen: 1, optional: true });
            }
          } catch {}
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
      postMessage({ type: "ready", controllers: loadedControllers, ...meta });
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
      const payload = JSON.parse(stepFn(JSON.stringify(data.humanInput ?? data.humanActions ?? null)));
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
