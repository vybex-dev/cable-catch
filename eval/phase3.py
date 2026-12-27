"""Evaluate Phase 3 calm checkpoints and generate best/worst episode replays.

    uv run python -m eval.phase3
"""

import json
import math
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO as SB3PPO
from stable_baselines3.common.vec_env import VecNormalize

from env import CableCatchVecEnv, condition_kwargs
from eval.heldout import HELD_OUT_COUNT, HELD_OUT_SEEDS, evaluate_controller
from ppo import PPOAgent
from sim.config import load_config
from sim.state import CAUGHT, OUTCOME_NAMES
from train.sb3_adapter import SB3VecEnvAdapter

ROOT = Path(__file__).resolve().parent.parent
PHASE3_DIR = ROOT / "results" / "phase3"
RECORD_EVERY = 8


def load_sb3_controller(seed: int, cfg: dict):
    ckpt_dir = PHASE3_DIR / "checkpoints"
    zip_path = ckpt_dir / f"sb3_seed{seed}.zip"
    vn_path = ckpt_dir / f"sb3_seed{seed}_vecnorm.pkl"
    dummy = SB3VecEnvAdapter(CableCatchVecEnv(num_envs=1, cfg=cfg, history_len=1, **condition_kwargs("calm")))
    vec_norm = VecNormalize.load(str(vn_path), dummy)
    vec_norm.training = False
    vec_norm.norm_reward = False
    model = SB3PPO.load(str(zip_path), device="cpu")

    def act_fn(obs: np.ndarray) -> np.ndarray:
        norm_obs = vec_norm.normalize_obs(obs).astype(np.float32)
        action, _ = model.predict(norm_obs, deterministic=True)
        return action

    return act_fn


def inspect_episodes(agent: PPOAgent, cfg: dict, num_scenarios: int = HELD_OUT_COUNT, batch_size: int = 250) -> list[dict]:
    """Run held-out calm scenarios and collect per-episode metrics for best/worst selection."""
    base_seed = HELD_OUT_SEEDS["calm"]
    kwargs = condition_kwargs("calm")
    episodes: list[dict] = []

    remaining = num_scenarios
    chunk_idx = 0
    while remaining > 0:
        n = min(batch_size, remaining)
        chunk_seed = base_seed + chunk_idx * 1009
        vec = CableCatchVecEnv(num_envs=n, cfg=cfg, seed=chunk_seed, history_len=1, auto_reset=False, **kwargs)
        obs, _ = vec.reset()
        done = np.zeros(n, dtype=bool)
        ep_reward = np.zeros(n, dtype=np.float64)
        ep_terms = {k: np.zeros(n, dtype=np.float64) for k in ("shaping", "hook_event", "end", "overload", "action_smooth")}
        ep_steps = np.zeros(n, dtype=int)

        while not done.all():
            act = agent.act(obs, deterministic=True)
            obs, reward, term, trunc, info = vec.step(act)
            active = ~done
            ep_reward[active] += reward[active]
            ep_steps[active] += 1
            for k, v in info["reward_terms"].items():
                ep_terms[k][active] += v[active]
            done |= term | trunc

        for i in range(n):
            episodes.append(
                {
                    "scenario_idx": len(episodes),
                    "chunk_seed": chunk_seed,
                    "chunk_size": n,
                    "env_idx": i,
                    "outcome": int(info["outcome"][i]),
                    "outcome_name": OUTCOME_NAMES[int(info["outcome"][i])],
                    "total_reward": float(ep_reward[i]),
                    "steps": int(ep_steps[i]),
                    "peak_load_kn": float(info["peak_load"][i] / 1e3),
                    "final_offset_m": float(info["final_offset"][i]),
                    "settle_time_s": None if np.isnan(info["settle_time"][i]) else float(info["settle_time"][i]),
                    "cable_effort": float(info["cable_effort"][i]),
                    "reward_terms": {k: float(ep_terms[k][i]) for k in ep_terms},
                }
            )
        remaining -= n
        chunk_idx += 1

    return episodes


def record_single_episode(agent: PPOAgent, cfg: dict, chunk_seed: int, chunk_size: int, env_idx: int) -> tuple[list, dict]:
    """Replay one exact held-out scenario from `chunk_seed` and record frames for `replay_template.html`."""
    kwargs = condition_kwargs("calm")
    vec = CableCatchVecEnv(num_envs=chunk_size, cfg=cfg, seed=chunk_seed, history_len=1, auto_reset=False, **kwargs)
    obs, _ = vec.reset()
    frames = []
    last_load = np.zeros(4)
    ep_reward = 0.0

    def capture_row():
        st = vec.state
        values = np.concatenate([
            [st.t[env_idx]],
            st.pos[env_idx],
            st.quat[env_idx],
            st.cable_pos[env_idx],
            st.engaged[env_idx],
            last_load / 1e3,
            [st.engine_on[env_idx]],
            st.vel[env_idx],
        ])
        return [round(float(v), 4) for v in values]

    frames.append(capture_row())
    done = False
    step_idx = 0
    while not done:
        act = agent.act(obs, deterministic=True)
        # Step substeps manually so replay frames match 25 fps like eval/record.py.
        raw_action = np.clip(act, -1.0, 1.0)
        eff_action, speed_scale = vec.faults.apply(raw_action)
        wind_vec = vec.wind.step(vec.dt_ctrl)
        for sub in range(vec.sim.substeps):
            sim_out = vec.sim.step(vec.state, eff_action, wind=wind_vec, cable_speed_scale=speed_scale)
            last_load = sim_out["hook_load"][env_idx]
            step_idx += 1
            env_done = bool(vec.state.outcome[env_idx] != 0 or vec.state.t[env_idx] >= cfg["env"]["episode_time_limit"])
            if env_done or step_idx % RECORD_EVERY == 0:
                frames.append(capture_row())
            if env_done:
                break

        # Advance sensor/obs pipeline cleanly by stepping obs assembly matching env/core.py.
        # Note: env.sim.control_step already ran via substeps above; compute reward/obs on vec directly.
        e = cfg["env"]
        outcome = vec.state.outcome
        terminated = outcome != 0
        truncated = (outcome == 0) & (vec.state.t >= e["episode_time_limit"])
        done = bool(terminated[env_idx] or truncated[env_idx])
        sensed = vec.sensors.observe(vec._true_sensed_19(vec.state))
        vec.prev_action = raw_action.copy()
        frame = vec._assemble_obs(vec.state, sensed)
        vec.obs_history[:, -1, :] = frame
        obs = vec.obs_history.reshape(chunk_size, -1).copy()

    return frames, {
        "outcome": OUTCOME_NAMES[int(vec.state.outcome[env_idx])],
        "t_end": float(vec.state.t[env_idx]),
        "ep_reward": ep_reward,
    }


def write_replay_html(episodes_data: list[dict], cfg: dict, out_path: Path) -> None:
    b = cfg["booster"]
    geometry = {
        "plane": cfg["cables"]["plane_height"],
        "travel_max": cfg["cables"]["travel_max"],
        "radius": b["radius"],
        "length": b["length"],
        "com_height": b["com_height"],
        "hook_height": b["hook_height"],
        "hook_radius": b["hook_tip_radius"],
        "load_limit": cfg["contact"]["hook_load_limit"] / 1e3,
    }
    template = (ROOT / "web" / "replay_template.html").read_text(encoding="utf-8")
    data = json.dumps({"geometry": geometry, "episodes": episodes_data}, separators=(",", ":"))
    page = template.replace("/*DATA*/null", data)
    page = page.replace(
        "The cables follow a scripted test driver that reads the true state. Nothing here is learned yet.",
        "Phase 3 PPO best and worst held-out calm episodes (noisy, delayed sensors).",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        '<!doctype html>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width">\n' + page,
        encoding="utf-8",
    )


def main():
    cfg = load_config()
    ckpt_dir = PHASE3_DIR / "checkpoints"
    ours_ckpts = sorted(ckpt_dir.glob("ours_seed*.pt"))
    sb3_ckpts = sorted(ckpt_dir.glob("sb3_seed*.zip"))

    rows = []
    best_agent = None
    best_seed = None
    best_rate = -1.0

    for ckpt in ours_ckpts:
        seed = int(ckpt.stem.replace("ours_seed", ""))
        agent = PPOAgent.load_checkpoint(ckpt, device="cpu")
        res = evaluate_controller(lambda o, a=agent: a.act(o, deterministic=True), "calm", HELD_OUT_COUNT, cfg=cfg)
        res["algo"] = "ours"
        res["seed"] = seed
        rows.append(res)
        if res["catch_rate"] > best_rate:
            best_rate = res["catch_rate"]
            best_agent = agent
            best_seed = seed

    for ckpt in sb3_ckpts:
        seed = int(ckpt.stem.replace("sb3_seed", ""))
        act_fn = load_sb3_controller(seed, cfg)
        res = evaluate_controller(act_fn, "calm", HELD_OUT_COUNT, cfg=cfg)
        res["algo"] = "sb3"
        res["seed"] = seed
        rows.append(res)

    lines = [
        "# Phase 3 Calm Evaluation",
        "",
        f"{HELD_OUT_COUNT:,} held-out calm scenarios (large aim error, sensor noise + 0–300 ms delay).",
        "",
        "| Algo | Seed | Catch rate (95% CI) | Body strike | Miss | Overload | Not settled | Peak load (kN) | Offset (m) | Settle (s) | Effort |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        fc = r["failure_causes"]
        lo, hi = r["ci_95"]
        settle = f"{r['mean_settle_time_s']:.2f}" if not math.isnan(r["mean_settle_time_s"]) else "—"
        lines.append(
            f"| {r['algo']} | {r['seed']} | {r['catch_rate']:.1%} [{lo:.1%}, {hi:.1%}] | "
            f"{fc['body strike']} | {fc['miss']} | {fc['overload']} | {fc['not settled']} | "
            f"{r['mean_peak_load_kn']:.1f} | {r['mean_final_offset_m']:.2f} | {settle} | {r['mean_cable_effort']:.2f} |"
        )

    # Aggregate mean across seeds per algo.
    lines.extend(["", "## Mean across seeds", ""])
    for algo in ("ours", "sb3"):
        subset = [r for r in rows if r["algo"] == algo]
        if subset:
            rates = [r["catch_rate"] for r in subset]
            loads = [r["mean_peak_load_kn"] for r in subset]
            efforts = [r["mean_cable_effort"] for r in subset]
            lines.append(
                f"- **{algo}** ({len(subset)} seeds): catch rate = {np.mean(rates):.2%} "
                f"(min {np.min(rates):.2%}, max {np.max(rates):.2%}), "
                f"mean peak load = {np.mean(loads):.1f} kN, mean effort = {np.mean(efforts):.2f}"
            )

    md_path = ROOT / "results" / "phase3_calm.md"
    json_path = ROOT / "results" / "phase3_calm.json"

    replay_summary = {}
    if best_agent is not None:
        episodes = inspect_episodes(best_agent, cfg, num_scenarios=HELD_OUT_COUNT)
        caught_eps = [e for e in episodes if e["outcome"] == CAUGHT]
        failed_eps = [e for e in episodes if e["outcome"] != CAUGHT]

        best_ep = max(caught_eps, key=lambda e: e["total_reward"]) if caught_eps else max(episodes, key=lambda e: e["total_reward"])
        worst_eps = sorted(failed_eps, key=lambda e: e["total_reward"])[:3]
        if not worst_eps:
            worst_eps = [min(episodes, key=lambda e: e["total_reward"])]

        selected = [("Best catch", best_ep)] + [(f"Worst #{idx+1} ({e['outcome_name']})", e) for idx, e in enumerate(worst_eps)]
        replay_episodes = []
        for label, ep in selected:
            frames, meta = record_single_episode(best_agent, cfg, ep["chunk_seed"], ep["chunk_size"], ep["env_idx"])
            replay_episodes.append(
                {
                    "label": f"{label} | #{ep['scenario_idx']} | R={ep['total_reward']:.2f} | load={ep['peak_load_kn']:.1f}kN",
                    "outcome": ep["outcome_name"],
                    "frames": frames,
                }
            )

        replay_path = ROOT / "results" / "phase3_replays.html"
        write_replay_html(replay_episodes, cfg, replay_path)

        lines.extend(["", f"## Best and worst episodes (`ours` seed {best_seed})", ""])
        for label, ep in selected:
            lines.append(
                f"- **{label}** (scenario #{ep['scenario_idx']}): outcome={ep['outcome_name']}, "
                f"R={ep['total_reward']:.2f}, peak_load={ep['peak_load_kn']:.1f} kN, "
                f"offset={ep['final_offset_m']:.2f} m, effort={ep['cable_effort']:.2f}, "
                f"terms={ {k: round(v, 2) for k, v in ep['reward_terms'].items()} }"
            )
        replay_summary = {"best_seed": best_seed, "selected": selected, "replay_html": str(replay_path.relative_to(ROOT))}

    md_text = "\n".join(lines) + "\n"
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(json.dumps({"rows": rows, "replays": replay_summary}, indent=2), encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
