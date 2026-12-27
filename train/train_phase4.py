"""Phase 4 training script: main model (5 seeds) and 5 ablations (3 seeds each).

    uv run python -m train.train_phase4 --groups main --seeds 0 --updates 120
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from baselines import PredictiveController
from env import ACT_DIM, OBS_DIM
from eval.heldout import ALL_CONDITIONS, HELD_OUT_COUNT, evaluate_controller
from ppo import PPOAgent, PPOConfig
from sim.config import load_config
from train.curriculum import Phase4TrainingEnv

ROOT = Path(__file__).resolve().parent.parent
PHASE4_DIR = ROOT / "results" / "phase4"

RUN_GROUPS: dict[str, dict] = {
    "main": dict(
        history_len=8,
        privileged_critic=True,
        curriculum_enabled=True,
        randomize_enabled=True,
        shaping_enabled=True,
    ),
    "no_history": dict(
        history_len=1,
        privileged_critic=True,
        curriculum_enabled=True,
        randomize_enabled=True,
        shaping_enabled=True,
    ),
    "no_privileged_critic": dict(
        history_len=8,
        privileged_critic=False,
        curriculum_enabled=True,
        randomize_enabled=True,
        shaping_enabled=True,
    ),
    "no_curriculum": dict(
        history_len=8,
        privileged_critic=True,
        curriculum_enabled=False,
        randomize_enabled=True,
        shaping_enabled=True,
    ),
    "no_randomization": dict(
        history_len=8,
        privileged_critic=True,
        curriculum_enabled=True,
        randomize_enabled=False,
        shaping_enabled=True,
    ),
    "no_shaping": dict(
        history_len=8,
        privileged_critic=True,
        curriculum_enabled=True,
        randomize_enabled=True,
        shaping_enabled=False,
    ),
}


def calibrate_obs_norm(
    agent: PPOAgent,
    cfg: dict,
    flags: dict,
    seed: int,
    num_steps: int = 240,
) -> None:
    """Populate frozen obs_norm (and critic_obs_norm) across all curriculum levels 0-5."""
    calib_env = Phase4TrainingEnv(
        num_envs=512,
        cfg=cfg,
        seed=seed + 999,
        history_len=flags["history_len"],
        privileged_critic=flags["privileged_critic"],
        curriculum_enabled=True,
        randomize_enabled=flags["randomize_enabled"],
        shaping_enabled=False,
    )
    # Sample evenly across all 6 levels (0..5) so ship motion, noise, wind, faults are all covered.
    calib_env._sample_levels = lambda count: calib_env.rng.integers(0, 6, size=count)
    rng = np.random.default_rng(seed + 1999)
    pred = PredictiveController(cfg)

    obs, info = calib_env.reset()
    agent.obs_norm.update(obs)
    if agent.critic_obs_norm is not None and "critic_obs" in info:
        agent.critic_obs_norm.update(info["critic_obs"])

    for _ in range(num_steps):
        act = np.clip(pred.act(obs) + rng.normal(0.0, 0.5, size=(512, ACT_DIM)), -1.0, 1.0)
        obs, _, _, _, info = calib_env.step(act)
        agent.obs_norm.update(obs)
        if agent.critic_obs_norm is not None and "critic_obs" in info:
            agent.critic_obs_norm.update(info["critic_obs"])


def train_one(
    group: str,
    seed: int,
    updates: int,
    eval_every: int,
    eval_scenarios: int,
    early_update: int,
    dense_weight: float,
    dense_hold_frac: float,
    dense_zero_frac: float,
    init_log_std: float,
    device: str,
    cfg: dict,
    calm_eval_updates: tuple[int, ...] = (),
    min_level_check: tuple[int, int] | None = None,
) -> dict:
    flags = RUN_GROUPS[group]
    num_envs = 512
    num_steps = 128
    batch_size = num_envs * num_steps
    total_timesteps = updates * batch_size
    hold_steps = int(round(dense_hold_frac * total_timesteps))
    zero_steps = int(round(dense_zero_frac * total_timesteps))

    env = Phase4TrainingEnv(
        num_envs=num_envs,
        cfg=cfg,
        seed=seed,
        history_len=flags["history_len"],
        privileged_critic=flags["privileged_critic"],
        curriculum_enabled=flags["curriculum_enabled"],
        randomize_enabled=flags["randomize_enabled"],
        shaping_enabled=flags["shaping_enabled"],
        dense_weight=dense_weight,
        dense_hold_steps=hold_steps,
        dense_zero_steps=zero_steps,
    )

    obs_dim = OBS_DIM * flags["history_len"]
    ppo_cfg = PPOConfig(
        num_envs=num_envs,
        num_steps=num_steps,
        minibatch_size=4096,
        update_epochs=10,
        gamma=0.995,
        gae_lambda=0.95,
        clip_coef=0.2,
        lr=3e-4,
        lr_decay=True,
        ent_coef=0.005,
        vf_coef=0.5,
        max_grad_norm=0.5,
        hidden_sizes=(256, 256),
        init_log_std=init_log_std,
        clip_vloss=False,
        norm_obs=True,
        freeze_obs_norm=True,
        min_obs_std=1e-2,
        clip_obs=10.0,
        device=device,
        seed=seed,
    )
    agent = PPOAgent(
        obs_dim=obs_dim,
        act_dim=ACT_DIM,
        config=ppo_cfg,
        critic_obs_dim=env.critic_obs_dim,
    )
    calibrate_obs_norm(agent, cfg, flags, seed=seed)

    # Hold LR constant until the dense tracking term starts decaying (level 5 or 65% of updates).
    lr_decay_start_upd: list[int | None] = [None]

    def lr_schedule(update: int, num_updates: int, base_lr: float) -> float:
        # Check trigger even for no_shaping ablation using the same level-5 / hold_steps condition.
        if lr_decay_start_upd[0] is None:
            reached_level5 = env.curriculum_enabled and env.level >= 5
            reached_hold = env.steps_elapsed >= hold_steps
            if env.decay_start_step is not None or reached_level5 or reached_hold:
                lr_decay_start_upd[0] = update
            else:
                return base_lr
        start_u = lr_decay_start_upd[0]
        span = max(num_updates - start_u + 1, 1)
        return base_lr * max(0.0, 1.0 - (update - start_u) / span)

    ckpt_dir = PHASE4_DIR / "checkpoints" / group / f"seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    middle_update = max(updates // 2, 1)

    def on_update(a: PPOAgent, update: int, step: int) -> dict:
        per_lvl = env.level_catch_rates
        out: dict = {
            "curriculum_level": float(env.level),
            "level_catch_rate": env.current_level_catch_rate,
            "dense_weight": env.current_dense_weight,
        }
        for lvl, rate in per_lvl.items():
            if not np.isnan(rate):
                out[f"level_{lvl}_catch_rate"] = rate

        if update == early_update:
            a.save_checkpoint(ckpt_dir / "early.pt", extra={"update": update, "level": env.level})
            a.export_npz(ckpt_dir / "early.npz")
        if update == middle_update:
            a.save_checkpoint(ckpt_dir / "middle.pt", extra={"update": update, "level": env.level})
            a.export_npz(ckpt_dir / "middle.npz")

        lvl_str = " ".join(f"L{lvl}={r:.1%}" for lvl, r in per_lvl.items() if not np.isnan(r))
        print(
            f"  [{group} s={seed}] upd {update:3d}/{updates} step {step:8d} | "
            f"lvl={env.level} ({env.current_level_catch_rate:5.1%}) w={env.current_dense_weight:.3f} "
            f"clip={a.last_clipped_obs_frac:.3%} | {lvl_str}",
            flush=True,
        )

        if update in calm_eval_updates:
            calm_res = evaluate_controller(
                lambda o: a.act(o, deterministic=True),
                condition="calm",
                num_scenarios=HELD_OUT_COUNT,
                history_len=flags["history_len"],
                batch_size=250,
                cfg=cfg,
            )
            out["eval_calm"] = calm_res["catch_rate"]
            out["eval_calm_body_strikes"] = float(calm_res["failure_causes"]["body strike"])
            out["eval_calm_failures"] = calm_res["failure_causes"]
            print(
                f"  [{group} s={seed}] upd {update:3d} calm_eval ({HELD_OUT_COUNT}): "
                f"catch={calm_res['catch_rate']:.1%} fails={calm_res['failure_causes']}",
                flush=True,
            )

        if update == early_update or update % eval_every == 0 or update == updates:
            mod_res = evaluate_controller(
                lambda o: a.act(o, deterministic=True),
                condition="moderate",
                num_scenarios=eval_scenarios,
                history_len=flags["history_len"],
                batch_size=min(200, eval_scenarios),
                cfg=cfg,
            )
            rough_res = evaluate_controller(
                lambda o: a.act(o, deterministic=True),
                condition="rough",
                num_scenarios=eval_scenarios,
                history_len=flags["history_len"],
                batch_size=min(200, eval_scenarios),
                cfg=cfg,
            )
            out["eval_moderate"] = mod_res["catch_rate"]
            out["eval_rough"] = rough_res["catch_rate"]
            print(
                f"  [{group} s={seed}] upd {update:3d}/{updates} eval ({eval_scenarios}): "
                f"mod={mod_res['catch_rate']:5.1%} rough={rough_res['catch_rate']:5.1%}",
                flush=True,
            )

        if min_level_check is not None:
            check_upd, min_lvl = min_level_check
            if update == check_upd and env.level < min_lvl:
                print(
                    f"  [{group} s={seed}] STOPPING at update {update}: "
                    f"curriculum level {env.level} < required {min_lvl}.",
                    flush=True,
                )
                out["_stop"] = True
        return out

    run_cfg = {
        "group": group,
        "seed": seed,
        "updates": updates,
        "early_update": early_update,
        "middle_update": middle_update,
        "dense_weight": dense_weight,
        "dense_hold_frac": dense_hold_frac,
        "dense_zero_frac": dense_zero_frac,
        "init_log_std": init_log_std,
        "flags": flags,
        "ppo": asdict(ppo_cfg),
    }
    (ckpt_dir / "config.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")

    t0 = time.perf_counter()
    history = agent.train(
        env,
        total_timesteps=total_timesteps,
        log_dir=PHASE4_DIR / "tb" / f"{group}_seed{seed}",
        eval_callback=on_update,
        eval_every_updates=1,
        lr_fn=lr_schedule,
    )
    elapsed = time.perf_counter() - t0

    agent.save_checkpoint(ckpt_dir / "final.pt", extra={"update": updates, "level": env.level, "elapsed_s": elapsed})
    agent.export_npz(ckpt_dir / "final.npz")

    curve_path = PHASE4_DIR / "curves" / f"{group}_seed{seed}.json"
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    curve_path.write_text(
        json.dumps({"config": run_cfg, "elapsed_s": elapsed, "final_level": env.level, "history": history}, indent=2),
        encoding="utf-8",
    )

    # Full 1,000-scenario held-out evaluation across all conditions.
    evals = {}
    for cond in ALL_CONDITIONS:
        res = evaluate_controller(
            lambda o: agent.act(o, deterministic=True),
            condition=cond,
            num_scenarios=HELD_OUT_COUNT,
            history_len=flags["history_len"],
            cfg=cfg,
        )
        evals[cond] = res

    eval_path = PHASE4_DIR / "evals" / f"{group}_seed{seed}.json"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps({"config": run_cfg, "elapsed_s": elapsed, "evals": evals}, indent=2), encoding="utf-8")

    print(
        f"[{group} seed={seed}] done in {elapsed:.1f}s (level={env.level}) | "
        f"calm={evals['calm']['catch_rate']:.1%} mod={evals['moderate']['catch_rate']:.1%} "
        f"rough={evals['rough']['catch_rate']:.1%} rough_pert={evals['rough_perturbed']['catch_rate']:.1%} "
        f"extreme={evals['extreme']['catch_rate']:.1%} faults={evals['faults']['catch_rate']:.1%}",
        flush=True,
    )
    return {"group": group, "seed": seed, "elapsed_s": elapsed, "final_level": env.level, "evals": evals}


def main():
    parser = argparse.ArgumentParser(description="Train Phase 4 main model and ablations")
    parser.add_argument("--groups", nargs="+", default=["main"], choices=list(RUN_GROUPS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--updates", type=int, default=180)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-scenarios", type=int, default=200)
    parser.add_argument("--early-update", type=int, default=5)
    parser.add_argument("--dense-weight", type=float, default=0.12)
    parser.add_argument("--dense-hold-frac", type=float, default=0.65)
    parser.add_argument("--dense-zero-frac", type=float, default=0.90)
    parser.add_argument("--init-log-std", type=float, default=-0.5)
    parser.add_argument("--calm-eval-updates", nargs="*", type=int, default=[])
    parser.add_argument("--require-level-by", nargs=2, type=int, metavar=("UPDATE", "LEVEL"), default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    cfg = load_config()
    calm_eval_updates = tuple(args.calm_eval_updates)
    min_level_check = tuple(args.require_level_by) if args.require_level_by is not None else None
    for group in args.groups:
        for seed in args.seeds:
            print(f"\n=== Training {group} (seed={seed}, updates={args.updates}) ===", flush=True)
            train_one(
                group=group,
                seed=seed,
                updates=args.updates,
                eval_every=args.eval_every,
                eval_scenarios=args.eval_scenarios,
                early_update=args.early_update,
                dense_weight=args.dense_weight,
                dense_hold_frac=args.dense_hold_frac,
                dense_zero_frac=args.dense_zero_frac,
                init_log_std=args.init_log_std,
                device=args.device,
                cfg=cfg,
                calm_eval_updates=calm_eval_updates,
                min_level_check=min_level_check,
            )


if __name__ == "__main__":
    main()
