"""Train SB3 PPO and our PPO on calm conditions across seeds.

    uv run python -m train.train_calm --seeds 0 1 2 --updates 40
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO as SB3PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from env import ACT_DIM, OBS_DIM, CableCatchVecEnv, condition_kwargs
from eval.heldout import HELD_OUT_COUNT, evaluate_controller
from ppo import PPOAgent, PPOConfig
from sim.config import load_config
from sim.state import CAUGHT
from train.sb3_adapter import SB3VecEnvAdapter
from train.wrappers import SafeDenseTrackingWrapper

ROOT = Path(__file__).resolve().parent.parent
PHASE3_DIR = ROOT / "results" / "phase3"


def eval_calm_slice(controller_fn, num_scenarios: int = 200, cfg: dict | None = None) -> dict:
    """Fast held-out calm evaluation for learning curve checkpoints."""
    return evaluate_controller(
        controller_fn,
        condition="calm",
        num_scenarios=num_scenarios,
        history_len=1,
        uses_env=False,
        batch_size=min(200, num_scenarios),
        cfg=cfg,
    )


class SB3CalmCallback(BaseCallback):
    """Logs rollout catch rate and periodic held-out calm eval catch rate for SB3."""

    def __init__(self, vec_norm: VecNormalize, eval_every: int, eval_scenarios: int, cfg: dict):
        super().__init__()
        self.vec_norm = vec_norm
        self.eval_every = eval_every
        self.eval_scenarios = eval_scenarios
        self.cfg = cfg
        self.rollout_idx = 0
        self.curve: list[dict] = []

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        self.rollout_idx += 1
        ep_buf = list(self.model.ep_info_buffer)
        ep_rew = float(np.mean([e["r"] for e in ep_buf])) if ep_buf else float("nan")
        ep_len = float(np.mean([e["l"] for e in ep_buf])) if ep_buf else float("nan")
        catches = [1.0 if e.get("outcome") == CAUGHT else 0.0 for e in ep_buf if "outcome" in e]
        train_catch = float(np.mean(catches)) if catches else float("nan")

        row = {
            "update": self.rollout_idx,
            "global_step": int(self.num_timesteps),
            "ep_rew_mean": ep_rew,
            "ep_len_mean": ep_len,
            "train_catch_rate": train_catch,
        }
        if self.eval_every > 0 and self.rollout_idx % self.eval_every == 0:
            def act_fn(obs: np.ndarray) -> np.ndarray:
                norm_obs = self.vec_norm.normalize_obs(obs).astype(np.float32)
                action, _ = self.model.predict(norm_obs, deterministic=True)
                return action

            res = eval_calm_slice(act_fn, num_scenarios=self.eval_scenarios, cfg=self.cfg)
            row["eval_catch_rate"] = res["catch_rate"]
            self.logger.record("eval/catch_rate", res["catch_rate"])
            print(
                f"  [sb3] update {self.rollout_idx:3d} step {self.num_timesteps:8d} | "
                f"train_catch={train_catch:5.1%} eval_catch={res['catch_rate']:5.1%} rew={ep_rew:6.2f}",
                flush=True,
            )
        self.curve.append(row)


def train_ours(
    seed: int,
    updates: int,
    eval_every: int,
    eval_scenarios: int,
    device: str,
    cfg: dict,
    dense_weight: float = 0.12,
    init_log_std: float = -0.5,
    early_update: int = 10,
    middle_update: int = 45,
) -> dict:
    ppo_cfg = PPOConfig(
        num_envs=512,
        num_steps=128,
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
        clip_obs=10.0,
        device=device,
        seed=seed,
    )
    total_timesteps = updates * ppo_cfg.num_envs * ppo_cfg.num_steps
    raw_env = CableCatchVecEnv(num_envs=ppo_cfg.num_envs, cfg=cfg, seed=seed, history_len=1, **condition_kwargs("calm"))
    env = SafeDenseTrackingWrapper(raw_env, weight=dense_weight)
    agent = PPOAgent(obs_dim=OBS_DIM, act_dim=ACT_DIM, config=ppo_cfg)

    ckpt_dir = PHASE3_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    early_target = min(max(early_update, 1), updates) if early_update > 0 else 0
    middle_target = min(max(middle_update, 1), updates) if middle_update > 0 else 0

    def on_update(a: PPOAgent, update: int, step: int) -> dict:
        if update == early_target:
            a.save_checkpoint(ckpt_dir / f"ours_seed{seed}_early.pt", extra={"update": update})
            a.export_npz(ckpt_dir / f"ours_seed{seed}_early.npz", include_critic=True)
        if update == middle_target:
            a.save_checkpoint(ckpt_dir / f"ours_seed{seed}_middle.pt", extra={"update": update})
            a.export_npz(ckpt_dir / f"ours_seed{seed}_middle.npz", include_critic=True)
        if eval_every > 0 and (update % eval_every == 0 or update == updates):
            res = eval_calm_slice(lambda o: a.act(o, deterministic=True), num_scenarios=eval_scenarios, cfg=cfg)
            print(f"  [ours] update {update:3d} step {step:8d} | eval_catch={res['catch_rate']:5.1%}", flush=True)
            return {"catch_rate": res["catch_rate"]}
        return {}

    t0 = time.perf_counter()
    history = agent.train(
        env,
        total_timesteps=total_timesteps,
        log_dir=PHASE3_DIR / "tb" / f"ours_seed{seed}",
        eval_callback=on_update,
        eval_every_updates=1,
    )
    elapsed = time.perf_counter() - t0

    ckpt_path = ckpt_dir / f"ours_seed{seed}.pt"
    npz_path = ckpt_dir / f"ours_seed{seed}.npz"
    agent.save_checkpoint(ckpt_path, extra={"elapsed_s": elapsed})
    agent.export_npz(npz_path, include_critic=True)

    full_eval = evaluate_controller(
        lambda o: agent.act(o, deterministic=True),
        condition="calm",
        num_scenarios=HELD_OUT_COUNT,
        history_len=1,
        cfg=cfg,
    )
    full_eval["algo"] = "ours"
    full_eval["seed"] = seed
    full_eval["elapsed_s"] = elapsed

    curve_path = PHASE3_DIR / "curves" / f"ours_seed{seed}.json"
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    curve_path.write_text(json.dumps({"history": history, "final_eval": full_eval}, indent=2), encoding="utf-8")
    lo, hi = full_eval["ci_95"]
    print(f"[ours seed={seed}] done in {elapsed:.1f}s | held-out calm: {full_eval['catch_rate']:.1%} [{lo:.1%}, {hi:.1%}]")
    return full_eval


def train_sb3(
    seed: int,
    updates: int,
    eval_every: int,
    eval_scenarios: int,
    device: str,
    cfg: dict,
    dense_weight: float = 0.12,
    init_log_std: float = -0.5,
) -> dict:
    num_envs = 512
    num_steps = 128
    total_timesteps = updates * num_envs * num_steps

    raw_vec = CableCatchVecEnv(num_envs=num_envs, cfg=cfg, seed=seed, history_len=1, **condition_kwargs("calm"))
    wrapped_vec = SafeDenseTrackingWrapper(raw_vec, weight=dense_weight)
    sb3_vec = SB3VecEnvAdapter(wrapped_vec)
    vec_norm = VecNormalize(sb3_vec, norm_obs=True, norm_reward=False, clip_obs=10.0)

    model = SB3PPO(
        policy="MlpPolicy",
        env=vec_norm,
        learning_rate=lambda progress_remaining: progress_remaining * 3e-4,
        n_steps=num_steps,
        batch_size=4096,
        n_epochs=10,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            activation_fn=torch.nn.Tanh,
            log_std_init=init_log_std,
        ),
        tensorboard_log=str(PHASE3_DIR / "tb"),
        seed=seed,
        device=device,
        verbose=0,
    )
    cb = SB3CalmCallback(vec_norm=vec_norm, eval_every=eval_every, eval_scenarios=eval_scenarios, cfg=cfg)

    t0 = time.perf_counter()
    model.learn(total_timesteps=total_timesteps, callback=cb, tb_log_name=f"sb3_seed{seed}")
    elapsed = time.perf_counter() - t0

    ckpt_dir = PHASE3_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(ckpt_dir / f"sb3_seed{seed}.zip"))
    vec_norm.save(str(ckpt_dir / f"sb3_seed{seed}_vecnorm.pkl"))

    def act_fn(obs: np.ndarray) -> np.ndarray:
        norm_obs = vec_norm.normalize_obs(obs).astype(np.float32)
        action, _ = model.predict(norm_obs, deterministic=True)
        return action

    full_eval = evaluate_controller(
        act_fn,
        condition="calm",
        num_scenarios=HELD_OUT_COUNT,
        history_len=1,
        cfg=cfg,
    )
    full_eval["algo"] = "sb3"
    full_eval["seed"] = seed
    full_eval["elapsed_s"] = elapsed

    curve_path = PHASE3_DIR / "curves" / f"sb3_seed{seed}.json"
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    curve_path.write_text(json.dumps({"history": cb.curve, "final_eval": full_eval}, indent=2), encoding="utf-8")
    lo, hi = full_eval["ci_95"]
    print(f"[sb3  seed={seed}] done in {elapsed:.1f}s | held-out calm: {full_eval['catch_rate']:.1%} [{lo:.1%}, {hi:.1%}]")
    return full_eval


def main():
    parser = argparse.ArgumentParser(description="Train SB3 and our PPO on calm conditions")
    parser.add_argument("--algos", nargs="+", default=["ours", "sb3"], choices=["ours", "sb3"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--updates", type=int, default=75, help="Number of 512x128 rollouts")
    parser.add_argument("--early-update", type=int, default=10, help="Update at which to save early checkpoint (0 disables)")
    parser.add_argument("--middle-update", type=int, default=45, help="Update at which to save middle checkpoint (0 disables)")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-scenarios", type=int, default=200)
    parser.add_argument("--dense-weight", type=float, default=0.12)
    parser.add_argument("--init-log-std", type=float, default=-0.5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    cfg = load_config()
    results = []
    for seed in args.seeds:
        for algo in args.algos:
            print(f"\n=== Training {algo} (seed={seed}, updates={args.updates}) ===")
            if algo == "ours":
                results.append(
                    train_ours(
                        seed, args.updates, args.eval_every, args.eval_scenarios, args.device, cfg,
                        dense_weight=args.dense_weight, init_log_std=args.init_log_std,
                        early_update=args.early_update, middle_update=args.middle_update,
                    )
                )
            else:
                results.append(
                    train_sb3(
                        seed, args.updates, args.eval_every, args.eval_scenarios, args.device, cfg,
                        dense_weight=args.dense_weight, init_log_std=args.init_log_std,
                    )
                )

    summary_path = PHASE3_DIR / "train_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {summary_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
