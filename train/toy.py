"""Solve a standard continuous Gymnasium toy task (Pendulum-v1) with our PPO.

    uv run python -m train.toy
"""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from ppo import PPOAgent, PPOConfig

ROOT = Path(__file__).resolve().parent.parent


class BatchedPendulum:
    """Vectorized Gymnasium Pendulum-v1 adapter with actions in [-1, 1]."""

    def __init__(self, num_envs: int = 16, seed: int = 0):
        self.num_envs = num_envs
        self.seed = seed
        self.vec = gym.vector.SyncVectorEnv(
            [lambda: gym.make("Pendulum-v1") for _ in range(num_envs)],
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )

    def reset(self):
        obs, info = self.vec.reset(seed=self.seed)
        return np.asarray(obs, dtype=np.float32), info

    def step(self, action: np.ndarray):
        scaled = 2.0 * np.clip(action, -1.0, 1.0)
        obs, reward, terminated, truncated, info = self.vec.step(scaled)
        # In Gymnasium SyncVectorEnv, final_obs is placed in info["final_obs"] when done.
        out_info = {}
        if "final_obs" in info:
            final_obs = np.zeros_like(obs, dtype=np.float32)
            for i, fo in enumerate(info["final_obs"]):
                if fo is not None:
                    final_obs[i] = fo
            out_info["final_observation"] = final_obs
        return (
            np.asarray(obs, dtype=np.float32),
            np.asarray(reward, dtype=np.float32),
            np.asarray(terminated, dtype=bool),
            np.asarray(truncated, dtype=bool),
            out_info,
        )

    def close(self):
        self.vec.close()


def evaluate_pendulum(agent: PPOAgent, num_episodes: int = 20, seed: int = 999) -> float:
    env = gym.make("Pendulum-v1")
    returns = []
    for i in range(num_episodes):
        obs, _ = env.reset(seed=seed + i)
        done = False
        ep_ret = 0.0
        while not done:
            act = agent.act(np.asarray(obs, dtype=np.float32)[None, :], deterministic=True)[0]
            obs, r, term, trunc, _ = env.step(2.0 * np.clip(act, -1.0, 1.0))
            ep_ret += float(r)
            done = term or trunc
        returns.append(ep_ret)
    env.close()
    return float(np.mean(returns))


def main():
    env = BatchedPendulum(num_envs=16, seed=0)
    cfg = PPOConfig(
        num_envs=16,
        num_steps=200,
        minibatch_size=256,
        update_epochs=10,
        gamma=0.9,
        gae_lambda=0.95,
        clip_coef=0.2,
        lr=1e-3,
        lr_decay=True,
        ent_coef=0.0,
        hidden_sizes=(128, 128),
        seed=0,
    )
    agent = PPOAgent(obs_dim=3, act_dim=1, config=cfg)

    def on_eval(a: PPOAgent, update: int, step: int) -> dict:
        mean_ret = evaluate_pendulum(a, num_episodes=20, seed=1000)
        print(f"Pendulum update {update:3d} (step {step:7d}): eval_return = {mean_ret:7.1f}")
        return {"pendulum_eval_return": mean_ret}

    history = agent.train(
        env,
        total_timesteps=400_000,
        log_dir=ROOT / "results" / "tb" / "toy_pendulum",
        eval_callback=on_eval,
        eval_every_updates=10,
    )
    env.close()
    final_ret = evaluate_pendulum(agent, num_episodes=50, seed=2000)
    print(f"Final Pendulum-v1 eval (50 episodes): {final_ret:.1f}")

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "toy_pendulum.json").write_text(
        json.dumps({"final_eval_return": final_ret, "history": history}, indent=2),
        encoding="utf-8",
    )
    assert final_ret > -250.0, f"Pendulum-v1 not solved: {final_ret:.1f}"


if __name__ == "__main__":
    main()
