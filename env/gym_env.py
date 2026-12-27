"""Single-environment Gymnasium wrapper around CableCatchVecEnv."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.core import ACT_DIM, OBS_DIM, CableCatchVecEnv


class CableCatchEnv(gym.Env):
    """Gymnasium-compatible single-environment interface for CableCatch."""

    metadata = {"render_modes": []}

    def __init__(self, **kwargs):
        super().__init__()
        kwargs.setdefault("auto_reset", False)
        self.vec = CableCatchVecEnv(num_envs=1, **kwargs)
        obs_dim = OBS_DIM * self.vec.history_len
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        obs, info = self.vec.reset(seed=seed)
        return obs[0], info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.vec.step(action)
        settle_t = float(info["settle_time"][0])
        step_info = {
            "reward_terms": {k: float(v[0]) for k, v in info["reward_terms"].items()},
            "outcome": int(info["outcome"][0]),
            "peak_load": float(info["peak_load"][0]),
            "final_offset": float(info["final_offset"][0]),
            "settle_time": None if np.isnan(settle_t) else settle_t,
            "cable_effort": float(info["cable_effort"][0]),
            "episode_time": float(info["episode_time"][0]),
        }
        return obs[0], float(reward[0]), bool(terminated[0]), bool(truncated[0]), step_info
