"""Stable-Baselines3 VecEnv adapter for CableCatchVecEnv."""

from typing import Any

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from env import ACT_DIM, OBS_DIM, CableCatchVecEnv


class SB3VecEnvAdapter(VecEnv):
    """Wraps `CableCatchVecEnv` as an SB3 `VecEnv` without Python per-env loops."""

    def __init__(self, vec_env: CableCatchVecEnv):
        self.vec = vec_env
        obs_dim = OBS_DIM * vec_env.history_len
        obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        act_space = spaces.Box(low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.render_mode = None
        super().__init__(vec_env.num_envs, obs_space, act_space)
        self._actions: np.ndarray | None = None
        self._ep_returns = np.zeros(self.num_envs, dtype=np.float64)
        self._ep_lengths = np.zeros(self.num_envs, dtype=np.int64)

    def reset(self) -> np.ndarray:
        obs, _ = self.vec.reset()
        self._ep_returns[:] = 0.0
        self._ep_lengths[:] = 0
        return obs

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = actions

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        obs, rewards, terminated, truncated, info = self.vec.step(self._actions)
        self._ep_returns += rewards
        self._ep_lengths += 1
        dones = np.asarray(terminated, dtype=bool) | np.asarray(truncated, dtype=bool)

        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        if dones.any():
            final_obs = info.get("final_observation", obs)
            outcomes = info["outcome"]
            for idx in np.flatnonzero(dones):
                ep_info = {
                    "r": float(self._ep_returns[idx]),
                    "l": int(self._ep_lengths[idx]),
                    "outcome": int(outcomes[idx]),
                }
                infos[idx]["episode"] = ep_info
                infos[idx]["terminal_observation"] = final_obs[idx]
                infos[idx]["TimeLimit.truncated"] = bool(truncated[idx] and not terminated[idx])
                infos[idx]["outcome"] = int(outcomes[idx])
            self._ep_returns[dones] = 0.0
            self._ep_lengths[dones] = 0
        return obs, rewards, dones, infos

    def close(self) -> None:
        pass

    def get_attr(self, attr_name: str, indices=None) -> list[Any]:
        target = self._get_indices(indices)
        return [getattr(self.vec, attr_name) for _ in target]

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        setattr(self.vec, attr_name, value)

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs) -> list[Any]:
        target = self._get_indices(indices)
        fn = getattr(self.vec, method_name)
        res = fn(*method_args, **method_kwargs)
        return [res for _ in target]

    def env_is_wrapped(self, wrapper_class: type, indices=None) -> list[bool]:
        target = self._get_indices(indices)
        return [False for _ in target]

    def seed(self, seed: int | None = None) -> list[int | None]:
        if seed is not None:
            self.vec.reset(seed=seed)
        return [seed for _ in range(self.num_envs)]
