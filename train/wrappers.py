"""Training reward wrappers that leave env/core.py and its logged reward terms untouched."""

import numpy as np

from env import CableCatchVecEnv
from sim import quat
from sim.state import OUTWARD


def safe_clearance_target_score(vec: CableCatchVecEnv, scale: float = 10.0) -> np.ndarray:
    """Per-cable tracking score in [0, 1] toward a safe-clearance catch target.

    Keeps extra clearance above z_hook = 6 m to avoid body strikes during descent,
    closes to the middle of the catch window near contact, and holds engaged cables.
    """
    b = vec.cfg["booster"]
    plane = vec.cfg["cables"]["plane_height"]
    pose = vec.deck(vec.state.t)
    deck_rot = quat.to_matrix(pose.quat)
    rot = quat.to_matrix(vec.state.quat)

    axis_world = rot[:, :, 2]
    hook_world = vec.state.pos + (b["hook_height"] - b["com_height"]) * axis_world
    rel_hook = np.einsum("nij,ni->nj", deck_rot, hook_world - pose.pos)
    z_hook = rel_hook[:, 2] - plane

    base_world = vec.state.pos - b["com_height"] * axis_world
    base = np.einsum("nij,ni->nj", deck_rot, base_world - pose.pos)
    axis = np.einsum("nij,ni->nj", deck_rot, axis_world)
    along = (plane - base[:, 2]) / np.maximum(axis[:, 2], 0.5)
    centre = base[:, :2] + along[:, None] * axis[:, :2]

    middle = 0.5 * (b["radius"] + b["hook_tip_radius"])
    gap = middle + np.clip((z_hook - 6.0) * 0.25, 0.0, 3.0)
    target = gap[:, None] + centre @ OUTWARD.T
    target = np.where(vec.state.engaged, vec.state.cable_pos, target)
    err = np.abs(vec.state.cable_pos - target)
    wide = np.maximum(1.0 - err / scale, 0.0)
    near = np.exp(-0.5 * err)
    return np.mean(0.5 * wide + 0.5 * near, axis=1)


class SafeDenseTrackingWrapper:
    """Adds a per-step safe-clearance tracking bonus on non-terminated transitions.

    If `decay_steps` is set, the tracking weight decays linearly from `weight`
    to 0.0 over `decay_steps` environment steps.
    """

    def __init__(
        self,
        env: CableCatchVecEnv,
        weight: float = 0.12,
        scale: float = 10.0,
        decay_steps: int | None = None,
    ):
        self.env = env
        self.weight = float(weight)
        self.scale = float(scale)
        self.decay_steps = decay_steps
        self.steps_elapsed = 0
        self.env.auto_reset = False

    def __getattr__(self, name: str):
        return getattr(self.env, name)

    @property
    def current_weight(self) -> float:
        if self.weight == 0.0:
            return 0.0
        if self.decay_steps is None or self.decay_steps <= 0:
            return self.weight
        frac = max(0.0, 1.0 - self.steps_elapsed / self.decay_steps)
        return self.weight * frac

    def reset(self, seed: int | None = None):
        return self.env.reset(seed=seed)

    def step(self, action: np.ndarray):
        self.env.auto_reset = False
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.steps_elapsed += self.env.num_envs

        w = self.current_weight
        if w > 0.0:
            score = safe_clearance_target_score(self.env, scale=self.scale)
            bonus = np.where(~terminated, w * score, 0.0)
            reward = (reward + bonus).astype(np.float32)

        done = terminated | truncated
        if done.any():
            info["final_observation"] = obs.copy()
            if "critic_obs" in info:
                info["final_critic_obs"] = info["critic_obs"].copy()
            obs, critic_obs = self.env.reset_envs(done)
            if critic_obs is not None:
                info["critic_obs"] = critic_obs

        return obs, reward, terminated, truncated, info
