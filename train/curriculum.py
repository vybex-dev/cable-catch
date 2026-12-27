"""Curriculum manager and training environment wrapper for Phase 4."""

from collections import deque

import numpy as np

from env import CableCatchVecEnv
from sim.state import CAUGHT
from train.wrappers import safe_clearance_target_score

# Promotion catch-rate thresholds by level (levels 0-2: 90%, levels 3-4: 85%).
PROMOTE_THRESHOLDS = {
    0: 0.90,
    1: 0.90,
    2: 0.90,
    3: 0.85,
    4: 0.85,
}
MAX_LEVEL = 5


class Phase4TrainingEnv:
    """Batched training wrapper combining curriculum levels 0-5 and decaying dense shaping."""

    def __init__(
        self,
        num_envs: int,
        cfg: dict,
        seed: int = 0,
        history_len: int = 8,
        privileged_critic: bool = True,
        curriculum_enabled: bool = True,
        randomize_enabled: bool = True,
        shaping_enabled: bool = True,
        dense_weight: float = 0.12,
        dense_decay_steps: int | None = None,
        dense_hold_steps: int | None = None,
        dense_zero_steps: int | None = None,
        promo_window: int = 2000,
        replay_prob: float = 0.20,
    ):
        self.curriculum_enabled = bool(curriculum_enabled)
        self.randomize_enabled = bool(randomize_enabled)
        self.shaping_enabled = bool(shaping_enabled)
        self.dense_weight = float(dense_weight) if shaping_enabled else 0.0
        self.dense_decay_steps = dense_decay_steps
        self.dense_hold_steps = dense_hold_steps
        self.dense_zero_steps = dense_zero_steps
        self.decay_start_step: int | None = None
        self.promo_window = int(promo_window)
        self.replay_prob = float(replay_prob)

        # Initialize all disturbance modules so per-env curriculum masks can activate them dynamically.
        self.vec = CableCatchVecEnv(
            num_envs=num_envs,
            cfg=cfg,
            seed=seed,
            preset="rough",
            large_error=True,
            ship_motion=True,
            wind_enabled=True,
            gusts_enabled=True,
            noise_enabled=True,
            delay_enabled=True,
            dropout_enabled=True,
            faults_enabled=True,
            history_len=history_len,
            shaping_enabled=shaping_enabled,
            privileged_critic=privileged_critic,
            randomize_physics=randomize_enabled,
            auto_reset=False,
        )
        self.rng = np.random.default_rng(seed + 17)
        self.level = 0 if self.curriculum_enabled else MAX_LEVEL
        self.env_levels = np.full(num_envs, self.level, dtype=int)
        self.level_outcomes: deque[float] = deque(maxlen=self.promo_window)
        self.per_level_outcomes: dict[int, deque[float]] = {
            lvl: deque(maxlen=self.promo_window) for lvl in range(MAX_LEVEL + 1)
        }
        self.steps_elapsed = 0

    @property
    def num_envs(self) -> int:
        return self.vec.num_envs

    @property
    def critic_obs_dim(self) -> int:
        return self.vec.critic_obs_dim

    @property
    def current_dense_weight(self) -> float:
        if self.dense_weight == 0.0:
            return 0.0
        # Hold/zero schedule: hold until level 5 (when curriculum is active) or hold_steps, zero by zero_steps.
        if self.dense_zero_steps is not None:
            if self.decay_start_step is None:
                if self.dense_hold_steps is not None and self.steps_elapsed >= self.dense_hold_steps:
                    self.decay_start_step = self.dense_hold_steps
                else:
                    return self.dense_weight
            if self.steps_elapsed >= self.dense_zero_steps:
                return 0.0
            span = max(self.dense_zero_steps - self.decay_start_step, 1)
            frac = max(0.0, 1.0 - (self.steps_elapsed - self.decay_start_step) / span)
            return self.dense_weight * frac
        if self.dense_decay_steps is None or self.dense_decay_steps <= 0:
            return self.dense_weight
        frac = max(0.0, 1.0 - self.steps_elapsed / self.dense_decay_steps)
        return self.dense_weight * frac

    @property
    def current_level_catch_rate(self) -> float:
        if not self.level_outcomes:
            return 0.0
        return float(np.mean(self.level_outcomes))

    @property
    def level_catch_rates(self) -> dict[int, float]:
        """Rolling catch rate per curriculum level (NaN if no finished episodes yet)."""
        return {
            lvl: float(np.mean(buf)) if buf else float("nan")
            for lvl, buf in self.per_level_outcomes.items()
        }

    def _sample_levels(self, count: int) -> np.ndarray:
        if not self.curriculum_enabled or self.level == 0:
            return np.full(count, self.level, dtype=int)
        replay = self.rng.random(count) < self.replay_prob
        earlier = self.rng.integers(0, self.level, size=count)
        return np.where(replay, earlier, self.level)

    def _build_overrides(self, levels: np.ndarray) -> dict:
        n = levels.size
        p = self.vec.cfg["presets"]

        large_error = levels >= 1
        rand_phys = self.randomize_enabled & (levels >= 2)
        noise = levels >= 4
        delay = levels >= 4

        heave = np.zeros(n)
        roll_deg = np.zeros(n)
        pitch_deg = np.zeros(n)
        mean_wind = np.zeros(n)
        dropout = np.zeros(n, dtype=bool)
        faults = np.zeros(n, dtype=bool)

        # Level 2: wind and gusts up to rough (12 m/s).
        m2 = levels == 2
        if m2.any():
            mean_wind[m2] = self.rng.uniform(2.0, p["rough"]["mean_wind"], size=int(m2.sum()))

        # Levels 3 & 4: ship motion + wind spanning calm..rough.
        m34 = (levels == 3) | (levels == 4)
        if m34.any():
            u = self.rng.uniform(0.0, 1.0, size=int(m34.sum()))
            heave[m34] = p["moderate"]["heave"] + u * (p["rough"]["heave"] - p["moderate"]["heave"])
            roll_deg[m34] = p["moderate"]["roll_deg"] + u * (p["rough"]["roll_deg"] - p["moderate"]["roll_deg"])
            pitch_deg[m34] = p["moderate"]["pitch_deg"] + u * (p["rough"]["pitch_deg"] - p["moderate"]["pitch_deg"])
            mean_wind[m34] = p["moderate"]["mean_wind"] + u * (p["rough"]["mean_wind"] - p["moderate"]["mean_wind"])

        # Level 5: full distribution (30% moderate, 35% rough, 15% extreme, 20% moderate+faults).
        m5 = levels == 5
        if m5.any():
            idx5 = np.flatnonzero(m5)
            draws = self.rng.random(idx5.size)
            for k, env_i in enumerate(idx5):
                d = draws[k]
                if d < 0.30:
                    pr = p["moderate"]
                elif d < 0.65:
                    pr = p["rough"]
                elif d < 0.80:
                    pr = p["extreme"]
                else:
                    pr = p["moderate"]
                    dropout[env_i] = True
                    faults[env_i] = True
                heave[env_i] = pr["heave"]
                roll_deg[env_i] = pr["roll_deg"]
                pitch_deg[env_i] = pr["pitch_deg"]
                mean_wind[env_i] = pr["mean_wind"]

        return dict(
            large_error=large_error,
            randomize_physics=rand_phys,
            heave=heave,
            roll_deg=roll_deg,
            pitch_deg=pitch_deg,
            mean_wind=mean_wind,
            noise_enabled=noise,
            delay_enabled=delay,
            dropout_enabled=dropout,
            faults_enabled=faults,
        )

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed + 17)
            self.vec.reset(seed=seed)
        mask = np.ones(self.num_envs, dtype=bool)
        levels = self._sample_levels(self.num_envs)
        self.env_levels[:] = levels
        obs, critic_obs = self.vec.reset_envs(mask, **self._build_overrides(levels))
        info = {"state": self.vec.state}
        if critic_obs is not None:
            info["critic_obs"] = critic_obs
        return obs, info

    def _maybe_promote(self) -> None:
        if not self.curriculum_enabled or self.level >= MAX_LEVEL:
            return
        if len(self.level_outcomes) < self.promo_window:
            return
        threshold = PROMOTE_THRESHOLDS[self.level]
        if self.current_level_catch_rate >= threshold:
            self.level += 1
            self.level_outcomes.clear()
            if self.level >= MAX_LEVEL and self.decay_start_step is None:
                self.decay_start_step = self.steps_elapsed

    def step(self, action: np.ndarray):
        obs, reward, terminated, truncated, info = self.vec.step(action)
        self.steps_elapsed += self.num_envs

        w = self.current_dense_weight
        if w > 0.0:
            score = safe_clearance_target_score(self.vec)
            bonus = np.where(~terminated, w * score, 0.0)
            reward = (reward + bonus).astype(np.float32)

        done = terminated | truncated
        if done.any():
            outcomes = info["outcome"]
            for idx in np.flatnonzero(done):
                lvl = int(self.env_levels[idx])
                caught = 1.0 if int(outcomes[idx]) == CAUGHT else 0.0
                self.per_level_outcomes[lvl].append(caught)
                if lvl == self.level:
                    self.level_outcomes.append(caught)
            self._maybe_promote()

            info["final_observation"] = obs.copy()
            if "critic_obs" in info:
                info["final_critic_obs"] = info["critic_obs"].copy()

            done_indices = np.flatnonzero(done)
            new_levels = self._sample_levels(done_indices.size)
            self.env_levels[done_indices] = new_levels
            obs, critic_obs = self.vec.reset_envs(done, **self._build_overrides(new_levels))
            if critic_obs is not None:
                info["critic_obs"] = critic_obs

        return obs, reward, terminated, truncated, info
