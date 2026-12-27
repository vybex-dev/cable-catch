"""Mean wind and Dryden-style atmospheric gusts, batched across environments."""

import numpy as np


class WindField:
    """Steady horizontal mean wind plus discrete Dryden-style 3D turbulence."""

    def __init__(
        self,
        n: int,
        rng: np.random.Generator,
        cfg: dict,
        mean_speed: float,
        enabled: bool = True,
        gusts_enabled: bool = True,
    ):
        self.n = n
        self.rng = rng
        self.cfg = cfg
        self.enabled = bool(enabled)
        self.gusts_enabled = bool(enabled and gusts_enabled)
        self.mean_speed = np.full(n, float(mean_speed) if enabled else 0.0)
        self.mean = np.zeros((n, 3))
        self.gust = np.zeros((n, 3))
        self.tau = np.ones((n, 3))
        self.sigma = np.zeros((n, 3))

        if not self.enabled:
            return

        self._update_params(np.ones(n, dtype=bool))
        self.reset(np.ones(n, dtype=bool))

    def _update_params(self, mask: np.ndarray):
        w = self.cfg["wind"]
        spd = self.mean_speed[mask]
        v_ref = np.maximum(spd, 1.0)
        tau_h = w["length_scale_horizontal"] / v_ref
        tau_v = w["length_scale_vertical"] / v_ref
        self.tau[mask] = np.stack([tau_h, tau_h, tau_v], axis=1)
        self.sigma[mask] = np.stack(
            [
                w["gust_intensity"] * spd,
                w["gust_intensity"] * spd,
                w["vertical_gust_intensity"] * spd,
            ],
            axis=1,
        )

    def reset(self, mask: np.ndarray, mean_speed: np.ndarray | float | None = None):
        """Sample new wind directions and initial gusts where `mask` is True."""
        count = int(np.sum(mask))
        if count == 0:
            return
        if mean_speed is not None:
            self.mean_speed[mask] = np.broadcast_to(np.asarray(mean_speed, dtype=np.float64), (count,))
            self._update_params(mask)
        if not self.enabled:
            self.mean[mask] = 0.0
            self.gust[mask] = 0.0
            return
        active = self.mean_speed[mask] > 0.0
        angles = self.rng.uniform(0.0, 2.0 * np.pi, count)
        spd = np.where(active, self.mean_speed[mask], 0.0)
        self.mean[mask] = spd[:, None] * np.stack([np.cos(angles), np.sin(angles), np.zeros(count)], axis=1)
        if self.gusts_enabled:
            self.gust[mask] = self.rng.normal(0.0, 1.0, size=(count, 3)) * self.sigma[mask]
        else:
            self.gust[mask] = 0.0

    def step(self, dt: float) -> np.ndarray:
        """Advance gusts by `dt` and return current world-frame wind (N, 3)."""
        if not self.enabled or not self.gusts_enabled or not np.any(self.sigma):
            return self.mean
        decay = np.exp(-dt / self.tau)
        noise_scale = self.sigma * np.sqrt(1.0 - decay * decay)
        self.gust = decay * self.gust + noise_scale * self.rng.normal(size=(self.n, 3))
        return self.mean + self.gust

    def current(self) -> np.ndarray:
        """Current world-frame wind (N, 3) without advancing time."""
        if not self.enabled:
            return self.mean
        return self.mean + self.gust
