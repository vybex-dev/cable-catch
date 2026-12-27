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
        self.mean_speed = mean_speed
        self.enabled = enabled and mean_speed > 0.0
        self.gusts_enabled = self.enabled and gusts_enabled
        self.mean = np.zeros((n, 3))
        self.gust = np.zeros((n, 3))

        if not self.enabled:
            return

        w = cfg["wind"]
        # Dryden gust standard deviations and correlation times tau = L / V.
        v_ref = max(mean_speed, 1.0)
        tau_h = w["length_scale_horizontal"] / v_ref
        tau_v = w["length_scale_vertical"] / v_ref
        self.tau = np.array([tau_h, tau_h, tau_v])
        self.sigma = np.array([
            w["gust_intensity"] * mean_speed,
            w["gust_intensity"] * mean_speed,
            w["vertical_gust_intensity"] * mean_speed,
        ])
        self.reset(np.ones(n, dtype=bool))

    def reset(self, mask: np.ndarray):
        """Sample new wind directions and initial gusts where `mask` is True."""
        count = int(np.sum(mask))
        if count == 0 or not self.enabled:
            return
        angles = self.rng.uniform(0.0, 2.0 * np.pi, count)
        self.mean[mask] = self.mean_speed * np.stack(
            [np.cos(angles), np.sin(angles), np.zeros(count)], axis=1
        )
        if self.gusts_enabled:
            self.gust[mask] = self.rng.normal(0.0, self.sigma, size=(count, 3))
        else:
            self.gust[mask] = 0.0

    def step(self, dt: float) -> np.ndarray:
        """Advance gusts by `dt` and return current world-frame wind (N, 3)."""
        if not self.enabled:
            return self.mean
        if not self.gusts_enabled:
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
