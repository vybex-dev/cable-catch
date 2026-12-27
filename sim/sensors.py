"""Sensor noise, delay, dropout, and cable motor faults."""

import numpy as np

# Booster and ship sensor channel count (everything except cables, prev_action, engaged).
NUM_SENSED = 19

FAULT_NONE = 0
FAULT_REDUCED_SPEED = 1
FAULT_EXTRA_LAG = 2
FAULT_JAMMED = 3
FAULT_NAMES = ("none", "reduced speed", "extra lag", "jammed")


def noise_stds(cfg: dict) -> np.ndarray:
    """Per-channel Gaussian noise standard deviations for the 19 sensed values."""
    s = cfg["sensors"]
    return np.array([
        s["pos_noise_std"], s["pos_noise_std"], s["pos_noise_std"],
        s["vel_noise_std"], s["vel_noise_std"], s["vel_noise_std"],
        s["tilt_noise_std"], s["tilt_noise_std"],
        s["roll_noise_std"], s["roll_noise_std"],
        s["omega_noise_std"], s["omega_noise_std"], s["omega_noise_std"],
        s["ship_angle_noise_std"], s["ship_angle_noise_std"], s["ship_pos_noise_std"],
        s["ship_rate_noise_std"], s["ship_rate_noise_std"], s["ship_vel_noise_std"],
    ])


class SensorModel:
    """Applies delay, Gaussian noise, and dropout to the 19 booster/ship readings."""

    def __init__(
        self,
        n: int,
        rng: np.random.Generator,
        cfg: dict,
        noise_enabled: bool = False,
        delay_enabled: bool = False,
        dropout_enabled: bool = False,
    ):
        self.n = n
        self.rng = rng
        self.cfg = cfg
        self.noise_enabled = noise_enabled
        self.delay_enabled = delay_enabled
        self.dropout_enabled = dropout_enabled

        s = cfg["sensors"]
        hz = cfg["time"]["control_rate_hz"]
        self.min_steps = int(round(s["delay_min"] * hz))
        self.max_steps = max(int(round(s["delay_max"] * hz)), 0)
        self.stds = noise_stds(cfg)
        self.dropout_prob = s["dropout_prob"]

        self.delay_steps = np.zeros(n, dtype=int)
        self.env_noise = np.full(n, bool(noise_enabled), dtype=bool)
        self.env_delay = np.full(n, bool(delay_enabled), dtype=bool)
        self.env_dropout = np.full(n, bool(dropout_enabled), dtype=bool)
        self.buffer = np.zeros((n, self.max_steps + 1, NUM_SENSED))
        self.last_valid = np.zeros((n, NUM_SENSED))
        self.initialized = np.zeros(n, dtype=bool)
        self.reset(np.ones(n, dtype=bool))

    def reset(
        self,
        mask: np.ndarray,
        noise_enabled: np.ndarray | bool | None = None,
        delay_enabled: np.ndarray | bool | None = None,
        dropout_enabled: np.ndarray | bool | None = None,
    ):
        """Reset sensor delay and buffers for environments where `mask` is True."""
        count = int(np.sum(mask))
        if count == 0:
            return
        if noise_enabled is not None:
            self.env_noise[mask] = np.broadcast_to(np.asarray(noise_enabled, dtype=bool), (count,))
        if delay_enabled is not None:
            self.env_delay[mask] = np.broadcast_to(np.asarray(delay_enabled, dtype=bool), (count,))
        if dropout_enabled is not None:
            self.env_dropout[mask] = np.broadcast_to(np.asarray(dropout_enabled, dtype=bool), (count,))

        if self.delay_enabled and self.max_steps > self.min_steps:
            sampled = self.rng.integers(self.min_steps, self.max_steps + 1, size=count)
            self.delay_steps[mask] = np.where(self.env_delay[mask], sampled, 0)
        elif self.delay_enabled:
            self.delay_steps[mask] = np.where(self.env_delay[mask], self.min_steps, 0)
        else:
            self.delay_steps[mask] = 0
        self.buffer[mask] = 0.0
        self.last_valid[mask] = 0.0
        self.initialized[mask] = False

    def observe(self, truth: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """Record `truth` (N, 19) and return delayed, noisy, dropout-affected reading."""
        if mask is None:
            mask = np.ones(self.n, dtype=bool)
        if not mask.any():
            return np.zeros_like(truth)

        uninit = mask & ~self.initialized
        if uninit.any():
            self.buffer[uninit] = truth[uninit, None, :]
            self.last_valid[uninit] = truth[uninit]
            self.initialized[uninit] = True

        # Shift history so index 0 is newest and index k is k control steps old.
        if self.max_steps > 0:
            self.buffer[mask, 1:, :] = self.buffer[mask, :-1, :]
        self.buffer[mask, 0, :] = truth[mask]

        idx = np.flatnonzero(mask)
        reading = np.zeros_like(truth)
        reading[idx] = self.buffer[idx, self.delay_steps[idx]]
        if self.noise_enabled and self.env_noise[idx].any():
            noise = self.rng.normal(0.0, self.stds, size=(idx.size, NUM_SENSED))
            reading[idx] += noise * self.env_noise[idx, None]
        if self.dropout_enabled and self.env_dropout[idx].any():
            dropped = (self.rng.random(idx.size) < self.dropout_prob) & self.env_dropout[idx]
            reading[idx] = np.where(dropped[:, None], self.last_valid[idx], reading[idx])
            self.last_valid[idx] = np.where(dropped[:, None], self.last_valid[idx], reading[idx])
        else:
            self.last_valid[idx] = reading[idx]
        return reading


class FaultModel:
    """Applies per-cable reduced speed, extra actuator lag, or jammed faults."""

    def __init__(
        self,
        n: int,
        rng: np.random.Generator,
        cfg: dict,
        enabled: bool = False,
    ):
        self.n = n
        self.rng = rng
        self.cfg = cfg
        self.enabled = enabled

        f = cfg["faults"]
        self.speed_scale_val = f["speed_scale"]
        dt_ctrl = 1.0 / cfg["time"]["control_rate_hz"]
        self.lag_alpha = 1.0 - np.exp(-dt_ctrl / f["lag_time"]) if f["lag_time"] > 0.0 else 1.0

        self.env_enabled = np.full(n, bool(enabled), dtype=bool)
        self.fault_type = np.zeros((n, 4), dtype=int)
        self.speed_scale = np.ones((n, 4))
        self.lag_state = np.zeros((n, 4))
        self.reset(np.ones(n, dtype=bool))

    def reset(
        self,
        mask: np.ndarray,
        fixed_fault: tuple[int, int] | None = None,
        enabled: np.ndarray | bool | None = None,
    ):
        """Assign faults for environments where `mask` is True.

        fixed_fault, if given, is (cable_index, fault_type).
        """
        count = int(np.sum(mask))
        if count == 0:
            return
        if enabled is not None:
            self.env_enabled[mask] = np.broadcast_to(np.asarray(enabled, dtype=bool), (count,))
        self.fault_type[mask] = FAULT_NONE
        self.speed_scale[mask] = 1.0
        self.lag_state[mask] = 0.0
        if not self.enabled:
            return

        active_mask = mask & self.env_enabled
        active_count = int(np.sum(active_mask))
        if active_count == 0:
            return
        indices = np.flatnonzero(active_mask)
        if fixed_fault is not None:
            cables = np.full(active_count, fixed_fault[0], dtype=int)
            types = np.full(active_count, fixed_fault[1], dtype=int)
        else:
            cables = self.rng.integers(0, 4, size=active_count)
            types = self.rng.integers(1, 4, size=active_count)

        self.fault_type[indices, cables] = types
        self.speed_scale[indices[types == FAULT_REDUCED_SPEED], cables[types == FAULT_REDUCED_SPEED]] = (
            self.speed_scale_val
        )
        self.speed_scale[indices[types == FAULT_JAMMED], cables[types == FAULT_JAMMED]] = 0.0

    def apply(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (filtered_action (N, 4), speed_scale (N, 4))."""
        if not self.enabled or not self.env_enabled.any():
            return action, self.speed_scale
        clipped = np.clip(action, -1.0, 1.0)
        self.lag_state = (1.0 - self.lag_alpha) * self.lag_state + self.lag_alpha * clipped
        lagged = self.fault_type == FAULT_EXTRA_LAG
        jammed = self.fault_type == FAULT_JAMMED
        out = np.where(lagged, self.lag_state, clipped)
        out = np.where(jammed, 0.0, out)
        return out, self.speed_scale
