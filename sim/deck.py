"""Ship deck pose as a function of time, including JONSWAP wave motion."""

from typing import NamedTuple

import numpy as np

from sim import quat


class DeckPose(NamedTuple):
    pos: np.ndarray    # (N, 3) world, deck origin
    quat: np.ndarray   # (N, 4) deck to world
    vel: np.ndarray    # (N, 3) world
    omega: np.ndarray  # (N, 3) world


def still(t: np.ndarray) -> DeckPose:
    n = t.shape[0]
    zero = np.zeros((n, 3))
    return DeckPose(zero, quat.identity(n), zero, zero)


def _jonswap_weights(omega: np.ndarray, omega_p: float, gamma: float) -> np.ndarray:
    """Normalized JONSWAP spectral weights across angular frequencies `omega`."""
    sigma = np.where(omega <= omega_p, 0.07, 0.09)
    r = np.exp(-0.5 * ((omega - omega_p) / (sigma * omega_p)) ** 2)
    s = (omega_p / omega) ** 5 * np.exp(-1.25 * (omega_p / omega) ** 4) * (gamma ** r)
    return s / np.sum(s)


class WaveDeck:
    """Vectorized ship motion driven by JONSWAP wave spectra.

    Each environment gets independent random wave phases per frequency and axis.
    Peak amplitudes (about 2.5 sigma) match the preset's heave, roll and pitch.
    """

    def __init__(
        self,
        n: int,
        rng: np.random.Generator,
        cfg: dict,
        heave: float,
        roll_deg: float,
        pitch_deg: float,
    ):
        ship = cfg["ship"]
        m = int(ship["num_components"])
        omega_p = 2.0 * np.pi / ship["peak_period"]
        # Span 0.5x to 2.5x peak frequency so energy covers the full wave band.
        freqs = np.linspace(0.5 * omega_p, 2.5 * omega_p, m)
        weights = _jonswap_weights(freqs, omega_p, ship["gamma"])

        # Convert target typical peak amplitude (~2.5 * std) to per-component amplitudes.
        # For sum of c_k cos(w_k t + phi_k), var = 0.5 * sum(c_k^2).
        peak_to_std = 1.0 / 2.5
        amp_scale = np.sqrt(2.0 * weights) * peak_to_std

        self.n = n
        self.rng = rng
        self.m = m
        self.drift_scale = float(ship["drift_scale"])
        self.freqs = freqs  # (M,)
        self.amp_scale = amp_scale  # (M,)
        # 5 channels: surge(x), sway(y), heave(z), roll(rx), pitch(ry)
        drift = heave * self.drift_scale
        targets = np.array([
            drift,
            drift,
            heave,
            np.radians(roll_deg),
            np.radians(pitch_deg),
        ])
        self.amps = np.broadcast_to((targets[:, None] * amp_scale[None, :])[None, :, :], (n, 5, m)).copy()
        # Random phases (N, 5, M) and slight per-env frequency jitter for diversity.
        self.phases = np.zeros((n, 5, m))
        self.omega_grid = np.zeros((n, 5, m))
        self.reset(np.ones(n, dtype=bool))

    def reset(
        self,
        mask: np.ndarray,
        heave: np.ndarray | float | None = None,
        roll_deg: np.ndarray | float | None = None,
        pitch_deg: np.ndarray | float | None = None,
    ):
        """Sample new random wave phases and frequencies (and optional amplitudes) where `mask` is True."""
        count = int(np.sum(mask))
        if count == 0:
            return
        if heave is not None and roll_deg is not None and pitch_deg is not None:
            h = np.broadcast_to(np.asarray(heave, dtype=np.float64), (count,))
            r = np.radians(np.broadcast_to(np.asarray(roll_deg, dtype=np.float64), (count,)))
            p = np.radians(np.broadcast_to(np.asarray(pitch_deg, dtype=np.float64), (count,)))
            d = h * self.drift_scale
            targets = np.stack([d, d, h, r, p], axis=1)  # (count, 5)
            self.amps[mask] = targets[:, :, None] * self.amp_scale[None, None, :]
        self.phases[mask] = self.rng.uniform(0.0, 2.0 * np.pi, size=(count, 5, self.m))
        self.omega_grid[mask] = self.freqs[None, None, :] * self.rng.uniform(0.95, 1.05, size=(count, 5, self.m))

    def angles_and_rates(self, t: np.ndarray):
        """Return (pos (N,3), vel (N,3), euler (N,3), euler_rate (N,3)) in world frame."""
        if not np.any(self.amps):
            zero = np.zeros((self.n, 3))
            return zero, zero, zero, zero
        # t: (N,)
        arg = self.omega_grid * t[:, None, None] + self.phases  # (N, 5, M)
        val = np.sum(self.amps * np.cos(arg), axis=2)  # (N, 5)
        rate = np.sum(-self.amps * self.omega_grid * np.sin(arg), axis=2)  # (N, 5)

        pos = val[:, :3]
        vel = rate[:, :3]
        zeros = np.zeros(self.n)
        euler = np.stack([val[:, 3], val[:, 4], zeros], axis=1)
        euler_rate = np.stack([rate[:, 3], rate[:, 4], zeros], axis=1)
        return pos, vel, euler, euler_rate

    def __call__(self, t: np.ndarray) -> DeckPose:
        if not np.any(self.amps):
            return still(t)
        pos, vel, euler, euler_rate = self.angles_and_rates(t)
        # Small-angle roll-then-pitch rotation: R = R_y(pitch) @ R_x(roll).
        qx = quat.from_rotation_vector(np.stack([euler[:, 0], np.zeros(self.n), np.zeros(self.n)], axis=1))
        qy = quat.from_rotation_vector(np.stack([np.zeros(self.n), euler[:, 1], np.zeros(self.n)], axis=1))
        q = quat.multiply(qy, qx)
        # World angular velocity for R = R_y(theta) R_x(phi):
        # omega_world = [0, theta_dot, 0] + R_y(theta) @ [phi_dot, 0, 0]
        ct = np.cos(euler[:, 1])
        st = np.sin(euler[:, 1])
        phi_dot = euler_rate[:, 0]
        theta_dot = euler_rate[:, 1]
        omega = np.stack([ct * phi_dot, theta_dot, -st * phi_dot], axis=1)
        return DeckPose(pos=pos, quat=q, vel=vel, omega=omega)


def make_deck(n: int, rng: np.random.Generator, cfg: dict, preset: dict | None = None, enabled: bool = True):
    """Build a deck pose function for `n` environments."""
    if not enabled or preset is None:
        return still
    if preset["heave"] == 0.0 and preset["roll_deg"] == 0.0 and preset["pitch_deg"] == 0.0:
        return still
    return WaveDeck(n, rng, cfg, preset["heave"], preset["roll_deg"], preset["pitch_deg"])
