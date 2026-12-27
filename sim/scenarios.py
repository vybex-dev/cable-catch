"""Seeded initial conditions."""

import numpy as np

from sim import quat
from sim.state import RUNNING, State


def sample(cfg, rng: np.random.Generator, n: int, large_error: bool = False) -> State:
    """Draw n starting states: hooks start_height above the resting cable plane."""
    s = cfg["scenario"]
    a = cfg["autopilot"]
    b = cfg["booster"]
    size = "large" if large_error else "small"

    aim = rng.normal(0.0, s[f"aim_error_{size}"], (n, 2))
    offset = rng.normal(0.0, s["initial_offset_std"], (n, 2))
    drift = rng.normal(0.0, s["initial_speed_std"], (n, 2))
    tilt = rng.normal(0.0, np.radians(s["initial_tilt_std_deg"]), (n, 2))
    roll_limit = np.radians(s[f"roll_error_{size}_deg"])
    roll = rng.uniform(-roll_limit, roll_limit, n)
    final_speed = rng.uniform(a["final_speed_min"], a["final_speed_max"], n)

    zeros = np.zeros((n, 1))
    rotation = quat.multiply(
        quat.from_rotation_vector(np.hstack([tilt, zeros])),
        quat.from_rotation_vector(np.hstack([zeros, zeros, roll[:, None]])),
    )
    speed = np.sqrt(final_speed**2 + 2.0 * a["decel"] * a["start_height"])
    pos = np.empty((n, 3))
    pos[:, :2] = aim + offset
    pos[:, 2] = cfg["cables"]["plane_height"] + a["start_height"] - (b["hook_height"] - b["com_height"])
    vel = np.hstack([drift, -speed[:, None]])

    start = cfg["cables"]["start_position"]
    return State(
        pos=pos,
        vel=vel,
        quat=rotation,
        omega=np.zeros((n, 3)),
        fuel=np.full(n, b["initial_fuel"]),
        cable_pos=np.full((n, 4), start),
        cable_vel=np.zeros((n, 4)),
        engaged=np.zeros((n, 4), dtype=bool),
        engine_on=np.ones(n, dtype=bool),
        outcome=np.full(n, RUNNING),
        t=np.zeros(n),
        settle_clock=np.zeros(n),
        settled_for=np.zeros(n),
        drag_est=np.zeros((n, 3)),
        aim=aim,
        final_speed=final_speed,
    )
