"""Seeded initial conditions."""

import numpy as np

from sim import quat
from sim.state import RUNNING, State


def sample(
    cfg,
    rng: np.random.Generator,
    n: int,
    large_error: bool | np.ndarray = False,
    randomize_physics: bool | np.ndarray = False,
) -> State:
    """Draw n starting states: hooks start_height above the resting cable plane."""
    s = cfg["scenario"]
    a = cfg["autopilot"]
    b = cfg["booster"]

    if np.ndim(large_error) == 0:
        size = "large" if large_error else "small"
        aim = rng.normal(0.0, s[f"aim_error_{size}"], (n, 2))
    else:
        le = np.asarray(large_error, dtype=bool)
        aim_std = np.where(le, s["aim_error_large"], s["aim_error_small"])
        aim = rng.normal(0.0, 1.0, (n, 2)) * aim_std[:, None]

    offset = rng.normal(0.0, s["initial_offset_std"], (n, 2))
    drift = rng.normal(0.0, s["initial_speed_std"], (n, 2))
    tilt = rng.normal(0.0, np.radians(s["initial_tilt_std_deg"]), (n, 2))

    if np.ndim(large_error) == 0:
        size = "large" if large_error else "small"
        roll_limit = np.radians(s[f"roll_error_{size}_deg"])
        roll = rng.uniform(-roll_limit, roll_limit, n)
    else:
        roll_limit = np.radians(np.where(le, s["roll_error_large_deg"], s["roll_error_small_deg"]))
        roll = rng.uniform(-1.0, 1.0, n) * roll_limit

    final_speed = rng.uniform(a["final_speed_min"], a["final_speed_max"], n)

    mass_scale = np.ones(n)
    drag_scale = np.ones(n)
    stiffness_scale = np.ones(n)
    damping_scale = np.ones(n)
    cable_speed_scale = np.ones(n)
    cable_accel_scale = np.ones(n)

    if np.ndim(randomize_physics) == 0:
        rand_mask = np.full(n, bool(randomize_physics), dtype=bool)
    else:
        rand_mask = np.asarray(randomize_physics, dtype=bool)

    rand_count = int(np.sum(rand_mask))
    if rand_count > 0:
        mass_scale[rand_mask] = rng.uniform(0.85, 1.15, rand_count)
        drag_scale[rand_mask] = rng.uniform(0.85, 1.15, rand_count)
        stiffness_scale[rand_mask] = rng.uniform(0.80, 1.20, rand_count)
        damping_scale[rand_mask] = rng.uniform(0.80, 1.20, rand_count)
        cable_speed_scale[rand_mask] = rng.uniform(0.90, 1.10, rand_count)
        cable_accel_scale[rand_mask] = rng.uniform(0.90, 1.10, rand_count)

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
        fuel=b["initial_fuel"] * mass_scale,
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
        mass_scale=mass_scale,
        drag_scale=drag_scale,
        stiffness_scale=stiffness_scale,
        damping_scale=damping_scale,
        cable_speed_scale=cable_speed_scale,
        cable_accel_scale=cable_accel_scale,
    )
