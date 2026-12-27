"""Scripted cable drivers for tests, replays and benchmarks.

They read the true state. They are not the Phase 2 baselines or oracle.
"""

import numpy as np

from sim import quat
from sim.state import OUTWARD


def track_target(state, target, target_vel=0.0):
    """Acceleration commands that drive the cables to a target position."""
    return np.clip(4.0 * (target - state.cable_pos) + 3.0 * (target_vel - state.cable_vel), -1.0, 1.0)


def follow(state, cfg):
    """Keep each cable a set gap from the booster axis at cable height, and
    close the gap as the hooks come down."""
    b = cfg["booster"]
    plane = cfg["cables"]["plane_height"]
    rot = quat.to_matrix(state.quat)
    axis = rot[:, :, 2]
    base = state.pos - b["com_height"] * axis
    point = base + ((plane - base[:, 2]) / axis[:, 2])[:, None] * axis
    omega_world = np.einsum("nij,nj->ni", rot, state.omega)
    point_vel = state.vel + quat.cross(omega_world, point - state.pos)

    hook_height = (state.pos + (b["hook_height"] - b["com_height"]) * axis)[:, 2] - plane
    middle = 0.5 * (b["radius"] + b["hook_tip_radius"])
    gap = middle + np.clip((hook_height - 8.0) * 0.2, 0.0, 1.5)
    target = gap[:, None] + point[:, :2] @ OUTWARD.T
    target_vel = point_vel[:, :2] @ OUTWARD.T
    # Hold still once a hook is on the cable.
    target = np.where(state.engaged, state.cable_pos, target)
    target_vel = np.where(state.engaged, 0.0, target_vel)
    return track_target(state, target, target_vel)


def run(sim, state, driver, max_time=25.0, wind=None):
    """Drive `state` at the control rate until every environment finishes.

    Returns a dict of per-environment (N,) results. contact_speed is the
    largest sink rate of a hook as it landed.
    """
    n = state.num_envs
    contact_speed = np.full(n, np.nan)
    peak_load = np.zeros(n)
    action = None
    for i in range(int(max_time / sim.dt)):
        if i % sim.substeps == 0:
            action = driver(state, sim.cfg)
        info = sim.step(state, action, wind=wind)
        contact_speed = np.fmax(contact_speed, np.fmax.reduce(info["landing_speed"], axis=1))
        peak_load = np.maximum(peak_load, info["hook_load"].max(axis=1))
        if (state.outcome != 0).all():
            break
    return {"contact_speed": contact_speed, "peak_load": peak_load}
