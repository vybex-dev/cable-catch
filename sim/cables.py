"""Cable actuators: one distance from the centre per cable."""

import numpy as np


def step(pos, vel, action, dt, cfg):
    """Apply acceleration commands in [-1, 1] with speed and travel limits."""
    c = cfg["cables"]
    accel = np.clip(action, -1.0, 1.0) * c["max_accel"]
    new_vel = np.clip(vel + accel * dt, -c["max_speed"], c["max_speed"])
    new_pos = pos + 0.5 * (vel + new_vel) * dt
    stopped = (new_pos <= c["travel_min"]) | (new_pos >= c["travel_max"])
    new_pos = np.clip(new_pos, c["travel_min"], c["travel_max"])
    return new_pos, np.where(stopped, 0.0, new_vel)
