"""Cable actuators: one distance from the centre per cable."""

import numpy as np


def step(pos, vel, action, dt, cfg, speed_scale=1.0, accel_scale=1.0):
    """Apply acceleration commands in [-1, 1] with speed, travel and spacing limits."""
    c = cfg["cables"]
    accel = np.clip(action, -1.0, 1.0) * (c["max_accel"] * accel_scale)
    max_speed = c["max_speed"] * speed_scale
    new_vel = np.clip(vel + accel * dt, -max_speed, max_speed)
    new_pos = pos + 0.5 * (vel + new_vel) * dt
    stopped = (new_pos <= c["travel_min"]) | (new_pos >= c["travel_max"])
    new_pos = np.clip(new_pos, c["travel_min"], c["travel_max"])
    new_vel = np.where(stopped, 0.0, new_vel)
    return keep_apart(pos, new_pos, new_vel, c["min_separation"])


def keep_apart(old_pos, new_pos, new_vel, separation):
    """Stop opposite cables (+x and -x, +y and -y) from closing past `separation`.

    Their distances from the centre add up to the gap between them. Only a cable
    that moved inward during this step is held back, so a parked cable is never
    pushed by the one opposite.
    """
    pairs = new_pos.reshape(-1, 2, 2)
    inward = np.maximum(old_pos.reshape(-1, 2, 2) - pairs, 0.0)
    short = separation - pairs.sum(axis=2, keepdims=True)
    short = np.where(short > 1e-9, short, 0.0)
    total = inward.sum(axis=2, keepdims=True)
    pairs = pairs + short * inward / np.where(total > 0.0, total, 1.0)
    held = (short > 0.0) & (inward > 0.0)
    return pairs.reshape(new_pos.shape), np.where(held.reshape(new_vel.shape), 0.0, new_vel)
