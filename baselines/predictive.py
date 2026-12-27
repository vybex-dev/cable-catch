"""Predictive baseline controller using only the actor's noisy/delayed observations."""

import numpy as np

from env import (
    OBS_DIM,
    SLICE_CABLE_POS,
    SLICE_CABLE_VEL,
    SLICE_ENGAGED,
    SLICE_REL_POS,
    SLICE_REL_VEL,
    SLICE_TILT,
)
from sim.state import OUTWARD


class PredictiveController:
    """Tracks the predicted booster axis crossing in the deck frame using only `obs`."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        b = cfg["booster"]
        self.middle = 0.5 * (b["radius"] + b["hook_tip_radius"])

    def act(self, obs: np.ndarray) -> np.ndarray:
        frame = obs[:, -OBS_DIM:]
        rel_pos = frame[:, SLICE_REL_POS]
        rel_vel = frame[:, SLICE_REL_VEL]
        tilt = frame[:, SLICE_TILT]
        cable_pos = frame[:, SLICE_CABLE_POS]
        cable_vel = frame[:, SLICE_CABLE_VEL]
        engaged = frame[:, SLICE_ENGAGED] > 0.5

        z_hook = rel_pos[:, 2]
        vz = rel_vel[:, 2]
        # Lead time compensates for sensor delay + actuator lag without extrapolating
        # noisy velocity too far ahead.
        t_impact = np.clip(z_hook / np.maximum(-vz, 0.5), 0.0, 0.35)
        t_lead = np.minimum(t_impact, 0.25)

        axis_z = np.sqrt(np.maximum(1.0 - np.sum(tilt * tilt, axis=1), 0.25))
        pred_hook_xy = rel_pos[:, :2] + rel_vel[:, :2] * t_lead[:, None]
        pred_z = np.maximum(z_hook + vz * t_lead, 0.0)
        # Do not extrapolate axis further than the booster length below hooks.
        lever_below_hooks = np.minimum(pred_z / axis_z, self.cfg["booster"]["hook_height"])
        centre_xy = pred_hook_xy - lever_below_hooks[:, None] * tilt

        # Keep extra clearance while high, closing to the window middle near contact.
        gap = self.middle + np.clip((z_hook - 6.0) * 0.25, 0.0, 3.0)
        target = gap[:, None] + centre_xy @ OUTWARD.T
        target_vel = rel_vel[:, :2] @ OUTWARD.T

        target = np.where(engaged, cable_pos, target)
        target_vel = np.where(engaged, 0.0, target_vel)
        return np.clip(4.0 * (target - cable_pos) + 3.0 * (target_vel - cable_vel), -1.0, 1.0)
