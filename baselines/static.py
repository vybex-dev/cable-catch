"""Static baseline controller: parks cables at the middle of the catch window."""

import numpy as np

from env import OBS_DIM, SLICE_CABLE_POS, SLICE_CABLE_VEL


class StaticController:
    """Ignores booster and ship motion and holds cables at the nominal window centre."""

    def __init__(self, cfg: dict):
        b = cfg["booster"]
        self.target = 0.5 * (b["radius"] + b["hook_tip_radius"])

    def act(self, obs: np.ndarray) -> np.ndarray:
        frame = obs[:, -OBS_DIM:]
        cable_pos = frame[:, SLICE_CABLE_POS]
        cable_vel = frame[:, SLICE_CABLE_VEL]
        return np.clip(4.0 * (self.target - cable_pos) - 3.0 * cable_vel, -1.0, 1.0)
