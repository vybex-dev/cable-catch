"""Observations, actions, rewards, resets."""

from env.core import (
    ACT_DIM,
    OBS_DIM,
    PRIVILEGED_EXTRA_DIM,
    SLICE_CABLE_POS,
    SLICE_CABLE_VEL,
    SLICE_ENGAGED,
    SLICE_OMEGA,
    SLICE_PREV_ACTION,
    SLICE_REL_POS,
    SLICE_REL_VEL,
    SLICE_ROLL,
    SLICE_SHIP,
    SLICE_TILT,
    CableCatchVecEnv,
    condition_kwargs,
)
try:
    from env.gym_env import CableCatchEnv
except ModuleNotFoundError:  # Pyodide has NumPy only, no gymnasium
    CableCatchEnv = None

__all__ = [
    "ACT_DIM",
    "OBS_DIM",
    "PRIVILEGED_EXTRA_DIM",
    "SLICE_CABLE_POS",
    "SLICE_CABLE_VEL",
    "SLICE_ENGAGED",
    "SLICE_OMEGA",
    "SLICE_PREV_ACTION",
    "SLICE_REL_POS",
    "SLICE_REL_VEL",
    "SLICE_ROLL",
    "SLICE_SHIP",
    "SLICE_TILT",
    "CableCatchEnv",
    "CableCatchVecEnv",
    "condition_kwargs",
]
