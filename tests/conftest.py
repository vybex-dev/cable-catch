import copy

import numpy as np
import pytest

from sim import quat, scenarios
from sim.config import load_config


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def make_state(cfg):
    """An upright, centred booster with its hooks `height` above the cable plane."""

    def make(height=60.0, sink=0.0, n=1, cable=3.0, cfg_override=None):
        c = cfg_override or cfg
        state = scenarios.sample(c, np.random.default_rng(0), n)
        lever = c["booster"]["hook_height"] - c["booster"]["com_height"]
        state.pos[:] = [0.0, 0.0, c["cables"]["plane_height"] + height - lever]
        state.vel[:] = [0.0, 0.0, -sink]
        state.quat[:] = quat.identity(n)
        state.cable_pos[:] = cable
        state.aim[:] = 0.0
        state.final_speed[:] = 2.0
        return state

    return make


@pytest.fixture
def no_settle(cfg):
    """A config in which an attempt is never declared finished by settling."""
    out = copy.deepcopy(cfg)
    out["catch"]["settle_dwell"] = 1e9
    out["catch"]["settle_timeout"] = 1e9
    return out
