"""The part of the speed benchmark that runs both natively and in Pyodide."""

import time

import numpy as np

from eval import drivers
from sim import scenarios
from sim.config import load_config
from sim.world import Simulator


def trajectory(seed: int = 0) -> list:
    """One attempt, sampled at the control rate, for comparing platforms."""
    sim = Simulator(load_config())
    state = scenarios.sample(sim.cfg, np.random.default_rng(seed), 1)
    rows = []
    while state.outcome[0] == 0 and state.t[0] < 25.0:
        sim.control_step(state, drivers.follow(state, sim.cfg))
        rows.append(np.concatenate([state.pos[0], state.vel[0], state.quat[0], state.cable_pos[0]]).tolist())
    return rows


def real_time_factor(repeats: int = 3) -> float:
    """Simulated seconds per wall-clock second for a single environment."""
    sim = Simulator(load_config())
    factors = []
    for seed in range(repeats):
        state = scenarios.sample(sim.cfg, np.random.default_rng(seed), 1)
        start = time.perf_counter()
        drivers.run(sim, state, drivers.follow)
        factors.append(float(state.t[0]) / (time.perf_counter() - start))
    return float(np.median(factors))
