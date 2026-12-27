"""How often is the booster beyond what the cables can reach?

    uv run python -m eval.reach

A cable stops travel_min from the centre, so a booster aimed far off centre
cannot have all four hooks over their cables.
"""

import numpy as np

from eval import drivers
from sim import scenarios
from sim.config import load_config
from sim.state import CAUGHT
from sim.world import Simulator


def main(n: int = 4000, seed: int = 0):
    for sigma in (None, 0.8):
        cfg = load_config()
        if sigma is not None:
            cfg["scenario"]["aim_error_large"] = sigma
        sim = Simulator(cfg)
        state = scenarios.sample(cfg, np.random.default_rng(seed), n, large_error=True)
        roll = 2.0 * np.arctan2(state.quat[:, 3], state.quat[:, 0])
        reach = cfg["booster"]["hook_tip_radius"] * np.cos(roll) - cfg["cables"]["travel_min"]
        beyond = np.abs(state.aim).max(axis=1) > reach
        drivers.run(sim, state, drivers.follow)
        caught = state.outcome == CAUGHT
        print(f"aim error {cfg['scenario']['aim_error_large']} m: {beyond.mean():.1%} beyond reach, "
              f"caught {caught.mean():.1%} overall, {caught[~beyond].mean():.1%} within reach, "
              f"{caught[beyond].mean():.1%} beyond")


if __name__ == "__main__":
    main()
