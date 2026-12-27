"""Frozen held-out scenario suite and standardized controller evaluation."""

import math
from typing import Callable

import numpy as np

from env import CableCatchVecEnv, condition_kwargs
from sim.state import BODY_STRIKE, CAUGHT, MISS, NOT_SETTLED, OUTCOME_NAMES, OVERLOAD, RUNNING

CONDITIONS = ("calm", "moderate", "rough", "extreme", "faults")
PERTURBED_CONDITIONS = ("moderate_perturbed", "rough_perturbed")
ALL_CONDITIONS = CONDITIONS + PERTURBED_CONDITIONS
HELD_OUT_COUNT = 1000
HELD_OUT_SEEDS = {
    "calm": 100_001,
    "moderate": 100_002,
    "rough": 100_003,
    "extreme": 100_004,
    "faults": 100_005,
    "moderate_perturbed": 100_006,
    "rough_perturbed": 100_007,
}


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    centre = (p + z2 / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def evaluate_controller(
    controller_fn: Callable,
    condition: str,
    num_scenarios: int = HELD_OUT_COUNT,
    history_len: int = 1,
    uses_env: bool = False,
    batch_size: int = 250,
    cfg: dict | None = None,
) -> dict:
    """Evaluate a controller on frozen held-out scenarios for `condition`.

    `controller_fn` takes `env` when `uses_env=True` (oracle) or `obs` otherwise.
    """
    base_seed = HELD_OUT_SEEDS[condition]
    kwargs = condition_kwargs(condition)

    outcomes = []
    peak_loads = []
    final_offsets = []
    settle_times = []
    cable_efforts = []

    remaining = num_scenarios
    chunk_idx = 0
    while remaining > 0:
        n = min(batch_size, remaining)
        vec = CableCatchVecEnv(
            num_envs=n,
            cfg=cfg,
            seed=base_seed + chunk_idx * 1009,
            history_len=history_len,
            auto_reset=False,
            **kwargs,
        )
        obs, _ = vec.reset()
        done = np.zeros(n, dtype=bool)
        while not done.all():
            action = controller_fn(vec) if uses_env else controller_fn(obs)
            obs, _, term, trunc, info = vec.step(action)
            done |= term | trunc

        outcomes.append(info["outcome"])
        peak_loads.append(info["peak_load"])
        final_offsets.append(info["final_offset"])
        settle_times.append(info["settle_time"])
        cable_efforts.append(info["cable_effort"])
        remaining -= n
        chunk_idx += 1

    out_arr = np.concatenate(outcomes)
    load_arr = np.concatenate(peak_loads)
    off_arr = np.concatenate(final_offsets)
    settle_arr = np.concatenate(settle_times)
    effort_arr = np.concatenate(cable_efforts)

    caught_count = int(np.sum(out_arr == CAUGHT))
    ci_low, ci_high = wilson_ci(caught_count, num_scenarios)

    cause_counts = {}
    for code, name in enumerate(OUTCOME_NAMES):
        key = "timeout" if code == RUNNING else name
        cause_counts[key] = int(np.sum(out_arr == code))

    caught_mask = out_arr == CAUGHT
    valid_settle = settle_arr[caught_mask & ~np.isnan(settle_arr)]

    return {
        "condition": condition,
        "num_scenarios": num_scenarios,
        "caught": caught_count,
        "catch_rate": caught_count / num_scenarios,
        "ci_95": [ci_low, ci_high],
        "outcomes": cause_counts,
        "failure_causes": {
            "body strike": cause_counts["body strike"],
            "miss": cause_counts["miss"],
            "overload": cause_counts["overload"],
            "not settled": cause_counts["not settled"],
            "timeout": cause_counts["timeout"],
        },
        "mean_peak_load_kn": float(np.mean(load_arr) / 1e3),
        "mean_final_offset_m": float(np.mean(off_arr)),
        "mean_settle_time_s": float(np.mean(valid_settle)) if valid_settle.size else float("nan"),
        "mean_cable_effort": float(np.mean(effort_arr)),
        "caught_flags": (out_arr == CAUGHT).astype(np.int8).tolist(),
    }
