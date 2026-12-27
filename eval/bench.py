"""Measure physics speed and write the reference for the browser comparison.

    uv run python -m eval.bench
"""

import json
import platform
import time
from pathlib import Path

import numpy as np

from eval import bench_core, drivers
from sim import scenarios
from sim.config import load_config
from sim.world import Simulator

TARGET_STEPS_PER_S = 10_000
TARGET_REAL_TIME = 2.0
ROOT = Path(__file__).resolve().parent.parent


def throughput(num_envs: int, control_steps: int = 100) -> float:
    """Control steps per second, summed over environments."""
    sim = Simulator(load_config())
    rng = np.random.default_rng(0)
    state = scenarios.sample(sim.cfg, rng, num_envs)
    actions = rng.uniform(-1.0, 1.0, (control_steps, num_envs, 4))
    start = time.perf_counter()
    for action in actions:
        sim.control_step(state, action)
    return num_envs * control_steps / (time.perf_counter() - start)


def main():
    print(f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, NumPy {np.__version__}")
    print(f"Batched physics, control steps per second (target {TARGET_STEPS_PER_S:,}):")
    for n in (64, 512, 2048):
        print(f"  {n:>5} environments: {throughput(n):>10,.0f}")
    factor = bench_core.real_time_factor()
    print(f"One environment, native: {factor:.1f}x real time (browser target {TARGET_REAL_TIME:.0f}x)")

    out = ROOT / "web" / "bench_reference.json"
    out.write_text(json.dumps(bench_core.trajectory()))
    print(f"Wrote {out.relative_to(ROOT)}. Now check the browser: see README.")


if __name__ == "__main__":
    main()
