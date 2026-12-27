"""Record a few attempts and write a self-contained 3D replay page.

    uv run python -m eval.record

Writes results/replay.html. Open it in a browser.
"""

import json
from pathlib import Path

import numpy as np

from eval import drivers
from sim import scenarios
from sim.config import load_config
from sim.state import BODY_STRIKE, CAUGHT, MISS, OUTCOME_NAMES, OVERLOAD
from sim.world import Simulator

ROOT = Path(__file__).resolve().parent.parent
RECORD_EVERY = 8  # physics steps, so 25 frames per second


def hold_close(state, cfg):
    """Cables parked in the middle of the window, ignoring the booster."""
    middle = 0.5 * (cfg["booster"]["radius"] + cfg["booster"]["hook_tip_radius"])
    return drivers.track_target(state, middle)


def hold_wide(state, cfg):
    """Cables parked too far out for any hook to land on them."""
    return drivers.track_target(state, 8.0)


def record(sim, state, driver) -> list:
    """Step one environment to the end, keeping a row per frame."""
    frames, load, action = [], np.zeros(4), None

    def row():
        values = np.concatenate([
            state.t, state.pos[0], state.quat[0], state.cable_pos[0],
            state.engaged[0], load / 1e3, state.engine_on, state.vel[0],
        ])
        return [round(float(v), 4) for v in values]

    frames.append(row())
    for i in range(int(25.0 / sim.dt)):
        if i % sim.substeps == 0:
            action = driver(state, sim.cfg)
        load = sim.step(state, action)["hook_load"][0]
        done = state.outcome[0] != 0
        if done or (i + 1) % RECORD_EVERY == 0:
            frames.append(row())
        if done:
            break
    return frames


def pick(sim, seed, large, driver, wanted, final_speed=None):
    """The first of 200 seeded scenarios that ends in the wanted outcome."""
    batch = scenarios.sample(sim.cfg, np.random.default_rng(seed), 200, large_error=large)
    if final_speed is not None:
        batch.final_speed[:] = final_speed
    start = batch.copy()
    drivers.run(sim, batch, driver)
    matches = np.flatnonzero(batch.outcome == wanted)
    if matches.size == 0:
        raise RuntimeError(f"no scenario ends in {OUTCOME_NAMES[wanted]}")
    return start.select(matches[0])


def main():
    cfg = load_config()
    sim = Simulator(cfg)
    cases = [
        ("Catch, small aim error", False, drivers.follow, CAUGHT, None),
        ("Catch, large aim error", True, drivers.follow, CAUGHT, None),
        ("Miss: cables parked wide", True, hold_wide, MISS, None),
        ("Body strike: cables parked closed", True, hold_close, BODY_STRIKE, None),
        ("Overload: forced hard landing", False, drivers.follow, OVERLOAD, 5.0),
    ]
    episodes = []
    for label, large, driver, outcome, final_speed in cases:
        state = pick(sim, 0, large, driver, outcome, final_speed)
        frames = record(sim, state, driver)
        episodes.append({"label": label, "outcome": OUTCOME_NAMES[int(state.outcome[0])], "frames": frames})
        print(f"{label}: {episodes[-1]['outcome']} at {state.t[0]:.1f} s")

    b = cfg["booster"]
    geometry = {
        "plane": cfg["cables"]["plane_height"], "travel_max": cfg["cables"]["travel_max"],
        "radius": b["radius"], "length": b["length"], "com_height": b["com_height"],
        "hook_height": b["hook_height"], "hook_radius": b["hook_tip_radius"],
        "load_limit": cfg["contact"]["hook_load_limit"] / 1e3,
    }
    template = (ROOT / "web" / "replay_template.html").read_text(encoding="utf-8")
    data = json.dumps({"geometry": geometry, "episodes": episodes}, separators=(",", ":"))
    page = template.replace("/*DATA*/null", data)
    out = ROOT / "results" / "replay.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text('<!doctype html>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width">\n' + page, encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
