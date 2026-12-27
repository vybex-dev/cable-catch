"""The physics tests from docs/spec.md, Part 5."""

import copy

import numpy as np
import pytest

from eval import drivers
from sim import booster, contact, deck, quat, scenarios
from sim.state import CAUGHT, RUNNING
from sim.world import Simulator

OFF = (np.zeros(1), np.zeros((1, 2)))
STILL = np.zeros((1, 4))


def mass_of(cfg, state):
    return cfg["booster"]["dry_mass"] + state.fuel


def test_free_fall_matches_analytic(cfg, make_state):
    cfg["booster"]["drag_coefficient"] = 0.0
    sim, state = Simulator(cfg), make_state(height=60.0, sink=2.0, cable=12.0)
    state.engine_on[:] = False
    z0 = state.pos[0, 2]
    for _ in range(400):
        sim.step(state, STILL, command=OFF)
    g, t = cfg["world"]["gravity"], 2.0
    assert state.pos[0, 2] == pytest.approx(z0 - 2.0 * t - 0.5 * g * t * t, abs=1e-9)
    assert state.vel[0, 2] == pytest.approx(-2.0 - g * t, abs=1e-9)


def test_thrust_equal_to_weight_hovers(cfg, make_state):
    sim, state = Simulator(cfg), make_state(height=30.0, cable=12.0)
    start = state.pos.copy()
    fuel = state.fuel[0]
    for _ in range(1000):
        command = (mass_of(cfg, state) * cfg["world"]["gravity"], np.zeros((1, 2)))
        sim.step(state, STILL, command=command)
    np.testing.assert_allclose(state.pos, start, atol=1e-9)
    # Hovering, dm/dt = -m / Isp, so mass decays exponentially.
    start_mass = cfg["booster"]["dry_mass"] + fuel
    burned = start_mass * (1.0 - np.exp(-5.0 / cfg["booster"]["specific_impulse"]))
    assert fuel - state.fuel[0] == pytest.approx(burned, rel=1e-4)


def hang(cfg, make_state, deck_fn=deck.still, seconds=30.0, deck_z=0.0):
    sim = Simulator(cfg, deck=deck_fn)
    state = make_state(height=deck_z, cfg_override=cfg)
    state.engaged[:] = True
    state.engine_on[:] = False
    for _ in range(int(seconds / sim.dt)):
        info = sim.step(state, STILL, command=OFF)
    return state, info


def test_static_hang_deflection_is_mg_over_4k(no_settle, make_state):
    state, info = hang(no_settle, make_state)
    lever = no_settle["booster"]["hook_height"] - no_settle["booster"]["com_height"]
    deflection = no_settle["cables"]["plane_height"] - (state.pos[0, 2] + lever)
    weight = mass_of(no_settle, state)[0] * no_settle["world"]["gravity"]
    assert deflection == pytest.approx(weight / (4 * no_settle["contact"]["vertical_stiffness"]), rel=0.002)
    np.testing.assert_allclose(info["hook_load"], weight / 4, rtol=0.002)


def test_hang_is_relative_to_the_deck(no_settle, make_state):
    def raised(t):
        pose = deck.still(t)
        return pose._replace(pos=pose.pos + [0.0, 0.0, 1.5])

    low, _ = hang(no_settle, make_state)
    high, _ = hang(no_settle, make_state, deck_fn=raised, deck_z=1.5)
    assert high.pos[0, 2] - low.pos[0, 2] == pytest.approx(1.5, abs=1e-6)


def total_energy(sim, state):
    cfg = sim.cfg
    mass = mass_of(cfg, state)
    moments = booster.inertia(mass, cfg["booster"]["radius"], cfg["booster"]["length"])
    rot = quat.to_matrix(state.quat)
    pose = deck.still(state.t)
    deck_rot = quat.to_matrix(pose.quat)
    depth = cfg["cables"]["plane_height"] - sim.hook_tips_deck(state.pos, rot, pose)[:, :, 2]
    squeeze = np.where(state.engaged, np.maximum(depth, 0.0), 0.0)
    _, _, penetration = contact.body_contact(state.pos, rot, state.cable_pos, pose, deck_rot, cfg)
    return (
        0.5 * mass * np.sum(state.vel**2, axis=1)
        + 0.5 * np.sum(moments * state.omega**2, axis=1)
        + mass * cfg["world"]["gravity"] * state.pos[:, 2]
        + 0.5 * cfg["contact"]["vertical_stiffness"] * np.sum(squeeze**2, axis=1)
        + 0.5 * cfg["contact"]["body_stiffness"] * np.sum(penetration**2, axis=1)
    )


def test_energy_does_not_rise_after_contact(no_settle, make_state):
    """Engine off, cables still, with sideways motion and tilt."""
    sim = Simulator(no_settle)
    state = make_state(height=0.3, sink=2.0, cfg_override=no_settle)
    state.vel[0, :2] = [0.25, -0.15]
    state.quat[:] = quat.from_rotation_vector(np.radians([[1.0, -0.7, 8.0]]))
    state.engine_on[:] = False
    energies, engaged = [], []
    for _ in range(4000):
        sim.step(state, STILL, command=OFF)
        energies.append(total_energy(sim, state)[0])
        engaged.append(state.engaged.all())
    assert state.outcome[0] == RUNNING
    first = engaged.index(True)
    assert all(engaged[first:])
    rises = np.diff(energies[first:])
    # A newly landed hook is up to one step deep, worth a few tens of joules.
    assert rises.max() < 50.0
    assert energies[-1] < energies[first] - 1e4


def test_centred_start_stays_symmetric(cfg, make_state):
    sim, state = Simulator(cfg), make_state(height=20.0, sink=4.0)
    peak = np.zeros(4)
    for _ in range(4000):
        info = sim.step(state, STILL)
        load = info["hook_load"][0]
        np.testing.assert_allclose(load, load[0], rtol=1e-9)
        peak = np.maximum(peak, load)
    assert state.outcome[0] == CAUGHT and peak.min() > 0
    np.testing.assert_allclose(state.pos[0, :2], 0.0, atol=1e-9)


def test_mirrored_start_gives_mirrored_run(cfg, make_state):
    sim, state = Simulator(cfg), make_state(height=60.0, sink=8.0, n=2)
    state.pos[:, 0] = [0.6, -0.6]
    state.aim[:, 0] = [0.3, -0.3]
    for i in range(3000):
        if i % sim.substeps == 0:
            action = drivers.follow(state, cfg)
        sim.step(state, action)
    assert state.outcome[0] == state.outcome[1] == CAUGHT
    mirror = np.array([-1.0, 1.0, 1.0])
    np.testing.assert_allclose(state.pos[1], state.pos[0] * mirror, atol=1e-7)
    np.testing.assert_allclose(state.cable_pos[1], state.cable_pos[0, [1, 0, 2, 3]], atol=1e-7)


def fly(cfg, seed, n, large=False):
    sim = Simulator(cfg)
    state = scenarios.sample(cfg, np.random.default_rng(seed), n, large_error=large)
    results = drivers.run(sim, state, drivers.follow)
    return state, results


def test_same_seed_gives_identical_runs(cfg):
    a, _ = fly(cfg, seed=3, n=8, large=True)
    b, _ = fly(cfg, seed=3, n=8, large=True)
    for name in ("pos", "vel", "quat", "omega", "cable_pos", "outcome", "t"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_batched_run_matches_single_runs(cfg):
    sim = Simulator(cfg)
    batch = scenarios.sample(cfg, np.random.default_rng(5), 6, large_error=True)
    singles = [batch.select(i) for i in range(6)]
    drivers.run(sim, batch, drivers.follow)
    for i, single in enumerate(singles):
        drivers.run(sim, single, drivers.follow)
        assert single.outcome[0] == batch.outcome[i]
        np.testing.assert_allclose(single.pos[0], batch.pos[i], atol=1e-9)


def test_halving_the_time_step_barely_changes_outcomes(cfg):
    fine = copy.deepcopy(cfg)
    fine["time"]["physics_rate_hz"] *= 2
    a, ra = fly(cfg, seed=11, n=300, large=True)
    b, rb = fly(fine, seed=11, n=300, large=True)
    assert np.mean(a.outcome == b.outcome) >= 0.99
    caught = (a.outcome == CAUGHT) & (b.outcome == CAUGHT)
    np.testing.assert_allclose(ra["contact_speed"][caught], rb["contact_speed"][caught], atol=0.05)
    np.testing.assert_allclose(ra["peak_load"][caught], rb["peak_load"][caught], rtol=0.03)


def test_autopilot_compensates_extreme_wind_and_straightens(cfg, make_state):
    """In 20 m/s wind, the autopilot estimates drag, leans past 4 deg within
    10 deg to hold station, and straightens before touchdown so hooks share load."""
    sim = Simulator(cfg)
    state = make_state(height=60.0, sink=8.0)
    wind = np.array([[cfg["presets"]["extreme"]["mean_wind"], 0.0, 0.0]])
    hook_above_com = cfg["booster"]["hook_height"] - cfg["booster"]["com_height"]
    plane = cfg["cables"]["plane_height"]

    tilts_high, tilts_low = [], []
    action = None
    for i in range(int(25.0 / sim.dt)):
        if i % sim.substeps == 0:
            action = drivers.follow(state, cfg)
        sim.step(state, action, wind=wind)
        rot = quat.to_matrix(state.quat)[0]
        height = state.pos[0, 2] + hook_above_com * rot[2, 2] - plane
        tilt_deg = float(np.degrees(np.arccos(np.clip(rot[2, 2], -1.0, 1.0))))
        if 8.0 <= height <= 20.0:
            tilts_high.append(tilt_deg)
        elif state.engine_on[0] and height <= 1.0:
            tilts_low.append(tilt_deg)
        if state.outcome[0] != RUNNING:
            break

    assert state.outcome[0] == CAUGHT
    assert state.drag_est[0, 0] == pytest.approx(49e3, rel=0.05)
    assert 5.0 < max(tilts_high) <= cfg["autopilot"]["tilt_limit_deg"] + 0.5
    assert min(tilts_low) < cfg["catch"]["settle_tilt_deg"]
    assert abs(state.pos[0, 0] + hook_above_com * quat.to_matrix(state.quat)[0, 0, 2]) < 1.0


def test_autopilot_holds_station_across_random_extreme_wind(cfg):
    sim = Simulator(cfg)
    rng = np.random.default_rng(13)
    n = 100
    state = scenarios.sample(cfg, rng, n, large_error=True)
    angles = rng.uniform(0.0, 2.0 * np.pi, n)
    speed = cfg["presets"]["extreme"]["mean_wind"]
    wind = speed * np.stack([np.cos(angles), np.sin(angles), np.zeros(n)], axis=1)
    drivers.run(sim, state, drivers.follow, wind=wind)
    assert np.mean(state.outcome == CAUGHT) >= 0.85
