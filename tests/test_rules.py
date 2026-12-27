"""Cable limits, the catch rule and the end conditions."""

import numpy as np
import pytest

from eval import drivers
from sim import cables, contact, deck, scenarios
from sim.state import BODY_STRIKE, CAUGHT, MISS, NOT_SETTLED, OUTWARD, OVERLOAD
from sim.world import Simulator

OFF = (np.zeros(1), np.zeros((1, 2)))


def test_positive_action_moves_every_cable_outward(cfg, make_state):
    sim, state = Simulator(cfg), make_state()
    sim.control_step(state, np.ones((1, 4)))
    assert (state.cable_pos > 3.0).all()


def test_cable_speed_acceleration_and_travel_limits(cfg):
    c = cfg["cables"]
    pos, vel = np.full((1, 4), 6.0), np.zeros((1, 4))
    for i in range(2400):
        action = np.full((1, 4), 10.0 if i < 600 else -10.0)
        new_pos, new_vel = cables.step(pos, vel, action, 0.005, cfg)
        assert np.abs(new_vel).max() <= c["max_speed"] + 1e-12
        # The travel ends and the gap between opposite cables are hard stops.
        gap = np.repeat(new_pos.reshape(1, 2, 2).sum(axis=2), 2, axis=1)
        moving = (new_pos > c["travel_min"]) & (new_pos < c["travel_max"]) & (gap > c["min_separation"] + 1e-9)
        assert (np.abs(new_vel - vel)[moving] <= c["max_accel"] * 0.005 + 1e-12).all()
        assert new_pos.min() >= c["travel_min"] and new_pos.max() <= c["travel_max"]
        pos, vel = new_pos, new_vel
    # All four drive inward, so opposite pairs stop at the minimum separation.
    np.testing.assert_allclose(pos, c["min_separation"] / 2)
    np.testing.assert_allclose(vel, 0.0)


def run_cables(cfg, start, action, steps=2000):
    pos, vel = np.array([start], dtype=float), np.zeros((1, 4))
    for _ in range(steps):
        pos, vel = cables.step(pos, vel, np.array([action], dtype=float), 0.005, cfg)
        assert pos[0, 0] + pos[0, 1] >= cfg["cables"]["min_separation"] - 1e-9
        assert pos[0, 2] + pos[0, 3] >= cfg["cables"]["min_separation"] - 1e-9
    return pos[0], vel[0]


def test_cable_travels_past_the_centre_when_the_opposite_one_is_out(cfg):
    pos, _ = run_cables(cfg, [6.0, 8.0, 8.0, 6.0], [-1, 0, 0, -1])
    travel_min = cfg["cables"]["travel_min"]
    assert travel_min < 0.0
    np.testing.assert_allclose(pos, [travel_min, 8.0, 8.0, travel_min])


def test_a_parked_cable_is_not_pushed_by_the_one_opposite(cfg):
    pos, vel = run_cables(cfg, [6.0, 1.5, 6.0, 6.0], [-1, 0, 0, 0])
    assert pos[1] == 1.5
    assert pos[0] == pytest.approx(cfg["cables"]["min_separation"] - 1.5)
    assert vel[0] == 0.0


def hang_one_step(cfg, make_state, swing_deg_s=0.0, slide=0.0):
    """Booster on all four hooks at its static sag, swinging about the still
    hooks and/or sliding sideways. Returns how long it counts as settled.
    Friction is off so that one step leaves the hook speed as set."""
    cfg["contact"]["friction_coefficient"] = 0.0
    sim = Simulator(cfg)
    state = make_state(height=0.0)
    mass = cfg["booster"]["dry_mass"] + state.fuel[0]
    state.pos[0, 2] -= mass * cfg["world"]["gravity"] / (4 * cfg["contact"]["vertical_stiffness"])
    state.engaged[:] = True
    state.engine_on[:] = False
    lever = cfg["booster"]["hook_height"] - cfg["booster"]["com_height"]
    rate = np.radians(swing_deg_s)
    state.omega[0] = [0.0, rate, 0.0]
    state.vel[0] = [slide - rate * lever, 0.0, 0.0]  # hooks move at `slide`
    sim.step(state, np.zeros((1, 4)), command=OFF)
    return state.settled_for[0]


@pytest.mark.parametrize("swing, settles", [(1.0, True), (1.9, True), (2.1, False), (5.0, False)])
def test_settling_needs_a_low_rotation_rate(cfg, make_state, swing, settles):
    """The rate is checked at each instant, so a swing still passes at its ends
    if it stays there for settle_dwell. At 1 deg/s the centre of mass moves
    0.4 m/s while the hooks are still."""
    assert (hang_one_step(cfg, make_state, swing_deg_s=swing) > 0.0) == settles


@pytest.mark.parametrize("slide, settles", [(0.19, True), (0.21, False)])
def test_settle_speed_is_measured_at_the_hooks(cfg, make_state, slide, settles):
    assert (hang_one_step(cfg, make_state, slide=slide) > 0.0) == settles


@pytest.mark.parametrize("cable, lands", [(3.49, True), (3.51, False)])
def test_crossing_is_found_however_far_the_hook_jumps(cfg, cable, lands):
    """A hook going from 2 m above to 2 m below the plane within one step."""
    plane = cfg["cables"]["plane_height"]
    xy = OUTWARD * 3.5
    above = np.column_stack([xy, np.full(4, plane + 2.0)])[None]
    below = above - [0.0, 0.0, 4.0]
    positions = np.full((1, 4), cable)
    crossed, landed = contact.crossings(above, below, positions, positions, cfg)
    assert crossed.all()
    assert landed.all() == lands


def drop(cfg, make_state, height=1.0, sink=2.0, cable=3.0, steps=400):
    sim = Simulator(cfg)
    state = make_state(height=height, sink=sink, cable=cable)
    state.engine_on[:] = False
    for _ in range(steps):
        sim.step(state, np.zeros((1, 4)), command=OFF)
    return sim, state


def test_hooks_land_inside_the_window_and_settle(cfg, make_state):
    _, state = drop(cfg, make_state, height=0.1, sink=2.0, steps=1200)
    assert state.outcome[0] == CAUGHT and state.engaged.all()


def test_hooks_outside_the_window_miss(cfg, make_state):
    _, state = drop(cfg, make_state, cable=3.7)
    assert state.outcome[0] == MISS


def test_cable_inside_the_body_is_a_strike(cfg, make_state):
    _, state = drop(cfg, make_state, height=20.0, cable=2.0)
    assert state.outcome[0] == BODY_STRIKE


def test_hard_landing_overloads_a_hook(cfg, make_state):
    _, state = drop(cfg, make_state, height=0.1, sink=5.0)
    assert state.outcome[0] == OVERLOAD


def test_cable_sliding_out_from_under_a_loaded_hook_is_a_miss(no_settle, make_state):
    sim = Simulator(no_settle)
    state = make_state(height=0.0, cfg_override=no_settle)
    state.engaged[:] = True
    state.engine_on[:] = False
    for _ in range(600):
        sim.step(state, np.array([[1.0, 0.0, 0.0, 0.0]]), command=OFF)
    assert state.outcome[0] == MISS


def test_three_hooks_down_and_no_fourth_is_not_settled(cfg, make_state):
    """Three hooks loaded and the fourth never counted as on: time out."""
    cfg["catch"]["settle_timeout"] = 1.0
    sim = Simulator(cfg)
    state = make_state(height=0.0)
    state.engaged[:] = [True, True, True, False]
    state.engine_on[:] = False
    state.pos[0, 2] -= 0.6
    for _ in range(400):
        sim.step(state, np.zeros((1, 4)), command=OFF)
    assert state.outcome[0] == NOT_SETTLED


def test_finished_environments_do_not_move(cfg, make_state):
    sim, state = drop(cfg, make_state, cable=3.7)
    frozen = state.copy()
    sim.step(state, np.ones((1, 4)))
    np.testing.assert_array_equal(state.pos, frozen.pos)
    np.testing.assert_array_equal(state.cable_pos, frozen.cable_pos)


def test_engine_cuts_just_above_the_moving_plane(cfg, make_state):
    def raised(t):
        pose = deck.still(t)
        return pose._replace(pos=pose.pos + [0.0, 0.0, 2.0])

    sim = Simulator(cfg, deck=raised)
    state = make_state(height=10.0, sink=5.0, cable=3.0)
    lever = cfg["booster"]["hook_height"] - cfg["booster"]["com_height"]
    while state.engine_on[0]:
        height = state.pos[0, 2] + lever - cfg["cables"]["plane_height"] - 2.0
        sim.step(state, np.zeros((1, 4)))
    assert height == pytest.approx(cfg["booster"]["engine_cutoff_height"], abs=0.03)


def test_small_error_contacts_are_inside_the_spec_speed_range(cfg):
    sim = Simulator(cfg)
    state = scenarios.sample(cfg, np.random.default_rng(7), 200)
    results = drivers.run(sim, state, drivers.follow)
    speed = results["contact_speed"]
    assert (state.outcome == CAUGHT).all()
    assert speed.min() >= cfg["contact"]["touchdown_speed_min"]
    assert speed.max() <= cfg["contact"]["touchdown_speed_max"]
    assert results["peak_load"].max() < cfg["contact"]["hook_load_limit"]
