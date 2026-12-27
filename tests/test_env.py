"""Tests for the Gymnasium and batched vectorized environments."""

import copy

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from env import (
    ACT_DIM,
    OBS_DIM,
    SLICE_CABLE_POS,
    SLICE_ENGAGED,
    SLICE_PREV_ACTION,
    SLICE_REL_POS,
    CableCatchEnv,
    CableCatchVecEnv,
    condition_kwargs,
)
from sim.config import load_config
from sim.state import CAUGHT, MISS, RUNNING


def test_gym_env_passes_gymnasium_check_env():
    env = CableCatchEnv(seed=0)
    check_env(env, skip_render_check=True)


def test_history_len_stacks_observations_and_keeps_latest_last():
    vec = CableCatchVecEnv(num_envs=3, seed=1, history_len=4)
    obs0, _ = vec.reset()
    assert obs0.shape == (3, 4 * OBS_DIM)
    frames0 = obs0.reshape(3, 4, OBS_DIM)
    # At reset, all history slots hold the initial frame.
    for k in range(3):
        np.testing.assert_array_equal(frames0[:, k, :], frames0[:, 3, :])

    action = np.array([[0.5, -0.5, 0.2, -0.2]] * 3)
    obs1, _, _, _, _ = vec.step(action)
    frames1 = obs1.reshape(3, 4, OBS_DIM)
    # Previous action is recorded in the newest frame, not in earlier ones.
    np.testing.assert_allclose(frames1[:, 3, SLICE_PREV_ACTION], action, atol=1e-6)
    np.testing.assert_allclose(frames1[:, 2, SLICE_PREV_ACTION], 0.0)


def test_same_seed_gives_identical_vec_trajectories():
    a = CableCatchVecEnv(num_envs=4, **condition_kwargs("rough"), seed=42)
    b = CableCatchVecEnv(num_envs=4, **condition_kwargs("rough"), seed=42)
    oa, _ = a.reset()
    ob, _ = b.reset()
    np.testing.assert_array_equal(oa, ob)
    rng = np.random.default_rng(9)
    for _ in range(20):
        act = rng.uniform(-1.0, 1.0, size=(4, ACT_DIM))
        oa, ra, ta, tra, _ = a.step(act)
        ob, rb, tb, trb, _ = b.step(act)
        np.testing.assert_array_equal(oa, ob)
        np.testing.assert_array_equal(ra, rb)
        np.testing.assert_array_equal(ta, tb)
        np.testing.assert_array_equal(tra, trb)


def test_termination_and_truncation_are_separate_and_potential_handled():
    cfg = copy.deepcopy(load_config())
    cfg["env"]["episode_time_limit"] = 0.25  # 5 control steps
    vec = CableCatchVecEnv(num_envs=2, cfg=cfg, seed=0, auto_reset=False)
    vec.reset()
    # Keep cables parked wide so booster just descends until truncation at 0.25 s.
    for _ in range(5):
        _, reward, terminated, truncated, info = vec.step(np.zeros((2, ACT_DIM)))
    assert not terminated.any()
    assert truncated.all()
    assert (info["outcome"] == RUNNING).all()
    assert set(info["reward_terms"].keys()) == {"shaping", "hook_event", "end", "overload", "action_smooth"}

    # With shaping_enabled=True, discounted sum of shaping across a terminated
    # trajectory equals -Phi(s_0) regardless of the terminal outcome.
    vec2 = CableCatchVecEnv(num_envs=2, seed=2, auto_reset=False)
    vec2.reset()
    phi0 = vec2.prev_potential.copy()
    gamma = vec2.cfg["env"]["gamma"]
    discounted_shaping = np.zeros(2)
    t_step = 0
    while True:
        _, _, term, trunc, info = vec2.step(np.full((2, ACT_DIM), 1.0))  # move cables wide -> MISS
        discounted_shaping += (gamma ** t_step) * info["reward_terms"]["shaping"]
        t_step += 1
        if term.all():
            break
    assert (info["outcome"] == MISS).all()
    np.testing.assert_allclose(discounted_shaping, -phi0, atol=1e-6)


def test_auto_reset_resets_only_finished_envs_and_preserves_running_delay_buffer():
    vec = CableCatchVecEnv(num_envs=2, seed=5, delay_enabled=True, auto_reset=True)
    vec.sensors.delay_steps[:] = [2, 2]
    vec.reset()
    # Force env 0 to miss early by parking cables wide and moving booster down near plane.
    vec.state.pos[0, 2] = vec.cfg["cables"]["plane_height"] - (
        vec.cfg["booster"]["hook_height"] - vec.cfg["booster"]["com_height"]
    ) + 0.15
    vec.state.vel[0, 2] = -5.0
    vec.state.cable_pos[0] = 6.0

    _, _, term, _, info = vec.step(np.zeros((2, ACT_DIM)))
    assert term[0] and not term[1]
    assert "final_observation" in info
    # Env 0 was reset back to start_height ~ 60 m; env 1 kept descending.
    assert vec.state.t[0] == 0.0
    assert vec.state.t[1] > 0.0
    assert vec.obs_history[0, -1, SLICE_REL_POS][2] > 50.0


def test_shaping_switch_zeroes_shaping_term():
    vec = CableCatchVecEnv(num_envs=2, seed=0, shaping_enabled=False)
    vec.reset()
    _, _, _, _, info = vec.step(np.ones((2, ACT_DIM)))
    np.testing.assert_array_equal(info["reward_terms"]["shaping"], 0.0)


def test_exact_cable_and_hook_channels_ignore_sensor_noise_and_delay():
    vec = CableCatchVecEnv(num_envs=2, seed=3, noise_enabled=True, delay_enabled=True)
    vec.sensors.delay_steps[:] = 6
    vec.reset()
    obs, _, _, _, _ = vec.step(np.ones((2, ACT_DIM)))
    np.testing.assert_allclose(obs[:, SLICE_CABLE_POS], vec.state.cable_pos, atol=1e-6)
    np.testing.assert_allclose(obs[:, SLICE_ENGAGED], vec.state.engaged.astype(np.float32), atol=1e-6)
