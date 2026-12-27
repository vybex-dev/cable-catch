"""Tests for Phase 4 features: physics randomization, privileged critic, curriculum, and decaying shaping."""

import numpy as np

from env import ACT_DIM, OBS_DIM, PRIVILEGED_EXTRA_DIM, CableCatchVecEnv, condition_kwargs
from eval.heldout import evaluate_controller
from ppo import PPOAgent, PPOConfig
from sim import cables, scenarios
from sim.config import load_config
from sim.state import CAUGHT, MISS
from sim.world import Simulator
from train.curriculum import MAX_LEVEL, PROMOTE_THRESHOLDS, Phase4TrainingEnv
from train.wrappers import SafeDenseTrackingWrapper


def test_physics_randomization_changes_dynamics_and_nominal_is_unchanged():
    cfg = load_config()
    nom = scenarios.sample(cfg, np.random.default_rng(0), 4, randomize_physics=False)
    for arr in (
        nom.mass_scale,
        nom.drag_scale,
        nom.stiffness_scale,
        nom.damping_scale,
        nom.cable_speed_scale,
        nom.cable_accel_scale,
    ):
        np.testing.assert_array_equal(arr, 1.0)

    rand = scenarios.sample(cfg, np.random.default_rng(0), 8, randomize_physics=True)
    for arr in (
        rand.mass_scale,
        rand.drag_scale,
        rand.stiffness_scale,
        rand.damping_scale,
        rand.cable_speed_scale,
        rand.cable_accel_scale,
    ):
        assert arr.min() < 1.0 and arr.max() > 1.0

    # Verify cable_speed_scale actually scales cable top speed in Simulator.
    sim = Simulator(cfg)
    st = scenarios.sample(cfg, np.random.default_rng(1), 2, randomize_physics=False)
    st.cable_speed_scale[:] = [0.5, 1.5]
    act = np.ones((2, 4))
    for _ in range(40):
        sim.control_step(st, act)
    assert np.isclose(st.cable_vel[0, 0], 0.5 * cfg["cables"]["max_speed"], atol=1e-6)
    assert np.isclose(st.cable_vel[1, 0], 1.5 * cfg["cables"]["max_speed"], atol=1e-6)


def test_privileged_critic_switch_and_randomized_fields():
    vec_off = CableCatchVecEnv(num_envs=2, seed=0, history_len=8, privileged_critic=False)
    obs0, info0 = vec_off.reset()
    assert obs0.shape == (2, 8 * OBS_DIM)
    assert "critic_obs" not in info0

    vec = CableCatchVecEnv(
        num_envs=2,
        seed=0,
        history_len=8,
        privileged_critic=True,
        randomize_physics=True,
        **{k: v for k, v in condition_kwargs("faults").items() if k != "randomize_physics"},
    )
    obs, info = vec.reset()
    assert obs.shape == (2, 8 * OBS_DIM)
    assert info["critic_obs"].shape == (2, 8 * OBS_DIM + PRIVILEGED_EXTRA_DIM)
    # Last 6 elements of critic_obs are the 6 randomized physics multipliers.
    expected_scales = np.stack(
        [
            vec.state.mass_scale,
            vec.state.drag_scale,
            vec.state.stiffness_scale,
            vec.state.damping_scale,
            vec.state.cable_speed_scale,
            vec.state.cable_accel_scale,
        ],
        axis=1,
    ).astype(np.float32)
    np.testing.assert_allclose(info["critic_obs"][:, -6:], expected_scales, atol=1e-6)

    # Force env 0 to cross below the moving deck plane in one control step -> MISS.
    vec.state.pos[0, 2] = vec.cfg["cables"]["plane_height"] - (
        vec.cfg["booster"]["hook_height"] - vec.cfg["booster"]["com_height"]
    ) + 0.15
    vec.state.vel[0, 2] = -30.0
    _, _, term, _, step_info = vec.step(np.zeros((2, ACT_DIM)))
    assert term[0] and not term[1]
    assert "final_critic_obs" in step_info
    assert step_info["final_critic_obs"].shape == (2, 8 * OBS_DIM + PRIVILEGED_EXTRA_DIM)
    np.testing.assert_allclose(step_info["final_critic_obs"][0, -6:], expected_scales[0], atol=1e-6)


def test_perturbed_heldout_evaluation_is_deterministic():
    from baselines import PredictiveController

    cfg = load_config()
    ctrl = PredictiveController(cfg).act
    a = evaluate_controller(ctrl, "rough_perturbed", num_scenarios=20, batch_size=20, cfg=cfg)
    b = evaluate_controller(ctrl, "rough_perturbed", num_scenarios=20, batch_size=20, cfg=cfg)
    assert a == b
    assert len(a["caught_flags"]) == 20


def test_dense_tracking_wrapper_decays_to_zero():
    raw = CableCatchVecEnv(num_envs=4, seed=0, **condition_kwargs("calm"))
    wrapped = SafeDenseTrackingWrapper(raw, weight=0.12, decay_steps=16)
    wrapped.reset()
    assert wrapped.current_weight == 0.12
    for _ in range(4):
        wrapped.step(np.zeros((4, ACT_DIM)))
    assert wrapped.current_weight == 0.0


def test_curriculum_thresholds_and_ppo_step():
    cfg = load_config()
    env_no_curr = Phase4TrainingEnv(
        num_envs=8, cfg=cfg, seed=0, history_len=8, privileged_critic=True, curriculum_enabled=False
    )
    assert env_no_curr.level == MAX_LEVEL
    env_no_curr.reset()
    assert (env_no_curr.env_levels == MAX_LEVEL).all()

    env = Phase4TrainingEnv(
        num_envs=8,
        cfg=cfg,
        seed=0,
        history_len=8,
        privileged_critic=True,
        curriculum_enabled=True,
        promo_window=10,
        dense_weight=0.12,
        dense_decay_steps=64,
    )
    assert env.level == 0
    obs, info = env.reset()
    assert obs.shape == (8, 8 * OBS_DIM)
    assert info["critic_obs"].shape == (8, 8 * OBS_DIM + PRIVILEGED_EXTRA_DIM)

    # Verify level 0-2 promote at 90% and level 3-4 promote at 85%.
    assert PROMOTE_THRESHOLDS[2] == 0.90
    assert PROMOTE_THRESHOLDS[3] == 0.85
    assert PROMOTE_THRESHOLDS[4] == 0.85

    env.level = 3
    env.level_outcomes.extend([1.0] * 8 + [0.0] * 2)  # 80% < 85%
    env._maybe_promote()
    assert env.level == 3
    env.level_outcomes.clear()
    env.level_outcomes.extend([1.0] * 9 + [0.0])  # 90% >= 85%
    env._maybe_promote()
    assert env.level == 4

    # Smoke test one PPO update with privileged critic and 8-step history.
    ppo_cfg = PPOConfig(num_envs=8, num_steps=8, minibatch_size=32, update_epochs=2, hidden_sizes=(32, 32), seed=0)
    agent = PPOAgent(obs_dim=8 * OBS_DIM, act_dim=ACT_DIM, config=ppo_cfg, critic_obs_dim=env.critic_obs_dim)
    hist = agent.train(env, total_timesteps=64)
    assert len(hist) == 1
    assert np.isfinite(hist[0]["policy_loss"])
    assert 0.0 <= hist[0]["clipped_obs_frac"] <= 1.0
    assert set(env.level_catch_rates.keys()) == set(range(MAX_LEVEL + 1))

    # Verify early stop via eval_callback `_stop` flag.
    hist_stop = agent.train(
        env,
        total_timesteps=256,
        eval_callback=lambda _a, upd, _s: {"_stop": upd >= 2},
        eval_every_updates=1,
    )
    assert len(hist_stop) == 2


def test_calibrated_obs_norm_has_nonzero_std_clips_and_freezes():
    from train.train_phase4 import RUN_GROUPS, calibrate_obs_norm

    cfg = load_config()
    flags = RUN_GROUPS["main"]
    ppo_cfg = PPOConfig(
        num_envs=8,
        num_steps=8,
        minibatch_size=32,
        update_epochs=1,
        freeze_obs_norm=True,
        min_obs_std=1e-2,
        clip_obs=10.0,
        seed=0,
    )
    agent = PPOAgent(
        obs_dim=8 * OBS_DIM,
        act_dim=ACT_DIM,
        config=ppo_cfg,
        critic_obs_dim=8 * OBS_DIM + PRIVILEGED_EXTRA_DIM,
    )
    calibrate_obs_norm(agent, cfg, flags, seed=0, num_steps=80)
    assert np.all(agent.obs_norm.std >= 1e-2)
    # Ship channels (13..18) in newest frame have realistic non-zero variance across levels 0-5.
    ship_std = agent.obs_norm.std.reshape(8, OBS_DIM)[7, 13:19]
    assert np.all(ship_std >= 1e-2)
    assert ship_std[2] > 0.1 and ship_std[5] > 0.1

    # Clipping bounds hold even under extreme values, and frozen stats don't change during train().
    saved_mean = agent.obs_norm.mean.copy()
    extreme = np.full((2, 8 * OBS_DIM), 1e6, dtype=np.float32)
    normed = agent.obs_norm.normalize(extreme, update=False)
    assert normed.max() == 10.0

    env = Phase4TrainingEnv(num_envs=8, cfg=cfg, seed=0, history_len=8, privileged_critic=True)
    agent.train(env, total_timesteps=64)
    np.testing.assert_array_equal(agent.obs_norm.mean, saved_mean)


def test_dense_hold_until_level5_or_65pct_and_zero_by_90pct():
    cfg = load_config()
    env = Phase4TrainingEnv(
        num_envs=8,
        cfg=cfg,
        seed=0,
        history_len=8,
        privileged_critic=True,
        curriculum_enabled=True,
        promo_window=10,
        dense_weight=0.12,
        dense_hold_steps=650,
        dense_zero_steps=900,
    )
    env.steps_elapsed = 300
    assert env.current_dense_weight == 0.12

    # Promote to level 5 early (at step 300 < 650): decay starts immediately from 300 -> 900.
    env.level = 4
    env.level_outcomes.extend([1.0] * 10)
    env._maybe_promote()
    assert env.level == 5
    assert env.decay_start_step == 300
    assert env.current_dense_weight == 0.12
    env.steps_elapsed = 600
    assert np.isclose(env.current_dense_weight, 0.06)
    env.steps_elapsed = 900
    assert env.current_dense_weight == 0.0

    # Without reaching level 5, hold until 65% (650), then zero by 90% (900).
    env2 = Phase4TrainingEnv(
        num_envs=8,
        cfg=cfg,
        seed=0,
        history_len=8,
        privileged_critic=True,
        curriculum_enabled=True,
        dense_weight=0.12,
        dense_hold_steps=650,
        dense_zero_steps=900,
    )
    env2.steps_elapsed = 649
    assert env2.current_dense_weight == 0.12
    env2.steps_elapsed = 775
    assert np.isclose(env2.current_dense_weight, 0.06)
    env2.steps_elapsed = 900
    assert env2.current_dense_weight == 0.0
