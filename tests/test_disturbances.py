"""Tests for ship wave motion, wind gusts, sensor degradation, and motor faults."""

import numpy as np
import pytest

from sim import cables, deck, quat, sensors, wind
from sim.config import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_wave_deck_omega_matches_rotation_derivative(cfg):
    rng = np.random.default_rng(1)
    preset = cfg["presets"]["rough"]
    wave = deck.make_deck(4, rng, cfg, preset=preset, enabled=True)
    t = np.array([1.2, 3.4, 5.6, 7.8])
    eps = 1e-6
    p0 = wave(t - eps)
    p1 = wave(t)
    p2 = wave(t + eps)

    # Translational velocity matches finite difference.
    np.testing.assert_allclose((p2.pos - p0.pos) / (2.0 * eps), p1.vel, atol=1e-6)

    # Skew-symmetric R_dot @ R^T matches world angular velocity.
    r0 = quat.to_matrix(p0.quat)
    r1 = quat.to_matrix(p1.quat)
    r2 = quat.to_matrix(p2.quat)
    r_dot = (r2 - r0) / (2.0 * eps)
    skew = r_dot @ r1.transpose(0, 2, 1)
    omega_fd = np.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], axis=1)
    np.testing.assert_allclose(omega_fd, p1.omega, atol=1e-5)


def test_wave_deck_off_returns_still(cfg):
    fn = deck.make_deck(3, np.random.default_rng(0), cfg, preset=cfg["presets"]["extreme"], enabled=False)
    assert fn is deck.still
    fn_calm = deck.make_deck(3, np.random.default_rng(0), cfg, preset=cfg["presets"]["calm"], enabled=True)
    assert fn_calm is deck.still


def test_wind_field_switches_and_gust_statistics(cfg):
    rng = np.random.default_rng(2)
    off = wind.WindField(8, rng, cfg, mean_speed=20.0, enabled=False)
    np.testing.assert_array_equal(off.step(0.05), 0.0)

    steady = wind.WindField(8, np.random.default_rng(2), cfg, mean_speed=12.0, enabled=True, gusts_enabled=False)
    w0 = steady.step(0.05).copy()
    w1 = steady.step(0.05).copy()
    np.testing.assert_array_equal(w0, w1)
    np.testing.assert_allclose(np.linalg.norm(w0, axis=1), 12.0)

    gusty = wind.WindField(200, np.random.default_rng(3), cfg, mean_speed=20.0, enabled=True, gusts_enabled=True)
    samples = np.stack([gusty.step(0.05) for _ in range(200)], axis=0)
    # Subtract each env's mean wind to inspect gust standard deviation.
    gusts = samples - gusty.mean[None, :, :]
    assert gusts[:, :, 0].std() == pytest.approx(cfg["wind"]["gust_intensity"] * 20.0, rel=0.2)
    assert gusts[:, :, 2].std() == pytest.approx(cfg["wind"]["vertical_gust_intensity"] * 20.0, rel=0.2)


def test_sensor_delay_noise_and_dropout(cfg):
    n = 4
    # Test pure delay: step-function truth appears after delay_steps.
    sm = sensors.SensorModel(n, np.random.default_rng(4), cfg, noise_enabled=False, delay_enabled=True, dropout_enabled=False)
    sm.delay_steps[:] = np.array([0, 1, 3, 6])
    init = np.zeros((n, sensors.NUM_SENSED))
    out0 = sm.observe(init)
    np.testing.assert_array_equal(out0, 0.0)

    step = np.ones((n, sensors.NUM_SENSED))
    seen_at = np.full(n, -1)
    for k in range(1, 8):
        out = sm.observe(step)
        newly = (seen_at < 0) & (out[:, 0] == 1.0)
        seen_at[newly] = k
    np.testing.assert_array_equal(seen_at, [1, 2, 4, 7])

    # Test noise switch adds zero-mean variance matching configured stds.
    noisy = sensors.SensorModel(500, np.random.default_rng(5), cfg, noise_enabled=True, delay_enabled=False, dropout_enabled=False)
    reading = noisy.observe(np.zeros((500, sensors.NUM_SENSED)))
    assert reading[:, 0].std() == pytest.approx(cfg["sensors"]["pos_noise_std"], rel=0.15)
    assert reading[:, 6].std() == pytest.approx(cfg["sensors"]["tilt_noise_std"], rel=0.15)

    # Test dropout freezes output when forced.
    drop_sm = sensors.SensorModel(1, np.random.default_rng(6), cfg, noise_enabled=False, delay_enabled=False, dropout_enabled=True)
    drop_sm.dropout_prob = 0.0
    np.testing.assert_allclose(drop_sm.observe(np.full((1, sensors.NUM_SENSED), 2.0)), 2.0)
    drop_sm.dropout_prob = 1.0
    np.testing.assert_allclose(drop_sm.observe(np.full((1, sensors.NUM_SENSED), 9.0)), 2.0)


def test_motor_faults_reduce_speed_add_lag_and_jam(cfg):
    n = 3
    fm = sensors.FaultModel(n, np.random.default_rng(7), cfg, enabled=True)
    fm.reset(np.array([True, False, False]), fixed_fault=(0, sensors.FAULT_REDUCED_SPEED))
    fm.reset(np.array([False, True, False]), fixed_fault=(1, sensors.FAULT_EXTRA_LAG))
    fm.reset(np.array([False, False, True]), fixed_fault=(2, sensors.FAULT_JAMMED))

    pos = np.full((n, 4), 6.0)
    vel = np.zeros((n, 4))
    action = np.ones((n, 4))
    for _ in range(40):
        eff_action, scale = fm.apply(action)
        for _ in range(10):
            pos, vel = cables.step(pos, vel, eff_action, 0.005, cfg, speed_scale=scale)

    # Env 0, cable 0: reduced top speed (half of 3 m/s).
    assert vel[0, 0] == pytest.approx(cfg["cables"]["max_speed"] * cfg["faults"]["speed_scale"])
    # Env 1, cable 1: lagged behind healthy cable 0 in env 1.
    assert pos[1, 1] < pos[1, 0] - 0.1
    # Env 2, cable 2: jammed in place.
    assert pos[2, 2] == 6.0
    assert vel[2, 2] == 0.0


def test_zero_amplitude_skip_matches_still_and_zero_wind(cfg):
    rng = np.random.default_rng(10)
    wave = deck.WaveDeck(4, rng, cfg, heave=1.0, roll_deg=2.5, pitch_deg=1.5)
    mask = np.ones(4, dtype=bool)
    wave.reset(mask, heave=0.0, roll_deg=0.0, pitch_deg=0.0)
    t = np.array([0.0, 2.5, 5.0, 7.5])
    pose_wave = wave(t)
    pose_still = deck.still(t)
    np.testing.assert_array_equal(pose_wave.pos, pose_still.pos)
    np.testing.assert_array_equal(pose_wave.quat, pose_still.quat)
    np.testing.assert_array_equal(pose_wave.vel, pose_still.vel)
    np.testing.assert_array_equal(pose_wave.omega, pose_still.omega)

    wf = wind.WindField(4, np.random.default_rng(11), cfg, mean_speed=12.0, enabled=True, gusts_enabled=True)
    wf.reset(mask, mean_speed=0.0)
    np.testing.assert_array_equal(wf.step(0.05), 0.0)
