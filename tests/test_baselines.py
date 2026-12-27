"""Tests for baseline controllers and frozen held-out evaluation."""

import numpy as np

from baselines import OracleController, PredictiveController, StaticController
from env import ACT_DIM, CableCatchVecEnv, condition_kwargs
from eval.heldout import evaluate_controller


def test_baseline_controllers_return_bounded_actions():
    vec = CableCatchVecEnv(num_envs=4, **condition_kwargs("moderate"), seed=0, history_len=3)
    obs, _ = vec.reset()
    for ctrl, arg in [
        (StaticController(vec.cfg), obs),
        (PredictiveController(vec.cfg), obs),
        (OracleController(vec.cfg), vec),
    ]:
        act = ctrl.act(arg)
        assert act.shape == (4, ACT_DIM)
        assert act.min() >= -1.0 and act.max() <= 1.0


def test_predictive_and_oracle_beat_static_on_heldout_slice():
    from sim.config import load_config

    cfg = load_config()
    st = evaluate_controller(StaticController(cfg).act, "calm", num_scenarios=40, batch_size=40, cfg=cfg)
    pr = evaluate_controller(PredictiveController(cfg).act, "calm", num_scenarios=40, batch_size=40, cfg=cfg)
    oc = evaluate_controller(OracleController(cfg).act, "calm", num_scenarios=40, uses_env=True, batch_size=40, cfg=cfg)

    assert pr["catch_rate"] > st["catch_rate"] + 0.5
    assert oc["catch_rate"] >= pr["catch_rate"]


def test_heldout_evaluation_is_deterministic():
    from sim.config import load_config

    cfg = load_config()
    a = evaluate_controller(PredictiveController(cfg).act, "rough", num_scenarios=20, batch_size=20, cfg=cfg)
    b = evaluate_controller(PredictiveController(cfg).act, "rough", num_scenarios=20, batch_size=20, cfg=cfg)
    assert a == b
