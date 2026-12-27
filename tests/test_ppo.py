"""Unit tests for PPO modules: normalization, GAE buffer, checkpoints, NPZ parity, and toy control."""

import numpy as np
import torch

from ppo import (
    ActorCritic,
    PPOAgent,
    PPOConfig,
    RolloutBuffer,
    RunningMeanStd,
    explained_variance,
    numpy_actor_forward,
    numpy_critic_value,
)


def test_running_mean_std_matches_numpy_and_roundtrips():
    rng = np.random.default_rng(0)
    chunks = [rng.normal(loc=[1.0, -3.0, 5.0], scale=[2.0, 0.5, 4.0], size=(64, 3)) for _ in range(5)]
    all_data = np.concatenate(chunks, axis=0)

    rms = RunningMeanStd(3, epsilon=1e-8, clip=10.0)
    for c in chunks:
        rms.update(c)

    np.testing.assert_allclose(rms.mean, all_data.mean(axis=0), atol=1e-6)
    np.testing.assert_allclose(rms.var, all_data.var(axis=0), atol=1e-6)

    normed = rms.normalize(chunks[0], update=False)
    assert normed.dtype == np.float32
    assert normed.min() >= -10.0 and normed.max() <= 10.0

    rms2 = RunningMeanStd(3)
    rms2.load_state_dict(rms.state_dict())
    np.testing.assert_array_equal(rms2.mean, rms.mean)
    np.testing.assert_array_equal(rms2.var, rms.var)
    assert rms2.count == rms.count


def test_rollout_buffer_gae_separates_termination_and_truncation():
    # 3 steps, 2 envs.
    # Env 0: running -> terminated at step 1 -> new episode at step 2.
    # Env 1: running -> truncated at step 1 -> new episode at step 2.
    buf = RolloutBuffer(num_steps=3, num_envs=2, obs_dim=2, act_dim=1)
    gamma = 0.9
    lam = 0.5

    rewards = [np.array([1.0, 1.0]), np.array([2.0, 2.0]), np.array([3.0, 3.0])]
    values = [torch.tensor([0.5, 0.5]), torch.tensor([1.0, 1.0]), torch.tensor([4.0, 4.0])]
    terminated = [np.array([False, False]), np.array([True, False]), np.array([False, False])]
    truncated = [np.array([False, False]), np.array([False, True]), np.array([False, False])]
    final_obs = np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32)  # used for env 1 at step 1

    for t in range(3):
        buf.add(
            step=t,
            obs=np.zeros((2, 2), dtype=np.float32),
            action=torch.zeros((2, 1)),
            logprob=torch.zeros(2),
            reward=rewards[t],
            terminated=terminated[t],
            truncated=truncated[t],
            value=values[t],
            final_critic_obs=final_obs if t == 1 else None,
        )

    last_value = torch.tensor([2.0, 2.0])

    # Critic returns 5.0 for final_obs[1].
    def fake_critic(x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[0],), 5.0)

    buf.compute_returns_and_advantage(last_value=last_value, gamma=gamma, gae_lambda=lam, critic_fn=fake_critic)

    # Step 2 (both running to last_value=2.0): delta = 3.0 + 0.9*2.0 - 4.0 = 0.8
    expected_adv2 = 0.8
    # Step 1, Env 0 (terminated): next_val = 0, no GAE carry from step 2 -> delta = 2.0 + 0 - 1.0 = 1.0
    expected_adv1_env0 = 1.0
    # Step 1, Env 1 (truncated): next_val = 5.0, no GAE carry from step 2 -> delta = 2.0 + 0.9*5.0 - 1.0 = 5.5
    expected_adv1_env1 = 5.5
    # Step 0, Env 0 (running): delta = 1.0 + 0.9*1.0 - 0.5 = 1.4, plus 0.9*0.5*1.0 = 1.85
    expected_adv0_env0 = 1.4 + gamma * lam * expected_adv1_env0
    # Step 0, Env 1 (running): delta = 1.4, plus 0.9*0.5*5.5 = 3.875
    expected_adv0_env1 = 1.4 + gamma * lam * expected_adv1_env1

    np.testing.assert_allclose(buf.advantages[:, 0].numpy(), [expected_adv0_env0, expected_adv1_env0, expected_adv2], atol=1e-5)
    np.testing.assert_allclose(buf.advantages[:, 1].numpy(), [expected_adv0_env1, expected_adv1_env1, expected_adv2], atol=1e-5)
    np.testing.assert_allclose(buf.returns.numpy(), (buf.advantages + buf.values).numpy(), atol=1e-6)


def test_checkpoint_roundtrip_and_npz_matches_pytorch(tmp_path):
    cfg = PPOConfig(num_envs=4, num_steps=8, minibatch_size=16, update_epochs=2, hidden_sizes=(32, 32), seed=7)
    agent = PPOAgent(obs_dim=6, act_dim=2, config=cfg)
    rng = np.random.default_rng(1)
    sample_obs = rng.normal(0.0, 2.0, size=(32, 6)).astype(np.float32)
    agent.obs_norm.update(sample_obs)

    ckpt_path = tmp_path / "ckpt.pt"
    npz_path = tmp_path / "policy.npz"
    agent.save_checkpoint(ckpt_path)
    agent.export_npz(npz_path, include_critic=True)

    loaded = PPOAgent.load_checkpoint(ckpt_path)
    test_obs = rng.normal(0.0, 3.0, size=(10, 6)).astype(np.float32)
    act_orig = agent.act(test_obs, deterministic=True)
    act_loaded = loaded.act(test_obs, deterministic=True)
    np.testing.assert_allclose(act_orig, act_loaded, atol=1e-6)

    weights = dict(np.load(npz_path))
    act_numpy = numpy_actor_forward(test_obs, weights)
    np.testing.assert_allclose(act_orig, act_numpy, atol=1e-5)

    with torch.no_grad():
        obs_t = torch.as_tensor(agent._norm_obs(test_obs, update=False), dtype=torch.float32)
        val_torch = agent.model.get_value(obs_t).cpu().numpy()
    val_numpy = numpy_critic_value(test_obs, weights)
    assert val_numpy is not None
    np.testing.assert_allclose(val_torch, val_numpy, atol=1e-5)


def test_web_phase3_seed2_npz_matches_pytorch():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    pt_path = root / "results" / "phase3" / "checkpoints" / "ours_seed2.pt"
    npz_path = root / "web" / "checkpoints" / "ours_seed2.npz"
    assert pt_path.exists() and npz_path.exists()

    agent = PPOAgent.load_checkpoint(pt_path)
    rng = np.random.default_rng(123)
    test_obs = rng.normal(0.0, 2.0, size=(32, agent.obs_dim)).astype(np.float32)
    act_torch = agent.act(test_obs, deterministic=True)
    with torch.no_grad():
        obs_t = torch.as_tensor(agent._norm_obs(test_obs, update=False), dtype=torch.float32)
        val_torch = agent.model.get_value(obs_t).cpu().numpy()

    weights = dict(np.load(npz_path))
    act_numpy = numpy_actor_forward(test_obs, weights)
    val_numpy = numpy_critic_value(test_obs, weights)
    assert val_numpy is not None
    np.testing.assert_allclose(act_torch, act_numpy, atol=1e-5)
    np.testing.assert_allclose(val_torch, val_numpy, atol=1e-5)


def test_explained_variance():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert explained_variance(y, y) == 1.0
    assert explained_variance(np.zeros_like(y), y) == 0.0
    assert explained_variance(-y, y) < 0.0


def test_safe_dense_tracking_wrapper_handles_autoreset_and_reward():
    from env import ACT_DIM, CableCatchVecEnv, condition_kwargs
    from train.wrappers import SafeDenseTrackingWrapper

    raw = CableCatchVecEnv(num_envs=2, seed=0, **condition_kwargs("calm"))
    wrapped = SafeDenseTrackingWrapper(raw, weight=0.12)
    obs, _ = wrapped.reset()
    assert obs.shape == (2, 35)
    # Force env 0 near plane to trigger MISS on next step.
    raw.state.pos[0, 2] = raw.cfg["cables"]["plane_height"] - (
        raw.cfg["booster"]["hook_height"] - raw.cfg["booster"]["com_height"]
    ) + 0.15
    raw.state.vel[0, 2] = -5.0
    obs1, rew1, term1, trunc1, info1 = wrapped.step(np.zeros((2, ACT_DIM)))
    assert term1[0] and not term1[1]
    assert "final_observation" in info1
    # Env 0 was reset back to start_height ~60m, env 1 received positive tracking bonus.
    assert raw.state.t[0] == 0.0 and raw.state.t[1] > 0.0
    assert rew1[1] > -0.1
    assert obs1.shape == (2, 35)


def test_ppo_solves_batched_continuous_regulator(tmp_path):
    """Fast continuous 2D point-mass regulator smoke test verifying learning + TensorBoard logs."""
    class BatchedPointRegulator:
        def __init__(self, num_envs: int, seed: int = 0):
            self.num_envs = num_envs
            self.rng = np.random.default_rng(seed)
            self.pos = np.zeros((num_envs, 2), dtype=np.float32)
            self.vel = np.zeros((num_envs, 2), dtype=np.float32)
            self.steps = np.zeros(num_envs, dtype=int)

        def reset(self):
            self.pos = self.rng.uniform(-1.0, 1.0, (self.num_envs, 2)).astype(np.float32)
            self.vel = np.zeros((self.num_envs, 2), dtype=np.float32)
            self.steps[:] = 0
            return np.concatenate([self.pos, self.vel], axis=1), {}

        def step(self, action):
            act = np.clip(action, -1.0, 1.0).astype(np.float32)
            self.vel = 0.9 * self.vel + 0.1 * act
            self.pos = self.pos + 0.1 * self.vel
            self.steps += 1
            reward = -np.sum(self.pos ** 2, axis=1) - 0.05 * np.sum(act ** 2, axis=1)
            truncated = self.steps >= 50
            terminated = np.zeros(self.num_envs, dtype=bool)
            info = {}
            if truncated.any():
                info["final_observation"] = np.concatenate([self.pos, self.vel], axis=1).copy()
                idx = np.flatnonzero(truncated)
                self.pos[idx] = self.rng.uniform(-1.0, 1.0, (idx.size, 2)).astype(np.float32)
                self.vel[idx] = 0.0
                self.steps[idx] = 0
            return np.concatenate([self.pos, self.vel], axis=1), reward, terminated, truncated, info

    env = BatchedPointRegulator(num_envs=32, seed=0)
    cfg = PPOConfig(
        num_envs=32,
        num_steps=64,
        minibatch_size=256,
        update_epochs=6,
        gamma=0.98,
        gae_lambda=0.95,
        lr=1e-3,
        ent_coef=0.0,
        hidden_sizes=(64, 64),
        seed=0,
    )
    agent = PPOAgent(obs_dim=4, act_dim=2, config=cfg)
    history = agent.train(env, total_timesteps=40_960, log_dir=tmp_path / "tb")
    rews = [h["ep_rew_mean"] for h in history if not np.isnan(h["ep_rew_mean"])]
    assert len(rews) >= 2
    assert rews[-1] > rews[0] + 5.0
    assert rews[-1] > -12.0
    assert any((tmp_path / "tb").iterdir())
