"""Rollout buffer with GAE supporting separate termination and truncation."""

from typing import Callable

import numpy as np
import torch


class RolloutBuffer:
    """Stores one rollout of `(num_steps, num_envs)` transitions and computes GAE."""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        obs_dim: int,
        act_dim: int,
        critic_obs_dim: int | None = None,
        device: str | torch.device = "cpu",
    ):
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.critic_obs_dim = obs_dim if critic_obs_dim is None else critic_obs_dim
        self.has_separate_critic_obs = critic_obs_dim is not None and critic_obs_dim != obs_dim
        self.device = torch.device(device)

        self.obs = torch.zeros((num_steps, num_envs, obs_dim), dtype=torch.float32)
        self.critic_obs = (
            torch.zeros((num_steps, num_envs, self.critic_obs_dim), dtype=torch.float32)
            if self.has_separate_critic_obs
            else None
        )
        self.actions = torch.zeros((num_steps, num_envs, act_dim), dtype=torch.float32)
        self.logprobs = torch.zeros((num_steps, num_envs), dtype=torch.float32)
        self.rewards = torch.zeros((num_steps, num_envs), dtype=torch.float32)
        self.terminated = torch.zeros((num_steps, num_envs), dtype=torch.bool)
        self.truncated = torch.zeros((num_steps, num_envs), dtype=torch.bool)
        self.values = torch.zeros((num_steps, num_envs), dtype=torch.float32)

        self.advantages = torch.zeros((num_steps, num_envs), dtype=torch.float32)
        self.returns = torch.zeros((num_steps, num_envs), dtype=torch.float32)

        # Sparse list of (step, env_idx, final_critic_obs) for truncated transitions.
        self._trunc_entries: list[tuple[int, int, np.ndarray]] = []

    def reset(self) -> None:
        self._trunc_entries.clear()

    def add(
        self,
        step: int,
        obs: np.ndarray,
        action: torch.Tensor,
        logprob: torch.Tensor,
        reward: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        value: torch.Tensor,
        critic_obs: np.ndarray | None = None,
        final_critic_obs: np.ndarray | None = None,
    ) -> None:
        self.obs[step].copy_(torch.as_tensor(obs, dtype=torch.float32))
        if self.critic_obs is not None and critic_obs is not None:
            self.critic_obs[step].copy_(torch.as_tensor(critic_obs, dtype=torch.float32))
        self.actions[step].copy_(action.detach().cpu())
        self.logprobs[step].copy_(logprob.detach().cpu())
        self.rewards[step].copy_(torch.as_tensor(reward, dtype=torch.float32))
        term_t = torch.as_tensor(terminated, dtype=torch.bool)
        trunc_t = torch.as_tensor(truncated, dtype=torch.bool)
        self.terminated[step].copy_(term_t)
        self.truncated[step].copy_(trunc_t)
        self.values[step].copy_(value.detach().cpu())

        # Only genuine truncations (not terminated) bootstrap from V(final_obs).
        pure_trunc = np.asarray(truncated, dtype=bool) & ~np.asarray(terminated, dtype=bool)
        if pure_trunc.any():
            if final_critic_obs is None:
                raise ValueError("final_critic_obs must be provided when an environment truncates")
            for env_idx in np.flatnonzero(pure_trunc):
                self._trunc_entries.append((step, int(env_idx), np.asarray(final_critic_obs[env_idx], dtype=np.float32)))

    def compute_returns_and_advantage(
        self,
        last_value: torch.Tensor,
        gamma: float,
        gae_lambda: float,
        critic_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """Compute GAE advantages and returns with exact termination vs truncation handling."""
        trunc_bootstrap = torch.zeros((self.num_steps, self.num_envs), dtype=torch.float32)
        if self._trunc_entries:
            if critic_fn is None:
                raise ValueError("critic_fn is required to bootstrap truncated episodes")
            final_batch = torch.as_tensor(
                np.stack([entry[2] for entry in self._trunc_entries], axis=0),
                dtype=torch.float32,
                device=self.device,
            )
            with torch.no_grad():
                boot_vals = critic_fn(final_batch).detach().cpu()
            for idx, (step, env_idx, _) in enumerate(self._trunc_entries):
                trunc_bootstrap[step, env_idx] = boot_vals[idx]

        last_val = last_value.detach().cpu().reshape(-1)
        lastgaelam = torch.zeros(self.num_envs, dtype=torch.float32)

        for t in reversed(range(self.num_steps)):
            done = self.terminated[t] | self.truncated[t]
            running_next_val = last_val if t == self.num_steps - 1 else self.values[t + 1]
            next_val = torch.where(done, trunc_bootstrap[t], running_next_val)
            next_nonterminal = (~done).to(dtype=torch.float32)
            delta = self.rewards[t] + gamma * next_val - self.values[t]
            lastgaelam = delta + gamma * gae_lambda * next_nonterminal * lastgaelam
            self.advantages[t] = lastgaelam

        self.returns = self.advantages + self.values
