"""PPO trainer with observation normalization, LR decay, checkpointing, and TensorBoard logging."""

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from ppo.buffer import RolloutBuffer
from ppo.networks import ActorCritic, extract_actor_npz_dict
from ppo.norm import RunningMeanStd
from sim.state import CAUGHT


@dataclass
class PPOConfig:
    """Hyperparameters matching docs/spec.md Part 4 defaults."""

    num_envs: int = 512
    num_steps: int = 128
    minibatch_size: int = 4096
    update_epochs: int = 10
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    lr: float = 3e-4
    lr_decay: bool = True
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden_sizes: tuple[int, ...] = (256, 256)
    init_log_std: float = 0.0
    clip_vloss: bool = False
    norm_obs: bool = True
    freeze_obs_norm: bool = False
    min_obs_std: float = 1e-2
    clip_obs: float = 10.0
    target_kl: float | None = None
    device: str = "cpu"
    seed: int = 0


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Fraction of target variance explained by predictions."""
    var_y = float(np.var(y_true))
    if var_y <= 1e-12:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / var_y)


class PPOAgent:
    """Self-contained PPO agent with rollout collection, updates, checkpoints, and inference."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        config: PPOConfig | None = None,
        critic_obs_dim: int | None = None,
    ):
        self.cfg = config if config is not None else PPOConfig()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.critic_obs_dim = obs_dim if critic_obs_dim is None else critic_obs_dim
        self.device = torch.device(self.cfg.device)

        torch.manual_seed(self.cfg.seed)
        self.np_rng = np.random.default_rng(self.cfg.seed)

        self.model = ActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            critic_obs_dim=self.critic_obs_dim,
            hidden_sizes=self.cfg.hidden_sizes,
            init_log_std=self.cfg.init_log_std,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr, eps=1e-5)

        self.obs_norm = (
            RunningMeanStd(obs_dim, clip=self.cfg.clip_obs, min_std=self.cfg.min_obs_std)
            if self.cfg.norm_obs
            else None
        )
        self.critic_obs_norm = (
            RunningMeanStd(self.critic_obs_dim, clip=self.cfg.clip_obs, min_std=self.cfg.min_obs_std)
            if (self.cfg.norm_obs and self.critic_obs_dim != obs_dim)
            else None
        )

        self.global_step = 0
        self.update_count = 0
        self.last_clipped_obs_frac = 0.0

    def _norm_obs(self, obs: np.ndarray, update: bool = False) -> np.ndarray:
        if self.obs_norm is None:
            return np.asarray(obs, dtype=np.float32)
        return self.obs_norm.normalize(obs, update=update)

    def _norm_critic_obs(self, critic_obs: np.ndarray | None, norm_actor_obs: np.ndarray, update: bool = False) -> np.ndarray:
        if critic_obs is None or self.critic_obs_dim == self.obs_dim:
            return norm_actor_obs
        if self.critic_obs_norm is None:
            return np.asarray(critic_obs, dtype=np.float32)
        return self.critic_obs_norm.normalize(critic_obs, update=update)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Compute actions for a batch `(N, obs_dim)` of raw observations."""
        norm_obs = self._norm_obs(obs, update=False)
        obs_t = torch.as_tensor(norm_obs, dtype=torch.float32, device=self.device)
        if deterministic:
            action = self.model.act_deterministic(obs_t)
        else:
            action, _, _, _ = self.model.get_action_and_value(obs_t)
        return action.cpu().numpy()

    def train(
        self,
        env,
        total_timesteps: int,
        log_dir: str | Path | None = None,
        eval_callback=None,
        eval_every_updates: int = 0,
        log_every_updates: int = 1,
        lr_fn=None,
    ) -> list[dict]:
        """Train on a batched environment returning `(obs, reward, terminated, truncated, info)`."""
        cfg = self.cfg
        batch_size = cfg.num_envs * cfg.num_steps
        num_updates = max(total_timesteps // batch_size, 1)

        writer = SummaryWriter(str(log_dir)) if log_dir is not None else None
        buffer = RolloutBuffer(
            num_steps=cfg.num_steps,
            num_envs=cfg.num_envs,
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            critic_obs_dim=self.critic_obs_dim,
            device=self.device,
        )

        obs, info = env.reset()
        ep_ret = np.zeros(cfg.num_envs, dtype=np.float64)
        ep_len = np.zeros(cfg.num_envs, dtype=np.int64)
        recent_returns: deque[float] = deque(maxlen=500)
        recent_lengths: deque[int] = deque(maxlen=500)
        recent_catches: deque[float] = deque(maxlen=500)

        history: list[dict] = []
        start_time = time.perf_counter()

        for update in range(1, num_updates + 1):
            if lr_fn is not None:
                lr_now = float(lr_fn(update, num_updates, cfg.lr))
            elif cfg.lr_decay:
                frac = 1.0 - (update - 1.0) / num_updates
                lr_now = frac * cfg.lr
            else:
                lr_now = cfg.lr
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr_now

            buffer.reset()
            self.model.eval()
            update_norm = not cfg.freeze_obs_norm
            clipped_obs_count = 0
            clipped_obs_total = 0

            for step in range(cfg.num_steps):
                self.global_step += cfg.num_envs
                norm_obs = self._norm_obs(obs, update=update_norm)
                if self.obs_norm is not None:
                    clip_val = np.float32(self.obs_norm.clip)
                    clipped_obs_count += int(np.sum(np.abs(norm_obs) >= clip_val))
                    clipped_obs_total += norm_obs.size
                raw_critic = info.get("critic_obs") if isinstance(info, dict) else None
                norm_critic = self._norm_critic_obs(raw_critic, norm_obs, update=update_norm)

                obs_t = torch.as_tensor(norm_obs, dtype=torch.float32, device=self.device)
                c_obs_t = torch.as_tensor(norm_critic, dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    action_t, logprob_t, _, value_t = self.model.get_action_and_value(obs_t, critic_obs=c_obs_t)

                next_obs, reward, terminated, truncated, next_info = env.step(action_t.cpu().numpy())

                ep_ret += reward
                ep_len += 1
                done = np.asarray(terminated, dtype=bool) | np.asarray(truncated, dtype=bool)
                if done.any():
                    for idx in np.flatnonzero(done):
                        recent_returns.append(float(ep_ret[idx]))
                        recent_lengths.append(int(ep_len[idx]))
                        if isinstance(next_info, dict) and "outcome" in next_info:
                            recent_catches.append(1.0 if int(next_info["outcome"][idx]) == CAUGHT else 0.0)
                    ep_ret[done] = 0.0
                    ep_len[done] = 0

                final_obs = None
                if (np.asarray(truncated, dtype=bool) & ~np.asarray(terminated, dtype=bool)).any():
                    if isinstance(next_info, dict) and "final_critic_obs" in next_info:
                        final_obs = self._norm_critic_obs(next_info["final_critic_obs"], next_info["final_observation"], update=False)
                    elif isinstance(next_info, dict) and "final_observation" in next_info:
                        final_obs = self._norm_obs(next_info["final_observation"], update=False)
                    else:
                        final_obs = self._norm_obs(next_obs, update=False)

                buffer.add(
                    step=step,
                    obs=norm_obs,
                    action=action_t,
                    logprob=logprob_t,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    value=value_t,
                    critic_obs=norm_critic if buffer.has_separate_critic_obs else None,
                    final_critic_obs=final_obs,
                )
                obs = next_obs
                info = next_info

            # Bootstrap value at rollout end.
            norm_obs_last = self._norm_obs(obs, update=False)
            raw_critic_last = info.get("critic_obs") if isinstance(info, dict) else None
            norm_critic_last = self._norm_critic_obs(raw_critic_last, norm_obs_last, update=False)
            last_c_t = torch.as_tensor(norm_critic_last, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                last_value = self.model.get_value(last_c_t)

            buffer.compute_returns_and_advantage(
                last_value=last_value,
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
                critic_fn=self.model.get_value,
            )

            metrics = self._update_from_buffer(buffer)
            self.update_count += 1

            clipped_obs_frac = clipped_obs_count / max(clipped_obs_total, 1) if self.obs_norm is not None else 0.0
            self.last_clipped_obs_frac = float(clipped_obs_frac)
            sps = self.global_step / max(time.perf_counter() - start_time, 1e-6)
            metrics.update(
                {
                    "update": update,
                    "global_step": self.global_step,
                    "learning_rate": lr_now,
                    "sps": float(sps),
                    "clipped_obs_frac": float(clipped_obs_frac),
                    "ep_rew_mean": float(np.mean(recent_returns)) if recent_returns else float("nan"),
                    "ep_len_mean": float(np.mean(recent_lengths)) if recent_lengths else float("nan"),
                    "train_catch_rate": float(np.mean(recent_catches)) if recent_catches else float("nan"),
                }
            )

            should_stop = False
            if eval_callback is not None and eval_every_updates > 0 and (
                update % eval_every_updates == 0 or update == num_updates
            ):
                eval_metrics = eval_callback(self, update, self.global_step)
                if eval_metrics:
                    should_stop = bool(eval_metrics.pop("_stop", False))
                    metrics.update(eval_metrics)
                    if writer is not None:
                        for k, v in eval_metrics.items():
                            if isinstance(v, (int, float)) and not np.isnan(v):
                                writer.add_scalar(f"eval/{k}", v, self.global_step)

            history.append(metrics)

            if writer is not None and (update % log_every_updates == 0 or update == num_updates):
                writer.add_scalar("charts/learning_rate", lr_now, self.global_step)
                writer.add_scalar("charts/SPS", sps, self.global_step)
                writer.add_scalar("rollout/clipped_obs_frac", metrics["clipped_obs_frac"], self.global_step)
                writer.add_scalar("losses/value_loss", metrics["value_loss"], self.global_step)
                writer.add_scalar("losses/policy_loss", metrics["policy_loss"], self.global_step)
                writer.add_scalar("losses/entropy", metrics["entropy"], self.global_step)
                writer.add_scalar("losses/approx_kl", metrics["approx_kl"], self.global_step)
                writer.add_scalar("losses/clipfrac", metrics["clipfrac"], self.global_step)
                writer.add_scalar("losses/explained_variance", metrics["explained_variance"], self.global_step)
                if not np.isnan(metrics["ep_rew_mean"]):
                    writer.add_scalar("rollout/ep_rew_mean", metrics["ep_rew_mean"], self.global_step)
                    writer.add_scalar("rollout/ep_len_mean", metrics["ep_len_mean"], self.global_step)
                if not np.isnan(metrics["train_catch_rate"]):
                    writer.add_scalar("rollout/catch_rate", metrics["train_catch_rate"], self.global_step)

            if should_stop:
                break

        if writer is not None:
            writer.close()
        return history

    def _update_from_buffer(self, buffer: RolloutBuffer) -> dict:
        cfg = self.cfg
        self.model.train()

        batch_size = buffer.num_steps * buffer.num_envs
        b_obs = buffer.obs.reshape(batch_size, self.obs_dim).to(self.device)
        b_c_obs = (
            buffer.critic_obs.reshape(batch_size, self.critic_obs_dim).to(self.device)
            if buffer.critic_obs is not None
            else b_obs
        )
        b_actions = buffer.actions.reshape(batch_size, self.act_dim).to(self.device)
        b_logprobs = buffer.logprobs.reshape(batch_size).to(self.device)
        b_advantages = buffer.advantages.reshape(batch_size).to(self.device)
        b_returns = buffer.returns.reshape(batch_size).to(self.device)
        b_values = buffer.values.reshape(batch_size).to(self.device)

        clipfracs = []
        pg_losses = []
        v_losses = []
        entropies = []
        approx_kls = []

        minibatch_size = min(cfg.minibatch_size, batch_size)
        for _ in range(cfg.update_epochs):
            perm = self.np_rng.permutation(batch_size)
            for start in range(0, batch_size, minibatch_size):
                mb_idx = torch.as_tensor(perm[start : start + minibatch_size], dtype=torch.long, device=self.device)
                _, newlogprob, entropy, newvalue = self.model.get_action_and_value(
                    b_obs[mb_idx], b_actions[mb_idx], critic_obs=b_c_obs[mb_idx]
                )
                logratio = newlogprob - b_logprobs[mb_idx]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                    clipfrac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean()
                    approx_kls.append(float(approx_kl.item()))
                    clipfracs.append(float(clipfrac.item()))

                mb_adv = b_advantages[mb_idx]
                if mb_adv.numel() > 1:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                if cfg.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_idx]) ** 2
                    v_clipped = b_values[mb_idx] + torch.clamp(
                        newvalue - b_values[mb_idx], -cfg.clip_coef, cfg.clip_coef
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_idx]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_idx]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * v_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                entropies.append(float(entropy_loss.item()))

            if cfg.target_kl is not None and np.mean(approx_kls[-max(batch_size // minibatch_size, 1):]) > cfg.target_kl:
                break

        ev = explained_variance(b_values.cpu().numpy(), b_returns.cpu().numpy())
        return {
            "policy_loss": float(np.mean(pg_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(approx_kls)),
            "clipfrac": float(np.mean(clipfracs)),
            "explained_variance": ev,
        }

    def save_checkpoint(self, path: str | Path, extra: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "critic_obs_dim": self.critic_obs_dim,
            "config": asdict(self.cfg),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "obs_norm": self.obs_norm.state_dict() if self.obs_norm is not None else None,
            "critic_obs_norm": self.critic_obs_norm.state_dict() if self.critic_obs_norm is not None else None,
            "global_step": self.global_step,
            "update_count": self.update_count,
            "extra": extra or {},
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str = "cpu") -> "PPOAgent":
        payload = torch.load(path, map_location=device, weights_only=False)
        cfg_dict = dict(payload["config"])
        cfg_dict["hidden_sizes"] = tuple(cfg_dict["hidden_sizes"])
        cfg_dict["device"] = device
        agent = cls(
            obs_dim=int(payload["obs_dim"]),
            act_dim=int(payload["act_dim"]),
            config=PPOConfig(**cfg_dict),
            critic_obs_dim=int(payload["critic_obs_dim"]),
        )
        agent.model.load_state_dict(payload["model_state_dict"])
        agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
        if payload["obs_norm"] is not None and agent.obs_norm is not None:
            agent.obs_norm.load_state_dict(payload["obs_norm"])
        if payload["critic_obs_norm"] is not None and agent.critic_obs_norm is not None:
            agent.critic_obs_norm.load_state_dict(payload["critic_obs_norm"])
        agent.global_step = int(payload.get("global_step", 0))
        agent.update_count = int(payload.get("update_count", 0))
        return agent

    def export_npz(self, path: str | Path, include_critic: bool = False) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        weights = extract_actor_npz_dict(
            self.model,
            self.obs_norm,
            include_critic=include_critic,
            critic_obs_norm=self.critic_obs_norm,
        )
        np.savez(path, **weights)
        return path
