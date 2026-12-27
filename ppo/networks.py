"""Actor-critic MLP networks and NumPy inference export helpers."""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from ppo.norm import RunningMeanStd


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    """Orthogonal weight initialization with constant bias."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def _build_mlp(in_dim: int, hidden_sizes: tuple[int, ...], out_dim: int, out_std: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_sizes:
        layers.append(layer_init(nn.Linear(prev, h), std=np.sqrt(2.0)))
        layers.append(nn.Tanh())
        prev = h
    layers.append(layer_init(nn.Linear(prev, out_dim), std=out_std))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Separate 2x256 tanh actor and critic MLPs with state-independent log_std."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        critic_obs_dim: int | None = None,
        hidden_sizes: tuple[int, ...] = (256, 256),
        init_log_std: float = 0.0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.critic_obs_dim = obs_dim if critic_obs_dim is None else critic_obs_dim
        self.hidden_sizes = tuple(hidden_sizes)

        self.actor = _build_mlp(obs_dim, self.hidden_sizes, act_dim, out_std=0.01)
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), float(init_log_std)))
        self.critic = _build_mlp(self.critic_obs_dim, self.hidden_sizes, 1, out_std=1.0)

    def get_value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        critic_obs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor(obs)
        logstd = self.actor_logstd.expand_as(mean)
        std = torch.exp(logstd)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        c_obs = obs if critic_obs is None else critic_obs
        value = self.get_value(c_obs)
        return action, logprob, entropy, value

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)


def extract_actor_npz_dict(model: ActorCritic, obs_norm: RunningMeanStd | None = None) -> dict[str, np.ndarray]:
    """Extract actor linear layers and optional observation normalization stats into a NumPy dict."""
    data: dict[str, np.ndarray] = {}
    linears = [m for m in model.actor if isinstance(m, nn.Linear)]
    data["num_layers"] = np.array(len(linears), dtype=np.int32)
    for idx, layer in enumerate(linears):
        data[f"W{idx}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        data[f"b{idx}"] = layer.bias.detach().cpu().numpy().astype(np.float32)

    if obs_norm is not None:
        data["obs_mean"] = obs_norm.mean.astype(np.float32)
        data["obs_std"] = obs_norm.std.astype(np.float32)
        data["obs_clip"] = np.array(obs_norm.clip, dtype=np.float32)
    return data


def numpy_actor_forward(obs: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Pure NumPy deterministic forward pass matching `ActorCritic.act_deterministic`."""
    x = np.asarray(obs, dtype=np.float32)
    if "obs_mean" in weights and "obs_std" in weights:
        clip = float(weights.get("obs_clip", 10.0))
        x = np.clip((x - weights["obs_mean"]) / weights["obs_std"], -clip, clip).astype(np.float32)

    num_layers = int(weights["num_layers"])
    for idx in range(num_layers):
        x = x @ weights[f"W{idx}"].T + weights[f"b{idx}"]
        if idx < num_layers - 1:
            x = np.tanh(x)
    return x
