"""MAPPO and IPPO Policy Classes for SB3 PPO."""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Type, Union
from gymnasium import spaces
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.type_aliases import Schedule


def _build_mlp(input_dim: int, hidden_dims: List[int], output_dim: int,
               activation: Type[nn.Module] = nn.ReLU) -> nn.Sequential:
    """Build a simple MLP with ReLU activations."""
    layers: List[nn.Module] = []
    in_d = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(in_d, h))
        layers.append(activation())
        in_d = h
    layers.append(nn.Linear(in_d, output_dim))
    return nn.Sequential(*layers)


class _SharedActor(nn.Module):
    """Shared actor network: per-agent local obs -> per-agent action mean."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: List[int]):
        super().__init__()
        self.net = _build_mlp(obs_dim, hidden, act_dim)

    def forward(self, agent_obs: torch.Tensor) -> torch.Tensor:
        """agent_obs: (batch, obs_dim) -> (batch, act_dim) action means."""
        return self.net(agent_obs)


class _CentralizedCritic(nn.Module):
    """MAPPO critic: full global obs -> scalar value."""

    def __init__(self, global_obs_dim: int, hidden: List[int]):
        super().__init__()
        self.net = _build_mlp(global_obs_dim, hidden, 1)

    def forward(self, global_obs: torch.Tensor) -> torch.Tensor:
        """global_obs: (batch, global_obs_dim) -> (batch, 1)."""
        return self.net(global_obs)


class _LocalCritic(nn.Module):
    """IPPO critic: per-agent local obs -> per-agent scalar value."""

    def __init__(self, obs_dim: int, hidden: List[int]):
        super().__init__()
        self.net = _build_mlp(obs_dim, hidden, 1)

    def forward(self, agent_obs: torch.Tensor) -> torch.Tensor:
        """agent_obs: (batch, obs_dim) -> (batch, 1)."""
        return self.net(agent_obs)


class MultiAgentPolicy(ActorCriticPolicy):
    """Base multi-agent policy with parameter-shared actor."""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        max_drones: int = 10,
        actor_hidden: List[int] = None,
        critic_hidden: List[int] = None,
        centralized_critic: bool = True,
        log_std_init: float = -1.0,
        ortho_init: bool = True,
        **kwargs,
    ):
        self.max_drones = max_drones
        self.per_agent_obs_dim = 14   # 3+3+3+1+3+1
        self.per_agent_act_dim = 3
        self._actor_hidden = actor_hidden or [256, 256]
        self._critic_hidden = critic_hidden or [512, 512, 512]
        self._centralized_critic = centralized_critic
        self._log_std_init = log_std_init

        # Prevent SB3 from building its default MLP extractor and nets by
        kwargs.pop("net_arch", None)
        kwargs.pop("activation_fn", None)
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            ortho_init=ortho_init,
            **kwargs,
        )

    # Observation decomposition
    def _extract_per_agent_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """Extract local observations for all max_drones agents."""
        M = self.max_drones
        batch = obs.shape[0]

        # Observation layout in drone_fire_env._get_obs():

        positions  = obs[:, 0      : M*3].reshape(batch, M, 3)
        velocities = obs[:, M*3    : M*6].reshape(batch, M, 3)
        rel_fire   = obs[:, M*6    : M*9].reshape(batch, M, 3)
        fire_size  = obs[:, M*9    : M*9+1].unsqueeze(1).expand(batch, M, 1)  # broadcast
        obs_vecs   = obs[:, M*9+1  : M*12+1].reshape(batch, M, 3)
        obs_dists  = obs[:, M*12+1 : M*13+1].reshape(batch, M, 1)

        # Per-agent: (batch, M, 14)
        return torch.cat([positions, velocities, rel_fire, fire_size,
                          obs_vecs, obs_dists], dim=2)

    # Network construction
    def _build(self, lr_schedule: Schedule) -> None:
        """Build custom actor/critic networks instead of SB3 defaults."""
        M = self.max_drones
        joint_act_dim = M * self.per_agent_act_dim  # 30

        # --- Shared actor: local obs (14) -> action mean (3) ---
        self.shared_actor = _SharedActor(
            self.per_agent_obs_dim, self.per_agent_act_dim, self._actor_hidden
        )

        # --- Learnable log_std (one per action dim, shared across agents) ---
        self.log_std = nn.Parameter(
            torch.ones(self.per_agent_act_dim) * self._log_std_init
        )

        # --- Critic ---
        if self._centralized_critic:
            global_obs_dim = 13 * M + 1  # 131
            self.critic = _CentralizedCritic(global_obs_dim, self._critic_hidden)
        else:
            self.critic = _LocalCritic(self.per_agent_obs_dim, self._critic_hidden)

        # --- Action distribution (SB3 DiagGaussian over joint action space) ---
        self.action_dist = DiagGaussianDistribution(joint_act_dim)

        # --- Optimizer ---
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    # Forward methods
    def _get_action_mean_and_values(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute joint action means and state values."""
        M = self.max_drones
        batch = obs.shape[0]

        # Per-agent observations: (batch, M, 14)
        agent_obs = self._extract_per_agent_obs(obs)

        # Shared actor: process all agents in a single batched forward pass
        flat_obs = agent_obs.reshape(batch * M, self.per_agent_obs_dim)
        flat_means = self.shared_actor(flat_obs)  # (batch*M, 3)
        action_means = flat_means.reshape(batch, M * self.per_agent_act_dim)  # (batch, 30)

        # Critic
        if self._centralized_critic:
            values = self.critic(obs)  # (batch, 1) — full global obs
        else:
            # IPPO: per-agent values, averaged across agents
            flat_values = self.critic(flat_obs)  # (batch*M, 1)
            per_agent_values = flat_values.reshape(batch, M, 1)
            values = per_agent_values.mean(dim=1)  # (batch, 1)

        return action_means, values

    def forward(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Policy forward pass during rollout collection."""
        action_means, values = self._get_action_mean_and_values(obs)

        # Build joint log_std: repeat per-agent log_std for all max_drones
        joint_log_std = self.log_std.repeat(self.max_drones)  # (30,)

        # Create distribution and sample
        distribution = self.action_dist.proba_distribution(
            action_means, joint_log_std
        )
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)

        actions = actions.reshape(-1, self.max_drones * self.per_agent_act_dim)
        return actions, values, log_prob

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Evaluate actions for PPO update step."""
        action_means, values = self._get_action_mean_and_values(obs)
        joint_log_std = self.log_std.repeat(self.max_drones)

        distribution = self.action_dist.proba_distribution(
            action_means, joint_log_std
        )
        log_prob = distribution.log_prob(actions)
        entropy = distribution.entropy()

        return values, log_prob, entropy

    def predict_values(self, obs: torch.Tensor) -> torch.Tensor:
        """Predict state values for GAE computation."""
        _, values = self._get_action_mean_and_values(obs)
        return values

    def _predict(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> torch.Tensor:
        """Predict actions (used during evaluation / inference)."""
        action_means, _ = self._get_action_mean_and_values(obs)
        joint_log_std = self.log_std.repeat(self.max_drones)

        distribution = self.action_dist.proba_distribution(
            action_means, joint_log_std
        )
        return distribution.get_actions(deterministic=deterministic)

    def get_distribution(self, obs: torch.Tensor):
        """Get the current policy distribution given observations."""
        action_means, _ = self._get_action_mean_and_values(obs)
        joint_log_std = self.log_std.repeat(self.max_drones)
        return self.action_dist.proba_distribution(action_means, joint_log_std)


# Public policy classes

class MAPPOPolicy(MultiAgentPolicy):
    """Multi-Agent PPO with Centralized Critic (CTDE)."""

    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            centralized_critic=True,
            **kwargs,
        )


class IPPOPolicy(MultiAgentPolicy):
    """Independent PPO with Local Critic."""

    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            centralized_critic=False,
            critic_hidden=kwargs.pop("critic_hidden", [256, 256]),
            **kwargs,
        )
