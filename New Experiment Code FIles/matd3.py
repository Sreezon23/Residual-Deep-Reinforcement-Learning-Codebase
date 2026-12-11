"""MATD3: Multi-Agent Twin Delayed Deep Deterministic Policy Gradient."""

import os
import time
import argparse
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import gymnasium as gym

from drone_fire_env import DynamicFireEnv
from maddpg import MultiAgentReplayBuffer, DeterministicActor, make_drone_env


# Twin Centralized Critic Architecture
class TwinCentralizedCritic(nn.Module):
    """Twin Centralized Critic evaluating joint action values Q1(s, a) and Q2(s, a)."""

    def __init__(self, state_dim: int = 131, joint_act_dim: int = 30, hidden_dims: List[int] = [512, 512, 512]):
        super().__init__()
        in_d = state_dim + joint_act_dim

        q1_layers = []
        d = in_d
        for h in hidden_dims:
            q1_layers.append(nn.Linear(d, h))
            q1_layers.append(nn.ReLU())
            d = h
        q1_layers.append(nn.Linear(d, 1))
        self.q1_net = nn.Sequential(*q1_layers)

        q2_layers = []
        d = in_d
        for h in hidden_dims:
            q2_layers.append(nn.Linear(d, h))
            q2_layers.append(nn.ReLU())
            d = h
        q2_layers.append(nn.Linear(d, 1))
        self.q2_net = nn.Sequential(*q2_layers)

    def forward(self, state: torch.Tensor, joint_actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns both Q1 and Q2 estimates."""
        x = torch.cat([state, joint_actions], dim=-1)
        return self.q1_net(x), self.q2_net(x)

    def q1_forward(self, state: torch.Tensor, joint_actions: torch.Tensor) -> torch.Tensor:
        """Returns only Q1 value (used for policy gradient update)."""
        x = torch.cat([state, joint_actions], dim=-1)
        return self.q1_net(x)


# MATD3 Agent
class MATD3:
    """MATD3 with Twin Centralized Critics, Target Policy Smoothing, and Delayed Updates."""

    def __init__(
        self,
        max_drones: int = 10,
        per_agent_obs_dim: int = 14,
        per_agent_act_dim: int = 3,
        state_dim: int = 131,
        gamma: float = 0.99,
        tau: float = 0.005,
        lr_actor: float = 3e-4,
        lr_critic: float = 1e-3,
        exploration_noise: float = 0.1,
        target_noise: float = 0.2,
        noise_clip: float = 0.5,
        policy_delay: int = 2,
        buffer_size: int = 1000000,
        batch_size: int = 256,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.max_drones = max_drones
        self.per_agent_obs_dim = per_agent_obs_dim
        self.per_agent_act_dim = per_agent_act_dim
        self.joint_act_dim = max_drones * per_agent_act_dim
        self.state_dim = state_dim
        self.gamma = gamma
        self.tau = tau
        self.exploration_noise = exploration_noise
        self.target_noise = target_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.batch_size = batch_size
        self.total_updates = 0

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Networks
        self.actor = DeterministicActor(per_agent_obs_dim, per_agent_act_dim).to(self.device)
        self.actor_target = DeterministicActor(per_agent_obs_dim, per_agent_act_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = TwinCentralizedCritic(state_dim, self.joint_act_dim).to(self.device)
        self.critic_target = TwinCentralizedCritic(state_dim, self.joint_act_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        # Replay Buffer
        self.buffer = MultiAgentReplayBuffer(
            buffer_size, state_dim, per_agent_obs_dim, per_agent_act_dim, max_drones, self.device
        )

    def extract_per_agent_obs(self, obs: np.ndarray) -> np.ndarray:
        """Extract per-agent local observations (M, 14) from full state (131,)."""
        M = self.max_drones
        if obs.ndim == 1:
            positions  = obs[0      : M*3].reshape(M, 3)
            velocities = obs[M*3    : M*6].reshape(M, 3)
            rel_fire   = obs[M*6    : M*9].reshape(M, 3)
            fire_size  = np.repeat(obs[M*9 : M*9+1], M).reshape(M, 1)
            obs_vecs   = obs[M*9+1  : M*12+1].reshape(M, 3)
            obs_dists  = obs[M*12+1 : M*13+1].reshape(M, 1)
            return np.concatenate([positions, velocities, rel_fire, fire_size, obs_vecs, obs_dists], axis=1)
        else:
            batch = obs.shape[0]
            positions  = obs[:, 0      : M*3].reshape(batch, M, 3)
            velocities = obs[:, M*3    : M*6].reshape(batch, M, 3)
            rel_fire   = obs[:, M*6    : M*9].reshape(batch, M, 3)
            fire_size  = np.repeat(obs[:, M*9 : M*9+1], M, axis=1).reshape(batch, M, 1)
            obs_vecs   = obs[:, M*9+1  : M*12+1].reshape(batch, M, 3)
            obs_dists  = obs[:, M*12+1 : M*13+1].reshape(batch, M, 1)
            return np.concatenate([positions, velocities, rel_fire, fire_size, obs_vecs, obs_dists], axis=2)

    def select_actions(self, local_obs: np.ndarray, num_active_drones: int, deterministic: bool = False) -> np.ndarray:
        """Select actions with optional Gaussian exploration noise."""
        obs_tensor = torch.as_tensor(local_obs, dtype=torch.float32, device=self.device)
        self.actor.eval()
        with torch.no_grad():
            actions = self.actor(obs_tensor).cpu().numpy()
        self.actor.train()

        if not deterministic:
            noise = np.random.normal(0, self.exploration_noise, size=actions.shape)
            actions = np.clip(actions + noise, -1.0, 1.0)

        actions[num_active_drones:] = 0.0
        return actions

    def update(self) -> Dict[str, float]:
        """Perform one training step with Twin Critics and Delayed Actor Update."""
        if len(self.buffer) < self.batch_size:
            return {}

        self.total_updates += 1
        batch = self.buffer.sample(self.batch_size)
        states = batch["states"]
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_states = batch["next_states"]
        next_obs = batch["next_obs"]
        dones = batch["dones"]
        masks = batch["masks"]

        B, M, act_d = actions.shape
        flat_actions = actions.reshape(B, M * act_d)

        # 1. Update Twin Critics
        with torch.no_grad():
            flat_next_obs = next_obs.reshape(B * M, self.per_agent_obs_dim)
            raw_target_act = self.actor_target(flat_next_obs)
            target_noise = (torch.randn_like(raw_target_act) * self.target_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            smoothed_target_act = (raw_target_act + target_noise).clamp(-1.0, 1.0)
            next_actions = smoothed_target_act.reshape(B, M, act_d) * masks.unsqueeze(-1)
            flat_next_joint_actions = next_actions.reshape(B, M * act_d)

            target_q1, target_q2 = self.critic_target(next_states, flat_next_joint_actions)
            target_q = torch.min(target_q1, target_q2)
            y = rewards + (1.0 - dones) * self.gamma * target_q

        current_q1, current_q2 = self.critic(states, flat_actions)
        critic_loss = F.mse_loss(current_q1, y) + F.mse_loss(current_q2, y)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        metrics = {
            "critic_loss": critic_loss.item(),
            "q1_mean": current_q1.mean().item(),
            "q2_mean": current_q2.mean().item(),
        }

        # 2. Delayed Policy & Target Updates
        if self.total_updates % self.policy_delay == 0:
            flat_obs = obs.reshape(B * M, self.per_agent_obs_dim)
            pred_actions = self.actor(flat_obs).reshape(B, M, act_d) * masks.unsqueeze(-1)
            flat_pred_joint_actions = pred_actions.reshape(B, M * act_d)

            actor_loss = -self.critic.q1_forward(states, flat_pred_joint_actions).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()

            for p, p_targ in zip(self.actor.parameters(), self.actor_target.parameters()):
                p_targ.data.copy_(self.tau * p.data + (1.0 - self.tau) * p_targ.data)
            for p, p_targ in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_targ.data.copy_(self.tau * p.data + (1.0 - self.tau) * p_targ.data)

            metrics["actor_loss"] = actor_loss.item()

        return metrics

    def save(self, filepath: str):
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }, filepath)
        print(f"[MATD3] Saved checkpoint to {filepath}")

    def load(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.actor_target.load_state_dict(checkpoint["actor_target"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.critic_target.load_state_dict(checkpoint["critic_target"])
        if "actor_optimizer" in checkpoint:
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        if "critic_optimizer" in checkpoint:
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        print(f"[MATD3] Loaded checkpoint from {filepath}")


# Training Runner
def train_matd3(
    stage: int = 12,
    total_timesteps: int = 200000,
    warmup_steps: int = 5000,
    save_path: str = "models/matd3_drone_stage12.pt",
    seed: int = 42,
    apf_enabled: bool = True,
    agent: Optional[MATD3] = None,
):
    """Train MATD3 agent on DynamicFireEnv."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = make_drone_env(stage=stage, seed=seed, apf_enabled=apf_enabled)
    if agent is None:
        agent = MATD3(max_drones=env.max_drones)
        warmup_steps = min(warmup_steps, max(10, total_timesteps // 5))
    else:
        warmup_steps = min(1000, max(10, total_timesteps // 20))

    print(f"[MATD3] Starting training for {total_timesteps} steps on {agent.device} (Stage {stage})...")
    obs, info = env.reset(seed=seed)
    local_obs = agent.extract_per_agent_obs(obs)
    num_active = env.num_drones

    episode_reward = 0.0
    episode_len = 0
    episodes = 0
    start_time = time.time()

    for step in range(1, total_timesteps + 1):
        mask = np.zeros(env.max_drones, dtype=np.float32)
        mask[:num_active] = 1.0

        if step < warmup_steps:
            actions = np.random.uniform(-1.0, 1.0, size=(env.max_drones, 3))
            actions[num_active:] = 0.0
        else:
            actions = agent.select_actions(local_obs, num_active, deterministic=False)

        flat_action = actions.flatten()
        next_obs, reward, terminated, truncated, info = env.step(flat_action)
        done = terminated or truncated

        next_local_obs = agent.extract_per_agent_obs(next_obs)
        agent.buffer.add(obs, local_obs, actions, reward, next_obs, next_local_obs, done, mask)

        obs = next_obs
        local_obs = next_local_obs
        episode_reward += reward
        episode_len += 1

        if step >= warmup_steps:
            agent.update()

        if done:
            episodes += 1
            if episodes % 10 == 0:
                fps = int(step / (time.time() - start_time + 1e-6))
                print(f"[MATD3] Step {step}/{total_timesteps} | Ep {episodes} | EpReward: {episode_reward:.2f} | EpLen: {episode_len} | Quorum: {info.get('quorum_success', False)} | Collision: {info.get('collision', False)} | FPS: {fps}")
            obs, info = env.reset()
            local_obs = agent.extract_per_agent_obs(obs)
            num_active = env.num_drones
            episode_reward = 0.0
            episode_len = 0

    agent.save(save_path)
    env.close()
    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MATD3 Multi-Agent RL for Drone Swarm")
    parser.add_argument("--timesteps", type=int, default=50000, help="Total training timesteps")
    parser.add_argument("--stage", type=int, default=12, help="Curriculum stage (1-12)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save-path", type=str, default="models/matd3_stage12.pt", help="Path to save weights")
    args = parser.parse_args()

    train_matd3(
        stage=args.stage,
        total_timesteps=args.timesteps,
        save_path=args.save_path,
        seed=args.seed,
    )
