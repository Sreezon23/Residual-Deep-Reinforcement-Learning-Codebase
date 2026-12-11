"""MADDPG: Multi-Agent Deep Deterministic Policy Gradient for Multi-UAV Continuous Control."""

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


# Stage Environment Factory
STAGE_CONFIGS = {
    1:  {"num_drones": 2, "num_obstacles": 3,  "difficulty": "easy",   "world_size": 15.0, "max_steps": 600},
    2:  {"num_drones": 2, "num_obstacles": 5,  "difficulty": "easy",   "world_size": 18.0, "max_steps": 600},
    3:  {"num_drones": 2, "num_obstacles": 8,  "difficulty": "easy",   "world_size": 22.0, "max_steps": 600},
    4:  {"num_drones": 2, "num_obstacles": 10, "difficulty": "medium", "world_size": 25.0, "max_steps": 600},
    5:  {"num_drones": 3, "num_obstacles": 12, "difficulty": "medium", "world_size": 30.0, "max_steps": 640},
    6:  {"num_drones": 4, "num_obstacles": 15, "difficulty": "medium", "world_size": 35.0, "max_steps": 680},
    7:  {"num_drones": 5, "num_obstacles": 18, "difficulty": "hard",   "world_size": 38.0, "max_steps": 700},
    8:  {"num_drones": 6, "num_obstacles": 23, "difficulty": "hard",   "world_size": 42.5, "max_steps": 720},
    9:  {"num_drones": 6, "num_obstacles": 26, "difficulty": "hard",   "world_size": 45.0, "max_steps": 740},
    10: {"num_drones": 6, "num_obstacles": 30, "difficulty": "hard",   "world_size": 47.5, "max_steps": 760},
    11: {"num_drones": 6, "num_obstacles": 35, "difficulty": "expert", "world_size": 50.0, "max_steps": 780},
    12: {"num_drones": 6, "num_obstacles": 40, "difficulty": "expert", "world_size": 52.5, "max_steps": 800},
}


def make_drone_env(stage: int = 12, seed: Optional[int] = None, apf_enabled: bool = True, continue_after_quorum: bool = False) -> DynamicFireEnv:
    """Create DynamicFireEnv configured for specific curriculum stage."""
    cfg = STAGE_CONFIGS.get(stage, STAGE_CONFIGS[12])
    return DynamicFireEnv(
        num_drones=cfg["num_drones"],
        num_obstacles=cfg["num_obstacles"],
        difficulty_level=cfg["difficulty"],
        max_steps=cfg["max_steps"],
        world_size=cfg["world_size"],
        max_drones=10,
        cluster_mode=False,
        cluster_prefer_three=True,
        apf_enabled=apf_enabled,
        k_att=1.0,
        k_rep=0.5,
        apf_d_safe=None,
        apf_include_drone_repulsion=True,
        apf_blend_weight=1.0 if apf_enabled else 0.0,
        formation_blend_weight=0.0,
        rl_action_scale=0.25 if apf_enabled else 1.0,
        eval_continue_after_quorum=continue_after_quorum,
        seed=seed,
    )


# Replay Buffer for Multi-Agent RL
class MultiAgentReplayBuffer:
    """Experience replay buffer storing joint multi-agent transitions."""

    def __init__(self, capacity: int, state_dim: int, obs_dim: int, act_dim: int, max_drones: int, device: torch.device):
        self.capacity = capacity
        self.max_drones = max_drones
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = device

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.obs = np.zeros((capacity, max_drones, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, max_drones, act_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, max_drones, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.masks = np.zeros((capacity, max_drones), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def add(self, state: np.ndarray, obs: np.ndarray, actions: np.ndarray,
            reward: float, next_state: np.ndarray, next_obs: np.ndarray,
            done: bool, mask: np.ndarray):
        """Add transition to buffer."""
        self.states[self.ptr] = state
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = actions
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = float(done)
        self.masks[self.ptr] = mask

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample random mini-batch as torch tensors."""
        indices = np.random.randint(0, self.size, size=batch_size)
        return {
            "states": torch.as_tensor(self.states[indices], device=self.device),
            "obs": torch.as_tensor(self.obs[indices], device=self.device),
            "actions": torch.as_tensor(self.actions[indices], device=self.device),
            "rewards": torch.as_tensor(self.rewards[indices], device=self.device),
            "next_states": torch.as_tensor(self.next_states[indices], device=self.device),
            "next_obs": torch.as_tensor(self.next_obs[indices], device=self.device),
            "dones": torch.as_tensor(self.dones[indices], device=self.device),
            "masks": torch.as_tensor(self.masks[indices], device=self.device),
        }

    def __len__(self) -> int:
        return self.size


# Neural Network Architectures
class DeterministicActor(nn.Module):
    """Decentralized deterministic actor network: local observation -> continuous action."""

    def __init__(self, obs_dim: int = 14, act_dim: int = 3, hidden_dims: List[int] = [256, 256]):
        super().__init__()
        layers = []
        in_d = obs_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(nn.ReLU())
            in_d = h
        layers.append(nn.Linear(in_d, act_dim))
        layers.append(nn.Tanh())  # Bound action to [-1, 1]
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass: (batch, obs_dim) -> (batch, act_dim)."""
        return self.net(obs)


class CentralizedCritic(nn.Module):
    """Centralized state-action critic: Q(s, a_1, ..., a_N) -> R."""

    def __init__(self, state_dim: int = 131, joint_act_dim: int = 30, hidden_dims: List[int] = [512, 512, 512]):
        super().__init__()
        layers = []
        in_d = state_dim + joint_act_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(nn.ReLU())
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor, joint_actions: torch.Tensor) -> torch.Tensor:
        """Forward pass: (batch, state_dim), (batch, joint_act_dim) -> (batch, 1)."""
        x = torch.cat([state, joint_actions], dim=-1)
        return self.net(x)


# MADDPG Agent
class MADDPG:
    """MADDPG implementation with CTDE, parameter-sharing actor, and centralized critic."""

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
        self.batch_size = batch_size

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Networks
        self.actor = DeterministicActor(per_agent_obs_dim, per_agent_act_dim).to(self.device)
        self.actor_target = DeterministicActor(per_agent_obs_dim, per_agent_act_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = CentralizedCritic(state_dim, self.joint_act_dim).to(self.device)
        self.critic_target = CentralizedCritic(state_dim, self.joint_act_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        # Replay Buffer
        self.buffer = MultiAgentReplayBuffer(
            buffer_size, state_dim, per_agent_obs_dim, per_agent_act_dim, max_drones, self.device
        )

    # Observation decomposition
    def extract_per_agent_obs(self, obs: np.ndarray) -> np.ndarray:
        """Extract per-agent local observations (M, 14) from full env state (131,)."""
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
        """Select actions for all drones."""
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

    # Training Update Step
    def update(self) -> Dict[str, float]:
        """Perform one gradient update step for MADDPG."""
        if len(self.buffer) < self.batch_size:
            return {}

        batch = self.buffer.sample(self.batch_size)
        states = batch["states"]           # (B, 131)
        obs = batch["obs"]                 # (B, M, 14)
        actions = batch["actions"]         # (B, M, 3)
        rewards = batch["rewards"]         # (B, 1)
        next_states = batch["next_states"] # (B, 131)
        next_obs = batch["next_obs"]       # (B, M, 14)
        dones = batch["dones"]             # (B, 1)
        masks = batch["masks"]             # (B, M)

        B, M, act_d = actions.shape
        flat_actions = actions.reshape(B, M * act_d)

        # 1. Update Centralized Critic
        with torch.no_grad():
            flat_next_obs = next_obs.reshape(B * M, self.per_agent_obs_dim)
            flat_next_actions = self.actor_target(flat_next_obs)
            next_actions = flat_next_actions.reshape(B, M, act_d) * masks.unsqueeze(-1)
            flat_next_joint_actions = next_actions.reshape(B, M * act_d)

            target_q = self.critic_target(next_states, flat_next_joint_actions)
            y = rewards + (1.0 - dones) * self.gamma * target_q

        current_q = self.critic(states, flat_actions)
        critic_loss = F.mse_loss(current_q, y)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        # 2. Update Decentralized Actor
        flat_obs = obs.reshape(B * M, self.per_agent_obs_dim)
        pred_actions = self.actor(flat_obs).reshape(B, M, act_d) * masks.unsqueeze(-1)
        flat_pred_joint_actions = pred_actions.reshape(B, M * act_d)

        actor_loss = -self.critic(states, flat_pred_joint_actions).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()

        # 3. Polyak Target Network Soft Update
        for p, p_targ in zip(self.actor.parameters(), self.actor_target.parameters()):
            p_targ.data.copy_(self.tau * p.data + (1.0 - self.tau) * p_targ.data)
        for p, p_targ in zip(self.critic.parameters(), self.critic_target.parameters()):
            p_targ.data.copy_(self.tau * p.data + (1.0 - self.tau) * p_targ.data)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "q_value_mean": current_q.mean().item(),
        }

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
        print(f"[MADDPG] Saved checkpoint to {filepath}")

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
        print(f"[MADDPG] Loaded checkpoint from {filepath}")


# Training & Evaluation Runners
def train_maddpg(
    stage: int = 12,
    total_timesteps: int = 200000,
    warmup_steps: int = 5000,
    save_path: str = "models/maddpg_drone_stage12.pt",
    seed: int = 42,
    apf_enabled: bool = True,
    agent: Optional[MADDPG] = None,
):
    """Train MADDPG agent on DynamicFireEnv."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = make_drone_env(stage=stage, seed=seed, apf_enabled=apf_enabled)
    if agent is None:
        agent = MADDPG(max_drones=env.max_drones)
        warmup_steps = min(warmup_steps, max(10, total_timesteps // 5))
    else:
        warmup_steps = min(1000, max(10, total_timesteps // 20))

    print(f"[MADDPG] Starting training for {total_timesteps} steps on {agent.device} (Stage {stage})...")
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
            metrics = agent.update()

        if done:
            episodes += 1
            if episodes % 10 == 0:
                fps = int(step / (time.time() - start_time + 1e-6))
                print(f"[MADDPG] Step {step}/{total_timesteps} | Ep {episodes} | EpReward: {episode_reward:.2f} | EpLen: {episode_len} | Quorum: {info.get('quorum_success', False)} | Collision: {info.get('collision', False)} | FPS: {fps}")
            obs, info = env.reset()
            local_obs = agent.extract_per_agent_obs(obs)
            num_active = env.num_drones
            episode_reward = 0.0
            episode_len = 0

    agent.save(save_path)
    env.close()
    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MADDPG Multi-Agent RL for Drone Swarm")
    parser.add_argument("--timesteps", type=int, default=50000, help="Total training timesteps")
    parser.add_argument("--stage", type=int, default=12, help="Curriculum stage (1-12)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save-path", type=str, default="models/maddpg_stage12.pt", help="Path to save weights")
    args = parser.parse_args()

    train_maddpg(
        stage=args.stage,
        total_timesteps=args.timesteps,
        save_path=args.save_path,
        seed=args.seed,
    )
