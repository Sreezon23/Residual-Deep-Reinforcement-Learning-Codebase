"""QMIX / FacMAC: Monotonic Value Function Factorization for Continuous Multi-Agent Control."""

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


# Individual Agent Utility Critic Network
class AgentUtilityCritic(nn.Module):
    """Local state-action utility network: Q_i(o_i, a_i) -> scalar."""

    def __init__(self, obs_dim: int = 14, act_dim: int = 3, hidden_dims: List[int] = [256, 256]):
        super().__init__()
        layers = []
        in_d = obs_dim + act_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(nn.ReLU())
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Forward pass: (batch, obs_dim), (batch, act_dim) -> (batch, 1)."""
        x = torch.cat([obs, actions], dim=-1)
        return self.net(x)


# QMIX Mixing Network with Monotonic Hypernetworks
class QMixer(nn.Module):
    """Monotonic Mixing Network taking individual Q-values and global state."""

    def __init__(self, n_agents: int = 10, state_dim: int = 131, embed_dim: int = 64):
        super().__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.embed_dim = embed_dim

        # Hypernetwork for W1: (state_dim) -> (n_agents * embed_dim)
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, n_agents * embed_dim)
        )

        # Hypernetwork for b1: (state_dim) -> (embed_dim)
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)

        # Hypernetwork for W2: (state_dim) -> (embed_dim * 1)
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim * 1)
        )

        # Hypernetwork for b2 / V(s): (state_dim) -> (1)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1)
        )

    def forward(self, agent_qs: torch.Tensor, states: torch.Tensor, masks: Optional[torch.Tensor] = None) -> torch.Tensor:
        """agent_qs: (batch, n_agents) individual utility values."""
        batch_size = agent_qs.shape[0]

        if masks is not None:
            agent_qs = agent_qs * masks
        agent_qs = agent_qs.view(batch_size, 1, self.n_agents)

        # Layer 1: W1 must be non-negative
        w1 = torch.abs(self.hyper_w1(states))
        w1 = w1.view(batch_size, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(states).view(batch_size, 1, self.embed_dim)

        hidden = F.elu(torch.bmm(agent_qs, w1) + b1)

        # Layer 2: W2 must be non-negative
        w2 = torch.abs(self.hyper_w2(states))
        w2 = w2.view(batch_size, self.embed_dim, 1)
        b2 = self.hyper_b2(states).view(batch_size, 1, 1)

        # Total Q
        q_tot = torch.bmm(hidden, w2) + b2
        return q_tot.view(batch_size, 1)


# Continuous QMIX Agent
class ContinuousQMIX:
    """Continuous QMIX / FacMAC algorithm for multi-agent swarm control."""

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
        self.state_dim = state_dim
        self.gamma = gamma
        self.tau = tau
        self.exploration_noise = exploration_noise
        self.batch_size = batch_size

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Decentralized Actor
        self.actor = DeterministicActor(per_agent_obs_dim, per_agent_act_dim).to(self.device)
        self.actor_target = DeterministicActor(per_agent_obs_dim, per_agent_act_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        # Local Utility Critic
        self.critic = AgentUtilityCritic(per_agent_obs_dim, per_agent_act_dim).to(self.device)
        self.critic_target = AgentUtilityCritic(per_agent_obs_dim, per_agent_act_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Monotonic Mixing Network
        self.mixer = QMixer(max_drones, state_dim).to(self.device)
        self.mixer_target = QMixer(max_drones, state_dim).to(self.device)
        self.mixer_target.load_state_dict(self.mixer.state_dict())

        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        critic_params = list(self.critic.parameters()) + list(self.mixer.parameters())
        self.critic_optimizer = optim.Adam(critic_params, lr=lr_critic)

        # Buffer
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

    def update(self) -> Dict[str, float]:
        """Perform QMIX critic and continuous policy gradient update step."""
        if len(self.buffer) < self.batch_size:
            return {}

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
        obs_d = self.per_agent_obs_dim

        # 1. Update Mixer & Local Utility Critics
        with torch.no_grad():
            flat_next_obs = next_obs.reshape(B * M, obs_d)
            flat_next_act = self.actor_target(flat_next_obs)
            flat_target_qs = self.critic_target(flat_next_obs, flat_next_act)
            target_agent_qs = flat_target_qs.reshape(B, M)
            target_q_tot = self.mixer_target(target_agent_qs, next_states, masks)
            y = rewards + (1.0 - dones) * self.gamma * target_q_tot

        flat_curr_obs = obs.reshape(B * M, obs_d)
        flat_curr_act = actions.reshape(B * M, act_d)
        flat_qs = self.critic(flat_curr_obs, flat_curr_act)
        agent_qs = flat_qs.reshape(B, M)
        current_q_tot = self.mixer(agent_qs, states, masks)

        critic_loss = F.mse_loss(current_q_tot, y)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(list(self.critic.parameters()) + list(self.mixer.parameters()), 1.0)
        self.critic_optimizer.step()

        # 2. Continuous Policy Gradient Update
        pred_actions = self.actor(flat_curr_obs)
        pred_qs = self.critic(flat_curr_obs, pred_actions).reshape(B, M)
        pred_q_tot = self.mixer(pred_qs, states, masks)

        actor_loss = -pred_q_tot.mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()

        # 3. Polyak Target Network Soft Update
        for p, p_targ in zip(self.actor.parameters(), self.actor_target.parameters()):
            p_targ.data.copy_(self.tau * p.data + (1.0 - self.tau) * p_targ.data)
        for p, p_targ in zip(self.critic.parameters(), self.critic_target.parameters()):
            p_targ.data.copy_(self.tau * p.data + (1.0 - self.tau) * p_targ.data)
        for p, p_targ in zip(self.mixer.parameters(), self.mixer_target.parameters()):
            p_targ.data.copy_(self.tau * p.data + (1.0 - self.tau) * p_targ.data)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "q_tot_mean": current_q_tot.mean().item(),
        }

    def save(self, filepath: str):
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "mixer": self.mixer.state_dict(),
            "mixer_target": self.mixer_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }, filepath)
        print(f"[QMIX] Saved checkpoint to {filepath}")

    def load(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.actor_target.load_state_dict(checkpoint["actor_target"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.critic_target.load_state_dict(checkpoint["critic_target"])
        self.mixer.load_state_dict(checkpoint["mixer"])
        self.mixer_target.load_state_dict(checkpoint["mixer_target"])
        if "actor_optimizer" in checkpoint:
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        if "critic_optimizer" in checkpoint:
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        print(f"[QMIX] Loaded checkpoint from {filepath}")


# Training Runner
def train_qmix(
    stage: int = 12,
    total_timesteps: int = 200000,
    warmup_steps: int = 5000,
    save_path: str = "models/qmix_drone_stage12.pt",
    seed: int = 42,
    apf_enabled: bool = True,
    agent: Optional[ContinuousQMIX] = None,
):
    """Train Continuous QMIX agent on DynamicFireEnv."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = make_drone_env(stage=stage, seed=seed, apf_enabled=apf_enabled)
    if agent is None:
        agent = ContinuousQMIX(max_drones=env.max_drones)
        warmup_steps = min(warmup_steps, max(10, total_timesteps // 5))
    else:
        warmup_steps = min(1000, max(10, total_timesteps // 20))

    print(f"[QMIX] Starting training for {total_timesteps} steps on {agent.device} (Stage {stage})...")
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
                print(f"[QMIX] Step {step}/{total_timesteps} | Ep {episodes} | EpReward: {episode_reward:.2f} | EpLen: {episode_len} | Quorum: {info.get('quorum_success', False)} | Collision: {info.get('collision', False)} | FPS: {fps}")
            obs, info = env.reset()
            local_obs = agent.extract_per_agent_obs(obs)
            num_active = env.num_drones
            episode_reward = 0.0
            episode_len = 0

    agent.save(save_path)
    env.close()
    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QMIX Multi-Agent RL for Drone Swarm")
    parser.add_argument("--timesteps", type=int, default=50000, help="Total training timesteps")
    parser.add_argument("--stage", type=int, default=12, help="Curriculum stage (1-12)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save-path", type=str, default="models/qmix_stage12.pt", help="Path to save weights")
    args = parser.parse_args()

    train_qmix(
        stage=args.stage,
        total_timesteps=args.timesteps,
        save_path=args.save_path,
        seed=args.seed,
    )
