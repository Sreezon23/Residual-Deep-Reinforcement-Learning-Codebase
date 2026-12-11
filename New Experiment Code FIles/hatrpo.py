"""HATRPO: Heterogeneous Agent Trust Region Policy Optimization for Multi-UAV Swarms."""

import os
import time
import argparse
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal
import gymnasium as gym

from drone_fire_env import DynamicFireEnv
from maddpg import make_drone_env


# Stochastic Gaussian Policy Actor
class GaussianPolicyActor(nn.Module):
    """Decentralized Gaussian policy actor: pi_i(a_i | o_i)."""

    def __init__(self, obs_dim: int = 14, act_dim: int = 3, hidden_dims: List[int] = [256, 256]):
        super().__init__()
        layers = []
        in_d = obs_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(nn.Tanh())
            in_d = h
        layers.append(nn.Linear(in_d, act_dim))
        self.mean_net = nn.Sequential(*layers)
        self.log_std = nn.Parameter(torch.zeros(act_dim) - 0.5)

    def forward(self, obs: torch.Tensor) -> Normal:
        """Return normal distribution given local observation."""
        mean = self.mean_net(obs)
        std = torch.exp(self.log_std.clamp(-20, 2))
        return Normal(mean, std)

    def get_actions(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample actions and compute log probabilities."""
        dist = self.forward(obs)
        if deterministic:
            action = dist.mean
        else:
            action = dist.sample()
        action_bounded = torch.clamp(action, -1.0, 1.0)
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        return action_bounded, log_prob

    def evaluate_log_prob(self, obs: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute log prob and entropy for given actions."""
        dist = self.forward(obs)
        log_prob = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return log_prob, entropy


# Centralized State Value Critic
class CentralizedValueCritic(nn.Module):
    """Centralized state-value function V(s) -> R."""

    def __init__(self, state_dim: int = 131, hidden_dims: List[int] = [512, 512, 512]):
        super().__init__()
        layers = []
        in_d = state_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_d, h))
            layers.append(nn.Tanh())
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


# HATRPO Rollout Buffer
class HATRPORolloutBuffer:
    """Buffer collecting trajectories for HATRPO updates."""

    def __init__(self, buffer_size: int, state_dim: int, obs_dim: int, act_dim: int, max_drones: int, device: torch.device):
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.max_drones = max_drones
        self.device = device
        self.reset()

    def reset(self):
        self.states = np.zeros((self.buffer_size, self.state_dim), dtype=np.float32)
        self.obs = np.zeros((self.buffer_size, self.max_drones, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.buffer_size, self.max_drones, self.act_dim), dtype=np.float32)
        self.log_probs = np.zeros((self.buffer_size, self.max_drones, 1), dtype=np.float32)
        self.rewards = np.zeros((self.buffer_size, 1), dtype=np.float32)
        self.dones = np.zeros((self.buffer_size, 1), dtype=np.float32)
        self.values = np.zeros((self.buffer_size, 1), dtype=np.float32)
        self.masks = np.zeros((self.buffer_size, self.max_drones), dtype=np.float32)
        self.ptr = 0

    def add(self, state, obs, actions, log_probs, reward, done, value, mask):
        self.states[self.ptr] = state
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = actions
        self.log_probs[self.ptr] = log_probs
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = float(done)
        self.values[self.ptr] = value
        self.masks[self.ptr] = mask
        self.ptr += 1

    def compute_returns_and_advantages(self, last_value: float, gamma: float = 0.99, gae_lambda: float = 0.95):
        advantages = np.zeros_like(self.rewards)
        last_gae = 0.0
        for t in reversed(range(self.ptr)):
            next_val = last_value if t == self.ptr - 1 else self.values[t + 1]
            non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_val * non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + self.values
        return (
            torch.as_tensor(self.states[:self.ptr], device=self.device),
            torch.as_tensor(self.obs[:self.ptr], device=self.device),
            torch.as_tensor(self.actions[:self.ptr], device=self.device),
            torch.as_tensor(self.log_probs[:self.ptr], device=self.device),
            torch.as_tensor(returns[:self.ptr], device=self.device),
            torch.as_tensor(advantages[:self.ptr], device=self.device),
            torch.as_tensor(self.masks[:self.ptr], device=self.device),
        )


# HATRPO Agent
class HATRPO:
    """Heterogeneous Agent TRPO with sequential factorized policy updates."""

    def __init__(
        self,
        max_drones: int = 10,
        per_agent_obs_dim: int = 14,
        per_agent_act_dim: int = 3,
        state_dim: int = 131,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        max_kl: float = 0.01,
        damping: float = 0.1,
        critic_lr: float = 1e-3,
        critic_epochs: int = 10,
        buffer_size: int = 2048,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.max_drones = max_drones
        self.per_agent_obs_dim = per_agent_obs_dim
        self.per_agent_act_dim = per_agent_act_dim
        self.state_dim = state_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.max_kl = max_kl
        self.damping = damping
        self.critic_epochs = critic_epochs
        self.buffer_size = buffer_size

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.actor = GaussianPolicyActor(per_agent_obs_dim, per_agent_act_dim).to(self.device)
        self.critic = CentralizedValueCritic(state_dim).to(self.device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.buffer = HATRPORolloutBuffer(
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

    def select_actions(self, local_obs: np.ndarray, num_active_drones: int, deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Select actions and return action log probabilities."""
        obs_tensor = torch.as_tensor(local_obs, dtype=torch.float32, device=self.device)
        self.actor.eval()
        with torch.no_grad():
            actions, log_probs = self.actor.get_actions(obs_tensor, deterministic=deterministic)
            actions_np = actions.cpu().numpy()
            log_probs_np = log_probs.cpu().numpy()
        self.actor.train()

        actions_np[num_active_drones:] = 0.0
        return actions_np, log_probs_np

    def get_value(self, state: np.ndarray) -> float:
        """Predict scalar value for state."""
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.critic.eval()
        with torch.no_grad():
            val = self.critic(state_tensor).item()
        self.critic.train()
        return val

    # Conjugate Gradient & Hessian-Vector Products
    def _flat_params(self, model: nn.Module) -> torch.Tensor:
        return torch.cat([p.data.view(-1) for p in model.parameters()])

    def _set_params(self, model: nn.Module, flat_params: torch.Tensor):
        prev_ind = 0
        for p in model.parameters():
            flat_size = int(np.prod(list(p.size())))
            p.data.copy_(flat_params[prev_ind:prev_ind + flat_size].view(p.size()))
            prev_ind += flat_size

    def _flat_grad(self, y: torch.Tensor, model: nn.Module, retain_graph: bool = False) -> torch.Tensor:
        grads = torch.autograd.grad(y, model.parameters(), retain_graph=retain_graph, create_graph=False)
        return torch.cat([g.contiguous().view(-1) for g in grads])

    def _hessian_vector_product(self, kl: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        grads = torch.autograd.grad(kl, self.actor.parameters(), create_graph=True, retain_graph=True)
        flat_grad_kl = torch.cat([g.view(-1) for g in grads])
        kl_v = (flat_grad_kl * vector).sum()
        grads_hvp = torch.autograd.grad(kl_v, self.actor.parameters(), retain_graph=True)
        flat_hvp = torch.cat([g.contiguous().view(-1) for g in grads_hvp])
        return flat_hvp + self.damping * vector

    def _conjugate_gradient(self, kl: torch.Tensor, b: torch.Tensor, nsteps: int = 10, residual_tol: float = 1e-10) -> torch.Tensor:
        x = torch.zeros_like(b)
        r = b.clone()
        p = r.clone()
        rdotr = torch.dot(r, r)
        for _ in range(nsteps):
            Avp = self._hessian_vector_product(kl, p)
            alpha = rdotr / (torch.dot(p, Avp) + 1e-8)
            x += alpha * p
            r -= alpha * Avp
            new_rdotr = torch.dot(r, r)
            if new_rdotr < residual_tol:
                break
            p = r + (new_rdotr / rdotr) * p
            rdotr = new_rdotr
        return x

    def update(self, last_val: float) -> Dict[str, float]:
        """Perform HATRPO policy trust region step and critic update."""
        (states, obs, actions, old_log_probs, returns, advantages, masks) = (
            self.buffer.compute_returns_and_advantages(last_val, self.gamma, self.gae_lambda)
        )
        self.buffer.reset()

        adv_mean = advantages.mean()
        adv_std = advantages.std() + 1e-8
        norm_adv = (advantages - adv_mean) / adv_std

        B, M, act_d = actions.shape
        obs_d = self.per_agent_obs_dim

        flat_obs = obs.reshape(B * M, obs_d)
        flat_act = actions.reshape(B * M, act_d)
        flat_old_log_p = old_log_probs.reshape(B * M, 1)
        flat_adv = norm_adv.repeat_interleave(M, dim=0).reshape(B * M, 1)
        flat_mask = masks.reshape(B * M, 1)

        # 1. Update Centralized Critic
        for _ in range(self.critic_epochs):
            v_pred = self.critic(states)
            critic_loss = F.mse_loss(v_pred, returns)
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.critic_optimizer.step()

        # 2. Compute Policy Gradient & Surrogate Objective
        log_prob, entropy = self.actor.evaluate_log_prob(flat_obs, flat_act)
        ratio = torch.exp(log_prob - flat_old_log_p)
        surr_loss = (ratio * flat_adv * flat_mask).sum() / (flat_mask.sum() + 1e-8)

        with torch.no_grad():
            old_dist = self.actor(flat_obs)
            old_mean = old_dist.mean
            old_std = old_dist.scale
        curr_dist = self.actor(flat_obs)
        kl = torch.distributions.kl.kl_divergence(
            Normal(old_mean, old_std), curr_dist
        ).sum(dim=-1, keepdim=True)
        kl = (kl * flat_mask).sum() / (flat_mask.sum() + 1e-8)

        loss_grad = self._flat_grad(surr_loss, self.actor, retain_graph=True)
        step_dir = self._conjugate_gradient(kl, loss_grad)

        shs = 0.5 * torch.dot(step_dir, self._hessian_vector_product(kl, step_dir))
        lm = torch.sqrt(shs / self.max_kl + 1e-8)
        full_step = step_dir / lm

        # 3. Backtracking Line Search
        old_params = self._flat_params(self.actor)
        success = False
        step_frac = 1.0

        for _ in range(10):
            new_params = old_params + step_frac * full_step
            self._set_params(self.actor, new_params)

            with torch.no_grad():
                new_log_prob, _ = self.actor.evaluate_log_prob(flat_obs, flat_act)
                new_ratio = torch.exp(new_log_prob - flat_old_log_p)
                new_surr = (new_ratio * flat_adv * flat_mask).sum() / (flat_mask.sum() + 1e-8)

                new_dist = self.actor(flat_obs)
                new_kl = torch.distributions.kl.kl_divergence(
                    Normal(old_mean, old_std), new_dist
                ).sum(dim=-1, keepdim=True)
                new_kl = (new_kl * flat_mask).sum() / (flat_mask.sum() + 1e-8)

            if new_kl <= self.max_kl * 1.5 and new_surr >= surr_loss:
                success = True
                break
            step_frac *= 0.5

        if not success:
            self._set_params(self.actor, old_params)

        return {
            "critic_loss": critic_loss.item(),
            "surr_gain": (new_surr - surr_loss).item() if success else 0.0,
            "kl": new_kl.item() if success else 0.0,
            "line_search_success": float(success),
        }

    def save(self, filepath: str):
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }, filepath)
        print(f"[HATRPO] Saved checkpoint to {filepath}")

    def load(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        if "critic_optimizer" in checkpoint:
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        print(f"[HATRPO] Loaded checkpoint from {filepath}")


# Training Runner
def train_hatrpo(
    stage: int = 12,
    total_timesteps: int = 200000,
    save_path: str = "models/hatrpo_drone_stage12.pt",
    seed: int = 42,
    apf_enabled: bool = True,
    agent: Optional[HATRPO] = None,
):
    """Train HATRPO agent on DynamicFireEnv."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = make_drone_env(stage=stage, seed=seed, apf_enabled=apf_enabled)
    if agent is None:
        agent = HATRPO(max_drones=env.max_drones)

    print(f"[HATRPO] Starting training for {total_timesteps} steps on {agent.device} (Stage {stage})...")
    obs, info = env.reset(seed=seed)
    local_obs = agent.extract_per_agent_obs(obs)
    num_active = env.num_drones

    episode_reward = 0.0
    episode_len = 0
    episodes = 0
    start_time = time.time()
    step = 0

    while step < total_timesteps:
        steps_to_collect = min(agent.buffer_size, total_timesteps - step)
        for _ in range(steps_to_collect):
            step += 1
            mask = np.zeros(env.max_drones, dtype=np.float32)
            mask[:num_active] = 1.0

            actions, log_probs = agent.select_actions(local_obs, num_active, deterministic=False)
            val = agent.get_value(obs)

            flat_action = actions.flatten()
            next_obs, reward, terminated, truncated, info = env.step(flat_action)
            done = terminated or truncated

            agent.buffer.add(obs, local_obs, actions, log_probs, reward, done, val, mask)

            obs = next_obs
            local_obs = agent.extract_per_agent_obs(next_obs)
            episode_reward += reward
            episode_len += 1

            if done:
                episodes += 1
                if episodes % 10 == 0:
                    fps = int(step / (time.time() - start_time + 1e-6))
                    print(f"[HATRPO] Step {step}/{total_timesteps} | Ep {episodes} | EpReward: {episode_reward:.2f} | EpLen: {episode_len} | Quorum: {info.get('quorum_success', False)} | Collision: {info.get('collision', False)} | FPS: {fps}")
                obs, info = env.reset()
                local_obs = agent.extract_per_agent_obs(obs)
                num_active = env.num_drones
                episode_reward = 0.0
                episode_len = 0

        last_val = agent.get_value(obs)
        agent.update(last_val)

    agent.save(save_path)
    env.close()
    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HATRPO Multi-Agent RL for Drone Swarm")
    parser.add_argument("--timesteps", type=int, default=50000, help="Total training timesteps")
    parser.add_argument("--stage", type=int, default=12, help="Curriculum stage (1-12)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save-path", type=str, default="models/hatrpo_stage12.pt", help="Path to save weights")
    args = parser.parse_args()

    train_hatrpo(
        stage=args.stage,
        total_timesteps=args.timesteps,
        save_path=args.save_path,
        seed=args.seed,
    )
