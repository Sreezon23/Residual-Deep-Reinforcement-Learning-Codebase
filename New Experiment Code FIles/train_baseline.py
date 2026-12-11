"""Unified multi-seed training script for all algorithms."""

import os
import sys
import time
import argparse
import torch
import numpy as np
import pandas as pd
from datetime import datetime
from stable_baselines3 import SAC, PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, BaseCallback
from drone_fire_env import DynamicFireEnv
from mappo_policy import MAPPOPolicy, IPPOPolicy
import gymnasium as gym


class MinEpisodeLengthWrapper(gym.Wrapper):
    def __init__(self, env, min_steps=15):
        super().__init__(env)
        self.min_steps = min_steps
        self.current_step = 0

    def reset(self, **kwargs):
        self.current_step = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.current_step += 1
        if self.current_step < self.min_steps:
            terminated = False
        return obs, reward, terminated, truncated, info


class ResultsTrackingCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self._last_buffer_len = 0

    def _on_step(self):
        if hasattr(self.model, "ep_info_buffer"):
            buf = self.model.ep_info_buffer
            current_len = len(buf)
            # Only process entries added since last check
            if current_len > self._last_buffer_len:
                new_entries = list(buf)[self._last_buffer_len:]
                for ep_info in new_entries:
                    self.episode_rewards.append(ep_info.get("r", 0))
                    self.episode_lengths.append(ep_info.get("l", 0))
            # Buffer is a deque with maxlen; if it wrapped, re-sync
            if current_len < self._last_buffer_len:
                self._last_buffer_len = 0
                return True
            self._last_buffer_len = current_len
        return True

    def get_stats(self):
        if len(self.episode_rewards) == 0:
            return {"avg_reward": 0.0, "max_reward": 0.0, "std_reward": 0.0, "num_episodes": 0}
        return {
            "avg_reward": float(np.mean(self.episode_rewards)),
            "max_reward": float(np.max(self.episode_rewards)),
            "std_reward": float(np.std(self.episode_rewards)),
            "num_episodes": len(self.episode_rewards),
        }


class CriticLossSafetyCallback(BaseCallback):
    def __init__(self, max_critic_loss=5000, verbose=0):
        super().__init__(verbose)
        self.max_critic_loss = max_critic_loss
        self.stop_triggered = False
        self.loss_history = []

    def _on_step(self):
        if hasattr(self.model, "logger") and self.model.logger:
            try:
                name_to_val = getattr(self.model.logger, "name_to_value", {})
                if "train/critic_loss" in name_to_val:
                    critic_loss = name_to_val["train/critic_loss"]
                    self.loss_history.append(critic_loss)
                    if len(self.loss_history) > 100:
                        self.loss_history.pop(0)
                    if len(self.loss_history) >= 50:
                        recent_avg = np.mean(self.loss_history[-50:])
                        if recent_avg > self.max_critic_loss:
                            print(f"\n[STOP] CRITIC LOSS DIVERGENCE: {recent_avg:.1f} > {self.max_critic_loss}")
                            self.stop_triggered = True
                            return False
            except Exception:
                pass
        return True

    def get_avg_critic_loss(self):
        return float(np.mean(self.loss_history[-50:])) if self.loss_history else 0.0


# Curriculum & Config

PROVEN_CURRICULUM = [
    {"num_drones": 2, "num_obstacles": 2, "difficulty": "easy", "max_steps": 400, "world_size": 15.0,
     "timesteps": 300_000, "learning_rate": 3e-4, "batch_size": 256, "buffer_size": 150_000, "learning_starts": 2_000, "tau": 0.01},
    {"num_drones": 2, "num_obstacles": 4, "difficulty": "easy", "max_steps": 450, "world_size": 18.0,
     "timesteps": 350_000, "learning_rate": 3e-4, "batch_size": 256, "buffer_size": 200_000, "learning_starts": 2_500, "tau": 0.01},
    {"num_drones": 3, "num_obstacles": 6, "difficulty": "easy", "max_steps": 500, "world_size": 22.0,
     "timesteps": 400_000, "learning_rate": 2.5e-4, "batch_size": 256, "buffer_size": 250_000, "learning_starts": 3_000, "tau": 0.01},
    {"num_drones": 3, "num_obstacles": 9, "difficulty": "medium", "max_steps": 550, "world_size": 26.0,
     "timesteps": 450_000, "learning_rate": 2e-4, "batch_size": 256, "buffer_size": 300_000, "learning_starts": 3_500, "tau": 0.012},
    {"num_drones": 4, "num_obstacles": 12, "difficulty": "medium", "max_steps": 600, "world_size": 30.0,
     "timesteps": 500_000, "learning_rate": 1.5e-4, "batch_size": 200, "buffer_size": 330_000, "learning_starts": 4_000, "tau": 0.013},
    {"num_drones": 5, "num_obstacles": 16, "difficulty": "medium", "max_steps": 650, "world_size": 35.0,
     "timesteps": 550_000, "learning_rate": 1.2e-4, "batch_size": 200, "buffer_size": 350_000, "learning_starts": 5_000, "tau": 0.014},
    {"num_drones": 5, "num_obstacles": 20, "difficulty": "hard", "max_steps": 700, "world_size": 40.0,
     "timesteps": 600_000, "learning_rate": 1e-4, "batch_size": 160, "buffer_size": 380_000, "learning_starts": 5_500, "tau": 0.015},
    {"num_drones": 6, "num_obstacles": 23, "difficulty": "hard", "max_steps": 720, "world_size": 42.5,
     "timesteps": 620_000, "learning_rate": 9e-5, "batch_size": 160, "buffer_size": 400_000, "learning_starts": 6_000, "tau": 0.016},
    {"num_drones": 6, "num_obstacles": 26, "difficulty": "hard", "max_steps": 740, "world_size": 45.0,
     "timesteps": 640_000, "learning_rate": 9e-5, "batch_size": 160, "buffer_size": 410_000, "learning_starts": 6_500, "tau": 0.016},
    {"num_drones": 6, "num_obstacles": 30, "difficulty": "hard", "max_steps": 760, "world_size": 47.5,
     "timesteps": 660_000, "learning_rate": 9e-5, "batch_size": 160, "buffer_size": 420_000, "learning_starts": 7_000, "tau": 0.017},
    {"num_drones": 6, "num_obstacles": 35, "difficulty": "hard", "max_steps": 780, "world_size": 50.0,
     "timesteps": 680_000, "learning_rate": 8e-5, "batch_size": 150, "buffer_size": 430_000, "learning_starts": 7_500, "tau": 0.018},
    {"num_drones": 6, "num_obstacles": 40, "difficulty": "expert", "max_steps": 800, "world_size": 52.5,
     "timesteps": 700_000, "learning_rate": 8e-5, "batch_size": 150, "buffer_size": 440_000, "learning_starts": 8_000, "tau": 0.019},
]

# No-curriculum: same total timestep budget as full curriculum on Stage 12 config
NO_CURRICULUM_TOTAL_TIMESTEPS = sum(c["timesteps"] for c in PROVEN_CURRICULUM)  # 6,860,000

MAX_DRONES = 10
CLUSTER_MODE = True
CLUSTER_PREFER_THREE = True
NET_ARCH = [512, 512, 512]
N_ENVS = 8


def _is_apf_enabled(algorithm: str) -> bool:
    return algorithm != "sac_no_apf"


def make_env_fn(cfg, rank, seed, apf_enabled, k_att=1.0, k_rep=0.5):
    def _init():
        env = DynamicFireEnv(
            num_drones=cfg["num_drones"],
            num_obstacles=cfg["num_obstacles"],
            difficulty_level=cfg["difficulty"],
            max_steps=cfg["max_steps"],
            world_size=cfg["world_size"],
            max_drones=MAX_DRONES,
            cluster_mode=False,
            cluster_prefer_three=True,
            apf_enabled=apf_enabled,
            k_att=k_att,
            k_rep=k_rep,
            apf_d_safe=None,
            apf_include_drone_repulsion=True,
            apf_blend_weight=1.0 if apf_enabled else 0.0,
            formation_blend_weight=0.0,
            rl_action_scale=0.25 if apf_enabled else 1.0,
        )
        env = MinEpisodeLengthWrapper(env, min_steps=10)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    return _init


# Model builders

def build_sac(train_env, cfg, seed, device):
    active_drones = cfg.get("num_drones", MAX_DRONES)
    active_action_dim = active_drones * 3
    return SAC(
        "MlpPolicy", train_env,
        learning_rate=cfg["learning_rate"],
        buffer_size=cfg["buffer_size"],
        learning_starts=cfg["learning_starts"],
        batch_size=cfg["batch_size"],
        tau=cfg.get("tau", 0.01),
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto_0.1",
        target_entropy=-float(active_action_dim),
        target_update_interval=1,
        policy_kwargs=dict(
            net_arch=NET_ARCH,
            activation_fn=torch.nn.ReLU,
            log_std_init=-2.0,
            optimizer_kwargs=dict(eps=1e-5),
        ),
        verbose=1,
        seed=seed,
        device=device,
    )


def build_centralized_ppo(train_env, cfg, seed, device):
    return PPO(
        "MlpPolicy", train_env,
        learning_rate=cfg["learning_rate"],
        n_steps=2048,
        batch_size=min(cfg.get("batch_size", 128), 128),
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            net_arch=dict(pi=NET_ARCH, vf=NET_ARCH),
            activation_fn=torch.nn.ReLU,
            ortho_init=True,
        ),
        verbose=1,
        seed=seed,
        device=device,
    )


def build_mappo(train_env, cfg, seed, device):
    return PPO(
        MAPPOPolicy, train_env,
        learning_rate=cfg["learning_rate"],
        n_steps=2048,
        batch_size=min(cfg.get("batch_size", 128), 128),
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            max_drones=MAX_DRONES,
            actor_hidden=[256, 256],
            critic_hidden=[512, 512, 512],
            log_std_init=-1.0,
            optimizer_kwargs=dict(eps=1e-5),
        ),
        verbose=1,
        seed=seed,
        device=device,
    )


def build_ippo(train_env, cfg, seed, device):
    return PPO(
        IPPOPolicy, train_env,
        learning_rate=cfg["learning_rate"],
        n_steps=2048,
        batch_size=min(cfg.get("batch_size", 128), 128),
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            max_drones=MAX_DRONES,
            actor_hidden=[256, 256],
            critic_hidden=[256, 256],
            log_std_init=-1.0,
            optimizer_kwargs=dict(eps=1e-5),
        ),
        verbose=1,
        seed=seed,
        device=device,
    )


MODEL_BUILDERS = {
    "sac_apf": build_sac,
    "sac_no_apf": build_sac,
    "mappo": build_mappo,
    "ippo": build_ippo,
    "centralized_ppo": build_centralized_ppo,
}

IS_SAC = {"sac_apf", "sac_no_apf"}


def _load_or_build(algorithm, train_env, cfg, seed, device, prev_model_file):
    """Load from previous stage checkpoint or build from scratch."""
    builder = MODEL_BUILDERS[algorithm]
    model_cls = SAC if algorithm in IS_SAC else PPO

    if prev_model_file and os.path.exists(prev_model_file):
        try:
            model = model_cls.load(prev_model_file, env=train_env)
            lr = cfg["learning_rate"]
            model.learning_rate = lr
            model.lr_schedule = lambda _: lr
            if algorithm in IS_SAC:
                active_drones = cfg.get("num_drones", MAX_DRONES)
                model.target_entropy = -float(active_drones * 3)
                for pg in model.policy.optimizer.param_groups:
                    pg["lr"] = lr
                if hasattr(model, "ent_coef_optimizer") and model.ent_coef_optimizer is not None:
                    for pg in model.ent_coef_optimizer.param_groups:
                        pg["lr"] = lr
            print(f"[OK] Loaded checkpoint: {prev_model_file}")
            return model
        except Exception as e:
            print(f"[WARN] Load failed ({e}), building from scratch")
    return builder(train_env, cfg, seed, device)


# Main training loop

def train_single_seed(algorithm, seed, args, apf_enabled, device, is_multi_seed=False):
    if args.output_dir:
        out_dir = args.output_dir if not is_multi_seed else os.path.join(args.output_dir, f'seed_{seed}')
    else:
        out_dir = f'./results/{algorithm}_seed{seed}'
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'models'), exist_ok=True)
    # Parse stage range
    start_stage, end_stage = [int(x) for x in args.stages.split("-")]

    # Determine curriculum
    if args.curriculum == "no_curriculum":
        # Direct Stage 12 training (default: 700,000 steps matching the 11% compute budget ablation, or custom --timesteps)
        target_cfg = PROVEN_CURRICULUM[11].copy()
        target_cfg["timesteps"] = args.timesteps if args.timesteps is not None else 700_000
        stages_to_run = [(12, target_cfg)]
    else:
        stages_to_run = [
            (i + 1, cfg) for i, cfg in enumerate(PROVEN_CURRICULUM)
            if start_stage <= (i + 1) <= end_stage
        ]

    print("\n" + "=" * 120)
    print(f"TRAINING: {algorithm.upper()} | Seed={seed} | Curriculum={args.curriculum}")
    print(f"APF={'ON' if apf_enabled else 'OFF'} | Device={device} | Output={out_dir}")
    print(f"Stages: {[s[0] for s in stages_to_run]}")
    total_ts = sum(cfg["timesteps"] for _, cfg in stages_to_run)
    print(f"Total timesteps: {total_ts:,}")
    print("=" * 120 + "\n")

    stage_results = []
    prev_model_file = None
    cumulative_timesteps = 0
    training_start = datetime.now()

    k_att = getattr(args, "k_att", 1.0)
    k_rep = getattr(args, "k_rep", 0.5)

    for stage_num, cfg in stages_to_run:
        stage_start = time.time()

        base_env = SubprocVecEnv([make_env_fn(cfg, i, seed, apf_enabled, k_att=k_att, k_rep=k_rep) for i in range(N_ENVS)])
        train_env = VecNormalize(base_env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99, epsilon=1e-8)

        model = _load_or_build(algorithm, train_env, cfg, seed, device, prev_model_file)

        log_dir = os.path.join(out_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)

        eval_env = DummyVecEnv([make_env_fn(cfg, 0, seed + 9999, apf_enabled, k_att=k_att, k_rep=k_rep)])
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        eval_env.obs_rms = train_env.obs_rms
        eval_env.ret_rms = train_env.ret_rms

        eval_callback = EvalCallback(
            eval_env, best_model_save_path=os.path.join(out_dir, "models"),
            log_path=log_dir, eval_freq=max(50_000 // N_ENVS, 5000),
            n_eval_episodes=10, deterministic=True, render=False, verbose=0,
        )

        results_cb = ResultsTrackingCallback(verbose=0)
        callbacks = [eval_callback, results_cb]

        if algorithm in IS_SAC:
            safety_cb = CriticLossSafetyCallback(max_critic_loss=5000, verbose=0)
            callbacks.append(safety_cb)

        print(f"STAGE {stage_num}/12 | {algorithm.upper()} | "
              f"{cfg['num_drones']}D/{cfg['num_obstacles']}O/W{cfg['world_size']:.1f} | "
              f"Seed={seed} | {cfg['timesteps']:,} ts")

        has_rich = False
        try:
            import rich
            has_rich = True
        except ImportError:
            pass

        model.learn(
            total_timesteps=cfg["timesteps"],
            callback=callbacks,
            progress_bar=has_rich,
            log_interval=10,
        )

        if algorithm in IS_SAC and safety_cb.stop_triggered:
            print(f"\n[STOP] Stage {stage_num} stopped due to critic loss\n")
            train_env.close()
            eval_env.close()
            break

        stage_time = time.time() - stage_start
        cumulative_timesteps += cfg["timesteps"]
        stats = results_cb.get_stats()

        # Save checkpoint BEFORE closing environments
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = os.path.join(out_dir, "models", f"{algorithm}_stage_{stage_num:02d}_seed{seed}_{ts}")
        model.save(f"{model_path}.zip")
        train_env.save(f"{model_path}.pkl")
        fixed_final_name = getattr(args, "final_ckpt_name", None)
        if fixed_final_name:
            fixed_path = os.path.join(out_dir, "models", fixed_final_name)
            model.save(fixed_path if fixed_path.endswith(".zip") else f"{fixed_path}.zip")
            train_env.save(fixed_path.replace(".zip", ".pkl") if fixed_path.endswith(".zip") else f"{fixed_path}.pkl")
        prev_model_file = f"{model_path}.zip"

        train_env.close()
        eval_env.close()

        row = {
            "Algorithm": algorithm,
            "Seed": seed,
            "Stage": stage_num,
            "Drones": cfg["num_drones"],
            "Obstacles": cfg["num_obstacles"],
            "World_Size": cfg["world_size"],
            "Difficulty": cfg["difficulty"],
            "Timesteps_This_Stage": cfg["timesteps"],
            "Cumulative_Timesteps": cumulative_timesteps,
            "Time_Hours": stage_time / 3600.0,
            "Avg_Training_Reward": stats["avg_reward"],
            "Max_Training_Reward": stats["max_reward"],
            "Std_Training_Reward": stats["std_reward"],
            "Num_Training_Episodes": stats["num_episodes"],
            "APF_Enabled": apf_enabled,
            "Curriculum": args.curriculum,
            "Checkpoint": f"{model_path}.zip",
        }
        if algorithm in IS_SAC:
            row["Avg_Critic_Loss"] = safety_cb.get_avg_critic_loss()
        stage_results.append(row)

        print(f"[OK] Stage {stage_num} done ({stage_time/3600:.2f}h) | "
              f"Avg R={stats['avg_reward']:.2f} | Episodes={stats['num_episodes']}\n")

    # Save results CSV
    if stage_results:
        df = pd.DataFrame(stage_results)
        csv_path = os.path.join(out_dir, f"training_{algorithm}_seed{seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        df.to_csv(csv_path, index=False)
        print(f"\nResults saved: {csv_path}")
        print(df[["Stage", "Avg_Training_Reward", "Std_Training_Reward",
                   "Num_Training_Episodes", "Time_Hours"]].to_string(index=False))

    total_time = (datetime.now() - training_start).total_seconds() / 3600.0
    print(f"\nTotal training time: {total_time:.2f} hours")


def main():
    parser = argparse.ArgumentParser(description='Unified multi-seed training')
    parser.add_argument('--algorithm', required=True,
                        choices=['sac_apf', 'sac_no_apf', 'mappo', 'ippo', 'centralized_ppo'])
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--seeds', type=int, nargs='+', default=None, help='List of seeds')
    parser.add_argument('--curriculum', default='full', choices=['full', 'no_curriculum'])
    parser.add_argument('--stages', default='1-12', help='Stage range, e.g. 1-12 or 8-12')
    parser.add_argument('--timesteps', type=int, default=None, help='Timesteps for single stage (default: 700k for no_curriculum)')
    parser.add_argument('--output-dir', default=None, help='Override output directory')
    parser.add_argument('--k-att', type=float, default=1.0, help='APF attractive gain (default: 1.0)')
    parser.add_argument('--k-rep', type=float, default=0.5, help='APF repulsive gain (default: 0.5)')
    parser.add_argument('--final-ckpt-name', default=None, help='Optional deterministic filename for final checkpoint in out_dir/models/')
    args = parser.parse_args()

    seeds = args.seeds if args.seeds else ([args.seed] if args.seed is not None else [42])
    algorithm = args.algorithm
    apf_enabled = _is_apf_enabled(algorithm)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    is_multi = len(seeds) > 1
    for s in seeds:
        train_single_seed(algorithm, s, args, apf_enabled, device, is_multi_seed=is_multi)


if __name__ == '__main__':
    main()
