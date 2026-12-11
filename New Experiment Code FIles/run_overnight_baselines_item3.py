"""Overnight Multi-Seed MARL Training and Evaluation Pipeline (Item 3)."""

import os
import sys
import time
import argparse
import datetime
import numpy as np
import pandas as pd
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from drone_fire_env import DynamicFireEnv
from maddpg import MADDPG, train_maddpg, make_drone_env
from matd3 import MATD3, train_matd3
from qmix import ContinuousQMIX, train_qmix
from mappo_policy import MAPPOPolicy, IPPOPolicy
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor


def train_mappo_coldstart(stage, total_timesteps, save_path, seed, apf_enabled=True):
    """Train MAPPO agent on DynamicFireEnv."""
    train_env = make_drone_env(stage=stage, seed=seed, apf_enabled=apf_enabled)
    train_env = Monitor(train_env)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PPO(
        MAPPOPolicy,
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            max_drones=10,
            actor_hidden=[256, 256],
            critic_hidden=[256, 256],
            log_std_init=-1.0,
        ),
        verbose=1,
        seed=seed,
        device=device,
    )
    model.learn(total_timesteps=total_timesteps)
    model.save(save_path)
    return model

START_EVAL_SEED = 92000
END_EVAL_SEED = 92999
NUM_EVAL_EPISODES = 1000
STAGE = 12
TIMESTEPS = 700000

OUTPUT_DIR = os.path.join(BASE_DIR, "results", "eval_1000seeds", "all_baselines")
LOGS_DIR = os.path.join(BASE_DIR, "results", "marl_training_logs")
MODELS_DIR = os.path.join(os.path.dirname(BASE_DIR), "models", "fresh_marl_checkpoints")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def get_collision_type(env):
    thresh = max(1e-8, env.collision_threshold)
    for i in range(env.num_drones):
        for j in range(i + 1, env.num_drones):
            if np.linalg.norm(env.drone_positions[i] - env.drone_positions[j]) < thresh:
                return "drone_drone"
    return "obstacle"


def train_ippo_coldstart(stage, total_timesteps, save_path, seed, apf_enabled=True):
    """Train IPPO agent on DynamicFireEnv."""
    train_env = make_drone_env(stage=stage, seed=seed, apf_enabled=apf_enabled)
    train_env = Monitor(train_env)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PPO(
        IPPOPolicy,
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            max_drones=10,
            actor_hidden=[256, 256],
            critic_hidden=[256, 256],
            log_std_init=-1.0,
        ),
        verbose=1,
        seed=seed,
        device=device,
    )
    model.learn(total_timesteps=total_timesteps)
    model.save(save_path)
    return model


def evaluate_agent_1000seeds(algo_name, agent, ckpt_path, training_seed):
    print("=" * 80, flush=True)
    print(f">>> Evaluating {algo_name.upper()} (Seed {training_seed}) on 1,000 held-out seeds ({START_EVAL_SEED}..{END_EVAL_SEED})...", flush=True)
    print(f"    Checkpoint: {ckpt_path}", flush=True)
    print("=" * 80, flush=True)

    records = []
    t0 = time.time()
    if hasattr(agent, "actor"):
        agent.actor.eval()

    for ep in range(NUM_EVAL_EPISODES):
        seed = START_EVAL_SEED + ep
        env = make_drone_env(stage=STAGE, seed=seed, apf_enabled=True)

        obs, _ = env.reset(seed=seed)
        done = False
        truncated = False
        ep_reward = 0.0
        steps = 0
        local_obs = agent.extract_per_agent_obs(obs) if hasattr(agent, "extract_per_agent_obs") else None

        while not (done or truncated):
            if isinstance(agent, PPO):
                flat_action, _ = agent.predict(obs, deterministic=True)
            elif hasattr(agent, "select_actions"):
                try:
                    actions = agent.select_actions(local_obs, 6, deterministic=True)
                except TypeError:
                    actions = agent.select_actions(local_obs, deterministic=True)
                flat_action = actions.flatten()
            else:
                obs_tensor = torch.as_tensor(local_obs, dtype=torch.float32, device=agent.device)
                with torch.no_grad():
                    actions = agent.actor(obs_tensor).cpu().numpy()
                actions[6:] = 0.0
                flat_action = actions.flatten()

            next_obs, reward, done, truncated, info_dict = env.step(flat_action)
            if hasattr(agent, "extract_per_agent_obs"):
                local_obs = agent.extract_per_agent_obs(next_obs)
            else:
                obs = next_obs
            ep_reward += float(reward)
            steps += 1

        quorum = bool(info_dict.get("quorum_success", False))
        collision = bool(info_dict.get("collision", False))
        col_type = get_collision_type(env) if collision else "none"
        drone_col = (col_type == "drone_drone")
        obs_col = (col_type == "obstacle")
        drones_at_fire = int(info_dict.get("drones_at_fire", 0))
        strict = bool(info_dict.get("strict_success", drones_at_fire >= 6))
        timeout = bool(truncated and not (quorum or collision))

        records.append({
            "Algorithm": algo_name.upper(),
            "Training_Seed": training_seed,
            "Episode_Seed": seed,
            "Reward": ep_reward,
            "Steps": steps,
            "Quorum": quorum,
            "Strict_Success": strict,
            "Collision": collision,
            "Drone_Drone_Collision": drone_col,
            "Obstacle_Collision": obs_col,
            "Timeout": timeout,
            "Drones_At_Fire": drones_at_fire,
        })

    elapsed = time.time() - t0
    df = pd.DataFrame(records)

    ep_csv = os.path.join(OUTPUT_DIR, f"eval_episodes_{algo_name}_stage12_seed{training_seed}.csv")
    df.to_csv(ep_csv, index=False)
    print(f"Per-episode results saved to: {ep_csv}", flush=True)

    cf_rate = float(((df["Quorum"] == True) & (df["Collision"] == False)).mean())
    q_rate = float(df["Quorum"].mean())
    col_rate = float(df["Collision"].mean())
    to_rate = float(df["Timeout"].mean())
    r_mean = float(df["Reward"].mean())
    r_std = float(df["Reward"].std())

    print(f">>> [EVAL DONE] {algo_name.upper()} (Seed {training_seed}) in {elapsed:.1f}s", flush=True)
    print(f"    Reward:    {r_mean:.2f} +/- {r_std:.2f}", flush=True)
    print(f"    Quorum:    {q_rate*100:.2f}%", flush=True)
    print(f"    CF-Quorum: {cf_rate*100:.2f}%", flush=True)
    print(f"    Collision: {col_rate*100:.2f}% (Drone: {df['Drone_Drone_Collision'].mean()*100:.2f}%, Obs: {df['Obstacle_Collision'].mean()*100:.2f}%)", flush=True)
    print(f"    Timeout:   {to_rate*100:.2f}%\n", flush=True)

    return {
        "Algorithm": algo_name.upper(),
        "Training_Seed": training_seed,
        "Checkpoint": ckpt_path,
        "Mean_Reward": r_mean,
        "Std_Reward": r_std,
        "Quorum_Success_Rate": q_rate,
        "CF_Quorum_Success_Rate": cf_rate,
        "Collision_Rate": col_rate,
        "Drone_Drone_Collision_Rate": float(df["Drone_Drone_Collision"].mean()),
        "Obstacle_Collision_Rate": float(df["Obstacle_Collision"].mean()),
        "Timeout_Rate": to_rate,
        "Mean_Drones_At_Fire": float(df["Drones_At_Fire"].mean()),
        "Mean_Steps": float(df["Steps"].mean()),
        "Eval_Seconds": round(elapsed, 1),
    }


def wait_until_target_time(target_time_str):
    """Wait until target HH:MM wall clock time."""
    now = datetime.datetime.now()
    target_hour, target_minute = map(int, target_time_str.split(":"))
    target = now.replace(hour=target_hour, minute=target_minute, second=0, microsecond=0)
    if target <= now:
        target += datetime.timedelta(days=1)
    
    wait_seconds = (target - now).total_seconds()
    print(f"\n[TIMER ACTIVE] Scheduled start at {target.strftime('%Y-%m-%d %H:%M:%S')}.", flush=True)
    print(f"Waiting {wait_seconds/3600:.2f} hours ({int(wait_seconds)} seconds)...", flush=True)
    
    while True:
        remaining = (target - datetime.datetime.now()).total_seconds()
        if remaining <= 0:
            break
        if remaining > 60:
            time.sleep(min(remaining - 5, 30))
        else:
            time.sleep(1)
    print(f"[TIMER REACHED] Starting training pipeline now at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}!\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Overnight Multi-Seed MARL Runner")
    parser.add_argument("--algos", nargs="+", default=["qmix", "matd3", "maddpg", "ippo", "mappo"], help="Algorithms to train: qmix, matd3, maddpg, ippo, mappo")
    parser.add_argument("--seeds", nargs="+", type=int, default=[43, 44], help="List of seeds to train, e.g., 43 44")
    parser.add_argument("--timesteps", type=int, default=700000, help="Timesteps per run (default: 700000)")
    parser.add_argument("--start_at", type=str, default=None, help="Target start time 'HH:MM' (e.g. '00:00' for midnight)")
    parser.add_argument("--force_retrain", action="store_true", help="Force retrain if checkpoint exists")
    args = parser.parse_args()

    if args.start_at:
        wait_until_target_time(args.start_at)

    print("=" * 90, flush=True)
    print("STARTING OVERNIGHT MULTI-SEED MARL TRAINING & EVALUATION PIPELINE", flush=True)
    print(f"Device:        {'CUDA (GTX 1650)' if torch.cuda.is_available() else 'CPU'}", flush=True)
    print(f"Algorithms:    {[a.upper() for a in args.algos]}", flush=True)
    print(f"Seeds:         {args.seeds}", flush=True)
    print(f"Timesteps:     {args.timesteps:,} per run", flush=True)
    print(f"Expected runs: {len(args.algos) * len(args.seeds)} runs (~{len(args.algos) * len(args.seeds) * 3.2:.1f} hours total)", flush=True)
    print("=" * 90, flush=True)

    summary_file = os.path.join(OUTPUT_DIR, "multi_seed_baselines_master_summary.csv")
    summary_rows = []
    if os.path.exists(summary_file):
        try:
            summary_rows = pd.read_csv(summary_file).to_dict(orient="records")
        except Exception:
            summary_rows = []

    for algo in args.algos:
        for seed in args.seeds:
            print("\n" + "#" * 80, flush=True)
            print(f"### ALGORITHM: {algo.upper()} | TRAINING SEED: {seed} | TIMESTEPS: {args.timesteps:,}", flush=True)
            print("#" * 80, flush=True)

            ext = ".zip" if algo in ["ippo", "mappo"] else ".pt"
            ckpt_path = os.path.join(MODELS_DIR, f"{algo}_stage12_coldstart_seed{seed}{ext}")
            t_train_start = time.time()

            if os.path.exists(ckpt_path) and not args.force_retrain:
                print(f"[FOUND CHECKPOINT] {ckpt_path}. Skipping training and loading agent...", flush=True)
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                if algo == "qmix":
                    agent = ContinuousQMIX(max_drones=10, device=device)
                    ckpt = torch.load(ckpt_path, map_location=device)
                    agent.actor.load_state_dict(ckpt["actor"])
                    agent.actor.eval()
                elif algo == "matd3":
                    agent = MATD3(max_drones=10, device=device)
                    ckpt = torch.load(ckpt_path, map_location=device)
                    agent.actor.load_state_dict(ckpt["actor"])
                    agent.actor.eval()
                elif algo == "maddpg":
                    agent = MADDPG(max_drones=10, device=device)
                    ckpt = torch.load(ckpt_path, map_location=device)
                    agent.actor.load_state_dict(ckpt["actor"])
                    agent.actor.eval()
                elif algo == "ippo":
                    agent = PPO.load(ckpt_path, custom_objects={"policy_class": IPPOPolicy}, device=device)
                elif algo == "mappo":
                    agent = PPO.load(ckpt_path, custom_objects={"policy_class": MAPPOPolicy}, device=device)
                else:
                    raise ValueError(f"Unknown algo: {algo}")
                train_hours = 0.0
            else:
                print(f">>> [TRAIN START] {algo.upper()} (Seed {seed}) at {datetime.datetime.now().strftime('%H:%M:%S')}...", flush=True)
                if algo == "qmix":
                    agent = train_qmix(
                        stage=STAGE,
                        total_timesteps=args.timesteps,
                        warmup_steps=5000,
                        save_path=ckpt_path,
                        seed=seed,
                        apf_enabled=True,
                    )
                elif algo == "matd3":
                    agent = train_matd3(
                        stage=STAGE,
                        total_timesteps=args.timesteps,
                        warmup_steps=5000,
                        save_path=ckpt_path,
                        seed=seed,
                        apf_enabled=True,
                    )
                elif algo == "maddpg":
                    agent = train_maddpg(
                        stage=STAGE,
                        total_timesteps=args.timesteps,
                        warmup_steps=5000,
                        save_path=ckpt_path,
                        seed=seed,
                        apf_enabled=True,
                    )
                elif algo == "ippo":
                    agent = train_ippo_coldstart(
                        stage=STAGE,
                        total_timesteps=args.timesteps,
                        save_path=ckpt_path,
                        seed=seed,
                        apf_enabled=True,
                    )
                elif algo == "mappo":
                    agent = train_mappo_coldstart(
                        stage=STAGE,
                        total_timesteps=args.timesteps,
                        save_path=ckpt_path,
                        seed=seed,
                        apf_enabled=True,
                    )
                else:
                    raise ValueError(f"Unsupported algo: {algo}")

                train_duration = time.time() - t_train_start
                train_hours = round(train_duration / 3600, 2)
                print(f">>> [TRAIN COMPLETE] {algo.upper()} Seed {seed} in {train_hours} hours ({train_duration:.1f}s)", flush=True)

            # Evaluate on held-out 1,000 seeds
            eval_res = evaluate_agent_1000seeds(algo, agent, ckpt_path, seed)
            eval_res["Train_Hours"] = train_hours
            summary_rows.append(eval_res)

            # Save master summary after every single seed finishes
            pd.DataFrame(summary_rows).to_csv(summary_file, index=False)
            print(f"[SAVED] Master summary updated: {summary_file}", flush=True)

    print("\n" + "=" * 90, flush=True)
    print("ALL SCHEDULED OVERNIGHT RUNS HAVE FINISHED SUCCESSFULLY!", flush=True)
    print(f"Master summary file: {summary_file}", flush=True)
    print("=" * 90, flush=True)


if __name__ == "__main__":
    main()
