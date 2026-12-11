"""Unified 1,000-Seed Evaluation Harness (Step 2 of Pre-Registration Protocol v1 + AMENDMENTS.md)."""

import os
import sys
import io
import json
import time
import zipfile
import numpy as np
import pandas as pd
from scipy import stats

import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, REPO_ROOT)

from drone_fire_env import DynamicFireEnv
from stable_baselines3 import SAC, PPO
from mappo_policy import MAPPOPolicy, IPPOPolicy
from maddpg import MADDPG
from matd3 import MATD3
from qmix import ContinuousQMIX
from hatrpo import HATRPO

START_EVAL_SEED = 92000
END_EVAL_SEED = 92999
NUM_EPISODES = 1000
STAGE12_CFG = {
    "num_drones": 6,
    "num_obstacles": 40,
    "difficulty": "expert",
    "world_size": 52.5,
    "max_steps": 800,
}

RESULTS_DIR = os.path.join(BASE_DIR, "results", "eval_1000seeds")
os.makedirs(RESULTS_DIR, exist_ok=True)
CACHE_DIR = os.path.join(RESULTS_DIR, "checkpoint_evals_layout1")
os.makedirs(CACHE_DIR, exist_ok=True)


def get_collision_type(env):
    """Determine whether collision was drone-drone or obstacle."""
    thresh = max(1e-8, env.collision_threshold)
    for i in range(env.num_drones):
        for j in range(i + 1, env.num_drones):
            if np.linalg.norm(env.drone_positions[i] - env.drone_positions[j]) < thresh:
                return "drone_drone"
    return "obstacle"


def load_sb3_policy(zip_path, model_type="sac", policy_cls=None, device="cpu", policy_kwargs=None):
    """Load SB3 policy cleanly using policy.pth to avoid NumPy 2.x pickle incompatibilities."""
    env = DynamicFireEnv(num_drones=6, num_obstacles=40, world_size=52.5)
    if model_type == "sac":
        model = SAC("MlpPolicy", env, device=device, policy_kwargs=dict(net_arch=[512, 512, 512]))
    elif model_type == "ppo":
        model = PPO(policy_cls, env, device=device, policy_kwargs=policy_kwargs)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    with zipfile.ZipFile(zip_path) as z:
        buf = io.BytesIO(z.read("policy.pth"))
        state_dict = torch.load(buf, map_location=device)
        model.policy.load_state_dict(state_dict)

    model.policy.eval()
    return model


def _agg_from_df(name, df_ep, checkpoint_label="", budget_label="", elapsed=0.0):
    return {
        "Controller": name,
        "Checkpoint": checkpoint_label,
        "Training_Budget": budget_label,
        "Episodes": len(df_ep),
        "CF_Quorum_Rate": float(df_ep["CF_Quorum"].mean()),
        "Quorum_Rate": float(df_ep["Quorum_Success"].mean()),
        "Total_Collision_Rate": float(df_ep["Collision"].mean()),
        "Drone_Drone_Collision_Rate": float(df_ep["Drone_Drone_Collision"].mean()),
        "Obstacle_Collision_Rate": float(df_ep["Obstacle_Collision"].mean()),
        "Timeout_Rate": float(df_ep["Timeout"].mean()),
        "Strict_Six_Rate": float(df_ep["Strict_Six_Arrival"].mean()),
        "Mean_Steps": float(df_ep["Steps"].mean()),
        "Std_Steps": float(df_ep["Steps"].std(ddof=1)),
        "Simulated_Seconds": float(df_ep["Simulated_Seconds"].mean()),
        "Mean_Arc_Length_m": float(df_ep["Path_Arc_Length_m"].mean()),
        "Std_Arc_Length_m": float(df_ep["Path_Arc_Length_m"].std(ddof=1)),
        "Mean_Min_Dist_Final5_m": float(df_ep["Min_Inter_Drone_Dist_Final5_m"].mean()),
        "Mean_Reward": float(df_ep["Reward"].mean()),
        "Std_Reward": float(df_ep["Reward"].std(ddof=1)),
        "Elapsed_Sec": elapsed,
    }


def evaluate_single_controller(
    name,
    controller_type,
    model_obj,
    apf_enabled=True,
    k_att=1.0,
    k_rep=0.5,
    rl_action_scale=0.25,
    checkpoint_label="final",
    budget_label="700k cold-start",
    cache_name=None,
):
    """Run 1,000 deterministic episodes for one controller under strict single-reset Layout 1."""
    raw_cache = cache_name if cache_name else name
    safe_name = raw_cache.replace(" ", "_").replace("+", "plus").replace("(", "").replace(")", "").replace(",", "_")
    cache_csv = os.path.join(CACHE_DIR, f"episodes_{safe_name}.csv")

    if os.path.exists(cache_csv):
        print(f"\n[CACHE HIT] Found existing evaluation for {name} -> Loading {cache_csv}", flush=True)
        df_ep = pd.read_csv(cache_csv)
        df_ep["Controller"] = name
        agg = _agg_from_df(name, df_ep, checkpoint_label, budget_label, elapsed=0.0)
        print(f"[{name}] (Cached) CF-Quorum: {agg['CF_Quorum_Rate']*100:.2f}% | "
              f"Col: {agg['Total_Collision_Rate']*100:.2f}% (DD: {agg['Drone_Drone_Collision_Rate']*100:.2f}%, "
              f"Obs: {agg['Obstacle_Collision_Rate']*100:.2f}%) | Steps: {agg['Mean_Steps']:.2f} ({agg['Mean_Arc_Length_m']:.2f}m) | "
              f"Rew: {agg['Mean_Reward']:.2f}", flush=True)
        return agg, df_ep

    print(f"\n{'='*80}\n>>> Running 1,000-Seed Unified Evaluation: {name} [{checkpoint_label}]\n{'='*80}", flush=True)
    t0 = time.time()
    episodes = []

    env = DynamicFireEnv(
        num_drones=STAGE12_CFG["num_drones"],
        num_obstacles=STAGE12_CFG["num_obstacles"],
        difficulty_level=STAGE12_CFG["difficulty"],
        max_steps=STAGE12_CFG["max_steps"],
        world_size=STAGE12_CFG["world_size"],
        max_drones=10,
        cluster_mode=False,
        cluster_prefer_three=True,
        apf_enabled=apf_enabled,
        k_att=k_att,
        k_rep=k_rep,
        apf_d_safe=None,
        apf_include_drone_repulsion=True,
        apf_blend_weight=1.0 if apf_enabled else 0.0,
        formation_blend_weight=0.0,
        rl_action_scale=rl_action_scale,
        eval_continue_after_quorum=False,
        seed=START_EVAL_SEED,
    )

    for ep in range(NUM_EPISODES):
        seed = START_EVAL_SEED + ep
        obs, _ = env.reset(seed=seed)
        done = False
        truncated = False
        ep_reward = 0.0
        steps = 0

        prev_pos = env.drone_positions[:env.num_drones].copy()
        drone_arc_lengths = np.zeros(env.num_drones, dtype=np.float64)
        pairwise_min_dists = []

        local_obs = model_obj.extract_per_agent_obs(obs) if (model_obj is not None and hasattr(model_obj, "extract_per_agent_obs")) else None

        while not (done or truncated):
            if controller_type == "pure_apf":
                flat_action = np.zeros(30, dtype=np.float32)
            elif controller_type in ["sb3_sac", "sb3_ppo"]:
                flat_action, _ = model_obj.predict(obs, deterministic=True)
            elif controller_type in ["qmix", "matd3", "maddpg"]:
                obs_tensor = torch.as_tensor(local_obs, dtype=torch.float32, device=model_obj.device)
                with torch.no_grad():
                    actions = model_obj.actor(obs_tensor).cpu().numpy()
                actions[6:] = 0.0
                flat_action = actions.flatten()
            elif controller_type == "hatrpo":
                actions, _ = model_obj.select_actions(local_obs, 6, deterministic=True)
                actions[6:] = 0.0
                flat_action = actions.flatten()
            else:
                raise ValueError(f"Unknown controller type: {controller_type}")

            obs, reward, done, truncated, info_dict = env.step(flat_action)
            ep_reward += float(reward)
            steps += 1

            curr_pos = env.drone_positions[:env.num_drones].copy()
            step_disp = np.linalg.norm(curr_pos - prev_pos, axis=1)
            drone_arc_lengths += step_disp
            prev_pos = curr_pos

            step_min_dist = 999.0
            for i in range(env.num_drones):
                for j in range(i + 1, env.num_drones):
                    d_ij = np.linalg.norm(curr_pos[i] - curr_pos[j])
                    if d_ij < step_min_dist:
                        step_min_dist = d_ij
            pairwise_min_dists.append(step_min_dist)

            if model_obj is not None and hasattr(model_obj, "extract_per_agent_obs"):
                local_obs = model_obj.extract_per_agent_obs(obs)

        quorum = bool(info_dict.get("quorum_success", False))
        collision = bool(info_dict.get("collision", False))
        col_type = get_collision_type(env) if collision else "none"
        drone_col = col_type == "drone_drone"
        obs_col = col_type == "obstacle"
        cf_quorum = bool(quorum and not collision)
        timeout = bool(truncated and not (quorum or collision))
        drones_at_fire = int(info_dict.get("drones_at_fire", 0))
        strict_six = bool(info_dict.get("strict_success", drones_at_fire >= env.num_drones and not collision))

        mean_drone_arc_length = float(np.mean(drone_arc_lengths))
        min_dist_final5 = float(np.min(pairwise_min_dists[-5:])) if len(pairwise_min_dists) > 0 else 0.0
        min_dist_overall = float(np.min(pairwise_min_dists)) if len(pairwise_min_dists) > 0 else 0.0

        episodes.append({
            "Controller": name,
            "Seed": seed,
            "Reward": ep_reward,
            "Steps": steps,
            "Simulated_Seconds": steps * 0.28,
            "Path_Arc_Length_m": mean_drone_arc_length,
            "Min_Inter_Drone_Dist_Final5_m": min_dist_final5,
            "Min_Inter_Drone_Dist_Overall_m": min_dist_overall,
            "Quorum_Success": quorum,
            "Collision": collision,
            "Drone_Drone_Collision": drone_col,
            "Obstacle_Collision": obs_col,
            "CF_Quorum": cf_quorum,
            "Timeout": timeout,
            "Strict_Six_Arrival": strict_six,
        })

    elapsed = time.time() - t0
    df_ep = pd.DataFrame(episodes)
    df_ep.to_csv(cache_csv, index=False)

    agg = _agg_from_df(name, df_ep, checkpoint_label, budget_label, elapsed=elapsed)
    print(f"[{name}] Done in {elapsed:.1f}s | CF-Quorum: {agg['CF_Quorum_Rate']*100:.2f}% | "
          f"Col: {agg['Total_Collision_Rate']*100:.2f}% (DD: {agg['Drone_Drone_Collision_Rate']*100:.2f}%, "
          f"Obs: {agg['Obstacle_Collision_Rate']*100:.2f}%) | Steps: {agg['Mean_Steps']:.2f} ({agg['Mean_Arc_Length_m']:.2f}m) | "
          f"Rew: {agg['Mean_Reward']:.2f}", flush=True)

    return agg, df_ep


def _pool_summary(name, aggs, checkpoint_label, budget_label):
    cf_vals = [a["CF_Quorum_Rate"] for a in aggs]
    steps_vals = [a["Mean_Steps"] for a in aggs]
    dist_vals = [a["Mean_Arc_Length_m"] for a in aggs]
    rew_vals = [a["Mean_Reward"] for a in aggs]
    return {
        "Controller": name,
        "Checkpoint": checkpoint_label,
        "Training_Budget": budget_label,
        "Episodes": sum(a["Episodes"] for a in aggs),
        "CF_Quorum_Rate": float(np.mean(cf_vals)),
        "CF_Quorum_SD_Seeds": float(np.std(cf_vals, ddof=1)),
        "Quorum_Rate": float(np.mean([a["Quorum_Rate"] for a in aggs])),
        "Total_Collision_Rate": float(np.mean([a["Total_Collision_Rate"] for a in aggs])),
        "Drone_Drone_Collision_Rate": float(np.mean([a["Drone_Drone_Collision_Rate"] for a in aggs])),
        "Obstacle_Collision_Rate": float(np.mean([a["Obstacle_Collision_Rate"] for a in aggs])),
        "Timeout_Rate": float(np.mean([a["Timeout_Rate"] for a in aggs])),
        "Strict_Six_Rate": float(np.mean([a["Strict_Six_Rate"] for a in aggs])),
        "Mean_Steps": float(np.mean(steps_vals)),
        "Std_Steps": float(np.std(steps_vals, ddof=1)),
        "Simulated_Seconds": float(np.mean(steps_vals) * 0.28),
        "Mean_Arc_Length_m": float(np.mean(dist_vals)),
        "Std_Arc_Length_m": float(np.std(dist_vals, ddof=1)),
        "Mean_Min_Dist_Final5_m": float(np.mean([a["Mean_Min_Dist_Final5_m"] for a in aggs])),
        "Mean_Reward": float(np.mean(rew_vals)),
        "Std_Reward": float(np.std(rew_vals, ddof=1)),
        "Elapsed_Sec": sum(a["Elapsed_Sec"] for a in aggs),
    }


def run_full_unified_benchmark():
    all_aggs = []
    all_episodes = []
    sensitivity_rows = []
    device = "cpu"

    # 1. Pure APF (Nominal)
    agg_nom, ep_nom = evaluate_single_controller(
        "Pure APF (Nominal)", "pure_apf", None, apf_enabled=True, k_att=1.0, k_rep=0.5, rl_action_scale=0.0,
        checkpoint_label="analytic (k_att=1.0, k_rep=0.5)", budget_label="0 steps (analytic)"
    )
    all_aggs.append(agg_nom)
    all_episodes.append(ep_nom)

    # 2. Pure APF (Tuned: uses Phase 1 extended grid optimum if available, else 0.5, 2.0)
    tuned_json = os.path.join(BASE_DIR, "results", "apf_extended_grid", "selected_tuned_apf_params.json")
    if os.path.exists(tuned_json):
        with open(tuned_json, "r", encoding="utf-8") as f:
            tmeta = json.load(f)
        k_att_star = float(tmeta["k_att_star"])
        k_rep_star = float(tmeta["k_rep_star"])
    else:
        k_att_star, k_rep_star = 0.50, 2.00

    tuned_ctrl_name = f"Pure APF (Tuned {k_att_star:.2f}, {k_rep_star:.2f})"
    agg_tnd, ep_tnd = evaluate_single_controller(
        tuned_ctrl_name, "pure_apf", None, apf_enabled=True, k_att=k_att_star, k_rep=k_rep_star, rl_action_scale=0.0,
        checkpoint_label=f"analytic (k_att={k_att_star:.2f}, k_rep={k_rep_star:.2f})",
        budget_label="0 steps (500-seed extended grid)",
        cache_name=f"Pure_APF_Tuned_{k_att_star:.2f}__{k_rep_star:.2f}" if not (np.isclose(k_att_star, 0.5) and np.isclose(k_rep_star, 2.0)) else "Pure_APF_Tuned_0.5__2.0",
    )
    all_aggs.append(agg_tnd)
    all_episodes.append(ep_tnd)

    if not (np.isclose(k_att_star, 0.50) and np.isclose(k_rep_star, 2.00)):
        agg_tnd_prelim, ep_tnd_prelim = evaluate_single_controller(
            "Pure APF (Prelim Grid 0.5, 2.0, Descriptive)", "pure_apf", None, apf_enabled=True, k_att=0.5, k_rep=2.0, rl_action_scale=0.0,
            checkpoint_label="analytic (k_att=0.5, k_rep=2.0)", budget_label="0 steps (preliminary grid, descriptive)",
            cache_name="Pure_APF_Tuned_0.5__2.0",
        )
        all_aggs.append(agg_tnd_prelim)
        all_episodes.append(ep_tnd_prelim)

    # 3. SAC+APF Cold-Start (5 Seeds: 101-105, FINAL checkpoints at 700k)
    sac_final_ckpts = {
        101: "sac_apf_stage_12_seed101_20261115_231237.zip",
        102: "sac_apf_stage_12_seed102_20261116_001131.zip",
        103: "sac_apf_stage_12_seed103_20261116_011159.zip",
        104: "sac_apf_stage_12_seed104_20261116_020841.zip",
        105: "sac_apf_stage_12_seed105_20261116_030547.zip",
    }
    sac_5seed_aggs = []
    sac_best_aggs = []
    for s, fname in sac_final_ckpts.items():
        p_final = os.path.join(BASE_DIR, "results", f"sac_apf_seed{s}", "models", fname)
        m_final = load_sb3_policy(p_final, model_type="sac", device=device)
        agg_s, ep_s = evaluate_single_controller(
            f"SAC+APF (Seed {s})", "sb3_sac", m_final, apf_enabled=True, k_att=1.0, k_rep=0.5, rl_action_scale=0.25,
            checkpoint_label=f"final_700k ({fname})", budget_label="700k cold-start",
            cache_name=f"SACplusAPF_Final_Seed_{s}"
        )
        all_aggs.append(agg_s)
        all_episodes.append(ep_s)
        sac_5seed_aggs.append(agg_s)

        # Supplementary comparison against best_model.zip
        p_best = os.path.join(BASE_DIR, "results", f"sac_apf_seed{s}", "models", "best_model.zip")
        m_best = load_sb3_policy(p_best, model_type="sac", device=device)
        agg_b, _ = evaluate_single_controller(
            f"SAC+APF (Seed {s}, best_model)", "sb3_sac", m_best, apf_enabled=True, k_att=1.0, k_rep=0.5, rl_action_scale=0.25,
            checkpoint_label="best_model.zip (EvalCallback)", budget_label="700k cold-start",
            cache_name=f"SACplusAPF_Seed_{s}"
        )
        sac_best_aggs.append(agg_b)
        sensitivity_rows.append(agg_s)
        sensitivity_rows.append(agg_b)

    sac_final_mean = _pool_summary("SAC+APF (5-Seed Cold-Start Mean)", sac_5seed_aggs, "final_700k (seeds 101-105)", "700k cold-start")
    sac_best_mean = _pool_summary("SAC+APF (5-Seed Mean, best_model)", sac_best_aggs, "best_model.zip (seeds 101-105)", "700k cold-start")
    all_aggs.append(sac_final_mean)
    sensitivity_rows.append(sac_final_mean)
    sensitivity_rows.append(sac_best_mean)

    # 4. SAC+APF Curriculum (FINAL checkpoint at 6.45M)
    p_curr_final = os.path.join(REPO_ROOT, "results", "sac_apf_seed42", "models", "sac_apf_stage_12_seed42_20260825_095402.zip")
    m_curr_final = load_sb3_policy(p_curr_final, model_type="sac", device=device)
    agg_curr, ep_curr = evaluate_single_controller(
        "SAC+APF (Curriculum)", "sb3_sac", m_curr_final, apf_enabled=True, k_att=1.0, k_rep=0.5, rl_action_scale=0.25,
        checkpoint_label="final_6.45M (sac_apf_stage_12_seed42_20260825_095402.zip)", budget_label="6.45M curriculum",
        cache_name="SACplusAPF_Curriculum_Final"
    )
    all_aggs.append(agg_curr)
    all_episodes.append(ep_curr)
    sensitivity_rows.append(agg_curr)

    p_curr_best = os.path.join(REPO_ROOT, "results", "sac_apf_seed42", "models", "best_model.zip")
    m_curr_best = load_sb3_policy(p_curr_best, model_type="sac", device=device)
    agg_curr_b, _ = evaluate_single_controller(
        "SAC+APF (Curriculum, best_model)", "sb3_sac", m_curr_best, apf_enabled=True, k_att=1.0, k_rep=0.5, rl_action_scale=0.25,
        checkpoint_label="best_model.zip (EvalCallback)", budget_label="6.45M curriculum",
        cache_name="SACplusAPF_Curriculum"
    )
    sensitivity_rows.append(agg_curr_b)

    # 5. SAC Without APF (Seed 42, FINAL checkpoint at 6.45M + best_model.zip sensitivity row)
    p_noapf_final = os.path.join(REPO_ROOT, "results", "sac_no_apf_seed42", "models", "sac_no_apf_stage_12_seed42_20260823_200936.zip")
    m_noapf_final = load_sb3_policy(p_noapf_final, model_type="sac", device=device)
    agg_noapf, ep_noapf = evaluate_single_controller(
        "SAC Without APF (Seed 42)", "sb3_sac", m_noapf_final, apf_enabled=False, k_att=0.0, k_rep=0.0, rl_action_scale=1.0,
        checkpoint_label="final_6.45M (sac_no_apf_stage_12_seed42_20260823_200936.zip)", budget_label="6.45M curriculum (descriptive)",
        cache_name="SAC_Without_APF_Final_Seed_42"
    )
    all_aggs.append(agg_noapf)
    all_episodes.append(ep_noapf)
    sensitivity_rows.append(agg_noapf)

    p_noapf_best = os.path.join(REPO_ROOT, "results", "sac_no_apf_seed42", "models", "best_model.zip")
    m_noapf_best = load_sb3_policy(p_noapf_best, model_type="sac", device=device)
    agg_noapf_b, ep_noapf_b = evaluate_single_controller(
        "SAC Without APF (Seed 42, best_model sensitivity)", "sb3_sac", m_noapf_best, apf_enabled=False, k_att=0.0, k_rep=0.0, rl_action_scale=1.0,
        checkpoint_label="best_model.zip (EvalCallback)", budget_label="6.45M curriculum (sensitivity)",
        cache_name="SAC_Without_APF_Seed_42"
    )
    all_aggs.append(agg_noapf_b)
    all_episodes.append(ep_noapf_b)
    sensitivity_rows.append(agg_noapf_b)

    # 5b. SAC Without APF Cold-Start 700k (Seeds 101-103, Option B)
    noapf_cold_aggs = []
    for s in [101, 102, 103]:
        p_nc = os.path.join(BASE_DIR, "results", f"sac_no_apf_cold_seed{s}", "models", f"sac_no_apf_cold_700k_seed{s}.zip")
        if os.path.exists(p_nc):
            m_nc = load_sb3_policy(p_nc, model_type="sac", device=device)
            agg_nc, ep_nc = evaluate_single_controller(
                f"SAC Without APF (Cold-Start Seed {s})", "sb3_sac", m_nc, apf_enabled=False, k_att=0.0, k_rep=0.0, rl_action_scale=1.0,
                checkpoint_label=f"final_700k (sac_no_apf_cold_700k_seed{s}.zip)", budget_label="700k cold-start (descriptive)",
                cache_name=f"SAC_Without_APF_Cold700k_Seed_{s}",
            )
            all_aggs.append(agg_nc)
            all_episodes.append(ep_nc)
            noapf_cold_aggs.append(agg_nc)
    if len(noapf_cold_aggs) >= 2:
        all_aggs.append(_pool_summary(
            f"SAC Without APF ({len(noapf_cold_aggs)}-Seed Cold-Start Mean)",
            noapf_cold_aggs,
            "final_700k (seeds 101-103)",
            "700k cold-start (descriptive)",
        ))

    # 6. QMIX (Seeds 42, 43, 44, FINAL 700k)
    qmix_aggs = []
    for s in [42, 43, 44]:
        ckpt = os.path.join(REPO_ROOT, "models", "fresh_marl_checkpoints", f"qmix_stage12_coldstart_seed{s}.pt")
        agent = ContinuousQMIX(max_drones=10, device=device)
        c = torch.load(ckpt, map_location=device)
        agent.actor.load_state_dict(c["actor"])
        agent.actor.eval()
        agg_q, ep_q = evaluate_single_controller(
            f"QMIX (Seed {s})", "qmix", agent, apf_enabled=True, k_att=1.0, k_rep=0.5, rl_action_scale=0.25,
            checkpoint_label=f"final_700k (qmix_stage12_coldstart_seed{s}.pt)", budget_label="700k cold-start",
            cache_name=f"QMIX_Seed_{s}"
        )
        all_aggs.append(agg_q)
        all_episodes.append(ep_q)
        qmix_aggs.append(agg_q)
    all_aggs.append(_pool_summary("QMIX (3-Seed Mean)", qmix_aggs, "final_700k (seeds 42-44)", "700k cold-start"))

    # 7. MATD3 (Seeds 42, 43, 44, FINAL 700k)
    matd3_aggs = []
    for s in [42, 43, 44]:
        ckpt = os.path.join(REPO_ROOT, "models", "fresh_marl_checkpoints", f"matd3_stage12_coldstart_seed{s}.pt")
        agent = MATD3(max_drones=10, device=device)
        c = torch.load(ckpt, map_location=device)
        agent.actor.load_state_dict(c["actor"])
        agent.actor.eval()
        agg_m, ep_m = evaluate_single_controller(
            f"MATD3 (Seed {s})", "matd3", agent, apf_enabled=True, k_att=1.0, k_rep=0.5, rl_action_scale=0.25,
            checkpoint_label=f"final_700k (matd3_stage12_coldstart_seed{s}.pt)", budget_label="700k cold-start",
            cache_name=f"MATD3_Seed_{s}"
        )
        all_aggs.append(agg_m)
        all_episodes.append(ep_m)
        matd3_aggs.append(agg_m)
    all_aggs.append(_pool_summary("MATD3 (3-Seed Mean)", matd3_aggs, "final_700k (seeds 42-44)", "700k cold-start"))

    # 8. IPPO (Cold-Start 700k, Seeds 42, 43, 44, FINAL 700k)
    ippo_aggs = []
    ippo_ckpts = {
        42: os.path.join(REPO_ROOT, "models", "fresh_marl_checkpoints", "ippo_cold_700k_seed42.zip"),
        43: os.path.join(REPO_ROOT, "models", "fresh_marl_checkpoints", "ippo_stage12_coldstart_seed43.zip"),
        44: os.path.join(REPO_ROOT, "models", "fresh_marl_checkpoints", "ippo_stage12_coldstart_seed44.zip"),
    }
    ippo_cache_names = {
        42: "IPPO_Cold700k_Seed_42",
        43: "IPPO_Seed_43",
        44: "IPPO_Seed_44",
    }
    for s, ckpt in ippo_ckpts.items():
        m_ippo = load_sb3_policy(ckpt, model_type="ppo", policy_cls=IPPOPolicy, device=device)
        agg_i, ep_i = evaluate_single_controller(
            f"IPPO (Seed {s})", "sb3_ppo", m_ippo, apf_enabled=True, k_att=1.0, k_rep=0.5, rl_action_scale=0.25,
            checkpoint_label=f"final_700k ({os.path.basename(ckpt)})", budget_label="700k cold-start",
            cache_name=ippo_cache_names[s]
        )
        all_aggs.append(agg_i)
        all_episodes.append(ep_i)
        ippo_aggs.append(agg_i)
    all_aggs.append(_pool_summary("IPPO (3-Seed Cold-Start Mean)", ippo_aggs, "final_700k (seeds 42-44)", "700k cold-start"))

    # 9. MAPPO (Cold-Start 700k, Seed 42, FINAL 700k)
    p_mappo_cold = os.path.join(REPO_ROOT, "models", "fresh_marl_checkpoints", "mappo_cold_700k_seed42.zip")
    m_mappo_cold = load_sb3_policy(
        p_mappo_cold,
        model_type="ppo",
        policy_cls=MAPPOPolicy,
        device=device,
        policy_kwargs=dict(max_drones=10, actor_hidden=[256, 256], critic_hidden=[256, 256], log_std_init=-1.0),
    )
    agg_map, ep_map = evaluate_single_controller(
        "MAPPO (Seed 42)", "sb3_ppo", m_mappo_cold, apf_enabled=True, k_att=1.0, k_rep=0.5, rl_action_scale=0.25,
        checkpoint_label="final_700k (mappo_cold_700k_seed42.zip)", budget_label="700k cold-start",
        cache_name="MAPPO_Cold700k_Seed_42"
    )
    all_aggs.append(agg_map)
    all_episodes.append(ep_map)

    # 10. MADDPG (Seed 42, FINAL 700k)
    p_maddpg = os.path.join(REPO_ROOT, "models", "fresh_marl_checkpoints", "maddpg_stage12_coldstart_seed42.pt")
    agent_maddpg = MADDPG(max_drones=10, device=device)
    c_mad = torch.load(p_maddpg, map_location=device)
    agent_maddpg.actor.load_state_dict(c_mad["actor"])
    agent_maddpg.actor.eval()
    agg_mad, ep_mad = evaluate_single_controller(
        "MADDPG (Seed 42)", "maddpg", agent_maddpg, apf_enabled=True, k_att=1.0, k_rep=0.5, rl_action_scale=0.25,
        checkpoint_label="final_700k (maddpg_stage12_coldstart_seed42.pt)", budget_label="700k cold-start",
        cache_name="MADDPG_Seed_42"
    )
    all_aggs.append(agg_mad)
    all_episodes.append(ep_mad)

    # 11. HATRPO (Seed 42, FINAL 700k verified checkpoint if present, else fallback)
    p_hatrpo_verified = os.path.join(REPO_ROOT, "models", "fresh_marl_checkpoints", "hatrpo_cold_700k_seed42.pt")
    if os.path.exists(p_hatrpo_verified):
        agent_hatrpo = HATRPO(max_drones=10)
        agent_hatrpo.load(p_hatrpo_verified)
        agg_hat, ep_hat = evaluate_single_controller(
            "HATRPO (Seed 42)", "hatrpo", agent_hatrpo, apf_enabled=True, k_att=1.0, k_rep=0.5, rl_action_scale=0.25,
            checkpoint_label="final_700k (hatrpo_cold_700k_seed42.pt)", budget_label="700k cold-start",
            cache_name="HATRPO_Cold700k_Seed_42",
        )
    else:
        p_hatrpo = os.path.join(REPO_ROOT, "models", "test_hatrpo.pt")
        agent_hatrpo = HATRPO(max_drones=10)
        agent_hatrpo.load(p_hatrpo)
        agg_hat, ep_hat = evaluate_single_controller(
            "HATRPO (Seed 42)", "hatrpo", agent_hatrpo, apf_enabled=True, k_att=1.0, k_rep=0.5, rl_action_scale=0.25,
            checkpoint_label="test_hatrpo.pt (10-update smoke test)", budget_label="smoke-test (~2k steps)",
            cache_name="HATRPO_Seed_42",
        )
    all_aggs.append(agg_hat)
    all_episodes.append(ep_hat)

    # 12. Descriptive-only 6.45M curriculum MAPPO & IPPO (excluded from Family A)
    p_map_curr = os.path.join(REPO_ROOT, "Final Results", "mappo_seed42", "models", "best_model.zip")
    m_map_curr = load_sb3_policy(p_map_curr, model_type="ppo", policy_cls=MAPPOPolicy, device=device)
    agg_map_curr, ep_map_curr = evaluate_single_controller(
        "MAPPO (Curriculum 6.45M, Descriptive)", "sb3_ppo", m_map_curr, apf_enabled=True, k_att=1.0, k_rep=0.5, rl_action_scale=0.25,
        checkpoint_label="best_model.zip (6.45M legacy)", budget_label="6.45M curriculum (descriptive)",
        cache_name="MAPPO_Seed_42"
    )
    all_aggs.append(agg_map_curr)
    all_episodes.append(ep_map_curr)

    p_ipp_curr = os.path.join(REPO_ROOT, "Final Results", "ippo_seed42", "models", "best_model.zip")
    m_ipp_curr = load_sb3_policy(p_ipp_curr, model_type="ppo", policy_cls=IPPOPolicy, device=device)
    agg_ipp_curr, ep_ipp_curr = evaluate_single_controller(
        "IPPO (Curriculum 6.45M, Descriptive)", "sb3_ppo", m_ipp_curr, apf_enabled=True, k_att=1.0, k_rep=0.5, rl_action_scale=0.25,
        checkpoint_label="best_model.zip (6.45M legacy)", budget_label="6.45M curriculum (descriptive)",
        cache_name="IPPO_Seed_42"
    )
    all_aggs.append(agg_ipp_curr)
    all_episodes.append(ep_ipp_curr)

    # Save master summary CSV
    df_summary = pd.DataFrame(all_aggs)
    master_summary_csv = os.path.join(RESULTS_DIR, "unified_master_1000seeds_layout1.csv")
    df_summary.to_csv(master_summary_csv, index=False)
    print(f"\n{'='*100}\n[MASTER SUMMARY SAVED] -> {master_summary_csv}\n{'='*100}", flush=True)

    # Save sensitivity CSV (final vs best_model)
    df_sens = pd.DataFrame(sensitivity_rows)
    sens_csv = os.path.join(RESULTS_DIR, "checkpoint_sensitivity_final_vs_best.csv")
    df_sens.to_csv(sens_csv, index=False)
    print(f"[CHECKPOINT SENSITIVITY SAVED] -> {sens_csv}", flush=True)

    # Save combined episodes CSV
    df_all_eps = pd.concat(all_episodes, ignore_index=True)
    all_eps_csv = os.path.join(RESULTS_DIR, "unified_episodes_1000seeds_layout1.csv")
    df_all_eps.to_csv(all_eps_csv, index=False)
    print(f"[EPISODE LOGS SAVED] -> {all_eps_csv}", flush=True)

    qmix_cf = [a["CF_Quorum_Rate"] for a in qmix_aggs]
    matd3_cf = [a["CF_Quorum_Rate"] for a in matd3_aggs]
    ippo_cf = [a["CF_Quorum_Rate"] for a in ippo_aggs]
    compute_family_A_tests(df_summary, sac_5seed_aggs, qmix_cf, matd3_cf, ippo_cf, tuned_ctrl_name=tuned_ctrl_name)


def compute_family_A_tests(df_summary, sac_aggs, qmix_cf, matd3_cf, ippo_cf, tuned_ctrl_name="Pure APF (Tuned 0.50, 2.00)"):
    print("\n" + "="*100)
    print("COMPUTING PRE-REGISTERED FAMILY A HYPOTHESIS TESTS (m = 9, Holm Correction)")
    print("="*100, flush=True)

    sac_cf_seeds = np.array([a["CF_Quorum_Rate"] for a in sac_aggs])
    sac_mean = float(np.mean(sac_cf_seeds))
    sac_s = float(np.std(sac_cf_seeds, ddof=1))
    n_sac = len(sac_cf_seeds)

    comparators = [
        {"name": "Pure APF (Nominal)", "type": "single", "val": df_summary[df_summary["Controller"] == "Pure APF (Nominal)"]["CF_Quorum_Rate"].values[0]},
        {"name": tuned_ctrl_name, "type": "single", "val": df_summary[df_summary["Controller"] == tuned_ctrl_name]["CF_Quorum_Rate"].values[0]},
        {"name": "SAC+APF (Curriculum)", "type": "single", "val": df_summary[df_summary["Controller"] == "SAC+APF (Curriculum)"]["CF_Quorum_Rate"].values[0]},
        {"name": "QMIX", "type": "multi", "vals": np.array(qmix_cf)},
        {"name": "MATD3", "type": "multi", "vals": np.array(matd3_cf)},
        {"name": "IPPO", "type": "multi", "vals": np.array(ippo_cf)},
        {"name": "MAPPO (Seed 42)", "type": "single", "val": df_summary[df_summary["Controller"] == "MAPPO (Seed 42)"]["CF_Quorum_Rate"].values[0]},
        {"name": "MADDPG (Seed 42)", "type": "single", "val": df_summary[df_summary["Controller"] == "MADDPG (Seed 42)"]["CF_Quorum_Rate"].values[0]},
        {"name": "HATRPO (Seed 42)", "type": "single", "val": df_summary[df_summary["Controller"] == "HATRPO (Seed 42)"]["CF_Quorum_Rate"].values[0]},
    ]

    test_results = []
    for comp in comparators:
        c_name = comp["name"]
        if comp["type"] == "single":
            x = comp["val"]
            se_pred = sac_s * np.sqrt(1.0 + 1.0 / n_sac)
            t_stat = (x - sac_mean) / se_pred
            df_stat = n_sac - 1
            p_val = 2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=df_stat))
            test_type = "Prediction-Interval t (df=4)"
            diff_mean = x - sac_mean
        else:
            vals = comp["vals"]
            diff_mean = np.mean(vals) - sac_mean
            t_res = stats.ttest_ind(vals, sac_cf_seeds, equal_var=False)
            t_stat = float(t_res.statistic)
            p_val = float(t_res.pvalue)
            test_type = f"Welch t ({len(vals)} vs {n_sac} seeds)"

        test_results.append({
            "Comparator": c_name,
            "Comparator_CF_Quorum": comp["val"] if comp["type"] == "single" else np.mean(comp["vals"]),
            "SAC_Ref_CF_Quorum": sac_mean,
            "SAC_Ref_SD": sac_s,
            "Diff_Percentage_Points": diff_mean * 100.0,
            "Test_Type": test_type,
            "t_statistic": t_stat,
            "p_value_unadjusted": p_val,
        })

    df_tests = pd.DataFrame(test_results)
    df_tests = df_tests.sort_values("p_value_unadjusted").reset_index(drop=True)
    m = len(df_tests)
    df_tests["Holm_Rank"] = range(1, m + 1)
    df_tests["Holm_Threshold_alpha_0.05"] = [0.05 / (m - k + 1) for k in range(1, m + 1)]
    df_tests["p_value_holm_adjusted"] = np.minimum(1.0, df_tests["p_value_unadjusted"] * (m - df_tests["Holm_Rank"] + 1))

    for i in range(1, m):
        df_tests.loc[i, "p_value_holm_adjusted"] = max(df_tests.loc[i, "p_value_holm_adjusted"], df_tests.loc[i - 1, "p_value_holm_adjusted"])

    df_tests["Significant_at_0.05"] = df_tests["p_value_holm_adjusted"] < 0.05

    family_a_csv = os.path.join(RESULTS_DIR, "family_A_statistical_tests.csv")
    df_tests.to_csv(family_a_csv, index=False)
    print(f"\n[FAMILY A STATISTICAL TESTS SAVED] -> {family_a_csv}\n", flush=True)
    print(df_tests[["Comparator", "Diff_Percentage_Points", "Test_Type", "t_statistic", "p_value_unadjusted", "p_value_holm_adjusted", "Significant_at_0.05"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    run_full_unified_benchmark()
