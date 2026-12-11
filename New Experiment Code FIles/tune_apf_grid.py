"""Phase 1: Pre-Registered Extended APF Grid Sweep (PREREGISTRATION_v1.md Section 1)."""

import os
import sys
import json
import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, REPO_ROOT)

from drone_fire_env import DynamicFireEnv

TUNING_START = 80000
TUNING_EPISODES = 500
EVAL_START = 92000
EVAL_EPISODES = 1000

OUT_DIR = os.path.join(BASE_DIR, "results", "apf_extended_grid")
CELL_CACHE_DIR = os.path.join(OUT_DIR, "cell_cache")
os.makedirs(CELL_CACHE_DIR, exist_ok=True)

# Pre-registered initial grid and deterministic 2-step expansion candidates per axis
INITIAL_K_ATT = [0.20, 0.35, 0.50, 0.70]
K_ATT_LOWER_STEPS = [0.12, 0.08]
K_ATT_UPPER_STEPS = [0.90, 1.15]

INITIAL_K_REP = [1.50, 2.00, 3.00, 4.00]
K_REP_LOWER_STEPS = [1.00, 0.75]
K_REP_UPPER_STEPS = [5.00, 6.50]


def get_collision_type(env):
    thresh = max(1e-8, env.collision_threshold)
    for i in range(env.num_drones):
        for j in range(i + 1, env.num_drones):
            if np.linalg.norm(env.drone_positions[i] - env.drone_positions[j]) < thresh:
                return "drone_drone"
    return "obstacle"


def evaluate_apf_config(k_att, k_rep, start_seed, num_episodes, cache_prefix="tune500"):
    cache_file = os.path.join(CELL_CACHE_DIR, f"{cache_prefix}_katt_{k_att:.2f}_krep_{k_rep:.2f}.csv")
    if os.path.exists(cache_file):
        df = pd.read_csv(cache_file)
    else:
        t0 = time.time()
        env = DynamicFireEnv(
            num_drones=6,
            num_obstacles=40,
            difficulty_level="expert",
            max_steps=800,
            world_size=52.5,
            max_drones=10,
            cluster_mode=False,
            cluster_prefer_three=True,
            apf_enabled=True,
            k_att=float(k_att),
            k_rep=float(k_rep),
            apf_d_safe=None,
            apf_include_drone_repulsion=True,
            apf_blend_weight=1.0,
            formation_blend_weight=0.0,
            rl_action_scale=0.0,
            eval_continue_after_quorum=False,
            seed=start_seed,
        )
        zero_action = np.zeros(30, dtype=np.float32)
        rows = []

        for ep in range(num_episodes):
            seed = start_seed + ep
            obs, _ = env.reset(seed=seed)
            done = False
            truncated = False
            ep_reward = 0.0
            steps = 0

            prev_pos = env.drone_positions[:env.num_drones].copy()
            drone_arc_lengths = np.zeros(env.num_drones, dtype=np.float64)
            pairwise_min_dists = []
            overall_clearances = []

            while not (done or truncated):
                obs, rew, done, truncated, info = env.step(zero_action)
                ep_reward += float(rew)
                steps += 1

                curr_pos = env.drone_positions[:env.num_drones].copy()
                drone_arc_lengths += np.linalg.norm(curr_pos - prev_pos, axis=1)
                prev_pos = curr_pos

                # Minimum inter-drone distance
                diff_dd = curr_pos[:, None, :] - curr_pos[None, :, :]
                dist_dd = np.linalg.norm(diff_dd, axis=-1)
                np.fill_diagonal(dist_dd, 999.0)
                min_dd = float(np.min(dist_dd))
                pairwise_min_dists.append(min_dd)

                # Minimum drone-obstacle distance
                if env.dynamic_obstacles is not None and len(env.dynamic_obstacles) > 0:
                    diff_do = curr_pos[:, None, :] - env.dynamic_obstacles[None, :, :]
                    min_do = float(np.min(np.linalg.norm(diff_do, axis=-1)))
                else:
                    min_do = 999.0
                overall_clearances.append(min(min_dd, min_do))

            quorum = bool(info.get("quorum_success", False))
            collision = bool(info.get("collision", False))
            col_type = get_collision_type(env) if collision else "none"
            cf_quorum = bool(quorum and not collision)
            timeout = bool(truncated and not (quorum or collision))
            drones_at_fire = int(info.get("drones_at_fire", 0))
            strict_six = bool(info.get("strict_success", drones_at_fire >= env.num_drones and not collision))

            rows.append({
                "Seed": seed,
                "Reward": ep_reward,
                "Steps": steps,
                "Simulated_Seconds": steps * 0.28,
                "Path_Arc_Length_m": float(np.mean(drone_arc_lengths)),
                "Min_Clearance_All_m": float(np.min(overall_clearances)) if overall_clearances else 0.0,
                "Min_Inter_Drone_Dist_Final5_m": float(np.min(pairwise_min_dists[-5:])) if pairwise_min_dists else 0.0,
                "Min_Inter_Drone_Dist_Overall_m": float(np.min(pairwise_min_dists)) if pairwise_min_dists else 0.0,
                "Quorum_Success": quorum,
                "Collision": collision,
                "Drone_Drone_Collision": col_type == "drone_drone",
                "Obstacle_Collision": col_type == "obstacle",
                "CF_Quorum": cf_quorum,
                "Timeout": timeout,
                "Strict_Six_Arrival": strict_six,
            })

        df = pd.DataFrame(rows)
        df.to_csv(cache_file, index=False)
        elapsed = time.time() - t0
        print(f"  [Grid {cache_prefix}] k_att={k_att:.2f}, k_rep={k_rep:.2f} ({elapsed:.1f}s) -> "
              f"CF={df['CF_Quorum'].mean()*100:.2f}% | Steps={df['Steps'].mean():.2f} | "
              f"Clearance={df['Min_Clearance_All_m'].mean():.3f}m | Rew={df['Reward'].mean():.2f}", flush=True)

    summary = {
        "k_att": round(float(k_att), 4),
        "k_rep": round(float(k_rep), 4),
        "Episodes": len(df),
        "CF_Quorum_Rate": float(df["CF_Quorum"].mean()),
        "Quorum_Rate": float(df["Quorum_Success"].mean()),
        "Total_Collision_Rate": float(df["Collision"].mean()),
        "Drone_Drone_Collision_Rate": float(df["Drone_Drone_Collision"].mean()),
        "Obstacle_Collision_Rate": float(df["Obstacle_Collision"].mean()),
        "Timeout_Rate": float(df["Timeout"].mean()),
        "Mean_Steps": float(df["Steps"].mean()),
        "Std_Steps": float(df["Steps"].std(ddof=1)),
        "Mean_Arc_Length_m": float(df["Path_Arc_Length_m"].mean()),
        "Mean_Min_Clearance_m": float(df["Min_Clearance_All_m"].mean()),
        "Mean_Min_Dist_Final5_m": float(df["Min_Inter_Drone_Dist_Final5_m"].mean()),
        "Mean_Reward": float(df["Reward"].mean()),
    }
    return summary, df


def select_best_row(grid_df):
    """Pre-registered tie-break hierarchy (PREREGISTRATION_v1.md Section 1):."""
    ranked = grid_df.sort_values(
        by=["CF_Quorum_Rate", "Mean_Steps", "Mean_Min_Clearance_m", "Mean_Reward"],
        ascending=[False, True, False, False],
    ).reset_index(drop=True)
    return ranked.iloc[0].to_dict(), ranked


def main():
    print("=" * 90)
    print("PHASE 1: PRE-REGISTERED EXTENDED APF TUNING GRID (500 SEEDS: 80000..80499)")
    print("=" * 90, flush=True)

    k_att_vals = sorted(INITIAL_K_ATT)
    k_rep_vals = sorted(INITIAL_K_REP)
    att_low_idx, att_high_idx = 0, 0
    rep_low_idx, rep_high_idx = 0, 0

    evaluated_map = {}
    expansion_log = []

    iteration = 0
    while True:
        iteration += 1
        print(f"\n--- Grid Iteration {iteration}: k_att={k_att_vals} x k_rep={k_rep_vals} ---", flush=True)
        for ka in k_att_vals:
            for kr in k_rep_vals:
                key = (round(ka, 4), round(kr, 4))
                if key not in evaluated_map:
                    summary, _ = evaluate_apf_config(ka, kr, TUNING_START, TUNING_EPISODES, cache_prefix="tune500")
                    evaluated_map[key] = summary

        cur_df = pd.DataFrame([evaluated_map[(round(ka, 4), round(kr, 4))] for ka in k_att_vals for kr in k_rep_vals])
        best, ranked_df = select_best_row(cur_df)
        b_ka, b_kr = best["k_att"], best["k_rep"]

        on_att_min = np.isclose(b_ka, min(k_att_vals))
        on_att_max = np.isclose(b_ka, max(k_att_vals))
        on_rep_min = np.isclose(b_kr, min(k_rep_vals))
        on_rep_max = np.isclose(b_kr, max(k_rep_vals))

        expanded = False
        reasons = []
        if on_att_min and att_low_idx < len(K_ATT_LOWER_STEPS):
            new_v = K_ATT_LOWER_STEPS[att_low_idx]
            att_low_idx += 1
            k_att_vals = sorted(k_att_vals + [new_v])
            expanded = True
            reasons.append(f"k_att on lower edge -> added {new_v}")
        if on_att_max and att_high_idx < len(K_ATT_UPPER_STEPS):
            new_v = K_ATT_UPPER_STEPS[att_high_idx]
            att_high_idx += 1
            k_att_vals = sorted(k_att_vals + [new_v])
            expanded = True
            reasons.append(f"k_att on upper edge -> added {new_v}")
        if on_rep_min and rep_low_idx < len(K_REP_LOWER_STEPS):
            new_v = K_REP_LOWER_STEPS[rep_low_idx]
            rep_low_idx += 1
            k_rep_vals = sorted(k_rep_vals + [new_v])
            expanded = True
            reasons.append(f"k_rep on lower edge -> added {new_v}")
        if on_rep_max and rep_high_idx < len(K_REP_UPPER_STEPS):
            new_v = K_REP_UPPER_STEPS[rep_high_idx]
            rep_high_idx += 1
            k_rep_vals = sorted(k_rep_vals + [new_v])
            expanded = True
            reasons.append(f"k_rep on upper edge -> added {new_v}")

        still_on_edge = bool(on_att_min or on_att_max or on_rep_min or on_rep_max)
        expansion_log.append({
            "iteration": iteration,
            "k_att_grid": list(k_att_vals),
            "k_rep_grid": list(k_rep_vals),
            "best_k_att": b_ka,
            "best_k_rep": b_kr,
            "best_cf_quorum": best["CF_Quorum_Rate"],
            "best_mean_steps": best["Mean_Steps"],
            "best_clearance_m": best["Mean_Min_Clearance_m"],
            "on_edge": still_on_edge,
            "expanded": expanded,
            "expansion_notes": "; ".join(reasons) if reasons else ("Interior optimum confirmed" if not still_on_edge else "Edge cap (2 steps) reached"),
        })
        print(f"Iteration {iteration} Best: k_att={b_ka:.2f}, k_rep={b_kr:.2f} | "
              f"CF={best['CF_Quorum_Rate']*100:.2f}%, Steps={best['Mean_Steps']:.2f} | "
              f"{expansion_log[-1]['expansion_notes']}", flush=True)

        if not expanded:
            break

    _, final_ranked = select_best_row(pd.DataFrame(list(evaluated_map.values())))
    grid_csv = os.path.join(OUT_DIR, "apf_extended_tuning_grid_500seeds.csv")
    final_ranked.to_csv(grid_csv, index=False)

    best_final = final_ranked.iloc[0].to_dict()
    k_att_star = float(best_final["k_att"])
    k_rep_star = float(best_final["k_rep"])

    # Evaluate selected (k_att*, k_rep*) on 1,000 held-out evaluation seeds (92000..92999)
    print("\n" + "=" * 90)
    print(f"EVALUATING SELECTED OPTIMUM (k_att*={k_att_star:.2f}, k_rep*={k_rep_star:.2f}) ON 1,000 HELD-OUT SEEDS")
    print("=" * 90, flush=True)
    eval_summary, eval_df = evaluate_apf_config(k_att_star, k_rep_star, EVAL_START, EVAL_EPISODES, cache_prefix="eval1000")

    # Also save into unified checkpoint cache so Step 2 & Phase 4 reuse it automatically
    eval_cache_dir = os.path.join(BASE_DIR, "results", "eval_1000seeds", "checkpoint_evals_layout1")
    os.makedirs(eval_cache_dir, exist_ok=True)
    eval_df_copy = eval_df.copy()
    eval_df_copy.insert(0, "Controller", f"Pure APF (Tuned {k_att_star:.2f}, {k_rep_star:.2f})")
    eval_df_copy.to_csv(
        os.path.join(eval_cache_dir, f"episodes_Pure_APF_Tuned_{k_att_star:.2f}__{k_rep_star:.2f}.csv"),
        index=False,
    )

    meta = {
        "k_att_star": k_att_star,
        "k_rep_star": k_rep_star,
        "on_grid_edge_after_cap": expansion_log[-1]["on_edge"],
        "tuning_summary_500seeds": best_final,
        "heldout_eval_1000seeds": eval_summary,
        "expansion_log": expansion_log,
    }
    meta_path = os.path.join(OUT_DIR, "selected_tuned_apf_params.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[SAVED] Extended Grid CSV -> {grid_csv}")
    print(f"[SAVED] Selected Tuned Params JSON -> {meta_path}")
    print(f"[RESULT] Held-out 1,000-seed CF-Quorum: {eval_summary['CF_Quorum_Rate']*100:.2f}%, "
          f"Steps: {eval_summary['Mean_Steps']:.2f}, Path: {eval_summary['Mean_Arc_Length_m']:.2f}m, "
          f"Reward: {eval_summary['Mean_Reward']:.2f}", flush=True)


if __name__ == "__main__":
    main()
