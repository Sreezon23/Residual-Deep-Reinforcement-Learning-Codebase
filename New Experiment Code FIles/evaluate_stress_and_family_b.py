"""Phase 4: Unified Final-Checkpoint Stress Suite & Pre-Registered Family B Statistical Analysis."""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, REPO_ROOT)

from drone_fire_env import DynamicFireEnv
from evaluate_benchmark import load_sb3_policy, get_collision_type, _agg_from_df, _pool_summary

START_SEED = 92000
NUM_EPISODES = 1000
RESULTS_DIR = os.path.join(BASE_DIR, "results", "eval_1000seeds")
STRESS_CACHE_DIR = os.path.join(RESULTS_DIR, "stress_cache_final")
os.makedirs(STRESS_CACHE_DIR, exist_ok=True)


def create_stress_env(k_att, k_rep, rl_action_scale, overrides):
    num_obs = int(overrides.get("num_obstacles", 40))
    dropout_p = float(overrides.get("sensor_dropout_p", 0.0))
    dropout_mode = overrides.get("sensor_dropout_mode", "stale")

    env = DynamicFireEnv(
        num_drones=6,
        num_obstacles=num_obs,
        difficulty_level="expert",
        max_steps=800,
        world_size=52.5,
        max_drones=10,
        cluster_mode=False,
        cluster_prefer_three=True,
        sensor_dropout_p=dropout_p,
        sensor_dropout_mode=dropout_mode,
        apf_enabled=True,
        k_att=float(k_att),
        k_rep=float(k_rep),
        apf_d_safe=None,
        apf_include_drone_repulsion=True,
        apf_blend_weight=1.0,
        formation_blend_weight=0.0,
        rl_action_scale=float(rl_action_scale),
        eval_continue_after_quorum=False,
        apf_respects_occlusion=True,
        seed=START_SEED,
    )
    if "col_thresh_mult" in overrides:
        env.collision_threshold *= float(overrides["col_thresh_mult"])
    if "drift_mult" in overrides:
        # Scale wind_strength so _reset_gust() preserves the multiplier across every reset()!
        env.wind_strength *= float(overrides["drift_mult"])
    return env


def eval_scenario_controller(scenario_name, ctrl_name, model_obj, k_att, k_rep, rl_action_scale, overrides, ckpt_label):
    safe_sc = scenario_name.replace(" ", "_")
    safe_ct = ctrl_name.replace(" ", "_").replace("+", "plus").replace("(", "").replace(")", "").replace(",", "_")
    cache_csv = os.path.join(STRESS_CACHE_DIR, f"{safe_sc}__{safe_ct}.csv")

    if os.path.exists(cache_csv):
        df_ep = pd.read_csv(cache_csv)
        agg = _agg_from_df(ctrl_name, df_ep, checkpoint_label=ckpt_label, budget_label=scenario_name, elapsed=0.0)
        agg["Scenario"] = scenario_name
        print(f"  [Cached] {scenario_name:28s} | {ctrl_name:36s} -> CF={agg['CF_Quorum_Rate']*100:6.2f}%, "
              f"Col={agg['Total_Collision_Rate']*100:5.2f}%, TO={agg['Timeout_Rate']*100:5.2f}%, Steps={agg['Mean_Steps']:6.2f}", flush=True)
        return agg, df_ep

    t0 = time.time()
    env = create_stress_env(k_att, k_rep, rl_action_scale, overrides)
    zero_action = np.zeros(30, dtype=np.float32)
    rows = []

    for ep in range(NUM_EPISODES):
        seed = START_SEED + ep
        obs, _ = env.reset(seed=seed)
        done = False
        truncated = False
        ep_reward = 0.0
        steps = 0

        prev_pos = env.drone_positions[:env.num_drones].copy()
        drone_arc_lengths = np.zeros(env.num_drones, dtype=np.float64)
        pairwise_min_dists = []

        while not (done or truncated):
            if model_obj is None:
                action = zero_action
            else:
                action, _ = model_obj.predict(obs, deterministic=True)
            obs, rew, done, truncated, info = env.step(action)
            ep_reward += float(rew)
            steps += 1

            curr_pos = env.drone_positions[:env.num_drones].copy()
            drone_arc_lengths += np.linalg.norm(curr_pos - prev_pos, axis=1)
            prev_pos = curr_pos

            diff_dd = curr_pos[:, None, :] - curr_pos[None, :, :]
            dist_dd = np.linalg.norm(diff_dd, axis=-1)
            np.fill_diagonal(dist_dd, 999.0)
            pairwise_min_dists.append(float(np.min(dist_dd)))

        quorum = bool(info.get("quorum_success", False))
        collision = bool(info.get("collision", False))
        col_type = get_collision_type(env) if collision else "none"
        cf_quorum = bool(quorum and not collision)
        timeout = bool(truncated and not (quorum or collision))
        drones_at_fire = int(info.get("drones_at_fire", 0))
        strict_six = bool(info.get("strict_success", drones_at_fire >= env.num_drones and not collision))

        rows.append({
            "Scenario": scenario_name,
            "Controller": ctrl_name,
            "Seed": seed,
            "Reward": ep_reward,
            "Steps": steps,
            "Simulated_Seconds": steps * 0.28,
            "Path_Arc_Length_m": float(np.mean(drone_arc_lengths)),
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

    elapsed = time.time() - t0
    df_ep = pd.DataFrame(rows)
    df_ep.to_csv(cache_csv, index=False)

    agg = _agg_from_df(ctrl_name, df_ep, checkpoint_label=ckpt_label, budget_label=scenario_name, elapsed=elapsed)
    agg["Scenario"] = scenario_name
    print(f"  [Done {elapsed:5.1f}s] {scenario_name:24s} | {ctrl_name:36s} -> CF={agg['CF_Quorum_Rate']*100:6.2f}%, "
          f"Col={agg['Total_Collision_Rate']*100:5.2f}%, TO={agg['Timeout_Rate']*100:5.2f}%, Steps={agg['Mean_Steps']:6.2f}", flush=True)
    return agg, df_ep


def mcnemar_one_sided_greater(sac_timeout_bool, apf_timeout_bool):
    """Tests H0: P(SAC timeout) <= P(APF timeout) vs H1: P(SAC timeout) > P(APF timeout)."""
    b = int(np.sum(sac_timeout_bool & (~apf_timeout_bool)))
    c = int(np.sum((~sac_timeout_bool) & apf_timeout_bool))
    if b + c == 0:
        return 1.0, b, c
    res = stats.binomtest(b, n=b + c, p=0.5, alternative="greater")
    return float(res.pvalue), b, c


def compute_family_B(ep_store, k_att_star, k_rep_star):
    print("\n" + "=" * 100)
    print("COMPUTING PRE-REGISTERED FAMILY B HYPOTHESIS TESTS (m = 3, Holm) + H2b HARM CHECK")
    print("=" * 100, flush=True)

    apf_nom_df = ep_store[("Nominal", f"Pure APF (Tuned {k_att_star:.2f}, {k_rep_star:.2f})")].sort_values("Seed").reset_index(drop=True)
    apf_nar_df = ep_store[("Narrow_Gaps_plus35pct", f"Pure APF (Tuned {k_att_star:.2f}, {k_rep_star:.2f})")].sort_values("Seed").reset_index(drop=True)
    apf_blk_df = ep_store[("Continuous_Sensory_Blackout", f"Pure APF (Tuned {k_att_star:.2f}, {k_rep_star:.2f})")].sort_values("Seed").reset_index(drop=True)

    seeds = [101, 102, 103, 104, 105]
    h1_step_diffs = []
    h1_nom_cfs = []
    h2a_cf_diffs = []
    h3_sep_diffs = []
    h3_sep_diffs_both_quorum = []

    h2b_rows = []
    h2b_to_diffs = []

    for s in seeds:
        cname = f"SAC+Tuned APF (Seed {s})"
        s_nom = ep_store[("Nominal", cname)].sort_values("Seed").reset_index(drop=True)
        s_nar = ep_store[("Narrow_Gaps_plus35pct", cname)].sort_values("Seed").reset_index(drop=True)
        s_blk = ep_store[("Continuous_Sensory_Blackout", cname)].sort_values("Seed").reset_index(drop=True)

        # H1: paired mean step difference (SAC - Tuned APF; negative means fewer steps)
        h1_step_diffs.append(float((s_nom["Steps"] - apf_nom_df["Steps"]).mean()))
        h1_nom_cfs.append(float(s_nom["CF_Quorum"].mean()))

        # H2a: Narrow gaps CF-quorum risk difference (SAC - Tuned APF; positive means higher CF-quorum)
        h2a_cf_diffs.append(float(s_nar["CF_Quorum"].astype(float).mean() - apf_nar_df["CF_Quorum"].astype(float).mean()))

        # H3: Separation margin d_ep over last 5 steps before quorum (SAC - Tuned APF; positive means wider margin)
        h3_sep_diffs.append(float((s_nom["Min_Inter_Drone_Dist_Final5_m"] - apf_nom_df["Min_Inter_Drone_Dist_Final5_m"]).mean()))
        both_q = s_nom["Quorum_Success"] & apf_nom_df["Quorum_Success"]
        h3_sep_diffs_both_quorum.append(
            float((s_nom.loc[both_q, "Min_Inter_Drone_Dist_Final5_m"] - apf_nom_df.loc[both_q, "Min_Inter_Drone_Dist_Final5_m"]).mean())
        )

        # H2b: Blackout timeout harm check
        sac_to = float(s_blk["Timeout"].mean())
        apf_to = float(apf_blk_df["Timeout"].mean())
        to_diff = sac_to - apf_to
        h2b_to_diffs.append(to_diff)
        p_mc, b_disc, c_disc = mcnemar_one_sided_greater(s_blk["Timeout"].values.astype(bool), apf_blk_df["Timeout"].values.astype(bool))
        h2b_rows.append({
            "Seed": s,
            "SAC_Blackout_Timeout_Rate": sac_to,
            "Tuned_APF_Blackout_Timeout_Rate": apf_to,
            "Timeout_Diff_Percentage_Points": to_diff * 100.0,
            "Discordant_SAC_Timeout_Only_b": b_disc,
            "Discordant_APF_Timeout_Only_c": c_disc,
            "McNemar_OneSided_p": p_mc,
            "Exceeds_1pct_Harm_Limit": bool(to_diff > 0.010),
        })

    # One-sample t-tests (df = 4) over the 5 seed differences
    t_h1, p2_h1 = stats.ttest_1samp(h1_step_diffs, 0.0)
    t_h2a, p2_h2a = stats.ttest_1samp(h2a_cf_diffs, 0.0)
    t_h3, p2_h3 = stats.ttest_1samp(h3_sep_diffs, 0.0)

    mean_nom_cf = float(np.mean(h1_nom_cfs))
    mean_h1_diff = float(np.mean(h1_step_diffs))
    mean_h2a_diff = float(np.mean(h2a_cf_diffs))
    mean_h3_diff = float(np.mean(h3_sep_diffs))

    fam_b = pd.DataFrame([
        {
            "Hypothesis": "H1 (Transit Efficiency: Steps vs Tuned APF)",
            "Mean_Paired_Diff": mean_h1_diff,
            "SD_Across_5_Seeds": float(np.std(h1_step_diffs, ddof=1)),
            "Units": "steps (negative = faster)",
            "PreRegistered_Threshold": "<= -5.0 steps AND Nominal CF-Quorum >= 99.50%",
            "Auxiliary_Guard_Value": f"Nominal CF-Quorum = {mean_nom_cf*100:.2f}%",
            "Effect_Threshold_Met": bool(mean_h1_diff <= -5.0 and mean_nom_cf >= 0.9950),
            "t_statistic_df4": float(t_h1),
            "p_value_unadjusted_twosided": float(p2_h1),
            "p_value_directional_onesided": float(stats.t.cdf(t_h1, df=4)),
        },
        {
            "Hypothesis": "H2a (Narrow Gaps +35%: CF-Quorum Risk Diff)",
            "Mean_Paired_Diff": mean_h2a_diff * 100.0,
            "SD_Across_5_Seeds": float(np.std(h2a_cf_diffs, ddof=1) * 100.0),
            "Units": "percentage points (positive = better)",
            "PreRegistered_Threshold": ">= +1.00 percentage point",
            "Auxiliary_Guard_Value": "N/A",
            "Effect_Threshold_Met": bool(mean_h2a_diff >= 0.010),
            "t_statistic_df4": float(t_h2a),
            "p_value_unadjusted_twosided": float(p2_h2a),
            "p_value_directional_onesided": float(1.0 - stats.t.cdf(t_h2a, df=4)),
        },
        {
            "Hypothesis": "H3 (Separation Margin: Final-5-Step Min Pairwise Dist)",
            "Mean_Paired_Diff": mean_h3_diff,
            "SD_Across_5_Seeds": float(np.std(h3_sep_diffs, ddof=1)),
            "Units": "metres (positive = wider margin)",
            "PreRegistered_Threshold": ">= +0.30 m",
            "Auxiliary_Guard_Value": f"Both-quorum subset diff = {np.mean(h3_sep_diffs_both_quorum):.3f} m",
            "Effect_Threshold_Met": bool(mean_h3_diff >= 0.30),
            "t_statistic_df4": float(t_h3),
            "p_value_unadjusted_twosided": float(p2_h3),
            "p_value_directional_onesided": float(1.0 - stats.t.cdf(t_h3, df=4)),
        },
    ])

    fam_b = fam_b.sort_values("p_value_unadjusted_twosided").reset_index(drop=True)
    m = len(fam_b)
    fam_b["Holm_Rank"] = range(1, m + 1)
    fam_b["p_value_holm_adjusted"] = np.minimum(1.0, fam_b["p_value_unadjusted_twosided"] * (m - fam_b["Holm_Rank"] + 1))
    for i in range(1, m):
        fam_b.loc[i, "p_value_holm_adjusted"] = max(fam_b.loc[i, "p_value_holm_adjusted"], fam_b.loc[i - 1, "p_value_holm_adjusted"])
    fam_b["Reject_H0"] = (fam_b["p_value_holm_adjusted"] < 0.05) & fam_b["Effect_Threshold_Met"]

    # H2b summary row
    mean_to_diff = float(np.mean(h2b_to_diffs))
    h2b_violated = bool(mean_to_diff > 0.010)
    h2b_df = pd.DataFrame(h2b_rows)
    h2b_df.loc[len(h2b_df)] = {
        "Seed": "5-Seed Mean",
        "SAC_Blackout_Timeout_Rate": float(np.mean([r["SAC_Blackout_Timeout_Rate"] for r in h2b_rows])),
        "Tuned_APF_Blackout_Timeout_Rate": float(apf_blk_df["Timeout"].mean()),
        "Timeout_Diff_Percentage_Points": mean_to_diff * 100.0,
        "Discordant_SAC_Timeout_Only_b": np.nan,
        "Discordant_APF_Timeout_Only_c": np.nan,
        "McNemar_OneSided_p": float(stats.ttest_1samp(h2b_to_diffs, 0.0).pvalue),
        "Exceeds_1pct_Harm_Limit": h2b_violated,
    }

    residual_adds_value = bool(fam_b["Reject_H0"].any() and (not h2b_violated))
    fam_b["Overall_Residual_Adds_Value"] = residual_adds_value

    fam_b_csv = os.path.join(RESULTS_DIR, "family_B_statistical_tests.csv")
    h2b_csv = os.path.join(RESULTS_DIR, "family_B_harm_check_H2b.csv")
    fam_b.to_csv(fam_b_csv, index=False)
    h2b_df.to_csv(h2b_csv, index=False)

    print(f"\n[SAVED] Family B Tests -> {fam_b_csv}")
    print(fam_b[["Hypothesis", "Mean_Paired_Diff", "Units", "t_statistic_df4", "p_value_holm_adjusted", "Effect_Threshold_Met", "Reject_H0"]].to_string(index=False))
    print(f"\n[SAVED] H2b Blackout Harm Check -> {h2b_csv}")
    print(h2b_df.to_string(index=False))
    print(f"\n>>> PRE-REGISTERED VERDICT ('Residual adds value'): {residual_adds_value}", flush=True)


def main():
    tuned_json = os.path.join(BASE_DIR, "results", "apf_extended_grid", "selected_tuned_apf_params.json")
    if not os.path.exists(tuned_json):
        raise FileNotFoundError(f"Missing {tuned_json}. Run tune_apf_grid.py first.")
    with open(tuned_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    k_att_star = float(meta["k_att_star"])
    k_rep_star = float(meta["k_rep_star"])

    device = "cpu"
    sac_nom_ckpts = {
        101: "sac_apf_stage_12_seed101_20261115_231237.zip",
        102: "sac_apf_stage_12_seed102_20261116_001131.zip",
        103: "sac_apf_stage_12_seed103_20261116_011159.zip",
        104: "sac_apf_stage_12_seed104_20261116_020841.zip",
        105: "sac_apf_stage_12_seed105_20261116_030547.zip",
    }
    sac_nom_models = {}
    sac_tnd_models = {}
    for s in [101, 102, 103, 104, 105]:
        p_nom = os.path.join(BASE_DIR, "results", f"sac_apf_seed{s}", "models", sac_nom_ckpts[s])
        sac_nom_models[s] = load_sb3_policy(p_nom, model_type="sac", device=device)

        p_tnd = os.path.join(BASE_DIR, "results", f"sac_tuned_apf_seed{s}", "models", f"sac_tuned_apf_cold_700k_seed{s}.zip")
        if not os.path.exists(p_tnd):
            raise FileNotFoundError(f"Missing {p_tnd}. Run train_sac_tuned_apf.py first.")
        sac_tnd_models[s] = load_sb3_policy(p_tnd, model_type="sac", device=device)

    scenarios = {
        "Nominal": {},
        "Dense_Clutter_60obs": {"num_obstacles": 60},
        "Narrow_Gaps_plus35pct": {"col_thresh_mult": 1.35},
        "Continuous_Sensory_Blackout": {"sensor_dropout_p": 0.20, "sensor_dropout_mode": "blackout"},
        "Fire_Drift_3x": {"drift_mult": 3.0},
        "Fire_Drift_10x": {"drift_mult": 10.0},
        "Fire_Drift_20x": {"drift_mult": 20.0},
    }

    master_stress_rows = []
    ep_store = {}
    tuned_apf_name = f"Pure APF (Tuned {k_att_star:.2f}, {k_rep_star:.2f})"

    for sc_name, overrides in scenarios.items():
        print("\n" + "=" * 95)
        print(f">>> SCENARIO: {sc_name}")
        print("=" * 95, flush=True)

        # 1. Pure APF (Nominal)
        a_nom, df_nom = eval_scenario_controller(sc_name, "Pure APF (Nominal)", None, 1.0, 0.5, 0.0, overrides, "analytic (1.0, 0.5)")
        master_stress_rows.append(a_nom)
        ep_store[(sc_name, "Pure APF (Nominal)")] = df_nom

        # 2. Pure APF (Tuned)
        a_tnd, df_tnd = eval_scenario_controller(sc_name, tuned_apf_name, None, k_att_star, k_rep_star, 0.0, overrides, f"analytic ({k_att_star:.2f}, {k_rep_star:.2f})")
        master_stress_rows.append(a_tnd)
        ep_store[(sc_name, tuned_apf_name)] = df_tnd

        # 3. SAC+Nominal APF (Seeds 101-105, FINAL 700k)
        nom_seed_aggs = []
        for s in [101, 102, 103, 104, 105]:
            cname = f"SAC+Nominal APF (Seed {s})"
            a_s, df_s = eval_scenario_controller(sc_name, cname, sac_nom_models[s], 1.0, 0.5, 0.25, overrides, f"final_700k ({sac_nom_ckpts[s]})")
            master_stress_rows.append(a_s)
            nom_seed_aggs.append(a_s)
            ep_store[(sc_name, cname)] = df_s
        p_nom_pool = _pool_summary("SAC+Nominal APF (5-Seed Mean)", nom_seed_aggs, "final_700k (seeds 101-105)", sc_name)
        p_nom_pool["Scenario"] = sc_name
        master_stress_rows.append(p_nom_pool)

        # 4. SAC+Tuned APF (Seeds 101-105, FINAL 700k)
        tnd_seed_aggs = []
        for s in [101, 102, 103, 104, 105]:
            cname = f"SAC+Tuned APF (Seed {s})"
            a_s, df_s = eval_scenario_controller(sc_name, cname, sac_tnd_models[s], k_att_star, k_rep_star, 0.25, overrides, f"final_700k (sac_tuned_apf_cold_700k_seed{s}.zip)")
            master_stress_rows.append(a_s)
            tnd_seed_aggs.append(a_s)
            ep_store[(sc_name, cname)] = df_s
        p_tnd_pool = _pool_summary("SAC+Tuned APF (5-Seed Mean)", tnd_seed_aggs, "final_700k (seeds 101-105)", sc_name)
        p_tnd_pool["Scenario"] = sc_name
        master_stress_rows.append(p_tnd_pool)

    stress_df = pd.DataFrame(master_stress_rows)
    cols_order = ["Scenario"] + [c for c in stress_df.columns if c != "Scenario"]
    stress_df = stress_df[cols_order]
    stress_csv = os.path.join(RESULTS_DIR, "stress_suite_final_checkpoints_master.csv")
    stress_df.to_csv(stress_csv, index=False)
    print(f"\n[SAVED] Master Final-Checkpoint Stress Suite CSV -> {stress_csv}", flush=True)

    # Save dedicated Nominal comparison table (Nominal APF vs Tuned APF vs SAC+Nominal vs SAC+Tuned)
    nom_sub = stress_df[stress_df["Scenario"] == "Nominal"].copy()
    nom_csv = os.path.join(RESULTS_DIR, "nominal_vs_tuned_residual_summary.csv")
    nom_sub.to_csv(nom_csv, index=False)
    print(f"[SAVED] Nominal vs Tuned Residual Summary CSV -> {nom_csv}", flush=True)

    # Run Family B statistical synthesis
    compute_family_B(ep_store, k_att_star, k_rep_star)


if __name__ == "__main__":
    main()
