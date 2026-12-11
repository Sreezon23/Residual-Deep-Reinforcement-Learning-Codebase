"""Phase 3: Train 5-Seed SAC Residual on Confirmed Tuned APF Gains (PREREGISTRATION_v1.md Section 2)."""

import os
import sys
import json
import argparse
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, REPO_ROOT)

from train_baseline import train_single_seed


def main():
    tuned_json = os.path.join(BASE_DIR, "results", "apf_extended_grid", "selected_tuned_apf_params.json")
    if not os.path.exists(tuned_json):
        raise FileNotFoundError(
            f"Missing {tuned_json}. Run tune_apf_grid.py first to lock (k_att*, k_rep*)."
        )

    with open(tuned_json, "r", encoding="utf-8") as f:
        meta = json.load(f)

    k_att_star = float(meta["k_att_star"])
    k_rep_star = float(meta["k_rep_star"])

    print("=" * 90)
    print(f"PHASE 3: TRAINING 5-SEED SAC RESIDUAL ON TUNED APF (k_att*={k_att_star:.2f}, k_rep*={k_rep_star:.2f})")
    print("=" * 90, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for s in [101, 102, 103, 104, 105]:
        out_dir = os.path.join(BASE_DIR, "results", f"sac_tuned_apf_seed{s}")
        final_name = f"sac_tuned_apf_cold_700k_seed{s}.zip"
        final_path = os.path.join(out_dir, "models", final_name)

        if os.path.exists(final_path):
            print(f"[SKIP] Found existing tuned-APF SAC residual Seed {s}: {final_path}", flush=True)
            continue

        print("\n" + "=" * 90)
        print(f">>> Training SAC+(Tuned APF {k_att_star:.2f}, {k_rep_star:.2f}) Seed {s} (700k steps, expert)...")
        print("=" * 90, flush=True)

        args = argparse.Namespace(
            algorithm="sac_apf",
            seed=s,
            seeds=[s],
            curriculum="no_curriculum",
            stages="12-12",
            timesteps=700_000,
            output_dir=out_dir,
            k_att=k_att_star,
            k_rep=k_rep_star,
            final_ckpt_name=final_name,
        )
        train_single_seed("sac_apf", s, args, apf_enabled=True, device=device, is_multi_seed=False)
        print(f"[DONE] Saved final checkpoint: {final_path}", flush=True)

    print("\n>>> PHASE 3 (ALL 5 TUNED-APF SAC RESIDUAL SEEDS) COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
