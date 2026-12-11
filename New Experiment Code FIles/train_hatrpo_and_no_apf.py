"""1. Trains HATRPO Seed 42 for a verified 700,000 steps cold-start on Stage 12 (difficulty="expert")."""

import os
import sys
import time
import argparse
import pandas as pd
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, REPO_ROOT)

from hatrpo import train_hatrpo
from train_baseline import train_single_seed


def run_hatrpo_700k():
    out_dir = os.path.join(REPO_ROOT, "models", "fresh_marl_checkpoints")
    log_dir = os.path.join(BASE_DIR, "results", "marl_training_logs")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    ckpt_path = os.path.join(out_dir, "hatrpo_cold_700k_seed42.pt")
    log_csv = os.path.join(log_dir, "training_hatrpo_cold_700k_seed42.csv")

    if os.path.exists(ckpt_path):
        print(f"[SKIP] Found existing 700k HATRPO checkpoint: {ckpt_path}", flush=True)
        return

    print("=" * 90)
    print(">>> Training HATRPO Cold-Start Seed 42 (700,000 steps, Stage 12, difficulty='expert')...")
    print("=" * 90, flush=True)
    t0 = time.time()
    train_hatrpo(stage=12, total_timesteps=700_000, save_path=ckpt_path, seed=42, apf_enabled=True)
    hours = (time.time() - t0) / 3600.0

    pd.DataFrame([{
        "Algorithm": "HATRPO",
        "Seed": 42,
        "Stage": 12,
        "Difficulty": "expert",
        "Total_Timesteps": 700_000,
        "APF_Enabled": True,
        "Train_Hours": hours,
        "Checkpoint": ckpt_path,
    }]).to_csv(log_csv, index=False)
    print(f"[DONE] HATRPO 700k finished in {hours:.2f}h -> {ckpt_path} (log: {log_csv})", flush=True)


def run_sac_no_apf_cold700k():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for s in [101, 102, 103]:
        out_dir = os.path.join(BASE_DIR, "results", f"sac_no_apf_cold_seed{s}")
        final_name = f"sac_no_apf_cold_700k_seed{s}.zip"
        final_path = os.path.join(out_dir, "models", final_name)

        if os.path.exists(final_path):
            print(f"[SKIP] Found existing cold-start SAC Without APF Seed {s}: {final_path}", flush=True)
            continue

        print("=" * 90)
        print(f">>> Training SAC Without APF Cold-Start Seed {s} (700,000 steps, Stage 12, expert)...")
        print("=" * 90, flush=True)
        args = argparse.Namespace(
            algorithm="sac_no_apf",
            seed=s,
            seeds=[s],
            curriculum="no_curriculum",
            stages="12-12",
            timesteps=700_000,
            output_dir=out_dir,
            k_att=1.0,
            k_rep=0.5,
            final_ckpt_name=final_name,
        )
        train_single_seed("sac_no_apf", s, args, apf_enabled=False, device=device, is_multi_seed=False)
        print(f"[DONE] Saved final checkpoint: {final_path}", flush=True)


def main():
    run_hatrpo_700k()
    run_sac_no_apf_cold700k()
    print("\n>>> PHASE 0 (HATRPO 700k + 3-Seed Cold-Start SAC Without APF) COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
