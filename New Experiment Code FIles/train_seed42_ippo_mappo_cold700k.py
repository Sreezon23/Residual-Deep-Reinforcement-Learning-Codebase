"""Train IPPO Seed 42 and MAPPO Seed 42 cold-start (700k steps, Stage 12, difficulty="expert")."""

import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, REPO_ROOT)

from run_overnight_baselines_item3 import train_ippo_coldstart, train_mappo_coldstart


def main():
    out_dir = os.path.join(REPO_ROOT, "models", "fresh_marl_checkpoints")
    os.makedirs(out_dir, exist_ok=True)

    p_ippo = os.path.join(out_dir, "ippo_cold_700k_seed42.zip")
    t0 = time.time()
    print(f">>> Starting IPPO Cold-Start Seed 42 (700k, expert) -> {p_ippo}", flush=True)
    train_ippo_coldstart(stage=12, total_timesteps=700_000, save_path=p_ippo, seed=42, apf_enabled=True)
    print(f">>> [DONE] IPPO Seed 42 finished in {(time.time() - t0) / 60:.1f} min", flush=True)

    p_mappo = os.path.join(out_dir, "mappo_cold_700k_seed42.zip")
    t1 = time.time()
    print(f">>> Starting MAPPO Cold-Start Seed 42 (700k, expert) -> {p_mappo}", flush=True)
    train_mappo_coldstart(stage=12, total_timesteps=700_000, save_path=p_mappo, seed=42, apf_enabled=True)
    print(f">>> [DONE] MAPPO Seed 42 finished in {(time.time() - t1) / 60:.1f} min", flush=True)

    print(">>> ALL RETRAINING COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
