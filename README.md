# Residual Deep Reinforcement Learning versus Tuned Artificial Potential Fields for Multi-UAV Fire Response

Experiment source code, pre-registration protocol, amendments, and episode-level evaluation logs for:

> **Residual Deep Reinforcement Learning versus Tuned Artificial Potential Fields for Multi-UAV Fire Response: An Empirical Benchmark**

## Repository Structure

- `New Experiment Code FIles/` — Simulation environment, MARL baselines, training/evaluation scripts, statistical tests, figure generation, and CSV evaluation logs under `results/` (large binary model checkpoints `.pt`/`.zip` are omitted from git).
  - `drone_fire_env.py` — 6-drone, 40-obstacle 3D fire-response environment with APF + bounded residual action interface.
  - `hatrpo.py`, `maddpg.py`, `mappo_policy.py`, `matd3.py`, `qmix.py` — Multi-agent RL baseline policies and trainers.
  - `train_hatrpo_and_no_apf.py` — 700k cold-start HATRPO and SAC-without-APF training runs.
  - `tune_apf_grid.py` — 16-setting extended APF gain sweep (`k_att` × `k_rep`) on 500 disjoint tuning seeds (`80000–80499`).
  - `evaluate_benchmark.py` — Unified 1,000-seed (`92000–92999`) held-out Stage-12 evaluation and Family A Holm-corrected tests.
  - `train_sac_tuned_apf.py` — 5-seed (`101–105`) SAC residual training on top of the tuned APF (`k_att=0.50, k_rep=2.00`).
  - `evaluate_stress_and_family_b.py` — Final-checkpoint stress suite (1,000 seeds per scenario) and Family B (`H1`, `H2a`, `H2b`, `H3`) confirmatory tests.
  - `generate_figures.py` — Generates the result figures from the CSV logs.

## Environment Setup

```bash
cd "New Experiment Code FIles"
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# Linux/macOS: source venv/bin/activate
pip install torch gymnasium stable-baselines3 numpy pandas scipy matplotlib
```

## How to Run

All scripts are run from inside `New Experiment Code FIles/`:

1. **Extended APF gain sweep (500 tuning seeds `80000–80499`):**
   ```bash
   python tune_apf_grid.py
   ```
2. **Cold-start HATRPO & SAC-without-APF (700k steps):**
   ```bash
   python train_hatrpo_and_no_apf.py
   ```
3. **Train 5-seed SAC residual on tuned APF (`k_att=0.50, k_rep=2.00`):**
   ```bash
   python train_sac_tuned_apf.py
   ```
4. **Held-out 1,000-seed Stage-12 evaluation & Family A statistical tests:**
   ```bash
   python evaluate_benchmark.py
   ```
5. **Stress suite & Family B confirmatory tests:**
   ```bash
   python evaluate_stress_and_family_b.py
   ```
6. **Regenerate result figures from CSV logs:**
   ```bash
   python generate_figures.py
   ```

## Evaluation Logs

All episode-level and summary CSV/JSON outputs are stored under `New Experiment Code FIles/results/`, including:
- `results/apf_extended_grid/apf_extended_tuning_grid_500seeds.csv`
- `results/eval_1000seeds/unified_master_1000seeds_layout1.csv`
- `results/eval_1000seeds/family_A_statistical_tests.csv`
- `results/eval_1000seeds/stress_suite_final_checkpoints_master.csv`
- `results/eval_1000seeds/family_B_confirmatory_tests.csv`
