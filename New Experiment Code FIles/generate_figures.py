"""Generate publication-grade figures for the revised manuscript from verified CSVs:."""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)

OUT_DIRS = [
    os.path.join(REPO_ROOT, "Autonomous_Multi-Agent_Fire_Suppression_flattened"),
    os.path.join(REPO_ROOT, "Thesis Paper"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_all(fig, filename):
    for d in OUT_DIRS:
        os.makedirs(d, exist_ok=True)
        out_path = os.path.join(d, filename)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"[SAVED] {out_path}")
    plt.close(fig)


def make_fig2():
    csv_path = os.path.join(REPO_ROOT, "Final Results", "sac_apf_seed42", "training_sac_apf_seed42_20260825_095404.csv")
    df = pd.read_csv(csv_path)

    stages = df["Stage"].values
    mean_r = df["Avg_Training_Reward"].values
    std_r = df["Std_Training_Reward"].values
    max_r = df["Max_Training_Reward"].values

    fig, ax = plt.subplots(figsize=(7.6, 4.2))

    # Shaded difficulty regimes
    regimes = [
        (0.6, 3.5, "#eef6fc", "Easy\n(2-3 drones)"),
        (3.5, 6.5, "#f0f9f0", "Medium\n(3-5 drones)"),
        (6.5, 11.5, "#fff8eb", "Hard\n(5-6 drones)"),
        (11.5, 12.4, "#fdf0f0", "Expert\n(6D, 40 obs)"),
    ]
    for x0, x1, color, label in regimes:
        ax.axvspan(x0, x1, color=color, alpha=0.85, zorder=0)
        ax.text((x0 + x1) / 2, 15, label, ha="center", va="bottom", fontsize=8, color="#444444")

    ax.fill_between(stages, mean_r - std_r, mean_r + std_r, color="#1f77b4", alpha=0.22, label=r"Mean $\pm$ 1 SD (final 100 eps)")
    ax.plot(stages, mean_r, marker="o", linewidth=2.2, color="#1f77b4", label="Mean training return (SAC+APF)")
    ax.plot(stages, max_r, marker="^", linestyle="--", linewidth=1.6, color="#d62728", label="Max training return (final 100 eps)")

    ax.axvline(7.5, color="#666666", linestyle=":", linewidth=1.1)
    ax.text(7.6, 560, "6 drones begin\n(Stage 8)", fontsize=8, color="#444444", va="top")

    ax.set_xticks(stages)
    ax.set_xlim(0.6, 12.4)
    ax.set_ylim(-5, 645)
    ax.set_xlabel("Curriculum Stage")
    ax.set_ylabel("Episode Return (Final 100 Logged Episodes)")
    ax.set_title("SAC+APF Twelve-Stage Curriculum Training Progression (Seed 42, 6.45M Steps)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    save_all(fig, "fig2_curriculum_training_progression.png")


def make_fig_cf_quorum():
    master_csv = os.path.join(BASE_DIR, "results", "eval_1000seeds", "unified_master_1000seeds_layout1.csv")
    nom_tnd_csv = os.path.join(BASE_DIR, "results", "eval_1000seeds", "nominal_vs_tuned_residual_summary.csv")
    df_m = pd.read_csv(master_csv)
    df_nt = pd.read_csv(nom_tnd_csv)

    def get_rate(df, ctrl):
        return float(df.loc[df["Controller"] == ctrl, "CF_Quorum_Rate"].iloc[0]) * 100.0

    groups = [
        ("Pure APF\nTuned\n(0.5, 2.0)", [get_rate(df_m, "Pure APF (Tuned 0.50, 2.00)")], "#2ca02c", "Analytic"),
        ("SAC+Tuned\nAPF\n(N=5, 700k)", [get_rate(df_nt, f"SAC+Tuned APF (Seed {s})") for s in [101, 102, 103, 104, 105]], "#17becf", "Tuned Residual"),
        ("HATRPO\n(N=1,\n700k)", [get_rate(df_m, "HATRPO (Seed 42)")], "#9467bd", "Nominal Residual"),
        ("QMIX\n(N=3,\n700k)", [get_rate(df_m, f"QMIX (Seed {s})") for s in [42, 43, 44]], "#8c564b", "Nominal Residual"),
        ("MADDPG\n(N=1,\n700k)", [get_rate(df_m, "MADDPG (Seed 42)")], "#e377c2", "Nominal Residual"),
        ("MATD3\n(N=3,\n700k)", [get_rate(df_m, f"MATD3 (Seed {s})") for s in [42, 43, 44]], "#bcbd22", "Nominal Residual"),
        ("MAPPO\n(N=1,\n700k)", [get_rate(df_m, "MAPPO (Seed 42)")], "#ff7f0e", "Nominal Residual"),
        ("SAC+APF\n(N=5,\n700k)", [get_rate(df_m, f"SAC+APF (Seed {s})") for s in [101, 102, 103, 104, 105]], "#1f77b4", "Nominal Residual"),
        ("IPPO\n(N=3,\n700k)", [get_rate(df_m, f"IPPO (Seed {s})") for s in [42, 43, 44]], "#7f7f7f", "Nominal Residual"),
        ("Pure APF\nNominal\n(1.0, 0.5)", [get_rate(df_m, "Pure APF (Nominal)")], "#d62728", "Analytic"),
        ("SAC\nNo-APF\n(N=3, 700k)", [get_rate(df_m, f"SAC Without APF (Cold-Start Seed {s})") for s in [101, 102, 103]], "#444444", "No APF"),
    ]

    labels = [g[0] for g in groups]
    means = [float(np.mean(g[1])) for g in groups]
    sds = [float(np.std(g[1], ddof=1)) if len(g[1]) > 1 else 0.0 for g in groups]
    colors = [g[2] for g in groups]

    fig, ax = plt.subplots(figsize=(9.8, 3.8))
    x = np.arange(len(groups))

    bars = ax.bar(x, means, yerr=sds, capsize=4, width=0.60, color=colors, alpha=0.82, edgecolor="#222222", linewidth=0.7, zorder=2)

    for idx, (_, vals, _, _) in enumerate(groups):
        if len(vals) > 1:
            offsets = np.linspace(-0.14, 0.14, len(vals))
            ax.scatter(x[idx] + offsets, vals, color="#111111", s=22, zorder=4)
        ax.text(x[idx], means[idx] + sds[idx] + 1.8, f"{means[idx]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    l_nom = ax.axhline(69.9, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.75)
    l_tnd = ax.axhline(99.9, color="#2ca02c", linestyle=":", linewidth=1.2, alpha=0.85)

    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], color="#111111", marker="_", markersize=8, markeredgewidth=1.4, linewidth=1.2, label=r"$\pm 1$ SD (error bar)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#111111", markersize=5.5, label="Individual seed run"),
        l_nom,
        l_tnd,
    ]
    legend_labels = [
        r"$\pm 1$ SD (error bar)",
        "Individual seed run",
        "Nominal APF (69.9%)",
        "Tuned APF (99.9%)",
    ]

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6, rotation=0, ha="center")
    ax.set_ylim(0, 113)
    ax.set_ylabel("CF-Quorum Success (%)")
    ax.set_title("Held-Out Stage-12 Performance by Controller (1,000 Seeds: 92000–92999)", pad=26)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=4,
        fontsize=7.6,
        frameon=True,
        framealpha=0.92,
        columnspacing=1.0,
        handletextpad=0.4,
    )

    save_all(fig, "fig_cf_quorum_by_controller.png")


def make_fig_speed_safety_frontier():
    grid_csv = os.path.join(BASE_DIR, "results", "apf_extended_grid", "apf_extended_tuning_grid_500seeds.csv")
    master_csv = os.path.join(BASE_DIR, "results", "eval_1000seeds", "unified_master_1000seeds_layout1.csv")
    df_g = pd.read_csv(grid_csv)
    df_m = pd.read_csv(master_csv)

    nom_row = df_m[df_m["Controller"] == "Pure APF (Nominal)"].iloc[0]

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    palette = {0.20: "#7f7f7f", 0.35: "#9467bd", 0.50: "#2ca02c", 0.70: "#ff7f0e"}

    for ka, grp in df_g.groupby("k_att"):
        ax.scatter(
            grp["Mean_Steps"],
            grp["CF_Quorum_Rate"] * 100.0,
            s=75,
            color=palette.get(round(float(ka), 2), "#1f77b4"),
            edgecolor="#111111",
            linewidth=0.7,
            label=rf"$k_{{\mathrm{{att}}}} = {ka:.2f}$",
            zorder=3,
        )

    # Highlight tuned APF optimum (0.50, 2.00)
    tuned = df_g[(np.isclose(df_g["k_att"], 0.50)) & (np.isclose(df_g["k_rep"], 2.00))].iloc[0]
    ax.scatter(
        [tuned["Mean_Steps"]],
        [tuned["CF_Quorum_Rate"] * 100.0],
        s=190,
        marker="*",
        color="#2ca02c",
        edgecolor="#000000",
        linewidth=0.9,
        zorder=5,
        label="Selected Tuned APF (0.50, 2.00)",
    )
    ax.annotate(
        "Tuned APF (0.50, 2.00)\n100.0% tune / 99.9% test\n39.2 steps",
        xy=(tuned["Mean_Steps"], 100.0),
        xytext=(tuned["Mean_Steps"] + 7, 94.5),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.9),
        fontsize=8.3,
        fontweight="bold",
    )

    # Mark Nominal APF (1.00, 0.50) from held-out eval for reference
    ax.scatter(
        [nom_row["Mean_Steps"]],
        [nom_row["CF_Quorum_Rate"] * 100.0],
        s=120,
        marker="D",
        color="#d62728",
        edgecolor="#000000",
        linewidth=0.8,
        zorder=5,
        label="Nominal APF (1.00, 0.50; 1,000-seed)",
    )
    ax.annotate(
        f"Nominal APF (1.0, 0.5)\n{nom_row['CF_Quorum_Rate']*100:.1f}%, {nom_row['Mean_Steps']:.1f} steps",
        xy=(nom_row["Mean_Steps"], nom_row["CF_Quorum_Rate"] * 100.0),
        xytext=(nom_row["Mean_Steps"] + 3, 74.5),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9),
        fontsize=8.3,
        color="#a01515",
        fontweight="bold",
    )

    # Annotate k_rep spread at k_att=0.70
    g070 = df_g[np.isclose(df_g["k_att"], 0.70)].sort_values("k_rep")
    for _, r in g070.iterrows():
        ax.text(r["Mean_Steps"] + 1.1, r["CF_Quorum_Rate"] * 100.0 - 0.5, f"k_rep={r['k_rep']:.1f}", fontsize=7.5, color="#555555")

    ax.text(
        0.97, 0.14,
        r"Steps $\approx 19.6 / k_{\mathrm{att}}$" + "\n(Arc length stays 21.7–22.9 m)",
        transform=ax.transAxes,
        ha="right", va="bottom",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    ax.set_xlim(12, 106)
    ax.set_ylim(65, 103)
    ax.set_xlabel("Mean Steps to Quorum")
    ax.set_ylabel("Collision-Free Quorum Success (%)")
    ax.set_title("APF Speed–Safety Frontier Across the 16 Extended-Grid Settings (500 Tuning Seeds)")
    ax.grid(True, linestyle="--", alpha=0.35, zorder=0)
    ax.legend(loc="center right", ncol=2, frameon=True, framealpha=0.92, bbox_to_anchor=(0.99, 0.50))

    save_all(fig, "fig_speed_safety_frontier.png")


def make_fig_blackout_per_seed():
    stress_csv = os.path.join(BASE_DIR, "results", "eval_1000seeds", "stress_suite_final_checkpoints_master.csv")
    df_s = pd.read_csv(stress_csv)
    blk = df_s[df_s["Scenario"] == "Continuous_Sensory_Blackout"]

    seeds = [101, 102, 103, 104, 105]
    nom_cf = [float(blk.loc[blk["Controller"] == f"SAC+Nominal APF (Seed {s})", "CF_Quorum_Rate"].iloc[0]) * 100.0 for s in seeds]
    nom_to = [float(blk.loc[blk["Controller"] == f"SAC+Nominal APF (Seed {s})", "Timeout_Rate"].iloc[0]) * 100.0 for s in seeds]
    tnd_cf = [float(blk.loc[blk["Controller"] == f"SAC+Tuned APF (Seed {s})", "CF_Quorum_Rate"].iloc[0]) * 100.0 for s in seeds]
    tnd_to = [float(blk.loc[blk["Controller"] == f"SAC+Tuned APF (Seed {s})", "Timeout_Rate"].iloc[0]) * 100.0 for s in seeds]

    apf_nom_cf = float(blk.loc[blk["Controller"] == "Pure APF (Nominal)", "CF_Quorum_Rate"].iloc[0]) * 100.0
    apf_tnd_cf = float(blk.loc[blk["Controller"] == "Pure APF (Tuned 0.50, 2.00)", "CF_Quorum_Rate"].iloc[0]) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    x = np.arange(len(seeds))
    w = 0.35

    # Panel (a): CF-Quorum
    b1 = ax1.bar(x - w / 2, nom_cf, width=w, color="#1f77b4", alpha=0.85, edgecolor="#222222", linewidth=0.7, label="SAC+Nominal APF")
    b2 = ax1.bar(x + w / 2, tnd_cf, width=w, color="#17becf", alpha=0.85, edgecolor="#222222", linewidth=0.7, label="SAC+Tuned APF")
    ax1.axhline(apf_nom_cf, color="#d62728", linestyle="--", linewidth=1.1, label=f"Pure APF Nominal ({apf_nom_cf:.1f}%)")
    ax1.axhline(apf_tnd_cf, color="#2ca02c", linestyle=":", linewidth=1.3, label=f"Pure APF Tuned ({apf_tnd_cf:.1f}%)")

    for i in range(len(seeds)):
        ax1.text(x[i] - w / 2, nom_cf[i] + 1.5, f"{nom_cf[i]:.1f}", ha="center", va="bottom", fontsize=7.8)
        ax1.text(x[i] + w / 2, tnd_cf[i] + 1.5, f"{tnd_cf[i]:.1f}", ha="center", va="bottom", fontsize=7.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Seed {s}" for s in seeds])
    ax1.set_ylim(0, 126)
    ax1.set_ylabel("Percentage of 1,000 Episodes (%)")
    ax1.set_title("(a) Collision-Free Quorum Under Blackout")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", ncol=2, fontsize=7.4, frameon=True, framealpha=0.92)

    # Panel (b): Timeout Rate
    ax2.bar(x - w / 2, nom_to, width=w, color="#ff7f0e", alpha=0.85, edgecolor="#222222", linewidth=0.7, label="SAC+Nominal APF Timeouts")
    ax2.bar(x + w / 2, tnd_to, width=w, color="#d62728", alpha=0.85, edgecolor="#222222", linewidth=0.7, label="SAC+Tuned APF Timeouts")
    ax2.axhline(0.0, color="#2ca02c", linestyle=":", linewidth=1.3, label="Pure APF (Nominal & Tuned: 0.0%)")

    for i in range(len(seeds)):
        ax2.text(x[i] - w / 2, nom_to[i] + 1.5, f"{nom_to[i]:.1f}", ha="center", va="bottom", fontsize=7.8)
        ax2.text(x[i] + w / 2, tnd_to[i] + 1.5, f"{tnd_to[i]:.1f}", ha="center", va="bottom", fontsize=7.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Seed {s}" for s in seeds])
    ax2.set_title("(b) Horizon Timeouts Under Blackout (800 Steps)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.suptitle("Continuous Sensory Blackout: Per-Seed Spread Across Final Checkpoints (Seeds 92000–92999)", y=1.02, fontsize=11)
    fig.tight_layout()
    save_all(fig, "fig_blackout_per_seed.png")


if __name__ == "__main__":
    make_fig2()
    make_fig_cf_quorum()
    make_fig_speed_safety_frontier()
    make_fig_blackout_per_seed()
    print("ALL 4 FIGURES GENERATED SUCCESSFULLY!")
