"""
analyze.py — Results Analysis and Figure Generation
====================================================
Reads results.csv produced by train.py and generates:
  1. Aggregated summary table (mean ± std across 3 seeds) — printed + saved
  2. Figure 4.1  — Accuracy vs Freeze Depth (line plot, all 3 datasets)
  3. Figure 4.2  — Macro F1 vs Freeze Depth (line plot, all 3 datasets)
  4. Figure 4.3  — Bar charts with error bars (one per dataset)
  5. Figure 4.4  — Heatmap of mean accuracy (5 configs × 3 datasets)
  6. Figure 4.5  — Training Time vs Freeze Depth (training-time benefit, not inference)
  7. Figure 4.6  — Welch's t-test p-value table (between adjacent configs)
  8. summary_table.csv — aggregated results for copy-paste into dissertation

Author : Yash Jain, Ramanujan College, University of Delhi

Usage:
    python analyze.py
    python analyze.py --results_csv ./results.csv --out_dir ./figures
"""

import os
import csv
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
RESULTS_CSV  = "./results.csv"
OUT_DIR      = "./figures"
SUMMARY_CSV  = "./summary_table.csv"

DATASETS     = ["CIFAR10", "Food101", "PlantVillage"]
FREEZE_PCTS  = [0, 25, 50, 75, 100]
FREEZE_LBLS  = ["0%\n(Full FT)", "25%", "50%", "75%", "100%\n(Feature Ext.)"]
SEEDS        = [42, 123, 456]

# Colours — one per dataset, consistent across all plots
DS_COLORS    = {
    "CIFAR10"      : "#2E75B6",   # blue   (high ImageNet similarity)
    "Food101"      : "#ED7D31",   # orange (moderate similarity)
    "PlantVillage" : "#70AD47",   # green  (low similarity)
}
DS_MARKERS   = {"CIFAR10": "o", "Food101": "s", "PlantVillage": "^"}
DS_LABELS    = {
    "CIFAR10"      : "CIFAR-10 (High ImageNet Sim.)",
    "Food101"      : "Food-101 Subset (Moderate Sim.)",
    "PlantVillage" : "PlantVillage (Low ImageNet Sim.)",
}

# Publication-quality plot settings
plt.rcParams.update({
    "font.family"      : "serif",
    "font.size"        : 11,
    "axes.titlesize"   : 13,
    "axes.labelsize"   : 12,
    "xtick.labelsize"  : 10,
    "ytick.labelsize"  : 10,
    "legend.fontsize"  : 10,
    "figure.dpi"       : 150,
    "savefig.dpi"      : 300,
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "axes.grid"        : True,
    "grid.alpha"       : 0.3,
    "grid.linestyle"   : "--",
})


# ─────────────────────────────────────────────────────────────────────────────
#  DATA LOADING AND AGGREGATION
# ─────────────────────────────────────────────────────────────────────────────
def load_results(csv_path: str) -> pd.DataFrame:
    """Load raw results CSV into a DataFrame."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Results file not found: {csv_path}\n"
            "Run train.py first to generate results."
        )
    df = pd.read_csv(csv_path)
    df["freeze_pct"]   = df["freeze_pct"].astype(int)
    df["top1_accuracy"] = df["top1_accuracy"].astype(float)
    df["macro_f1"]      = df["macro_f1"].astype(float)
    print(f"[Data] Loaded {len(df)} rows from {csv_path}")
    print(f"[Data] Datasets found:  {sorted(df['dataset'].unique())}")
    print(f"[Data] Freeze configs:  {sorted(df['freeze_pct'].unique())}")
    print(f"[Data] Seeds found:     {sorted(df['seed'].unique())}")
    return df


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate raw results by (dataset, freeze_pct):
    compute mean and std of top1_accuracy and macro_f1 across seeds.
    """
    agg = df.groupby(["dataset", "freeze_pct"]).agg(
        acc_mean  = ("top1_accuracy", "mean"),
        acc_std   = ("top1_accuracy", "std"),
        f1_mean   = ("macro_f1",      "mean"),
        f1_std    = ("macro_f1",      "std"),
        n_seeds   = ("seed",          "count"),
        mean_train_time = ("train_time_min", "mean"),
    ).reset_index()
    agg["acc_mean"] = agg["acc_mean"].round(2)
    agg["acc_std"]  = agg["acc_std"].round(3)
    agg["f1_mean"]  = agg["f1_mean"].round(4)
    agg["f1_std"]   = agg["f1_std"].round(4)
    return agg


def print_summary_table(agg: pd.DataFrame):
    """Print a nicely formatted summary table to the console."""
    print(f"\n{'='*80}")
    print(f"  AGGREGATED RESULTS — Mean ± Std across {SEEDS} seeds")
    print(f"{'='*80}")
    print(f"  {'Dataset':<15} {'Freeze%':>8}  {'Accuracy':>12}  {'Macro F1':>12}  {'Runs':>5}")
    print(f"  {'-'*70}")
    for ds in DATASETS:
        for fp in FREEZE_PCTS:
            row = agg[(agg["dataset"]==ds) & (agg["freeze_pct"]==fp)]
            if len(row) == 0:
                print(f"  {ds:<15} {fp:>7}%  {'MISSING':>12}")
                continue
            row = row.iloc[0]
            print(f"  {ds:<15} {fp:>7}%  "
                  f"{row.acc_mean:>6.2f} ±{row.acc_std:<5.2f}  "
                  f"{row.f1_mean:>6.4f} ±{row.f1_std:<6.4f}  "
                  f"{int(row.n_seeds):>5}")
        print(f"  {'-'*70}")
    print(f"{'='*80}\n")


def save_summary_csv(agg: pd.DataFrame, path: str):
    """Save aggregated table to CSV for copy-paste into dissertation."""
    agg["accuracy_mean_pm_std"] = agg.apply(
        lambda r: f"{r.acc_mean:.2f} ± {r.acc_std:.2f}", axis=1
    )
    agg["f1_mean_pm_std"] = agg.apply(
        lambda r: f"{r.f1_mean:.4f} ± {r.f1_std:.4f}", axis=1
    )
    export_cols = ["dataset", "freeze_pct", "accuracy_mean_pm_std",
                   "f1_mean_pm_std", "n_seeds", "mean_train_time"]
    agg[export_cols].to_csv(path, index=False)
    print(f"[CSV] Summary table saved to: {path}")


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE 4.1 — Accuracy vs Freeze Depth (line plot)
# ─────────────────────────────────────────────────────────────────────────────
def plot_accuracy_line(agg: pd.DataFrame, out_dir: str):
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for ds in DATASETS:
        sub = agg[agg["dataset"]==ds].sort_values("freeze_pct")
        if sub.empty:
            continue
        x = sub["freeze_pct"].values
        y = sub["acc_mean"].values
        e = sub["acc_std"].values

        ax.errorbar(x, y, yerr=e,
                    label=DS_LABELS[ds],
                    color=DS_COLORS[ds],
                    marker=DS_MARKERS[ds],
                    markersize=8,
                    linewidth=2.2,
                    capsize=5, capthick=1.5, elinewidth=1.5,
                    zorder=5)

        # Annotate each point with its mean value
        for xi, yi in zip(x, y):
            ax.annotate(f"{yi:.1f}%",
                        xy=(xi, yi),
                        xytext=(0, 10),
                        textcoords="offset points",
                        ha="center", fontsize=8.5,
                        color=DS_COLORS[ds])

    ax.set_xlabel("Backbone Freeze Percentage (%)", fontsize=12)
    ax.set_ylabel("Top-1 Classification Accuracy (%)", fontsize=12)
    ax.set_title(
        "Figure 4.1: Effect of Freeze Depth on Classification Accuracy\n"
        "MobileNetV3-Small — Three Domain-Diverse Datasets",
        fontsize=12, pad=12
    )
    ax.set_xticks(FREEZE_PCTS)
    ax.set_xticklabels(["0%\n(Full FT)", "25%", "50%", "75%", "100%\n(Feat. Ext.)"])
    ax.legend(loc="lower left", framealpha=0.9)
    ax.set_ylim(bottom=max(0, agg["acc_mean"].min() - 8))

    # Add ImageNet similarity annotation
    ax.axvspan(-5, 12, alpha=0.04, color="green", label="_nolegend_")
    ax.text(1, ax.get_ylim()[0]+1, "← More domain\nadaptation needed",
            fontsize=8, color="grey", style="italic")

    plt.tight_layout()
    path_png = os.path.join(out_dir, "fig4_1_accuracy_line.png")
    path_pdf = os.path.join(out_dir, "fig4_1_accuracy_line.pdf")
    plt.savefig(path_png, bbox_inches='tight'); plt.savefig(path_pdf, bbox_inches='tight')
    plt.close()
    print(f"[Fig 4.1] Saved: {path_png}")


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE 4.2 — Macro F1 vs Freeze Depth
# ─────────────────────────────────────────────────────────────────────────────
def plot_f1_line(agg: pd.DataFrame, out_dir: str):
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for ds in DATASETS:
        sub = agg[agg["dataset"]==ds].sort_values("freeze_pct")
        if sub.empty:
            continue
        ax.errorbar(sub["freeze_pct"], sub["f1_mean"], yerr=sub["f1_std"],
                    label=DS_LABELS[ds],
                    color=DS_COLORS[ds],
                    marker=DS_MARKERS[ds],
                    markersize=8, linewidth=2.2,
                    capsize=5, capthick=1.5, elinewidth=1.5)

    ax.set_xlabel("Backbone Freeze Percentage (%)", fontsize=12)
    ax.set_ylabel("Macro-Averaged F1-Score", fontsize=12)
    ax.set_title(
        "Figure 4.2: Effect of Freeze Depth on Macro F1-Score\n"
        "MobileNetV3-Small — Three Domain-Diverse Datasets",
        fontsize=12, pad=12
    )
    ax.set_xticks(FREEZE_PCTS)
    ax.set_xticklabels(["0%\n(Full FT)", "25%", "50%", "75%", "100%\n(Feat. Ext.)"])
    ax.legend(loc="lower left", framealpha=0.9)

    plt.tight_layout()
    path_png = os.path.join(out_dir, "fig4_2_f1_line.png")
    path_pdf = os.path.join(out_dir, "fig4_2_f1_line.pdf")
    plt.savefig(path_png, bbox_inches='tight'); plt.savefig(path_pdf, bbox_inches='tight')
    plt.close()
    print(f"[Fig 4.2] Saved: {path_png}")


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE 4.3 — Bar Charts with Error Bars (one subplot per dataset)
# ─────────────────────────────────────────────────────────────────────────────
def plot_bar_charts(agg: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=False)
    fig.suptitle(
        "Figure 4.3: Classification Accuracy per Freeze Configuration\n"
        "(Mean ± Std across 3 random seeds)",
        fontsize=13, y=1.01
    )

    bar_colors = ["#2E75B6", "#4BACC6", "#70AD47", "#ED7D31", "#FF0000"]

    for ax, ds in zip(axes, DATASETS):
        sub = agg[agg["dataset"]==ds].sort_values("freeze_pct")
        if sub.empty:
            ax.set_title(f"{ds}\n(no data)")
            continue

        bars = ax.bar(
            range(len(FREEZE_PCTS)),
            sub["acc_mean"].values,
            yerr=sub["acc_std"].values,
            color=bar_colors,
            edgecolor="white", linewidth=1.5,
            capsize=6, error_kw={"elinewidth":1.8, "ecolor":"#333333"},
            zorder=3
        )
        # Label each bar
        for bar, val, err in zip(bars, sub["acc_mean"].values, sub["acc_std"].values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + err + 0.3,
                    f"{val:.1f}%",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

        ax.set_title(f"{ds}\n({DS_LABELS[ds].split('(')[1].rstrip(')')})",
                     fontsize=11)
        ax.set_xticks(range(len(FREEZE_PCTS)))
        ax.set_xticklabels(FREEZE_LBLS, fontsize=9)
        ax.set_xlabel("Freeze Depth", fontsize=10)
        ax.set_ylabel("Top-1 Accuracy (%)", fontsize=10)
        ymin = max(0, sub["acc_mean"].min() - 6)
        ymax = min(100, sub["acc_mean"].max() + 5)
        ax.set_ylim(ymin, ymax)

    plt.tight_layout()
    path_png = os.path.join(out_dir, "fig4_3_bar_charts.png")
    path_pdf = os.path.join(out_dir, "fig4_3_bar_charts.pdf")
    plt.savefig(path_png, bbox_inches='tight'); plt.savefig(path_pdf, bbox_inches='tight')
    plt.close()
    print(f"[Fig 4.3] Saved: {path_png}")


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE 4.4 — Heatmap of Mean Accuracy
# ─────────────────────────────────────────────────────────────────────────────
def plot_heatmap(agg: pd.DataFrame, out_dir: str):
    # Build matrix: rows = freeze configs, cols = datasets
    matrix = np.zeros((len(FREEZE_PCTS), len(DATASETS)))
    matrix[:] = np.nan

    for i, fp in enumerate(FREEZE_PCTS):
        for j, ds in enumerate(DATASETS):
            sub = agg[(agg["dataset"]==ds) & (agg["freeze_pct"]==fp)]
            if not sub.empty:
                matrix[i, j] = sub.iloc[0]["acc_mean"]

    # Custom green-to-red colormap
    cmap = LinearSegmentedColormap.from_list(
        "accuracy_cmap",
        ["#C00000", "#FF9900", "#FFFF00", "#92D050", "#00B050"],
        N=256
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap=cmap, aspect="auto",
                   vmin=np.nanmin(matrix)-2, vmax=np.nanmax(matrix)+1)

    # Labels
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels(
        ["CIFAR-10\n(High Sim.)", "Food-101\n(Mod. Sim.)", "PlantVillage\n(Low Sim.)"],
        fontsize=10
    )
    ax.set_yticks(range(len(FREEZE_PCTS)))
    ax.set_yticklabels(
        ["C0: 0%\n(Full FT)", "C1: 25%", "C2: 50%", "C3: 75%", "C4: 100%\n(Feat. Ext.)"],
        fontsize=10
    )
    ax.set_xlabel("Dataset (ImageNet Similarity →)", fontsize=11)
    ax.set_ylabel("Freeze Configuration", fontsize=11)
    ax.set_title(
        "Figure 4.4: Heatmap of Mean Classification Accuracy (%)\n"
        "MobileNetV3-Small — Freeze Depth × Dataset",
        fontsize=12, pad=12
    )

    # Annotate cells
    for i in range(len(FREEZE_PCTS)):
        for j in range(len(DATASETS)):
            val = matrix[i, j]
            if not np.isnan(val):
                text_color = "white" if val < (np.nanmin(matrix) + np.nanmax(matrix))/2 else "black"
                ax.text(j, i, f"{val:.1f}%",
                        ha="center", va="center",
                        fontsize=12, fontweight="bold",
                        color=text_color)

    plt.colorbar(im, ax=ax, label="Mean Top-1 Accuracy (%)", fraction=0.046)
    plt.tight_layout()
    path_png = os.path.join(out_dir, "fig4_4_heatmap.png")
    path_pdf = os.path.join(out_dir, "fig4_4_heatmap.pdf")
    plt.savefig(path_png, bbox_inches='tight'); plt.savefig(path_pdf, bbox_inches='tight')
    plt.close()
    print(f"[Fig 4.4] Saved: {path_png}")


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE 4.5 — Welch's t-test Between Adjacent Freeze Configurations
# ─────────────────────────────────────────────────────────────────────────────
def run_welch_tests(df: pd.DataFrame, out_dir: str):
    """
    Run Welch's t-test between each pair of adjacent freeze configurations
    for each dataset. Report p-values with appropriate caveats (n=3).
    Saves both a printed table and a CSV.
    """
    print(f"\n{'='*80}")
    print(f"  WELCH'S T-TEST — Adjacent Freeze Configuration Pairs")
    print(f"  NOTE: n=3 per group. Tests have low power (~10-15%).")
    print(f"  Interpret p-values cautiously alongside practical significance.")
    print(f"{'='*80}")

    results = []
    alpha   = 0.05

    for ds in DATASETS:
        ds_df = df[df["dataset"]==ds]
        for i in range(len(FREEZE_PCTS)-1):
            fp_a = FREEZE_PCTS[i]
            fp_b = FREEZE_PCTS[i+1]
            a_vals = ds_df[ds_df["freeze_pct"]==fp_a]["top1_accuracy"].values
            b_vals = ds_df[ds_df["freeze_pct"]==fp_b]["top1_accuracy"].values

            if len(a_vals) < 2 or len(b_vals) < 2:
                continue

            t_stat, p_val = stats.ttest_ind(a_vals, b_vals, equal_var=False)
            mean_diff = a_vals.mean() - b_vals.mean()
            sig = "Yes *" if p_val < alpha else "No"
            practical = "Yes" if abs(mean_diff) > 1.0 else "No"

            results.append({
                "dataset"       : ds,
                "config_A"      : f"C{i} ({fp_a}%)",
                "config_B"      : f"C{i+1} ({fp_b}%)",
                "mean_diff"     : round(mean_diff, 3),
                "t_statistic"   : round(t_stat, 4),
                "p_value"       : round(p_val, 4),
                "significant"   : sig,
                "practical_sig" : practical,
            })
            print(f"  {ds:<15}  C{i}({fp_a}%) vs C{i+1}({fp_b}%)  "
                  f"diff={mean_diff:+.2f}%  p={p_val:.4f}  "
                  f"stat.sig={sig:<6}  pract.sig={practical}")

    # Save t-test results
    ttest_csv = os.path.join(out_dir, "welch_ttest_results.csv")
    pd.DataFrame(results).to_csv(ttest_csv, index=False)
    print(f"\n[t-test] Results saved to: {ttest_csv}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE 4.6 — Training Time by Configuration
# ─────────────────────────────────────────────────────────────────────────────
def plot_training_time(agg: pd.DataFrame, out_dir: str):
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for ds in DATASETS:
        sub = agg[agg["dataset"]==ds].sort_values("freeze_pct")
        if sub.empty or "mean_train_time" not in sub.columns:
            continue
        ax.plot(sub["freeze_pct"], sub["mean_train_time"],
                label=DS_LABELS[ds],
                color=DS_COLORS[ds],
                marker=DS_MARKERS[ds],
                markersize=7, linewidth=2.0, linestyle="--")

    ax.set_xlabel("Backbone Freeze Percentage (%)", fontsize=12)
    ax.set_ylabel("Mean Training Time (minutes)", fontsize=12)
    ax.set_title(
        "Figure 4.6: Training Time vs Freeze Depth\n"
        "(Training-time benefit of freezing — not inference time)",
        fontsize=12, pad=12
    )
    ax.set_xticks(FREEZE_PCTS)
    ax.set_xticklabels(["0%\n(Full FT)", "25%", "50%", "75%", "100%\n(Feat. Ext.)"])
    ax.legend(loc="upper right", framealpha=0.9)

    # Annotation explaining this is training-time only
    ax.text(0.02, 0.97,
            "Note: Inference latency is IDENTICAL across all configurations\n"
            "(Freeze depth only affects training, not inference computation)",
            transform=ax.transAxes, fontsize=8, color="grey",
            va="top", style="italic",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    plt.tight_layout()
    path_png = os.path.join(out_dir, "fig4_6_training_time.png")
    path_pdf = os.path.join(out_dir, "fig4_6_training_time.pdf")
    plt.savefig(path_png, bbox_inches='tight'); plt.savefig(path_pdf, bbox_inches='tight')
    plt.close()
    print(f"[Fig 4.6] Saved: {path_png}")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_csv", default=RESULTS_CSV)
    parser.add_argument("--out_dir",     default=OUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  FREEZE DEPTH STUDY — Results Analysis")
    print(f"{'='*65}\n")

    # Load and aggregate
    df  = load_results(args.results_csv)
    agg = aggregate(df)

    # Print and save summary table
    print_summary_table(agg)
    save_summary_csv(agg, SUMMARY_CSV)

    # Generate all figures
    print("\n[Plotting] Generating all figures...\n")
    plot_accuracy_line(agg, args.out_dir)
    plot_f1_line(agg, args.out_dir)
    plot_bar_charts(agg, args.out_dir)
    plot_heatmap(agg, args.out_dir)
    plot_training_time(agg, args.out_dir)

    # Statistical tests
    run_welch_tests(df, args.out_dir)

    print(f"\n{'='*65}")
    print(f"  ANALYSIS COMPLETE")
    print(f"  Figures saved to: {args.out_dir}/")
    print(f"  Summary CSV:      {SUMMARY_CSV}")
    print(f"  Files generated:")
    for f in sorted(os.listdir(args.out_dir)):
        print(f"    {f}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
