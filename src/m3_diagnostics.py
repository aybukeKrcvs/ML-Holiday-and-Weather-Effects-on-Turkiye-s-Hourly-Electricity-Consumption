"""M3: Diagnostic figures (2024 true residuals over time, train-val gap).

Owner: Safiyye Yarımcı.

Reads data/processed/features_hourly.csv (for true 2024 load and day_type labels;
test 2025 is strictly excluded) and results/m3/*.csv, then writes PNG and PDF figures
to results/m3/.

Usage (from src/):
    python m3_diagnostics.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from m3_common import OUT, load_split

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.8,
})


def plot_train_val_gap(summary: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    abcd = summary[summary["feature_set"] == "A+B+C+D"].copy()
    abcd["label"] = abcd["model"].replace({"HistGradientBoosting": "HistGB"}) + "\n(" + abcd["target"] + ")"
    abcd = abcd.sort_values("gap_cv_mean", ascending=True)

    y_pos = np.arange(len(abcd))
    bar_h = 0.35
    ax1.barh(y_pos - bar_h / 2, abcd["train_MAE_cv_mean"], height=bar_h, color="#666666", label="Train MAE (CV)")
    ax1.barh(y_pos + bar_h / 2, abcd["MAE_cv_mean"], height=bar_h, color="#111111", label="Val Fold MAE (CV)")
    for i, (_, r) in enumerate(abcd.iterrows()):
        ax1.text(r["MAE_cv_mean"] + 25, i + bar_h / 2, f"gap {r['gap_cv_mean']:.0f}",
                 va="center", fontsize=7.5, color="#111111")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(abcd["label"], fontsize=8)
    ax1.set_xlabel("MAE (MWh)")
    ax1.set_title("CV Train vs. Fold MAE (A+B+C+D)", fontsize=9.5, loc="left")
    ax1.grid(axis="x", color="#e0e0e0", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlim(0, 2000)
    ax1.legend(frameon=False, fontsize=7.5, loc="upper right")

    steps = ["A", "A+B", "A+B+C", "A+B+C+D"]
    x = np.arange(len(steps))
    series_cfg = [
        ("HistGradientBoosting", "relative", "#111111", "-", "o", "HistGB (relative)"),
        ("HistGradientBoosting", "raw", "#555555", "--", "s", "HistGB (raw)"),
        ("ElasticNet", "raw", "#222222", "-.", "^", "ElasticNet (raw)"),
        ("ElasticNet", "relative", "#888888", ":", "d", "ElasticNet (relative)"),
    ]
    for m, t, col, ls, mk, lbl in series_cfg:
        sub = summary[(summary["model"] == m) & (summary["target"] == t)].set_index("feature_set").reindex(steps)
        if sub["gap_cv_mean"].notna().any():
            ax2.plot(x, sub["gap_cv_mean"], color=col, linestyle=ls, marker=mk,
                     markersize=4.5, linewidth=1.4, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels(steps, fontsize=8.5)
    ax2.set_ylabel("CV Gap = Val Fold MAE - Train MAE (MWh)")
    ax2.set_title("Overfitting Gap Across Ablation Steps", fontsize=9.5, loc="left")
    ax2.grid(axis="y", color="#e0e0e0", linewidth=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=7.5, loc="center right")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"F_m3_train_val_gap.{ext}", dpi=200)
    plt.close(fig)


def plot_val2024_residuals(val: pd.DataFrame, preds: pd.DataFrame) -> None:
    y_true = val["load"].reindex(preds.index)
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    ax.axhline(0, color="#444444", linewidth=0.8)

    candidates = [
        ("ElasticNet | raw | A+B+C+D", "#777777", 0.85, "ElasticNet (raw, ABCD)"),
        ("RandomForest | raw | A+B+C+D", "#444444", 0.90, "RandomForest (raw, ABCD)"),
        ("HistGradientBoosting | raw | A+B+C+D", "#111111", 0.95, "HistGB (raw, ABCD)"),
    ]
    for col, color, lw, label in candidates:
        if col in preds.columns:
            res_d = (y_true - preds[col]).resample("D").mean()
            ax.plot(res_d.index, res_d.values, color=color, linewidth=lw, label=label)

    # Mark 2024 religious holidays from day_type label
    rel_dates = val[val["day_type"].isin(["religious_holiday", "religious_arife"])].index.normalize().unique()
    for d in rel_dates:
        ax.axvline(d, color="#999999", linestyle=":", linewidth=0.7, alpha=0.8)

    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_ylabel("Daily Mean Residual (MWh)\n(Actual - Predicted)")
    ax.set_title("2024 Validation Residuals Over Time (Dotted = Religious Holiday / Arife)", fontsize=9.5, loc="left")
    ax.grid(axis="y", color="#e0e0e0", linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"F_m3_val2024_residuals.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(OUT / "m3_summary.csv")
    preds = pd.read_csv(OUT / "m3_predictions_val2024.csv", index_col=0, parse_dates=True)
    _, val = load_split()
    plot_train_val_gap(summary)
    plot_val2024_residuals(val, preds)
    print(f"saved diagnostic figures to {OUT}")


if __name__ == "__main__":
    main()
