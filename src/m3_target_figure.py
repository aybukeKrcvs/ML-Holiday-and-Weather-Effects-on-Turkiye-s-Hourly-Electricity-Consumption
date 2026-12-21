"""M3: figure for the raw vs. relative target comparison of HistGradientBoosting.

Reads results/m3/hgb_cv_per_fold_<set>.csv (written by m3_hgb.py) and draws
  (a) MAE on every CV fold and on validation 2024,
  (b) mean error (bias) on the same splits; bias > 0 means the model under-predicts.

Usage (from src/):
    python m3_target_figure.py            # feature set A+B+C+D
Outputs: results/m3/F_m3_target_comparison.pdf and .png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ROOT

OUT = ROOT / "results" / "m3"
COLORS = {"raw": "#257de0", "relative": "#f47230"}      # categorical slots 1 and 2
LABELS = {"raw": "Raw target (MWh)", "relative": "Relative target (load / level_7d)"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="A+B+C+D")
    tag = ap.parse_args().features.replace("+", "")

    df = pd.read_csv(OUT / f"hgb_cv_per_fold_{tag}.csv")
    splits = list(dict.fromkeys(df["split"]))                 # CV 2019 ... CV 2023, Val 2024
    names = [s.replace("CV ", "").replace("Val 2024", "Val\n2024") for s in splits]
    x = np.arange(len(splits)) + np.where([s.startswith("Val") for s in splits], 0.5, 0.0)
    width = 0.38

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED,
                         "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True)
    for ax, col, ylabel in [(axes[0], "MAE", "MAE (MWh)"), (axes[1], "bias", "Bias (MWh)")]:
        for i, target in enumerate(["raw", "relative"]):
            vals = df[df["target"] == target].set_index("split").loc[splits, col].to_numpy()
            ax.bar(x + (i - 0.5) * (width + 0.02), vals, width, color=COLORS[target],
                   label=LABELS[target], zorder=3)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
        ax.axhline(0, color=MUTED, linewidth=0.6, zorder=4)
        ax.axvline(x[-1] - 0.75, color=MUTED, linewidth=0.6, linestyle=":", zorder=1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_title("(a) Error per fold", loc="left", fontsize=8, color=TEXT)
    axes[1].set_title("(b) Bias per fold (> 0: under-prediction)", loc="left", fontsize=8,
                      color=TEXT)
    axes[1].set_xticks(x, names)
    axes[1].set_xlabel("Held-out year (CV folds, then validation)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=1, frameon=False, fontsize=7,
               labelcolor=TEXT, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(h_pad=0.6, rect=(0, 0, 1, 0.9))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"F_m3_target_comparison.{ext}", dpi=300)
    print(f"saved {OUT / 'F_m3_target_comparison.pdf'}")


if __name__ == "__main__":
    main()
