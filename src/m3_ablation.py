"""M3: feature ablation A -> A+B -> A+B+C -> A+B+C+D (controlled comparison #1).

Owner: Aybüke Karaçavuş.

This script trains nothing. It reads the shared M3 files written by m3_hgb.py and
m3_linear.py (one run per ablation step) and summarises the ablation.

What changes and what stays fixed
  * changes: the feature set (cumulative groups A, B, C, D from build_features.ABLATION_STEPS)
  * fixed:   the five calendar-year CV folds, the 2024 validation year, the preprocessing of
             each model family, the tuning rule (RandomizedSearchCV, N_ITER x 5 folds, MAE,
             seed 42; every step is tuned with the same budget), the metrics
  * 2025 (test) is never read.

Why paired fold differences
  The fold-to-fold std of the MAE (about +-280 MWh for HistGB) mostly measures how hard each
  year is (2021 is much harder than 2022), not how noisy a feature group is. Comparing two
  steps INSIDE the same fold removes that year effect. For every step we report the change in
  MAE against the previous step on each of the five folds, its mean and std, and on how many
  folds it improved.

Usage (from src/, after the model runs):
    python m3_ablation.py
Outputs (results/m3/):
    ablation_summary.csv          CV mean +- std and Val 2024 MAE per model, target, step
    ablation_paired_deltas.csv    change in MAE vs. the previous step, per fold and summarised
    ablation_mae_by_day_type.csv  MAE per day_type and step (CV folds pooled, Val 2024)
    F_m3_ablation_day_type.pdf/png  figure for the report
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_features import ABLATION_STEPS
from config import ROOT

OUT = ROOT / "results" / "m3"
STEPS = list(ABLATION_STEPS)                       # ["A", "A+B", "A+B+C", "A+B+C+D"]
MODELS = ["HistGradientBoosting", "ElasticNet"]
SN = "Seasonal naive"
# day types shown in the figure, in reading order (the research question is about holidays)
DAY_TYPES = ["ordinary", "national_holiday", "religious_arife", "religious_holiday",
             "religious_bridge", "post_religious_week"]
DAY_LABELS = {"ordinary": "Ordinary", "national_holiday": "National\nholiday",
              "national_arife": "National\narife", "religious_arife": "Religious\narife",
              "religious_holiday": "Religious\nholiday", "religious_bridge": "Religious\nbridge",
              "post_religious_week": "Post-religious\nweek"}
# one-hue ordinal ramp (light -> dark = fewer -> more feature groups), checked for contrast
STEP_COLORS = dict(zip(STEPS, ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]))


def load() -> tuple:
    cv = pd.read_csv(OUT / "m3_cv_results.csv")
    dt = pd.read_csv(OUT / "m3_mae_by_day_type.csv")
    return cv, dt


def available(cv: pd.DataFrame) -> pd.DataFrame:
    """Which (model, target, step) configurations exist. Missing steps are reported, not guessed."""
    have = cv[cv["model"].isin(MODELS)][["model", "target", "feature_set"]].drop_duplicates()
    for (m, t), g in have.groupby(["model", "target"]):
        missing = [s for s in STEPS if s not in set(g["feature_set"])]
        if missing:
            print(f"  note: {m} | {t} has no results yet for {missing}")
    return have


def summary(cv: pd.DataFrame) -> pd.DataFrame:
    d = cv[cv["model"].isin(MODELS) & cv["feature_set"].isin(STEPS)].copy()
    d["part"] = np.where(d["split"].str.startswith("CV"), "CV", "Val 2024")
    agg = (d.groupby(["model", "target", "feature_set", "part"])
             .agg(MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
                  skill_mean=("skill_vs_SN", "mean"), gap_mean=("gap", "mean"))
             .reset_index())
    wide = agg.pivot_table(index=["model", "target", "feature_set"], columns="part",
                           values=["MAE_mean", "MAE_std", "skill_mean", "gap_mean"])
    wide.columns = [f"{v}_{p.replace(' ', '')}" for v, p in wide.columns]
    wide = wide.drop(columns=[c for c in wide.columns if c.startswith("MAE_std_Val")])
    wide = wide.reset_index()
    wide["n_features"] = wide["feature_set"].map(lambda s: len(ABLATION_STEPS[s]))
    wide["step"] = wide["feature_set"].map(STEPS.index)
    return wide.sort_values(["model", "target", "step"]).drop(columns="step")


def paired_deltas(cv: pd.DataFrame) -> pd.DataFrame:
    """MAE(step) - MAE(previous step) on the same fold. Negative = the new group helps."""
    d = cv[cv["model"].isin(MODELS) & cv["split"].str.startswith("CV")]
    piv = d.pivot_table(index=["model", "target", "split"], columns="feature_set", values="MAE")
    rows = []
    for prev, step in zip(STEPS[:-1], STEPS[1:]):
        if prev not in piv or step not in piv:
            continue
        delta = (piv[step] - piv[prev]).dropna()
        for (m, t), g in delta.groupby(level=[0, 1]):
            per_fold = {s.replace("CV ", "fold_"): round(v, 1) for (_, _, s), v in g.items()}
            rows.append({"model": m, "target": t, "comparison": f"{step} vs {prev}",
                         "added_group": step[-1], **per_fold,
                         "delta_mean": round(g.mean(), 1), "delta_std": round(g.std(), 1),
                         "folds_improved": f"{int((g < 0).sum())}/{len(g)}"})
    return pd.DataFrame(rows)


def by_day_type(dt: pd.DataFrame) -> pd.DataFrame:
    d = dt[(dt["model"].isin(MODELS) & dt["feature_set"].isin(STEPS)) | (dt["model"] == SN)]
    d = d.assign(feature_set=d["feature_set"].where(d["model"] != SN, "seasonal naive"))
    out = d.pivot_table(index=["model", "target", "part", "day_type"], columns="feature_set",
                        values="MAE").reset_index()
    cols = [c for c in ["seasonal naive"] + STEPS if c in out]
    return out[["model", "target", "part", "day_type"] + cols]


def chosen_target(cv: pd.DataFrame, model: str):
    """Same rule as m3_hgb.py: the target with the lower CV MAE on the full set A+B+C+D."""
    d = cv[(cv["model"] == model) & (cv["feature_set"] == "A+B+C+D") & cv["split"].str.startswith("CV")]
    return None if d.empty else d.groupby("target")["MAE"].mean().idxmin()


def figure(cv: pd.DataFrame, dt: pd.DataFrame) -> None:
    panels = [(m, chosen_target(cv, m)) for m in MODELS]
    panels = [(m, t) for m, t in panels if t is not None]
    if not panels:
        print("  no model results yet, figure skipped")
        return
    sn = dt[(dt["model"] == SN) & (dt["part"] == "CV")].set_index("day_type")["MAE"]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.2, 2.9 * len(panels)), sharey=True,
                             squeeze=False)
    x = np.arange(len(DAY_TYPES))
    w = 0.19
    for ax, (model, target) in zip(axes[:, 0], panels):
        d = dt[(dt["model"] == model) & (dt["target"] == target) & (dt["part"] == "CV")]
        for i, step in enumerate(STEPS):
            s = d[d["feature_set"] == step].set_index("day_type")["MAE"].reindex(DAY_TYPES)
            if s.isna().all():
                continue
            ax.bar(x + (i - 1.5) * w, s.values, width=w - 0.02, color=STEP_COLORS[step],
                   label=step, zorder=3)
        ax.scatter(x, sn.reindex(DAY_TYPES).values, marker="_", s=420, linewidths=2,
                   color="#3d3d3d", zorder=4, label="Seasonal naive")
        ax.set_title(f"{model} ({target} target)", fontsize=9, loc="left")
        ax.set_xticks(x)
        ax.set_xticklabels([DAY_LABELS[t] for t in DAY_TYPES], fontsize=8)
        ax.set_ylabel("MAE (MWh)", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    # one legend for all panels, listing every step even if a panel is still incomplete
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(color=STEP_COLORS[s], label=s) for s in STEPS]
    handles.append(Line2D([], [], color="#3d3d3d", linewidth=2, label="Seasonal naive"))
    fig.legend(handles=handles, fontsize=7.5, ncol=5, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005, "CV folds 2019-2023 pooled. Bars: cumulative feature sets "
             "(A calendar+lag, B weather, C national holidays, D religious holidays).",
             fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"F_m3_ablation_day_type.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    cv, dt = load()
    available(cv)
    s, p, b = summary(cv), paired_deltas(cv), by_day_type(dt)
    s.round(3).to_csv(OUT / "ablation_summary.csv", index=False)
    p.to_csv(OUT / "ablation_paired_deltas.csv", index=False)
    b.round(1).to_csv(OUT / "ablation_mae_by_day_type.csv", index=False)
    figure(cv, dt)
    pd.set_option("display.width", 160)
    print("\nAblation summary (MAE in MWh)\n" + s.round(1).to_string(index=False))
    if not p.empty:
        print("\nPaired change vs. previous step (negative = better)\n" + p.to_string(index=False))
    print(f"\nsaved to {OUT}")


if __name__ == "__main__":
    main()
