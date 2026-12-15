"""M2 exploratory data analysis: data-quality checks, outlier screening and figures F1-F6.

Every analysis here uses the TRAINING period only (2018-2023). Validation (2024) and test
(2025) data are not looked at, so no modelling decision is informed by them.
The only exception is the structural audit (row, missing and duplicate counts per split),
which checks that the data exist but does not look at any consumption value.

Usage (from src/):
    python eda.py
Outputs:
    results/eda/figures/F*.pdf   vector figures for the LaTeX report (single IEEE column)
    results/eda/figures/F*.png   previews (also shown in the notebook)
    results/eda/tables/*.csv     quality, outlier and leakage-audit tables
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_features import FEATURE_SETS
from check_holidays import typical_ratio
from config import (COOLING_BASE, HEATING_BASE, PROCESSED_DIR, RAW_DIR, ROOT,
                    SPECIAL_PERIODS, TRAIN_END, VAL_END)
from holiday_calendar import build_holiday_table

FIG_DIR = ROOT / "results" / "eda" / "figures"
TAB_DIR = ROOT / "results" / "eda" / "tables"

# Residual outlier rule (method c): robust z-score of (load - lag_168) above this value
ROBUST_Z_THRESHOLD = 5.0
# Daily rule (method b): consumption / typical same weekday below or above these values
RATIO_LOW, RATIO_HIGH = 0.85, 1.15

# IEEE single column: 3.5 in wide, 8 pt text, embedded TrueType fonts (IEEE PDF eXpress)
plt.rcParams.update({
    "figure.figsize": (3.5, 2.3),
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 0.9,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


# ------------------------------------------------------------------ data access
def load_raw() -> pd.Series:
    df = pd.read_csv(RAW_DIR / "epias_realtime_consumption.csv", parse_dates=["datetime"])
    return df.set_index("datetime")["realtime_consumption"]


def load_features_train() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "features_hourly.csv", index_col=0, parse_dates=True)
    return df[df["split"] == "train"]


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ quality checks
def structural_audit(raw: pd.Series) -> pd.DataFrame:
    """Counts only (no values): rows, expected hours, missing and duplicated timestamps."""
    rows = []
    bounds = {"train": (None, TRAIN_END), "val": (TRAIN_END, VAL_END), "test": (VAL_END, None)}
    for split, (a, b) in bounds.items():
        idx = raw.index
        m = np.ones(len(idx), bool)
        if a:
            m &= idx > pd.Timestamp(a)
        if b:
            m &= idx <= pd.Timestamp(b)
        s = raw[m]
        full = pd.date_range(s.index.min().normalize(), s.index.max(), freq="h")
        rows.append({"split": split, "first_hour": s.index.min(), "last_hour": s.index.max(),
                     "rows": len(s), "expected_hours": len(full),
                     "missing_hours": len(full.difference(s.index)),
                     "duplicated_timestamps": int(s.index.duplicated().sum()),
                     "missing_values": int(s.isna().sum())})
    return pd.DataFrame(rows)


def value_checks(train_load: pd.Series) -> pd.DataFrame:
    """Train only: range, placeholder codes and distribution shape of the target."""
    s = train_load.dropna()
    return pd.DataFrame([
        ("count (hours)", len(s)),
        ("mean (MWh)", s.mean()), ("std (MWh)", s.std()),
        ("min (MWh)", s.min()), ("min at", s.idxmin()),
        ("max (MWh)", s.max()), ("max at", s.idxmax()),
        ("zero or negative values", int((s <= 0).sum())),
        ("typical placeholder codes (-1, 0, 9999, 99999)",
         int(s.isin([-1, 0, 9999, 99999]).sum())),
        ("skewness", s.skew()), ("excess kurtosis", s.kurt()),
    ], columns=["check", "value"])


def outliers_daily_ratio(train_load: pd.Series) -> pd.DataFrame:
    """Method (b): days whose total is far from a typical same weekday (robust to trend)."""
    daily = train_load.resample("D").sum() / 1000
    r = typical_ratio(daily).rename("ratio")
    t = build_holiday_table().set_index("date").reindex(daily.index)
    out = pd.DataFrame({"daily_GWh": daily.round(1), "ratio": r.round(3)})
    out["explained_by_holiday_table"] = ((t["is_day_off"] == 1) | (t["is_religious_arife"] == 1)
                                         | (t["is_national_arife"] == 1)
                                         | (t["is_religious_extended"] == 1)).values
    out["special_period"] = _special_period_of(out.index)
    return out[(out["ratio"] < RATIO_LOW) | (out["ratio"] > RATIO_HIGH)].sort_values("ratio")


def outliers_residual(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Method (c): hours where the seasonal naive forecast (lag_168) is extremely wrong.
    Robust z = (res - median) / (1.4826 * MAD), so the extremes themselves do not inflate
    the scale (a plain std would be pulled up by the holiday errors)."""
    res = train["load"] - train["lag_168"]
    mad = (res - res.median()).abs().median()
    z = (res - res.median()) / (1.4826 * mad)
    flagged = train.loc[z.abs() > ROBUST_Z_THRESHOLD, ["load", "lag_168", "day_type",
                                                       "special_period"]].copy()
    flagged["residual"] = res[flagged.index]
    flagged["robust_z"] = z[flagged.index].round(1)
    summary = (flagged.assign(hours=1).groupby("day_type")["hours"].sum()
               .rename("flagged_hours").to_frame())
    summary["share_of_flagged_%"] = (100 * summary["flagged_hours"]
                                     / summary["flagged_hours"].sum()).round(1)
    summary["hours_of_this_type_in_train"] = train["day_type"].value_counts()
    return flagged.sort_values("robust_z"), summary.sort_values("flagged_hours", ascending=False)


def leakage_audit(columns) -> pd.DataFrame:
    """Role of every column of features_hourly.csv: which ones may enter a model."""
    group_of = {c: g for g, cols in FEATURE_SETS.items() for c in cols}
    reasons = {
        "load": "target",
        "target_ratio": "FORBIDDEN: computed from the target (load / level_7d)",
        "was_interpolated": "not a feature: data-cleaning bookkeeping",
        "day_type": "evaluation only: error breakdown by day type",
        "split": "evaluation only: train/val/test label",
        "special_period": "evaluation only: unusual-period label (not known in advance)",
        "post_religious_week": "evaluation only: error breakdown",
        "is_day_off": "helper: used to build the lag_*_is_day_off features",
        "religious_type": "helper: text column, encoded as is_ramazan / is_kurban",
        "is_national_arife_afternoon": "not used: replaced by the full-day national arife "
                                       "flag, encoded like the religious arife",
        "is_religious_arife_afternoon": "not used: replaced by the full-day religious arife "
                                        "flag (load is low from the morning, see F4)",
    }
    rows = []
    for c in columns:
        if c in group_of:
            rows.append((c, f"feature, group {group_of[c]}", "known at D-1 10:00"))
        else:
            rows.append((c, "not a feature", reasons.get(c, "CHECK: role not documented")))
    return pd.DataFrame(rows, columns=["column", "role", "note"])


def _special_period_of(index) -> list:
    labels = []
    for d in index:
        lab = "none"
        for name, (a, b) in SPECIAL_PERIODS.items():
            if pd.Timestamp(a) <= d <= pd.Timestamp(b) + pd.Timedelta(hours=23):
                lab = name
        labels.append(lab)
    return labels


# ------------------------------------------------------------------ figures
def fig1_daily_series(train_load: pd.Series) -> None:
    """F1: trend and seasonality -> lag/level features and a chronological split."""
    daily = train_load.resample("D").sum() / 1000
    fig, ax = plt.subplots()
    for name, (a, b) in SPECIAL_PERIODS.items():
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1),
                   color="0.85", lw=0, zorder=0)
    ax.plot(daily.index, daily.values, color="0.55", lw=0.4, label="daily total")
    ax.plot(daily.index, daily.rolling(28, center=True).mean(), color="black", lw=1.1,
            label="28-day mean")
    yearly = daily.groupby(daily.index.year).mean()
    for y, v in yearly.items():
        ax.hlines(v, pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31"),
                  colors="black", linestyles="--", lw=0.8)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color="0.55", lw=0.6, label="daily total"),
               Line2D([], [], color="black", lw=1.1, label="28-day mean"),
               Line2D([], [], color="black", ls="--", lw=0.8, label="yearly mean"),
               Patch(color="0.85", label="special period")]
    ax.set_ylabel("Consumption (GWh/day)")
    ax.legend(handles=handles, loc="lower right", frameon=False, ncol=2)
    save(fig, "F1_daily_consumption_train")


def fig2_load_vs_temperature(train: pd.DataFrame) -> None:
    """F2: U-shaped temperature response -> degree-hour features and base temperatures."""
    ordinary = train[(train["day_type"] == "ordinary") & (train["is_weekend"] == 0)]
    d = ordinary.groupby(ordinary.index.normalize()).agg(load=("load", "mean"),
                                                         temp=("temp", "mean"))
    years = d.index.year
    fig, ax = plt.subplots()
    sc = ax.scatter(d["temp"], d["load"] / 1000, c=years, cmap="viridis", s=2, lw=0)
    ax.axvline(HEATING_BASE, color="black", ls="--", lw=0.8)
    ax.axvline(COOLING_BASE, color="black", ls=":", lw=0.8)
    ax.text(HEATING_BASE, ax.get_ylim()[1], f" {HEATING_BASE:.0f}°C", va="top", ha="right")
    ax.text(COOLING_BASE, ax.get_ylim()[1], f" {COOLING_BASE:.0f}°C", va="top", ha="left")
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("Year")
    ax.set_xlabel("Population-weighted daily mean temperature (°C)")
    ax.set_ylabel("Mean hourly load (GWh)")
    save(fig, "F2_load_vs_temperature_train")


def fig3_day_types(train_load: pd.Series) -> pd.DataFrame:
    """F3: size of each holiday effect -> separate national (C) and religious (D) groups."""
    from check_holidays import event_comparison_table
    daily = train_load.resample("D").sum() / 1000
    tab = event_comparison_table(daily, build_holiday_table())
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    y = np.arange(len(tab))
    ax.barh(y, 1 - tab["mean"], color="0.6", edgecolor="black", lw=0.4)
    ax.errorbar(1 - tab["mean"], y, xerr=[tab["mean"] - tab["min"], tab["max"] - tab["mean"]],
                fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5)
    ax.set_yticks(y, [f"{n} (n={k})" for n, k in zip(tab.index, tab["n"])])
    ax.invert_yaxis()
    ax.set_xlabel("Drop vs. typical same weekday (fraction)")
    ax.grid(axis="y", visible=False)
    save(fig, "F3_day_type_effects_train")
    return tab


def fig4_hourly_profiles(train: pd.DataFrame) -> None:
    """F4: intraday shape by day type -> hourly target, arife-afternoon feature and its limit.
    Each hour is divided by level_7d (mean load of the week before) to remove the trend."""
    rel = train["load"] / train["level_7d"]
    wd = train.index.day_of_week
    groups = {
        "working weekday": (train["day_type"] == "ordinary") & (wd < 5),
        "Sunday": (train["day_type"] == "ordinary") & (wd == 6),
        "religious arife": (train["day_type"] == "religious_arife") & (wd < 5),
        "religious holiday": train["day_type"] == "religious_holiday",
        "national holiday": (train["day_type"] == "national_holiday") & (wd < 5),
    }
    # grey level + line style + marker, so every curve is distinct when printed in grey
    styles = [("black", "-", None), ("0.45", "--", None), ("black", "-", "o"),
              ("black", ":", None), ("0.45", "-", "s")]
    fig, ax = plt.subplots()
    for (name, m), (col, ls, mk) in zip(groups.items(), styles):
        prof = rel[m].groupby(train.index[m].hour).mean()
        n_days = int(m.sum() / 24)
        ax.plot(prof.index, prof.values, ls=ls, color=col, marker=mk, markersize=2.5,
                markevery=3, lw=1.0, label=f"{name} (n={n_days})")
    ax.axvline(13, color="0.5", lw=0.6)
    ax.text(13.2, ax.get_ylim()[0], "13:00", va="bottom", fontsize=6, color="0.3")
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Load / previous-week mean")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "F4_hourly_profiles_train")


def fig5_acf(train_load: pd.Series, max_lag: int = 24 * 15) -> None:
    """F5: autocorrelation -> peaks at 24 h and 168 h support lag_48 / lag_168.
    Computed on the load minus its 28-day trailing mean, so the multi-year trend does not
    push every autocorrelation towards 1."""
    x = (train_load - train_load.rolling(24 * 28, min_periods=24 * 28).mean()).dropna()
    x = (x - x.mean()).to_numpy()
    denom = np.dot(x, x)
    acf = np.array([np.dot(x[:-k], x[k:]) / denom for k in range(1, max_lag + 1)])
    lags = np.arange(1, max_lag + 1)
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    ax.vlines(lags, 0, acf, color="0.4", lw=0.4)
    for k, ls in [(48, "--"), (168, ":"), (336, ":")]:
        ax.axvline(k, color="black", ls=ls, lw=0.8)
        ax.text(k + 4, 0.97, f"{k} h", ha="left", va="top", fontsize=6)
    ax.set_ylim(min(acf.min(), 0) - 0.05, 1.05)
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("Autocorrelation")
    save(fig, "F5_autocorrelation_train")
    pd.DataFrame({"lag_h": lags, "acf": acf}).to_csv(TAB_DIR / "acf_train.csv", index=False)


def fig6_distribution(train_load: pd.Series) -> None:
    """F6: target distribution -> is a transformation (e.g. log) needed?"""
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    ax.hist(train_load / 1000, bins=80, color="0.6", edgecolor="black", lw=0.2)
    ax.set_xlabel("Hourly consumption (GWh)")
    ax.set_ylabel("Hours")
    ax.text(0.02, 0.95, f"skew = {train_load.skew():.2f}", transform=ax.transAxes,
            va="top", fontsize=7)
    save(fig, "F6_target_distribution_train")


# ------------------------------------------------------------------ main
def main() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    train = load_features_train()
    train_load = raw.loc[:TRAIN_END]   # raw series: includes the first 719 h dropped for lags

    print("=== EDA on TRAINING period only:", train_load.index.min(), "->",
          train_load.index.max(), "===")

    audit = structural_audit(raw)
    audit.to_csv(TAB_DIR / "structural_audit.csv", index=False)
    print("\nStructural audit (counts only, all splits):\n", audit.to_string(index=False))

    vals = value_checks(train_load)
    vals.to_csv(TAB_DIR / "value_checks_train.csv", index=False)
    print("\nValue checks (train):\n", vals.to_string(index=False))

    daily_out = outliers_daily_ratio(train_load)
    daily_out.to_csv(TAB_DIR / "outliers_daily_ratio_train.csv")
    unexplained = daily_out[~daily_out["explained_by_holiday_table"]]
    print(f"\nDaily-ratio outliers (b): {len(daily_out)} days outside "
          f"[{RATIO_LOW}, {RATIO_HIGH}], {len(unexplained)} not explained by the holiday table")
    print(unexplained.head(15).to_string())

    flagged, summary = outliers_residual(train)
    flagged.to_csv(TAB_DIR / "outliers_residual_train.csv")
    summary.to_csv(TAB_DIR / "outliers_residual_summary_train.csv")
    print(f"\nResidual outliers (c): {len(flagged)} hours with |robust z| > "
          f"{ROBUST_Z_THRESHOLD}, by day type:\n{summary.to_string()}")

    audit_cols = leakage_audit(pd.read_csv(PROCESSED_DIR / "features_hourly.csv", nrows=1,
                                           index_col=0).columns)
    audit_cols.to_csv(TAB_DIR / "leakage_audit.csv", index=False)
    undocumented = audit_cols[audit_cols["note"].str.startswith("CHECK")]
    print(f"\nLeakage audit: {len(audit_cols)} columns, "
          f"{(audit_cols['role'].str.startswith('feature')).sum()} features, "
          f"{len(undocumented)} undocumented")
    if len(undocumented):
        print(undocumented.to_string(index=False))

    fig1_daily_series(train_load)
    fig2_load_vs_temperature(train)
    tab = fig3_day_types(train_load)
    tab.to_csv(TAB_DIR / "day_type_effects_train.csv")
    fig4_hourly_profiles(train)
    fig5_acf(train_load)
    fig6_distribution(train_load)
    print(f"\nFigures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
