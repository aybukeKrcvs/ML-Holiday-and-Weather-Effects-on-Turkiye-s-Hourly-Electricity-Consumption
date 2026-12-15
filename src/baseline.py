""" M2: split check, leakage checks and first baselines.

Owner: Lead Data Scientist (Validation & Integrity).
EDA figures and data-quality tables come from eda.py; this script does not repeat them.

Needs data/processed/features_hourly.csv (run build_features.py first) and
data/raw/epias_load_estimation_plan.csv (run fetch_epias.py).

Validation design (decided for M2, reused unchanged in M3):
  * Cross-validation on the training years only, forward chaining with folds that follow
    calendar years: train up to the end of year k-1, validate on year k, for k = 2019..2023
    (5 folds). Every validation fold holds one Ramazan and one Kurban Bayramı.
  * No gap between training and validation part: every feature only uses values known at
    D-1 10:00 (load up to D-2), so the folds cannot leak through the features.
  * The validation year 2024 is scored with models fitted on all training years.
  * The test year 2025 is locked until M4 and is never scored here.
  * Special periods (COVID, earthquake, ...) stay in training; a sensitivity run without
    them is reported next to the main result.

Usage (from src/, like the other scripts):
    python baseline.py
Outputs (results/baseline/):
    leakage_checks.txt             every check, PASS / FAIL
    baseline_metrics.csv           MAE, RMSE, R2, MAPE, skill vs seasonal naive
    baseline_cv_per_fold.csv       the same metrics for every CV fold
    baseline_mae_by_day_type.csv   MAE per day_type, CV folds pooled and validation 2024
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find config.py from any folder

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from build_features import ABLATION_STEPS, FEATURE_SETS, LAG
from config import HORIZON, PROCESSED_DIR, RAW_DIR, ROOT, TRAIN_END, VAL_END

OUT = ROOT / "results" / "baseline"
SEED = 42                         # nothing here is random; M3 models use this seed
CV_YEARS = [2019, 2020, 2021, 2022, 2023]  # validation year of each CV fold

# Columns that must never be model inputs (target, derived from the target, evaluation only)
FORBIDDEN = {"load", "target_ratio", "day_type", "split", "special_period", "was_interpolated",
             "post_religious_week", "is_day_off", "religious_type"}


# --------------------------------------------------------------------------- data
def load_features() -> pd.DataFrame:
    path = PROCESSED_DIR / "features_hourly.csv"
    if not path.exists():
        sys.exit("features_hourly.csv not found: run build_features.py first")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    lep = pd.read_csv(RAW_DIR / "epias_load_estimation_plan.csv", parse_dates=["datetime"])
    df["epias_load_plan"] = lep.set_index("datetime")["load_estimation_plan"].reindex(df.index)
    return df


def year_folds(data: pd.DataFrame, years=CV_YEARS) -> list:
    """Forward-chaining CV with calendar-year folds: (train positions, validation positions).
    M3 must import and use this function so that all models share the same folds."""
    yrs = data.index.year
    return [(np.where(yrs < y)[0], np.where(yrs == y)[0]) for y in years]


# --------------------------------------------------------------------------- checks
def run_checks(df: pd.DataFrame) -> list:
    checks = []

    def check(ok: bool, text: str) -> None:
        checks.append(("PASS: " if ok else "FAIL: ") + text)

    # 1. Split: chronological, no overlap, labels agree with config
    s = df["split"]
    tr, va, te = (df.index[s == k] for k in ("train", "val", "test"))
    checks.append(f"train {tr.min()} .. {tr.max()} ({len(tr)} h)")
    checks.append(f"val   {va.min()} .. {va.max()} ({len(va)} h)")
    checks.append(f"test  {te.min()} .. {te.max()} ({len(te)} h), locked: not scored in M2")
    check(tr.max() < va.min() and va.max() < te.min(), "splits are chronological and do not overlap")
    check(tr.max() <= pd.Timestamp(TRAIN_END) and va.max() <= pd.Timestamp(VAL_END),
          "split labels agree with TRAIN_END / VAL_END in config.py")

    # 2. CV folds: inside the training years, training part always before validation part
    train = df[s == "train"]
    folds = year_folds(train)
    ok = all(len(a) and len(b) and train.index[a].max() < train.index[b].min() for a, b in folds)
    check(ok and all(train.index[b].year.unique().tolist() == [y] for (_, b), y in zip(folds, CV_YEARS)),
          f"{len(folds)} CV folds, validation years {CV_YEARS}, training part always earlier")

    # 3. Forecast horizon: issued at D-1 10:00, so load is known only up to D-2
    check(HORIZON >= 48, f"HORIZON = {HORIZON} h (day-ahead at D-1 10:00 needs >= 48)")

    # 4. Every lag column looks exactly that many hours back, never forward.
    #    Compared on the full hourly series, so the rows dropped by build_features do not matter.
    full = df["load"].asfreq("h")
    for col, lag in [(LAG, HORIZON), ("lag_168", 168)]:
        ref = full.shift(lag).reindex(df.index)
        m = ref.notna() & df[col].notna()
        check(np.allclose(df.loc[m, col], ref[m]), f"{col} equals load shifted by {lag} h")
    known = full.shift(HORIZON)
    for col, hours in [("level_7d", 168), ("level_28d", 28 * 24)]:
        ref = known.rolling(hours, min_periods=hours).mean().reindex(df.index)
        m = ref.notna() & df[col].notna()
        check(np.allclose(df.loc[m, col], ref[m]), f"{col} is the mean of the {hours} h ending at t-{HORIZON}")
    for col, lag in [(f"{LAG}_is_day_off", HORIZON), ("lag168_is_day_off", 168)]:
        if col in df and "is_day_off" in df:
            ref = df["is_day_off"].asfreq("h").shift(lag).reindex(df.index)
            m = ref.notna()
            check(bool((df.loc[m, col] == ref[m]).all()), f"{col} refers to the day off {lag} h earlier")

    # 5. Feature lists: no forbidden column, every feature exists, four ablation steps
    used = set().union(*ABLATION_STEPS.values())
    bad = sorted(used & FORBIDDEN)
    check(not bad, f"no target / evaluation-only column is a feature {bad if bad else ''}".strip())
    missing = sorted(used - set(df.columns))
    check(not missing, f"every feature exists in features_hourly.csv {missing if missing else ''}".strip())
    check(list(ABLATION_STEPS) == ["A", "A+B", "A+B+C", "A+B+C+D"],
          f"ablation steps {list(ABLATION_STEPS)} match the proposal (A -> +B -> +C -> +D)")
    check(not df.loc[:, sorted(used & set(df.columns))].isna().any().any(),
          "no missing values in any feature column")

    # 6. Preprocessing is fitted inside each fold (shown with the M3 pipeline on fold 1)
    a, b = folds[0]
    pipe = make_pipeline(FEATURE_SETS["A"], DummyRegressor()).fit(train.iloc[a], train["load"].iloc[a])
    scaler = pipe.named_steps["prep"].named_transformers_["num"]
    check(np.allclose(scaler.mean_, train.iloc[a][FEATURE_SETS["A"]].mean()),
          "scaler statistics come from the training part of the fold only")
    return checks


# --------------------------------------------------------------------------- models
def make_pipeline(features: list, model) -> Pipeline:
    """The pipeline every M3 model will use: scaling is fitted on the training part only."""
    prep = ColumnTransformer([("num", StandardScaler(), features)], remainder="drop")
    return Pipeline([("prep", prep), ("model", model)])


def metrics(y, p, ref) -> dict:
    e = y - p
    mae = e.abs().mean()
    return {"MAE": mae, "RMSE": np.sqrt((e ** 2).mean()),
            "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
            "MAPE": (e.abs() / y).mean() * 100,
            "skill_vs_SN": 1 - mae / (y - ref).abs().mean()}


def predictions(fit: pd.DataFrame, held: pd.DataFrame) -> dict:
    """Baseline forecasts for the rows of `held`; only the mean model is fitted (on `fit`)."""
    dummy = make_pipeline(FEATURE_SETS["A"], DummyRegressor(strategy="mean"))
    dummy.fit(fit, fit["load"])
    return {
        "seasonal_naive_168h": held["lag_168"],
        f"persistence_{HORIZON}h": held[LAG],
        "mean_of_training_data": pd.Series(dummy.predict(held), index=held.index),
    }


def abs_errors(held: pd.DataFrame, preds: dict) -> pd.DataFrame:
    err = pd.DataFrame({n: (held["load"] - p).abs() for n, p in preds.items()})
    err["day_type"] = held["day_type"]
    return err


def evaluate(df: pd.DataFrame) -> tuple:
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    rows, fold_rows, cv_errors = [], [], []

    # (a) Year-fold CV on the training years: mean +- sd over the 5 folds
    for label, data in [("train CV, 5 year folds", train),
                        ("train CV, special periods removed", train[train["special_period"] == "none"])]:
        per_model = {}
        for (a, b), year in zip(year_folds(data), CV_YEARS):
            fit, held = data.iloc[a], data.iloc[b]
            preds = predictions(fit, held)
            if label.endswith("folds"):
                cv_errors.append(abs_errors(held, preds))
            for name, p in preds.items():
                m = metrics(held["load"], p, held["lag_168"])
                per_model.setdefault(name, []).append(m)
                fold_rows.append({"run": label, "fold_year": year, "model": name, **m})
        for name, folds in per_model.items():
            f = pd.DataFrame(folds)
            rows.append({"model": name, "evaluated_on": label,
                         **{k: f"{f[k].mean():.3f} ± {f[k].std():.3f}" for k in f}})

    # (b) Validation year 2024, mean model fitted on all training years
    preds = predictions(train, val)
    preds["epias_official_day_ahead"] = val["epias_load_plan"]
    for name, p in preds.items():
        rows.append({"model": name, "evaluated_on": "validation 2024",
                     **{k: f"{v:.3f}" for k, v in metrics(val["load"], p, val["lag_168"]).items()}})

    # (c) MAE by day type (day_type is an evaluation label, never a feature)
    parts = []
    for label, err in [("train CV (5 folds pooled)", pd.concat(cv_errors)),
                       ("validation 2024", abs_errors(val, preds))]:
        t = err.groupby("day_type").mean().round(0)
        t.insert(0, "hours", err.groupby("day_type").size())
        t.insert(0, "evaluated_on", label)
        parts.append(t)
    by_type = pd.concat(parts).reset_index().sort_values(["evaluated_on", "seasonal_naive_168h"],
                                                          ascending=[False, False])
    return pd.DataFrame(rows), pd.DataFrame(fold_rows), by_type


# --------------------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_features()

    checks = run_checks(df)
    print("== split and leakage checks\n" + "\n".join(checks))
    (OUT / "leakage_checks.txt").write_text("\n".join(checks) + "\n", encoding="utf-8")
    if any(c.startswith("FAIL") for c in checks):
        print("\n[warn] at least one check failed: fix it before reporting the baselines")

    table, per_fold, by_type = evaluate(df)
    pd.set_option("display.width", 170)
    print("\n== baselines (test 2025 not scored)\n" + table.to_string(index=False))
    print("\n== MAE (MWh) by day type\n" + by_type.to_string(index=False))
    table.to_csv(OUT / "baseline_metrics.csv", index=False)
    per_fold.round(4).to_csv(OUT / "baseline_cv_per_fold.csv", index=False)
    by_type.to_csv(OUT / "baseline_mae_by_day_type.csv", index=False)
    print(f"\nsaved to {OUT}")


if __name__ == "__main__":
    main()