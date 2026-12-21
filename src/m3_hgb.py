"""M3: HistGradientBoostingRegressor, hyperparameter tuning and raw vs. relative target.

Owner: Lead ML Engineer (Modeling & Reproducibility).

What this script does
  * Tunes HistGradientBoostingRegressor with RandomizedSearchCV on the five calendar-year
    folds of the training years (year_folds from baseline.py, same folds as every model).
  * Compares two targets with everything else fixed (controlled comparison #2):
      raw       the model predicts load in MWh
      relative  the model predicts load / level_7d; the prediction is multiplied back by
                level_7d, so both targets are scored in MWh on the same hours
    Trees cannot predict values outside the range seen in training, so with the raw target
    they tend to under-predict later, higher-demand years. The relative target removes most
    of the level from the target.
  * The target is chosen on CV MAE only. 2024 is scored once with the chosen settings,
    refitted on all training years. 2025 is never touched.

Decisions
  * early_stopping=False: early stopping would hold out a RANDOM 10 % of the rows, i.e. look
    at hours from the future of a time series. max_iter is tuned instead.
  * Equal tuning budget for every model: N_ITER random settings x 5 folds, seed 42.
  * Scoring: mean absolute error in MWh for both targets.

Usage (from src/):
    python m3_hgb.py                       # full feature set A+B+C+D, both targets
    python m3_hgb.py --features A+B        # same tuning for one ablation step
    python m3_hgb.py --n-iter 3            # quick test run
Outputs (results/m3/), file names end with the feature set, e.g. _ABCD:
    hgb_search_<target>_<set>.csv      every tried setting with its CV MAE (the tuning log)
    hgb_cv_per_fold_<set>.csv          best setting per target: metrics on every CV fold
    hgb_metrics_<set>.csv              CV mean +/- std and validation 2024, both targets
    hgb_mae_by_day_type_<set>.csv      MAE per day_type (CV pooled and 2024)
    hgb_tuning_budget_<set>.csv        search space, budget and chosen values (report table)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV

from baseline import FORBIDDEN, SEED, load_features, make_pipeline, metrics, year_folds
from build_features import ABLATION_STEPS
from config import ROOT

OUT = ROOT / "results" / "m3"
N_ITER = 30          # tuning budget, identical for every M3 model

# Search space. Wide enough to include very simple and fairly complex models.
# Revised once (21 Dec): in the first search (commit abb42ef) the best settings sat at the
# upper bounds of max_iter (800) and l2_regularization (1.0), so both ranges were widened.
# The decision used the training-year CV scores only; 2024 was not looked at.
SEARCH_SPACE = {
    "model__learning_rate": loguniform(0.02, 0.2),     # contribution of each tree
    "model__max_iter": randint(200, 1501),             # number of trees (was 100-800)
    "model__max_leaf_nodes": randint(15, 128),         # complexity of each tree
    "model__min_samples_leaf": randint(10, 201),       # few holiday hours -> keep leaves large
    "model__l2_regularization": loguniform(0.01, 10.0),  # shrinks leaf values (was 0-1)
}


class RelativeTarget(BaseEstimator, RegressorMixin):
    """Fits `estimator` on load / level_7d and returns predictions in MWh.

    level_7d is the mean load of the 7 days ending 48 h before the hour, so it is known at
    forecast time and the back-transformation leaks nothing."""

    def __init__(self, estimator, level_col="level_7d"):
        self.estimator = estimator
        self.level_col = level_col

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y / X[self.level_col])
        return self

    def predict(self, X):
        return self.estimator_.predict(X) * X[self.level_col].to_numpy()


def build_model(features: list, target: str):
    pipe = make_pipeline(features, HistGradientBoostingRegressor(early_stopping=False,
                                                                 random_state=SEED))
    if target == "raw":
        return pipe, SEARCH_SPACE
    return RelativeTarget(pipe), {f"estimator__{k}": v for k, v in SEARCH_SPACE.items()}


def tune(train: pd.DataFrame, features: list, target: str, n_iter: int) -> RandomizedSearchCV:
    model, space = build_model(features, target)
    search = RandomizedSearchCV(model, space, n_iter=n_iter, cv=year_folds(train),
                                scoring="neg_mean_absolute_error", refit=False,
                                random_state=SEED, n_jobs=-1, return_train_score=True)
    search.fit(train, train["load"])
    return search


def score(y: pd.Series, p: pd.Series, held: pd.DataFrame) -> dict:
    r = metrics(y, p, held["lag_168"])
    r["bias"] = (y - p).mean()          # > 0: the model under-predicts on average
    return r


def evaluate_best(train, val, best_model, label: str):
    """Refits the chosen setting on every fold (CV metrics, train-val gap) and on all
    training years (validation 2024). Returns per-fold rows and absolute errors."""
    rows, errs = [], []
    for year, (a, b) in zip([2019, 2020, 2021, 2022, 2023], year_folds(train)):
        fit, held = train.iloc[a], train.iloc[b]
        m = clone(best_model).fit(fit, fit["load"])
        p = pd.Series(m.predict(held), index=held.index)
        p_fit = pd.Series(m.predict(fit), index=fit.index)
        r = score(held["load"], p, held)
        r["train_MAE"] = (fit["load"] - p_fit).abs().mean()
        rows.append({"target": label, "split": f"CV {year}", **r})
        errs.append(pd.DataFrame({"abs_err": (held["load"] - p).abs(),
                                  "day_type": held["day_type"], "part": "CV"}))
    m = clone(best_model).fit(train, train["load"])
    p = pd.Series(m.predict(val), index=val.index)
    p_fit = pd.Series(m.predict(train), index=train.index)
    r = score(val["load"], p, val)
    r["train_MAE"] = (train["load"] - p_fit).abs().mean()
    rows.append({"target": label, "split": "Val 2024", **r})
    errs.append(pd.DataFrame({"abs_err": (val["load"] - p).abs(),
                              "day_type": val["day_type"], "part": "Val 2024"}))
    return rows, pd.concat(errs).assign(target=label)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="A+B+C+D", choices=list(ABLATION_STEPS))
    ap.add_argument("--n-iter", type=int, default=N_ITER)
    ap.add_argument("--targets", nargs="+", default=["raw", "relative"])
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.features.replace("+", "")
    features = ABLATION_STEPS[args.features]
    assert not set(features) & FORBIDDEN, "a forbidden column is used as a feature"

    df = load_features()
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    print(f"features {args.features} ({len(features)}), train {len(train)} h, val {len(val)} h, "
          f"budget {args.n_iter} settings x 5 folds")

    per_fold, errors, budget = [], [], []
    for target in args.targets:
        t0 = time.time()
        search = tune(train, features, target, args.n_iter)
        log = pd.DataFrame(search.cv_results_)
        log.to_csv(OUT / f"hgb_search_{target}_{tag}.csv", index=False)
        best = search.best_params_
        print(f"[{target}] best CV MAE {-search.best_score_:.1f} MWh "
              f"({time.time() - t0:.0f} s)")

        model, _ = build_model(features, target)
        model.set_params(**best)
        rows, err = evaluate_best(train, val, model, target)
        per_fold += rows
        errors.append(err)
        budget.append({"model": "HistGradientBoosting", "target": target,
                       "feature_set": args.features, "n_iter": args.n_iter, "cv_folds": 5,
                       "search_space": "; ".join(f"{k.split('__')[-1]}: {v.dist.name}{v.args}"
                                                 for k, v in SEARCH_SPACE.items()),
                       "chosen": "; ".join(f"{k.split('__')[-1]}={v:.4g}" if isinstance(v, float)
                                           else f"{k.split('__')[-1]}={v}"
                                           for k, v in best.items()),
                       "best_cv_MAE": -search.best_score_})

    folds = pd.DataFrame(per_fold)
    folds.round(4).to_csv(OUT / f"hgb_cv_per_fold_{tag}.csv", index=False)

    cols = ["MAE", "RMSE", "MAPE", "R2", "skill_vs_SN", "bias", "train_MAE"]
    cv = folds[folds["split"].str.startswith("CV")].groupby("target")[cols].agg(["mean", "std"])
    cv.columns = [f"{c}_{s}" for c, s in cv.columns]
    va = folds[folds["split"] == "Val 2024"].set_index("target")[cols].add_suffix("_val2024")
    table = cv.join(va)
    table["train_val_gap_val2024"] = table["MAE_val2024"] - table["train_MAE_val2024"]
    table.round(3).to_csv(OUT / f"hgb_metrics_{tag}.csv")

    by_type = (pd.concat(errors).groupby(["target", "part", "day_type"])["abs_err"]
               .agg(["mean", "size"]).round(1).rename(columns={"mean": "MAE", "size": "hours"}))
    by_type.to_csv(OUT / f"hgb_mae_by_day_type_{tag}.csv")
    pd.DataFrame(budget).to_csv(OUT / f"hgb_tuning_budget_{tag}.csv", index=False)

    chosen = table["MAE_mean"].idxmin()
    print("\n" + table[["MAE_mean", "MAE_std", "bias_mean", "MAE_val2024", "bias_val2024",
                        "train_val_gap_val2024"]].round(1).to_string())
    print(f"\nchosen target on CV MAE: {chosen}")
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()