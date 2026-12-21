"""M3: shared infrastructure for every candidate model.

Owner: Lead Data Scientist (Validation & Integrity).

Every M3 script (m3_linear.py, m3_hgb.py, the random forest script and the ablation) uses
the functions below, so that all models share
  * the same data and the same five calendar-year folds (year_folds from baseline.py),
  * the same tuning rule: RandomizedSearchCV, N_ITER settings x 5 folds, MAE, seed 42,
  * the same metrics, computed by one function, written to the same files.

Rules
  * Tuning uses the five CV folds of the training years only.
  * 2024 is scored once per configuration, with the chosen settings refitted on all
    training years. It is never used to choose settings.
  * 2025 (test) is never loaded into a model or scored here.

Shared output files (results/m3/). A configuration is (model, target, feature_set);
running a script again REPLACES the rows of its own configuration and keeps all others.
    m3_cv_results.csv          one row per configuration and split (CV 2019 ... CV 2023,
                               Val 2024): MAE, RMSE, R2, MAPE, skill_vs_SN, bias, train_MAE,
                               gap (= MAE - train_MAE)
    m3_summary.csv             unified table: CV mean and std of every metric + Val 2024
    m3_mae_by_day_type.csv     MAE per day_type, CV folds pooled and Val 2024
    m3_tuning_budget.csv       search space, budget and chosen settings per configuration
    m3_predictions_val2024.csv hourly 2024 predictions (for residual plots)
    search/<config>.csv        every tried setting with its CV score (the tuning log)

Typical use in a model script:
    from m3_common import load_split, tune, evaluate, record_budget, N_ITER
    train, val = load_split()
    search = tune(model, space, train, "Ridge_raw_ABCD")
    model.set_params(**search.best_params_)
    evaluate(model, train, val, model_name="ElasticNet", target="raw", feature_set="A+B+C+D")
    record_budget("ElasticNet", "raw", "A+B+C+D", space, search)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import RandomizedSearchCV

from baseline import CV_YEARS, FORBIDDEN, SEED, load_features, metrics, year_folds
from build_features import ABLATION_STEPS
from config import ROOT

OUT = ROOT / "results" / "m3"
N_ITER = 30                       # tuning budget, identical for every M3 model
KEY = ["model", "target", "feature_set"]
METRICS = ["MAE", "RMSE", "R2", "MAPE", "skill_vs_SN", "bias", "train_MAE", "gap"]


# --------------------------------------------------------------------------- data
def load_split() -> tuple:
    """Training years (2018-2023) and validation year (2024). The test year is dropped here,
    so no M3 script can touch it by accident."""
    df = load_features()
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    assert train.index.max() < val.index.min()
    assert (df["split"] == "test").sum() > 0 and "test" not in set(train["split"]) | set(val["split"])
    return train, val


def features_of(feature_set: str) -> list:
    features = ABLATION_STEPS[feature_set]
    assert not set(features) & FORBIDDEN, "a forbidden column is used as a feature"
    return features


def tag(feature_set: str) -> str:
    return feature_set.replace("+", "")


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


def wrap_target(model, space: dict, target: str) -> tuple:
    """raw: model as given. relative: model wrapped in RelativeTarget, search space renamed."""
    if target == "raw":
        return model, space
    if target == "relative":
        return RelativeTarget(model), {f"estimator__{k}": v for k, v in space.items()}
    raise ValueError(target)


# --------------------------------------------------------------------------- tuning
def tune(model, space: dict, train: pd.DataFrame, config_name: str,
         n_iter: int = N_ITER) -> RandomizedSearchCV:
    """RandomizedSearchCV on the five calendar-year folds of the training years only."""
    search = RandomizedSearchCV(model, space, n_iter=n_iter, cv=year_folds(train),
                                scoring="neg_mean_absolute_error", refit=False,
                                random_state=SEED, n_jobs=-1, return_train_score=True)
    search.fit(train, train["load"])
    (OUT / "search").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(search.cv_results_).to_csv(OUT / "search" / f"{config_name}.csv", index=False)
    return search


def _describe(dist) -> str:
    if hasattr(dist, "dist"):                       # scipy frozen distribution
        return f"{dist.dist.name}{dist.args}"
    return str(list(dist)) if isinstance(dist, (list, tuple)) else str(dist)


def _fmt(v) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def record_budget(model_name: str, target: str, feature_set: str, space: dict,
                  search: RandomizedSearchCV) -> None:
    """One row per configuration in m3_tuning_budget.csv (the tuning table of the report)."""
    row = {"model": model_name, "target": target, "feature_set": feature_set,
           "n_iter": len(search.cv_results_["params"]), "cv_folds": search.n_splits_,
           "scoring": "MAE (MWh)",
           "search_space": "; ".join(f"{k.split('__')[-1]}: {_describe(v)}"
                                     for k, v in space.items()),
           "chosen": "; ".join(f"{k.split('__')[-1]}={_fmt(v)}"
                               for k, v in search.best_params_.items()),
           "best_cv_MAE": round(-search.best_score_, 1)}
    _upsert(pd.DataFrame([row]), OUT / "m3_tuning_budget.csv")


# --------------------------------------------------------------------------- evaluation
def _score(fit: pd.DataFrame, held: pd.DataFrame, p_held, p_fit) -> dict:
    r = metrics(held["load"], p_held, held["lag_168"])
    r["bias"] = (held["load"] - p_held).mean()          # > 0: under-prediction on average
    r["train_MAE"] = np.nan if p_fit is None else (fit["load"] - p_fit).abs().mean()
    r["gap"] = r["MAE"] - r["train_MAE"]
    return r


def evaluate(model, train: pd.DataFrame, val: pd.DataFrame, *, model_name: str,
             target: str, feature_set: str) -> pd.DataFrame:
    """Scores ONE configuration with already chosen settings and writes the shared files.

    CV: refits on the years before each fold year, scores that year (and the fitted years,
    for the train-validation gap). Val 2024: refits on all training years, scores 2024 once.
    `model` must take the full DataFrame (a Pipeline that selects its own columns)."""
    key = {"model": model_name, "target": target, "feature_set": feature_set}
    rows, errs = [], []
    splits = [(f"CV {y}", train.iloc[a], train.iloc[b])
              for y, (a, b) in zip(CV_YEARS, year_folds(train))]
    splits.append(("Val 2024", train, val))
    val_pred = None
    for name, fit, held in splits:
        m = clone(model).fit(fit, fit["load"])
        p_held = pd.Series(m.predict(held), index=held.index)
        p_fit = pd.Series(m.predict(fit), index=fit.index)
        rows.append({**key, "split": name, **_score(fit, held, p_held, p_fit)})
        errs.append(pd.DataFrame({"abs_err": (held["load"] - p_held).abs(),
                                  "day_type": held["day_type"],
                                  "part": "Val 2024" if name == "Val 2024" else "CV"}))
        if name == "Val 2024":
            val_pred = p_held
    folds = pd.DataFrame(rows)
    _write(folds, errs, key, val_pred)
    _print(folds, key)
    return folds


def add_seasonal_naive(train: pd.DataFrame, val: pd.DataFrame) -> None:
    """Adds the M2 reference (y_hat = load 168 h earlier) to the shared files, so the unified
    table compares every model with it on exactly the same hours. It is not fitted, so it
    has no train_MAE and no gap."""
    key = {"model": "Seasonal naive", "target": "raw", "feature_set": "lag_168"}
    rows, errs = [], []
    splits = [(f"CV {y}", train.iloc[b]) for y, (a, b) in zip(CV_YEARS, year_folds(train))]
    splits.append(("Val 2024", val))
    for name, held in splits:
        p = held["lag_168"]
        rows.append({**key, "split": name, **_score(None, held, p, None)})
        errs.append(pd.DataFrame({"abs_err": (held["load"] - p).abs(),
                                  "day_type": held["day_type"],
                                  "part": "Val 2024" if name == "Val 2024" else "CV"}))
    _write(pd.DataFrame(rows), errs, key, val["lag_168"])


# --------------------------------------------------------------------------- files
def _config_id(key: dict) -> str:
    return f"{key['model']} | {key['target']} | {key['feature_set']}"


def _upsert(new: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Replaces the rows of the configurations in `new`, keeps every other row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        keys = new[KEY].drop_duplicates()
        old = old.merge(keys, on=KEY, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def _write(folds: pd.DataFrame, errs: list, key: dict, val_pred: pd.Series) -> None:
    all_rows = _upsert(folds.round(4), OUT / "m3_cv_results.csv")
    write_summary(all_rows)

    by_type = (pd.concat(errs).groupby(["part", "day_type"])["abs_err"]
               .agg(["mean", "size"]).round(1)
               .rename(columns={"mean": "MAE", "size": "hours"}).reset_index())
    _upsert(by_type.assign(**key)[KEY + ["part", "day_type", "hours", "MAE"]],
            OUT / "m3_mae_by_day_type.csv")

    path = OUT / "m3_predictions_val2024.csv"
    pred = (pd.read_csv(path, index_col=0, parse_dates=True) if path.exists()
            else pd.DataFrame(index=val_pred.index.rename("datetime")))
    pred[_config_id(key)] = val_pred.round(1).to_numpy()
    pred.to_csv(path)


def write_summary(all_rows: pd.DataFrame = None) -> pd.DataFrame:
    """Unified metric table: CV mean and std over the five folds, then Val 2024."""
    if all_rows is None:
        all_rows = pd.read_csv(OUT / "m3_cv_results.csv")
    cv = all_rows[all_rows["split"].str.startswith("CV")]
    agg = cv.groupby(KEY, sort=False)[METRICS].agg(["mean", "std"])
    agg.columns = [f"{m}_cv_{s}" for m, s in agg.columns]
    va = all_rows[all_rows["split"] == "Val 2024"].set_index(KEY)[METRICS].add_suffix("_val2024")
    table = agg.join(va).reset_index().sort_values("MAE_cv_mean")
    table.round(3).to_csv(OUT / "m3_summary.csv", index=False)
    return table


def _print(folds: pd.DataFrame, key: dict) -> None:
    cv = folds[folds["split"].str.startswith("CV")]
    va = folds[folds["split"] == "Val 2024"].iloc[0]
    print(f"[{_config_id(key)}] CV MAE {cv['MAE'].mean():.1f} ± {cv['MAE'].std():.1f} "
          f"(train {cv['train_MAE'].mean():.1f}), skill {cv['skill_vs_SN'].mean():.3f} | "
          f"Val 2024 MAE {va['MAE']:.1f}, gap {va['gap']:.1f}")


if __name__ == "__main__":
    # python m3_common.py  -> adds the seasonal naive reference rows and rewrites the summary
    tr, va = load_split()
    add_seasonal_naive(tr, va)
    print(write_summary()[["model", "target", "feature_set", "MAE_cv_mean", "MAE_cv_std",
                           "MAE_val2024"]].to_string(index=False))
