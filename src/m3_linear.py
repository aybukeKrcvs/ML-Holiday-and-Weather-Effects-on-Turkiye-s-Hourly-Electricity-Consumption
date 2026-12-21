"""M3: regularized linear model (ElasticNet, Ch. 4) with the shared tuning and evaluation.

Owner: Lead Data Scientist (Validation & Integrity).

Why a regularized linear model
  * lag_168, level_7d and level_28d are strongly correlated (M2); the L2 part of the
    penalty keeps their coefficients stable, the L1 part can drop features that add nothing.
  * It is the simplest course-scope model that can extrapolate a level: with the raw target
    it can predict above the training range, which trees cannot.
  * Limitation: it is additive. The U-shaped temperature response enters only through the
    heating/cooling degree-hour features, and a holiday lowers every hour by the same amount
    unless an hour x holiday interaction is given (none is added, to keep the features equal
    for every model family).

Model-specific preprocessing (inside the Pipeline, fitted on each training fold only)
  * hour, dayofweek and month are one-hot encoded: as integers a linear model could only give
    them a straight-line effect. Trees use the integers directly.
  * every other feature is standardised (StandardScaler), so the penalty treats all
    coefficients alike.
ElasticNet with l1_ratio close to 0 is Ridge, so the search covers Ridge, Lasso and mixtures.

Usage (from src/):
    python m3_linear.py                    # A+B+C+D, raw and relative target
    python m3_linear.py --features A+B     # one ablation step
    python m3_linear.py --n-iter 3         # quick test run
"""
import argparse
import time
import warnings

from scipy.stats import loguniform, uniform
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from m3_common import (N_ITER, OUT, SEED, evaluate, features_of, load_split, record_budget,
                       tag, tune, wrap_target)

MODEL_NAME = "ElasticNet"
CATEGORICAL = ["hour", "dayofweek", "month"]

# alpha: overall penalty strength; l1_ratio: 0 = Ridge (L2), 1 = Lasso (L1).
SEARCH_SPACE = {
    "model__alpha": loguniform(1e-4, 1e2),
    "model__l1_ratio": uniform(0.0, 1.0),
}


def build(features: list) -> Pipeline:
    cat = [c for c in CATEGORICAL if c in features]
    num = [c for c in features if c not in cat]
    prep = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ("scale", StandardScaler(), num),
    ], remainder="drop")
    model = ElasticNet(max_iter=5000, tol=1e-3, selection="cyclic", random_state=SEED)
    return Pipeline([("prep", prep), ("model", model)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="A+B+C+D")
    ap.add_argument("--n-iter", type=int, default=N_ITER)
    ap.add_argument("--targets", nargs="+", default=["raw", "relative"])
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    features = features_of(args.features)
    train, val = load_split()
    print(f"{MODEL_NAME}: features {args.features} ({len(features)}), train {len(train)} h, "
          f"val {len(val)} h, budget {args.n_iter} settings x 5 folds")

    for target in args.targets:
        t0 = time.time()
        model, space = wrap_target(build(features), SEARCH_SPACE, target)
        search = tune(model, space, train, f"{MODEL_NAME}_{target}_{tag(args.features)}",
                      n_iter=args.n_iter)
        print(f"[{target}] best CV MAE {-search.best_score_:.1f} MWh, "
              f"{search.best_params_} ({time.time() - t0:.0f} s)")
        model.set_params(**search.best_params_)
        evaluate(model, train, val, model_name=MODEL_NAME, target=target,
                 feature_set=args.features)
        record_budget(MODEL_NAME, target, args.features, space, search)
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
