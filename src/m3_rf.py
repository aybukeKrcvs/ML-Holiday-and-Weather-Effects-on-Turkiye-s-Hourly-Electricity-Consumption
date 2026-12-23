"""M3: Random Forest regressor (Ch. 5-6) with the shared tuning and evaluation.

Owner: Safiyye Yarımcı (Lead Research Author, Literature & Synthesis).

Why Random Forest
  * Provides bagging-based tree ensemble comparison against boosting (HistGradientBoosting)
    and regularized linear regression (ElasticNet).
  * Handles nonlinearities and holiday x hour interactions without manual feature crossing.

Usage (from src/):
    python m3_rf.py                    # A+B+C+D, raw and relative target
    python m3_rf.py --features A+B     # one ablation step
    python m3_rf.py --n-iter 3         # quick test run
"""
import argparse
import time

from scipy.stats import randint
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from m3_common import (
    N_ITER, OUT, SEED, evaluate, features_of, load_split,
    record_budget, tag, tune, wrap_target,
)

MODEL_NAME = "RandomForest"

SEARCH_SPACE = {
    "model__n_estimators": randint(100, 501),
    "model__max_depth": [8, 12, 16, 24, None],
    "model__min_samples_leaf": randint(5, 101),
    "model__max_features": ["sqrt", 0.5, 0.8],
}


def build(features: list) -> Pipeline:
    prep = ColumnTransformer([("num", "passthrough", features)], remainder="drop")
    model = RandomForestRegressor(random_state=SEED, n_jobs=-1)
    return Pipeline([("prep", prep), ("model", model)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="A+B+C+D")
    ap.add_argument("--n-iter", type=int, default=N_ITER)
    ap.add_argument("--targets", nargs="+", default=["raw", "relative"])
    args = ap.parse_args()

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
