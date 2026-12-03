"""Baseline models and shared evaluation metrics.

Baselines (lecture models are used ONLY as baselines, per the assessment):
  1. Naive "no change":   y_hat = 0  (forecast price = last observed price)
  2. Seasonal naive:      y_hat = same-horizon log change one year earlier
  3. Ridge regression:    on the numeric features (median-imputed, standardised)
  4. Decision tree:       single tree, max_depth chosen on the rolling CV folds

Metrics are computed on PRICES in LKR (forecast = base_price * exp(y_hat)), plus
direction (Rise / Stable / Fall) metrics derived from the log returns.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

import config
from features import build_features, load_panel, model_rows, numeric_feature_columns


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def direction(log_ret, thr=config.DIRECTION_THRESHOLD):
    r = np.asarray(log_ret)
    return np.where(r > thr, "Rise", np.where(r < -thr, "Fall", "Stable"))


def evaluate(df: pd.DataFrame, y_hat, naive_mae: float | None = None) -> dict:
    """df must contain base_price, target_price, target. y_hat = predicted log return."""
    y_hat = np.asarray(y_hat, dtype=float)
    actual = df["target_price"].to_numpy()
    pred = df["base_price"].to_numpy() * np.exp(y_hat)
    err = pred - actual
    mae = float(np.mean(np.abs(err)))
    naive = float(np.mean(np.abs(df["base_price"].to_numpy() - actual)))
    d_true, d_pred = direction(df["target"]), direction(y_hat)
    return {
        "n": int(len(df)),
        "MAE_LKR": mae,
        "RMSE_LKR": float(np.sqrt(np.mean(err ** 2))),
        "sMAPE_%": float(100 * np.mean(2 * np.abs(err) / (np.abs(pred) + np.abs(actual)))),
        "MASE": mae / (naive_mae if naive_mae is not None else naive),
        "MAE_logret": float(np.mean(np.abs(y_hat - df["target"].to_numpy()))),
        "dir_accuracy": float(accuracy_score(d_true, d_pred)),
        "dir_macro_F1": float(f1_score(d_true, d_pred, average="macro",
                                       labels=list(config.DIRECTION_LABELS), zero_division=0)),
    }


def direction_confusion(df, y_hat):
    labels = list(config.DIRECTION_LABELS)
    cm = confusion_matrix(direction(df["target"]), direction(y_hat), labels=labels)
    return pd.DataFrame(cm, index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------
def predict_naive(df):
    return np.zeros(len(df))


def predict_seasonal_naive(df):
    return df["seasonal_ret"].fillna(0).to_numpy()


def _numeric(df):
    return df[numeric_feature_columns()].astype(float)


def fit_ridge(train, alpha=10.0):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))
    return model.fit(_numeric(train), train["target"])


def fit_tree(train, max_depth=6):
    model = make_pipeline(SimpleImputer(strategy="median"),
                          DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=50,
                                                random_state=config.SEED))
    return model.fit(_numeric(train), train["target"])


def tune_simple(data, fit_fn, param, grid):
    """Pick a single hyperparameter by mean rolling-CV MAE of log returns."""
    scores = {}
    for v in grid:
        maes = []
        for tr_end, va_year in config.CV_FOLDS:
            tr, va = data[data.year <= tr_end], data[data.year == va_year]
            m = fit_fn(tr, **{param: v})
            maes.append(np.mean(np.abs(m.predict(_numeric(va)) - va["target"])))
        scores[v] = float(np.mean(maes))
    best = min(scores, key=scores.get)
    return best, scores


def baseline_predictions(dev: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Fit/tune the baselines on dev (<= 2024) and predict the test rows."""
    best_alpha, _ = tune_simple(dev, fit_ridge, "alpha", [0.1, 1, 10, 100, 1000])
    best_depth, _ = tune_simple(dev, fit_tree, "max_depth", [3, 4, 6, 8, 10])
    return {
        "Naive (no change)": predict_naive(test),
        "Seasonal naive": predict_seasonal_naive(test),
        f"Ridge (alpha={best_alpha})": fit_ridge(dev, best_alpha).predict(_numeric(test)),
        f"Decision tree (depth={best_depth})": fit_tree(dev, best_depth).predict(_numeric(test)),
    }


def run(horizon: int) -> pd.DataFrame:
    data = model_rows(build_features(load_panel(), horizon))
    dev = data[data.year < config.TEST_START_YEAR]
    test = data[data.year >= config.TEST_START_YEAR]
    preds = baseline_predictions(dev, test)
    rows = {name: evaluate(test, p) for name, p in preds.items()}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, choices=config.HORIZONS, default=4)
    args = ap.parse_args()
    res = run(args.horizon)
    pd.set_option("display.width", 160)
    print(f"Hold-out 2025-26, horizon {args.horizon}w")
    print(res.round(4))
    config.MODELS_DIR.mkdir(exist_ok=True)
    (config.MODELS_DIR / f"baseline_metrics_h{args.horizon}.json").write_text(
        json.dumps(res.to_dict(orient="index"), indent=2))
