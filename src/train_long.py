"""Longer forecast horizons (8 to 16 weeks) for the app.

DCS publishes weekly prices with a delay of a few weeks, so the latest official week can be
two or three months behind today. Forecasting 8-16 weeks ahead from the latest official week
lets the app show prices for "now" and the next month.

To keep the cost reasonable, the hyperparameters tuned with Optuna for h = 4 are reused (no new
search). Everything else follows the main pipeline:
  * one global LightGBM + CatBoost model per horizon, log-return target
  * validation fold: train <= 2023 -> validate 2024 (early stopping, ensemble weight, conformal residuals)
  * hold-out test: train <= 2024 -> test 2025-26, compared with the naive and seasonal-naive baselines
  * PURGED splits: training rows whose target week falls in the validation/test period are dropped,
    so no training target overlaps the evaluation period (this matters more for long horizons)

Writes models/best_params_h{h}.json, ensemble_h{h}.json, conformal_h{h}.json and
models/metrics_long.json. The deployment models are refit on all data by src/export_app_data.py.

Usage:  python src/train_long.py [--horizons 8 9 10 ... 16]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import config
from baselines import evaluate, predict_naive, predict_seasonal_naive
from ensemble import GRID, combine, conformal_quantiles, interval
from features import build_features, load_panel, model_rows
from train import FEATURES, CAT_MAX_ITERS, LGBM_MAX_ROUNDS, cat_fit, cat_predict, lgbm_fit


def purged(train, h, first_eval_week):
    """Keep only training rows whose target week is before the evaluation period."""
    return train[train["week_index"] + h < first_eval_week]


def run(h, panel, base_params):
    t0 = time.time()
    data = model_rows(build_features(panel, h))
    test = data[data.year >= config.TEST_START_YEAR]
    dev = purged(data[data.year < config.TEST_START_YEAR], h, test["week_index"].min())
    va = dev[dev.year == config.CONFORMAL_YEAR]
    tr = purged(dev[dev.year < config.CONFORMAL_YEAR], h, va["week_index"].min())
    print(f"[h={h}] train<=2023 {len(tr):,} | validate 2024 {len(va):,} | dev {len(dev):,} | test {len(test):,}",
          flush=True)

    lp, cp = base_params["lightgbm"]["params"], base_params["catboost"]["params"]
    lg = lgbm_fit(tr, lp, LGBM_MAX_ROUNDS, valid=va)
    cb = cat_fit(tr, cp, CAT_MAX_ITERS, valid=va)
    p_l = lg.predict(va[FEATURES], num_iteration=lg.best_iteration_)
    p_c = cat_predict(cb, va)
    y = va["target"].to_numpy()
    maes = {w: float(np.mean(np.abs(w * p_l + (1 - w) * p_c - y))) for w in GRID}
    w_l = float(min(maes, key=maes.get))
    ens = {"intercept": 0.0, "w_lgbm": w_l, "w_cat": round(1 - w_l, 2)}
    resid = y - combine(p_l, p_c, ens)
    quant = conformal_quantiles(resid, va["category"].astype(str).to_numpy())

    # more training data in the final fits -> slightly more rounds (same rule as train.py)
    n_l = int(round((lg.best_iteration_ or LGBM_MAX_ROUNDS) * 1.1))
    n_c = int(round((cb.get_best_iteration() + 1) * 1.1))
    print(f"[h={h}] best rounds: lgbm {lg.best_iteration_}, cat {cb.get_best_iteration() + 1}; "
          f"weight lgbm={w_l}; validation MAE(logret) {maes[w_l]:.4f}", flush=True)

    lg_t = lgbm_fit(dev, lp, n_l)
    cb_t = cat_fit(dev, cp, n_c)
    pl_t, pc_t = lg_t.predict(test[FEATURES]), cat_predict(cb_t, test)
    p_ens = combine(pl_t, pc_t, ens)
    comparison = {
        "Naive (no change)": evaluate(test, predict_naive(test)),
        "Seasonal naive": evaluate(test, predict_seasonal_naive(test)),
        "LightGBM": evaluate(test, pl_t),
        "CatBoost": evaluate(test, pc_t),
        "Ensemble (final)": evaluate(test, p_ens),
    }
    lo, hi = interval(p_ens, test["category"].astype(str), quant)
    covered = (test["target"].to_numpy() >= lo) & (test["target"].to_numpy() <= hi)
    vol = test["category"].astype(str).isin(config.VOLATILE_CATEGORIES).to_numpy()
    by_group = {g: {"Naive": evaluate(test[m], predict_naive(test[m]))["MAE_LKR"],
                    "Ensemble": evaluate(test[m], p_ens[m])}
                for g, m in [("volatile", vol), ("stable", ~vol)]}
    for g in by_group:
        by_group[g]["Ensemble"] = {k: by_group[g]["Ensemble"][k] for k in ("MAE_LKR", "MASE", "dir_accuracy")}

    params = {"horizon": h, "note": "hyperparameters reused from the Optuna search for h=4",
              "lightgbm": {"params": lp, "best_iter": int(lg.best_iteration_ or LGBM_MAX_ROUNDS),
                           "n_estimators_final": n_l},
              "catboost": {"params": cp, "best_iter": int(cb.get_best_iteration() + 1),
                           "iterations_final": n_c}}
    (config.MODELS_DIR / f"best_params_h{h}.json").write_text(json.dumps(params, indent=2))
    (config.MODELS_DIR / f"ensemble_h{h}.json").write_text(json.dumps(
        {"horizon": h, "method": "weighted_average", **ens, "validation_mae_logret": maes[w_l]}, indent=2))
    (config.MODELS_DIR / f"conformal_h{h}.json").write_text(json.dumps(quant, indent=2))

    res = {"comparison": comparison, "by_group": by_group, "interval_coverage": float(covered.mean()),
           "test_period": f"{test.week_label.min()} .. {test.week_label.max()}", "n_test": int(len(test))}
    m = comparison["Ensemble (final)"]
    print(f"[h={h}] test MASE ensemble {m['MASE']:.3f} | seasonal naive "
          f"{comparison['Seasonal naive']['MASE']:.3f} | direction acc {m['dir_accuracy']:.3f} "
          f"(naive {comparison['Naive (no change)']['dir_accuracy']:.3f}) | 80% coverage {covered.mean():.3f} "
          f"| {time.time() - t0:.0f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=list(config.LONG_HORIZONS))
    args = ap.parse_args()
    panel = load_panel()
    base = json.loads((config.MODELS_DIR / "best_params_h4.json").read_text())
    path = config.MODELS_DIR / "metrics_long.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for h in args.horizons:
        out[f"h{h}"] = run(h, panel, base)
        path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
