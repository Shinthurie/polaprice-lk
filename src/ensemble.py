"""Ensemble of LightGBM + CatBoost and split-conformal prediction intervals.

Both ensemble options are LINEAR in the base models' predictions:
    y_hat = intercept + w_lgbm * lgbm + w_cat * catboost
  - Weighted average (voting): intercept = 0, w_lgbm + w_cat = 1, weight chosen by grid search
  - Stacking: a Ridge meta-learner fitted on out-of-fold (OOF) predictions
Each is scored by leave-one-fold-out on the OOF predictions from the rolling CV (2022, 2023, 2024),
and the better one is kept. Because the combination is linear, the ensemble's SHAP values are
exactly the weighted sum of the base models' TreeSHAP values.

Prediction intervals (80%): split-conformal residual quantiles per category, computed on the 2024
OOF residuals (the most recent validation year). Interval = [y_hat + q_lo, y_hat + q_hi].

Usage:  python src/ensemble.py --horizon 4
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

import config

GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
MIN_CAT_RESIDUALS = 150   # fall back to the global quantiles for small categories


def weighted_cv(oof):
    """Leave-one-fold-out: choose w on two years, score on the third."""
    years = sorted(oof.year.unique())
    maes = []
    for y in years:
        tr, va = oof[oof.year != y], oof[oof.year == y]
        w = min(GRID, key=lambda w: np.mean(np.abs(w * tr.lgbm + (1 - w) * tr.catboost - tr.target)))
        maes.append(np.mean(np.abs(w * va.lgbm + (1 - w) * va.catboost - va.target)))
    w_all = min(GRID, key=lambda w: np.mean(np.abs(w * oof.lgbm + (1 - w) * oof.catboost - oof.target)))
    return float(np.mean(maes)), {"intercept": 0.0, "w_lgbm": float(w_all), "w_cat": round(float(1 - w_all), 2)}


def stacking_cv(oof, alpha=1.0):
    years = sorted(oof.year.unique())
    X, maes = ["lgbm", "catboost"], []
    for y in years:
        tr, va = oof[oof.year != y], oof[oof.year == y]
        m = Ridge(alpha=alpha).fit(tr[X], tr.target)
        maes.append(np.mean(np.abs(m.predict(va[X]) - va.target)))
    m = Ridge(alpha=alpha).fit(oof[X], oof.target)
    return float(np.mean(maes)), {"intercept": float(m.intercept_), "w_lgbm": float(m.coef_[0]),
                                  "w_cat": float(m.coef_[1])}


def combine(lgbm_pred, cat_pred, ens):
    return ens["intercept"] + ens["w_lgbm"] * np.asarray(lgbm_pred) + ens["w_cat"] * np.asarray(cat_pred)


def conformal_quantiles(resid, categories, coverage=config.INTERVAL_COVERAGE):
    a = (1 - coverage) / 2

    def q(r):
        n = len(r)
        # finite-sample adjusted levels for split conformal
        lo = max(0.0, np.floor(a * (n + 1)) / n)
        hi = min(1.0, np.ceil((1 - a) * (n + 1)) / n)
        return float(np.quantile(r, lo)), float(np.quantile(r, hi))

    out = {"__global__": q(resid)}
    for c, r in pd.Series(resid).groupby(np.asarray(categories)):
        if len(r) >= MIN_CAT_RESIDUALS:
            out[c] = q(r.to_numpy())
    return out


def interval(y_hat, categories, quantiles):
    lo = np.array([quantiles.get(c, quantiles["__global__"])[0] for c in categories])
    hi = np.array([quantiles.get(c, quantiles["__global__"])[1] for c in categories])
    return np.asarray(y_hat) + lo, np.asarray(y_hat) + hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, choices=config.HORIZONS, default=4)
    h = ap.parse_args().horizon

    oof = pd.read_parquet(config.MODELS_DIR / f"oof_h{h}.parquet")
    lgbm_mae = float(np.mean([np.mean(np.abs(g.lgbm - g.target)) for _, g in oof.groupby("year")]))
    cat_mae = float(np.mean([np.mean(np.abs(g.catboost - g.target)) for _, g in oof.groupby("year")]))
    w_mae, w_ens = weighted_cv(oof)
    s_mae, s_ens = stacking_cv(oof)
    method, ens = ("weighted_average", w_ens) if w_mae <= s_mae else ("stacking_ridge", s_ens)

    cal = oof[oof.year == config.CONFORMAL_YEAR]
    resid = cal.target.to_numpy() - combine(cal.lgbm, cal.catboost, ens)
    quantiles = conformal_quantiles(resid, cal.category.astype(str).to_numpy())

    result = {
        "horizon": h, "method": method, **ens,
        "cv_mae_logret": {"lightgbm": lgbm_mae, "catboost": cat_mae,
                          "weighted_average": w_mae, "stacking_ridge": s_mae},
        "weighted_average": w_ens, "stacking_ridge": s_ens,
    }
    (config.MODELS_DIR / f"ensemble_h{h}.json").write_text(json.dumps(result, indent=2))
    (config.MODELS_DIR / f"conformal_h{h}.json").write_text(json.dumps(quantiles, indent=2))
    print(json.dumps(result["cv_mae_logret"], indent=2))
    print(f"[h={h}] chosen: {method} {ens}")
    print(f"[h={h}] global 80% residual band: {quantiles['__global__']}")


if __name__ == "__main__":
    main()
