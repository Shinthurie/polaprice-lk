"""Shared inference for the app and the export script.

Loads the deployment models (refit on all data by src/export_app_data.py), predicts the log
price change for feature rows, converts it to a price, a direction and an 80% conformal range,
and explains it with the ensemble's SHAP values and plain-English reasons.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

import config
from ensemble import combine, interval
from explain import FEATURES, ensemble_shap, label, reasons
from features import CAT_FEATURES


@dataclass
class Artifacts:
    horizon: int
    lgbm: object
    cat: CatBoostRegressor
    ens: dict
    quantiles: dict


def load_artifacts(horizon: int, suffix: str = "") -> Artifacts:
    """suffix='' -> deployment models; suffix='_test' -> models fitted on data <= 2024."""
    lgbm = joblib.load(config.MODELS_DIR / f"lgbm_h{horizon}{suffix}.joblib")
    cat = CatBoostRegressor()
    cat.load_model(str(config.MODELS_DIR / f"catboost_h{horizon}{suffix}.cbm"))
    ens = json.loads((config.MODELS_DIR / f"ensemble_h{horizon}.json").read_text())
    q = json.loads((config.MODELS_DIR / f"conformal_h{horizon}.json").read_text())
    return Artifacts(horizon, lgbm, cat, ens, q)


def _cat_pool(X):
    Xc = X[FEATURES].copy()
    for c in CAT_FEATURES:
        Xc[c] = Xc[c].astype(str)
    return Pool(Xc, cat_features=CAT_FEATURES)


def predict_logret(art: Artifacts, X: pd.DataFrame) -> np.ndarray:
    p_l = art.lgbm.predict(X[FEATURES])
    p_c = art.cat.predict(_cat_pool(X))
    return combine(p_l, p_c, art.ens)


def direction(y_hat):
    thr = config.DIRECTION_THRESHOLD
    y = np.asarray(y_hat)
    return np.where(y > thr, "Rise", np.where(y < -thr, "Fall", "Stable"))


def forecast(art: Artifacts, X: pd.DataFrame) -> pd.DataFrame:
    """One output row per input row: forecast price, % change, direction and 80% range."""
    y = predict_logret(art, X)
    lo, hi = interval(y, X["category"].astype(str), art.quantiles)
    base = X["base_price"].to_numpy()
    return pd.DataFrame({
        "product_code": X["product_code"].astype(str).to_numpy(),
        "base_price": base,
        "pred_logret": y,
        "forecast_price": base * np.exp(y),
        "change_pct": np.expm1(y) * 100,
        "low_price": base * np.exp(lo),
        "high_price": base * np.exp(hi),
        "direction": direction(y),
    }, index=X.index)


def explain(art: Artifacts, X1: pd.DataFrame, top: int = 3):
    """SHAP for a single row: (DataFrame of contributions sorted by |SHAP|, reasons list, base value)."""
    values, base = ensemble_shap(art.lgbm, art.cat, art.ens, X1)
    row = X1.iloc[0]
    contrib = pd.DataFrame({"feature": FEATURES, "label": [label(f) for f in FEATURES],
                            "shap": values[0], "effect_pct": np.expm1(values[0]) * 100,
                            "value": [row[f] for f in FEATURES]})
    contrib = contrib.reindex(contrib["shap"].abs().sort_values(ascending=False).index)
    return contrib, reasons(values[0], row, top=top), float(base[0])


# --------------------------------------------------------------------------
# User adjustments
# --------------------------------------------------------------------------
RET_COLS = ["ret_1w", "ret_2w", "ret_4w", "ret_8w", "ret_13w", "ret_26w", "ret_52w"]


def apply_today_price(X1: pd.DataFrame, price: float) -> pd.DataFrame:
    """Replace the latest DCS price with the price the user sees today and shift the
    return features accordingly (they are all measured relative to the current price)."""
    X = X1.copy()
    delta = np.log(price) - X["log_base_price"].to_numpy()
    X["log_base_price"] = np.log(price)
    X["base_price"] = price
    for c in RET_COLS + ["rel52"]:
        X[c] = X[c] + delta
    X["weeks_since_obs"] = 0
    return X


def apply_scenario(X1: pd.DataFrame, rain_factor: float = 1.0, fx_change: float = 0.0,
                   diesel_change: float = 0.0) -> pd.DataFrame:
    """What-if scenario at week t.
    rain_factor:   multiply recent rain in the item's region (1.0 = as observed)
    fx_change:     extra USD/LKR move over the recent weeks (+0.10 = rupee 10% weaker)
    diesel_change: extra diesel price move (+0.20 = diesel 20% dearer)"""
    X = X1.copy()
    for c in ["region_rain_1w", "region_rain_2w", "region_rain_4w"]:
        X[c] = X[c] * rain_factor
    if rain_factor != 1.0:
        X["region_heavy_rain_days_4w"] = X["region_heavy_rain_days_4w"] * rain_factor
    if fx_change:
        d = np.log1p(fx_change)
        X["usd_lkr"] = X["usd_lkr"] * (1 + fx_change)
        X["usd_lkr_chg_4w"] = X["usd_lkr_chg_4w"] + d
        X["usd_lkr_chg_13w"] = X["usd_lkr_chg_13w"] + d
    if diesel_change:
        d = np.log1p(diesel_change)
        X["diesel_lkr"] = X["diesel_lkr"] * (1 + diesel_change)
        X["diesel_chg_4w"] = X["diesel_chg_4w"] + d
        X["diesel_chg_13w"] = X["diesel_chg_13w"] + d
        X["fuel_revised_last_4w"] = 1
    return X
