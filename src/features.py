"""Time-aware feature engineering for PolaPrice LK.

One row = (item, week t). Every feature uses only information available at the end
of week t, except calendar flags for the target period (t, t+h], which are known in
advance. The target is the log price change over horizon h:

    y_h = log(price[t+h]) - log(base_price[t])

where base_price[t] is the last observed price at or before t (forward-filled for at
most MAX_FFILL weeks). The target is never forward-filled: rows whose price at t+h is
missing get a NaN target and are dropped from training/evaluation.

Usage:
    from features import load_panel, build_features
    panel = load_panel()
    X = build_features(panel, horizon=4)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

MAX_FFILL = 13          # weeks a stale price may be carried forward as the base price
RET_LAGS = (1, 2, 4, 8, 13, 26, 52)

CAT_FEATURES = ["category", "product_code", "unit", "market_basket", "monsoon", "cultivation_season"]


# --------------------------------------------------------------------------
# Calendar helpers: DCS weeks are 4 per month, so week_index maps deterministically
# to (year, month, week_of_month). This lets the app build flags for future weeks.
# --------------------------------------------------------------------------
def week_calendar(week_index):
    w0 = np.asarray(week_index) - 1
    year = 2017 + w0 // 48
    month = (w0 % 48) // 4 + 1
    wom = w0 % 4 + 1
    return year, month, wom


def is_avurudu(week_index):
    _, m, wom = week_calendar(week_index)
    return (m == 4) & (wom <= 3)


def is_christmas(week_index):
    _, m, wom = week_calendar(week_index)
    return (m == 12) & (wom >= 3)


def flag_ahead(week_index, horizon, fn):
    """1 if any week in (t, t+h] satisfies fn."""
    wi = np.asarray(week_index)
    out = np.zeros(len(wi), dtype=int)
    for k in range(1, horizon + 1):
        out |= fn(wi + k).astype(int)
    return out


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_panel(path=None, min_coverage=config.MIN_ITEM_COVERAGE) -> pd.DataFrame:
    df = pd.read_csv(path or config.MAIN_TABLE)
    df = df[df["item_coverage"] >= min_coverage].copy()
    df["unit"] = df["unit"].str.lower()
    return df.sort_values(["product_code", "week_index"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Weekly (item-independent) driver features
# --------------------------------------------------------------------------
def _driver_features(weeks: pd.DataFrame) -> pd.DataFrame:
    """weeks: one row per week_index (sorted). Returns driver features indexed by week_index."""
    w = weeks.set_index("week_index").sort_index()
    out = pd.DataFrame(index=w.index)

    fx = np.log(w["usd_lkr_mid_mean"])
    out["usd_lkr"] = w["usd_lkr_mid_mean"]
    out["usd_lkr_chg_4w"] = fx.diff(4)
    out["usd_lkr_chg_13w"] = fx.diff(13)

    for col, name in [("auto_diesel_lkr", "diesel"), ("petrol_92_lkr", "petrol92")]:
        lp = np.log(w[col])
        out[f"{name}_lkr"] = w[col]
        out[f"{name}_chg_4w"] = lp.diff(4)
        out[f"{name}_chg_13w"] = lp.diff(13)
    rev = w["fuel_revised_this_week"].astype(str).str.lower().eq("true").astype(int)
    out["fuel_revised_this_week"] = rev
    out["fuel_revised_last_4w"] = rev.rolling(4, min_periods=1).max()

    # regional weather aggregates (mean over the region's locations)
    for region, locs in config.REGION_GROUPS.items():
        rain = w[[f"rain_mm_{l}" for l in locs]].mean(axis=1)
        heavy = w[[f"heavy_rain_days_{l}" for l in locs]].mean(axis=1)
        out[f"{region}__rain_1w"] = rain
        out[f"{region}__rain_2w"] = rain.rolling(2, min_periods=1).sum()
        out[f"{region}__rain_4w"] = rain.rolling(4, min_periods=1).sum()
        out[f"{region}__heavy_rain_days_4w"] = heavy.rolling(4, min_periods=1).sum()
        tlocs = [l for l in locs if l in config.TEMP_LOCATIONS]
        out[f"{region}__temp_4w"] = (w[[f"temp_mean_c_{l}" for l in tlocs]].mean(axis=1)
                                     .rolling(4, min_periods=1).mean() if tlocs else np.nan)
        wlocs = [l for l in locs if l in config.WIND_LOCATIONS]
        if wlocs:
            wind = w[[f"wind_max_kmh_{l}" for l in wlocs]].mean(axis=1)
            out[f"{region}__wind_1w"] = wind
            out[f"{region}__wind_4w"] = wind.rolling(4, min_periods=1).mean()
        else:
            out[f"{region}__wind_1w"] = np.nan
            out[f"{region}__wind_4w"] = np.nan
    return out


WEATHER_KEYS = ["rain_1w", "rain_2w", "rain_4w", "heavy_rain_days_4w", "temp_4w", "wind_1w", "wind_4w"]


# --------------------------------------------------------------------------
# Main builder
# --------------------------------------------------------------------------
def build_features(panel: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Return one row per (item, week) with features, target and metadata."""
    df = panel.sort_values(["product_code", "week_index"]).copy()
    g = df.groupby("product_code", sort=False)

    # --- own price history (past only) ---------------------------------
    logp = np.log(df["price_lkr"])
    df["observed"] = logp.notna().astype(int)
    logp_ff = logp.groupby(df["product_code"]).ffill(limit=MAX_FFILL)
    df["log_base_price"] = logp_ff
    df["base_price"] = np.exp(logp_ff)

    last_obs_week = df["week_index"].where(logp.notna()).groupby(df["product_code"]).ffill()
    df["weeks_since_obs"] = df["week_index"] - last_obs_week

    gff = logp_ff.groupby(df["product_code"])
    for k in RET_LAGS:
        df[f"ret_{k}w"] = logp_ff - gff.shift(k)

    price_ff = np.exp(logp_ff)
    roll52 = price_ff.groupby(df["product_code"]).transform(lambda s: s.rolling(52, min_periods=26).mean())
    df["rel52"] = logp_ff - np.log(roll52)
    ret1 = df["ret_1w"]
    df["vol_8w"] = ret1.groupby(df["product_code"]).transform(lambda s: s.rolling(8, min_periods=4).std())
    # same-horizon change one year earlier: log p[t-52+h] - log p[t-52]
    df["seasonal_ret"] = gff.shift(52 - horizon) - gff.shift(52)

    # --- cross-item: category mean 4w return at t, excluding the item ---
    r4 = df["ret_4w"]
    key = [df["category"], df["week_index"]]
    cat_sum = r4.groupby(key).transform("sum")
    cat_n = r4.notna().groupby(key).transform("sum")
    own = r4.fillna(0)
    df["cat_ret_4w"] = (cat_sum - own) / (cat_n - r4.notna().astype(int)).replace(0, np.nan)

    # --- drivers ---------------------------------------------------------
    weeks = df.drop_duplicates("week_index")
    drv = _driver_features(weeks)
    base_cols = [c for c in drv.columns if "__" not in c]
    df = df.drop(columns=[c for c in base_cols if c in df.columns]).join(drv[base_cols], on="week_index")

    region = df["category"].map(config.CATEGORY_TO_REGION).fillna(config.DEFAULT_REGION)
    df["region"] = region
    for k in WEATHER_KEYS:
        vals = np.full(len(df), np.nan)
        for r in config.REGION_GROUPS:
            m = (region == r).to_numpy()
            if m.any():
                vals[m] = df.loc[m, "week_index"].map(drv[f"{r}__{k}"]).to_numpy()
        df[f"region_{k}"] = vals

    # --- calendar ----------------------------------------------------------
    df["avurudu_ahead"] = flag_ahead(df["week_index"], horizon, is_avurudu)
    df["christmas_ahead"] = flag_ahead(df["week_index"], horizon, is_christmas)

    # --- target (never forward-filled) --------------------------------------
    df["target_price"] = g["price_lkr"].shift(-horizon)
    df["target"] = np.log(df["target_price"]) - df["log_base_price"]
    df["horizon"] = horizon

    for c in CAT_FEATURES:
        df[c] = df[c].astype("category")
    return df.reset_index(drop=True)


def feature_columns(df: pd.DataFrame | None = None) -> list[str]:
    num = (["log_base_price", "weeks_since_obs"] + [f"ret_{k}w" for k in RET_LAGS] +
           ["rel52", "vol_8w", "seasonal_ret", "cat_ret_4w",
            "usd_lkr", "usd_lkr_chg_4w", "usd_lkr_chg_13w",
            "diesel_lkr", "diesel_chg_4w", "diesel_chg_13w",
            "petrol92_lkr", "petrol92_chg_4w", "petrol92_chg_13w",
            "fuel_revised_this_week", "fuel_revised_last_4w"] +
           [f"region_{k}" for k in WEATHER_KEYS] +
           ["month", "week_of_month", "avurudu_ahead", "christmas_ahead"])
    return num + CAT_FEATURES


def numeric_feature_columns() -> list[str]:
    return [c for c in feature_columns() if c not in CAT_FEATURES]


def model_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for training/evaluation: a base price and an observed target."""
    return df[df["target"].notna() & df["log_base_price"].notna()].copy()


def split_by_year(df: pd.DataFrame, train_end: int, valid_year: int | None = None):
    train = df[df["year"] <= train_end]
    if valid_year is None:
        return train, df[df["year"] > train_end]
    return train, df[df["year"] == valid_year]


if __name__ == "__main__":
    panel = load_panel()
    for h in config.HORIZONS:
        f = build_features(panel, h)
        m = model_rows(f)
        print(f"h={h}: {len(f):,} rows, {len(m):,} with target, {len(feature_columns())} features")
