"""Refit the deployment models on ALL data and export the small files the app needs.

Requires models/best_params_h{h}.json, ensemble_h{h}.json and conformal_h{h}.json for every app horizon
(h = 1, 4 from src/train.py + src/ensemble.py; h = 8, 12, 16 from src/train_long.py).

Writes
  models/lgbm_h{h}.joblib, models/catboost_h{h}.cbm   - deployment models (all data)
  data/app/latest_features.parquet                    - latest feature row per (item, horizon)
  data/app/history.parquet                            - last 3 years of prices for the charts
  data/app/outlook.parquet                            - precomputed forecasts for every item (Market outlook)
  data/app/meta.json                                  - data freshness and forecast target weeks

Usage:  python src/export_app_data.py            # refit every app horizon
        python src/export_app_data.py --refit 9 10  # refit only these; reuse the saved models for the rest
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd

import config
from features import build_features, feature_columns, load_panel, model_rows, week_calendar
from predict import forecast, load_artifacts
from train import cat_fit, lgbm_fit

META_COLS = ["product_code", "item_name", "category", "unit", "region", "week_index", "week_label",
             "price_lkr", "base_price", "observed", "horizon"]


def week_label(wi):
    y, m, w = week_calendar([wi])
    return f"{int(y[0])}-{int(m[0]):02d}-W{int(w[0])}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", type=int, nargs="+", default=None,
                    help="horizons to refit (default: all); the others must already be saved")
    refit = set(ap.parse_args().refit or config.APP_HORIZONS)
    config.APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel()
    last_week = int(panel["week_index"].max())
    latest_rows, outlook = [], []

    for h in config.APP_HORIZONS:
        params = json.loads((config.MODELS_DIR / f"best_params_h{h}.json").read_text())
        feats = build_features(panel, h)
        if h in refit:
            data = model_rows(feats)
            print(f"[h={h}] refitting on all {len(data):,} rows "
                  f"({data.week_label.min()} .. {data.week_label.max()})", flush=True)
            lgbm = lgbm_fit(data, params["lightgbm"]["params"], params["lightgbm"]["n_estimators_final"])
            cat = cat_fit(data, params["catboost"]["params"], params["catboost"]["iterations_final"])
            joblib.dump(lgbm, config.MODELS_DIR / f"lgbm_h{h}.joblib", compress=3)
            cat.save_model(str(config.MODELS_DIR / f"catboost_h{h}.cbm"))
        else:
            print(f"[h={h}] using the saved deployment models", flush=True)

        latest = feats[feats["week_index"] == last_week].copy()
        latest = latest[latest["base_price"].notna()]
        latest_rows.append(latest[META_COLS + [c for c in feature_columns() if c not in META_COLS]])

        art = load_artifacts(h)
        fc = forecast(art, latest)
        fc["horizon"] = h
        fc["item_name"] = latest["item_name"].to_numpy()
        fc["category"] = latest["category"].astype(str).to_numpy()
        fc["target_week"] = week_label(last_week + h)
        outlook.append(fc)

    latest = pd.concat(latest_rows, ignore_index=True)
    latest.to_parquet(config.APP_DATA_DIR / "latest_features.parquet", index=False)
    pd.concat(outlook, ignore_index=True).to_parquet(config.APP_DATA_DIR / "outlook.parquet", index=False)

    hist = panel[panel["week_index"] > last_week - 3 * 48][
        ["product_code", "item_name", "category", "unit", "week_index", "week_label", "week_start", "price_lkr"]]
    hist.to_parquet(config.APP_DATA_DIR / "history.parquet", index=False)

    meta = {
        "latest_week_index": last_week,
        "latest_week_label": week_label(last_week),
        "target_weeks": {str(h): week_label(last_week + h) for h in config.APP_HORIZONS},
        "n_items": int(latest["product_code"].nunique()),
        "trained_on": f"{panel.week_label.min()} .. {panel.week_label.max()}",
    }
    (config.APP_DATA_DIR / "meta.json").write_text(json.dumps(meta, indent=2))

    sizes = {p.name: p.stat().st_size / 1e6 for p in list(config.MODELS_DIR.glob("*_h[0-9]*.*"))
             + list(config.APP_DATA_DIR.glob("*")) if "_test" not in p.name}
    print(json.dumps(meta, indent=2))
    print("artefact sizes (MB):", {k: round(v, 2) for k, v in sorted(sizes.items())})
    print(f"total: {sum(sizes.values()):.1f} MB")


if __name__ == "__main__":
    main()
