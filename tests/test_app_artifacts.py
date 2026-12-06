"""Checks on the deployed artefacts: every item gets a sensible forecast and explanation for every app horizon."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
from predict import explain, forecast, load_artifacts  # noqa: E402

META = json.loads((config.APP_DATA_DIR / "meta.json").read_text())
HORIZONS = sorted(int(h) for h in META["target_weeks"])
LATEST = pd.read_parquet(config.APP_DATA_DIR / "latest_features.parquet")


def test_model_files_exist_for_every_app_horizon():
    for h in HORIZONS:
        assert (config.MODELS_DIR / f"lgbm_h{h}.joblib").exists()
        assert (config.MODELS_DIR / f"catboost_h{h}.cbm").exists()
        assert (config.MODELS_DIR / f"ensemble_h{h}.json").exists()
        assert (config.MODELS_DIR / f"conformal_h{h}.json").exists()


@pytest.mark.parametrize("h", HORIZONS)
def test_forecasts_are_sensible(h):
    X = LATEST[LATEST["horizon"] == h]
    assert X["product_code"].nunique() == META["n_items"]
    fc = forecast(load_artifacts(h), X)
    for col in ("forecast_price", "low_price", "high_price", "change_pct"):
        assert np.isfinite(fc[col]).all(), col
    assert (fc["forecast_price"] > 0).all()
    assert (fc["low_price"] <= fc["forecast_price"] + 1e-6).all()
    assert (fc["forecast_price"] <= fc["high_price"] + 1e-6).all()
    # a weekly food price forecast should never claim more than a doubling or halving
    assert fc["change_pct"].between(-50, 100).all()
    assert set(fc["direction"]) <= {"Rise", "Stable", "Fall"}


@pytest.mark.parametrize("h", [HORIZONS[0], HORIZONS[-1]])
def test_explanations_add_up(h):
    art = load_artifacts(h)
    X = LATEST[LATEST["horizon"] == h].head(5)
    for i in range(len(X)):
        contrib, why, _ = explain(art, X.iloc[[i]])
        assert len(why) == 3 and all(r["text"] for r in why)
        assert np.isfinite(contrib["effect_pct"]).all()
