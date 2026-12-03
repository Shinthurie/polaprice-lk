"""Prove that no feature for week t uses information after t.

Method: pick a cut-off week T. Corrupt every price and every driver after T
(multiply prices by random factors, scramble FX, fuel and weather). Rebuild the
features. Features for weeks <= T must be identical; only the target may change.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402
from features import build_features, feature_columns, load_panel  # noqa: E402

CUTOFF = 300

DRIVER_COLS_PREFIXES = ("usd_lkr", "petrol", "auto_diesel", "super_diesel", "kerosene",
                        "rain_mm_", "heavy_rain_days_", "temp_mean_c_", "wind_max_kmh_")


@pytest.fixture(scope="module")
def panel():
    return load_panel()


def _corrupt_future(panel, cutoff, seed=0):
    rng = np.random.default_rng(seed)
    p = panel.copy()
    fut = p["week_index"] > cutoff
    p.loc[fut, "price_lkr"] = p.loc[fut, "price_lkr"] * rng.uniform(0.2, 5.0, fut.sum())
    for c in p.columns:
        if c.startswith(DRIVER_COLS_PREFIXES) and pd.api.types.is_numeric_dtype(p[c]):
            p.loc[fut, c] = p.loc[fut, c] * rng.uniform(0.5, 3.0, fut.sum())
    p.loc[fut, "fuel_revised_this_week"] = True
    return p


@pytest.mark.parametrize("horizon", config.HORIZONS)
def test_features_do_not_use_future(panel, horizon):
    base = build_features(panel, horizon)
    corrupted = build_features(_corrupt_future(panel, CUTOFF), horizon)
    cols = feature_columns()
    mask = base["week_index"] <= CUTOFF
    a = base.loc[mask, ["product_code", "week_index"] + cols].reset_index(drop=True)
    b = corrupted.loc[mask, ["product_code", "week_index"] + cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_categorical=False)


@pytest.mark.parametrize("horizon", config.HORIZONS)
def test_target_does_change(panel, horizon):
    """Sanity check: the corruption really reaches the target near the cut-off."""
    base = build_features(panel, horizon)
    corrupted = build_features(_corrupt_future(panel, CUTOFF), horizon)
    m = base["week_index"] == CUTOFF
    assert not np.allclose(base.loc[m, "target"].fillna(0), corrupted.loc[m, "target"].fillna(0))


def test_target_definition(panel):
    f = build_features(panel, 4)
    row = f[(f["observed"] == 1) & f["target"].notna()].iloc[100]
    item = panel[panel["product_code"] == row["product_code"]].set_index("week_index")["price_lkr"]
    expected = np.log(item[row["week_index"] + 4]) - np.log(item[row["week_index"]])
    assert np.isclose(row["target"], expected)
