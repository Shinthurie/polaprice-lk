"""Unit tests for the calendar helpers and the app's input adjustments (no models needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import build_features, flag_ahead, is_avurudu, load_panel, week_calendar  # noqa: E402
from predict import RET_COLS, apply_scenario, apply_today_price  # noqa: E402


def test_week_calendar_matches_data():
    panel = load_panel()
    weeks = panel.drop_duplicates("week_index")
    y, m, w = week_calendar(weeks["week_index"])
    assert (y == weeks["year"].to_numpy()).all()
    assert (m == weeks["month"].to_numpy()).all()
    assert (w == weeks["week_of_month"].to_numpy()).all()


def test_avurudu_flag_ahead():
    # 2026-03-W4 is week 9*48 + 12 = 444; Avurudu (April W1-W3) starts the next week
    assert week_calendar([444])[1][0] == 3
    assert flag_ahead(np.array([444]), 1, is_avurudu)[0] == 1
    assert flag_ahead(np.array([440]), 4, is_avurudu)[0] == 0


@pytest.fixture(scope="module")
def row():
    f = build_features(load_panel(), 4)
    return f[(f.week_index == 468) & f.base_price.notna()].head(1)


def test_today_price_shifts_returns(row):
    new = apply_today_price(row, row["base_price"].iloc[0] * 1.10)
    d = np.log(1.10)
    for c in RET_COLS + ["rel52"]:
        if row[c].notna().iloc[0]:
            assert np.isclose(new[c].iloc[0] - row[c].iloc[0], d)
    assert new["weeks_since_obs"].iloc[0] == 0


def test_scenario_neutral_is_identity(row):
    same = apply_scenario(row)
    cols = ["region_rain_4w", "usd_lkr", "usd_lkr_chg_13w", "diesel_lkr", "diesel_chg_13w"]
    assert np.allclose(same[cols].to_numpy(dtype=float), row[cols].to_numpy(dtype=float), equal_nan=True)


def test_scenario_changes_drivers(row):
    s = apply_scenario(row, rain_factor=2.0, fx_change=0.10, diesel_change=0.20)
    assert np.isclose(s["usd_lkr"].iloc[0], row["usd_lkr"].iloc[0] * 1.10)
    assert np.isclose(s["diesel_chg_4w"].iloc[0] - row["diesel_chg_4w"].iloc[0], np.log(1.20))
    if row["region_rain_4w"].notna().iloc[0]:
        assert np.isclose(s["region_rain_4w"].iloc[0], 2 * row["region_rain_4w"].iloc[0])
