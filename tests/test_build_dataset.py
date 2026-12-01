"""Quality checks on the processed dataset produced by src/build_dataset.py."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(config.MAIN_TABLE)


@pytest.fixture(scope="module")
def drivers():
    return pd.read_csv(config.WEEKLY_DRIVERS)


def test_shape(df):
    assert len(df) == 57_096
    assert df.shape[1] == 64


def test_weeks_and_items(df):
    assert df["week_index"].min() == 1
    assert df["week_index"].max() == 468
    assert df["week_index"].nunique() == 468
    assert df["product_code"].nunique() == 122
    assert df["category"].nunique() == 23
    # every item appears exactly once in every week (complete panel)
    assert (df.groupby("product_code")["week_index"].nunique() == 468).all()


def test_no_duplicates(df):
    assert not df.duplicated(["week_index", "product_code"]).any()


def test_prices_positive(df):
    assert (df["price_lkr"].dropna() > 0).all()


def test_missing_reason_consistent(df):
    missing = df["price_lkr"].isna()
    assert df.loc[missing, "missing_reason"].notna().all()
    assert df.loc[~missing, "missing_reason"].isna().all()


def test_week_labels_chronological(df):
    weeks = df.drop_duplicates("week_index").sort_values("week_index")
    key = weeks["year"] * 1000 + weeks["month"] * 10 + weeks["week_of_month"]
    assert key.is_monotonic_increasing
    assert weeks["week_label"].iloc[0] == "2017-01-W1"
    assert weeks["week_label"].iloc[-1] == "2026-09-W4"


def test_modelled_item_count(df):
    cov = df.drop_duplicates("product_code")["item_coverage"]
    assert (cov >= config.MIN_ITEM_COVERAGE).sum() == 106


def test_market_basket_switch(df):
    first_10 = df.loc[df["market_basket"] == "10_main_markets", "week_label"].min()
    assert first_10 == "2023-02-W1"


def test_drivers_complete(drivers):
    assert len(drivers) == 468
    assert drivers.drop(columns=["fuel_price_effective_date"], errors="ignore").isna().sum().sum() == 0
