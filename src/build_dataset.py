"""
Build the "Sri Lanka Food Prices & Drivers 2017-2026" dataset.

Inputs (data/raw/):
  dcs_weekly_retail_prices_2017_2026.csv      - DCS Open Market Retail Prices dashboard (collected)
  cbsl_daily_exchange_rates_2005_latest.xlsx  - CBSL daily TT buying/selling exchange rates
  ceypetco_fuel_price_revisions_1990_2026.csv - Ceypetco historical fuel price archive (collected)
  openmeteo_daily_weather_12_locations_2016_2026.csv - Open-Meteo historical weather (collected)

Outputs (data/processed/):
  prices_weekly_long.csv          - cleaned prices, one row per (week, item)
  weekly_drivers.csv              - one row per DCS week: exchange rate, fuel, weather, calendar flags
  food_prices_with_drivers.csv    - prices_weekly_long joined with weekly_drivers (model-ready base table)
  build_report.txt                - quality-check summary

Week alignment assumption (DCS publishes W1-W4 per month without day ranges):
  W1 = days 1-7, W2 = days 8-14, W3 = days 15-21, W4 = day 22 to month end.

Run:  python src/build_dataset.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

PRICES_FILE = RAW / "dcs_weekly_retail_prices_2017_2026.csv"
FX_FILE = RAW / "cbsl_daily_exchange_rates_2005_latest.xlsx"
FUEL_FILE = RAW / "ceypetco_fuel_price_revisions_1990_2026.csv"
WEATHER_FILE = RAW / "openmeteo_daily_weather_12_locations_2016_2026.csv"

# Obvious spelling slips in DCS item names (original kept in item_name_dcs)
NAME_FIXES = {
    "Bitter Guard": "Bitter Gourd",
    "Cabbagge": "Cabbage",
    "Tomatoe": "Tomato",
    "Raddish": "Radish",
    "Corriander": "Coriander",
    "CumminSeed": "Cumin Seed",
    "Mathe Seed": "Fenugreek (Uluhal) Seed",
    "WheatFlour1Kg": "Wheat Flour 1Kg",
    "Pulses ad Flour": "Pulses and Flour",
}

report = []


def log(msg):
    print(msg)
    report.append(msg)


# --------------------------------------------------------------------------
# 1. Prices
# --------------------------------------------------------------------------
def build_prices():
    p = pd.read_csv(PRICES_FILE)
    log(f"[prices] raw rows: {len(p):,}")

    p["item_name_dcs"] = p["item_name"].str.replace(r"\s+", " ", regex=True).str.strip()
    name = p["item_name_dcs"]
    cat = p["category"].str.strip()
    for wrong, right in NAME_FIXES.items():
        name = name.str.replace(wrong, right, regex=False)
        cat = cat.str.replace(wrong, right, regex=False)
    p["item_name"] = name
    p["category"] = cat

    p["week_start"] = pd.to_datetime(dict(year=p.year, month=p.month, day=1 + 7 * (p.week_of_month - 1)))
    month_end = p["week_start"] + pd.offsets.MonthEnd(0)
    p["week_end"] = np.where(p.week_of_month == 4, month_end, p["week_start"] + pd.Timedelta(days=6))
    p["week_end"] = pd.to_datetime(p["week_end"])
    p["week_label"] = p.year.astype(str) + "-" + p.month.astype(str).str.zfill(2) + "-W" + p.week_of_month.astype(str)

    # DCS changed the market basket from the 1st week of February 2023
    p["market_basket"] = np.where(p["week_start"] >= "2023-02-01", "10_main_markets", "14_markets")

    p["missing_reason"] = p["missing_reason"].fillna("").str.strip()
    zero = p.price_lkr <= 0
    log(f"[prices] zero prices in source treated as missing: {int(zero.sum())}")
    p.loc[zero, "missing_reason"] = "Zero in source (treated as not available)"
    p.loc[zero, "price_lkr"] = np.nan
    p.loc[p.price_lkr.isna() & (p.missing_reason == ""), "missing_reason"] = "Not reported"

    # Quality flags (values are kept; flags help the modeller decide)
    p = p.sort_values(["product_code", "week_index"]).reset_index(drop=True)
    prev = p.groupby("product_code")["price_lkr"].shift(1)
    ratio = p["price_lkr"] / prev
    p["qc_large_weekly_jump"] = ((ratio > 2.0) | (ratio < 0.5)).fillna(False)

    dup = p.duplicated(["week_index", "product_code"]).sum()
    log(f"[prices] duplicates: {dup}")
    cov = p.groupby("product_code")["price_lkr"].apply(lambda s: s.notna().mean())
    p["item_coverage"] = p["product_code"].map(cov).round(3)
    log(f"[prices] items with >=90% coverage: {int((cov >= 0.9).sum())}, >=80%: {int((cov >= 0.8).sum())}, "
        f"<50%: {int((cov < 0.5).sum())}")
    log(f"[prices] weeks: {p.week_index.nunique()} ({p.week_label.min()} .. {p.week_label.max()}), "
        f"items: {p.product_code.nunique()}, categories: {p.category.nunique()}")
    log(f"[prices] observed prices: {p.price_lkr.notna().sum():,} "
        f"({p.price_lkr.notna().mean():.1%}); large weekly jumps flagged: {int(p.qc_large_weekly_jump.sum())}")

    cols = ["week_index", "week_label", "week_label_original", "year", "month", "week_of_month",
            "week_start", "week_end", "product_code", "item_name", "item_name_dcs", "category", "unit",
            "price_lkr", "missing_reason", "market_basket", "qc_large_weekly_jump", "item_coverage"]
    p = p[cols].sort_values(["week_index", "product_code"]).reset_index(drop=True)
    p.to_csv(OUT / "prices_weekly_long.csv", index=False, date_format="%Y-%m-%d")
    return p


# --------------------------------------------------------------------------
# 2. Weekly drivers
# --------------------------------------------------------------------------
def week_frame(prices):
    w = (prices[["week_index", "week_label", "year", "month", "week_of_month", "week_start", "week_end"]]
         .drop_duplicates("week_index").sort_values("week_index").reset_index(drop=True))
    return w


def assign_week(dates, weeks):
    """Map each daily date to the DCS week_index whose [week_start, week_end] contains it."""
    idx = pd.IntervalIndex.from_arrays(weeks.week_start, weeks.week_end, closed="both")
    pos = idx.get_indexer(dates)
    out = pd.Series(np.where(pos >= 0, weeks.week_index.values[pos.clip(0)], np.nan), index=dates.index)
    return out


def build_fx(weeks):
    raw = pd.read_excel(FX_FILE, header=None)
    # Layout: col 1 = date, cols 2/3 = USD buying/selling (header rows 3-5)
    assert str(raw.iloc[3, 2]).strip() == "United States", "Unexpected CBSL layout"
    fx = raw.iloc[7:, [1, 2, 3]].copy()
    fx.columns = ["date", "usd_buy", "usd_sell"]
    fx["date"] = pd.to_datetime(fx["date"], errors="coerce")
    fx["usd_buy"] = pd.to_numeric(fx["usd_buy"], errors="coerce")
    fx["usd_sell"] = pd.to_numeric(fx["usd_sell"], errors="coerce")
    fx = fx.dropna(subset=["date"]).dropna(subset=["usd_buy", "usd_sell"], how="all")
    fx["usd_lkr_mid"] = fx[["usd_buy", "usd_sell"]].mean(axis=1)
    fx = fx[(fx.usd_lkr_mid > 50) & (fx.usd_lkr_mid < 1000)]  # guard against stray cells
    log(f"[fx] daily rows: {len(fx):,} ({fx.date.min().date()} .. {fx.date.max().date()})")

    fx["week_index"] = assign_week(fx["date"], weeks)
    wk = (fx.dropna(subset=["week_index"]).groupby("week_index")
          .agg(usd_lkr_mid_mean=("usd_lkr_mid", "mean"), usd_lkr_buy_mean=("usd_buy", "mean"),
               usd_lkr_sell_mean=("usd_sell", "mean"), fx_trading_days=("date", "count"))
          .reset_index())
    out = weeks[["week_index", "week_start"]].merge(wk, on="week_index", how="left")
    # weeks without trading days (holidays): carry the last known rate forward
    for c in ["usd_lkr_mid_mean", "usd_lkr_buy_mean", "usd_lkr_sell_mean"]:
        out[c] = out[c].ffill()
    out["fx_trading_days"] = out["fx_trading_days"].fillna(0).astype(int)
    out[["usd_lkr_mid_mean", "usd_lkr_buy_mean", "usd_lkr_sell_mean"]] = \
        out[["usd_lkr_mid_mean", "usd_lkr_buy_mean", "usd_lkr_sell_mean"]].round(4)
    return out.drop(columns="week_start")


def build_fuel(weeks):
    f = pd.read_csv(FUEL_FILE, dtype=str)
    f["effective_date"] = pd.to_datetime(f["effective_date"])
    num_cols = ["petrol_92_lkr", "petrol_95_lkr", "auto_diesel_lkr", "super_diesel_lkr", "kerosene_lkr"]
    for c in num_cols:
        f[c] = pd.to_numeric(f[c].str.extract(r"([\d.]+)", expand=False).str.rstrip("."), errors="coerce")
    # same-day re-revisions (e.g. 17.10.2022 9.00 PM): keep the last one listed for that date
    f = f.sort_values("effective_date", kind="stable").drop_duplicates("effective_date", keep="last")
    log(f"[fuel] revisions: {len(f)} ({f.effective_date.min().date()} .. {f.effective_date.max().date()})")

    w = weeks[["week_index", "week_start", "week_end"]].copy()
    # price in force at the END of each week (what retailers faced that week)
    m = pd.merge_asof(w.sort_values("week_end"), f[["effective_date"] + num_cols].sort_values("effective_date"),
                      left_on="week_end", right_on="effective_date", direction="backward")
    # was there a revision inside this week?
    changes = f["effective_date"]
    m["fuel_revised_this_week"] = [bool(((changes >= s) & (changes <= e)).any())
                                   for s, e in zip(m.week_start, m.week_end)]
    m = m.rename(columns={"effective_date": "fuel_price_effective_date"})
    return m[["week_index", "fuel_price_effective_date", "fuel_revised_this_week"] + num_cols]


def build_weather(weeks):
    if not WEATHER_FILE.exists():
        log("[weather] file missing - weather columns skipped")
        return None
    wx = pd.read_csv(WEATHER_FILE, parse_dates=["date"])
    log(f"[weather] daily rows: {len(wx):,}, locations: {wx.location.nunique()}, "
        f"missing precipitation: {wx.precipitation_mm.isna().sum()}")
    wx["week_index"] = assign_week(wx["date"], weeks)
    wx = wx.dropna(subset=["week_index"])
    g = (wx.groupby(["week_index", "location"])
         .agg(rain_mm=("precipitation_mm", "sum"), heavy_rain_days=("precipitation_mm", lambda s: int((s >= 50).sum())),
              temp_mean_c=("temp_mean_c", "mean"), wind_max_kmh=("wind_speed_max_kmh", "max"))
         .reset_index())
    g["loc"] = (g.location.str.replace(r"\s*\(.*\)", "", regex=True).str.lower()
                .str.replace(r"[^a-z]+", "_", regex=True).str.strip("_"))
    wide = g.pivot(index="week_index", columns="loc", values=["rain_mm", "heavy_rain_days", "temp_mean_c", "wind_max_kmh"])
    wide.columns = [f"{var}_{loc}" for var, loc in wide.columns]
    # keep wind only for fishing ports, temperature only for growing areas (keeps the table readable)
    fishing = ["negombo", "galle", "trincomalee"]
    keep = [c for c in wide.columns
            if c.startswith(("rain_mm", "heavy_rain_days"))
            or (c.startswith("wind_max_kmh") and c.split("wind_max_kmh_")[1] in fishing)
            or (c.startswith("temp_mean_c") and c.split("temp_mean_c_")[1] in ["nuwara_eliya", "badulla", "dambulla", "jaffna"])]
    wide = wide[keep].round(2).reset_index()
    return wide


def calendar_flags(weeks):
    c = weeks[["week_index", "month", "week_of_month"]].copy()
    m, w = c.month, c.week_of_month
    c["season_avurudu"] = ((m == 4) & (w <= 3)).astype(int)            # Sinhala & Tamil New Year build-up (13-14 April)
    c["season_christmas"] = ((m == 12) & (w >= 3)).astype(int)
    c["monsoon"] = np.select(
        [m.isin([5, 6, 7, 8, 9]), m.isin([12, 1, 2]), m.isin([3, 4]), m.isin([10, 11])],
        ["southwest", "northeast", "first_inter_monsoon", "second_inter_monsoon"], default="")
    c["cultivation_season"] = np.where(m.isin([10, 11, 12, 1, 2, 3]), "maha", "yala")
    return c.drop(columns=["month", "week_of_month"])


def main():
    prices = build_prices()
    weeks = week_frame(prices)

    drivers = weeks.copy()
    drivers = drivers.merge(build_fx(weeks), on="week_index", how="left")
    drivers = drivers.merge(build_fuel(weeks), on="week_index", how="left")
    wx = build_weather(weeks)
    if wx is not None:
        drivers = drivers.merge(wx, on="week_index", how="left")
    drivers = drivers.merge(calendar_flags(weeks), on="week_index", how="left")
    drivers.to_csv(OUT / "weekly_drivers.csv", index=False, date_format="%Y-%m-%d")
    log(f"[drivers] rows: {len(drivers)}, columns: {drivers.shape[1]}, "
        f"rows with any missing driver: {int(drivers.isna().any(axis=1).sum())}")

    merged = prices.merge(drivers.drop(columns=["week_label", "year", "month", "week_of_month", "week_start", "week_end"]),
                          on="week_index", how="left")
    merged.to_csv(OUT / "food_prices_with_drivers.csv", index=False, date_format="%Y-%m-%d")
    log(f"[merged] rows: {len(merged):,}, columns: {merged.shape[1]}")

    (OUT / "build_report.txt").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
