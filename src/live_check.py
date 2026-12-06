"""Live check: compare the app's forecast for the current week with real market prices.

DCS prices end at W4 September 2026, but the Central Bank of Sri Lanka (CBSL) publishes a
Daily Price Report with retail prices in Colombo markets (Pettah and Narahenpita) up to today.
CBSL and DCS average different markets, so price LEVELS are not comparable. This script
compares CHANGES instead:

    actual change   = CBSL price this week  vs  CBSL price in DCS week W4 September 2026
    forecast change = the model's forecast for this week (horizon h from W4 September)

for the items that appear in both sources.

Inputs : CBSL Daily Price Report PDFs (price_report_YYYYMMDD_e.pdf) in --pdf-dir, from
         https://www.cbsl.gov.lk/en/statistics/economic-indicators/price-report
         Text is extracted with `pdftotext -table` (xpdf/poppler, included with Git for Windows).
Outputs: data/external/cbsl_daily_retail_check.csv  (parsed daily retail prices)
         reports/tables/live_check_<week>.csv         (item-level comparison)
         data/app/live_check.csv                      (the same, for the app)

Usage:  python src/live_check.py --pdf-dir <folder> --base 2026-09-22 2026-09-30 \
                                 --week 2026-12-01 2026-12-07
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config
from predict import forecast, load_artifacts

# CBSL item name -> DCS product code (only clear matches)
CBSL_TO_DCS = {
    "Beans": "Beans_Green_UPCVEG_1kg", "Carrot": "Carrot_UPCVEG_1kg", "Cabbage": "CabbaggeSeed_UPCVEG_1kg",
    "Tomato": "Tomatoe_No1._UPCVEG_1kg", "Brinjal": "Brinjal_LCVEG_1kg", "Pumpkin": "Red_Pumpkin_LCVEG_1kg",
    "Snake gourd": "Snake_Gourd_LCVEG_1kg", "Green Chilli": "Green_Chillies_LCVEG_1kg", "Lime": "Limes_LCVEG_1kg",
    "Red Onion (Local)": "Red_Onions_Average_REDONIONS_1Kg", "Big Onion (Imp)": "B.Onions_Imported_BIGONIONS_1kg",
    "Potato (Local)": "Potatoes_Local_POTATOES_1Kg", "Potato (Imp)": "Potatoes_Imported_POTATOES_1Kg",
    "Dried Chilli (Imp)": "Dried_Chillies_No1._SPICES_1Kg", "Coconut (Avg.)": "Coconut_Average_COCONUT_Each",
    "Coconut oil": "CoconutOil_OILANDFATS_750ml", "Red Dhal": "Mysore_Dhall_Average_PULSESANDFLOUR_1Kg",
    "Sugar (White)": "Sugar_SUGER_1Kg", "Egg (White)": "Egg_White_EGGS_Each", "Katta (Imp)": "Katta_DRIEDFISH_1Kg",
    "Sprat (Imp)": "Spratts_DRIEDFISH_1Kg", "Banana (Sour)": "Sour_Plantain_FRUITS_1Kg", "Papaw": "Papaw_FRUITS_1Kg",
    "Pineapple": "Pineapple_FRUITS_1Kg", "Samba": "Samba_Average_RICE_1Kg", "Nadu": "Nadu_White_RICE_1Kg",
    "Kekulu (Red)": "Raw_Red_Average_RICE_1Kg", "Kelawalla": "Kelewella_SEAFISH_LARGE_1Kg",
    "Thalapath": "Thalapath_SEAFISH_LARGE_1Kg", "Balaya": "Balaya_SEAFISH_LARGE_1Kg",
    "Paraw": "Paraw_SEAFISH_LARGE_1Kg", "Salaya": "Salaya_SEAFISH_SMALL_1Kg",
}
# column order in the table: wholesale (2 markets x yesterday/today), retail (3 markets x yesterday/today)
RETAIL_TODAY = {"Pettah": 5, "Narahenpita": 9}   # Colombo retail markets, "Today" columns
NUM = re.compile(r"(\d[\d,]*\.\d+|n\.a\.)")
ROW = re.compile(r"^(?P<item>[A-Z][A-Za-z .()]+?)\s{2,}Rs\./(?:kg|Nut|Ltr|Each)\s")


def pdf_text(pdf):
    exe = shutil.which("pdftotext")
    if exe is None:
        raise SystemExit("pdftotext not found (install poppler/xpdf, or use Git Bash on Windows)")
    return subprocess.run([exe, "-table", "-q", str(pdf), "-"], capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stdout


def parse_report(pdf):
    """Retail 'Today' prices in Pettah and Narahenpita for every item row of one daily report."""
    lines = pdf_text(pdf).splitlines()
    start = next(i for i, l in enumerate(lines) if "Wholesale and Retail Prices" in l)
    rows, template = [], None
    for line in lines[start:]:
        m = ROW.match(line)
        if not m:
            continue
        toks = [(t.start(), t.group()) for t in NUM.finditer(line, m.end())]
        if template is None and len(toks) == 10:
            template = [p for p, _ in toks]          # column start positions from a full row
        rows.append((m.group("item").strip(), toks))
    if template is None:
        raise ValueError(f"no complete row found in {pdf}")
    out = []
    for item, toks in rows:
        cols = {int(np.argmin([abs(p - c) for c in template])): v for p, v in toks}
        for market, ci in RETAIL_TODAY.items():
            v = cols.get(ci)
            if v and v != "n.a.":
                out.append({"item": item, "market": market, "price": float(v.replace(",", ""))})
    return pd.DataFrame(out)


def report_date(pdf):
    return datetime.strptime(re.search(r"(\d{8})", pdf.name).group(1), "%Y%m%d").date()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", required=True, type=Path)
    ap.add_argument("--base", nargs=2, required=True, help="first and last date of the DCS base week")
    ap.add_argument("--week", nargs=2, required=True, help="first and last date of the week to check")
    args = ap.parse_args()
    base = [date.fromisoformat(d) for d in args.base]
    week = [date.fromisoformat(d) for d in args.week]

    frames = []
    for pdf in sorted(args.pdf_dir.glob("price_report_*_e.pdf")):
        d = report_date(pdf)
        period = "base" if base[0] <= d <= base[1] else "week" if week[0] <= d <= week[1] else None
        if period:
            df = parse_report(pdf)
            df["date"], df["period"] = d, period
            frames.append(df)
    daily = pd.concat(frames, ignore_index=True)
    ext = config.DATA_DIR / "external"
    ext.mkdir(exist_ok=True)
    daily.to_csv(ext / "cbsl_daily_retail_check.csv", index=False)
    print(f"parsed {daily.date.nunique()} reports, {len(daily):,} retail prices")

    # actual change: mean log change across the Colombo markets with prices in both periods
    avg = daily.groupby(["item", "market", "period"])["price"].mean().unstack("period").dropna()
    avg["logchg"] = np.log(avg["week"] / avg["base"])
    actual = avg.groupby("item").agg(actual_logchg=("logchg", "mean"), markets=("logchg", "size"),
                                     cbsl_base=("base", "mean"), cbsl_week=("week", "mean"))
    by_market = daily[daily.period == "week"].groupby(["item", "market"])["price"].mean().unstack("market")
    actual = actual.join(by_market.add_prefix("week_"))

    # model forecast for the target week
    meta_label = pd.read_json(config.APP_DATA_DIR / "meta.json", typ="series")
    latest_wi = int(meta_label["latest_week_index"])
    target_wi = (week[0].year - 2017) * 48 + (week[0].month - 1) * 4 + min((week[0].day - 1) // 7, 3) + 1
    h = target_wi - latest_wi
    feats = pd.read_parquet(config.APP_DATA_DIR / "latest_features.parquet")
    X = feats[(feats["horizon"] == h) & feats["product_code"].astype(str).isin(CBSL_TO_DCS.values())]
    if X.empty:
        raise SystemExit(f"no app model for horizon {h}; export it first")
    fc = forecast(load_artifacts(h), X)
    fc["item_name"] = X["item_name"].to_numpy()
    fc["category"] = X["category"].astype(str).to_numpy()

    m = actual.reset_index()
    m["product_code"] = m["item"].map(CBSL_TO_DCS)
    res = m.dropna(subset=["product_code"]).merge(fc, on="product_code")
    res["actual_pct"] = np.expm1(res["actual_logchg"]) * 100
    res["low_pct"] = (res["low_price"] / res["base_price"] - 1) * 100
    res["high_pct"] = (res["high_price"] / res["base_price"] - 1) * 100
    thr = config.DIRECTION_THRESHOLD
    to_dir = lambda r: np.where(r > thr, "Rise", np.where(r < -thr, "Fall", "Stable"))  # noqa: E731
    res["actual_dir"] = to_dir(res["actual_logchg"])
    res["in_range"] = res["actual_pct"].between(res["low_pct"], res["high_pct"])

    n = len(res)
    mae_model = np.mean(np.abs(res["pred_logret"] - res["actual_logchg"]))
    mae_naive = np.mean(np.abs(res["actual_logchg"]))
    print(f"\nLive check for {week[0]}..{week[1]} (horizon {h} weeks from DCS week {meta_label['latest_week_label']}), "
          f"{n} items")
    print(f"  direction correct : model {np.mean(res['direction'] == res['actual_dir']):.0%}  |  "
          f"'no change' {np.mean(res['actual_dir'] == 'Stable'):.0%}")
    print(f"  mean abs error of the % change (log): model {mae_model:.3f}  |  'no change' {mae_naive:.3f}  "
          f"(ratio {mae_model / mae_naive:.2f})")
    print(f"  actual change inside the 80% range: {res['in_range'].mean():.0%}")

    out = res[["item", "product_code", "item_name", "category", "markets", "cbsl_base", "cbsl_week",
               "week_Pettah", "week_Narahenpita", "actual_pct", "change_pct", "low_pct", "high_pct",
               "direction", "actual_dir", "in_range"]].rename(
        columns={"change_pct": "forecast_pct", "direction": "forecast_dir"}).sort_values("category")
    out.insert(0, "horizon", h)
    out.insert(1, "week_first", str(week[0]))
    out.insert(2, "week_last_report", str(daily[daily.period == "week"]["date"].max()))
    out.round(1).to_csv(config.APP_DATA_DIR / "live_check.csv", index=False)
    tables = config.REPORTS_DIR / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    path = tables / f"live_check_{week[0]:%Y-%m}-W{min((week[0].day - 1) // 7, 3) + 1}.csv"
    out.round(1).to_csv(path, index=False)
    pd.set_option("display.width", 200)
    print(out.drop(columns=["product_code", "week_first", "week_last_report"]).round(1).to_string(index=False))
    print(f"\nwritten {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
