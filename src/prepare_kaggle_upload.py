"""Stage the dataset for Kaggle, with a dataset-metadata.json that fills in the
title, subtitle, license, description (the data card), file descriptions and
column descriptions automatically.

Usage:
    python src/prepare_kaggle_upload.py --username <your-kaggle-username>
    kaggle datasets create -p kaggle_upload --dir-mode zip      # first upload (private)
    kaggle datasets version -p kaggle_upload -m "Update" --dir-mode zip   # later updates

The staging folder `kaggle_upload/` is git-ignored (it only duplicates data/).
"""
from __future__ import annotations

import argparse
import json
import shutil

import pandas as pd

import config

LOCATIONS = ["anuradhapura", "badulla", "colombo", "dambulla", "galle", "jaffna", "kurunegala",
             "matale", "negombo", "nuwara_eliya", "polonnaruwa", "trincomalee"]

COLUMN_DESCRIPTIONS = {
    "week_index": "Chronological DCS week number, 1 (2017-01-W1) to 468 (2026-09-W4)",
    "week_label": "Week label YYYY-MM-W#, e.g. 2022-07-W2",
    "week_label_original": "Week label exactly as published by DCS (includes DCS typos such as Apri, Auge)",
    "year": "Calendar year of the week",
    "month": "Calendar month of the week (1-12)",
    "week_of_month": "DCS week of month (1-4)",
    "week_start": "Assumed first day of the DCS week (W1=1-7, W2=8-14, W3=15-21, W4=22-month end)",
    "week_end": "Assumed last day of the DCS week",
    "product_code": "DCS product code, e.g. Carrot_UPCVEG_1kg",
    "item_name": "Item name with obvious spelling slips fixed (e.g. Tomatoe -> Tomato)",
    "item_name_dcs": "Item name exactly as published by DCS",
    "category": "DCS item category (23 categories)",
    "unit": "Pricing unit, e.g. 1kg, Bunch, Each, 400g, 100leaves",
    "price_lkr": "Average open-market retail price in Colombo District, Sri Lankan rupees (blank if not available)",
    "missing_reason": "Why price_lkr is blank (market unavailability, Avurudu, Easter attack, curfew, election, zero in source)",
    "market_basket": "Surveyed markets: 14_markets (to Jan 2023) or 10_main_markets (from Feb 2023)",
    "qc_large_weekly_jump": "True if the price more than doubled or halved versus the previous week (kept, flagged)",
    "item_coverage": "Share of the 468 weeks with an observed price for this item",
    "usd_lkr_mid_mean": "Weekly mean of daily (buying+selling)/2 USD/LKR TT rate (CBSL)",
    "usd_lkr_buy_mean": "Weekly mean USD/LKR TT buying rate (CBSL)",
    "usd_lkr_sell_mean": "Weekly mean USD/LKR TT selling rate (CBSL)",
    "fx_trading_days": "Number of FX trading days in the week (0 = holiday week, rate carried forward)",
    "fuel_price_effective_date": "Effective date of the Ceypetco fuel price revision in force at week end",
    "fuel_revised_this_week": "True if a fuel price revision took effect during the week",
    "petrol_92_lkr": "Petrol Octane 92 retail price, LKR/litre, at week end (Ceypetco)",
    "petrol_95_lkr": "Petrol Octane 95 retail price, LKR/litre, at week end (Ceypetco)",
    "auto_diesel_lkr": "Auto diesel retail price, LKR/litre, at week end (Ceypetco)",
    "super_diesel_lkr": "Super diesel retail price, LKR/litre, at week end (Ceypetco)",
    "kerosene_lkr": "Kerosene retail price, LKR/litre, at week end (Ceypetco)",
    "season_avurudu": "1 in weeks 1-3 of April (Sinhala & Tamil New Year demand)",
    "season_christmas": "1 in weeks 3-4 of December",
    "monsoon": "southwest (May-Sep), northeast (Dec-Feb), first_inter_monsoon (Mar-Apr), second_inter_monsoon (Oct-Nov)",
    "cultivation_season": "maha (Oct-Mar) or yala (Apr-Sep)",
}
for loc in LOCATIONS:
    name = loc.replace("_", " ").title()
    COLUMN_DESCRIPTIONS[f"rain_mm_{loc}"] = f"Total rainfall in the week at {name}, mm (Open-Meteo reanalysis)"
    COLUMN_DESCRIPTIONS[f"heavy_rain_days_{loc}"] = f"Days in the week with >= 50 mm rain at {name}"
    COLUMN_DESCRIPTIONS[f"temp_mean_c_{loc}"] = f"Mean daily temperature in the week at {name}, deg C"
    COLUMN_DESCRIPTIONS[f"wind_max_kmh_{loc}"] = f"Maximum daily wind speed in the week at {name}, km/h"

FILES = {
    config.MAIN_TABLE: "Main table. One row per (week, item): price plus all weekly drivers (FX, fuel, weather, calendar).",
    config.PRICES_LONG: "Cleaned DCS retail prices only, one row per (week, item).",
    config.WEEKLY_DRIVERS: "One row per DCS week: USD/LKR exchange rate, fuel prices, regional weather and calendar flags.",
}

PANDAS_TO_KAGGLE = {"int64": "integer", "float64": "number", "bool": "boolean"}


def schema_for(path):
    sample = pd.read_csv(path, nrows=2000)
    fields = []
    for col, dtype in sample.dtypes.items():
        fields.append({
            "name": col,
            "description": COLUMN_DESCRIPTIONS.get(col, ""),
            "type": PANDAS_TO_KAGGLE.get(str(dtype), "string"),
        })
    return {"fields": fields}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--username", required=True, help="your Kaggle username")
    ap.add_argument("--slug", default="sri-lanka-food-prices-and-drivers")
    ap.add_argument("--author", default="Shinthurie Markandakuganathan", help="name for the citation line")
    args = ap.parse_args()

    out = config.ROOT / "kaggle_upload"
    if out.exists():
        shutil.rmtree(out)
    (out / "raw").mkdir(parents=True)

    resources = []
    for path, desc in FILES.items():
        shutil.copy2(path, out / path.name)
        resources.append({"path": path.name, "description": desc, "schema": schema_for(path)})
    for raw in sorted(config.RAW_DIR.iterdir()):
        if raw.is_file():
            shutil.copy2(raw, out / "raw" / raw.name)

    url = f"https://www.kaggle.com/datasets/{args.username}/{args.slug}"
    description = (config.DATA_DIR / "DATA_CARD.md").read_text(encoding="utf-8")
    description = description.replace("<Your Name>", args.author).replace("<dataset URL>", url)

    meta = {
        "title": "Sri Lanka Food Prices & Drivers 2017-2026",
        "subtitle": "Weekly Colombo retail prices of 122 foods + FX, fuel & regional weather",
        "id": f"{args.username}/{args.slug}",
        "licenses": [{"name": "CC-BY-SA-4.0"}],
        "keywords": ["food", "economics", "time series", "asia", "regression", "tabular"],
        "description": description,
        "resources": resources,
    }
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Staged {len(resources)} processed files + raw/ in {out}")
    print(f"Dataset will be: {url}")
    print("Next: kaggle datasets create -p kaggle_upload --dir-mode zip")


if __name__ == "__main__":
    main()
