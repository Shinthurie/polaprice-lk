"""
Re-collect the raw source files for the dataset from their official public sources.

  python src/collect_data.py            # downloads everything into data/raw/
  python src/collect_data.py --only dcs # one source: dcs | fx | fuel | weather

Sources
  dcs     Department of Census and Statistics - Open Market Retail Prices dashboard
          https://www.statistics.gov.lk/DashBoard/Prices/  (data file: Prices_Data.php)
  fx      Central Bank of Sri Lanka - Daily Buying and Selling Exchange Rates (TT), 2005-latest
          https://www.cbsl.gov.lk/en/rates-and-indicators/exchange-rates
  fuel    Ceylon Petroleum Corporation - Historical fuel prices archive
          https://ceypetco.gov.lk/marketing-sales/historical-prices/
  weather Open-Meteo Historical Weather API (ERA5-based reanalysis), CC BY 4.0
          https://open-meteo.com/en/docs/historical-weather-api

The original files in data/raw/ were collected on 2026-12-06 through a web browser.
This script reproduces the same layout; outputs should match except for newly published weeks.
"""
import argparse
import csv
import io
import json
import re
import time
from datetime import date, timedelta
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research data collection; CM3720 student project)"}

MONTHS = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "Apri": 4, "May": 5, "Jun": 6, "June": 6, "Jul": 7,
          "July": 7, "Aug": 8, "Auge": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}


def _js_array(text, var):
    """Extract `var <name>=[...]` from the dashboard's JS data file and parse it as JSON."""
    start = text.index("[", text.index(f"var {var}"))
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                body = text[start:i + 1]
                break
    body = re.sub(r":\s*''", ":null", body)          # JS empty strings written with single quotes
    body = re.sub(r",\s*([\]}])", r"\1", body)        # trailing commas
    return json.loads(body)


def collect_dcs():
    url = "https://www.statistics.gov.lk/DashBoard/Prices/Prices_Data.php"
    text = requests.get(url, headers=UA, timeout=120).text
    pip, prices, uvbl = _js_array(text, "pip"), _js_array(text, "prices"), _js_array(text, "uvbl")
    assert len(prices) == len(uvbl) and all(a["Date"] == b["Date"] for a, b in zip(prices, uvbl))

    out = RAW / "dcs_weekly_retail_prices_2017_2026.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["week_index", "week_label_original", "year", "month", "week_of_month", "approx_week_start",
                    "product_code", "item_name", "category", "unit", "price_lkr", "missing_reason"])
        for i, (row, reasons) in enumerate(zip(prices, uvbl), start=1):
            wk, mon, yr = row["Date"].split(".")
            m, k = MONTHS[mon], int(wk[1:])
            d = f"{yr}-{m:02d}-{1 + 7 * (k - 1):02d}"
            for p in pip:
                v = row.get(p["product"])
                price = f"{v:.2f}" if isinstance(v, (int, float)) else ""
                reason = re.sub(r"\s+", " ", str(reasons.get(p["product"]) or "")).strip()
                w.writerow([i, row["Date"], yr, m, k, d, p["product"], p["name"], p["category"],
                            p["product"].split("_")[-1], price, reason])
    print(f"dcs: {len(prices)} weeks x {len(pip)} items -> {out.name}")


def collect_fx():
    url = ("https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/sheets/"
           "IF_Buying_Selling_Exchange_Rates.xlsx")
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    out = RAW / "cbsl_daily_exchange_rates_2005_latest.xlsx"
    out.write_bytes(r.content)
    print(f"fx: {len(r.content) / 1024:.0f} KB -> {out.name}")


def collect_fuel():
    url = "https://api.ceypetco.gov.lk/api/admin/historical-prices/active"
    data = requests.get(url, headers=UA, timeout=60).json()["data"]
    fuel = sorted((d for d in data if d["kind"] == "fuel"), key=lambda d: d["sortKey"])
    out = RAW / "ceypetco_fuel_price_revisions_1990_2026.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["effective_date", "date_label_original", "petrol_92_lkr", "petrol_95_lkr", "auto_diesel_lkr",
                    "super_diesel_lkr", "kerosene_lkr", "industrial_kerosene_lkr", "furnace_oil_800_lkr",
                    "furnace_oil_1500_high_lkr", "furnace_oil_1500_low_lkr"])
        for d in fuel:
            k = str(d["sortKey"])
            v = [str(x).strip() for x in d["values"]] + [""] * 9
            # archive column order: LP95, LP92, LAD, LSD, LK, LIK, FUR800, FUR1500(H), FUR1500(L)
            w.writerow([f"{k[:4]}-{k[4:6]}-{k[6:8]}", d["dateLabel"], v[1], v[0], v[2], v[3], v[4], v[5], v[6], v[7], v[8]])
    print(f"fuel: {len(fuel)} revisions -> {out.name}")


LOCATIONS = [
    ("Nuwara Eliya", "Up-country vegetables, potatoes", 6.97, 80.78),
    ("Badulla (Welimada)", "Up-country vegetables, potatoes", 6.90, 80.91),
    ("Dambulla", "Main wholesale hub, low-country vegetables", 7.86, 80.65),
    ("Matale", "Big onions, vegetables, spices", 7.47, 80.62),
    ("Anuradhapura", "Paddy, vegetables", 8.31, 80.40),
    ("Polonnaruwa", "Paddy", 7.94, 81.00),
    ("Jaffna", "Red onions, chillies", 9.66, 80.02),
    ("Kurunegala", "Coconut triangle, paddy", 7.49, 80.36),
    ("Colombo", "Retail markets", 6.93, 79.85),
    ("Negombo", "West-coast fishing", 7.21, 79.84),
    ("Galle", "South-coast fishing", 6.03, 80.22),
    ("Trincomalee", "East-coast fishing", 8.57, 81.23),
]


def collect_weather(start="2016-12-01", end=None):
    end = end or (date.today() - timedelta(days=2)).isoformat()
    params = {
        "latitude": ",".join(str(l[2]) for l in LOCATIONS),
        "longitude": ",".join(str(l[3]) for l in LOCATIONS),
        "start_date": start, "end_date": end, "timezone": "Asia/Colombo",
        "daily": "precipitation_sum,temperature_2m_mean,temperature_2m_max,temperature_2m_min,wind_speed_10m_max",
    }
    for attempt in range(3):
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=300)
        if r.ok:
            break
        time.sleep(10)
    r.raise_for_status()
    data = r.json()
    data = data if isinstance(data, list) else [data]
    out = RAW / "openmeteo_daily_weather_12_locations_2016_2026.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "location", "role", "latitude", "longitude", "precipitation_mm", "temp_mean_c",
                    "temp_max_c", "temp_min_c", "wind_speed_max_kmh"])
        for (name, role, la, lo), o in zip(LOCATIONS, data):
            d = o["daily"]
            for i, t in enumerate(d["time"]):
                w.writerow([t, name, role, la, lo, d["precipitation_sum"][i], d["temperature_2m_mean"][i],
                            d["temperature_2m_max"][i], d["temperature_2m_min"][i], d["wind_speed_10m_max"][i]])
    print(f"weather: {len(data)} locations, {start}..{end} -> {out.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["dcs", "fx", "fuel", "weather"])
    args = ap.parse_args()
    jobs = {"dcs": collect_dcs, "fx": collect_fx, "fuel": collect_fuel, "weather": collect_weather}
    for name, fn in jobs.items():
        if args.only in (None, name):
            fn()
