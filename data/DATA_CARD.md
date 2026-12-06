# Sri Lanka Food Prices & Drivers 2017–2026

**Weekly retail prices of 122 food items in Colombo markets, aligned with the exchange rate, fuel prices, regional weather and seasonal calendar: an ML-ready dataset built from official Sri Lankan sources.**

## Why this dataset exists
Food prices in Sri Lanka swung sharply during and after the 2022 economic crisis. The Department of Census and Statistics (DCS) publishes weekly retail prices on an interactive dashboard, but the full history isn't available as one clean, documented file, and it isn't linked to the factors that move prices. This dataset collects the complete DCS history, cleans it and joins it week by week with:
- the USD/LKR exchange rate (Central Bank of Sri Lanka)
- official fuel prices (Ceylon Petroleum Corporation)
- rainfall, temperature and wind in the main growing and fishing areas (Open-Meteo)
- festival, monsoon and cultivation-season flags

It's intended for price forecasting, explainable ML (e.g. SHAP), inflation analysis and food-security research.

## Sources
| Data | Publisher | Link | Notes |
|---|---|---|---|
| Weekly retail prices | Department of Census and Statistics, Prices and Wages Division | https://www.statistics.gov.lk/DashBoard/Prices/ | Average open-market retail prices, Colombo District |
| Daily exchange rates | Central Bank of Sri Lanka | https://www.cbsl.gov.lk/en/rates-and-indicators/exchange-rates | Commercial banks' average TT buying/selling rates (USD) |
| Fuel price revisions | Ceylon Petroleum Corporation (Ceypetco) | https://ceypetco.gov.lk/marketing-sales/historical-prices/ | Official retail prices per litre, effective dates |
| Daily weather | Open-Meteo Historical Weather API (ERA5-based reanalysis) | https://open-meteo.com/ | Licensed CC BY 4.0. Model reanalysis, not station readings |

Collected on **6 December 2026**. The collection and build code is in the project repository (`src/collect_data.py`, `src/build_dataset.py`).

## Files
| File | Rows | Description |
|---|---|---|
| `food_prices_with_drivers.csv` | 57,096 | **Main table.** One row per (week, item): price plus all weekly drivers |
| `prices_weekly_long.csv` | 57,096 | Cleaned prices only (one row per week × item) |
| `weekly_drivers.csv` | 468 | One row per DCS week: exchange rate, fuel, weather, calendar flags |
| `raw/` | – | The four original source files exactly as collected |

## Coverage
- **468 weeks**: week 1 of January 2017 to week 4 of September 2026 (DCS publishes 4 weeks per month)
- **122 items in 23 categories**: low-country and up-country vegetables, leaves, coconut, betel leaves, arecanuts, potatoes, oils, spices, red and big onions, rice, pulses and flour, sugar, sea fish (large and small), dried fish, meat and poultry, eggs, canned fish, milk powder, fruits, bakery goods
- **51,962 observed prices** (91.0% of item-weeks). 105 items have at least 90% of weeks observed.
- **12 weather locations**: Nuwara Eliya, Welimada (Badulla), Dambulla, Matale, Anuradhapura, Polonnaruwa, Jaffna, Kurunegala, Colombo, Negombo, Galle, Trincomalee

## Columns: `food_prices_with_drivers.csv`
**Time and item**
| Column | Description |
|---|---|
| `week_index` | 1…468, chronological DCS week number |
| `week_label` | `YYYY-MM-W#`, e.g. `2022-07-W2` |
| `week_label_original` | Label exactly as published by DCS (e.g. `W2.Jul.2022`, including DCS typos such as `Apri`, `Auge`) |
| `year`, `month`, `week_of_month` | Calendar parts (week_of_month 1–4) |
| `week_start`, `week_end` | Assumed day range of the DCS week (see *Week alignment*) |
| `product_code` | DCS product code, e.g. `Carrot_UCVEG_1kg` |
| `item_name` | Item name with obvious spelling slips fixed (e.g. *Tomatoe → Tomato*) |
| `item_name_dcs` | Item name exactly as published by DCS |
| `category` | DCS category (23) |
| `unit` | Pricing unit: `1kg`, `Bunch`, `Each`, `400g`, `100 leaves`, ... |
| `price_lkr` | **Average retail price in Sri Lankan rupees** (blank if not available) |
| `missing_reason` | Why a price is blank: *Not available in the market*, *Sinhala Tamil New Year*, *Easter Attack*, *Due to Curfew*, *Presidential election*, *Zero in source (treated as not available)*, *Not reported* |
| `market_basket` | `14_markets` (to Jan 2023) or `10_main_markets` (from Feb 2023): DCS changed the surveyed markets |
| `qc_large_weekly_jump` | True if the price more than doubled or halved versus the previous week (kept, flagged) |
| `item_coverage` | Share of weeks with an observed price for this item |

**Exchange rate (CBSL)**
| Column | Description |
|---|---|
| `usd_lkr_mid_mean` | Mean of daily (buying + selling)/2 USD/LKR TT rate during the week |
| `usd_lkr_buy_mean`, `usd_lkr_sell_mean` | Weekly mean buying / selling rate |
| `fx_trading_days` | Number of trading days in the week (0 = holiday week, rate carried forward) |

**Fuel (Ceypetco), LKR per litre, in force at the end of the week**
| Column | Description |
|---|---|
| `petrol_92_lkr`, `petrol_95_lkr`, `auto_diesel_lkr`, `super_diesel_lkr`, `kerosene_lkr` | Official retail fuel prices |
| `fuel_price_effective_date` | Date of the revision in force |
| `fuel_revised_this_week` | True if a price revision took effect during the week |

**Weather (Open-Meteo), weekly aggregates per location**
| Column pattern | Description |
|---|---|
| `rain_mm_<location>` | Total rainfall in the week (mm) |
| `heavy_rain_days_<location>` | Days in the week with ≥ 50 mm rain |
| `temp_mean_c_<location>` | Mean daily temperature (growing areas: Nuwara Eliya, Badulla, Dambulla, Jaffna) |
| `wind_max_kmh_<location>` | Maximum daily wind speed (fishing ports: Negombo, Galle, Trincomalee) |

**Calendar**
| Column | Description |
|---|---|
| `season_avurudu` | 1 in weeks 1–3 of April (Sinhala & Tamil New Year demand) |
| `season_christmas` | 1 in weeks 3–4 of December |
| `monsoon` | `southwest` (May–Sep), `northeast` (Dec–Feb), `first_inter_monsoon` (Mar–Apr), `second_inter_monsoon` (Oct–Nov) |
| `cultivation_season` | `maha` (Oct–Mar) or `yala` (Apr–Sep) |

## Processing
1. The DCS dashboard data file was parsed into a long table (week × item). DCS typos in month labels were normalised; the original labels are kept.
2. 85 prices recorded as `0.00` (mostly during 2022 shortages) were set to missing, with a reason.
3. Weeks were mapped to day ranges (see below). Daily exchange rates and weather were aggregated to these weeks, and the fuel price in force at the end of each week was attached.
4. Quality checks: no duplicate (week, item) pairs, no negative prices, 12 large week-to-week jumps flagged rather than removed.

## Week alignment (assumption)
DCS publishes weeks as W1–W4 of each month without exact dates. This dataset assumes **W1 = days 1–7, W2 = 8–14, W3 = 15–21, W4 = 22 to month end.** Week 4 is therefore 7–10 days long.

## Known limitations
- Prices are **Colombo District retail averages**, not national or wholesale prices.
- The **surveyed markets changed in February 2023** (14 → 10 markets), which may cause a small level shift. Use `market_basket`.
- Some items have long gaps: imported rice varieties, several milk powder brands and local big onions are below 50% coverage.
- Weather is **reanalysis model data** (about 9–25 km resolution), not rain-gauge readings, and each location is a single representative point.
- Calendar flags are approximate (e.g. Vesak and Poson move with the lunar calendar and aren't included).
- Week day ranges are an assumption (see above).
- The latest DCS week available at collection time was W4 September 2026.

## License and citation
Original data © Department of Census and Statistics Sri Lanka, Central Bank of Sri Lanka and Ceylon Petroleum Corporation: public statistics, reproduced with attribution. Weather data © Open-Meteo.com, CC BY 4.0.
This compiled dataset is released under **CC BY-SA 4.0** (Attribution-ShareAlike). Please credit the original publishers and this dataset.

> Shinthurie Markandakuganathan (2026). *Sri Lanka Food Prices & Drivers 2017–2026* [Data set]. Kaggle. https://www.kaggle.com/datasets/shinthurie/ri-lanka-food-prices-and-drivers-2017-2026
