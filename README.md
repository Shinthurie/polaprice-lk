# PolaPrice LK: Sri Lanka Food Price Forecaster

> **CM3720 Machine Learning: Continuous Assessment** · Shinthurie Markandakuganathan
>
> Forecasts the retail price of 106 food items in Colombo markets **1 to 16 weeks ahead**, gives a likely
> price range, and **explains every forecast with SHAP** in plain language. *Pola* means "market" in Sinhala.

| | Link |
|---|---|
| Source code | https://github.com/Shinthurie/polaprice-lk |
| Dataset (Kaggle) | https://www.kaggle.com/datasets/shinthurie/ri-lanka-food-prices-and-drivers-2017-2026 |
| Live app (Streamlit) | https://polaprice-lk-2nymzxtbbxjyp3qrcaxgjc.streamlit.app/ |

---

## 1. Problem
Sri Lanka's 2022 economic crisis caused extreme food price swings. Shortages, a collapsing rupee (about Rs. 200 → Rs. 360
per US dollar) and fuel price hikes (auto diesel Rs. 121 → Rs. 460 per litre) pushed many items up by more than 100%
within months. Volatility continues: in September 2026 tomatoes cost 110% and green chillies 128% more than in September
2025 (monthly average of DCS weekly retail prices, Colombo).

Households, canteens, small retailers and farmers make weekly buying and selling decisions with **no forward-looking
price information**: official statistics only describe the past. PolaPrice LK learns from about 10 years of official
weekly retail prices together with the drivers behind them (the rupee, fuel prices, rain in the growing regions, rough
seas for fish, festival seasons) and forecasts where each price is heading, with the main reasons.

**Who benefits:** households budgeting, restaurant and canteen owners, small retailers, farmers timing their sales,
and journalists or policy analysts tracking food inflation.

## 2. Dataset: *Sri Lanka Food Prices & Drivers 2017–2026* (built for this project)
| Source | Publisher | Used for |
|---|---|---|
| Weekly retail prices | Department of Census and Statistics (DCS) | Target: 122 items, 23 categories, Colombo District |
| Daily exchange rates | Central Bank of Sri Lanka (CBSL) | USD/LKR level and changes |
| Fuel price revisions | Ceylon Petroleum Corporation (Ceypetco) | Diesel and petrol prices |
| Daily weather | Open-Meteo (ERA5 reanalysis, CC BY 4.0) | Rain, temperature and wind at 12 growing and fishing locations |

- **57,096 rows × 64 columns**: 468 DCS weeks (2017-01-W1 → 2026-09-W4) × 122 items; 91% of item-weeks have an observed price.
- DCS publishes **4 weeks per month** (W1–W4), not ISO weeks. Assumed day ranges: W1 = days 1–7, W2 = 8–14, W3 = 15–21, W4 = 22–month end.
- Missing prices are kept blank with a reason (not available, Avurudu, Easter attack, curfew, election, zero in source) and are **never forward-filled as targets**.
- 12 extreme week-to-week jumps are flagged (`qc_large_weekly_jump`), checked in the EDA and kept.
- Full column dictionary, processing steps and limitations: [`data/DATA_CARD.md`](data/DATA_CARD.md).

| File | Rows | Description |
|---|---|---|
| `data/processed/food_prices_with_drivers.csv` | 57,096 | Main model-ready table: price + all weekly drivers |
| `data/processed/prices_weekly_long.csv` | 57,096 | Cleaned prices only |
| `data/processed/weekly_drivers.csv` | 468 | One row per week: FX, fuel, weather, calendar |
| `data/raw/` | – | The four source files exactly as collected (6 Dec 2026) |

## 3. Method

### 3.1 Task
- **Unit:** one (item, week *t*) row, using only information available at the end of week *t*.
- **Target:** log price change over horizon *h* ∈ {1, 4} weeks: `y = log(price[t+h]) − log(price[t])`.
  Log returns put Rs. 50 bread and Rs. 4,500 mutton on the same scale, so **one global model per horizon** learns from all items.
- **Forecast price:** `price[t] × exp(ŷ)`. **Direction:** *Rise* if ŷ > +5%, *Fall* if ŷ < −5%, else *Stable*.
  ±5% sits above the typical monthly move of stable packaged goods.
- **Items modelled:** the 106 items observed in at least 80% of weeks.

### 3.2 Features (all from data at or before week *t*)
| Group | Features |
|---|---|
| Own price history | Log returns over 1, 2, 4, 8, 13, 26, 52 weeks; price vs 52-week mean; 8-week volatility; same-period change last year; weeks since last observed price |
| Cross-item | Mean 4-week return of the item's category (excluding the item) |
| Exchange rate | USD/LKR level, 4- and 13-week change |
| Fuel | Diesel and petrol 92 prices, 4- and 13-week change, revised this week / in the last 4 weeks |
| Weather (item-relevant) | Rain over 1, 2, 4 weeks, heavy-rain days, temperature, fishing-port wind, taken from **the item's own producing region** (table below) |
| Calendar | Month, week of month, monsoon, cultivation season; Avurudu / Christmas falling inside the forecast period (known in advance) |
| Categorical | Category, product, unit, market basket |

| Categories | Weather region |
|---|---|
| Up-country vegetables, potatoes | Nuwara Eliya, Badulla (Welimada) |
| Low-country vegetables, leaves, fruits | Dambulla, Matale, Kurunegala |
| Red onions | Jaffna |
| Big onions | Matale, Dambulla |
| Rice | Anuradhapura, Polonnaruwa |
| Coconut, oils and fats | Kurunegala |
| Sea fish, dried fish | Wind and rain at Negombo, Galle, Trincomalee |
| Other (imported / packaged) | Colombo rain only |

**No leakage:** [`tests/test_no_leakage.py`](tests/test_no_leakage.py) corrupts every price and driver after a cut-off
week and checks that no feature at or before the cut-off changes.

### 3.3 Validation: time-based only
A random split would let the model learn from weeks *after* the ones it is tested on (e.g. the 2022 crisis dynamics) and
would inflate the scores, so all splits follow time.
- **Hold-out test:** 2025-01-W1 → the latest week with a known target (2026). Used once, for the final evaluation.
- **Tuning:** rolling-origin CV on data ≤ 2024: train ≤ 2021 → validate 2022; ≤ 2022 → 2023; ≤ 2023 → 2024.
- **Deployment model:** refit on all available data.

### 3.4 Models
| Role | Model |
|---|---|
| Baseline | Naive "no change" (ŷ = 0), the bar to beat; MASE is measured against it |
| Baseline | Seasonal naive (last year's change over the same period) |
| Baseline | Ridge regression (lecture model, baseline only) |
| Baseline | Single decision tree (lecture model, baseline only) |
| Main | **LightGBM** (L1 objective, robust to price spikes) |
| Main | **CatBoost** (MAE loss, native categorical handling with ordered boosting) |
| **Final** | **Ensemble of LightGBM + CatBoost**: weighted average or Ridge stacking on out-of-fold predictions, whichever is better in CV |

**Why gradient-boosted trees:** tabular data with mixed numeric and categorical features, non-linear interactions (rain
matters for carrots but not for sugar; the exchange rate matters for imported goods), missing values and outliers.
Boosted trees are state of the art for this kind of data, fast to retrain weekly, and work exactly with TreeSHAP.
**No deep learning or neural networks** are used (module rule; the data is also small and tabular).

**Tuning:** Optuna (TPE sampler, seed 42) minimising the mean rolling-CV MAE of log returns, with early stopping on each fold
(h = 4: 20 LightGBM + 6 CatBoost trials; h = 1: 8 + 3 trials, time-boxed).

**Prediction intervals:** 80% split-conformal intervals from per-category residual quantiles on the 2024 validation year,
with empirical coverage reported on the test set.

### 3.5 Explainability (SHAP)
Both base models' SHAP values are computed with exact TreeSHAP. Because the ensemble is a linear combination of the two
models, its SHAP values are exactly the same weighted combination of theirs (SHAP is additive). The project produces global
importance, dependence and local waterfall plots, and the app shows a per-forecast chart plus the **top 3 reasons in plain
English** (e.g. *"The price is 31% above its 1-year average — this is pulling the forecast down (−4.6%)."*).

## 4. Results (hold-out 2025–2026)
Untouched test period 2025-01 → 2026-09: 8,466 forecasts at h = 4 and 8,784 at h = 1, for 106 items. **MASE < 1 means
better than the naive "price stays the same" forecast.**

| Model | MAE h=4 (Rs.) | MASE h=4 | Direction acc. h=4 | MASE h=1 |
|---|---|---|---|---|
| Naive (no change) | 62.8 | 1.000 | 0.577 | 1.000 |
| Seasonal naive | 101.0 | 1.608 | 0.518 | 1.752 |
| Ridge regression | 67.8 | 1.080 | 0.569 | 1.036 |
| Decision tree | 63.8 | 1.015 | 0.599 | 1.020 |
| LightGBM (tuned) | 57.0 | 0.907 | 0.661 | 0.952 |
| CatBoost (tuned) | 57.5 | 0.915 | 0.653 | 0.974 |
| **Ensemble (final)** | **56.5** | **0.900** | **0.662** | **0.952** |

- The ensemble cuts the 4-week error of "no change" by **10%**, and by **14% for volatile items** (vegetables, onions, fish:
  MASE 0.857, direction accuracy 0.338 → 0.513).
- For stable packaged goods (rice, sugar, milk powder, bakery) "no change" stays best (MASE 1.03 at h = 4): their prices
  move in rare administered steps.
- The 80% conformal intervals cover 81.5% of outcomes at h = 4 and 86.4% at h = 1.
- SHAP: mean reversion (price vs its 1-year average) is the strongest driver; heavy rain in Nuwara Eliya/Welimada pushes
  up-country vegetable prices up; calm seas push fish prices up.

**Weekly forecasts up to January 2027 (8 to 16 weeks).** DCS publishes with a delay (on 6 Dec 2026 the latest week
was W4 September 2026), so the app also has one model for each horizon from 8 to 16 weeks. They cover every week from
the end of November 2026 to the end of January 2027. These models reuse the tuned h = 4 hyperparameters
(`src/train_long.py`), use **purged** splits (no training target falls in the validation or test period) and are
tested on the same 2025–26 hold-out:

| Horizon | MAE naive (Rs.) | MAE seasonal naive | MAE ensemble | MASE | MASE volatile | MASE stable | Direction acc. (naive) | 80% coverage |
|---|---|---|---|---|---|---|---|---|
| 8 weeks | 90.0 | 135.5 | 76.3 | **0.848** | 0.772 | 1.068 | 0.617 (0.471) | 77.3% |
| 9 weeks | 95.2 | 142.7 | 80.3 | **0.844** | 0.767 | 1.062 | 0.603 (0.451) | 75.5% |
| 10 weeks | 99.0 | 148.1 | 83.8 | **0.846** | 0.757 | 1.092 | 0.580 (0.438) | 75.1% |
| 11 weeks | 102.4 | 153.5 | 85.4 | **0.834** | 0.746 | 1.068 | 0.577 (0.430) | 77.1% |
| 12 weeks | 106.4 | 156.5 | 88.8 | **0.835** | 0.738 | 1.085 | 0.565 (0.408) | 75.9% |
| 13 weeks | 110.2 | 160.4 | 90.4 | **0.821** | 0.722 | 1.071 | 0.556 (0.396) | 75.4% |
| 14 weeks | 112.9 | 162.7 | 93.7 | **0.830** | 0.725 | 1.087 | 0.527 (0.390) | 74.1% |
| 15 weeks | 115.7 | 166.1 | 95.2 | **0.823** | 0.714 | 1.080 | 0.531 (0.380) | 73.8% |
| 16 weeks | 117.9 | 168.3 | 95.6 | **0.811** | 0.709 | 1.041 | 0.529 (0.376) | 74.4% |

The gain over "no change" grows with the horizon, again driven by volatile items. The intervals are slightly too
narrow at long horizons (calibrated on 2024, a calmer year).

**Live check against real market prices (week of 1 December 2026).** The Central Bank's Daily Price Report gives
retail prices in Colombo (Pettah and Narahenpita) up to 4 December 2026. For the 32 items that match a DCS item,
`src/live_check.py` compares the real change from DCS week W4 September (22–30 Sep) to this week with the 9-week
forecast for this week. Because the two sources survey different markets, it compares changes, not price levels.

| Measure | Model | "No change" |
|---|---|---|
| Direction (Rise / Stable / Fall) correct | **53%** | 38% |
| Mean absolute error of the change (log) | 0.180 | **0.166** |
| Real change inside the 80% range | 72% | – |

The model forecast the falls in fish and fruit prices and the flat rice prices correctly. But a few prices jumped
sharply between October and December, which past data could not foresee: carrot +133%, dried chilli +112%, red onion
+60%, cabbage +47%, green chilli +35% and eggs +26%. These jumps made the model's average error 9% larger than
"no change" for this one week. This is an honest out-of-sample check on genuinely new data; with one week and 32 items
it is small, but it shows the main weakness: sudden supply shocks. The app shows this check next to the forecast for
each of the 32 items. Item-level results: `reports/tables/live_check_2026-12-W1.csv`.

Full tables and plots: `reports/tables/`, `reports/figures/`, notebooks 02 and 03, and `reports/report.md`.

## 5. The app
A Streamlit app with four pages, designed for everyday shoppers, vendors and farmers (no jargon, no clutter):
1. **Price forecast:** search for an item and pick a week from the dropdown, from this week to the end of next month. A plain-language answer card says
   whether the price is likely to rise, fall or stay the same, the expected price, and an 80% likely range. Below it are
   the top three reasons (from SHAP) and a two-year price chart with the forecast. You can also enter the price you
   see at your market today.
2. **What if:** change rain in the growing area, the USD/LKR rate and the diesel price, and compare the forecast with
   actual conditions side by side (a scenario tool).
3. **Market outlook:** how many items are likely to rise, stay stable or fall, the biggest expected rises and falls,
   and a filterable table of all items.
4. **About:** how it works in three steps, accuracy in plain words, limitations, sources, links and a disclaimer.

The app does no training: it loads saved models and small Parquet files, so it starts fast.

## 6. Repository structure
```
polaprice-lk/
├── app/
│   └── app.py                    # Streamlit application
├── data/
│   ├── raw/                      # 4 source files exactly as collected
│   ├── processed/                # built by src/build_dataset.py
│   ├── app/                      # small Parquet files used by the app
│   └── DATA_CARD.md              # dataset documentation (also the Kaggle description)
├── models/                       # tuned parameters, ensemble weights, intervals, metrics, deployment models
├── notebooks/
│   ├── 01_eda.ipynb              # exploratory data analysis
│   ├── 02_baselines_and_models.ipynb
│   └── 03_shap_explainability.ipynb
├── reports/
│   ├── figures/                  # all figures used in the report and slides
│   ├── tables/                   # evaluation tables
│   └── report.md                 # project report
├── src/
│   ├── config.py                 # paths, horizons, thresholds, CV folds, item→region map, seed
│   ├── collect_data.py           # downloads the raw sources
│   ├── build_dataset.py          # raw → processed (cleaning, week alignment, joins, QC)
│   ├── prepare_kaggle_upload.py  # stages the dataset + metadata for Kaggle
│   ├── features.py               # time-aware feature engineering
│   ├── baselines.py              # baselines and evaluation metrics
│   ├── train.py                  # Optuna tuning + fits for LightGBM and CatBoost
│   ├── ensemble.py               # ensemble weights / stacking + conformal intervals
│   ├── evaluate.py               # hold-out comparison tables and plots
│   ├── explain.py                # SHAP values, plots and plain-English reasons
│   ├── predict.py                # shared inference used by the app
│   └── export_app_data.py        # final refit + app data export
├── tests/
│   ├── test_app_artifacts.py      # every item gets a sensible forecast for every week
│   ├── test_build_dataset.py
│   ├── test_no_leakage.py
│   └── test_predict_helpers.py
├── requirements.txt              # pinned runtime dependencies
├── requirements-dev.txt          # + Jupyter tools for the notebooks
└── packages.txt                  # system package for LightGBM on Streamlit Cloud
```

## 7. Setup and running
Requires **Python 3.11**.
```bash
git clone https://github.com/Shinthurie/polaprice-lk.git
cd polaprice-lk
python -m venv .venv
.venv\Scripts\activate                 # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt        # or requirements-dev.txt for the notebooks

python src/build_dataset.py            # raw → processed (optional: python src/collect_data.py re-downloads)
python src/baselines.py --horizon 4    # baseline scores (also --horizon 1)
python src/train.py --horizon 4 --lgbm-trials 20 --cat-trials 6   # Optuna tuning + fits (also --horizon 1); ~35 min
python src/ensemble.py --horizon 4     # ensemble + conformal intervals (also --horizon 1)
python src/train_long.py               # 8 to 16-week models for the app (reuses h=4 parameters); ~25 min
python src/evaluate.py                 # comparison tables and figures
python src/explain.py                  # SHAP figures
python src/export_app_data.py          # deployment models + app data
python src/live_check.py --pdf-dir <CBSL PDFs> --base 2026-09-22 2026-09-30 --week 2026-12-01 2026-12-07
                                       # optional: check this week's forecast against CBSL market prices
pytest -q                              # tests
streamlit run app/app.py               # run the app locally
```

## 8. Deployment
The app is deployed on **Streamlit Community Cloud** from this public repository (branch `main`, main file `app/app.py`,
Python 3.11). Hugging Face Spaces (Streamlit SDK) is the fallback with the same code. Streamlit Cloud puts idle apps to
sleep, so open the link once to wake it.

## 9. Limitations
- Prices are **Colombo District retail averages**, not national or wholesale prices.
- DCS changed the surveyed markets in February 2023 (14 → 10 markets); this is included as a feature.
- Weather is **reanalysis model data** at one representative point per location, not rain-gauge readings.
- Sudden shocks such as the 2022 crisis are very hard to forecast from past data.
- The naive "no change" forecast is very strong for stable packaged goods; the model adds most value for volatile items
  (vegetables, onions, fish) and for direction and risk signals.
- Week day ranges are an assumption; moving festivals (Vesak, Poson) are not included.

## 10. Future work
Wholesale prices (CBSL daily price report, Dambulla economic centre), automatic monthly data refresh, more regions,
a Sinhala/Tamil interface and SMS price alerts for farmers.

## 11. References and acknowledgements
- Department of Census and Statistics Sri Lanka, *Open market retail prices* dashboard: https://www.statistics.gov.lk/DashBoard/Prices/
- Central Bank of Sri Lanka, exchange rates: https://www.cbsl.gov.lk/en/rates-and-indicators/exchange-rates
- Ceylon Petroleum Corporation, historical fuel prices: https://ceypetco.gov.lk/marketing-sales/historical-prices/
- Open-Meteo Historical Weather API (CC BY 4.0): https://open-meteo.com/
- Ke et al. (2017), *LightGBM: A highly efficient gradient boosting decision tree*, NeurIPS.
- Prokhorenkova et al. (2018), *CatBoost: unbiased boosting with categorical features*, NeurIPS.
- Akiba et al. (2019), *Optuna: A next-generation hyperparameter optimization framework*, KDD.
- Lundberg & Lee (2017), *A unified approach to interpreting model predictions*, NeurIPS; Lundberg et al. (2020), *From local explanations to global understanding with explainable AI for trees*, Nature Machine Intelligence.
- Angelopoulos & Bates (2021), *A gentle introduction to conformal prediction and distribution-free uncertainty quantification*.
- pandas, NumPy, scikit-learn, Matplotlib, seaborn, Plotly and Streamlit.

**AI-use statement:** AI assistance (Claude) was used for code generation. All design choices, results and
interpretations were reviewed by the author.

## Author
Shinthurie Markandakuganathan: CM3720 Machine Learning
