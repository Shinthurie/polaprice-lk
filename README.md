# 🥕 PolaPrice LK: Sri Lanka Food Price Forecaster

> CM3720 Machine Learning: Continuous Assessment
> Forecasting weekly food prices in Colombo markets 1 and 4 weeks ahead, with SHAP explanations.

## Problem
Sri Lanka's 2022 economic crisis caused extreme food price swings, and volatility continues: in September 2026 tomatoes
were 115% and green chillies 99% more expensive than a year earlier. Households, small food businesses and farmers
make weekly decisions with no forward-looking price information. **PolaPrice LK** learns from ~10 years of official
weekly retail prices and the drivers behind them (the rupee, fuel prices, rain in growing regions, rough seas,
festival seasons). It forecasts each item's price and explains *why* using SHAP.

## Links
| Item | Link |
|---|---|
| 📊 Dataset (Kaggle) | _to be added_ |
| 🚀 Live app | _to be added_ |

## Dataset: *Sri Lanka Food Prices & Drivers 2017–2026* (built for this project)
| Source | Data |
|---|---|
| Department of Census and Statistics | Weekly retail prices, 122 items, 468 weeks (2017–2026) |
| Central Bank of Sri Lanka | Daily USD/LKR exchange rates |
| Ceylon Petroleum Corporation | Fuel price revisions |
| Open-Meteo | Daily weather for 12 growing and fishing locations |

57,096 rows × 64 columns. Full documentation: [`data/DATA_CARD.md`](data/DATA_CARD.md).
Rebuild: `python src/collect_data.py` (re-download, optional) → `python src/build_dataset.py`.

## Approach
- Global gradient-boosted tree models (**LightGBM + CatBoost ensemble**) forecasting log price change at 1 and 4 weeks
- Baselines: naive "no change", seasonal naive, Ridge regression, decision tree
- Time-based validation (train ≤ 2024, test 2025–2026), Optuna hyperparameter tuning
- **SHAP** explanations, globally and for every forecast in the app
- No deep learning / neural networks (module requirement)

## Setup
```bash
git clone https://github.com/Shinthurie/polaprice-lk.git
cd polaprice-lk
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python src/build_dataset.py
streamlit run app/app.py
```
_Training and evaluation commands will be added as the project progresses._

## Repository structure
See `CLAUDE.md` (section 7).

## Acknowledgements and sources
Department of Census and Statistics Sri Lanka · Central Bank of Sri Lanka · Ceylon Petroleum Corporation ·
Open-Meteo.com (CC BY 4.0). Built with pandas, scikit-learn, LightGBM, CatBoost, Optuna, SHAP and Streamlit.
AI assistance (Claude) was used for guidance and code generation.

## Author
Shinthurie Markandakuganathan: CM3720 Machine Learning
