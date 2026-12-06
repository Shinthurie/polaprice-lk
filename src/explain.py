"""SHAP explainability for the LightGBM + CatBoost ensemble.

Each base model's TreeSHAP values are computed natively (LightGBM `pred_contrib=True`,
CatBoost `ShapValues`): both are exact TreeSHAP (Lundberg et al., 2020). Because the ensemble is
linear,  y_hat = b + w_l * f_lgbm + w_c * f_cat,  its SHAP values are exactly
    phi_ens = w_l * phi_lgbm + w_c * phi_cat,   base_ens = b + w_l * base_lgbm + w_c * base_cat
(SHAP values are additive under linear combination).

`python src/explain.py` writes the global, dependence and local figures for the report
(using the models fitted on <= 2024 and the 2025-26 hold-out rows).
"""
from __future__ import annotations

import calendar
import json

import numpy as np
import pandas as pd

import config
from features import CAT_FEATURES, feature_columns

FEATURES = feature_columns()

# Plain-English labels (no variable names are shown to users)
FEATURE_LABELS = {
    "log_base_price": "Current price level",
    "weeks_since_obs": "Weeks since last price report",
    "ret_1w": "Price change, last week",
    "ret_2w": "Price change, last 2 weeks",
    "ret_4w": "Price change, last 4 weeks",
    "ret_8w": "Price change, last 8 weeks",
    "ret_13w": "Price change, last 3 months",
    "ret_26w": "Price change, last 6 months",
    "ret_52w": "Price change, last 12 months",
    "rel52": "Price vs its 1-year average",
    "vol_8w": "Recent price volatility",
    "seasonal_ret": "Same period last year",
    "cat_ret_4w": "Similar items' recent price trend",
    "usd_lkr": "USD/LKR exchange rate",
    "usd_lkr_chg_4w": "Rupee change, last 4 weeks",
    "usd_lkr_chg_13w": "Rupee change, last 3 months",
    "diesel_lkr": "Diesel price",
    "diesel_chg_4w": "Diesel price change, last 4 weeks",
    "diesel_chg_13w": "Diesel price change, last 3 months",
    "petrol92_lkr": "Petrol price",
    "petrol92_chg_4w": "Petrol price change, last 4 weeks",
    "petrol92_chg_13w": "Petrol price change, last 3 months",
    "fuel_revised_this_week": "Fuel price revised this week",
    "fuel_revised_last_4w": "Fuel price revised recently",
    "region_rain_1w": "Rain in growing/fishing area, last week",
    "region_rain_2w": "Rain in growing/fishing area, last 2 weeks",
    "region_rain_4w": "Rain in growing/fishing area, last 4 weeks",
    "region_heavy_rain_days_4w": "Heavy-rain days, last 4 weeks",
    "region_temp_4w": "Temperature in growing area",
    "region_wind_1w": "Wind at fishing ports, last week",
    "region_wind_4w": "Wind at fishing ports, last 4 weeks",
    "month": "Time of year (month)",
    "week_of_month": "Week of the month",
    "avurudu_ahead": "Sinhala & Tamil New Year ahead",
    "christmas_ahead": "Christmas season ahead",
    "category": "Item category",
    "product_code": "This item's own price pattern",
    "unit": "Pricing unit",
    "market_basket": "Surveyed market set",
    "monsoon": "Monsoon season",
    "cultivation_season": "Cultivation season (Maha/Yala)",
}


def label(f):
    return FEATURE_LABELS.get(f, f)


# --------------------------------------------------------------------------
# SHAP values
# --------------------------------------------------------------------------
def lgbm_shap(model, X):
    contrib = model.predict(X[FEATURES], pred_contrib=True)
    return contrib[:, :-1], contrib[:, -1]


def cat_shap(model, X):
    from catboost import Pool
    Xc = X[FEATURES].copy()
    for c in CAT_FEATURES:
        Xc[c] = Xc[c].astype(str)
    sv = model.get_feature_importance(Pool(Xc, cat_features=CAT_FEATURES), type="ShapValues")
    return sv[:, :-1], sv[:, -1]


def ensemble_shap(lgbm, cat, ens, X):
    """Returns (shap_values [n, n_features], base_values [n]) for the linear ensemble."""
    sl, bl = lgbm_shap(lgbm, X)
    sc, bc = cat_shap(cat, X)
    values = ens["w_lgbm"] * sl + ens["w_cat"] * sc
    base = ens["intercept"] + ens["w_lgbm"] * bl + ens["w_cat"] * bc
    return values, base


# --------------------------------------------------------------------------
# Plain-English reasons
# --------------------------------------------------------------------------
def _pct(x):
    return f"{abs(np.expm1(x)) * 100:.0f}%"


def _updown(x, up="risen", down="fallen"):
    return up if x >= 0 else down


def describe(feature, value, row):
    """Describe the feature's current value in words (without the effect)."""
    region = config.REGION_NAMES.get(str(row.get("region", "")), "the growing area")
    cat = str(row.get("category", "this category")).lower()
    v = value
    if pd.isna(v) and feature not in CAT_FEATURES:
        return f"{label(feature)} is unknown"
    if feature.startswith("ret_"):
        period = {"ret_1w": "last week", "ret_2w": "the last 2 weeks", "ret_4w": "the last 4 weeks",
                  "ret_8w": "the last 8 weeks", "ret_13w": "the last 3 months",
                  "ret_26w": "the last 6 months", "ret_52w": "the last 12 months"}[feature]
        return f"The price has {_updown(v)} {_pct(v)} over {period}"
    if feature == "rel52":
        return f"The price is {_pct(v)} {'above' if v >= 0 else 'below'} its 1-year average"
    if feature == "seasonal_ret":
        return f"At this time last year the price {_updown(v, 'rose', 'fell')} {_pct(v)} over the same period"
    if feature == "cat_ret_4w":
        return f"Other {cat} prices have {_updown(v)} {_pct(v)} over the last 4 weeks"
    if feature == "vol_8w":
        return f"Prices have been {'very unsteady' if v > 0.08 else 'fairly steady'} recently"
    if feature.startswith("usd_lkr_chg"):
        per = "4 weeks" if "4w" in feature else "3 months"
        return f"The rupee has {'weakened' if v >= 0 else 'strengthened'} {_pct(v)} against the US dollar over {per}"
    if feature == "usd_lkr":
        return f"The exchange rate is Rs. {v:.0f} per US dollar"
    if feature.startswith(("diesel_chg", "petrol92_chg")):
        fuel = "Diesel" if feature.startswith("diesel") else "Petrol"
        per = "4 weeks" if "4w" in feature else "3 months"
        return (f"{fuel} prices are unchanged over {per}" if abs(v) < 1e-9
                else f"{fuel} prices have {_updown(v)} {_pct(v)} over {per}")
    if feature in ("diesel_lkr", "petrol92_lkr"):
        return f"{'Diesel' if feature == 'diesel_lkr' else 'Petrol'} costs Rs. {v:.0f} per litre"
    if feature.startswith("fuel_revised"):
        return "Fuel prices were revised recently" if v else "Fuel prices have not changed recently"
    if feature.startswith("region_rain"):
        per = {"region_rain_1w": "last week", "region_rain_2w": "the last 2 weeks",
               "region_rain_4w": "the last 4 weeks"}[feature]
        return f"Rain in {region} over {per} was {v:.0f} mm"
    if feature == "region_heavy_rain_days_4w":
        return f"{region} had {v:.1f} heavy-rain days in the last 4 weeks"
    if feature == "region_temp_4w":
        return f"The average temperature in {region} was {v:.1f} °C"
    if feature.startswith("region_wind"):
        return f"Winds at the fishing ports reached about {v:.0f} km/h"
    if feature == "month":
        return f"Seasonal pattern for {calendar.month_name[int(v)]}"
    if feature == "avurudu_ahead":
        return ("Sinhala & Tamil New Year falls in the forecast period" if v
                else "No New Year demand in the forecast period")
    if feature == "christmas_ahead":
        return "Christmas season falls in the forecast period" if v else "No Christmas demand in the forecast period"
    if feature == "weeks_since_obs":
        return f"The last reported price is {int(v)} week(s) old"
    if feature == "log_base_price":
        return f"The current price is Rs. {np.exp(v):,.0f}"
    if feature == "monsoon":
        return f"It is the {str(v).replace('_', ' ')} monsoon period"
    if feature == "cultivation_season":
        return f"It is the {str(v).title()} cultivation season"
    if feature in ("product_code", "category"):
        return "This item's usual price pattern"
    return f"{label(feature)}: {v}"


def reasons(shap_row, feature_row, top=3):
    """Top-N plain-English reasons, sorted by |SHAP|. feature_row: dict-like of feature values."""
    order = np.argsort(-np.abs(shap_row))
    out = []
    for i in order[:top]:
        f = FEATURES[i]
        s = shap_row[i]
        effect = "pushing the forecast up" if s > 0 else "pulling the forecast down"
        out.append({"feature": f, "label": label(f), "shap": float(s),
                    "text": f"{describe(f, feature_row[f], feature_row)} — this is {effect} "
                            f"({'+' if s > 0 else '−'}{abs(np.expm1(s)) * 100:.1f}%)."})
    return out


# --------------------------------------------------------------------------
# Report figures
# --------------------------------------------------------------------------
def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    from catboost import CatBoostRegressor

    from features import build_features, load_panel, model_rows

    h = 4
    lgbm = joblib.load(config.MODELS_DIR / f"lgbm_h{h}_test.joblib")
    cat = CatBoostRegressor()
    cat.load_model(str(config.MODELS_DIR / f"catboost_h{h}_test.cbm"))
    ens = json.loads((config.MODELS_DIR / f"ensemble_h{h}.json").read_text())

    data = model_rows(build_features(load_panel(), h))
    test = data[data.year >= config.TEST_START_YEAR].reset_index(drop=True)
    values, base = ensemble_shap(lgbm, cat, ens, test)
    np.testing.assert_allclose(values.sum(1) + base,
                               ens["intercept"] + ens["w_lgbm"] * lgbm.predict(test[FEATURES]) +
                               ens["w_cat"] * cat.predict(_cat_X(test)), atol=1e-6)

    disp = test[FEATURES].copy()
    for c in CAT_FEATURES:
        disp[c] = disp[c].cat.codes
    names = [label(f) for f in FEATURES]
    fig_dir = config.FIGURES_DIR

    def expl(mask):
        return shap.Explanation(values=values[mask], base_values=base[mask],
                                data=disp.values[mask], feature_names=names)

    subsets = {"all": np.ones(len(test), bool),
               "upcountry": (test.category.astype(str) == "Up Country Vegetables").to_numpy()}
    for tag, mask in subsets.items():
        plt.figure()
        shap.plots.beeswarm(expl(mask), max_display=15, show=False)
        plt.title(f"SHAP summary, h=4 ({'all items' if tag == 'all' else 'up-country vegetables'})")
        plt.savefig(fig_dir / f"shap_beeswarm_{tag}_h4.png", dpi=150, bbox_inches="tight"); plt.close("all")
        plt.figure()
        shap.plots.bar(expl(mask), max_display=15, show=False)
        plt.title(f"Mean |SHAP|, h=4 ({'all items' if tag == 'all' else 'up-country vegetables'})")
        plt.savefig(fig_dir / f"shap_bar_{tag}_h4.png", dpi=150, bbox_inches="tight"); plt.close("all")

    # dependence plots
    deps = [
        ("region_rain_4w", test.category.astype(str) == "Up Country Vegetables", "Up-country vegetables"),
        ("usd_lkr_chg_13w", ~test.category.astype(str).isin(config.VOLATILE_CATEGORIES), "Stable / imported goods"),
        ("region_wind_4w", test.category.astype(str).str.startswith("Sea Fish"), "Sea fish"),
        ("rel52", np.ones(len(test), bool), "All items"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.2))
    for ax, (f, mask, title) in zip(axes, deps):
        mask = np.asarray(mask)
        j = FEATURES.index(f)
        ax.scatter(test.loc[mask, f], values[mask, j], s=6, alpha=0.4, color="#1d3557")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xlabel(label(f)); ax.set_ylabel("SHAP (log-return contribution)"); ax.set_title(title)
    fig.tight_layout()
    fig.savefig(fig_dir / "shap_dependence_h4.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # local waterfalls: latest hold-out week for 3 showcase items
    local = {}
    for code in config.SHOWCASE_ITEMS[:3]:
        idx = test.index[test.product_code == code]
        if len(idx) == 0:
            continue
        i = idx[-1]
        plt.figure()
        shap.plots.waterfall(shap.Explanation(values=values[i], base_values=base[i],
                                              data=disp.values[i], feature_names=names),
                             max_display=10, show=False)
        item = test.loc[i, "item_name"]
        plt.title(f"{item}, week {test.loc[i, 'week_label']}: 4-week forecast explanation")
        plt.savefig(fig_dir / f"shap_waterfall_{code.split('_')[0].lower()}_h4.png", dpi=150, bbox_inches="tight")
        plt.close("all")
        local[str(item)] = [r["text"] for r in reasons(values[i], test.loc[i])]

    imp = pd.Series(np.abs(values).mean(0), index=FEATURES).sort_values(ascending=False)
    (config.REPORTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    imp.rename("mean_abs_shap").to_csv(config.REPORTS_DIR / "tables" / "shap_importance_h4.csv")
    print("Top features (mean |SHAP|):"); print(imp.head(12).round(4).to_string())
    print("\nExample reasons:"); print(json.dumps(local, indent=2, ensure_ascii=False))


def _cat_X(df):
    from catboost import Pool
    Xc = df[FEATURES].copy()
    for c in CAT_FEATURES:
        Xc[c] = Xc[c].astype(str)
    return Pool(Xc, cat_features=CAT_FEATURES)


if __name__ == "__main__":
    main()
