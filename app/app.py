"""PolaPrice LK: Sri Lanka food price forecaster (Streamlit app).

Run locally:  streamlit run app/app.py
The app does no training: it loads the saved models and small Parquet files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
from predict import apply_scenario, apply_today_price, explain, forecast, load_artifacts  # noqa: E402

st.set_page_config(page_title="PolaPrice LK: food price forecasts", page_icon="🥕", layout="wide")

COLORS = {"Rise": "#d62828", "Stable": "#6c757d", "Fall": "#2a9d8f"}
ARROWS = {"Rise": "▲", "Stable": "●", "Fall": "▼"}
UP, DOWN = "#d62828", "#2a9d8f"   # pushes price up / down


# --------------------------------------------------------------------------
# Cached loading
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models…")
def get_artifacts(h):
    return load_artifacts(h)


@st.cache_data(show_spinner=False)
def get_data():
    d = config.APP_DATA_DIR
    latest = pd.read_parquet(d / "latest_features.parquet")
    hist = pd.read_parquet(d / "history.parquet")
    outlook = pd.read_parquet(d / "outlook.parquet")
    meta = json.loads((d / "meta.json").read_text())
    metrics_path = config.MODELS_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    return latest, hist, outlook, meta, metrics


latest, hist, outlook, meta, metrics = get_data()


def rs(x):
    return f"Rs. {x:,.0f}" if x >= 100 else f"Rs. {x:,.2f}"


def badge(direction, change):
    return (f"<span style='background:{COLORS[direction]};color:white;padding:6px 14px;border-radius:16px;"
            f"font-weight:600;font-size:1.05rem'>{ARROWS[direction]} {direction} ({change:+.1f}%)</span>")


def item_picker(key):
    cats = sorted(latest["category"].astype(str).unique())
    c1, c2, c3 = st.columns([1.2, 1.6, 1])
    default_cat = cats.index("Up Country Vegetables") if "Up Country Vegetables" in cats else 0
    cat = c1.selectbox("Category", cats, index=default_cat, key=f"{key}_cat")
    items = (latest[latest["category"].astype(str) == cat]
             .drop_duplicates("product_code").sort_values("item_name"))
    names = items["item_name"].tolist()
    default_item = next((i for i, n in enumerate(names) if n.lower().startswith(("carrot", "tomato"))), 0)
    name = c2.selectbox("Item", names, index=default_item, key=f"{key}_item")
    h = c3.radio("Forecast for", config.HORIZONS, format_func=lambda x: "next week" if x == 1 else "4 weeks ahead",
                 index=1, key=f"{key}_h", horizontal=True)
    code = items.loc[items["item_name"] == name, "product_code"].iloc[0]
    row = latest[(latest["product_code"].astype(str) == code) & (latest["horizon"] == h)]
    return code, name, h, row


def shap_chart(contrib, n=8, title="What drives this forecast"):
    top = contrib.head(n).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top["effect_pct"], y=top["label"], orientation="h",
        marker_color=[UP if v > 0 else DOWN for v in top["effect_pct"]],
        text=[f"{v:+.1f}%" for v in top["effect_pct"]], textposition="outside",
        hovertemplate="%{y}: %{x:+.2f}%<extra></extra>"))
    lim = max(1.0, top["effect_pct"].abs().max() * 1.35)
    fig.update_layout(title=title, height=60 + 38 * len(top), margin=dict(l=10, r=10, t=40, b=10),
                      xaxis=dict(title="effect on forecast (%)", range=[-lim, lim], zeroline=True),
                      showlegend=False)
    return fig


def forecast_block(art, X, h):
    fc = forecast(art, X).iloc[0]
    target = meta["target_weeks"][str(h)]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Forecast price ({target})", rs(fc.forecast_price), f"{fc.change_pct:+.1f}%",
              delta_color="inverse")
    c2.metric("Likely range (80%)", f"{rs(fc.low_price)} – {rs(fc.high_price)}")
    c3.metric("Price now", rs(fc.base_price))
    st.markdown(badge(fc.direction, fc.change_pct), unsafe_allow_html=True)
    return fc


# --------------------------------------------------------------------------
st.title("🥕 PolaPrice LK")
st.caption(f"Sri Lanka food price forecasts for Colombo markets, explained. Latest DCS data: "
           f"**{meta['latest_week_label']}** · {meta['n_items']} items")

tab_fc, tab_wi, tab_out, tab_about = st.tabs(["🔮 Forecast", "🧪 What-if", "📊 Market outlook", "ℹ️ About"])

# ------------------------------- Forecast ----------------------------------
def render_forecast(code, name, h, row):
    art = get_artifacts(h)
    X = row.copy()

    with st.expander("Seen a different price at your market today? (optional)"):
        today = st.number_input("Price you see today (Rs.)", min_value=0.0, value=0.0, step=10.0,
                                help="Leave at 0 to use the latest official DCS price.")
    if today > 0:
        X = apply_today_price(X, today)
        st.info(f"Using your price of {rs(today)} instead of the DCS price of {rs(row['base_price'].iloc[0])}.")
    if int(row["weeks_since_obs"].iloc[0]) > 0:
        st.warning(f"No DCS price was reported for the latest week; using the last reported price "
                   f"({int(row['weeks_since_obs'].iloc[0])} week(s) old).")

    fc = forecast_block(art, X, h)

    # history chart
    hi = hist[hist["product_code"].astype(str) == code].sort_values("week_index")
    hi = hi[hi["week_index"] > meta["latest_week_index"] - 2 * 48]
    tw = meta["latest_week_index"] + h
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hi["week_label"], y=hi["price_lkr"], mode="lines", name="Actual (DCS)",
                             line=dict(color="#264653", width=2), connectgaps=False))
    fig.add_trace(go.Scatter(
        x=[hi["week_label"].iloc[-1], meta["target_weeks"][str(h)]], y=[fc.base_price, fc.forecast_price],
        mode="lines+markers", name="Forecast", line=dict(color=COLORS[fc.direction], dash="dash"),
        marker=dict(size=[6, 12])))
    fig.add_trace(go.Scatter(
        x=[meta["target_weeks"][str(h)]] * 2, y=[fc.low_price, fc.high_price], mode="lines",
        name="80% range", line=dict(color=COLORS[fc.direction], width=8), opacity=0.3))
    fig.update_layout(title=f"{name}: last 2 years and forecast", height=380, yaxis_title="Rs.",
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2),
                      xaxis=dict(nticks=12))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Why?")
    contrib, why, _ = explain(art, X)
    for r in why:
        st.markdown(f"- {r['text']}")
    st.plotly_chart(shap_chart(contrib), width="stretch")
    st.caption("Red bars push the forecast up and green bars pull it down (SHAP values of the LightGBM + CatBoost ensemble). "
               "The bars start from the model's average forecast.")


with tab_fc:
    code, name, h, row = item_picker("fc")
    if row.empty:
        st.warning("This item has no recent price, so it can't be forecast right now.")
    else:
        render_forecast(code, name, h, row)

# ------------------------------- What-if -----------------------------------
with tab_wi:
    st.info("**Scenario tool.** Change the conditions and see how the model's forecast responds. "
            "These are hypothetical inputs, not predictions of the weather, the rupee or fuel prices.")
    code_w, name_w, h_w, row_w = item_picker("wi")
    if not row_w.empty:
        art_w = get_artifacts(h_w)
        region = config.REGION_NAMES.get(str(row_w["region"].iloc[0]), "the growing area")
        s1, s2, s3 = st.columns(3)
        rain = s1.slider(f"Rain in {region} (% of actual)", 50, 300, 100, 10,
                         help="100% = the rain that actually fell in the last 4 weeks")
        fxc = s2.slider("Rupee vs US dollar (% change)", -10, 20, 0, 1,
                        help="Positive = rupee weaker (more rupees per dollar)")
        dsl = s3.slider("Diesel price (% change)", -20, 30, 0, 1)
        Xs = apply_scenario(row_w, rain / 100, fxc / 100, dsl / 100)
        base_fc = forecast(art_w, row_w).iloc[0]
        scen_fc = forecast(art_w, Xs).iloc[0]
        cA, cB = st.columns(2)
        with cA:
            st.markdown("#### Baseline (actual conditions)")
            st.metric("Forecast", rs(base_fc.forecast_price), f"{base_fc.change_pct:+.1f}%", delta_color="inverse")
            st.markdown(badge(base_fc.direction, base_fc.change_pct), unsafe_allow_html=True)
            st.plotly_chart(shap_chart(explain(art_w, row_w)[0], 6, "Baseline drivers"), width="stretch")
        with cB:
            st.markdown("#### Your scenario")
            st.metric("Forecast", rs(scen_fc.forecast_price),
                      f"{scen_fc.forecast_price - base_fc.forecast_price:+,.0f} Rs. vs baseline", delta_color="inverse")
            st.markdown(badge(scen_fc.direction, scen_fc.change_pct), unsafe_allow_html=True)
            st.plotly_chart(shap_chart(explain(art_w, Xs)[0], 6, "Scenario drivers"), width="stretch")
        if str(row_w["region"].iloc[0]) == "colombo" and rain != 100:
            st.caption("This item isn't tied to a growing region (mostly imported or packaged), so rain has little effect.")

# ---------------------------- Market outlook --------------------------------
with tab_out:
    h_o = st.radio("Horizon", config.HORIZONS, index=1, horizontal=True, key="out_h",
                   format_func=lambda x: "next week" if x == 1 else "4 weeks ahead")
    o = outlook[outlook["horizon"] == h_o].copy()
    st.caption(f"Forecasts for **{meta['target_weeks'][str(h_o)]}**, made from the latest DCS week "
               f"({meta['latest_week_label']}).")
    c1, c2 = st.columns(2)
    for col, title, asc in [(c1, "📈 Biggest expected rises", False), (c2, "📉 Biggest expected falls", True)]:
        top = o.sort_values("change_pct", ascending=asc).head(5)
        col.markdown(f"#### {title}")
        for _, r in top.iterrows():
            col.markdown(f"**{r.item_name}**: {rs(r.base_price)} → {rs(r.forecast_price)} "
                         f"<span style='color:{COLORS[r.direction]}'>({r.change_pct:+.1f}%)</span>",
                         unsafe_allow_html=True)
    cats = st.multiselect("Filter by category", sorted(o["category"].unique()))
    if cats:
        o = o[o["category"].isin(cats)]
    table = o[["item_name", "category", "base_price", "forecast_price", "change_pct", "direction",
               "low_price", "high_price"]].sort_values("change_pct", ascending=False)
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "item_name": "Item", "category": "Category",
            "base_price": st.column_config.NumberColumn("Price now (Rs.)", format="%.0f"),
            "forecast_price": st.column_config.NumberColumn("Forecast (Rs.)", format="%.0f"),
            "change_pct": st.column_config.NumberColumn("Change", format="%+.1f%%"),
            "direction": "Direction",
            "low_price": st.column_config.NumberColumn("80% low", format="%.0f"),
            "high_price": st.column_config.NumberColumn("80% high", format="%.0f"),
        })

# -------------------------------- About ------------------------------------
with tab_about:
    st.markdown(f"""
### About PolaPrice LK
PolaPrice LK forecasts the average retail price of **{meta['n_items']} food items in Colombo markets** one week and four
weeks ahead. It learns from official weekly prices since 2017 together with the drivers behind them: the USD/LKR exchange
rate, fuel prices, rain in each item's growing region, wind at the fishing ports and the festival calendar.

**Model:** an ensemble of two gradient-boosted tree models (**LightGBM + CatBoost**), tuned with Optuna on time-based
cross-validation. Each forecast is explained with **SHAP**. Likely ranges are 80% split-conformal intervals.

**Data freshness:** latest DCS data **{meta['latest_week_label']}** · models trained on {meta['trained_on']}.
""")
    if metrics:
        st.markdown("#### Test results (hold-out 2025–2026, never used for training or tuning)")
        rows = []
        for hk, res in metrics.items():
            for model, m in res["comparison"].items():
                rows.append({"Horizon": "1 week" if hk == "h1" else "4 weeks", "Model": model,
                             "MAE (Rs.)": m["MAE_LKR"], "MASE": m["MASE"], "Direction accuracy": m["dir_accuracy"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"MAE (Rs.)": st.column_config.NumberColumn(format="%.1f"),
                                    "MASE": st.column_config.NumberColumn(format="%.3f"),
                                    "Direction accuracy": st.column_config.NumberColumn(format="%.3f")})
        st.caption("MASE < 1 means the model beats the naive 'price stays the same' forecast.")
    links = [("Kaggle dataset", config.KAGGLE_DATASET_URL), ("GitHub repository", config.GITHUB_URL)]
    st.markdown("#### Sources and links")
    st.markdown("\n".join(f"- {n}: {u}" for n, u in links if u) + """
- Prices: Department of Census and Statistics Sri Lanka (weekly open-market retail prices, Colombo District)
- Exchange rates: Central Bank of Sri Lanka · Fuel prices: Ceylon Petroleum Corporation
- Weather: Open-Meteo.com (ERA5 reanalysis, CC BY 4.0)
""")
    st.markdown("""
#### Limitations
- Colombo District retail averages only, not national or wholesale prices.
- Sudden shocks (like the 2022 crisis) can't be predicted from past data.
- For stable packaged goods, "no change" is usually the best guess, and the model mostly agrees.
- Weather is reanalysis model data, not rain-gauge readings. DCS changed its surveyed markets in Feb 2023.

> ⚠️ **Disclaimer:** these are statistical estimates, not financial advice.

Built by Shinthurie Markandakuganathan for CM3720 Machine Learning.
""")
