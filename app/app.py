"""PolaPrice LK: weekly food price forecasts for Colombo markets (Streamlit app).

Run locally:  streamlit run app/app.py
The app does no training: it loads the saved models and small Parquet files.
"""
from __future__ import annotations

import calendar
import json
import traceback
from contextlib import contextmanager
import re
import sys
from datetime import date
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
from predict import apply_scenario, apply_today_price, explain, forecast, load_artifacts  # noqa: E402

st.set_page_config(page_title="PolaPrice LK · Food price forecasts", layout="wide",
                   initial_sidebar_state="collapsed")

# --------------------------------------------------------------------------
# Look and feel
# --------------------------------------------------------------------------
NAVY, SAND, INK, MUTED = "#14213D", "#F1EADB", "#3D4656", "#6B7385"
UP, DOWN, FLAT = "#B23A24", "#1F7A70", "#5B6474"
WARN = "#A86A12"
DIR_COLOR = {"Rise": UP, "Fall": DOWN, "Stable": FLAT}
DIR_FILL = {"Rise": "rgba(178,58,36,0.13)", "Fall": "rgba(31,122,112,0.13)", "Stable": "rgba(91,100,116,0.13)"}
DIR_WORDS = {"Rise": "likely to go up", "Fall": "likely to come down", "Stable": "likely to stay about the same"}
DIR_SHORT = {"Rise": "Likely to rise", "Fall": "Likely to fall", "Stable": "Stable"}

st.markdown(f"""
<style>
  #MainMenu, footer {{visibility: hidden;}}
  .block-container {{padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1180px;}}
  h1, h2, h3, h4 {{color: {NAVY}; letter-spacing: -0.01em;}}
  .brand {{display:flex; align-items:baseline; gap:14px; flex-wrap:wrap; margin-bottom:2px;}}
  .brand-name {{font-size:2.1rem; font-weight:800; color:{NAVY};}}
  .brand-tag {{font-size:1.05rem; color:{MUTED};}}
  .fresh {{display:inline-block; background:{SAND}; color:{INK}; border-radius:999px; padding:4px 12px;
           font-size:0.85rem; margin: 6px 0 14px 0;}}
  .answer {{background:#FFFFFF; border-radius:16px; padding:24px 26px; border-left:10px solid var(--c);
            box-shadow: 0 1px 3px rgba(20,33,61,.08); margin-bottom: 8px;}}
  .answer .item {{font-size:.9rem; color:{MUTED}; text-transform:uppercase; letter-spacing:.06em; font-weight:600;}}
  .answer .headline {{font-size:1.9rem; font-weight:800; color:{NAVY}; line-height:1.2; margin:6px 0 10px;}}
  .answer .headline span {{color: var(--c);}}
  .answer .detail {{font-size:1.1rem; color:{INK}; line-height:1.55;}}
  .answer .detail b {{color:{NAVY};}}
  .pill {{display:inline-block; border-radius:999px; padding:3px 12px; font-weight:700; font-size:.9rem;
          color:#FFFFFF; background: var(--c);}}
  .tiles {{display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:14px; margin-top:16px;}}
  .tile {{background:{SAND}; border-radius:12px; padding:14px 16px;}}
  .tile .k {{font-size:.8rem; color:{MUTED}; font-weight:600; text-transform:uppercase; letter-spacing:.05em;}}
  .tile .v {{font-size:1.45rem; font-weight:800; color:{NAVY};}}
  .reason {{background:#FFFFFF; border-radius:12px; padding:13px 18px; margin-bottom:10px;
            border-left:6px solid var(--c); box-shadow: 0 1px 2px rgba(20,33,61,.06);}}
  .reason .eff {{font-weight:700; color: var(--c); font-size:.92rem;}}
  .reason .txt {{font-size:1.03rem; color:{INK};}}
  .list-card {{background:#FFFFFF; border-radius:14px; padding:16px 20px; box-shadow: 0 1px 2px rgba(20,33,61,.06);}}
  .list-row {{display:flex; justify-content:space-between; gap:12px; padding:9px 0; border-bottom:1px solid #EEE7D8;}}
  .list-row:last-child {{border-bottom:none;}}
  .list-row .n {{color:{NAVY}; font-weight:600;}}
  .list-row .p {{color:{INK}; white-space:nowrap;}}
  .note {{color:{MUTED}; font-size:.92rem;}}
  @media (max-width: 640px) {{
    .answer .headline {{font-size:1.45rem;}}
    .tiles {{grid-template-columns: repeat(3, minmax(0,1fr)); gap:8px;}}
    .tile {{padding:10px 10px;}}
    .tile .k {{font-size:.66rem;}}
    .tile .v {{font-size:1.05rem;}}
    .pill {{font-size:.74rem; padding:2px 8px;}}
    .list-row {{flex-direction:column; gap:2px;}}
  }}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the forecasting models…")
def get_artifacts(h):
    return load_artifacts(h)


UNIT_WORDS = {"1kg": "per kg", "each": "each", "bunch": "per bunch", "400g": "per 400 g pack",
              "450g": "per 450 g loaf", "500g": "per 500 g", "750ml": "per 750 ml bottle",
              "425g": "per 425 g tin", "1kgpkt": "per 1 kg packet", "100nuts": "per 100 nuts",
              "100leaves": "per 100 leaves"}
NAME_FIXES = {"B.Onions Imported": "Big Onions (imported)", "Tomato No1.": "Tomato",
              "Average Coconuts": "Coconut – Average", "Large Coconuts": "Coconut – Large",
              "Medium Coconuts": "Coconut – Medium", "Small Coconuts": "Coconut – Small",
              "MaldiveFish U": "Maldive Fish", "Dried Chillies No1.": "Dried Chillies",
              "Anchor": "Milk Powder – Anchor", "Lactogen I": "Milk Powder – Lactogen I",
              "Lactogen II": "Milk Powder – Lactogen II", "Beet Root": "Beetroot", "KnolKhol": "Knol Khol"}
UNIT_RE = re.compile(r"\s*(1\s?kg\s?pkt|1\s?kg|\d+\s?g|\d+\s?ml|each|bunch|100\s?nuts|100\s?leaves)\s*$", re.I)


def clean_name(raw):
    n = UNIT_RE.sub("", str(raw)).strip()
    n = NAME_FIXES.get(n, n)
    return re.sub(r"\s+-\s+", " – ", n)


@st.cache_data(show_spinner=False)
def get_data():
    d = config.APP_DATA_DIR
    latest = pd.read_parquet(d / "latest_features.parquet")
    hist = pd.read_parquet(d / "history.parquet")
    outlook = pd.read_parquet(d / "outlook.parquet")
    meta = json.loads((d / "meta.json").read_text())
    metrics = {}
    for name in ("metrics.json", "metrics_long.json"):
        mpath = config.MODELS_DIR / name
        if mpath.exists():
            metrics.update(json.loads(mpath.read_text()))

    items = latest.drop_duplicates("product_code")[["product_code", "item_name", "category", "unit"]].copy()
    for c in ["product_code", "item_name", "category", "unit"]:
        items[c] = items[c].astype(str)
    items["name"] = items["item_name"].map(clean_name)
    items["unit_words"] = items["unit"].str.lower().map(UNIT_WORDS).fillna("")
    items["label"] = items["name"] + "  ·  " + items["category"]
    items = items.sort_values("name").reset_index(drop=True)
    lpath = d / "live_check.csv"
    live = pd.read_csv(lpath) if lpath.exists() else pd.DataFrame()
    return latest, hist, outlook, meta, metrics, items, live


latest, hist, outlook, meta, metrics, items, live = get_data()
ITEM_BY_CODE = items.set_index("product_code")


def week_parts(label):
    y, m, w = re.match(r"(\d{4})-(\d{2})-W(\d)", label).groups()
    return int(y), int(m), int(w)


def week_words(label):
    y, m, w = week_parts(label)
    return f"{['1st', '2nd', '3rd', '4th'][w - 1]} week of {calendar.month_name[m]} {y}"


def week_date(label):
    y, m, w = week_parts(label)
    return date(y, m, [1, 8, 15, 22][w - 1])


def rs(x):
    return f"Rs. {x:,.0f}" if x >= 100 else f"Rs. {x:,.2f}"


def pct(x):
    """Signed percentage with a real minus sign, e.g. +3.2% / −7.8%."""
    return f"{'+' if x >= 0 else '−'}{abs(x):.1f}%"


def dcs_week(d):
    """DCS week index (1 = 2017-01-W1) of a calendar date; DCS uses 4 weeks per month."""
    return (d.year - 2017) * 48 + (d.month - 1) * 4 + min((d.day - 1) // 7, 3) + 1


LATEST_WI = int(meta["latest_week_index"])
LATEST_WORDS = week_words(meta["latest_week_label"])
LATEST_MONTH = calendar.month_name[week_parts(meta["latest_week_label"])[1]]
APP_H = sorted(int(k) for k in meta["target_weeks"]
               if (config.MODELS_DIR / f"lgbm_h{k}.joblib").exists()
               and (config.MODELS_DIR / f"catboost_h{k}.cbm").exists())
TODAY = date.today()
TODAY_WI = dcs_week(TODAY)
# offer the weeks from this week onwards (all of them if the data is very old)
FUTURE_H = [h for h in APP_H if LATEST_WI + h >= TODAY_WI] or APP_H
THIS_WEEK_H = next((h for h in FUTURE_H if LATEST_WI + h == TODAY_WI), None)
STALE = TODAY_WI > LATEST_WI + max(APP_H)      # every forecast week is already in the past


@contextmanager
def friendly_errors(what):
    """Show a plain message instead of a traceback; the details go to the server log."""
    try:
        yield
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        st.error(f"Sorry, the {what} couldn't be shown right now. Please try another item or week, "
                 "or reload the page.")


def week_span(h):
    """(first day, last day, month, year) of the DCS week that horizon h ends in."""
    y, m, w = week_parts(meta["target_weeks"][str(h)])
    first = [1, 8, 15, 22][w - 1]
    last = [7, 14, 21, calendar.monthrange(y, m)[1]][w - 1]
    return first, last, m, y


def target_words(h, short=False):
    first, last, m, y = week_span(h)
    if short:
        return f"{first}–{last} {calendar.month_name[m][:3]}"
    return f"week of {first}–{last} {calendar.month_name[m]} {y}"


def target_option(h):
    first, last, m, y = week_span(h)
    lab = f"{first}–{last} {calendar.month_name[m][:3]}" + (f" {y}" if y != TODAY.year else "")
    return lab + (" (this week)" if h == THIS_WEEK_H else "")


def week_picker(key):
    default = THIS_WEEK_H if THIS_WEEK_H is not None else FUTURE_H[0]
    return st.selectbox("Forecast for the week of", options=FUTURE_H, index=FUTURE_H.index(default), key=key,
                        format_func=target_option,
                        help="DCS splits every month into four weeks; "
                             "the last one runs from the 22nd to the end of the month.")


def model_horizon_from_today(h):
    """When the user gives today's price, pick the model whose horizon best matches today -> target."""
    gap = max(1, LATEST_WI + h - TODAY_WI)
    return min(APP_H, key=lambda k: (abs(k - gap), k))


def row_for(code, h):
    return latest[(latest["product_code"].astype(str) == code) & (latest["horizon"] == h)]


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
st.markdown(f"""
<div class="brand"><span class="brand-name">PolaPrice LK</span>
<span class="brand-tag">Where food prices in Colombo markets are heading, and why</span></div>
<span class="fresh">Today: {TODAY.day} {calendar.month_name[TODAY.month]} {TODAY.year}</span>&nbsp;
<span class="fresh">Latest official prices: {LATEST_WORDS}</span>
<p class="note" style="margin-top:-8px">The Department of Census and Statistics publishes weekly prices with a delay,
so the model forecasts from the latest official week up to {max(APP_H)} weeks ahead. You can pick any week up to
{target_words(max(FUTURE_H)).replace('week of ', '')}.</p>
""", unsafe_allow_html=True)
if STALE:
    st.warning(f"These forecasts are out of date: the newest official prices are from the {LATEST_WORDS}, and every "
               "forecast week has already passed. They are shown for reference only until the data is updated.")


def item_controls(key_prefix):
    labels = items["label"].tolist()
    default = next((i for i, n in enumerate(items["name"]) if n == "Carrot"), 0)
    c1, c2 = st.columns([3, 2])
    with c1:
        label = st.selectbox("Food item", labels, index=default, key=f"{key_prefix}_item",
                             help="Start typing to search, for example 'tomato' or 'coconut'")
    with c2:
        h = week_picker(f"{key_prefix}_h")
    code = items.loc[items["label"] == label, "product_code"].iloc[0]
    return code, h


def answer_card(code, fc, h, note="", own_price=False):
    it = ITEM_BY_CODE.loc[code]
    c = DIR_COLOR[fc.direction]
    if own_price:
        base_words, now_label = "the price you entered for today", "Your price today"
    else:
        base_words, now_label = f"the latest official price, {LATEST_MONTH}", f"Official price, {LATEST_MONTH[:3]}"
    st.markdown(f"""
<div class="answer" style="--c:{c}">
  <div class="item">{escape(it["name"])} · {escape(it["unit_words"])}</div>
  <div class="headline">The price is <span>{DIR_WORDS[fc.direction]}</span></div>
  <div class="detail">Expected around <b>{rs(fc.forecast_price)}</b> in the {target_words(h)}
  ({pct(fc.change_pct)} from {rs(fc.base_price)}, {base_words}).<br>
  Most likely between <b>{rs(fc.low_price)}</b> and <b>{rs(fc.high_price)}</b>.{note}</div>
  <div class="tiles">
    <div class="tile"><div class="k">{now_label}</div><div class="v">{rs(fc.base_price)}</div></div>
    <div class="tile"><div class="k">Forecast, {target_words(h, short=True)}</div><div class="v">{rs(fc.forecast_price)}</div></div>
    <div class="tile"><div class="k">Outlook</div><div class="v"><span class="pill" style="--c:{c}">{DIR_SHORT[fc.direction]}</span></div></div>
  </div>
</div>""", unsafe_allow_html=True)


def reason_cards(why):
    for r in why:
        up = r["shap"] > 0
        p = np.expm1(r["shap"]) * 100
        eff = f"Pushes the price up ({pct(p)})" if up else f"Pulls the price down ({pct(p)})"
        txt = r["text"].split(" — ")[0]
        st.markdown(f"""<div class="reason" style="--c:{UP if up else DOWN}"><div class="eff">{eff}</div>
<div class="txt">{escape(txt)}</div></div>""", unsafe_allow_html=True)


def factor_chart(contrib, n=10):
    top = contrib.head(n).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top["effect_pct"], y=top["label"], orientation="h",
        marker_color=[UP if v > 0 else DOWN for v in top["effect_pct"]],
        text=[pct(v) for v in top["effect_pct"]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:+.2f}%<extra></extra>"))
    lim = max(1.0, top["effect_pct"].abs().max() * 1.35)
    fig.update_layout(height=70 + 34 * len(top), margin=dict(l=10, r=30, t=10, b=10),
                      xaxis=dict(title="effect on the forecast (%)", range=[-lim, lim], zeroline=True,
                                 zerolinecolor="#BFB8A8", gridcolor="#F4EFE4"),
                      plot_bgcolor="#FFFFFF", paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
                      font=dict(color=INK))
    return fig


def forecast_path(code):
    """Forecasts for every horizon from the latest official price, for the chart."""
    o = outlook[outlook["product_code"].astype(str) == code].sort_values("horizon")
    return pd.DataFrame({"h": o["horizon"].astype(int).to_numpy(),
                         "date": [pd.Timestamp(week_date(meta["target_weeks"][str(int(h))])) for h in o["horizon"]],
                         "price": o["forecast_price"].to_numpy(), "low": o["low_price"].to_numpy(),
                         "high": o["high_price"].to_numpy()})


def live_card(code):
    """General caution, plus recent Central Bank market prices for the items both sources cover."""
    extra = ""
    if not live.empty and code in set(live["product_code"]):
        r = live[live["product_code"] == code].iloc[0]
        markets = " and ".join(f"{m} {rs(r[f'week_{m}'])}" for m in ("Pettah", "Narahenpita")
                               if pd.notna(r.get(f"week_{m}")))
        hit = r["forecast_dir"] == r["actual_dir"]
        extra = (f"<div class=\"txt\" style=\"margin-top:6px\">Recent Central Bank market prices: {markets}, "
                 f"<b>{pct(r['actual_pct'])}</b> since the latest official prices, against <b>{pct(r['forecast_pct'])}</b> "
                 f"expected by the model. "
                 + ("The model has the direction right." if hit else
                    "Prices have moved differently from what the model expected.") + "</div>")
    st.markdown(f"""<div class="reason" style="--c:{WARN}; margin-top:12px">
<div class="eff" style="color:{WARN}">Please note</div>
<div class="txt">Food prices can jump suddenly after bad weather, poor harvests or supply problems, which past data
can't foresee. Use the forecast as a guide, check the price at your market, and enter it above to start the forecast
from it.</div>{extra}</div>""", unsafe_allow_html=True)


def history_chart(code, h, own=None):
    hi = hist[hist["product_code"].astype(str) == code].copy()
    hi = hi[hi["week_index"] > LATEST_WI - 2 * 48].dropna(subset=["price_lkr"]).sort_values("week_index")
    hi["date"] = pd.to_datetime(hi["week_start"])
    path = forecast_path(code)
    last = hi.iloc[-1]
    x0, y0 = last["date"], float(last["price_lkr"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hi["date"], y=hi["price_lkr"], mode="lines", name="Official price (DCS)",
                             line=dict(color=NAVY, width=2.2),
                             hovertemplate="%{x|%d %b %Y}: Rs. %{y:,.0f}<extra></extra>"))
    if not path.empty:
        xs = [x0] + path["date"].tolist()
        fig.add_trace(go.Scatter(x=xs + xs[::-1],
                                 y=[y0] + path["high"].tolist() + path["low"].tolist()[::-1] + [y0],
                                 fill="toself", fillcolor="rgba(178,58,36,0.10)", line=dict(width=0),
                                 name="Likely range", hoverinfo="skip"))
        sel = (path["h"] == h).tolist()
        fig.add_trace(go.Scatter(x=xs, y=[y0] + path["price"].tolist(), mode="lines+markers", name="Forecast",
                                 line=dict(color=UP, width=2.5, dash="dash"),
                                 marker=dict(size=[0] + [13 if s else 7 for s in sel], color=UP),
                                 hovertemplate="%{x|%b %Y}: Rs. %{y:,.0f}<extra></extra>"))
    if own is not None:
        today_ts, own_price, (t_ts, t_price) = own
        fig.add_trace(go.Scatter(x=[today_ts, t_ts], y=[own_price, t_price], mode="lines+markers",
                                 name="From your price", line=dict(color=DOWN, width=2.5, dash="dot"),
                                 marker=dict(size=[10, 12], color=DOWN),
                                 hovertemplate="%{x|%d %b %Y}: Rs. %{y:,.0f}<extra></extra>"))
    t = pd.Timestamp(TODAY)
    end = path["date"].max() if not path.empty else x0
    if hi["date"].min() <= t <= end:
        fig.add_vline(x=t, line=dict(color=MUTED, width=1, dash="dot"))
        fig.add_annotation(x=t, y=1, yref="paper", text="Today", showarrow=False, yanchor="bottom",
                           font=dict(size=12, color=MUTED))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="Rs.",
                      title=dict(text="Last two years and the forecast path", font=dict(size=14, color=NAVY)),
                      plot_bgcolor="#FFFFFF", paper_bgcolor="rgba(0,0,0,0)", font=dict(color=INK),
                      legend=dict(orientation="h", y=-0.15))
    fig.update_yaxes(gridcolor="#EEE7D8")
    fig.update_xaxes(gridcolor="#F4EFE4")
    return fig


tab_fc, tab_wi, tab_out, tab_about = st.tabs(["Price forecast", "What if", "Market outlook", "About"])

# ------------------------------- Forecast ----------------------------------
with tab_fc, friendly_errors("forecast"):
    code, h = item_controls("fc")
    it = ITEM_BY_CODE.loc[code]
    with st.expander("Know today's price at your market? Start from it"):
        today = st.number_input(f"Price you see today ({it['unit_words']}, Rs.)", min_value=0.0, value=None,
                                step=10.0, key="fc_today", placeholder="For example 450",
                                help="Leave empty to start from the latest official price.")
    own = bool(today) and today > 0
    h_model = model_horizon_from_today(h) if own else h
    row = row_for(code, h_model)
    if row.empty:
        st.info("There is no recent official price for this item, so it can't be forecast right now.")
    else:
        art = get_artifacts(h_model)
        X = row.copy()
        note = ""
        official = float(row["base_price"].iloc[0])
        if own and not (official / 3 <= today <= official * 3):
            st.warning(f"{rs(today)} is very different from the latest official price ({rs(official)} "
                       f"{it['unit_words']}). Please check the amount and the unit; the forecast below may not be "
                       "reliable for such a large difference.")
        if own:
            X = apply_today_price(X, today)
            note = (f"<br><span class='note'>Starting from your price today instead of the official "
                    f"{LATEST_MONTH} price of {rs(row['base_price'].iloc[0])} "
                    f"(uses the {h_model}-week model).</span>")
        weeks_old = int(row["weeks_since_obs"].iloc[0])
        if weeks_old > 0 and not own:
            note += (f"<br><span class='note'>No official price was reported in the latest week, so the last one "
                     f"({weeks_old} week{'s' if weeks_old > 1 else ''} earlier) is used.</span>")

        fc = forecast(art, X).iloc[0]
        answer_card(code, fc, h, note, own_price=own)
        live_card(code)

        st.markdown("#### Why the model expects this")
        contrib, why, _ = explain(art, X)
        left, right = st.columns([1, 1.15])
        with left:
            reason_cards(why)
        with right:
            own_line = None
            if own:
                own_line = (pd.Timestamp(TODAY), today,
                            (pd.Timestamp(week_date(meta["target_weeks"][str(h)])), fc.forecast_price))
            st.plotly_chart(history_chart(code, h, own_line), width="stretch", config={"displayModeBar": False})
        with st.expander("See all the factors behind this forecast"):
            st.plotly_chart(factor_chart(contrib), width="stretch", config={"displayModeBar": False})
            st.markdown("<p class='note'>Each bar shows how much one factor moves this forecast up (red) or down "
                        "(green). The effects are measured with SHAP, a standard method for explaining "
                        "model predictions.</p>", unsafe_allow_html=True)

# ------------------------------- What if -----------------------------------
with tab_wi, friendly_errors("scenario"):
    st.markdown("Change the conditions below to see how the forecast would respond. "
                "This is a scenario tool: it doesn't predict the weather, the rupee or fuel prices. "
                f"It starts from the latest official prices ({LATEST_WORDS}).")
    code_w, h_w = item_controls("wi")
    row_w = row_for(code_w, h_w)
    if row_w.empty:
        st.info("There is no recent official price for this item, so it can't be forecast right now.")
    else:
        art_w = get_artifacts(h_w)
        region_key = str(row_w["region"].iloc[0])
        region = config.REGION_NAMES.get(region_key, "the growing area")
        s1, s2, s3 = st.columns(3)
        rain = s1.slider(f"Rain in {region}", 50, 300, 100, 10, format="%d%%", key="wi_rain",
                         help="100% is the rain that actually fell over the last 4 weeks")
        fxc = s2.slider("Rupee against the US dollar", -10, 20, 0, 1, format="%+d%%", key="wi_fx",
                        help="A positive change means a weaker rupee (more rupees per dollar)")
        dsl = s3.slider("Diesel price", -20, 30, 0, 1, format="%+d%%", key="wi_diesel",
                        help="Change in the price of auto diesel, which affects transport costs")
        if region_key == "colombo":
            st.markdown("<p class='note'>This item doesn't depend on a particular growing area (it is mostly "
                        "imported or packaged), so rain has little effect.</p>", unsafe_allow_html=True)

        Xs = apply_scenario(row_w, rain / 100, fxc / 100, dsl / 100)
        base_fc = forecast(art_w, row_w).iloc[0]
        scen_fc = forecast(art_w, Xs).iloc[0]
        diff = scen_fc.forecast_price - base_fc.forecast_price
        it_w = ITEM_BY_CODE.loc[code_w]
        cA, cB = st.columns(2)
        for col, title, f in [(cA, "With actual conditions", base_fc), (cB, "With your changes", scen_fc)]:
            c = DIR_COLOR[f.direction]
            col.markdown(f"""<div class="answer" style="--c:{c}">
<div class="item">{escape(title)}</div>
<div class="headline">{rs(f.forecast_price)} <span style="font-size:1.05rem">{escape(it_w['unit_words'])}</span></div>
<div class="detail">{pct(f.change_pct)} in the {target_words(h_w)} &nbsp;<span class="pill" style="--c:{c}">{DIR_SHORT[f.direction]}</span></div>
</div>""", unsafe_allow_html=True)
        if abs(diff) >= 0.5:
            amount = f"Rs. {abs(diff):,.0f}" if base_fc.forecast_price >= 100 else rs(abs(diff))
            st.markdown(f"#### Your changes make the forecast {amount} {'higher' if diff > 0 else 'lower'} "
                        f"({pct(diff / base_fc.forecast_price * 100)})")
        else:
            st.markdown("#### Your changes don't move the forecast noticeably")
        st.markdown("<p class='note'>The main reasons in your scenario:</p>", unsafe_allow_html=True)
        reason_cards(explain(art_w, Xs)[1])

# ---------------------------- Market outlook --------------------------------
with tab_out, friendly_errors("market outlook"):
    h_o = week_picker("out_h")
    o = outlook[outlook["horizon"] == h_o].copy()
    o["product_code"] = o["product_code"].astype(str)
    o["category"] = o["category"].astype(str)
    o = o.merge(items[["product_code", "name", "unit_words"]], on="product_code", how="left")
    n_up, n_dn = int((o.direction == "Rise").sum()), int((o.direction == "Fall").sum())
    n_st = len(o) - n_up - n_dn
    st.markdown(f"""<div class="tiles" style="margin:4px 0 10px">
<div class="tile"><div class="k">Likely to rise</div><div class="v" style="color:{UP}">{n_up} items</div></div>
<div class="tile"><div class="k">Stable (within ±5%)</div><div class="v">{n_st} items</div></div>
<div class="tile"><div class="k">Likely to fall</div><div class="v" style="color:{DOWN}">{n_dn} items</div></div>
</div>
<p class="note">Expected prices in the {target_words(h_o)}, compared with the latest official prices ({LATEST_WORDS}).</p>""",
                unsafe_allow_html=True)

    def top_list(df, title, color):
        rows = "".join(
            f"<div class='list-row'><span class='n'>{escape(str(r.name))}</span>"
            f"<span class='p'>{rs(r.base_price)} → <b style='color:{color}'>{rs(r.forecast_price)}</b> "
            f"({pct(r.change_pct)})</span></div>" for r in df.itertuples())
        return f"<div class='list-card'><h4 style='margin:0 0 6px'>{title}</h4>{rows}</div>"

    c1, c2 = st.columns(2)
    c1.markdown(top_list(o.sort_values("change_pct", ascending=False).head(6), "Biggest expected rises", UP),
                unsafe_allow_html=True)
    c2.markdown(top_list(o.sort_values("change_pct").head(6), "Biggest expected falls", DOWN),
                unsafe_allow_html=True)

    st.markdown("#### All items")
    f1, f2 = st.columns([2, 1])
    cats = f1.multiselect("Category", sorted(o["category"].unique()), placeholder="All categories", key="out_cats")
    show = f2.segmented_control("Show", ["All", "Rising", "Stable", "Falling"], default="All",
                                key="out_show") or "All"
    if cats:
        o = o[o["category"].isin(cats)]
    if show == "Rising":
        o = o[o["direction"] == "Rise"]
    elif show == "Stable":
        o = o[o["direction"] == "Stable"]
    elif show == "Falling":
        o = o[o["direction"] == "Fall"]
    o["outlook"] = o["direction"].map(DIR_SHORT)
    table = o[["name", "unit_words", "category", "base_price", "forecast_price", "change_pct", "outlook",
               "low_price", "high_price"]].sort_values("change_pct", ascending=False)
    if table.empty:
        st.info("No items match these filters.")
    else:
        st.dataframe(table, hide_index=True, width="stretch", height=460, column_config={
            "name": "Item", "unit_words": "Unit", "category": "Category", "outlook": "Outlook",
            "base_price": st.column_config.NumberColumn(f"Official price, {LATEST_MONTH[:3]} (Rs.)", format="%.0f"),
            "forecast_price": st.column_config.NumberColumn("Forecast (Rs.)", format="%.0f"),
            "change_pct": st.column_config.NumberColumn("Change", format="%+.1f%%"),
            "low_price": st.column_config.NumberColumn("Likely low (Rs.)", format="%.0f"),
            "high_price": st.column_config.NumberColumn("Likely high (Rs.)", format="%.0f"),
        })

# -------------------------------- About ------------------------------------
with tab_about, friendly_errors("page"):
    a1, a2 = st.columns([1.3, 1])
    with a1:
        st.markdown(f"""
### What PolaPrice LK does
It forecasts the average retail price of **{meta['n_items']} food items in Colombo markets** from 1 to 16 weeks
ahead, and explains each forecast in plain language. Official prices are published with a delay, so the longer
forecasts are the ones that reach today and the weeks after it.

### How it works
1. **Data.** Official weekly prices since 2017 from the Department of Census and Statistics, joined with the USD/LKR
   exchange rate (Central Bank of Sri Lanka), fuel prices (Ceylon Petroleum Corporation) and weather in each item's
   growing or fishing area (Open-Meteo).
2. **Model.** Two gradient-boosted tree models (LightGBM and CatBoost) are combined. They were tuned and tested
   strictly in time order: trained on data up to 2024 and tested on 2025–26, which they had never seen.
3. **Explanation.** SHAP measures how much each factor (recent price moves, rain, fuel, the season) pushes a forecast
   up or down. The likely range is built to contain the real price about 8 times out of 10.

### How accurate is it?
On 2025–26, four-week forecasts were on average **10% closer to the real price** than simply assuming the price stays
the same, and **14% closer for vegetables, onions and fish**. Longer forecasts (8 to 16 weeks) were **15–19% closer**
(23–29% for vegetables, onions and fish). For packaged goods such as rice, sugar and milk powder, "no change" is
usually the best guess, and the model mostly agrees. For the longer forecasts the likely range was a little too narrow
in 2025–26: it contained the real price about 3 times out of 4.
""")
    with a2:
        st.markdown("### Good to know")
        st.markdown("""
- Prices are **Colombo District retail averages**, not prices at every market.
- Sudden shocks, like the 2022 crisis, can't be predicted from past data.
- Weather is model-based reanalysis data, not rain-gauge readings.
- These are **statistical estimates, not financial advice**.
""")
        st.markdown("### Links")
        links = [("Dataset on Kaggle", config.KAGGLE_DATASET_URL), ("Source code on GitHub", config.GITHUB_URL)]
        st.markdown("\n".join(f"- [{n}]({u})" for n, u in links if u))
        st.markdown("### Version")
        st.markdown(f"- Official prices up to the **{LATEST_WORDS}**\n"
                    f"- Models trained on weekly data from 2017 to the {LATEST_WORDS}\n"
                    f"- {len(APP_H)} forecast models (1 to {max(APP_H)} weeks ahead), {meta['n_items']} items")
        st.markdown("<p class='note'>Built by Shinthurie Markandakuganathan for CM3720 Machine Learning.</p>",
                    unsafe_allow_html=True)

    if not live.empty:
        n = len(live)
        hit = (live["forecast_dir"] == live["actual_dir"]).mean()
        naive_hit = (live["actual_dir"] == "Stable").mean()
        lc = np.log1p(live["actual_pct"] / 100)
        err = np.mean(np.abs(np.log1p(live["forecast_pct"] / 100) - lc)) / np.mean(np.abs(lc))
        d0 = date.fromisoformat(live["week_first"].iloc[0])
        st.markdown(f"""### Checked against this week's market prices
For {n} items, the Central Bank's daily price report gives real retail prices in Colombo (Pettah and Narahenpita)
for the week of {d0.day} {calendar.month_name[d0.month]} {d0.year}. Comparing the change since late September with
the model's forecast for this week: the model got the **direction right for {hit:.0%} of items** (assuming "no
change" would get {naive_hit:.0%}), and **{live['in_range'].mean():.0%}** of the real changes fell inside its likely
range. Its average error was {abs(err - 1):.0%} {'larger' if err > 1 else 'smaller'} than "no change", mainly because
of sudden jumps it couldn't foresee (carrot, cabbage, red onion, dried chilli, eggs). Falls in fish and fruit prices
and stable rice prices were forecast correctly.""")
        with st.expander("See the item-by-item check"):
            show = live.merge(items[["product_code", "name"]], on="product_code", how="left")
            st.dataframe(show[["name", "category", "actual_pct", "forecast_pct", "actual_dir", "forecast_dir",
                               "in_range"]].sort_values("category"), hide_index=True, width="stretch",
                         column_config={"name": "Item", "category": "Category",
                                        "actual_pct": st.column_config.NumberColumn("Real change", format="%+.1f%%"),
                                        "forecast_pct": st.column_config.NumberColumn("Forecast", format="%+.1f%%"),
                                        "actual_dir": "Real", "forecast_dir": "Forecast direction",
                                        "in_range": st.column_config.CheckboxColumn("Inside range")})

    if metrics:
        with st.expander("Detailed test results"):
            rows = []
            for hk, res in sorted(metrics.items(), key=lambda kv: int(kv[0][1:])):
                for model, m in res.get("comparison", {}).items():
                    n = int(hk[1:])
                    rows.append({"Horizon": f"{n} week{'s' if n > 1 else ''}", "Model": model,
                                 "MAE (Rs.)": m["MAE_LKR"], "MASE": m["MASE"],
                                 "Direction accuracy": m["dir_accuracy"]})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
                "MAE (Rs.)": st.column_config.NumberColumn(format="%.1f"),
                "MASE": st.column_config.NumberColumn(format="%.3f"),
                "Direction accuracy": st.column_config.NumberColumn(format="%.3f")})
            st.caption("MASE below 1 means better than the 'price stays the same' forecast. "
                       "Tested on January 2025 to September 2026, data the models never saw during training.")
