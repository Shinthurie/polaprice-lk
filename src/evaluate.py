"""Evaluate all models against the baselines on the 2025-26 hold-out.

Requires: python src/train.py --horizon {1,4} and python src/ensemble.py --horizon {1,4}.

Outputs
  models/metrics.json                      - all metrics (used by the app's About page)
  reports/tables/comparison_h{h}.csv       - one comparison table per horizon
  reports/tables/by_category_h{h}.csv      - ensemble vs naive by category
  reports/tables/confusion_h{h}.csv        - direction confusion matrix (ensemble)
  reports/figures/eval_*.png               - showcase forecasts, error by category, interval calibration

Usage:  python src/evaluate.py
"""
from __future__ import annotations

import json

import joblib
import matplotlib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

import config
from baselines import baseline_predictions, direction_confusion, evaluate
from ensemble import combine, interval
from features import build_features, feature_columns, load_panel, model_rows
from train import cat_predict

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FEATURES = feature_columns()
TABLES = config.REPORTS_DIR / "tables"


def load_test_models(h):
    lgbm = joblib.load(config.MODELS_DIR / f"lgbm_h{h}_test.joblib")
    cat = CatBoostRegressor()
    cat.load_model(str(config.MODELS_DIR / f"catboost_h{h}_test.cbm"))
    ens = json.loads((config.MODELS_DIR / f"ensemble_h{h}.json").read_text())
    q = json.loads((config.MODELS_DIR / f"conformal_h{h}.json").read_text())
    return lgbm, cat, ens, q


def group_metrics(test, y_hat, by):
    rows = {}
    for key, idx in test.groupby(by, observed=True).groups.items():
        sub = test.loc[idx]
        pos = test.index.get_indexer(idx)
        rows[key] = evaluate(sub, y_hat[pos])
    return pd.DataFrame(rows).T


def run_horizon(panel, h):
    data = model_rows(build_features(panel, h))
    dev = data[data.year < config.TEST_START_YEAR]
    test = data[data.year >= config.TEST_START_YEAR].copy()
    lgbm, cat, ens, q = load_test_models(h)

    preds = baseline_predictions(dev, test)
    p_l = lgbm.predict(test[FEATURES])
    p_c = cat_predict(cat, test)
    preds["LightGBM (tuned)"] = p_l
    preds["CatBoost (tuned)"] = p_c
    preds["Ensemble: weighted average"] = combine(p_l, p_c, ens["weighted_average"])
    preds["Ensemble: stacking (Ridge)"] = combine(p_l, p_c, ens["stacking_ridge"])
    final_name = ("Ensemble: weighted average" if ens["method"] == "weighted_average"
                  else "Ensemble: stacking (Ridge)")
    y_ens = preds[final_name]

    comp = pd.DataFrame({k: evaluate(test, v) for k, v in preds.items()}).T
    comp["final"] = comp.index == final_name

    test["group"] = np.where(test["category"].astype(str).isin(config.VOLATILE_CATEGORIES), "volatile", "stable")
    by_group = {name: group_metrics(test, np.asarray(preds[name]), "group")
                for name in ["Naive (no change)", final_name]}
    by_cat = group_metrics(test, y_ens, test["category"].astype(str))
    by_cat = by_cat[["n", "MAE_LKR", "sMAPE_%", "MASE", "dir_accuracy"]].sort_values("MASE")

    # intervals
    lo, hi = interval(y_ens, test["category"].astype(str), q)
    inside = (test["target"].to_numpy() >= lo) & (test["target"].to_numpy() <= hi)
    test["inside"] = inside
    cov_cat = test.groupby(test["category"].astype(str)).inside.mean().sort_values()

    TABLES.mkdir(parents=True, exist_ok=True)
    comp.to_csv(TABLES / f"comparison_h{h}.csv")
    by_cat.to_csv(TABLES / f"by_category_h{h}.csv")
    direction_confusion(test, y_ens).to_csv(TABLES / f"confusion_h{h}.csv")
    pd.concat(by_group, names=["model", "group"]).to_csv(TABLES / f"by_group_h{h}.csv")

    # ---------------- plots ----------------
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["#2a9d8f" if m < 1 else "#e76f51" for m in by_cat["MASE"]]
    ax.barh(by_cat.index, by_cat["MASE"], color=colors)
    ax.axvline(1, color="black", lw=1, ls="--")
    ax.set_xlabel("MASE (< 1 = better than 'no change')")
    ax.set_title(f"Ensemble vs naive by category, h={h} weeks (hold-out 2025-26)")
    fig.savefig(config.FIGURES_DIR / f"eval_mase_by_category_h{h}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(cov_cat.index, cov_cat.values, color="#457b9d")
    ax.axvline(config.INTERVAL_COVERAGE, color="black", ls="--", lw=1, label="target 80%")
    ax.set_xlim(0, 1); ax.legend()
    ax.set_title(f"Empirical coverage of 80% intervals by category, h={h}")
    fig.savefig(config.FIGURES_DIR / f"eval_interval_coverage_h{h}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    if h == 4:
        fig, axes = plt.subplots(3, 2, figsize=(14, 11))
        full = build_features(panel, h)
        for ax, code in zip(axes.ravel(), config.SHOWCASE_ITEMS):
            hist = full[(full.product_code == code) & (full.year >= 2023)]
            t = test[test.product_code == code]
            if t.empty:
                continue
            pos = test.index.get_indexer(t.index)
            fc = t["base_price"].to_numpy() * np.exp(y_ens[pos])
            target_week = t["week_index"].to_numpy() + h
            ax.plot(hist["week_index"], hist["price_lkr"], color="black", lw=1.2, label="actual")
            ax.plot(target_week, fc, color="#e76f51", lw=1.2, label="4-week-ahead forecast")
            ax.fill_between(target_week, t["base_price"] * np.exp(lo[pos]), t["base_price"] * np.exp(hi[pos]),
                            color="#e76f51", alpha=0.2, label="80% interval")
            ax.axvline(test.week_index.min(), color="grey", ls=":", lw=1)
            ax.set_title(str(hist["item_name"].iloc[0]))
            ax.set_ylabel("Rs.")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Showcase items: 4-week-ahead forecasts on the 2025-26 hold-out (left of dotted line = training)")
        fig.tight_layout()
        fig.savefig(config.FIGURES_DIR / "eval_showcase_forecasts_h4.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    return {
        "comparison": comp.drop(columns="final").to_dict(orient="index"),
        "final_model": final_name,
        "by_group": {k: v.to_dict(orient="index") for k, v in by_group.items()},
        "interval_coverage": float(inside.mean()),
        "interval_coverage_by_category": cov_cat.to_dict(),
        "test_period": f"{test.week_label.min()} .. {test.week_label.max()} (week t)",
        "n_test": int(len(test)),
    }


def main():
    panel = load_panel()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for h in config.HORIZONS:
        out[f"h{h}"] = res = run_horizon(panel, h)
        comp = pd.DataFrame(res["comparison"]).T
        print(f"\n=== Hold-out 2025-26, horizon {h} week(s) ===")
        print(comp[["MAE_LKR", "RMSE_LKR", "sMAPE_%", "MASE", "dir_accuracy", "dir_macro_F1"]].round(4).to_string())
        print("by group:", {k: {g: round(v["MASE"], 3) for g, v in d.items()} for k, d in res["by_group"].items()})
        print(f"80% interval coverage: {res['interval_coverage']:.3f}")
    (config.MODELS_DIR / "metrics.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
