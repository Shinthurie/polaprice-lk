"""Tune and fit the main models (LightGBM + CatBoost) for one horizon.

Steps
  1. Optuna (TPE, seed 42) tunes each model on rolling-origin CV over data <= 2024:
       train <= 2021 -> validate 2022, train <= 2022 -> validate 2023, train <= 2023 -> validate 2024
     Objective: mean validation MAE of log returns, with early stopping on each fold.
  2. Out-of-fold (OOF) predictions of the best configuration are saved: they are used to choose
     the ensemble weights / stacking meta-learner and the conformal intervals (src/ensemble.py).
  3. "Test" models are refit on all data <= 2024 and saved for the hold-out evaluation.

Usage:
    python src/train.py --horizon 4 [--lgbm-trials 60] [--cat-trials 20]
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor, Pool

import config
from features import CAT_FEATURES, build_features, feature_columns, load_panel, model_rows

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

FEATURES = feature_columns()
LGBM_MAX_ROUNDS = 3000
CAT_MAX_ITERS = 1000
EARLY_STOP = 100
THREADS = -1        # set with --threads


# --------------------------------------------------------------------------
# Model wrappers
# --------------------------------------------------------------------------
def lgbm_fit(train, params, n_estimators, valid=None):
    model = lgb.LGBMRegressor(objective="l1", n_estimators=n_estimators, random_state=config.SEED,
                              subsample_freq=1, verbose=-1, n_jobs=THREADS, **params)
    kw = {}
    if valid is not None:
        kw = dict(eval_X=valid[FEATURES], eval_y=valid["target"], eval_metric="l1",
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    model.fit(train[FEATURES], train["target"], **kw)
    return model


def cat_pool(df, with_label=True):
    X = df[FEATURES].copy()
    for c in CAT_FEATURES:
        X[c] = X[c].astype(str)
    return Pool(X, df["target"] if with_label else None, cat_features=CAT_FEATURES)


def cat_fit(train, params, iterations, valid=None):
    model = CatBoostRegressor(loss_function="MAE", iterations=iterations, random_seed=config.SEED,
                              verbose=0, thread_count=THREADS, allow_writing_files=False, **params)
    kw = {}
    if valid is not None:
        kw = dict(eval_set=cat_pool(valid), early_stopping_rounds=EARLY_STOP, use_best_model=True)
    model.fit(cat_pool(train), **kw)
    return model


def cat_predict(model, df):
    return model.predict(cat_pool(df, with_label=False))


# --------------------------------------------------------------------------
# Rolling-origin CV
# --------------------------------------------------------------------------
def folds(dev):
    for tr_end, va_year in config.CV_FOLDS:
        yield va_year, dev[dev.year <= tr_end], dev[dev.year == va_year]


def cv_lgbm(dev, params, return_oof=False):
    maes, iters, oof = [], [], []
    for va_year, tr, va in folds(dev):
        m = lgbm_fit(tr, params, LGBM_MAX_ROUNDS, valid=va)
        p = m.predict(va[FEATURES], num_iteration=m.best_iteration_)
        maes.append(np.mean(np.abs(p - va["target"])))
        iters.append(m.best_iteration_ or LGBM_MAX_ROUNDS)
        oof.append(pd.Series(p, index=va.index))
    out = (float(np.mean(maes)), [float(x) for x in maes], int(np.mean(iters)))
    return out + (pd.concat(oof),) if return_oof else out


def cv_cat(dev, params, return_oof=False):
    maes, iters, oof = [], [], []
    for va_year, tr, va in folds(dev):
        m = cat_fit(tr, params, CAT_MAX_ITERS, valid=va)
        p = cat_predict(m, va)
        maes.append(np.mean(np.abs(p - va["target"])))
        iters.append(m.get_best_iteration() + 1)
        oof.append(pd.Series(p, index=va.index))
    out = (float(np.mean(maes)), [float(x) for x in maes], int(np.mean(iters)))
    return out + (pd.concat(oof),) if return_oof else out


# --------------------------------------------------------------------------
# Optuna search spaces (CLAUDE.md section 4.5)
# --------------------------------------------------------------------------
def lgbm_space(trial):
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 7, 63),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 300),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 20.0),
    }


def cat_space(trial):
    return {
        "depth": trial.suggest_int("depth", 4, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
    }


def tune(name, dev, space, cv_fn, n_trials, horizon):
    def objective(trial):
        mean_mae, fold_maes, best_iter = cv_fn(dev, space(trial))
        trial.set_user_attr("fold_maes", fold_maes)
        trial.set_user_attr("best_iter", best_iter)
        print(f"  {name} h={horizon} trial {trial.number}: CV MAE {mean_mae:.5f}", flush=True)
        return mean_mae

    study = optuna.create_study(direction="minimize", study_name=f"{name}_h{horizon}",
                                sampler=optuna.samplers.TPESampler(seed=config.SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances
    for fn, tag in [(plot_optimization_history, "history"), (plot_param_importances, "importance")]:
        try:
            ax = fn(study)
            ax.figure.set_size_inches(8, 4.5)
            ax.set_title(f"{name} h={horizon}: {ax.get_title()}")
            ax.figure.savefig(config.FIGURES_DIR / f"optuna_{tag}_{name}_h{horizon}.png", dpi=130,
                              bbox_inches="tight")
            plt.close(ax.figure)
        except Exception as e:  # importance needs >1 completed trial
            print(f"  (skipped {tag} plot: {e})")
    best = study.best_trial
    return {"params": best.params, "cv_mae": best.value,
            "fold_maes": best.user_attrs["fold_maes"], "best_iter": best.user_attrs["best_iter"],
            "n_trials": n_trials}


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, choices=config.HORIZONS, default=4)
    ap.add_argument("--lgbm-trials", type=int, default=60)
    ap.add_argument("--cat-trials", type=int, default=20)
    ap.add_argument("--threads", type=int, default=-1)
    args = ap.parse_args()
    global THREADS
    THREADS = args.threads
    h = args.horizon
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    config.MODELS_DIR.mkdir(exist_ok=True)

    data = model_rows(build_features(load_panel(), h))
    dev = data[data.year < config.TEST_START_YEAR]
    print(f"[h={h}] dev rows: {len(dev):,}  (test rows: {(data.year >= config.TEST_START_YEAR).sum():,})")

    t0 = time.time()
    lgbm_best = tune("lgbm", dev, lgbm_space, cv_lgbm, args.lgbm_trials, h)
    print(f"[h={h}] LightGBM best CV MAE {lgbm_best['cv_mae']:.5f} in {time.time()-t0:.0f}s: {lgbm_best['params']}")
    t0 = time.time()
    cat_best = tune("catboost", dev, cat_space, cv_cat, args.cat_trials, h)
    print(f"[h={h}] CatBoost best CV MAE {cat_best['cv_mae']:.5f} in {time.time()-t0:.0f}s: {cat_best['params']}")

    # naive reference on the same folds (MAE of log returns when predicting 0)
    naive_cv = float(np.mean([np.mean(np.abs(va["target"])) for _, _, va in folds(dev)]))

    # OOF predictions of the best configurations (for ensemble weights + conformal intervals)
    *_, oof_l = cv_lgbm(dev, lgbm_best["params"], return_oof=True)
    *_, oof_c = cv_cat(dev, cat_best["params"], return_oof=True)
    oof = dev.loc[oof_l.index, ["product_code", "category", "week_index", "year", "target"]].copy()
    oof["lgbm"], oof["catboost"] = oof_l, oof_c.loc[oof_l.index]
    oof.to_parquet(config.MODELS_DIR / f"oof_h{h}.parquet")

    # Refit on all data <= 2024 with the CV-chosen number of rounds (+10% for the extra year of data)
    n_l = int(lgbm_best["best_iter"] * 1.1)
    n_c = int(cat_best["best_iter"] * 1.1)
    lgbm_test = lgbm_fit(dev, lgbm_best["params"], n_l)
    cat_test = cat_fit(dev, cat_best["params"], n_c)
    joblib.dump(lgbm_test, config.MODELS_DIR / f"lgbm_h{h}_test.joblib")
    cat_test.save_model(str(config.MODELS_DIR / f"catboost_h{h}_test.cbm"))

    out = {"horizon": h, "naive_cv_mae": naive_cv,
           "lightgbm": {**lgbm_best, "n_estimators_final": n_l},
           "catboost": {**cat_best, "iterations_final": n_c}}
    (config.MODELS_DIR / f"best_params_h{h}.json").write_text(json.dumps(out, indent=2))
    print(f"[h={h}] naive CV MAE {naive_cv:.5f}; saved models/best_params_h{h}.json, OOF and test models")


if __name__ == "__main__":
    main()
