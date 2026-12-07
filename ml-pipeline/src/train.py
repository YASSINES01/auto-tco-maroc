"""5-Fold CV benchmark (Ridge, RandomForest, XGBoost, LightGBM) and champion training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import ARTIFACTS_DIR, CV_METRICS_PATH, REFERENCE_YEAR
from src.features import NUMERIC_FEATURES, TabularFeaturePreprocessor


@dataclass
class TrainingResult:
    """Container for CV benchmark, OOF predictions, and fitted champion model."""

    cv_summary: dict[str, Any]
    champion_name: str
    champion_type: str
    champion_model: Any
    preprocessor: TabularFeaturePreprocessor
    oof_y_true: np.ndarray
    oof_y_pred: np.ndarray


def _compute_regression_metrics(y_true_mad: np.ndarray, y_pred_mad: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true_mad, y_pred_mad)))
    mae = float(mean_absolute_error(y_true_mad, y_pred_mad))
    medae = float(median_absolute_error(y_true_mad, y_pred_mad))
    r2 = float(r2_score(y_true_mad, y_pred_mad))
    mape = float(np.mean(np.abs((y_true_mad - y_pred_mad) / np.maximum(y_true_mad, 1.0))) * 100.0)
    return {
        "rmse_mad": rmse,
        "mae_mad": mae,
        "medae_mad": medae,
        "r2": r2,
        "mape_pct": mape,
    }


def _aggregate_fold_metrics(fold_metrics: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = ["rmse_mad", "mae_mad", "medae_mad", "r2", "mape_pct"]
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics]
        summary[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }
    return summary


def _build_xgb_regressor(monotone_constraints: list[int]) -> XGBRegressor:
    return XGBRegressor(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.5,
        monotone_constraints=tuple(monotone_constraints),
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )


def _build_lgbm_regressor(monotone_constraints: list[int]) -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=220,
        max_depth=5,
        num_leaves=24,
        learning_rate=0.06,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_lambda=1.5,
        monotone_constraints=monotone_constraints,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def train_and_evaluate(
    df_clean: pd.DataFrame,
    cv_output_path: Path | str = CV_METRICS_PATH,
    reference_year: int = REFERENCE_YEAR,
) -> TrainingResult:
    """Run leak-free 5-fold CV across 4 models, select GBDT champion, refit on 100% data."""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_mad_all = df_clean["prix_mad"].to_numpy(dtype=np.float64)
    y_log_all = np.log1p(y_mad_all)

    model_names = ["Ridge", "RandomForest", "XGBoost", "LightGBM"]
    fold_results: dict[str, list[dict[str, float]]] = {name: [] for name in model_names}
    oof_preds_mad: dict[str, np.ndarray] = {
        name: np.zeros(len(df_clean), dtype=np.float64) for name in model_names
    }

    n_num = len(NUMERIC_FEATURES)

    for train_idx, val_idx in kf.split(df_clean):
        df_train = df_clean.iloc[train_idx].reset_index(drop=True)
        df_val = df_clean.iloc[val_idx].reset_index(drop=True)

        prep = TabularFeaturePreprocessor(reference_year=reference_year)
        X_train = prep.fit_transform(df_train)
        X_val = prep.transform(df_val)
        feature_names = prep.get_feature_names()
        monotone = prep.get_monotone_constraints()

        y_train_log = y_log_all[train_idx]
        y_val_mad = y_mad_all[val_idx]

        # 1. Ridge baseline (StandardScaler fit inside fold on numeric columns only)
        scaler = StandardScaler()
        X_train_ridge = X_train.copy()
        X_val_ridge = X_val.copy()
        X_train_ridge[:, :n_num] = scaler.fit_transform(X_train[:, :n_num])
        X_val_ridge[:, :n_num] = scaler.transform(X_val[:, :n_num])

        ridge = Ridge(alpha=5.0, random_state=42)
        ridge.fit(X_train_ridge, y_train_log)
        pred_ridge = np.expm1(ridge.predict(X_val_ridge))
        oof_preds_mad["Ridge"][val_idx] = pred_ridge
        fold_results["Ridge"].append(_compute_regression_metrics(y_val_mad, pred_ridge))

        # 2. RandomForest
        rf = RandomForestRegressor(
            n_estimators=180,
            max_depth=16,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train_log)
        pred_rf = np.expm1(rf.predict(X_val))
        oof_preds_mad["RandomForest"][val_idx] = pred_rf
        fold_results["RandomForest"].append(_compute_regression_metrics(y_val_mad, pred_rf))

        # 3. XGBoost
        xgb = _build_xgb_regressor(monotone)
        xgb.fit(X_train, y_train_log)
        pred_xgb = np.expm1(xgb.predict(X_val))
        oof_preds_mad["XGBoost"][val_idx] = pred_xgb
        fold_results["XGBoost"].append(_compute_regression_metrics(y_val_mad, pred_xgb))

        # 4. LightGBM (pass DataFrame with feature names to keep LightGBM happy)
        X_train_df = pd.DataFrame(X_train, columns=feature_names)
        X_val_df = pd.DataFrame(X_val, columns=feature_names)
        lgbm = _build_lgbm_regressor(monotone)
        lgbm.fit(X_train_df, y_train_log)
        pred_lgbm = np.expm1(lgbm.predict(X_val_df))
        oof_preds_mad["LightGBM"][val_idx] = pred_lgbm
        fold_results["LightGBM"].append(_compute_regression_metrics(y_val_mad, pred_lgbm))

    summary_models = {
        name: _aggregate_fold_metrics(fold_results[name]) for name in model_names
    }

    # Select best GBDT model (XGBoost or LightGBM) by lowest mean RMSE (MAD)
    gbdt_candidates = ["XGBoost", "LightGBM"]
    champion_name = min(
        gbdt_candidates,
        key=lambda m: summary_models[m]["rmse_mad"]["mean"],
    )
    champion_type = "xgboost" if champion_name == "XGBoost" else "lightgbm"

    # Refit preprocessor & champion on 100% of clean dataset
    full_prep = TabularFeaturePreprocessor(reference_year=reference_year)
    X_full = full_prep.fit_transform(df_clean)
    full_feature_names = full_prep.get_feature_names()
    full_monotone = full_prep.get_monotone_constraints()

    if champion_type == "xgboost":
        champion_model: Any = _build_xgb_regressor(full_monotone)
        champion_model.fit(X_full, y_log_all)
    else:
        champion_model = _build_lgbm_regressor(full_monotone)
        champion_model.fit(pd.DataFrame(X_full, columns=full_feature_names), y_log_all)

    cv_summary = {
        "n_splits": 5,
        "n_samples": int(len(df_clean)),
        "target_transform": "log1p",
        "champion_model": champion_name,
        "champion_type": champion_type,
        "models": summary_models,
    }

    out_path = Path(cv_output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(cv_summary, f, indent=2, ensure_ascii=False)

    return TrainingResult(
        cv_summary=cv_summary,
        champion_name=champion_name,
        champion_type=champion_type,
        champion_model=champion_model,
        preprocessor=full_prep,
        oof_y_true=y_mad_all,
        oof_y_pred=oof_preds_mad[champion_name],
    )
