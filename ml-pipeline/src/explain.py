"""SHAP explainability (TreeExplainer) and executive report charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import REFERENCE_YEAR, REPORTS_DIR
from src.features import TabularFeaturePreprocessor

# Executive clean chart palette
PRIMARY_COLOR = "#1E3A5F"
ACCENT_COLOR = "#0D9488"
SECONDARY_COLOR = "#D97706"
POSITIVE_COLOR = "#059669"
NEGATIVE_COLOR = "#DC2626"
GRID_COLOR = "#E5E7EB"


def _configure_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def _predict_log(model: Any, model_type: str, X: np.ndarray, feature_names: list[str]) -> np.ndarray:
    if model_type == "lightgbm":
        return np.asarray(model.predict(pd.DataFrame(X, columns=feature_names)), dtype=np.float64)
    return np.asarray(model.predict(X), dtype=np.float64)


def aggregate_shap_by_group(
    shap_row: np.ndarray,
    feature_names: list[str],
    feature_groups: dict[str, str],
) -> dict[str, float]:
    """Sum SHAP log-space contributions per business feature group."""
    grouped: dict[str, float] = {}
    for idx, fname in enumerate(feature_names):
        group = feature_groups[fname]
        grouped[group] = grouped.get(group, 0.0) + float(shap_row[idx])
    return {k: round(v, 6) for k, v in grouped.items()}


def compute_depreciation_simulations(
    model: Any,
    model_type: str,
    preprocessor: TabularFeaturePreprocessor,
    reference_year: int = REFERENCE_YEAR,
) -> dict[str, list[dict[str, Any]]]:
    """Simulate 5-year depreciation curves at 20,000 km/yr for 3 flagship Moroccan models."""
    scenarios = [
        {
            "label": "VW Tiguan 2.0 TDI (8 CV)",
            "marque": "Volkswagen",
            "modele": "Tiguan",
            "carburant": "Diesel",
            "boite": "Automatique",
            "puissance_fiscale": 8,
            "ville": "Casablanca",
            "premiere_main": 1,
        },
        {
            "label": "Toyota RAV4 Hybride (10 CV)",
            "marque": "Toyota",
            "modele": "RAV4",
            "carburant": "Hybride",
            "boite": "Automatique",
            "puissance_fiscale": 10,
            "ville": "Casablanca",
            "premiere_main": 1,
        },
        {
            "label": "Dacia Duster Diesel (6 CV)",
            "marque": "Dacia",
            "modele": "Duster",
            "carburant": "Diesel",
            "boite": "Manuelle",
            "puissance_fiscale": 6,
            "ville": "Casablanca",
            "premiere_main": 1,
        },
    ]

    feature_names = preprocessor.get_feature_names()
    simulations: dict[str, list[dict[str, Any]]] = {}

    for scenario in scenarios:
        rows = []
        for age in range(0, 6):
            km = 1_500 if age == 0 else age * 20_000
            rows.append(
                {
                    "marque": scenario["marque"],
                    "modele": scenario["modele"],
                    "annee": reference_year - age,
                    "kilometrage": km,
                    "carburant": scenario["carburant"],
                    "boite": scenario["boite"],
                    "puissance_fiscale": scenario["puissance_fiscale"],
                    "ville": scenario["ville"],
                    "premiere_main": scenario["premiere_main"],
                }
            )
        df_scen = pd.DataFrame(rows)
        X_scen = preprocessor.transform(df_scen)
        preds_mad = np.expm1(_predict_log(model, model_type, X_scen, feature_names))

        base_price = float(preds_mad[0])
        curve = []
        for age, pred_mad in enumerate(preds_mad):
            price = float(pred_mad)
            retention_pct = (price / base_price) * 100.0 if base_price > 0 else 100.0
            curve.append(
                {
                    "age_years": age,
                    "kilometrage": rows[age]["kilometrage"],
                    "predicted_mad": round(price, 0),
                    "retention_pct": round(retention_pct, 1),
                }
            )
        simulations[scenario["label"]] = curve

    return simulations


def generate_explanations_and_reports(
    df_clean: pd.DataFrame,
    model: Any,
    model_type: str,
    preprocessor: TabularFeaturePreprocessor,
    oof_y_true: np.ndarray,
    oof_y_pred: np.ndarray,
    reports_dir: Path | str = REPORTS_DIR,
    reference_year: int = REFERENCE_YEAR,
) -> dict[str, Any]:
    """Compute global/local SHAP summaries and save 4 executive PNG charts."""
    _configure_matplotlib_style()
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_names = preprocessor.get_feature_names()
    feature_groups = preprocessor.export_spec()["feature_groups"]

    # Sample up to 1,000 rows deterministically for fast, representative global SHAP
    n_sample = min(1_000, len(df_clean))
    df_sample = df_clean.sample(n=n_sample, random_state=42).reset_index(drop=True)
    X_sample = preprocessor.transform(df_sample)

    explainer = shap.TreeExplainer(model)
    shap_input = pd.DataFrame(X_sample, columns=feature_names) if model_type == "lightgbm" else X_sample
    shap_values = np.asarray(explainer.shap_values(shap_input), dtype=np.float64)
    expected_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    # Aggregate global SHAP importance by business group
    unique_groups = list(dict.fromkeys(feature_groups.values()))
    group_indices: dict[str, list[int]] = {g: [] for g in unique_groups}
    for idx, fname in enumerate(feature_names):
        group_indices[feature_groups[fname]].append(idx)

    group_mean_abs: dict[str, float] = {}
    for g, idxs in group_indices.items():
        group_shap_sum = shap_values[:, idxs].sum(axis=1)
        group_mean_abs[g] = float(np.mean(np.abs(group_shap_sum)))

    total_abs = sum(group_mean_abs.values()) or 1.0
    global_shap_groups = sorted(
        [
            {
                "group": g,
                "mean_abs_shap_log": round(val, 6),
                "importance_pct": round((val / total_abs) * 100.0, 2),
            }
            for g, val in group_mean_abs.items()
        ],
        key=lambda item: item["importance_pct"],
        reverse=True,
    )

    # 1. Chart: Global SHAP Importance
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=150)
    ordered = list(reversed(global_shap_groups))
    labels = [item["group"] for item in ordered]
    values = [item["importance_pct"] for item in ordered]
    bars = ax.barh(labels, values, color=PRIMARY_COLOR, height=0.62)
    ax.set_xlabel("Part d'importance SHAP globale (%)")
    ax.set_title("Facteurs déterminants du prix — Importance SHAP agrégée")
    ax.set_xlim(0, max(values) * 1.18)
    for bar, val in zip(bars, values):
        ax.text(
            val + max(values) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f} %",
            va="center",
            fontsize=8.5,
            color="#1E293B",
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "shap_global_importance.png", dpi=150)
    plt.close(fig)

    # 2. Chart: Local SHAP Example (VW Tiguan 2021 Diesel 8 CV 85,000 km)
    local_vehicle = pd.DataFrame(
        [
            {
                "marque": "Volkswagen",
                "modele": "Tiguan",
                "annee": 2021,
                "kilometrage": 85_000,
                "carburant": "Diesel",
                "boite": "Automatique",
                "puissance_fiscale": 8,
                "ville": "Casablanca",
                "premiere_main": 1,
            }
        ]
    )
    X_local = preprocessor.transform(local_vehicle)
    local_input = pd.DataFrame(X_local, columns=feature_names) if model_type == "lightgbm" else X_local
    local_shap_row = np.asarray(explainer.shap_values(local_input), dtype=np.float64)[0]
    local_pred_log = float(_predict_log(model, model_type, X_local, feature_names)[0])
    local_pred_mad = float(np.expm1(local_pred_log))
    base_mad = float(np.expm1(expected_value))
    local_groups = aggregate_shap_by_group(local_shap_row, feature_names, feature_groups)

    # Express approximate MAD impact proportionally around the log prediction
    total_delta_log = local_pred_log - expected_value
    total_delta_mad = local_pred_mad - base_mad
    scale_mad = (total_delta_mad / total_delta_log) if abs(total_delta_log) > 1e-9 else local_pred_mad

    sorted_local = sorted(local_groups.items(), key=lambda kv: abs(kv[1]))
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=150)
    loc_labels = [k for k, _ in sorted_local]
    loc_mad_impacts = [v * scale_mad for _, v in sorted_local]
    colors = [POSITIVE_COLOR if v >= 0 else NEGATIVE_COLOR for v in loc_mad_impacts]
    bars = ax.barh(loc_labels, loc_mad_impacts, color=colors, height=0.62)
    ax.axvline(0.0, color="#64748B", linewidth=1.0)
    max_abs = max(abs(v) for v in loc_mad_impacts) or 10_000.0
    ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)
    ax.set_xlabel("Contribution marginale estimée (MAD)")
    ax.set_title(
        f"Explication locale : VW Tiguan 2021 Diesel 8 CV (85 000 km)\n"
        f"Base marché : {base_mad:,.0f} MAD  →  Estimation : {local_pred_mad:,.0f} MAD"
    )
    for bar, val in zip(bars, loc_mad_impacts):
        offset = max_abs * 0.025 if val >= 0 else -max_abs * 0.025
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+,.0f} MAD",
            va="center",
            ha=ha,
            fontsize=8.5,
            color="#1E293B",
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "shap_local_example.png", dpi=150)
    plt.close(fig)

    # 3. Chart: Actual vs Predicted (OOF)
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=150)
    y_true_k = oof_y_true / 1000.0
    y_pred_k = oof_y_pred / 1000.0
    ax.scatter(y_true_k, y_pred_k, s=10, alpha=0.35, color=PRIMARY_COLOR, edgecolors="none")
    max_val = float(max(np.max(y_true_k), np.max(y_pred_k)) * 1.03)
    min_val = float(min(np.min(y_true_k), np.min(y_pred_k)) * 0.95)
    ax.plot([min_val, max_val], [min_val, max_val], color=NEGATIVE_COLOR, linestyle="--", linewidth=1.4, label="Idéal (y = x)")
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    ax.set_xlabel("Prix réel observé (k MAD)")
    ax.set_ylabel("Prix prédit Out-of-Fold (k MAD)")
    ax.set_title("Validation Out-of-Fold : Réel vs Prédit (MAD)")
    ax.legend(loc="upper left", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 4. Chart: 5-Year Depreciation Curves
    depreciation_sims = compute_depreciation_simulations(
        model=model,
        model_type=model_type,
        preprocessor=preprocessor,
        reference_year=reference_year,
    )
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
    palette = [PRIMARY_COLOR, ACCENT_COLOR, SECONDARY_COLOR]
    markers = ["o", "s", "^"]
    for idx, (label, curve) in enumerate(depreciation_sims.items()):
        ages = [pt["age_years"] for pt in curve]
        prices_k = [pt["predicted_mad"] / 1000.0 for pt in curve]
        ax.plot(
            ages,
            prices_k,
            marker=markers[idx % len(markers)],
            linewidth=2.2,
            color=palette[idx % len(palette)],
            label=label,
        )
    ax.set_xticks(range(0, 6))
    ax.set_xlabel("Âge du véhicule (années, à 20 000 km/an)")
    ax.set_ylabel("Valeur résiduelle estimée (k MAD)")
    ax.set_title("Courbes de décote simulées sur 5 ans (marché marocain)")
    ax.legend(loc="upper right", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "depreciation_curves.png", dpi=150)
    plt.close(fig)

    return {
        "shap_expected_value": round(expected_value, 6),
        "global_shap_groups": global_shap_groups,
        "local_example": {
            "vehicle": local_vehicle.iloc[0].to_dict(),
            "predicted_mad": round(local_pred_mad, 2),
            "predicted_log": round(local_pred_log, 6),
            "shap_groups_log": local_groups,
        },
        "depreciation_simulations": depreciation_sims,
    }
