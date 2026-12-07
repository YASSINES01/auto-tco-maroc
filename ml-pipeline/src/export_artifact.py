"""Export champion GBDT model, preprocessing spec, SHAP stats, and TCO rules to JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

from src.config import (
    MODEL_ARTIFACT_PATH,
    REFERENCE_CATALOG,
    get_tco_rules_morocco,
)
from src.explain import aggregate_shap_by_group
from src.features import TabularFeaturePreprocessor

PARITY_VEHICLES: list[dict[str, Any]] = [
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
    },
    {
        "marque": "Toyota",
        "modele": "RAV4",
        "annee": 2022,
        "kilometrage": 55_000,
        "carburant": "Hybride",
        "boite": "Automatique",
        "puissance_fiscale": 10,
        "ville": "Rabat",
        "premiere_main": 1,
    },
    {
        "marque": "Dacia",
        "modele": "Duster",
        "annee": 2020,
        "kilometrage": 115_000,
        "carburant": "Diesel",
        "boite": "Manuelle",
        "puissance_fiscale": 6,
        "ville": "Marrakech",
        "premiere_main": 0,
    },
    {
        "marque": "Dacia",
        "modele": "Logan",
        "annee": 2018,
        "kilometrage": 165_000,
        "carburant": "Essence",
        "boite": "Manuelle",
        "puissance_fiscale": 6,
        "ville": "Fès",
        "premiere_main": 0,
    },
    {
        "marque": "Hyundai",
        "modele": "Tucson",
        "annee": 2023,
        "kilometrage": 42_000,
        "carburant": "Hybride",
        "boite": "Automatique",
        "puissance_fiscale": 9,
        "ville": "Casablanca",
        "premiere_main": 1,
    },
    {
        "marque": "Audi",
        "modele": "Q5",
        "annee": 2019,
        "kilometrage": 130_000,
        "carburant": "Diesel",
        "boite": "Automatique",
        "puissance_fiscale": 11,
        "ville": "Rabat",
        "premiere_main": 0,
    },
    {
        "marque": "Peugeot",
        "modele": "208",
        "annee": 2022,
        "kilometrage": 48_000,
        "carburant": "Essence",
        "boite": "Automatique",
        "puissance_fiscale": 7,
        "ville": "Tanger",
        "premiere_main": 1,
    },
    {
        "marque": "Renault",
        "modele": "Clio",
        "annee": 2017,
        "kilometrage": 195_000,
        "carburant": "Diesel",
        "boite": "Manuelle",
        "puissance_fiscale": 6,
        "ville": "Agadir",
        "premiere_main": 0,
    },
    {
        "marque": "Mercedes",
        "modele": "Classe C",
        "annee": 2021,
        "kilometrage": 72_000,
        "carburant": "Diesel",
        "boite": "Automatique",
        "puissance_fiscale": 8,
        "ville": "Casablanca",
        "premiere_main": 1,
    },
    {
        "marque": "Seat",
        "modele": "Arona",
        "annee": 2024,
        "kilometrage": 24_000,
        "carburant": "Essence",
        "boite": "Manuelle",
        "puissance_fiscale": 7,
        "ville": "Marrakech",
        "premiere_main": 1,
    },
]


def _extract_xgboost_trees(model: Any) -> tuple[float, list[dict[str, Any]]]:
    raw_bytes = model.get_booster().save_raw(raw_format="json")
    raw = json.loads(raw_bytes.decode("utf-8"))

    base_score_str = str(raw["learner"]["learner_model_param"]["base_score"]).strip("[]")
    base_score = round(float(base_score_str), 6)

    trees_out: list[dict[str, Any]] = []
    for t in raw["learner"]["gradient_booster"]["model"]["trees"]:
        left_ch = [int(v) for v in t["left_children"]]
        right_ch = [int(v) for v in t["right_children"]]
        split_idx = [int(v) for v in t["split_indices"]]
        split_cond = [float(v) for v in t["split_conditions"]]
        hessian = [float(v) for v in t["sum_hessian"]]

        n_nodes = len(left_ch)
        feature = [-1] * n_nodes
        threshold = [0.0] * n_nodes
        value = [0.0] * n_nodes
        cover = [round(h, 4) for h in hessian]

        for i in range(n_nodes):
            if left_ch[i] == -1:
                value[i] = split_cond[i]
            else:
                feature[i] = split_idx[i]
                threshold[i] = round(split_cond[i], 6)

        # Populate internal node values bottom-up for TreeSHAP
        def _fill_internal_value(node_idx: int) -> float:
            l_idx = left_ch[node_idx]
            r_idx = right_ch[node_idx]
            if l_idx == -1:
                return value[node_idx]
            v_l = _fill_internal_value(l_idx)
            v_r = _fill_internal_value(r_idx)
            c_l = hessian[l_idx]
            c_r = hessian[r_idx]
            c_tot = c_l + c_r
            val = (c_l * v_l + c_r * v_r) / c_tot if c_tot > 0 else 0.5 * (v_l + v_r)
            value[node_idx] = val
            return val

        _fill_internal_value(0)
        value_rounded = [round(v, 6) for v in value]

        trees_out.append(
            {
                "feature": feature,
                "threshold": threshold,
                "left": left_ch,
                "right": right_ch,
                "value": value_rounded,
                "cover": cover,
            }
        )

    return base_score, trees_out


def _extract_lightgbm_trees(model: Any) -> tuple[float, list[dict[str, Any]]]:
    dump = model.booster_.dump_model()
    trees_out: list[dict[str, Any]] = []

    for tree_info in dump["tree_info"]:
        feature: list[int] = []
        threshold: list[float] = []
        left: list[int] = []
        right: list[int] = []
        value: list[float] = []
        cover: list[float] = []

        def _visit(node: dict[str, Any]) -> int:
            idx = len(feature)
            feature.append(-1)
            threshold.append(0.0)
            left.append(-1)
            right.append(-1)
            value.append(0.0)
            cover.append(0.0)

            if "left_child" not in node:
                value[idx] = float(node["leaf_value"])
                cover[idx] = float(node.get("leaf_count", 1.0))
                return idx

            feature[idx] = int(node["split_feature"])
            threshold[idx] = round(float(node["threshold"]), 6)
            l_idx = _visit(node["left_child"])
            r_idx = _visit(node["right_child"])
            left[idx] = l_idx
            right[idx] = r_idx

            c_l = cover[l_idx]
            c_r = cover[r_idx]
            c_tot = float(node.get("internal_count", c_l + c_r))
            cover[idx] = c_tot
            if c_l + c_r > 0:
                value[idx] = (c_l * value[l_idx] + c_r * value[r_idx]) / (c_l + c_r)
            else:
                value[idx] = float(node.get("internal_value", 0.0))
            return idx

        _visit(tree_info["tree_structure"])
        trees_out.append(
            {
                "feature": feature,
                "threshold": threshold,
                "left": left,
                "right": right,
                "value": [round(v, 6) for v in value],
                "cover": [round(c, 2) for c in cover],
            }
        )

    return 0.0, trees_out


def export_model_artifact(
    model: Any,
    model_type: str,
    preprocessor: TabularFeaturePreprocessor,
    cv_summary: dict[str, Any],
    global_shap_groups: list[dict[str, Any]],
    output_path: Path | str = MODEL_ARTIFACT_PATH,
) -> dict[str, Any]:
    """Export self-contained model_artifact.json for pure-Python & TypeScript execution."""
    if model_type == "xgboost":
        base_score, trees = _extract_xgboost_trees(model)
        split_operator = "<"
    elif model_type == "lightgbm":
        base_score, trees = _extract_lightgbm_trees(model)
        split_operator = "<="
    else:
        raise ValueError(f"Unsupported champion model_type: {model_type!r}")

    prep_spec = preprocessor.export_spec()
    feature_names = prep_spec["feature_names"]
    feature_groups = prep_spec["feature_groups"]

    # Compute exact native predictions and SHAP values for 10 parity samples
    df_parity = pd.DataFrame(PARITY_VEHICLES)
    X_parity = preprocessor.transform(df_parity)
    if model_type == "lightgbm":
        parity_input: Any = pd.DataFrame(X_parity, columns=feature_names)
    else:
        parity_input = X_parity

    native_preds_log = np.asarray(model.predict(parity_input), dtype=np.float64)
    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(parity_input), dtype=np.float64)
    expected_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    parity_samples: list[dict[str, Any]] = []
    for idx, raw_vehicle in enumerate(PARITY_VEHICLES):
        pred_log = float(native_preds_log[idx])
        pred_mad = float(np.expm1(pred_log))
        shap_groups = aggregate_shap_by_group(shap_values[idx], feature_names, feature_groups)
        parity_samples.append(
            {
                "input": raw_vehicle,
                "python_pred_log": round(pred_log, 6),
                "python_pred_mad": round(pred_mad, 2),
                "shap_expected_value": round(expected_value, 6),
                "shap_groups_log": shap_groups,
            }
        )

    artifact: dict[str, Any] = {
        "schema_version": "1.0",
        "model_type": model_type,
        "split_operator": split_operator,
        "target_transform": "log1p",
        "base_score": base_score,
        "preprocessing": prep_spec,
        "trees": trees,
        "cv_metrics": cv_summary,
        "global_shap_groups": global_shap_groups,
        "tco_rules_morocco": get_tco_rules_morocco(),
        "reference_catalog": REFERENCE_CATALOG,
        "parity_samples": parity_samples,
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(artifact, f, separators=(",", ":"), ensure_ascii=False)

    return artifact
