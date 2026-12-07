"""Pure-Python model & preprocessor inference using only artifacts/model_artifact.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import MODEL_ARTIFACT_PATH


def encode_vehicle(vehicle: dict[str, Any], preprocessing: dict[str, Any]) -> list[float]:
    """Encode a raw vehicle dictionary into the exact numeric feature vector."""
    ref_year = float(preprocessing["reference_year"])
    annee = float(vehicle["annee"])
    kilometrage = float(vehicle["kilometrage"])
    age = max(ref_year - annee, 0.0)
    age_denom = max(age, 1.0)

    numeric_map = {
        "annee": annee,
        "age_vehicule": age,
        "kilometrage": kilometrage,
        "km_par_an": kilometrage / age_denom,
        "puissance_fiscale": float(vehicle["puissance_fiscale"]),
        "premiere_main": float(vehicle["premiere_main"]),
    }

    vec: list[float] = [numeric_map[name] for name in preprocessing["numeric_features"]]

    for cat_spec in preprocessing["categorical_features"]:
        col = cat_spec["column"]
        raw_val = str(vehicle.get(col, "")).strip()
        categories: list[str] = cat_spec["categories"]
        has_infrequent = bool(cat_spec.get("has_infrequent_bucket", False))

        matched = False
        for cat in categories:
            if raw_val == cat:
                vec.append(1.0)
                matched = True
            else:
                vec.append(0.0)

        if has_infrequent:
            vec.append(0.0 if matched else 1.0)

    return vec


def _eval_tree(tree: dict[str, Any], features: list[float], split_operator: str) -> float:
    feature_idx = tree["feature"]
    threshold = tree["threshold"]
    left = tree["left"]
    right = tree["right"]
    value = tree["value"]

    node = 0
    while True:
        f_idx = feature_idx[node]
        if f_idx < 0:
            return float(value[node])
        x_val = features[f_idx]
        thr = threshold[node]
        go_left = (x_val < thr) if split_operator == "<" else (x_val <= thr)
        node = left[node] if go_left else right[node]


def predict_log_from_artifact(vehicle: dict[str, Any], artifact: dict[str, Any]) -> float:
    """Predict log1p(prix_mad) using only the loaded JSON artifact."""
    features = encode_vehicle(vehicle, artifact["preprocessing"])
    split_op = artifact.get("split_operator", "<" if artifact["model_type"] == "xgboost" else "<=")
    total = float(artifact["base_score"])
    for tree in artifact["trees"]:
        total += _eval_tree(tree, features, split_op)
    return total


def predict_mad_from_artifact(vehicle: dict[str, Any], artifact: dict[str, Any]) -> float:
    """Predict price in MAD using only the loaded JSON artifact (pure stdlib math)."""
    import math

    pred_log = predict_log_from_artifact(vehicle, artifact)
    return float(math.expm1(pred_log))


class ArtifactEvaluator:
    """Lightweight pure-Python inference wrapper over model_artifact.json."""

    def __init__(self, artifact_path: Path | str = MODEL_ARTIFACT_PATH) -> None:
        path = Path(artifact_path)
        with path.open("r", encoding="utf-8") as f:
            self.artifact: dict[str, Any] = json.load(f)

    def predict_log(self, vehicle: dict[str, Any]) -> float:
        return predict_log_from_artifact(vehicle, self.artifact)

    def predict_mad(self, vehicle: dict[str, Any]) -> float:
        return predict_mad_from_artifact(vehicle, self.artifact)
