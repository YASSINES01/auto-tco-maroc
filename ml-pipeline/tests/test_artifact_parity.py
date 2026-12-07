"""Tests for pure-JSON evaluator parity and SHAP group additivity."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import MODEL_ARTIFACT_PATH
from src.evaluator import ArtifactEvaluator


def test_pure_json_evaluator_matches_native_model() -> None:
    evaluator = ArtifactEvaluator(MODEL_ARTIFACT_PATH)
    samples = evaluator.artifact["parity_samples"]
    assert len(samples) == 10

    for idx, sample in enumerate(samples):
        pred_mad = evaluator.predict_mad(sample["input"])
        ref_mad = float(sample["python_pred_mad"])
        rel_err = abs(pred_mad - ref_mad) / max(ref_mad, 1.0)
        abs_err = abs(pred_mad - ref_mad)

        assert rel_err < 1e-4, f"Sample {idx} relative error too high: {rel_err:.6e}"
        assert abs_err < 5.0, f"Sample {idx} MAD gap >= 5 MAD: {abs_err:.4f} MAD"


def test_shap_group_additivity() -> None:
    evaluator = ArtifactEvaluator(MODEL_ARTIFACT_PATH)
    samples = evaluator.artifact["parity_samples"]

    for idx, sample in enumerate(samples):
        expected_val = float(sample["shap_expected_value"])
        shap_sum = sum(float(v) for v in sample["shap_groups_log"].values())
        pred_log = float(sample["python_pred_log"])
        diff = abs((expected_val + shap_sum) - pred_log)
        assert diff < 1e-4, f"Sample {idx} SHAP additivity error: {diff:.6e}"
