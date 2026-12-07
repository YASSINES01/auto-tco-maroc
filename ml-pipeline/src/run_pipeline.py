"""Single-command orchestrator for the AutoVal & TCO Maroc offline ML pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.config import (
    CV_METRICS_PATH,
    DEFAULT_CLEAN_DATA_PATH,
    DEFAULT_RAW_DATA_PATH,
    MODEL_ARTIFACT_PATH,
    REFERENCE_YEAR,
    REPORTS_DIR,
)
from src.data_prep import prepare_dataset
from src.evaluator import ArtifactEvaluator
from src.explain import generate_explanations_and_reports
from src.export_artifact import export_model_artifact
from src.generate_data import generate_calibrated_dataset
from src.train import train_and_evaluate


def run_full_pipeline(
    input_csv: Path | str | None = None,
    clean_csv: Path | str = DEFAULT_CLEAN_DATA_PATH,
    cv_metrics_path: Path | str = CV_METRICS_PATH,
    artifact_path: Path | str = MODEL_ARTIFACT_PATH,
    reports_dir: Path | str = REPORTS_DIR,
) -> dict[str, Any]:
    """Run data preparation, 5-fold CV, SHAP reports, and JSON artifact export."""
    raw_path = Path(input_csv) if input_csv else DEFAULT_RAW_DATA_PATH
    if input_csv is None and not raw_path.exists():
        print(f"[1/5] Generating calibrated Moroccan dataset -> {raw_path}")
        generate_calibrated_dataset(output_path=raw_path, n_rows=6_000, seed=42)
    else:
        print(f"[1/5] Using dataset -> {raw_path}")

    print("[2/5] Cleaning & validating dataset...")
    df_clean, prep_report = prepare_dataset(input_path=raw_path, output_path=clean_csv)
    print(
        f"      {prep_report['raw_rows']} raw rows -> {prep_report['clean_rows']} clean rows "
        f"({prep_report['dropped_rows']} dropped)"
    )

    print("[3/5] Running 5-Fold CV benchmark (Ridge, RandomForest, XGBoost, LightGBM)...")
    train_res = train_and_evaluate(
        df_clean=df_clean,
        cv_output_path=cv_metrics_path,
        reference_year=REFERENCE_YEAR,
    )
    print(f"      Champion GBDT selected: {train_res.champion_name}")

    print("[4/5] Computing TreeSHAP explanations & generating 4 PNG charts...")
    explain_summary = generate_explanations_and_reports(
        df_clean=df_clean,
        model=train_res.champion_model,
        model_type=train_res.champion_type,
        preprocessor=train_res.preprocessor,
        oof_y_true=train_res.oof_y_true,
        oof_y_pred=train_res.oof_y_pred,
        reports_dir=reports_dir,
        reference_year=REFERENCE_YEAR,
    )

    print(f"[5/5] Exporting self-contained artifact -> {artifact_path}")
    artifact = export_model_artifact(
        model=train_res.champion_model,
        model_type=train_res.champion_type,
        preprocessor=train_res.preprocessor,
        cv_summary=train_res.cv_summary,
        global_shap_groups=explain_summary["global_shap_groups"],
        output_path=artifact_path,
    )

    # Quick parity sanity check using pure-Python evaluator
    evaluator = ArtifactEvaluator(artifact_path)
    max_rel_err = 0.0
    for sample in artifact["parity_samples"]:
        pred_mad = evaluator.predict_mad(sample["input"])
        ref_mad = sample["python_pred_mad"]
        rel_err = abs(pred_mad - ref_mad) / max(ref_mad, 1.0)
        max_rel_err = max(max_rel_err, rel_err)

    size_kb = Path(artifact_path).stat().st_size / 1024.0
    print(f"      Artifact exported ({size_kb:.1f} KB), max parity rel err = {max_rel_err:.2e}")

    return {
        "prep_report": prep_report,
        "cv_summary": train_res.cv_summary,
        "explain_summary": explain_summary,
        "artifact_size_kb": round(size_kb, 2),
        "max_parity_rel_err": max_rel_err,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AutoVal & TCO Maroc offline ML pipeline.")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Optional path to external standardized CSV (e.g., mapped Kaggle dataset).",
    )
    args = parser.parse_args()
    run_full_pipeline(input_csv=args.input)


if __name__ == "__main__":
    main()
