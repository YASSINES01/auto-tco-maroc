"""Tests for CV quality thresholds, strict monotonicity, and JSON artifact size."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CV_METRICS_PATH, MODEL_ARTIFACT_PATH
from src.evaluator import ArtifactEvaluator

REFERENCE_VEHICLES = [
    {
        "marque": "Volkswagen",
        "modele": "Tiguan",
        "annee": 2023,
        "kilometrage": 40_000,
        "carburant": "Diesel",
        "boite": "Automatique",
        "puissance_fiscale": 8,
        "ville": "Casablanca",
        "premiere_main": 1,
    },
    {
        "marque": "Toyota",
        "modele": "RAV4",
        "annee": 2023,
        "kilometrage": 35_000,
        "carburant": "Hybride",
        "boite": "Automatique",
        "puissance_fiscale": 10,
        "ville": "Rabat",
        "premiere_main": 1,
    },
    {
        "marque": "Dacia",
        "modele": "Duster",
        "annee": 2022,
        "kilometrage": 50_000,
        "carburant": "Diesel",
        "boite": "Manuelle",
        "puissance_fiscale": 6,
        "ville": "Marrakech",
        "premiere_main": 1,
    },
    {
        "marque": "Peugeot",
        "modele": "208",
        "annee": 2022,
        "kilometrage": 45_000,
        "carburant": "Essence",
        "boite": "Manuelle",
        "puissance_fiscale": 6,
        "ville": "Tanger",
        "premiere_main": 0,
    },
    {
        "marque": "Audi",
        "modele": "Q5",
        "annee": 2021,
        "kilometrage": 70_000,
        "carburant": "Diesel",
        "boite": "Automatique",
        "puissance_fiscale": 11,
        "ville": "Casablanca",
        "premiere_main": 1,
    },
]


def test_cv_metrics_meet_thresholds() -> None:
    assert CV_METRICS_PATH.exists(), "Run pipeline first to generate cv_metrics.json"
    with CV_METRICS_PATH.open("r", encoding="utf-8") as f:
        cv = json.load(f)

    champion = cv["champion_model"]
    metrics = cv["models"][champion]

    assert metrics["r2"]["mean"] >= 0.90, f"R2 too low: {metrics['r2']['mean']}"
    assert metrics["mape_pct"]["mean"] <= 10.0, f"MAPE too high: {metrics['mape_pct']['mean']}"


def test_artifact_size_under_limit() -> None:
    assert MODEL_ARTIFACT_PATH.exists(), "Run pipeline first to generate model_artifact.json"
    size_bytes = Path(MODEL_ARTIFACT_PATH).stat().st_size
    assert size_bytes < 1.5 * 1024 * 1024, f"Artifact too large: {size_bytes} bytes"


def test_strict_monotonicity_age_and_mileage() -> None:
    evaluator = ArtifactEvaluator(MODEL_ARTIFACT_PATH)

    for base_vehicle in REFERENCE_VEHICLES:
        base_pred = evaluator.predict_mad(base_vehicle)

        # Increasing age by +1..+5 years (annee decreases by 1..5) must NEVER increase price
        prev_age_pred = base_pred
        for delta_years in range(1, 6):
            older = dict(base_vehicle)
            older["annee"] = base_vehicle["annee"] - delta_years
            pred_older = evaluator.predict_mad(older)
            assert pred_older <= prev_age_pred + 1e-6, (
                f"Age monotonicity violated for {base_vehicle['modele']} "
                f"at +{delta_years}y: {pred_older} > {prev_age_pred}"
            )
            prev_age_pred = pred_older

        # Increasing mileage by +20k..+100k km must NEVER increase price
        prev_km_pred = base_pred
        for delta_km in (20_000, 40_000, 60_000, 80_000, 100_000):
            higher_km = dict(base_vehicle)
            higher_km["kilometrage"] = base_vehicle["kilometrage"] + delta_km
            pred_km = evaluator.predict_mad(higher_km)
            assert pred_km <= prev_km_pred + 1e-6, (
                f"Mileage monotonicity violated for {base_vehicle['modele']} "
                f"at +{delta_km}km: {pred_km} > {prev_km_pred}"
            )
            prev_km_pred = pred_km
