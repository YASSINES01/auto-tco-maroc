"""Configuration, Moroccan TSAVA 2026 tax rules, and TCO reference catalog."""

from __future__ import annotations

from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PIPELINE_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PIPELINE_ROOT / "data" / "processed"
ARTIFACTS_DIR = PIPELINE_ROOT / "artifacts"
REPORTS_DIR = ARTIFACTS_DIR / "reports"

DEFAULT_RAW_DATA_PATH = DATA_RAW_DIR / "morocco_cars_calibrated.csv"
DEFAULT_CLEAN_DATA_PATH = DATA_PROCESSED_DIR / "clean_dataset.csv"
CV_METRICS_PATH = ARTIFACTS_DIR / "cv_metrics.json"
MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "model_artifact.json"

REFERENCE_YEAR = 2026

SCHEMA_COLUMNS: list[str] = [
    "marque",
    "modele",
    "annee",
    "kilometrage",
    "carburant",
    "boite",
    "puissance_fiscale",
    "ville",
    "premiere_main",
    "prix_mad",
]

VALID_CARBURANTS: tuple[str, ...] = ("Diesel", "Essence", "Hybride", "Électrique")
VALID_BOITES: tuple[str, ...] = ("Manuelle", "Automatique")
MOROCCAN_CITIES: tuple[str, ...] = (
    "Casablanca",
    "Rabat",
    "Marrakech",
    "Tanger",
    "Fès",
    "Agadir",
)

# Indicative fuel prices in Morocco (MAD / liter, and MAD / kWh equivalent for reference)
DEFAULT_FUEL_PRICES_MAD: dict[str, float] = {
    "Diesel": 12.2,
    "Essence": 14.0,
    "Hybride": 14.0,
    "Électrique": 1.6,
}


def normalize_carburant(carburant: str) -> str:
    """Normalize fuel type labels to canonical Moroccan French values."""
    cleaned = carburant.strip().lower()
    mapping = {
        "diesel": "Diesel",
        "gazole": "Diesel",
        "gasoil": "Diesel",
        "essence": "Essence",
        "hybride": "Hybride",
        "hybrid": "Hybride",
        "électrique": "Électrique",
        "electrique": "Électrique",
        "electric": "Électrique",
        "ev": "Électrique",
    }
    if cleaned in mapping:
        return mapping[cleaned]
    raise ValueError(f"Carburant inconnu: {carburant!r}")


def compute_tsava_mad(puissance_fiscale: int, carburant: str) -> int:
    """Compute annual Moroccan TSAVA vignette (CGI Art. 260-15 and 262, 2026 scale).

    Args:
        puissance_fiscale: Fiscal horsepower (CV), must be >= 1.
        carburant: Fuel type ("Diesel", "Essence", "Hybride", "Électrique").

    Returns:
        Annual TSAVA tax in MAD.
    """
    if puissance_fiscale < 1:
        raise ValueError(f"Puissance fiscale invalide: {puissance_fiscale}")

    fuel = normalize_carburant(carburant)
    if fuel in {"Hybride", "Électrique"}:
        return 0

    if fuel == "Essence":
        if puissance_fiscale < 8:
            return 350
        if puissance_fiscale <= 10:
            return 650
        if puissance_fiscale <= 14:
            return 3000
        return 8000

    if fuel == "Diesel":
        if puissance_fiscale < 8:
            return 700
        if puissance_fiscale <= 10:
            return 1500
        if puissance_fiscale <= 14:
            return 6000
        return 20000

    raise ValueError(f"Carburant non supporté pour TSAVA: {carburant!r}")


# Reference catalog of Moroccan market models for TCO simulation & calibrated data generation
REFERENCE_CATALOG: list[dict[str, Any]] = [
    {
        "marque": "Dacia",
        "modele": "Logan",
        "segment": "Citadine",
        "carburant_defaut": "Diesel",
        "boite_defaut": "Manuelle",
        "puissance_fiscale": 6,
        "prix_neuf_mad": 155_000,
        "conso_ville_l100": 4.9,
        "conso_autoroute_l100": 3.9,
        "entretien_annuel_mad": 3_200,
        "assurance_annuelle_mad": 3_600,
    },
    {
        "marque": "Dacia",
        "modele": "Sandero",
        "segment": "Citadine",
        "carburant_defaut": "Diesel",
        "boite_defaut": "Manuelle",
        "puissance_fiscale": 6,
        "prix_neuf_mad": 162_000,
        "conso_ville_l100": 5.0,
        "conso_autoroute_l100": 4.0,
        "entretien_annuel_mad": 3_300,
        "assurance_annuelle_mad": 3_700,
    },
    {
        "marque": "Hyundai",
        "modele": "i20",
        "segment": "Citadine",
        "carburant_defaut": "Essence",
        "boite_defaut": "Manuelle",
        "puissance_fiscale": 7,
        "prix_neuf_mad": 178_000,
        "conso_ville_l100": 6.6,
        "conso_autoroute_l100": 4.9,
        "entretien_annuel_mad": 3_600,
        "assurance_annuelle_mad": 3_900,
    },
    {
        "marque": "Renault",
        "modele": "Clio",
        "segment": "Citadine",
        "carburant_defaut": "Diesel",
        "boite_defaut": "Manuelle",
        "puissance_fiscale": 6,
        "prix_neuf_mad": 198_000,
        "conso_ville_l100": 4.8,
        "conso_autoroute_l100": 3.8,
        "entretien_annuel_mad": 3_800,
        "assurance_annuelle_mad": 4_100,
    },
    {
        "marque": "Peugeot",
        "modele": "208",
        "segment": "Citadine",
        "carburant_defaut": "Diesel",
        "boite_defaut": "Manuelle",
        "puissance_fiscale": 6,
        "prix_neuf_mad": 208_000,
        "conso_ville_l100": 4.9,
        "conso_autoroute_l100": 3.9,
        "entretien_annuel_mad": 4_000,
        "assurance_annuelle_mad": 4_200,
    },
    {
        "marque": "Seat",
        "modele": "Arona",
        "segment": "SUV Généraliste",
        "carburant_defaut": "Diesel",
        "boite_defaut": "Automatique",
        "puissance_fiscale": 6,
        "prix_neuf_mad": 245_000,
        "conso_ville_l100": 5.3,
        "conso_autoroute_l100": 4.2,
        "entretien_annuel_mad": 4_500,
        "assurance_annuelle_mad": 4_700,
    },
    {
        "marque": "Dacia",
        "modele": "Duster",
        "segment": "SUV Généraliste",
        "carburant_defaut": "Diesel",
        "boite_defaut": "Manuelle",
        "puissance_fiscale": 6,
        "prix_neuf_mad": 248_000,
        "conso_ville_l100": 5.6,
        "conso_autoroute_l100": 4.5,
        "entretien_annuel_mad": 4_200,
        "assurance_annuelle_mad": 4_500,
    },
    {
        "marque": "Renault",
        "modele": "Mégane",
        "segment": "Berline/Compacte",
        "carburant_defaut": "Diesel",
        "boite_defaut": "Automatique",
        "puissance_fiscale": 6,
        "prix_neuf_mad": 272_000,
        "conso_ville_l100": 5.2,
        "conso_autoroute_l100": 4.1,
        "entretien_annuel_mad": 4_600,
        "assurance_annuelle_mad": 4_900,
    },
    {
        "marque": "Toyota",
        "modele": "Corolla Hybride",
        "segment": "Berline/Compacte",
        "carburant_defaut": "Hybride",
        "boite_defaut": "Automatique",
        "puissance_fiscale": 10,
        "prix_neuf_mad": 315_000,
        "conso_ville_l100": 4.1,
        "conso_autoroute_l100": 4.7,
        "entretien_annuel_mad": 4_400,
        "assurance_annuelle_mad": 5_300,
    },
    {
        "marque": "Volkswagen",
        "modele": "Golf",
        "segment": "Berline/Compacte",
        "carburant_defaut": "Diesel",
        "boite_defaut": "Automatique",
        "puissance_fiscale": 8,
        "prix_neuf_mad": 335_000,
        "conso_ville_l100": 5.5,
        "conso_autoroute_l100": 4.3,
        "entretien_annuel_mad": 5_600,
        "assurance_annuelle_mad": 5_800,
    },
    {
        "marque": "Peugeot",
        "modele": "3008",
        "segment": "SUV Généraliste",
        "carburant_defaut": "Diesel",
        "boite_defaut": "Automatique",
        "puissance_fiscale": 6,
        "prix_neuf_mad": 378_000,
        "conso_ville_l100": 5.8,
        "conso_autoroute_l100": 4.7,
        "entretien_annuel_mad": 5_800,
        "assurance_annuelle_mad": 6_200,
    },
    {
        "marque": "Hyundai",
        "modele": "Tucson",
        "segment": "SUV Généraliste",
        "carburant_defaut": "Diesel",
        "boite_defaut": "Automatique",
        "puissance_fiscale": 8,
        "prix_neuf_mad": 395_000,
        "conso_ville_l100": 6.2,
        "conso_autoroute_l100": 5.0,
        "entretien_annuel_mad": 5_900,
        "assurance_annuelle_mad": 6_400,
    },
    {
        "marque": "Volkswagen",
        "modele": "Tiguan",
        "segment": "SUV Généraliste",
        "carburant_defaut": "Diesel",
        "boite_defaut": "Automatique",
        "puissance_fiscale": 8,
        "prix_neuf_mad": 435_000,
        "conso_ville_l100": 6.4,
        "conso_autoroute_l100": 5.1,
        "entretien_annuel_mad": 6_500,
        "assurance_annuelle_mad": 6_900,
    },
    {
        "marque": "Toyota",
        "modele": "RAV4",
        "segment": "SUV Généraliste",
        "carburant_defaut": "Hybride",
        "boite_defaut": "Automatique",
        "puissance_fiscale": 10,
        "prix_neuf_mad": 465_000,
        "conso_ville_l100": 4.8,
        "conso_autoroute_l100": 5.6,
        "entretien_annuel_mad": 5_600,
        "assurance_annuelle_mad": 7_100,
    },
    {
        "marque": "BMW",
        "modele": "Série 2 Gran Coupé",
        "segment": "SUV/Berline Premium",
        "carburant_defaut": "Diesel",
        "boite_defaut": "Automatique",
        "puissance_fiscale": 8,
        "prix_neuf_mad": 475_000,
        "conso_ville_l100": 5.8,
        "conso_autoroute_l100": 4.6,
        "entretien_annuel_mad": 8_200,
        "assurance_annuelle_mad": 8_500,
    },
    {
        "marque": "Mercedes",
        "modele": "Classe C",
        "segment": "SUV/Berline Premium",
        "carburant_defaut": "Diesel",
        "boite_defaut": "Automatique",
        "puissance_fiscale": 8,
        "prix_neuf_mad": 585_000,
        "conso_ville_l100": 6.0,
        "conso_autoroute_l100": 4.7,
        "entretien_annuel_mad": 9_500,
        "assurance_annuelle_mad": 10_200,
    },
    {
        "marque": "Audi",
        "modele": "Q5",
        "segment": "SUV/Berline Premium",
        "carburant_defaut": "Diesel",
        "boite_defaut": "Automatique",
        "puissance_fiscale": 8,
        "prix_neuf_mad": 680_000,
        "conso_ville_l100": 6.9,
        "conso_autoroute_l100": 5.6,
        "entretien_annuel_mad": 10_800,
        "assurance_annuelle_mad": 11_500,
    },
]


def get_tco_rules_morocco() -> dict[str, Any]:
    """Return Morocco 2026 TCO parameters formatted for JSON artifact export."""
    return {
        "reference_year": REFERENCE_YEAR,
        "currency": "MAD",
        "fuel_prices_mad": dict(DEFAULT_FUEL_PRICES_MAD),
        "default_annual_km": 20_000,
        "default_city_share": 0.6,
        "default_highway_share": 0.4,
        "tsava_2026_scale": {
            "Hybride": [{"max_cv": None, "amount_mad": 0}],
            "Électrique": [{"max_cv": None, "amount_mad": 0}],
            "Essence": [
                {"min_cv": 1, "max_cv": 7, "amount_mad": 350},
                {"min_cv": 8, "max_cv": 10, "amount_mad": 650},
                {"min_cv": 11, "max_cv": 14, "amount_mad": 3000},
                {"min_cv": 15, "max_cv": None, "amount_mad": 8000},
            ],
            "Diesel": [
                {"min_cv": 1, "max_cv": 7, "amount_mad": 700},
                {"min_cv": 8, "max_cv": 10, "amount_mad": 1500},
                {"min_cv": 11, "max_cv": 14, "amount_mad": 6000},
                {"min_cv": 15, "max_cv": None, "amount_mad": 20000},
            ],
        },
    }
