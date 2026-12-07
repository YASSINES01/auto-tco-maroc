"""Calibrated synthetic dataset generator for the Moroccan used-car market."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_RAW_DATA_PATH,
    MOROCCAN_CITIES,
    REFERENCE_YEAR,
    SCHEMA_COLUMNS,
)

# Model specifications calibrated to Moroccan market prices (MAD, 2026 reference)
MODEL_SPECS: list[dict[str, Any]] = [
    # Segment: Citadine
    {
        "marque": "Dacia",
        "modele": "Logan",
        "segment": "Citadine",
        "weight": 0.085,
        "retention": 0.98,
        "variants": [
            {"carburant": "Diesel", "boite": "Manuelle", "cv": 6, "prix_neuf": 158_000, "p": 0.72},
            {"carburant": "Essence", "boite": "Manuelle", "cv": 6, "prix_neuf": 142_000, "p": 0.28},
        ],
    },
    {
        "marque": "Dacia",
        "modele": "Sandero",
        "segment": "Citadine",
        "weight": 0.070,
        "retention": 0.99,
        "variants": [
            {"carburant": "Diesel", "boite": "Manuelle", "cv": 6, "prix_neuf": 165_000, "p": 0.65},
            {"carburant": "Essence", "boite": "Manuelle", "cv": 6, "prix_neuf": 148_000, "p": 0.25},
            {"carburant": "Essence", "boite": "Automatique", "cv": 6, "prix_neuf": 166_000, "p": 0.10},
        ],
    },
    {
        "marque": "Hyundai",
        "modele": "i20",
        "segment": "Citadine",
        "weight": 0.045,
        "retention": 0.96,
        "variants": [
            {"carburant": "Essence", "boite": "Manuelle", "cv": 7, "prix_neuf": 175_000, "p": 0.60},
            {"carburant": "Essence", "boite": "Automatique", "cv": 7, "prix_neuf": 195_000, "p": 0.40},
        ],
    },
    {
        "marque": "Renault",
        "modele": "Clio",
        "segment": "Citadine",
        "weight": 0.085,
        "retention": 1.00,
        "variants": [
            {"carburant": "Diesel", "boite": "Manuelle", "cv": 6, "prix_neuf": 198_000, "p": 0.62},
            {"carburant": "Diesel", "boite": "Automatique", "cv": 6, "prix_neuf": 218_000, "p": 0.18},
            {"carburant": "Essence", "boite": "Manuelle", "cv": 6, "prix_neuf": 182_000, "p": 0.20},
        ],
    },
    {
        "marque": "Peugeot",
        "modele": "208",
        "segment": "Citadine",
        "weight": 0.075,
        "retention": 0.99,
        "variants": [
            {"carburant": "Diesel", "boite": "Manuelle", "cv": 6, "prix_neuf": 208_000, "p": 0.58},
            {"carburant": "Essence", "boite": "Manuelle", "cv": 6, "prix_neuf": 192_000, "p": 0.22},
            {"carburant": "Essence", "boite": "Automatique", "cv": 7, "prix_neuf": 225_000, "p": 0.20},
        ],
    },
    # Segment: Berline / Compacte
    {
        "marque": "Renault",
        "modele": "Mégane",
        "segment": "Berline/Compacte",
        "weight": 0.055,
        "retention": 0.97,
        "variants": [
            {"carburant": "Diesel", "boite": "Manuelle", "cv": 6, "prix_neuf": 258_000, "p": 0.50},
            {"carburant": "Diesel", "boite": "Automatique", "cv": 6, "prix_neuf": 278_000, "p": 0.50},
        ],
    },
    {
        "marque": "Volkswagen",
        "modele": "Golf",
        "segment": "Berline/Compacte",
        "weight": 0.065,
        "retention": 1.04,
        "variants": [
            {"carburant": "Diesel", "boite": "Manuelle", "cv": 6, "prix_neuf": 310_000, "p": 0.30},
            {"carburant": "Diesel", "boite": "Automatique", "cv": 8, "prix_neuf": 345_000, "p": 0.55},
            {"carburant": "Essence", "boite": "Automatique", "cv": 8, "prix_neuf": 325_000, "p": 0.15},
        ],
    },
    {
        "marque": "Toyota",
        "modele": "Corolla Hybride",
        "segment": "Berline/Compacte",
        "weight": 0.045,
        "retention": 1.07,
        "variants": [
            {"carburant": "Hybride", "boite": "Automatique", "cv": 10, "prix_neuf": 315_000, "p": 1.00},
        ],
    },
    # Segment: SUV Généraliste
    {
        "marque": "Seat",
        "modele": "Arona",
        "segment": "SUV Généraliste",
        "weight": 0.040,
        "retention": 0.98,
        "variants": [
            {"carburant": "Diesel", "boite": "Automatique", "cv": 6, "prix_neuf": 252_000, "p": 0.45},
            {"carburant": "Essence", "boite": "Automatique", "cv": 6, "prix_neuf": 236_000, "p": 0.35},
            {"carburant": "Essence", "boite": "Manuelle", "cv": 7, "prix_neuf": 218_000, "p": 0.20},
        ],
    },
    {
        "marque": "Dacia",
        "modele": "Duster",
        "segment": "SUV Généraliste",
        "weight": 0.085,
        "retention": 1.06,
        "variants": [
            {"carburant": "Diesel", "boite": "Manuelle", "cv": 6, "prix_neuf": 245_000, "p": 0.65},
            {"carburant": "Diesel", "boite": "Automatique", "cv": 6, "prix_neuf": 265_000, "p": 0.20},
            {"carburant": "Essence", "boite": "Manuelle", "cv": 7, "prix_neuf": 222_000, "p": 0.15},
        ],
    },
    {
        "marque": "Peugeot",
        "modele": "3008",
        "segment": "SUV Généraliste",
        "weight": 0.060,
        "retention": 1.00,
        "variants": [
            {"carburant": "Diesel", "boite": "Automatique", "cv": 6, "prix_neuf": 378_000, "p": 0.70},
            {"carburant": "Diesel", "boite": "Manuelle", "cv": 6, "prix_neuf": 352_000, "p": 0.20},
            {"carburant": "Essence", "boite": "Automatique", "cv": 7, "prix_neuf": 358_000, "p": 0.10},
        ],
    },
    {
        "marque": "Hyundai",
        "modele": "Tucson",
        "segment": "SUV Généraliste",
        "weight": 0.065,
        "retention": 1.02,
        "variants": [
            {"carburant": "Diesel", "boite": "Automatique", "cv": 8, "prix_neuf": 395_000, "p": 0.55},
            {"carburant": "Diesel", "boite": "Manuelle", "cv": 6, "prix_neuf": 358_000, "p": 0.20},
            {"carburant": "Hybride", "boite": "Automatique", "cv": 9, "prix_neuf": 425_000, "p": 0.25},
        ],
    },
    {
        "marque": "Volkswagen",
        "modele": "Tiguan",
        "segment": "SUV Généraliste",
        "weight": 0.075,
        "retention": 1.06,
        "variants": [
            {"carburant": "Diesel", "boite": "Automatique", "cv": 8, "prix_neuf": 438_000, "p": 0.65},
            {"carburant": "Diesel", "boite": "Manuelle", "cv": 6, "prix_neuf": 392_000, "p": 0.35},
        ],
    },
    {
        "marque": "Toyota",
        "modele": "RAV4",
        "segment": "SUV Généraliste",
        "weight": 0.045,
        "retention": 1.10,
        "variants": [
            {"carburant": "Hybride", "boite": "Automatique", "cv": 10, "prix_neuf": 465_000, "p": 1.00},
        ],
    },
    # Segment: SUV / Berline Premium
    {
        "marque": "BMW",
        "modele": "Série 2 Gran Coupé",
        "segment": "SUV/Berline Premium",
        "weight": 0.035,
        "retention": 0.96,
        "variants": [
            {"carburant": "Diesel", "boite": "Automatique", "cv": 8, "prix_neuf": 475_000, "p": 0.80},
            {"carburant": "Essence", "boite": "Automatique", "cv": 8, "prix_neuf": 455_000, "p": 0.20},
        ],
    },
    {
        "marque": "Mercedes",
        "modele": "Classe C",
        "segment": "SUV/Berline Premium",
        "weight": 0.035,
        "retention": 0.99,
        "variants": [
            {"carburant": "Diesel", "boite": "Automatique", "cv": 8, "prix_neuf": 585_000, "p": 0.75},
            {"carburant": "Diesel", "boite": "Automatique", "cv": 9, "prix_neuf": 610_000, "p": 0.25},
        ],
    },
    {
        "marque": "Audi",
        "modele": "Q5",
        "segment": "SUV/Berline Premium",
        "weight": 0.035,
        "retention": 0.97,
        "variants": [
            {"carburant": "Diesel", "boite": "Automatique", "cv": 8, "prix_neuf": 660_000, "p": 0.60},
            {"carburant": "Diesel", "boite": "Automatique", "cv": 11, "prix_neuf": 705_000, "p": 0.40},
        ],
    },
]

CITY_WEIGHTS: dict[str, float] = {
    "Casablanca": 0.36,
    "Rabat": 0.22,
    "Marrakech": 0.14,
    "Tanger": 0.12,
    "Fès": 0.08,
    "Agadir": 0.08,
}

CITY_PRICE_MULT: dict[str, float] = {
    "Casablanca": 1.015,
    "Rabat": 1.020,
    "Marrakech": 1.000,
    "Tanger": 0.995,
    "Fès": 0.980,
    "Agadir": 0.985,
}


def _age_retention_factor(age: int, retention: float) -> float:
    """Compute non-linear exponential depreciation curve calibrated for Morocco."""
    if age <= 0:
        return 1.0
    # Steep depreciation in years 1-3, then softer plateau
    fast_years = min(age, 3)
    slow_years = max(age - 3, 0)
    base_decay = (0.865**fast_years) * (0.935**slow_years)
    # Retention factor gently shifts long-term value preservation
    adjusted = base_decay * (retention ** min(age / 5.0, 1.5))
    return float(np.clip(adjusted, 0.22, 1.0))


def _mileage_factor(kilometrage: int, carburant: str) -> float:
    """Compute progressive mileage depreciation with steeper steps above 150k and 220k km."""
    km_k = kilometrage / 1000.0
    # Diesels and hybrids tolerate high km slightly better in Morocco
    base_rate = 0.00145 if carburant in {"Diesel", "Hybride"} else 0.00175
    penalty = np.exp(-base_rate * km_k)
    if kilometrage > 150_000:
        penalty *= np.exp(-0.0011 * ((kilometrage - 150_000) / 1000.0))
    if kilometrage > 220_000:
        penalty *= np.exp(-0.0018 * ((kilometrage - 220_000) / 1000.0))
    return float(np.clip(penalty, 0.42, 1.0))


def _compute_calibrated_price(
    spec: dict[str, Any],
    variant: dict[str, Any],
    annee: int,
    kilometrage: int,
    ville: str,
    premiere_main: int,
    rng: np.random.Generator,
) -> int:
    """Simulate a realistic Moroccan market transaction price in MAD."""
    age = max(REFERENCE_YEAR - annee, 0)
    price = float(variant["prix_neuf"])

    # Age & mileage depreciation
    price *= _age_retention_factor(age, spec["retention"])
    price *= _mileage_factor(kilometrage, variant["carburant"])

    # Moroccan market structural premiums
    if spec["segment"] in {"SUV Généraliste", "Berline/Compacte", "SUV/Berline Premium"}:
        if variant["carburant"] == "Diesel":
            price *= 1.045
        elif variant["carburant"] == "Hybride":
            price *= 1.035

    if variant["boite"] == "Automatique":
        price *= 1.035

    if premiere_main == 1:
        price *= float(rng.uniform(1.04, 1.06))

    price *= CITY_PRICE_MULT[ville]

    # Realistic 4.2% log-normal market dispersion
    price *= float(np.exp(rng.normal(0.0, 0.042)))

    return int(round(max(price, 32_000) / 500.0) * 500)


def generate_calibrated_dataset(
    output_path: Path | str = DEFAULT_RAW_DATA_PATH,
    n_rows: int = 6_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate calibrated Moroccan automotive dataset with 2% intentional anomalies."""
    rng = np.random.default_rng(seed)
    n_anomalies = int(round(n_rows * 0.02))
    n_clean = n_rows - n_anomalies

    model_weights = np.array([m["weight"] for m in MODEL_SPECS], dtype=float)
    model_weights /= model_weights.sum()

    cities = list(MOROCCAN_CITIES)
    city_probs = np.array([CITY_WEIGHTS[c] for c in cities], dtype=float)
    city_probs /= city_probs.sum()

    # Year distribution weighted towards 2016-2025 used stock
    years = np.arange(2012, REFERENCE_YEAR + 1)
    year_weights = np.linspace(0.45, 1.35, len(years))
    year_weights[-1] *= 0.65  # Slightly fewer brand-new 2026 listings on used market
    year_weights /= year_weights.sum()

    rows: list[dict[str, Any]] = []
    chosen_models = rng.choice(len(MODEL_SPECS), size=n_clean, p=model_weights)
    chosen_cities = rng.choice(cities, size=n_clean, p=city_probs)
    chosen_years = rng.choice(years, size=n_clean, p=year_weights)

    for idx in range(n_clean):
        spec = MODEL_SPECS[int(chosen_models[idx])]
        variants = spec["variants"]
        v_probs = np.array([v["p"] for v in variants], dtype=float)
        v_probs /= v_probs.sum()
        variant = variants[int(rng.choice(len(variants), p=v_probs))]

        annee = int(chosen_years[idx])
        age = max(REFERENCE_YEAR - annee, 0)
        ville = str(chosen_cities[idx])

        # Realistic annual driving in Morocco: 12k - 26k km/yr (higher for Diesel)
        mean_annual_km = 20_500 if variant["carburant"] == "Diesel" else 14_500
        if age == 0:
            kilometrage = int(rng.integers(500, 12_000))
        else:
            annual_km = rng.normal(mean_annual_km, 4_200)
            annual_km = float(np.clip(annual_km, 6_000, 38_000))
            kilometrage = int(round((age * annual_km) / 500.0) * 500)
            kilometrage = int(np.clip(kilometrage, 1_500, 390_000))

        # Newer vehicles are much more likely to be first-hand
        p_first_hand = float(np.clip(0.82 - 0.065 * age, 0.12, 0.90))
        premiere_main = int(rng.random() < p_first_hand)

        prix_mad = _compute_calibrated_price(
            spec=spec,
            variant=variant,
            annee=annee,
            kilometrage=kilometrage,
            ville=ville,
            premiere_main=premiere_main,
            rng=rng,
        )

        rows.append(
            {
                "marque": spec["marque"],
                "modele": spec["modele"],
                "annee": annee,
                "kilometrage": kilometrage,
                "carburant": variant["carburant"],
                "boite": variant["boite"],
                "puissance_fiscale": variant["cv"],
                "ville": ville,
                "premiere_main": premiere_main,
                "prix_mad": prix_mad,
            }
        )

    df_clean = pd.DataFrame(rows, columns=SCHEMA_COLUMNS)

    # Inject 2% intentional duplicates & anomalies to prove data_prep.py cleaning
    n_dups = n_anomalies // 2
    n_corrupt = n_anomalies - n_dups

    dup_indices = rng.choice(len(df_clean), size=n_dups, replace=False)
    df_dups = df_clean.iloc[dup_indices].copy()

    corrupt_indices = rng.choice(len(df_clean), size=n_corrupt, replace=False)
    df_corrupt = df_clean.iloc[corrupt_indices].copy().reset_index(drop=True)

    for i in range(len(df_corrupt)):
        kind = i % 5
        if kind == 0:
            # Extreme outlier price (too low or way too high)
            df_corrupt.loc[i, "prix_mad"] = 12_000 if i % 2 == 0 else 2_400_000
        elif kind == 1:
            # Out-of-bounds mileage
            df_corrupt.loc[i, "kilometrage"] = 680_000 if i % 2 == 0 else -5_000
        elif kind == 2:
            # Out-of-bounds year
            df_corrupt.loc[i, "annee"] = 1998 if i % 2 == 0 else 2029
        elif kind == 3:
            # Missing critical value
            df_corrupt.loc[i, "prix_mad"] = np.nan
        else:
            # Invalid fiscal HP or missing model
            df_corrupt.loc[i, "puissance_fiscale"] = 35 if i % 2 == 0 else 2

    df_full = pd.concat([df_clean, df_dups, df_corrupt], ignore_index=True)
    # Shuffle deterministically
    df_full = df_full.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_full.to_csv(out_path, index=False, encoding="utf-8")
    return df_full


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate calibrated Moroccan car dataset.")
    parser.add_argument("--output", type=str, default=str(DEFAULT_RAW_DATA_PATH))
    parser.add_argument("--rows", type=int, default=6_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate_calibrated_dataset(output_path=args.output, n_rows=args.rows, seed=args.seed)
    print(f"Generated {len(df)} rows -> {args.output}")


if __name__ == "__main__":
    main()
