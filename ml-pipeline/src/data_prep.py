"""Data loading, schema validation, normalization, and outlier cleaning."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_CLEAN_DATA_PATH,
    DEFAULT_RAW_DATA_PATH,
    REFERENCE_YEAR,
    SCHEMA_COLUMNS,
    normalize_carburant,
)

BOITE_MAPPING: dict[str, str] = {
    "manuelle": "Manuelle",
    "manual": "Manuelle",
    "bvm": "Manuelle",
    "automatique": "Automatique",
    "automatic": "Automatique",
    "auto": "Automatique",
    "bva": "Automatique",
    "dsg": "Automatique",
}

CITY_MAPPING: dict[str, str] = {
    "casablanca": "Casablanca",
    "casa": "Casablanca",
    "rabat": "Rabat",
    "marrakech": "Marrakech",
    "tanger": "Tanger",
    "tangier": "Tanger",
    "fes": "Fès",
    "fès": "Fès",
    "agadir": "Agadir",
    "kenitra": "Kénitra",
    "kénitra": "Kénitra",
    "meknes": "Meknès",
    "meknès": "Meknès",
    "oujda": "Oujda",
    "tetouan": "Tétouan",
    "tétouan": "Tétouan",
}


def _normalize_boite(value: Any) -> str:
    cleaned = str(value).strip().lower()
    if cleaned in BOITE_MAPPING:
        return BOITE_MAPPING[cleaned]
    return str(value).strip().title()


def _normalize_ville(value: Any) -> str:
    cleaned = str(value).strip().lower()
    if cleaned in CITY_MAPPING:
        return CITY_MAPPING[cleaned]
    return str(value).strip().title()


def _safe_normalize_carburant(value: Any) -> str | None:
    if pd.isna(value):
        return None
    try:
        return normalize_carburant(str(value))
    except ValueError:
        return None


def prepare_dataset(
    input_path: Path | str,
    output_path: Path | str = DEFAULT_CLEAN_DATA_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, validate, normalize, deduplicate, and clean a standardized automotive CSV."""
    in_path = Path(input_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {in_path}")

    df = pd.read_csv(in_path, encoding="utf-8")
    raw_rows = len(df)

    missing_cols = [col for col in SCHEMA_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required schema columns: {missing_cols}")

    # Keep only canonical columns in deterministic order
    df = df[SCHEMA_COLUMNS].copy()

    # Coerce numeric fields strictly
    numeric_cols = ["annee", "kilometrage", "puissance_fiscale", "premiere_main", "prix_mad"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with missing critical values
    before_nulls = len(df)
    df = df.dropna(subset=SCHEMA_COLUMNS).copy()
    nulls_removed = before_nulls - len(df)

    # Normalize string columns
    df["marque"] = df["marque"].astype(str).str.strip()
    df["modele"] = df["modele"].astype(str).str.strip()
    df["carburant"] = df["carburant"].map(_safe_normalize_carburant)
    df["boite"] = df["boite"].map(_normalize_boite)
    df["ville"] = df["ville"].map(_normalize_ville)

    before_str_filter = len(df)
    df = df.dropna(subset=["carburant"]).copy()
    df = df[
        (df["marque"] != "")
        & (df["modele"] != "")
        & (df["boite"].isin(["Manuelle", "Automatique"]))
        & (df["ville"] != "")
    ].copy()
    invalid_categories_removed = before_str_filter - len(df)

    # Cast integers safely
    df["annee"] = df["annee"].round().astype(int)
    df["kilometrage"] = df["kilometrage"].round().astype(int)
    df["puissance_fiscale"] = df["puissance_fiscale"].round().astype(int)
    df["premiere_main"] = df["premiere_main"].round().astype(int)
    df["prix_mad"] = df["prix_mad"].round().astype(int)

    # Remove exact duplicates
    before_dups = len(df)
    df = df.drop_duplicates().copy()
    duplicates_removed = before_dups - len(df)

    # Domain bounds filter
    before_bounds = len(df)
    domain_mask = (
        df["prix_mad"].between(30_000, 1_500_000)
        & df["annee"].between(2008, REFERENCE_YEAR)
        & df["kilometrage"].between(0, 450_000)
        & df["puissance_fiscale"].between(4, 25)
        & df["premiere_main"].isin([0, 1])
    )
    df = df[domain_mask].copy()
    domain_bounds_removed = before_bounds - len(df)

    # Per-model IQR filter in log-price space when n >= 20
    before_iqr = len(df)
    keep_mask = pd.Series(True, index=df.index)
    for _, group in df.groupby("modele"):
        if len(group) >= 20:
            log_prices = np.log1p(group["prix_mad"].to_numpy(dtype=float))
            q1 = float(np.percentile(log_prices, 25))
            q3 = float(np.percentile(log_prices, 75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            valid_idx = group.index[(log_prices >= lower) & (log_prices <= upper)]
            invalid_idx = group.index.difference(valid_idx)
            keep_mask.loc[invalid_idx] = False

    df = df[keep_mask].reset_index(drop=True)
    iqr_outliers_removed = before_iqr - len(df)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")

    clean_rows = len(df)
    report: dict[str, Any] = {
        "input_path": str(in_path),
        "output_path": str(out_path),
        "raw_rows": raw_rows,
        "clean_rows": clean_rows,
        "dropped_rows": raw_rows - clean_rows,
        "breakdown": {
            "nulls_removed": nulls_removed,
            "invalid_categories_removed": invalid_categories_removed,
            "duplicates_removed": duplicates_removed,
            "domain_bounds_removed": domain_bounds_removed,
            "iqr_outliers_removed": iqr_outliers_removed,
        },
    }
    return df, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and clean automotive dataset.")
    parser.add_argument("--input", type=str, default=str(DEFAULT_RAW_DATA_PATH))
    parser.add_argument("--output", type=str, default=str(DEFAULT_CLEAN_DATA_PATH))
    args = parser.parse_args()

    _, report = prepare_dataset(input_path=args.input, output_path=args.output)
    print(
        f"Cleaned dataset: {report['raw_rows']} raw -> {report['clean_rows']} clean "
        f"({report['dropped_rows']} dropped)"
    )


if __name__ == "__main__":
    main()
