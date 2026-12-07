"""Tests for data cleaning/deduplication and Moroccan TSAVA 2026 rules."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest

from src.config import SCHEMA_COLUMNS, compute_tsava_mad
from src.data_prep import prepare_dataset


@pytest.mark.parametrize(
    ("cv", "carburant", "expected"),
    [
        # Hybride & Électrique -> always 0 MAD
        (6, "Hybride", 0),
        (10, "Hybride", 0),
        (16, "Hybride", 0),
        (7, "Électrique", 0),
        (12, "Électrique", 0),
        # Essence brackets: <8 -> 350, 8..10 -> 650, 11..14 -> 3000, >=15 -> 8000
        (4, "Essence", 350),
        (7, "Essence", 350),
        (8, "Essence", 650),
        (10, "Essence", 650),
        (11, "Essence", 3000),
        (14, "Essence", 3000),
        (15, "Essence", 8000),
        (20, "Essence", 8000),
        # Diesel brackets: <8 -> 700, 8..10 -> 1500, 11..14 -> 6000, >=15 -> 20000
        (5, "Diesel", 700),
        (7, "Diesel", 700),
        (8, "Diesel", 1500),
        (10, "Diesel", 1500),
        (11, "Diesel", 6000),
        (14, "Diesel", 6000),
        (15, "Diesel", 20000),
        (18, "Diesel", 20000),
    ],
)
def test_tsava_2026_all_brackets(cv: int, carburant: str, expected: int) -> None:
    assert compute_tsava_mad(cv, carburant) == expected


def test_tsava_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_tsava_mad(0, "Diesel")
    with pytest.raises(ValueError):
        compute_tsava_mad(6, "Hydrogène")


def test_data_prep_removes_duplicates_and_outliers(tmp_path: Path) -> None:
    rows = [
        # 2 valid rows + 1 exact duplicate + normalization variants
        ["Volkswagen", "Tiguan", 2021, 85000, "diesel", "bva", 8, "fes", 1, 275000],
        ["Volkswagen", "Tiguan", 2021, 85000, "Diesel", "Automatique", 8, "Fès", 1, 275000],
        ["Dacia", "Duster", 2020, 110000, "Diesel", "Manuelle", 6, "Casablanca", 0, 155000],
        # Outliers / invalid rows
        ["Dacia", "Logan", 2005, 180000, "Diesel", "Manuelle", 6, "Rabat", 0, 65000],  # year < 2008
        ["Dacia", "Logan", 2021, 500000, "Diesel", "Manuelle", 6, "Rabat", 1, 95000],  # km > 450k
        ["Audi", "Q5", 2020, 90000, "Diesel", "Automatique", 8, "Casablanca", 1, 15000],  # price < 30k
        ["Audi", "Q5", 2020, 90000, "Diesel", "Automatique", 30, "Casablanca", 1, 350000],  # cv > 25
        ["Peugeot", "208", 2022, 40000, "Essence", "Manuelle", 6, "Tanger", 1, None],  # null price
    ]
    raw_csv = tmp_path / "dirty.csv"
    clean_csv = tmp_path / "clean.csv"
    pd.DataFrame(rows, columns=SCHEMA_COLUMNS).to_csv(raw_csv, index=False, encoding="utf-8")

    df_clean, report = prepare_dataset(raw_csv, clean_csv)

    assert report["raw_rows"] == 8
    assert report["clean_rows"] == 2
    assert report["dropped_rows"] == 6
    assert clean_csv.exists()
    assert set(df_clean["ville"].tolist()) == {"Fès", "Casablanca"}
    assert df_clean.loc[0, "boite"] == "Automatique"
