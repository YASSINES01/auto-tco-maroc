"""Deterministic tabular feature engineering and JSON-exportable preprocessor."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from src.config import REFERENCE_YEAR

NUMERIC_FEATURES: list[str] = [
    "annee",
    "age_vehicule",
    "kilometrage",
    "km_par_an",
    "puissance_fiscale",
    "premiere_main",
]

CATEGORICAL_FEATURES: list[str] = [
    "marque",
    "modele",
    "carburant",
    "boite",
    "ville",
]

FEATURE_GROUP_BY_BASE: dict[str, str] = {
    "annee": "Année & Âge",
    "age_vehicule": "Année & Âge",
    "kilometrage": "Kilométrage",
    "km_par_an": "Kilométrage",
    "puissance_fiscale": "Puissance fiscale",
    "premiere_main": "Première main",
    "marque": "Marque",
    "modele": "Modèle",
    "carburant": "Motorisation",
    "boite": "Boîte de vitesses",
    "ville": "Ville",
}

HIGH_CARDINALITY_THRESHOLD = 50
HIGH_CARDINALITY_MIN_FREQ = 10


def build_base_features(df: pd.DataFrame, reference_year: int = REFERENCE_YEAR) -> pd.DataFrame:
    """Compute engineered numeric and categorical columns without target leakage."""
    out = pd.DataFrame(index=df.index)
    annee = pd.to_numeric(df["annee"], errors="raise").astype(float)
    kilometrage = pd.to_numeric(df["kilometrage"], errors="raise").astype(float)
    age = np.maximum(float(reference_year) - annee, 0.0)
    age_denom = np.maximum(age, 1.0)

    out["annee"] = annee
    out["age_vehicule"] = age
    out["kilometrage"] = kilometrage
    out["km_par_an"] = kilometrage / age_denom
    out["puissance_fiscale"] = pd.to_numeric(df["puissance_fiscale"], errors="raise").astype(float)
    out["premiere_main"] = pd.to_numeric(df["premiere_main"], errors="raise").astype(float)

    for col in CATEGORICAL_FEATURES:
        out[col] = df[col].astype(str).str.strip()

    return out


class TabularFeaturePreprocessor:
    """Deterministic feature transformer with OneHotEncoder and JSON spec export."""

    def __init__(self, reference_year: int = REFERENCE_YEAR) -> None:
        self.reference_year = reference_year
        self.encoders: dict[str, OneHotEncoder] = {}
        self.categorical_specs: list[dict[str, Any]] = []
        self.feature_names_: list[str] = []
        self.feature_groups_: dict[str, str] = {}
        self.is_fitted_: bool = False

    def fit(self, df: pd.DataFrame) -> "TabularFeaturePreprocessor":
        """Fit per-column OneHotEncoders deterministically on training data."""
        base_df = build_base_features(df, reference_year=self.reference_year)

        self.encoders = {}
        self.categorical_specs = []
        feature_names: list[str] = list(NUMERIC_FEATURES)
        feature_groups: dict[str, str] = {
            col: FEATURE_GROUP_BY_BASE[col] for col in NUMERIC_FEATURES
        }

        for col in CATEGORICAL_FEATURES:
            n_unique = int(base_df[col].nunique(dropna=False))
            use_min_freq = n_unique > HIGH_CARDINALITY_THRESHOLD
            encoder = OneHotEncoder(
                handle_unknown="infrequent_if_exist" if use_min_freq else "ignore",
                sparse_output=False,
                min_frequency=HIGH_CARDINALITY_MIN_FREQ if use_min_freq else None,
                dtype=np.float64,
            )
            encoder.fit(base_df[[col]])
            self.encoders[col] = encoder

            all_cats = [str(c) for c in encoder.categories_[0]]
            infrequent_idx_arr = (
                encoder.infrequent_indices_[0]
                if hasattr(encoder, "infrequent_indices_") and encoder.infrequent_indices_[0] is not None
                else np.array([], dtype=int)
            )
            infrequent_set = set(int(i) for i in infrequent_idx_arr)
            frequent_cats = [c for i, c in enumerate(all_cats) if i not in infrequent_set]
            has_infrequent = len(infrequent_set) > 0

            col_feature_names = [f"{col}_{cat}" for cat in frequent_cats]
            if has_infrequent:
                col_feature_names.append(f"{col}__infrequent")

            self.categorical_specs.append(
                {
                    "column": col,
                    "group": FEATURE_GROUP_BY_BASE[col],
                    "categories": frequent_cats,
                    "has_infrequent_bucket": has_infrequent,
                    "handle_unknown": "infrequent_if_exist" if has_infrequent else "ignore",
                    "feature_names": col_feature_names,
                }
            )

            for fname in col_feature_names:
                feature_names.append(fname)
                feature_groups[fname] = FEATURE_GROUP_BY_BASE[col]

        self.feature_names_ = feature_names
        self.feature_groups_ = feature_groups
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform raw vehicle rows into the exact numeric feature matrix."""
        if not self.is_fitted_:
            raise RuntimeError("TabularFeaturePreprocessor must be fitted before transform().")

        base_df = build_base_features(df, reference_year=self.reference_year)
        blocks: list[np.ndarray] = [base_df[NUMERIC_FEATURES].to_numpy(dtype=np.float64)]

        for col in CATEGORICAL_FEATURES:
            encoded = self.encoders[col].transform(base_df[[col]])
            blocks.append(np.asarray(encoded, dtype=np.float64))

        return np.hstack(blocks)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit on df and return transformed matrix."""
        return self.fit(df).transform(df)

    def get_feature_names(self) -> list[str]:
        """Return ordered encoded feature names."""
        if not self.is_fitted_:
            raise RuntimeError("TabularFeaturePreprocessor is not fitted.")
        return list(self.feature_names_)

    def get_monotone_constraints(self) -> list[int]:
        """Return monotone constraint vector (+1 annee, -1 age/km/km_par_an, 0 otherwise)."""
        if not self.is_fitted_:
            raise RuntimeError("TabularFeaturePreprocessor is not fitted.")

        constraint_map = {
            "annee": 1,
            "age_vehicule": -1,
            "kilometrage": -1,
            "km_par_an": -1,
        }
        return [constraint_map.get(name, 0) for name in self.feature_names_]

    def export_spec(self) -> dict[str, Any]:
        """Export self-contained JSON specification for TypeScript/Python parity."""
        if not self.is_fitted_:
            raise RuntimeError("TabularFeaturePreprocessor must be fitted before export_spec().")

        return {
            "reference_year": self.reference_year,
            "numeric_features": list(NUMERIC_FEATURES),
            "categorical_features": self.categorical_specs,
            "feature_names": list(self.feature_names_),
            "feature_groups": dict(self.feature_groups_),
            "n_features": len(self.feature_names_),
        }
