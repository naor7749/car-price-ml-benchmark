"""Feature engineering utilities for the car price model."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

IDENTIFIER_COLUMNS = ("VIN", "Stock_#")
CONSTANT_COLUMNS = ("Seller_Type",)
MISSING_TOKENS = {"": np.nan, "-": np.nan, "–": np.nan, "—": np.nan}


def _clean_object_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Strip strings and normalize visual missing-value tokens."""
    cleaned = frame.copy()
    for column in cleaned.select_dtypes(include="object").columns:
        def normalize(value: object) -> object:
            if isinstance(value, str):
                value = value.strip()
                if value in MISSING_TOKENS:
                    return np.nan
            return value

        cleaned[column] = cleaned[column].map(normalize)
    return cleaned


def _first_numeric_match(series: pd.Series, pattern: str) -> pd.Series:
    extracted = series.astype("object").str.extract(pattern, expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def prepare_features(
    frame: pd.DataFrame,
    reference_year: int = 2024,
    drop_columns: Iterable[str] = IDENTIFIER_COLUMNS + CONSTANT_COLUMNS,
) -> pd.DataFrame:
    """Create model-ready features without fitting on the target.

    The function removes high-cardinality identifiers, standardizes missing
    values, and extracts structured numeric information from text fields.
    """
    features = frame.copy()
    features = features.drop(
        columns=[column for column in drop_columns if column in features.columns],
        errors="ignore",
    )
    features = _clean_object_columns(features)

    if "MPG" in features.columns:
        mpg_parts = features["MPG"].astype("object").str.extract(
            r"(?P<city>\d+(?:\.\d+)?)\D+(?P<highway>\d+(?:\.\d+)?)"
        )
        features["City_MPG"] = pd.to_numeric(mpg_parts["city"], errors="coerce")
        features["Highway_MPG"] = pd.to_numeric(
            mpg_parts["highway"], errors="coerce"
        )
        features = features.drop(columns="MPG")

    if "Engine" in features.columns:
        engine = features["Engine"].astype("object")
        features["Engine_Displacement_L"] = _first_numeric_match(
            engine, r"(\d+(?:\.\d+)?)\s*L"
        )
        cylinder_matches = engine.str.extract(
            r"(?:(?:V|I)\s*(\d+)|(\d+)\s*Cylinder)", expand=True
        )
        cylinder_values = cylinder_matches.iloc[:, 0].combine_first(
            cylinder_matches.iloc[:, 1]
        )
        features["Cylinders"] = pd.to_numeric(cylinder_values, errors="coerce")

    if "Transmission" in features.columns:
        features["Transmission_Speeds"] = _first_numeric_match(
            features["Transmission"], r"(\d+)\s*-?Speed"
        )

    if "Year" in features.columns:
        features["Vehicle_Age"] = reference_year - features["Year"]

    return features
