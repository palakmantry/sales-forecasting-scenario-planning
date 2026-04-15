from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    BASE_CATEGORICAL_FEATURES,
    BASE_NUMERIC_FEATURES,
    DATE_COL,
    GROUP_COLS,
    LAG_FEATURES,
    ROLLING_WINDOWS,
    TARGET_COL,
)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar and seasonality features from the Date column."""
    df = df.copy()
    df["year"] = df[DATE_COL].dt.year
    df["month"] = df[DATE_COL].dt.month
    df["quarter"] = df[DATE_COL].dt.quarter
    df["weekofyear"] = df[DATE_COL].dt.isocalendar().week.astype(int)
    df["week_sin"] = np.sin(2 * np.pi * df["weekofyear"] / 52)
    df["week_cos"] = np.cos(2 * np.pi * df["weekofyear"] / 52)
    df["is_month_start"] = df[DATE_COL].dt.is_month_start.astype(int)
    df["is_month_end"] = df[DATE_COL].dt.is_month_end.astype(int)
    return df


def add_business_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create promotion and store-level helper features."""
    df = df.copy()
    markdown_cols = [col for col in df.columns if col.startswith("MarkDown")]
    df["markdown_total"] = df[markdown_cols].sum(axis=1)
    df["has_markdown"] = (df["markdown_total"] > 0).astype(int)
    return df


def prepare_base_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Create all non-lag features that are known on the forecast date."""
    df = add_calendar_features(df)
    df = add_business_features(df)
    return df


def build_training_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """
    Build a supervised training table with lagged target features.

    Returns
    -------
    model_df : pd.DataFrame
        Training rows with lag features.
    numeric_features : list[str]
        Numeric features for modeling.
    categorical_features : list[str]
        Categorical features for modeling.
    """
    model_df = prepare_base_frame(df.copy())
    model_df = model_df.sort_values(GROUP_COLS + [DATE_COL]).reset_index(drop=True)

    grouped_target = model_df.groupby(GROUP_COLS)[TARGET_COL]

    for lag in LAG_FEATURES:
        model_df[f"lag_{lag}"] = grouped_target.shift(lag)

    for window in ROLLING_WINDOWS:
        model_df[f"rolling_mean_{window}"] = grouped_target.shift(1).rolling(window=window).mean()
        model_df[f"rolling_std_{window}"] = grouped_target.shift(1).rolling(window=window).std()

    # Require enough history for annual seasonal lag.
    model_df = model_df.dropna(subset=["lag_52"]).reset_index(drop=True)

    numeric_features = BASE_NUMERIC_FEATURES + [
        col for col in model_df.columns
        if col.startswith("lag_") or col.startswith("rolling_")
    ]
    categorical_features = BASE_CATEGORICAL_FEATURES

    return model_df, numeric_features, categorical_features


def get_history_sales_lookup(history_df: pd.DataFrame) -> dict[tuple[int, int], list[float]]:
    """
    Convert historical sales to a dictionary keyed by (Store, Dept).

    This structure makes recursive multi-step forecasting easier.
    """
    history_lookup = {}
    history_sorted = history_df.sort_values(GROUP_COLS + [DATE_COL])
    for key, group in history_sorted.groupby(GROUP_COLS):
        history_lookup[key] = group[TARGET_COL].tolist()
    return history_lookup


def compute_lag_values_from_history(history_values: list[float]) -> dict[str, float]:
    """
    Compute lag and rolling features from a list of historical sales values.
    """
    features = {}
    series = pd.Series(history_values, dtype=float)

    for lag in LAG_FEATURES:
        features[f"lag_{lag}"] = series.iloc[-lag] if len(series) >= lag else np.nan

    for window in ROLLING_WINDOWS:
        if len(series) >= window:
            features[f"rolling_mean_{window}"] = series.iloc[-window:].mean()
            features[f"rolling_std_{window}"] = series.iloc[-window:].std()
        else:
            features[f"rolling_mean_{window}"] = np.nan
            features[f"rolling_std_{window}"] = np.nan

    return features