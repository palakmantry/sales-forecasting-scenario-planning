from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATE_COL, GROUP_COLS
from src.features import get_history_sales_lookup, prepare_base_frame


def seasonal_naive_prediction(history_values: list[float]) -> float:
    """
    Simple and credible baseline:
    1. Use same week last year when available.
    2. Otherwise use recent 4-week average.
    3. Otherwise use latest observation.
    """
    if len(history_values) >= 52:
        return max(0.0, history_values[-52])
    if len(history_values) >= 4:
        return max(0.0, float(np.mean(history_values[-4:])))
    if len(history_values) >= 1:
        return max(0.0, float(history_values[-1]))
    return 0.0


def recursive_seasonal_naive(
    history_df: pd.DataFrame,
    future_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Recursively predict an entire future horizon using the seasonal naive rule.
    """
    history_lookup = get_history_sales_lookup(history_df)
    future_df = prepare_base_frame(future_df.copy())
    predictions = []

    for forecast_date in sorted(future_df[DATE_COL].unique()):
        batch = future_df[future_df[DATE_COL] == forecast_date].copy()

        batch_preds = []
        for _, row in batch.iterrows():
            key = (row["Store"], row["Dept"])
            history_values = history_lookup.get(key, [])
            pred = seasonal_naive_prediction(history_values)
            batch_preds.append(pred)
            history_lookup.setdefault(key, []).append(pred)

        batch["prediction"] = batch_preds
        predictions.append(batch[GROUP_COLS + [DATE_COL, "prediction"]])

    return pd.concat(predictions, ignore_index=True)