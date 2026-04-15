from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.config import (
    BACKTEST_HORIZON,
    BACKTEST_STEP,
    DATE_COL,
    GROUP_COLS,
    N_BACKTEST_FOLDS,
    TARGET_COL,
    TEST_WEEKS,
    VALID_WEEKS,
)
from src.features import (
    build_training_matrix,
    compute_lag_values_from_history,
    get_history_sales_lookup,
    prepare_base_frame,
)


def mae(y_true, y_pred) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def wmape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denominator = np.sum(np.abs(y_true))
    if denominator == 0:
        return np.nan
    return float(np.sum(np.abs(y_true - y_pred)) / denominator * 100)


def holiday_weighted_mae(actual_df: pd.DataFrame, pred_df: pd.DataFrame) -> float:
    merged = actual_df.merge(pred_df, on=GROUP_COLS + [DATE_COL], how="left")
    weights = np.where(merged["IsHoliday"] == 1, 5, 1)
    return float(np.sum(weights * np.abs(merged[TARGET_COL] - merged["prediction"])) / np.sum(weights))


def compute_metrics(actual_df: pd.DataFrame, pred_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    merged = actual_df.merge(pred_df, on=GROUP_COLS + [DATE_COL], how="left")
    metrics = {
        "model": model_name,
        "MAE": mae(merged[TARGET_COL], merged["prediction"]),
        "RMSE": rmse(merged[TARGET_COL], merged["prediction"]),
        "MAPE": mape(merged[TARGET_COL], merged["prediction"]),
        "WMAPE": wmape(merged[TARGET_COL], merged["prediction"]),
        "Holiday_WMAE": holiday_weighted_mae(actual_df, pred_df),
    }
    return pd.DataFrame([metrics])


def split_train_valid_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data by weekly dates, not random rows.
    """
    unique_dates = sorted(df[DATE_COL].unique())
    test_dates = unique_dates[-TEST_WEEKS:]
    valid_dates = unique_dates[-(TEST_WEEKS + VALID_WEEKS):-TEST_WEEKS]
    train_dates = unique_dates[:-(TEST_WEEKS + VALID_WEEKS)]

    train_df = df[df[DATE_COL].isin(train_dates)].copy()
    valid_df = df[df[DATE_COL].isin(valid_dates)].copy()
    test_df = df[df[DATE_COL].isin(test_dates)].copy()

    return train_df, valid_df, test_df


def recursive_model_forecast(
    model,
    history_df: pd.DataFrame,
    future_df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    """
    Recursively generate multi-step forecasts for all store-department series.
    """
    history_lookup = get_history_sales_lookup(history_df)
    future_base = prepare_base_frame(future_df.copy())
    predictions = []
    feature_cols = numeric_features + categorical_features

    for forecast_date in sorted(future_base[DATE_COL].unique()):
        batch = future_base[future_base[DATE_COL] == forecast_date].copy()
        feature_rows = []

        for _, row in batch.iterrows():
            key = (row["Store"], row["Dept"])
            history_values = history_lookup.get(key, [])
            lag_values = compute_lag_values_from_history(history_values)

            row_features = row.to_dict()
            row_features.update(lag_values)
            feature_rows.append(row_features)

        X_batch = pd.DataFrame(feature_rows)

        for col in numeric_features:
            if col not in X_batch.columns:
                X_batch[col] = np.nan

        batch["prediction"] = np.clip(model.predict(X_batch[feature_cols]), 0, None)
        predictions.append(batch[GROUP_COLS + [DATE_COL, "prediction"]])

        for _, row in batch.iterrows():
            key = (row["Store"], row["Dept"])
            history_lookup.setdefault(key, []).append(float(row["prediction"]))

    return pd.concat(predictions, ignore_index=True)


def make_backtest_cutoffs(pretest_df: pd.DataFrame) -> list[pd.Timestamp]:
    """
    Create expanding-window cutoffs for walk-forward validation.
    """
    unique_dates = sorted(pretest_df[DATE_COL].unique())
    last_possible_idx = len(unique_dates) - BACKTEST_HORIZON - 1
    cutoffs = []
    idx = last_possible_idx

    while len(cutoffs) < N_BACKTEST_FOLDS and idx > 60:
        cutoffs.append(unique_dates[idx])
        idx -= BACKTEST_STEP

    return sorted(cutoffs)


def run_backtest(
    full_df: pd.DataFrame,
    model_name: str,
    model_builder,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run expanding-window backtesting for one ML model.
    """
    train_df, valid_df, test_df = split_train_valid_test(full_df)
    pretest_df = pd.concat([train_df, valid_df], ignore_index=True)
    cutoffs = make_backtest_cutoffs(pretest_df)

    fold_metrics = []
    all_predictions = []

    for fold_number, cutoff in enumerate(cutoffs, start=1):
        history_df = pretest_df[pretest_df[DATE_COL] <= cutoff].copy()

        future_dates = sorted(
            d for d in pretest_df[DATE_COL].unique() if d > cutoff
        )[:BACKTEST_HORIZON]
        future_df = pretest_df[pretest_df[DATE_COL].isin(future_dates)].copy()

        train_matrix, numeric_features, categorical_features = build_training_matrix(history_df)
        feature_cols = numeric_features + categorical_features

        model = model_builder(categorical_features, numeric_features)
        model.fit(train_matrix[feature_cols], train_matrix[TARGET_COL])

        pred_df = recursive_model_forecast(
            model=model,
            history_df=history_df,
            future_df=future_df,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )

        metrics = compute_metrics(future_df, pred_df, model_name)
        metrics["fold"] = fold_number
        metrics["cutoff_date"] = cutoff
        fold_metrics.append(metrics)

        merged_pred = future_df[GROUP_COLS + [DATE_COL, TARGET_COL]].merge(
            pred_df, on=GROUP_COLS + [DATE_COL], how="left"
        )
        merged_pred["model"] = model_name
        merged_pred["fold"] = fold_number
        all_predictions.append(merged_pred)

    return pd.concat(fold_metrics, ignore_index=True), pd.concat(all_predictions, ignore_index=True)


def run_baseline_backtest(full_df: pd.DataFrame, baseline_callable, model_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run walk-forward validation for the seasonal naive baseline.
    """
    train_df, valid_df, test_df = split_train_valid_test(full_df)
    pretest_df = pd.concat([train_df, valid_df], ignore_index=True)
    cutoffs = make_backtest_cutoffs(pretest_df)

    fold_metrics = []
    all_predictions = []

    for fold_number, cutoff in enumerate(cutoffs, start=1):
        history_df = pretest_df[pretest_df[DATE_COL] <= cutoff].copy()
        future_dates = sorted(
            d for d in pretest_df[DATE_COL].unique() if d > cutoff
        )[:BACKTEST_HORIZON]
        future_df = pretest_df[pretest_df[DATE_COL].isin(future_dates)].copy()

        pred_df = baseline_callable(history_df, future_df)
        metrics = compute_metrics(future_df, pred_df, model_name)
        metrics["fold"] = fold_number
        metrics["cutoff_date"] = cutoff
        fold_metrics.append(metrics)

        merged_pred = future_df[GROUP_COLS + [DATE_COL, TARGET_COL]].merge(
            pred_df, on=GROUP_COLS + [DATE_COL], how="left"
        )
        merged_pred["model"] = model_name
        merged_pred["fold"] = fold_number
        all_predictions.append(merged_pred)

    return pd.concat(fold_metrics, ignore_index=True), pd.concat(all_predictions, ignore_index=True)


def error_by_segment(actual_df: pd.DataFrame, pred_df: pd.DataFrame, segment_col: str) -> pd.DataFrame:
    """
    Summarize WMAPE by store, department, or store type.
    """
    merged = actual_df.merge(pred_df, on=GROUP_COLS + [DATE_COL], how="left")
    grouped = (
        merged.groupby(segment_col)
        .apply(lambda x: wmape(x[TARGET_COL], x["prediction"]))
        .reset_index(name="WMAPE")
        .sort_values("WMAPE", ascending=False)
    )
    return grouped