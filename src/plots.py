from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from src.config import DATE_COL, FIGURES_DIR, GROUP_COLS, TARGET_COL


def save_figure(fig, filename: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_total_sales_trend(df: pd.DataFrame) -> None:
    weekly = df.groupby(DATE_COL)[TARGET_COL].sum().reset_index()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(weekly[DATE_COL], weekly[TARGET_COL])
    ax.set_title("Total Weekly Sales Trend")
    ax.set_xlabel("Date")
    ax.set_ylabel("Weekly Sales")
    save_figure(fig, "01_total_weekly_sales_trend.png")


def plot_model_comparison(metrics_df: pd.DataFrame) -> None:
    avg_metrics = metrics_df.groupby("model", as_index=False)["WMAPE"].mean().sort_values("WMAPE")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(avg_metrics["model"], avg_metrics["WMAPE"])
    ax.set_title("Average Backtest WMAPE by Model")
    ax.set_xlabel("Model")
    ax.set_ylabel("WMAPE (%)")
    save_figure(fig, "02_model_comparison_wmape.png")


def plot_forecast_vs_actual(actual_df: pd.DataFrame, pred_df: pd.DataFrame, filename: str = "03_test_forecast_vs_actual.png") -> None:
    merged = actual_df.merge(pred_df, on=GROUP_COLS + [DATE_COL], how="left")
    plot_df = (
        merged.groupby(DATE_COL)[[TARGET_COL, "prediction"]]
        .sum()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(plot_df[DATE_COL], plot_df[TARGET_COL], label="Actual")
    ax.plot(plot_df[DATE_COL], plot_df["prediction"], label="Forecast")
    ax.set_title("Test Period: Actual vs Forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Weekly Sales")
    ax.legend()
    save_figure(fig, filename)


def plot_error_by_segment(segment_df: pd.DataFrame, segment_name: str, filename: str) -> None:
    plot_df = segment_df.head(15).copy()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(plot_df[segment_name].astype(str), plot_df["WMAPE"])
    ax.set_title(f"Top 15 Highest Error {segment_name} Segments")
    ax.set_xlabel(segment_name)
    ax.set_ylabel("WMAPE (%)")
    ax.tick_params(axis="x", rotation=90)
    save_figure(fig, filename)


def plot_scenario_comparison(summary_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(summary_df["scenario"], summary_df["forecast_total_sales"])
    ax.set_title("Scenario Planning: Forecasted Total Sales by Scenario")
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Forecast Total Sales")
    save_figure(fig, "04_scenario_comparison.png")