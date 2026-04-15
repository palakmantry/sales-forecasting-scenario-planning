from __future__ import annotations

import pandas as pd

from src.config import DATE_COL, GROUP_COLS
from src.evaluate import recursive_model_forecast


def apply_markdown_scenario(
    future_df: pd.DataFrame,
    markdown_multiplier: float = 1.0,
    target_stores: list[int] | None = None,
    target_depts: list[int] | None = None,
    unemployment_shift: float = 0.0,
) -> pd.DataFrame:
    """
    Create a scenario version of the future frame.

    Parameters
    ----------
    markdown_multiplier : float
        1.0 = unchanged, 1.2 = +20% markdown intensity, 0.8 = lighter markdown plan.
    target_stores : list[int] | None
        Optional subset of stores to modify.
    target_depts : list[int] | None
        Optional subset of departments to modify.
    unemployment_shift : float
        Small macro stress adjustment for sensitivity analysis.
    """
    scenario_df = future_df.copy()
    markdown_cols = [col for col in scenario_df.columns if col.startswith("MarkDown")]

    mask = pd.Series(True, index=scenario_df.index)
    if target_stores is not None:
        mask &= scenario_df["Store"].isin(target_stores)
    if target_depts is not None:
        mask &= scenario_df["Dept"].isin(target_depts)

    scenario_df.loc[mask, markdown_cols] = scenario_df.loc[mask, markdown_cols] * markdown_multiplier
    scenario_df["Unemployment"] = scenario_df["Unemployment"] + unemployment_shift
    return scenario_df


def run_named_scenarios(
    model,
    history_df: pd.DataFrame,
    future_df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    target_stores: list[int] | None = None,
    target_depts: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run three business-friendly scenarios:
    - base_plan
    - promo_push
    - cautious_macro
    """
    scenario_frames = {
        "base_plan": future_df.copy(),
        "promo_push": apply_markdown_scenario(
            future_df=future_df,
            markdown_multiplier=1.20,
            target_stores=target_stores,
            target_depts=target_depts,
            unemployment_shift=0.0,
        ),
        "cautious_macro": apply_markdown_scenario(
            future_df=future_df,
            markdown_multiplier=0.90,
            target_stores=target_stores,
            target_depts=target_depts,
            unemployment_shift=0.20,
        ),
    }

    detailed_outputs = []
    summary_rows = []

    for scenario_name, scenario_future in scenario_frames.items():
        pred_df = recursive_model_forecast(
            model=model,
            history_df=history_df,
            future_df=scenario_future,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )
        merged = scenario_future[GROUP_COLS + [DATE_COL]].merge(
            pred_df, on=GROUP_COLS + [DATE_COL], how="left"
        )
        merged["scenario"] = scenario_name
        detailed_outputs.append(merged)

        summary_rows.append(
            {
                "scenario": scenario_name,
                "forecast_total_sales": merged["prediction"].sum(),
                "forecast_avg_weekly_sales": merged.groupby(DATE_COL)["prediction"].sum().mean(),
            }
        )

    detailed_df = pd.concat(detailed_outputs, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows).sort_values("forecast_total_sales", ascending=False)
    return detailed_df, summary_df