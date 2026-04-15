from __future__ import annotations

import pandas as pd

from src.baseline import recursive_seasonal_naive
from src.config import FIGURES_DIR, MODEL_DIR, PROCESSED_DATA_DIR, TARGET_COL
from src.data import load_raw_data, merge_datasets, save_processed_data, summarize_dataset
from src.download_data import main as download_data_main
from src.evaluate import (
    compute_metrics,
    error_by_segment,
    recursive_model_forecast,
    run_backtest,
    run_baseline_backtest,
    split_train_valid_test,
)
from src.features import build_training_matrix
from src.modeling import build_linear_pipeline, build_tree_pipeline, save_model
from src.plots import (
    plot_error_by_segment,
    plot_forecast_vs_actual,
    plot_model_comparison,
    plot_scenario_comparison,
    plot_total_sales_trend,
)
from src.scenario import run_named_scenarios


def save_dataframe(df: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main() -> None:
    # --------------------------------------------------------------------------
    # 1. Download and merge data
    # --------------------------------------------------------------------------
    download_data_main(force=False)

    train_raw, features_raw, stores_raw = load_raw_data()
    full_df = merge_datasets(train_raw, features_raw, stores_raw)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    save_processed_data(full_df, PROCESSED_DATA_DIR / "merged_sales_data.csv")
    summary_df = summarize_dataset(full_df)
    save_dataframe(summary_df, PROCESSED_DATA_DIR / "dataset_summary.csv")

    # --------------------------------------------------------------------------
    # 2. Descriptive plots
    # --------------------------------------------------------------------------
    plot_total_sales_trend(full_df)

    # --------------------------------------------------------------------------
    # 3. Train / validation / test split
    # --------------------------------------------------------------------------
    train_df, valid_df, test_df = split_train_valid_test(full_df)
    train_valid_df = pd.concat([train_df, valid_df], ignore_index=True)

    # --------------------------------------------------------------------------
    # 4. Walk-forward validation
    # --------------------------------------------------------------------------
    baseline_metrics, _ = run_baseline_backtest(
        full_df=full_df,
        baseline_callable=recursive_seasonal_naive,
        model_name="seasonal_naive",
    )

    linear_metrics, _ = run_backtest(
        full_df=full_df,
        model_name="ridge_regression",
        model_builder=build_linear_pipeline,
    )

    tree_metrics, _ = run_backtest(
        full_df=full_df,
        model_name="hist_gradient_boosting",
        model_builder=build_tree_pipeline,
    )

    backtest_metrics = pd.concat(
        [baseline_metrics, linear_metrics, tree_metrics],
        ignore_index=True,
    )
    save_dataframe(backtest_metrics, PROCESSED_DATA_DIR / "backtest_metrics.csv")
    plot_model_comparison(backtest_metrics)

    # --------------------------------------------------------------------------
    # 5. Rank models by average WMAPE
    # Baseline is included for credibility, but the final deployment model is
    # chosen from the advanced models because scenario planning requires a model
    # that reacts to promotions and external drivers.
    # --------------------------------------------------------------------------
    model_rank = (
        backtest_metrics.groupby("model", as_index=False)["WMAPE"]
        .mean()
        .sort_values("WMAPE")
    )
    save_dataframe(model_rank, PROCESSED_DATA_DIR / "model_ranking.csv")

    advanced_rank = model_rank[model_rank["model"] != "seasonal_naive"].reset_index(drop=True)
    deployment_model_name = advanced_rank.iloc[0]["model"]
    print(f"Deployment model selected: {deployment_model_name}")

    # --------------------------------------------------------------------------
    # 6. Train final advanced model on train+validation
    # --------------------------------------------------------------------------
    train_matrix, numeric_features, categorical_features = build_training_matrix(train_valid_df)
    feature_cols = numeric_features + categorical_features

    if deployment_model_name == "ridge_regression":
        deployment_model = build_linear_pipeline(categorical_features, numeric_features)
        model_filename = "ridge_regression.joblib"
    else:
        deployment_model = build_tree_pipeline(categorical_features, numeric_features)
        model_filename = "hist_gradient_boosting.joblib"

    deployment_model.fit(train_matrix[feature_cols], train_matrix[TARGET_COL])
    save_model(deployment_model, model_filename)

    # --------------------------------------------------------------------------
    # 7. Final test evaluation
    # Compare the deployment model against the baseline on the held-out test set.
    # --------------------------------------------------------------------------
    baseline_test_predictions = recursive_seasonal_naive(
        history_df=train_valid_df,
        future_df=test_df,
    )
    baseline_test_metrics = compute_metrics(
        actual_df=test_df,
        pred_df=baseline_test_predictions,
        model_name="seasonal_naive",
    )

    deployment_test_predictions = recursive_model_forecast(
        model=deployment_model,
        history_df=train_valid_df,
        future_df=test_df,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )
    deployment_test_metrics = compute_metrics(
        actual_df=test_df,
        pred_df=deployment_test_predictions,
        model_name=deployment_model_name,
    )

    test_metrics = pd.concat([baseline_test_metrics, deployment_test_metrics], ignore_index=True)
    save_dataframe(test_metrics, PROCESSED_DATA_DIR / "test_metrics.csv")
    save_dataframe(deployment_test_predictions, PROCESSED_DATA_DIR / "test_predictions.csv")
    save_dataframe(baseline_test_predictions, PROCESSED_DATA_DIR / "baseline_test_predictions.csv")
    plot_forecast_vs_actual(test_df, deployment_test_predictions)

    # --------------------------------------------------------------------------
    # 8. Error analysis
    # --------------------------------------------------------------------------
    store_error = error_by_segment(test_df, deployment_test_predictions, "Store")
    dept_error = error_by_segment(test_df, deployment_test_predictions, "Dept")
    type_error = error_by_segment(test_df, deployment_test_predictions, "Type")
    holiday_error = error_by_segment(test_df, deployment_test_predictions, "holiday_name")

    save_dataframe(store_error, PROCESSED_DATA_DIR / "error_by_store.csv")
    save_dataframe(dept_error, PROCESSED_DATA_DIR / "error_by_dept.csv")
    save_dataframe(type_error, PROCESSED_DATA_DIR / "error_by_store_type.csv")
    save_dataframe(holiday_error, PROCESSED_DATA_DIR / "error_by_holiday_name.csv")

    plot_error_by_segment(store_error, "Store", "05_error_by_store.png")
    plot_error_by_segment(type_error, "Type", "06_error_by_store_type.png")

    # --------------------------------------------------------------------------
    # 9. Scenario planning
    # The held-out test horizon's driver values are used as a stand-in for future
    # planning inputs. In a real business, these inputs would come from planned
    # markdown calendars and finance assumptions.
    # --------------------------------------------------------------------------
    scenario_detail, scenario_summary = run_named_scenarios(
        model=deployment_model,
        history_df=train_valid_df,
        future_df=test_df.drop(columns=[TARGET_COL]),
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        target_stores=[1, 2, 3, 4, 5],
        target_depts=[1, 2, 3, 4, 5, 7, 8],
    )
    save_dataframe(scenario_detail, PROCESSED_DATA_DIR / "scenario_detail.csv")
    save_dataframe(scenario_summary, PROCESSED_DATA_DIR / "scenario_summary.csv")
    plot_scenario_comparison(scenario_summary)

    print("Project run complete. Check data/processed, models, and reports/figures.")


if __name__ == "__main__":
    main()