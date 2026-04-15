from __future__ import annotations

import pandas as pd

from src.config import DATE_COL, RAW_DATA_DIR, TARGET_COL


HOLIDAY_MAP = {
    "2010-02-12": "Super Bowl",
    "2011-02-11": "Super Bowl",
    "2012-02-10": "Super Bowl",
    "2013-02-08": "Super Bowl",
    "2010-09-10": "Labor Day",
    "2011-09-09": "Labor Day",
    "2012-09-07": "Labor Day",
    "2013-09-06": "Labor Day",
    "2010-11-26": "Thanksgiving",
    "2011-11-25": "Thanksgiving",
    "2012-11-23": "Thanksgiving",
    "2013-11-29": "Thanksgiving",
    "2010-12-31": "Christmas",
    "2011-12-30": "Christmas",
    "2012-12-28": "Christmas",
    "2013-12-27": "Christmas",
}


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, features, and stores CSV files from data/raw."""
    train = pd.read_csv(RAW_DATA_DIR / "train.csv", parse_dates=[DATE_COL])
    features = pd.read_csv(RAW_DATA_DIR / "features.csv", parse_dates=[DATE_COL])
    stores = pd.read_csv(RAW_DATA_DIR / "stores.csv")
    return train, features, stores


def add_holiday_name(df: pd.DataFrame) -> pd.DataFrame:
    """Map known holiday weeks to readable names."""
    df = df.copy()
    df["holiday_name"] = df[DATE_COL].dt.strftime("%Y-%m-%d").map(HOLIDAY_MAP).fillna("Non-Holiday")
    return df


def clean_merged_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Light cleaning for the merged modeling table.

    Notes
    -----
    - MarkDown columns contain many missing values historically; in this project
      we treat missing markdowns as 0 and keep a missing-count indicator.
    - Some weekly sales are negative in the source data because returns can exceed
      sales for a week. We keep them for realism.
    """
    df = df.copy()

    markdown_cols = [col for col in df.columns if col.startswith("MarkDown")]
    df["markdown_missing_count"] = df[markdown_cols].isna().sum(axis=1)
    df[markdown_cols] = df[markdown_cols].fillna(0)

    df["IsHoliday"] = df["IsHoliday"].astype(int)
    df["Type"] = df["Type"].astype(str)

    numeric_fill_zero = ["CPI", "Unemployment", "Temperature", "Fuel_Price"]
    for col in numeric_fill_zero:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    return df


def merge_datasets(
    train: pd.DataFrame,
    features: pd.DataFrame,
    stores: pd.DataFrame,
) -> pd.DataFrame:
    """Merge train + features + stores into one modeling table."""
    df = train.merge(features, on=["Store", DATE_COL, "IsHoliday"], how="left")
    df = df.merge(stores, on="Store", how="left")
    df = add_holiday_name(df)
    df = clean_merged_data(df)
    df = df.sort_values(["Store", "Dept", DATE_COL]).reset_index(drop=True)
    return df


def save_processed_data(df: pd.DataFrame, output_path) -> None:
    """Save the merged dataset to CSV."""
    df.to_csv(output_path, index=False)


def load_processed_data(path) -> pd.DataFrame:
    """Load processed data from CSV."""
    return pd.read_csv(path, parse_dates=[DATE_COL])


def summarize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Return simple summary stats for logging or README reporting."""
    summary = {
        "rows": [len(df)],
        "stores": [df["Store"].nunique()],
        "departments": [df["Dept"].nunique()],
        "date_min": [df[DATE_COL].min()],
        "date_max": [df[DATE_COL].max()],
        "total_sales": [df[TARGET_COL].sum()],
    }
    return pd.DataFrame(summary)