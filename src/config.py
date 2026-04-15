from pathlib import Path

# ------------------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ------------------------------------------------------------------------------
# Required raw files
# Download these manually from the official Kaggle competition page and place
# them inside data/raw/.
# ------------------------------------------------------------------------------
REQUIRED_RAW_FILES = [
    "train.csv",
    "features.csv",
    "stores.csv",
]

# ------------------------------------------------------------------------------
# Core columns
# ------------------------------------------------------------------------------
TARGET_COL = "Weekly_Sales"
DATE_COL = "Date"
GROUP_COLS = ["Store", "Dept"]

# ------------------------------------------------------------------------------
# Feature settings
# ------------------------------------------------------------------------------
LAG_FEATURES = [1, 4, 13, 52]
ROLLING_WINDOWS = [4, 13, 26]

BASE_NUMERIC_FEATURES = [
    "IsHoliday",
    "Size",
    "Temperature",
    "Fuel_Price",
    "MarkDown1",
    "MarkDown2",
    "MarkDown3",
    "MarkDown4",
    "MarkDown5",
    "CPI",
    "Unemployment",
    "year",
    "month",
    "quarter",
    "weekofyear",
    "week_sin",
    "week_cos",
    "is_month_start",
    "is_month_end",
    "markdown_total",
    "has_markdown",
    "markdown_missing_count",
]

BASE_CATEGORICAL_FEATURES = [
    "Store",
    "Dept",
    "Type",
    "holiday_name",
]

# ------------------------------------------------------------------------------
# Evaluation settings
# ------------------------------------------------------------------------------
VALID_WEEKS = 13
TEST_WEEKS = 13
BACKTEST_HORIZON = 4
BACKTEST_STEP = 4
N_BACKTEST_FOLDS = 3

RANDOM_STATE = 42