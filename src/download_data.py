from pathlib import Path

from src.config import RAW_DATA_DIR, REQUIRED_RAW_FILES


KAGGLE_COMPETITION_URL = "https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/data"


def ensure_directories() -> None:
    """Create required folders if they do not exist."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


def find_missing_files() -> list[str]:
    """Return a list of required raw files that are not present."""
    missing = []
    for filename in REQUIRED_RAW_FILES:
        if not (RAW_DATA_DIR / filename).exists():
            missing.append(filename)
    return missing


def print_manual_download_instructions(missing_files: list[str]) -> None:
    """Show beginner-friendly instructions for manual dataset placement."""
    print("\nMissing required raw files:")
    for filename in missing_files:
        print(f" - {filename}")

    print("\nHow to fix this:")
    print("1. Open the official Kaggle competition data page:")
    print(f"   {KAGGLE_COMPETITION_URL}")
    print("2. Sign in to Kaggle if needed and accept the competition rules.")
    print("3. Download these files:")
    print("   - train.csv")
    print("   - features.csv")
    print("   - stores.csv")
    print(f"4. Place them inside this folder:\n   {RAW_DATA_DIR}")
    print("5. Re-run: python -m src.train\n")


def main() -> None:
    """
    Validate that the official raw dataset files are present locally.

    This project intentionally avoids downloading raw data from another
    person's GitHub mirror. The raw files should come from the official
    Kaggle competition source and then be placed in data/raw/.
    """
    ensure_directories()
    missing_files = find_missing_files()

    if not missing_files:
        print("All required raw files are present.")
        for filename in REQUIRED_RAW_FILES:
            print(f" - {RAW_DATA_DIR / filename}")
        return

    print_manual_download_instructions(missing_files)


if __name__ == "__main__":
    main()