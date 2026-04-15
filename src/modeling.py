from __future__ import annotations

import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import MODEL_DIR, RANDOM_STATE


def build_linear_pipeline(categorical_features: list[str], numeric_features: list[str]) -> Pipeline:
    """
    Linear benchmark with one-hot encoded categorical variables.
    This is easy to explain to recruiters and business stakeholders.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )
    return model


def build_tree_pipeline(categorical_features: list[str], numeric_features: list[str]) -> Pipeline:
    """
    Nonlinear model for richer interactions such as holiday x markdown x department.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    learning_rate=0.05,
                    max_depth=6,
                    max_iter=200,
                    min_samples_leaf=50,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    return model


def fit_model(model: Pipeline, train_df, feature_cols: list[str], target_col: str):
    """Fit a model using selected features."""
    model.fit(train_df[feature_cols], train_df[target_col])
    return model


def save_model(model, filename: str) -> Path:
    """Persist a fitted model to the models/ folder."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    output_path = MODEL_DIR / filename
    joblib.dump(model, output_path)
    return output_path