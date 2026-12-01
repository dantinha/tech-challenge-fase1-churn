"""Pré-processamento tabular e divisão estratificada para predição de churn."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_INPUT_FEATURES,
    CATEGORICAL_FEATURES,
    ID_COL,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    TARGET_COL,
    TEST_SIZE,
)


def clean_telco_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa e tipifica o DataFrame sem mutar o objeto original."""
    cleaned = df.copy(deep=True)

    if ID_COL in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=[ID_COL], keep="first")
    else:
        cleaned = cleaned.drop_duplicates()

    object_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in object_cols:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    if "TotalCharges" in cleaned.columns:
        cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")

    if "SeniorCitizen" in cleaned.columns:
        cleaned["SeniorCitizen"] = pd.to_numeric(
            cleaned["SeniorCitizen"], errors="coerce"
        ).fillna(0).astype(int)

    if "tenure" in cleaned.columns:
        cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="coerce")

    if "MonthlyCharges" in cleaned.columns:
        cleaned["MonthlyCharges"] = pd.to_numeric(
            cleaned["MonthlyCharges"], errors="coerce"
        )

    return cleaned.reset_index(drop=True)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa matriz de atributos X e vetor alvo binário y (1=Yes, 0=No)."""
    missing_cols = [col for col in ALL_INPUT_FEATURES if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Colunas obrigatórias ausentes no dataset: {missing_cols}")

    if TARGET_COL not in df.columns:
        raise ValueError(f"Coluna alvo '{TARGET_COL}' não encontrada no dataset.")

    x_df = df[ALL_INPUT_FEATURES].copy()
    y_series = (df[TARGET_COL].astype(str).str.strip().str.lower() == "yes").astype(int)
    return x_df, y_series


def split_train_test(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Executa limpeza e divisão estratificada reproduzível em treino e holdout."""
    cleaned = clean_telco_dataframe(df)
    x_df, y_series = split_features_target(cleaned)
    return train_test_split(
        x_df,
        y_series,
        test_size=test_size,
        stratify=y_series,
        random_state=random_state,
    )


def build_preprocessor() -> ColumnTransformer:
    """Constrói ColumnTransformer com imputação, escala numérica e One-Hot Encoding."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
