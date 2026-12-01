"""Testes unitários para ingestão e pré-processamento de dados."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import ALL_INPUT_FEATURES, TARGET_COL
from src.data.ingest import load_raw_dataset
from src.data.preprocessing import (
    build_preprocessor,
    clean_telco_dataframe,
    split_features_target,
    split_train_test,
)


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """DataFrame sintético simulando registros brutos do IBM Telco Churn."""
    return pd.DataFrame(
        [
            {
                "customerID": "0001-A",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": " ",
                "Churn": "No",
            },
            {
                "customerID": "0002-B",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "Yes",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 99.50,
                "TotalCharges": "1194.0",
                "Churn": "Yes",
            },
            {
                "customerID": "0003-C",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 48,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 20.00,
                "TotalCharges": "960.0",
                "Churn": "No",
            },
            {
                "customerID": "0004-D",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 70.00,
                "TotalCharges": "140.0",
                "Churn": "Yes",
            },
            {
                "customerID": "0005-E",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 24,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 65.00,
                "TotalCharges": "1560.0",
                "Churn": "No",
            },
        ]
    )


def test_clean_telco_dataframe_does_not_mutate_input(sample_raw_df: pd.DataFrame) -> None:
    """Garante imutabilidade e conversão correta de TotalCharges com espaço em branco."""
    original_copy = sample_raw_df.copy(deep=True)
    cleaned = clean_telco_dataframe(sample_raw_df)

    pd.testing.assert_frame_equal(sample_raw_df, original_copy)
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert np.isnan(cleaned.loc[0, "TotalCharges"])
    assert cleaned.loc[1, "TotalCharges"] == pytest.approx(1194.0)


def test_clean_telco_dataframe_removes_duplicate_customer_ids(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Garante remoção de IDs duplicados preservando primeiro registro."""
    df_with_dup = pd.concat([sample_raw_df, sample_raw_df.iloc[[0]]], ignore_index=True)
    cleaned = clean_telco_dataframe(df_with_dup)
    assert len(cleaned) == len(sample_raw_df)


def test_split_features_target_returns_expected_columns_and_binary_y(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Garante separação X/y com alvo binário 0/1 e todas as features esperadas."""
    cleaned = clean_telco_dataframe(sample_raw_df)
    x_df, y_series = split_features_target(cleaned)

    assert list(x_df.columns) == ALL_INPUT_FEATURES
    assert TARGET_COL not in x_df.columns
    assert set(y_series.unique()) == {0, 1}
    assert y_series.tolist() == [0, 1, 0, 1, 0]


def test_split_train_test_is_stratified_and_reproducible(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Garante divisão estratificada e reproduzível com seed fixada."""
    large_df = pd.concat([sample_raw_df] * 4, ignore_index=True)
    large_df["customerID"] = [f"CUST-{i}" for i in range(len(large_df))]
    x_train_1, x_test_1, y_train_1, y_test_1 = split_train_test(large_df, test_size=0.2)
    x_train_2, x_test_2, y_train_2, y_test_2 = split_train_test(large_df, test_size=0.2)

    pd.testing.assert_frame_equal(x_train_1, x_train_2)
    pd.testing.assert_frame_equal(x_test_1, x_test_2)
    pd.testing.assert_series_equal(y_train_1, y_train_2)
    pd.testing.assert_series_equal(y_test_1, y_test_2)
    assert len(x_test_1) == 4
    assert len(x_train_1) == 16


def test_split_features_target_raises_on_missing_columns(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Garante erro explícito quando faltam colunas de entrada ou alvo."""
    with pytest.raises(ValueError, match="Colunas obrigatórias"):
        split_features_target(sample_raw_df.drop(columns=["tenure"]))

    with pytest.raises(ValueError, match="Coluna alvo"):
        split_features_target(sample_raw_df.drop(columns=[TARGET_COL]))


def test_build_preprocessor_handles_missing_and_unseen_categories(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Garante que o ColumnTransformer imputa NaNs numéricos e ignora categorias inéditas."""
    cleaned = clean_telco_dataframe(sample_raw_df)
    x_df, _ = split_features_target(cleaned)
    preprocessor = build_preprocessor()

    transformed = preprocessor.fit_transform(x_df)
    assert not np.isnan(transformed).any()

    unseen_row = x_df.iloc[[0]].copy()
    unseen_row["PaymentMethod"] = "Pix Instantâneo"
    transformed_unseen = preprocessor.transform(unseen_row)
    assert transformed_unseen.shape[1] == transformed.shape[1]
    assert not np.isnan(transformed_unseen).any()


def test_load_raw_dataset_raises_on_missing_file(tmp_path: Path) -> None:
    """Garante erro explícito quando o CSV não existe no caminho informado."""
    missing = tmp_path / "nao_existe.csv"
    with pytest.raises(FileNotFoundError):
        load_raw_dataset(missing)
