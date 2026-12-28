"""Testes unitários para ingestão e pré-processamento de dados."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.config import ALL_INPUT_FEATURES, NUMERIC_FEATURES, TARGET_COL
from src.data.ingest import download_dataset, load_raw_dataset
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
    duplicate = sample_raw_df.iloc[[0]].copy()
    duplicate["MonthlyCharges"] = 999.0
    df_with_dup = pd.concat([sample_raw_df, duplicate], ignore_index=True)
    cleaned = clean_telco_dataframe(df_with_dup)
    pd.testing.assert_frame_equal(cleaned, clean_telco_dataframe(sample_raw_df))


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
    assert set(x_train_1.index).isdisjoint(x_test_1.index)
    assert set(x_train_1.index) | set(x_test_1.index) == set(large_df.index)
    assert x_train_1.index.equals(y_train_1.index)
    assert x_test_1.index.equals(y_test_1.index)
    assert y_train_1.mean() == pytest.approx(0.4, abs=1 / len(y_train_1))
    assert y_test_1.mean() == pytest.approx(0.4, abs=1 / len(y_test_1))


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


@pytest.mark.parametrize("exists, force", [(False, False), (True, False), (True, True)])
def test_download_dataset_respects_cache_and_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exists: bool, force: bool
) -> None:
    output = tmp_path / "nested" / "raw.csv"
    if exists:
        output.parent.mkdir()
        output.write_text("cached", encoding="utf-8")

    def fake_download(url: str, destination: Path) -> None:
        assert destination.parent.is_dir()
        destination.write_text("downloaded", encoding="utf-8")

    downloader = Mock(side_effect=fake_download)
    monkeypatch.setattr("src.data.ingest.urllib.request.urlretrieve", downloader)
    url = "https://example.test/dataset.csv"
    assert download_dataset(url=url, output_path=output, force=force) == output
    if exists and not force:
        downloader.assert_not_called()
        assert output.read_text(encoding="utf-8") == "cached"
    else:
        downloader.assert_called_once_with(url, output)
        assert output.read_text(encoding="utf-8") == "downloaded"


def test_download_dataset_propagates_network_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloader = Mock(side_effect=OSError("download indisponível"))
    monkeypatch.setattr("src.data.ingest.urllib.request.urlretrieve", downloader)
    output = tmp_path / "raw.csv"
    with pytest.raises(OSError, match="download indisponível"):
        download_dataset(output_path=output)
    assert not output.exists()


def test_load_raw_dataset_reads_csv(tmp_path: Path, sample_raw_df: pd.DataFrame) -> None:
    path = tmp_path / "raw.csv"
    sample_raw_df.to_csv(path, index=False)
    pd.testing.assert_frame_equal(load_raw_dataset(path), sample_raw_df)


def test_clean_dataframe_without_id_strips_text_and_removes_duplicates() -> None:
    raw = pd.DataFrame(
        {
            "Contract": [" One year ", " One year ", " Two year "],
            "SeniorCitizen": ["1", "1", "invalid"],
            "tenure": ["12", "12", "invalid"],
            "MonthlyCharges": ["45.5", "45.5", "invalid"],
            "TotalCharges": ["546", "546", "invalid"],
        }
    )
    expected = pd.DataFrame(
        {
            "Contract": ["One year", "Two year"],
            "SeniorCitizen": [1, 0],
            "tenure": [12.0, np.nan],
            "MonthlyCharges": [45.5, np.nan],
            "TotalCharges": [546.0, np.nan],
        }
    )
    pd.testing.assert_frame_equal(clean_telco_dataframe(raw), expected)


def test_preprocessor_uses_only_training_statistics(sample_raw_df: pd.DataFrame) -> None:
    x_train, _ = split_features_target(clean_telco_dataframe(sample_raw_df))
    preprocessor = build_preprocessor().fit(x_train)
    holdout = x_train.iloc[[0]].copy()
    holdout[NUMERIC_FEATURES] = [0, 10000, 100000, np.nan]
    holdout["PaymentMethod"] = "Unseen payment"
    original = holdout.copy(deep=True)

    expected_train = x_train[NUMERIC_FEATURES].fillna(x_train[NUMERIC_FEATURES].median())
    expected_holdout = holdout[NUMERIC_FEATURES].fillna(x_train[NUMERIC_FEATURES].median())
    expected_scaled = (expected_holdout - expected_train.mean()) / expected_train.std(ddof=0)
    transformed = preprocessor.transform(holdout)
    np.testing.assert_allclose(transformed[:, : len(NUMERIC_FEATURES)], expected_scaled)
    pd.testing.assert_frame_equal(holdout, original)
    # Transformar o holdout não pode alterar a escala aprendida no treino.
    np.testing.assert_allclose(
        preprocessor.transform(x_train)[:, : len(NUMERIC_FEATURES)],
        (expected_train - expected_train.mean()) / expected_train.std(ddof=0),
    )
