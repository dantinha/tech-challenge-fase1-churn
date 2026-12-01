"""Testes unitários para treinamento, validação cruzada e inferência de churn."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import ALL_INPUT_FEATURES, MODEL_VERSION
from src.data.preprocessing import clean_telco_dataframe, split_features_target
from src.models.predict import classify_risk_level, load_champion_model, predict_churn
from src.models.train import (
    build_model_pipeline,
    evaluate_on_holdout,
    evaluate_with_cv,
    get_candidate_models,
    select_champion,
    train_and_select_champion,
)


@pytest.fixture
def synthetic_dataset() -> pd.DataFrame:
    """Gera dataset sintético balanceado o bastante para testar CV e treino."""
    rng = np.random.default_rng(42)
    rows = []
    for idx in range(60):
        is_churn = idx % 3 == 0
        rows.append(
            {
                "customerID": f"CUST-{idx:04d}",
                "gender": "Female" if idx % 2 == 0 else "Male",
                "SeniorCitizen": int(idx % 5 == 0),
                "Partner": "No" if is_churn else "Yes",
                "Dependents": "No",
                "tenure": int(rng.integers(1, 10)) if is_churn else int(rng.integers(24, 72)),
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic" if is_churn else "DSL",
                "OnlineSecurity": "No" if is_churn else "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No" if is_churn else "Yes",
                "StreamingTV": "Yes" if is_churn else "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if is_churn else "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check" if is_churn else "Credit card (automatic)",
                "MonthlyCharges": (
                    float(rng.uniform(75, 110)) if is_churn else float(rng.uniform(25, 65))
                ),
                "TotalCharges": str(round(float(rng.uniform(100, 3000)), 2)) if idx != 0 else " ",
                "Churn": "Yes" if is_churn else "No",
            }
        )
    return pd.DataFrame(rows)


def test_get_candidate_models_contains_required_architectures() -> None:
    """Garante presença obrigatória de modelo linear, árvore e MLP."""
    models = get_candidate_models()
    assert set(models.keys()) == {"logistic_regression", "random_forest", "mlp_classifier"}


def test_evaluate_with_cv_and_holdout_return_valid_metrics(
    synthetic_dataset: pd.DataFrame,
) -> None:
    """Garante que CV e holdout calculam todas as métricas no intervalo [0, 1]."""
    cleaned = clean_telco_dataframe(synthetic_dataset)
    x_df, y_series = split_features_target(cleaned)
    pipeline = build_model_pipeline(get_candidate_models()["logistic_regression"])

    cv_metrics = evaluate_with_cv(pipeline, x_df, y_series, cv_folds=3)
    for key in ("cv_roc_auc", "cv_f1", "cv_recall", "cv_precision", "cv_accuracy"):
        assert 0.0 <= cv_metrics[key] <= 1.0

    pipeline.fit(x_df, y_series)
    holdout_metrics = evaluate_on_holdout(pipeline, x_df, y_series)
    for key in ("test_roc_auc", "test_f1", "test_recall", "test_precision", "test_accuracy"):
        assert 0.0 <= holdout_metrics[key] <= 1.0


def test_select_champion_picks_highest_roc_auc() -> None:
    """Garante seleção do modelo com maior ROC-AUC (e desempate por F1)."""
    results = [
        {"model_name": "logistic_regression", "cv_roc_auc": 0.80, "cv_f1": 0.60},
        {"model_name": "random_forest", "cv_roc_auc": 0.85, "cv_f1": 0.64},
        {"model_name": "mlp_classifier", "cv_roc_auc": 0.85, "cv_f1": 0.68},
    ]
    champion = select_champion(results)
    assert champion["model_name"] == "mlp_classifier"


@pytest.mark.parametrize(
    ("prob", "expected_tier"),
    [
        (0.0, "Baixo"),
        (0.34, "Baixo"),
        (0.35, "Médio"),
        (0.64, "Médio"),
        (0.65, "Alto"),
        (0.99, "Alto"),
    ],
)
def test_classify_risk_level_boundaries(prob: float, expected_tier: str) -> None:
    """Valida faixas operacionais de risco de churn."""
    assert classify_risk_level(prob) == expected_tier


def test_train_and_predict_end_to_end(
    synthetic_dataset: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Executa pipeline completo em diretório temporário e testa inferência do campeão."""
    raw_csv = tmp_path / "raw.csv"
    model_path = tmp_path / "champion.joblib"
    metrics_path = tmp_path / "metrics.json"
    synthetic_dataset.to_csv(raw_csv, index=False)

    summary = train_and_select_champion(
        dataset_path=raw_csv,
        model_output_path=model_path,
        metrics_output_path=metrics_path,
        cv_folds=3,
    )

    assert model_path.exists()
    assert metrics_path.exists()
    assert summary["champion_model"] in {
        "logistic_regression",
        "random_forest",
        "mlp_classifier",
    }

    loaded = load_champion_model(model_path)
    sample_payload = {
        col: synthetic_dataset.iloc[1][col] for col in ALL_INPUT_FEATURES
    }
    sample_payload["TotalCharges"] = 1194.0

    prediction = predict_churn(loaded, sample_payload)
    assert prediction["churn_prediction"] in {"Yes", "No"}
    assert 0.0 <= prediction["churn_probability"] <= 1.0
    assert prediction["risk_level"] in {"Baixo", "Médio", "Alto"}
    assert prediction["model_version"] == MODEL_VERSION


def test_load_champion_model_raises_when_missing(tmp_path: Path) -> None:
    """Garante erro explícito ao tentar carregar modelo inexistente."""
    with pytest.raises(FileNotFoundError):
        load_champion_model(tmp_path / "inexistente.joblib")
