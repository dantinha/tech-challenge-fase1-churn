"""Testes unitários e de integração para a API REST FastAPI."""

from collections.abc import Generator
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.config import ALL_INPUT_FEATURES, MODEL_VERSION
from src.models.train import build_model_pipeline, get_candidate_models


@pytest.fixture
def valid_customer_payload() -> dict[str, Any]:
    """Payload válido de cliente com alto risco de churn."""
    return {
        "gender": "Female",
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
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.5,
        "TotalCharges": 191.0,
    }


@pytest.fixture(scope="module")
def fitted_dummy_model():
    """Treina pipeline rápido em memória para isolar testes da API de I/O em disco."""
    rows = [
        {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 1,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 95.0,
            "TotalCharges": 95.0,
        },
        {
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "tenure": 60,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Credit card (automatic)",
            "MonthlyCharges": 45.0,
            "TotalCharges": 2700.0,
        },
    ] * 5
    x_df = pd.DataFrame(rows)[ALL_INPUT_FEATURES]
    y_series = pd.Series([1, 0] * 5)
    pipeline = build_model_pipeline(get_candidate_models()["logistic_regression"])
    pipeline.fit(x_df, y_series)
    return pipeline


@pytest.fixture
def client_with_model(fitted_dummy_model: Any) -> Generator[TestClient, None, None]:
    """Cria TestClient com modelo carregado em app.state."""
    from src.api.app import create_app

    app = create_app(model_override=fitted_dummy_model)
    with TestClient(app) as client:
        yield client


def test_health_endpoint_returns_ok_and_model_loaded(
    client_with_model: TestClient,
) -> None:
    """Garante que /health retorna status 200 e indica modelo pronto."""
    response = client_with_model.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == MODEL_VERSION


def test_predict_endpoint_returns_valid_churn_propensity(
    client_with_model: TestClient,
    valid_customer_payload: dict[str, Any],
) -> None:
    """Garante que /predict retorna predição, probabilidade, risco e versão."""
    response = client_with_model.post("/predict", json=valid_customer_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["churn_prediction"] in {"Yes", "No"}
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_level"] in {"Baixo", "Médio", "Alto"}
    assert body["model_version"] == MODEL_VERSION


def test_predict_endpoint_accepts_null_total_charges(
    client_with_model: TestClient,
    valid_customer_payload: dict[str, Any],
) -> None:
    """Garante que clientes novos com TotalCharges nulo são imputados pelo pipeline."""
    payload = {**valid_customer_payload, "tenure": 0, "TotalCharges": None}
    response = client_with_model.post("/predict", json=payload)
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gender", "Unknown"),
        ("SeniorCitizen", 2),
        ("Partner", "Maybe"),
        ("Dependents", "Maybe"),
        ("tenure", -1),
        ("tenure", 121),
        ("tenure", 1.5),
        ("PhoneService", "Maybe"),
        ("MultipleLines", "Maybe"),
        ("InternetService", "Cable"),
        ("OnlineSecurity", "Maybe"),
        ("OnlineBackup", "Maybe"),
        ("DeviceProtection", "Maybe"),
        ("TechSupport", "Maybe"),
        ("StreamingTV", "Maybe"),
        ("StreamingMovies", "Maybe"),
        ("Contract", "Lifetime"),
        ("PaperlessBilling", "Maybe"),
        ("PaymentMethod", "Cash"),
        ("MonthlyCharges", -0.01),
        ("TotalCharges", -0.01),
    ],
)
def test_predict_endpoint_rejects_invalid_payload(
    client_with_model: TestClient,
    valid_customer_payload: dict[str, Any],
    field: str,
    value: Any,
) -> None:
    """Garante retorno 422 do Pydantic para campos inválidos ou negativos."""
    invalid_payload = {**valid_customer_payload, field: value}
    response = client_with_model.post("/predict", json=invalid_payload)
    assert response.status_code == 422
    assert any(error["loc"] == ["body", field] for error in response.json()["detail"])


@pytest.mark.parametrize("field", [name for name in ALL_INPUT_FEATURES if name != "TotalCharges"])
def test_predict_rejects_missing_required_field(
    client_with_model: TestClient,
    valid_customer_payload: dict[str, Any],
    field: str,
) -> None:
    payload = valid_customer_payload.copy()
    del payload[field]
    response = client_with_model.post("/predict", json=payload)
    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["type"] == "missing"
    assert error["loc"] == ["body", field]


@pytest.mark.parametrize("tenure", [0, 120])
def test_predict_accepts_numeric_boundaries_and_omitted_total_charges(
    client_with_model: TestClient,
    valid_customer_payload: dict[str, Any],
    tenure: int,
) -> None:
    payload = {**valid_customer_payload, "tenure": tenure, "MonthlyCharges": 0.0}
    del payload["TotalCharges"]
    response = client_with_model.post("/predict", json=payload)
    assert response.status_code == 200
    assert 0.0 <= response.json()["churn_probability"] <= 1.0


def test_lifespan_loads_saved_pipeline_and_clears_model(
    tmp_path: Path,
    fitted_dummy_model: Any,
    valid_customer_payload: dict[str, Any],
) -> None:
    from src.api.app import create_app

    model_path = tmp_path / "champion.joblib"
    joblib.dump(fitted_dummy_model, model_path)
    app = create_app(model_path=model_path)
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is True
        response = client.post("/predict", json=valid_customer_payload)
        expected_probability = fitted_dummy_model.predict_proba(
            pd.DataFrame([valid_customer_payload])[ALL_INPUT_FEATURES]
        )[0, 1]
        assert response.status_code == 200
        assert response.json()["churn_probability"] == round(expected_probability, 4)
    assert app.state.model is None


def test_predict_returns_503_when_model_not_loaded(
    tmp_path: Any,
    valid_customer_payload: dict[str, Any],
) -> None:
    """Garante retorno 503 se o artefato de modelo estiver ausente."""
    from src.api.app import create_app

    app = create_app(model_path=tmp_path / "missing.joblib")
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["model_loaded"] is False

        pred_resp = client.post("/predict", json=valid_customer_payload)
        assert pred_resp.status_code == 503
