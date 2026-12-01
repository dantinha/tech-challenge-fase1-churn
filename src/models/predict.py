"""Inferência e classificação de faixa de risco usando o pipeline campeão."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import ALL_INPUT_FEATURES, CHAMPION_MODEL_PATH, MODEL_VERSION


def classify_risk_level(probability: float) -> str:
    """Converte probabilidade contínua de churn em faixa de risco acionável."""
    if probability < 0.35:
        return "Baixo"
    if probability < 0.65:
        return "Médio"
    return "Alto"


def load_champion_model(model_path: Path = CHAMPION_MODEL_PATH) -> Pipeline:
    """Carrega o pipeline Scikit-Learn serializado validando existência."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Modelo campeão não encontrado em '{model_path}'. "
            "Execute `python -m src.models.train` primeiro."
        )
    return joblib.load(model_path)


def predict_churn(
    model: Pipeline,
    payload: dict[str, Any] | pd.DataFrame,
) -> dict[str, Any]:
    """Executa predição de propensão de churn para um registro de cliente."""
    input_df = payload.copy() if isinstance(payload, pd.DataFrame) else pd.DataFrame([payload])
    ordered_df = input_df[ALL_INPUT_FEATURES]

    probability = float(model.predict_proba(ordered_df)[0, 1])
    predicted_label = int(model.predict(ordered_df)[0])

    return {
        "churn_prediction": "Yes" if predicted_label == 1 else "No",
        "churn_probability": round(probability, 4),
        "risk_level": classify_risk_level(probability),
        "model_version": MODEL_VERSION,
    }
