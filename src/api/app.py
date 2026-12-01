"""Aplicação FastAPI para inferência de propensão de churn em telecomunicações."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status

from src.api.schemas import ChurnPredictionResponse, CustomerChurnInput, HealthResponse
from src.config import CHAMPION_MODEL_PATH, MODEL_VERSION
from src.models.predict import load_champion_model, predict_churn


def create_app(
    model_path: Path = CHAMPION_MODEL_PATH,
    model_override: Any | None = None,
) -> FastAPI:
    """Fábrica da aplicação FastAPI facilitando testes isolados e produção."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if model_override is not None:
            application.state.model = model_override
        elif model_path.exists():
            application.state.model = load_champion_model(model_path)
        else:
            application.state.model = None
        yield
        application.state.model = None

    application = FastAPI(
        title="Telco Churn Prediction API",
        description=(
            "API REST para predição de propensão de cancelamento (Churn) "
            "desenvolvida para o Tech Challenge Fase 1 (FIAP Pós Tech)."
        ),
        version=MODEL_VERSION,
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse, tags=["Monitoramento"])
    def health_check(request: Request) -> HealthResponse:
        """Verifica se a API está operacional e se o pipeline campeão foi carregado."""
        model = getattr(request.app.state, "model", None)
        return HealthResponse(
            status="ok",
            model_loaded=model is not None,
            model_version=MODEL_VERSION,
        )

    @application.post(
        "/predict",
        response_model=ChurnPredictionResponse,
        tags=["Inferência"],
    )
    def predict(
        payload: CustomerChurnInput,
        request: Request,
    ) -> ChurnPredictionResponse:
        """Calcula a probabilidade e faixa de risco de churn para um cliente."""
        model = getattr(request.app.state, "model", None)
        if model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Modelo campeão ainda não carregado para inferência.",
            )

        result = predict_churn(model, payload.model_dump())
        return ChurnPredictionResponse(**result)

    return application


app = create_app()
