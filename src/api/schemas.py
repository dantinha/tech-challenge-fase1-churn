"""Esquemas Pydantic de entrada e saída para a API de inferência de churn."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerChurnInput(BaseModel):
    """Atributos brutos de um cliente de telecomunicações para inferência."""

    gender: Literal["Female", "Male"] = Field(..., description="Gênero do cliente")
    SeniorCitizen: Literal[0, 1] = Field(..., description="Indicador de cliente idoso (0 ou 1)")
    Partner: Literal["Yes", "No"] = Field(..., description="Possui cônjuge/parceiro")
    Dependents: Literal["Yes", "No"] = Field(..., description="Possui dependentes")
    tenure: int = Field(..., ge=0, le=120, description="Meses de permanência na operadora")
    PhoneService: Literal["Yes", "No"] = Field(..., description="Possui serviço de telefonia")
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(
        ..., description="Possui múltiplas linhas"
    )
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(
        ..., description="Tipo de serviço de internet"
    )
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Serviço de segurança online"
    )
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Serviço de backup online"
    )
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Proteção de dispositivo"
    )
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Suporte técnico dedicado"
    )
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Serviço de streaming de TV"
    )
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(
        ..., description="Serviço de streaming de filmes"
    )
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        ..., description="Tipo de contrato"
    )
    PaperlessBilling: Literal["Yes", "No"] = Field(..., description="Fatura digital")
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., description="Método de pagamento")
    MonthlyCharges: float = Field(..., ge=0.0, description="Valor da mensalidade (USD)")
    TotalCharges: float | None = Field(
        default=None, ge=0.0, description="Valor total acumulado cobrado (USD)"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )


class ChurnPredictionResponse(BaseModel):
    """Resposta estruturada com predição binária, probabilidade e faixa de risco."""

    churn_prediction: Literal["Yes", "No"]
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: Literal["Baixo", "Médio", "Alto"]
    model_version: str


class HealthResponse(BaseModel):
    """Resposta de saúde e disponibilidade do modelo em produção."""

    status: Literal["ok"]
    model_loaded: bool
    model_version: str
