"""Configurações centralizadas e constantes de reprodutibilidade do projeto."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"

RAW_DATASET_PATH = DATA_RAW_DIR / "Telco-Customer-Churn.csv"
DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

CHAMPION_MODEL_PATH = MODELS_DIR / "champion_model.joblib"
MODEL_COMPARISON_PATH = MODELS_DIR / "model_comparison.json"

RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
MODEL_VERSION = "1.0.0"

ID_COL = "customerID"
TARGET_COL = "Churn"

NUMERIC_FEATURES: list[str] = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ALL_INPUT_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
