"""Ingestão do dataset público IBM Telco Customer Churn."""

import urllib.request
from pathlib import Path

import pandas as pd

from src.config import DATASET_URL, RAW_DATASET_PATH


def download_dataset(
    url: str = DATASET_URL,
    output_path: Path = RAW_DATASET_PATH,
    force: bool = False,
) -> Path:
    """Baixa o CSV bruto caso ainda não exista localmente."""
    if output_path.exists() and not force:
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, output_path)
    return output_path


def load_raw_dataset(path: Path = RAW_DATASET_PATH) -> pd.DataFrame:
    """Carrega o CSV bruto validando a existência do arquivo."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset não encontrado em '{path}'. Execute download_dataset() primeiro."
        )
    return pd.read_csv(path)
