"""Treinamento, validação cruzada e seleção do modelo campeão de churn."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.config import (
    CHAMPION_MODEL_PATH,
    CV_FOLDS,
    MODEL_COMPARISON_PATH,
    MODEL_VERSION,
    RANDOM_SEED,
    RAW_DATASET_PATH,
    TEST_SIZE,
)
from src.data.ingest import download_dataset, load_raw_dataset
from src.data.preprocessing import build_preprocessor, split_train_test


def get_candidate_models(random_state: int = RANDOM_SEED) -> dict[str, BaseEstimator]:
    """Retorna os três paradigmas exigidos: linear, ensemble de árvores e MLP."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "mlp_classifier": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=300,
            early_stopping=True,
            random_state=random_state,
        ),
    }


def build_model_pipeline(estimator: BaseEstimator) -> Pipeline:
    """Encapsula pré-processador e classificador em um único Pipeline Scikit-Learn."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", clone(estimator)),
        ]
    )


def evaluate_with_cv(
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_SEED,
) -> dict[str, float]:
    """Aplica validação cruzada estratificada e retorna métricas médias."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "accuracy": "accuracy",
    }
    scores = cross_validate(pipeline, x_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    return {
        "cv_roc_auc": round(float(scores["test_roc_auc"].mean()), 4),
        "cv_roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
        "cv_f1": round(float(scores["test_f1"].mean()), 4),
        "cv_recall": round(float(scores["test_recall"].mean()), 4),
        "cv_precision": round(float(scores["test_precision"].mean()), 4),
        "cv_accuracy": round(float(scores["test_accuracy"].mean()), 4),
    }


def evaluate_on_holdout(
    fitted_pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Avalia o modelo ajustado no conjunto holdout intocado."""
    y_pred = fitted_pipeline.predict(x_test)
    y_proba = fitted_pipeline.predict_proba(x_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    return {
        "test_roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def select_champion(
    results: list[dict[str, Any]],
    primary_metric: str = "cv_roc_auc",
) -> dict[str, Any]:
    """Seleciona o modelo campeão por maior ROC-AUC em CV (desempate por F1 em CV)."""
    if not results:
        raise ValueError("Lista de resultados vazia para seleção de campeão.")
    return max(results, key=lambda item: (item[primary_metric], item["cv_f1"]))


def train_and_select_champion(
    dataset_path: Path = RAW_DATASET_PATH,
    model_output_path: Path = CHAMPION_MODEL_PATH,
    metrics_output_path: Path = MODEL_COMPARISON_PATH,
    cv_folds: int = CV_FOLDS,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Executa treino completo, benchmark comparativo e salva o modelo campeão."""
    if not dataset_path.exists():
        download_dataset(output_path=dataset_path)

    raw_df = load_raw_dataset(dataset_path)
    x_train, x_test, y_train, y_test = split_train_test(
        raw_df, test_size=test_size, random_state=random_state
    )

    candidates = get_candidate_models(random_state=random_state)
    comparison_results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for model_name, estimator in candidates.items():
        pipeline = build_model_pipeline(estimator)
        cv_metrics = evaluate_with_cv(
            pipeline, x_train, y_train, cv_folds=cv_folds, random_state=random_state
        )
        pipeline.fit(x_train, y_train)
        holdout_metrics = evaluate_on_holdout(pipeline, x_test, y_test)

        fitted_pipelines[model_name] = pipeline
        comparison_results.append(
            {
                "model_name": model_name,
                **cv_metrics,
                **holdout_metrics,
            }
        )

    champion_entry = select_champion(comparison_results)
    champion_name = champion_entry["model_name"]
    champion_pipeline = fitted_pipelines[champion_name]

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(champion_pipeline, model_output_path)

    summary = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "random_seed": random_state,
        "cv_folds": cv_folds,
        "train_samples": len(x_train),
        "test_samples": len(x_test),
        "churn_rate_train": round(float(y_train.mean()), 4),
        "churn_rate_test": round(float(y_test.mean()), 4),
        "champion_model": champion_name,
        "champion_metrics": champion_entry,
        "models_comparison": comparison_results,
    }
    metrics_output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    report = train_and_select_champion()
    print(f"Modelo campeão: {report['champion_model']}")
    for row in report["models_comparison"]:
        print(
            f"- {row['model_name']}: "
            f"CV ROC-AUC={row['cv_roc_auc']:.4f}, "
            f"Test ROC-AUC={row['test_roc_auc']:.4f}, "
            f"Test F1={row['test_f1']:.4f}, "
            f"Test Recall={row['test_recall']:.4f}"
        )
