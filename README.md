# 📡 Telco Customer Churn — Pipeline Preditivo & API REST

[![CI - Lint, Tests and Docker Validation](https://github.com/dantinha/tech-challenge-fase1-churn/actions/workflows/ci.yml/badge.svg)](https://github.com/dantinha/tech-challenge-fase1-churn/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-orange.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688.svg)

Projeto desenvolvido para o **Tech Challenge da Fase 1 — Pós Tech FIAP**, entregando um pipeline completo de Machine Learning clássico para predição de cancelamento de clientes (*Churn*) em telecomunicações, desde a análise exploratória até o modelo empacotado em produção via API REST.

---

## 📂 Estrutura do Repositório

```text
├── .github/workflows/ci.yml           # CI: Ruff linter, Pytest (>=80% cov) e smoke test Docker
├── data/
│   ├── raw/Telco-Customer-Churn.csv   # Dataset público IBM Telco Churn (7.043 registros)
│   └── processed/                     # Diretório reservado para dados intermediários
├── docs/
│   ├── ml_canvas.md                   # Machine Learning Canvas (negócio, métricas e ROI)
│   ├── model_card.md                  # Model Card (performance, limitações e vieses)
│   └── star_video_script.md           # Roteiro cronometrado do vídeo STAR (<= 5 min)
├── models/
│   ├── champion_model.joblib          # Pipeline Scikit-Learn completo serializado
│   └── model_comparison.json          # Resultados de CV (5-Fold) e Holdout (20%)
├── notebooks/
│   ├── 01_eda_and_baseline.ipynb      # Etapa 1: EDA + Baseline (Regressão Logística)
│   └── 02_modeling_and_evaluation.ipynb # Etapa 2: Benchmark, curvas ROC e análise de negócio
├── src/
│   ├── config.py                      # Constantes, caminhos e RANDOM_SEED = 42
│   ├── data/
│   │   ├── ingest.py                  # Download e leitura do CSV bruto
│   │   └── preprocessing.py           # Limpeza imutável, split estratificado e ColumnTransformer
│   ├── models/
│   │   ├── train.py                   # CLI de treino, Stratified 5-Fold CV e seleção do campeão
│   │   └── predict.py                 # Inferência e classificação de risco (Baixo/Médio/Alto)
│   └── api/
│       ├── schemas.py                 # Contratos Pydantic de entrada e saída
│       └── app.py                     # API FastAPI (/health e /predict)
├── tests/
│   ├── test_data.py                   # Testes unitários de ingestão e pré-processamento
│   ├── test_models.py                 # Testes de validação cruzada, seleção e inferência
│   └── test_api.py                    # Testes de integração dos endpoints FastAPI
├── Dockerfile                         # Imagem enxuta de produção
├── render.yaml                        # Blueprint para deploy gratuito no Render
├── pyproject.toml                     # Dependências e configurações (uv, pytest, ruff)
└── requirements.txt                   # Dependências exportadas para compatibilidade com pip
```

---

## 🚀 Setup e Execução Local

### Opção 1 — Usando `uv` (Recomendado)

```bash
# 1. Clonar o repositório
git clone https://github.com/dantinha/tech-challenge-fase1-churn.git
cd tech-challenge-fase1-churn

# 2. Criar ambiente virtual Python 3.12 e instalar dependências
uv sync --python 3.12

# 3. Executar testes automatizados com relatório de cobertura
uv run pytest --cov=src --cov-report=term-missing

# 4. (Opcional) Re-treinar os modelos e gerar novamente o artefato campeão
uv run python -m src.models.train

# 5. Subir a API FastAPI localmente
uv run uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000
```

### Opção 2 — Usando `pip` + `venv` padrão

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

pytest
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000
```

---

## Testes automatizados

```bash
uv run ruff check src tests
uv run pytest --cov=src --cov-report=term-missing
```

A cobertura inclui ramificações e exige no mínimo 80%. Os testes usam dados
sintéticos, downloads simulados e diretórios temporários para não depender de
rede, dataset ou modelo previamente salvo. O teste de ponta a ponta treina os
três candidatos e valida a persistência do modelo e do relatório de métricas.

A suíte verifica os contratos da API, carregamento e liberação do modelo,
estratificação e separação de treino/holdout, estatísticas de pré-processamento
aprendidas apenas no treino, métricas com resultados conhecidos e limites de risco.

---

## 📊 Resultados do Benchmark de Modelos

Todos os modelos foram avaliados com **Holdout Estratificado (20%, `n=1.409`)** e **Stratified 5-Fold Cross Validation** (`RANDOM_SEED = 42`):

| Modelo | CV ROC-AUC | CV F1 | Test ROC-AUC | Test F1 | Test Recall | Test Precision | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Campeão)** | **0.8464** (±0.0093) | **0.6313** | **0.8419** | **0.6215** | 0.7727 | 0.5198 | 0.7502 |
| Logistic Regression (Baseline) | 0.8459 (±0.0124) | 0.6279 | 0.8413 | 0.6136 | **0.7834** | 0.5043 | 0.7381 |
| MLPClassifier (Rede Neural) | 0.8410 (±0.0140) | 0.5813 | 0.8386 | 0.5493 | 0.4840 | **0.6351** | **0.7892** |

> **Por que o Random Forest foi escolhido?** Em churn, Falsos Negativos (perder um cliente) são muito mais caros que Falsos Positivos. Embora a rede neural tenha atingido maior acurácia bruta (`78,9%`), ela perdeu mais da metade dos cancelamentos (`Recall = 48,4%`). O Random Forest com `class_weight="balanced"` obteve os maiores **ROC-AUC** e **F1-Score**, capturando **77,3%** dos cancelamentos reais com menor variância entre folds.

---

## 🌐 Uso da API REST (`FastAPI`)

Com a API em execução, acesse a documentação interativa **Swagger UI** em:
👉 `http://localhost:8000/docs`

### 1. Health Check (`GET /health`)

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_version": "1.0.0"
}
```

### 2. Predição de Propensão de Churn (`POST /predict`)

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
    "TotalCharges": 191.0
  }'
```

Exemplo de resposta:

```json
{
  "churn_prediction": "Yes",
  "churn_probability": 0.9108,
  "risk_level": "Alto",
  "model_version": "1.0.0"
}
```

---

## ☁️ Deploy em Nuvem (Entrega Opcional)

O projeto está pronto para deploy sem necessidade de build local de Docker:

* **Render (via `render.yaml`):** Basta conectar este repositório GitHub no painel do Render (*New -> Blueprint*), que o serviço Docker será construído e publicado automaticamente com verificação em `/health`.
* **Google Cloud Run (via `gcloud` CLI):**
  ```bash
  gcloud auth login
  gcloud run deploy telco-churn-api --source . --region us-central1 --allow-unauthenticated
  ```

---

## 📚 Documentação Complementar

* [Machine Learning Canvas](docs/ml_canvas.md)
* [Model Card (Limitações, Métricas e Vieses)](docs/model_card.md)
* [Roteiro do Vídeo STAR (5 min)](docs/star_video_script.md)
* [Notebook 01 — EDA e Baseline](notebooks/01_eda_and_baseline.ipynb)
* [Notebook 02 — Modelagem e Avaliação](notebooks/02_modeling_and_evaluation.ipynb)
