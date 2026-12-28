# 📡 Telco Customer Churn — Pipeline Preditivo & API REST

[![CI - Lint, Tests and Docker Validation](https://github.com/dantinha/tech-challenge-fase1-churn/actions/workflows/ci.yml/badge.svg)](https://github.com/dantinha/tech-challenge-fase1-churn/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-orange.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688.svg)

Projeto desenvolvido para o **Tech Challenge da Fase 1 — Pós Tech FIAP**, entregando um pipeline completo de Machine Learning clássico para predição de cancelamento de clientes (*Churn*) em telecomunicações, desde a análise exploratória até o modelo empacotado em produção via API REST.

Envie os dados de um cliente para receber a predição de churn (`Yes` ou `No`),
a probabilidade estimada e a faixa de risco. O pipeline aplica a mesma preparação
de dados usada no treinamento antes de executar a inferência.

- [Instalação e execução local](#-setup-e-execução-local)
- [Execução com Docker](#execução-com-docker)
- [Exemplos de uso da API](#-uso-da-api-rest-fastapi)
- [Testes automatizados](#testes-automatizados)
- [Benchmark dos modelos](#-resultados-do-benchmark-de-modelos)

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

Pré-requisitos: **Python 3.12**, Git e `uv` (opção 1) ou `pip` (opção 2).
Execute os comandos na raiz do repositório. O modelo em
`models/champion_model.joblib` já está versionado; não é necessário treinar para
experimentar a API.

### Opção 1 — Usando `uv` (Recomendado)

```bash
# 1. Clonar o repositório
git clone https://github.com/dantinha/tech-challenge-fase1-churn.git
cd tech-challenge-fase1-churn

# 2. Criar ambiente virtual Python 3.12 e instalar dependências
uv sync --locked --python 3.12

# 3. Executar testes automatizados com relatório de cobertura
uv run pytest --cov=src --cov-report=term-missing

# 4. Subir a API FastAPI localmente
uv run uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000
```

Mantenha esse terminal aberto e use outro para enviar as requisições dos exemplos.
Para encerrar o servidor, pressione `Ctrl+C`.

### Opção 2 — Usando `pip` + `venv` padrão

Crie o ambiente com Python 3.12 e ative-o conforme seu sistema:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

No Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Com o ambiente ativado:

```bash
python -m pip install -r requirements.txt
python -m uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000
```

O `requirements.txt` contém as dependências de execução. Para executar os testes
e o lint nessa opção, instale também as ferramentas de desenvolvimento:

```bash
python -m pip install pytest pytest-cov httpx ruff
python -m pytest --cov=src --cov-report=term-missing
```

### Execução com Docker

Com o Docker instalado e em execução, construa a imagem na raiz do projeto:

```bash
docker build -t telco-churn-api:local .
docker run --rm --name telco-churn-api -p 8000:8000 telco-churn-api:local
```

A API estará disponível em `http://localhost:8000`. Use os mesmos exemplos de
requisição abaixo. Para encerrar, pressione `Ctrl+C` ou execute em outro terminal:

```bash
docker stop telco-churn-api
```

### Treinar novamente os modelos

```bash
uv run python -m src.models.train
```

O comando compara Regressão Logística, Random Forest e MLP, seleciona o campeão
por ROC-AUC de validação cruzada (desempate por F1) e sobrescreve
`models/champion_model.joblib` e `models/model_comparison.json`.
Se o CSV não existir em `data/raw/Telco-Customer-Churn.csv`, o treinamento tentará
baixá-lo. Reinicie a API após o treino para carregar o novo artefato; se estiver
usando Docker, reconstrua a imagem e recrie o container.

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

Com a API em execução, abra [Swagger UI](http://localhost:8000/docs), selecione
`POST /predict`, clique em **Try it out**, preencha o exemplo e clique em
**Execute**. O contrato completo também está em
[OpenAPI JSON](http://localhost:8000/openapi.json).

Cada chamada de `/predict` recebe **um cliente** como objeto JSON.
Os nomes dos campos e os valores categóricos diferenciam maiúsculas de minúsculas.

### 1. Health Check (`GET /health`)

```bash
curl --fail-with-body http://localhost:8000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_version": "1.0.0"
}
```

No PowerShell, use `Invoke-RestMethod http://localhost:8000/health`.
O endpoint pode retornar HTTP 200 com `model_loaded: false`: isso indica que a
API está respondendo, mas ainda não pode realizar predições.

### 2. Predição de Propensão de Churn (`POST /predict`)

Salve o conteúdo abaixo como `cliente.json` na raiz do projeto, em UTF-8:

```json
{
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
}
```

**Bash (Linux, macOS ou Git Bash):**

```bash
curl --fail-with-body -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary @cliente.json
```

**Windows PowerShell:**

```powershell
$payload = Get-Content -Raw -Encoding UTF8 .\cliente.json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict `
  -ContentType "application/json; charset=utf-8" -Body $payload
```

Exemplo ilustrativo de resposta HTTP 200; os valores dependem do modelo carregado:

```json
{
  "churn_prediction": "Yes",
  "churn_probability": 0.9108,
  "risk_level": "Alto",
  "model_version": "1.0.0"
}
```

| Campo | Significado |
| --- | --- |
| `churn_prediction` | Classe prevista pelo modelo: `Yes` (cancelamento) ou `No`. |
| `churn_probability` | Probabilidade estimada entre 0 e 1, arredondada a quatro casas decimais. |
| `risk_level` | Faixa operacional de risco, calculada antes do arredondamento. |
| `model_version` | Versão configurada na aplicação. |

| Faixa de risco | Probabilidade de churn |
| --- | --- |
| Baixo | Menor que 0,35 |
| Médio | De 0,35 até menos de 0,65 |
| Alto | A partir de 0,65 |

### 3. Consumir a API com Python

Salve este exemplo como `consultar_api.py`, ao lado de `cliente.json`, e execute
`uv run python consultar_api.py` (ou `python consultar_api.py` no ambiente ativado).
Ele utiliza apenas a biblioteca padrão do Python:

```python
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

payload = json.loads(Path("cliente.json").read_text(encoding="utf-8-sig"))
request = Request(
    "http://localhost:8000/predict",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)

try:
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    print(f"Predição: {result['churn_prediction']}")
    print(f"Probabilidade: {result['churn_probability']:.2%}")
    print(f"Risco: {result['risk_level']}")
except HTTPError as error:
    print(f"Erro HTTP {error.code}: {error.read().decode('utf-8')}")
```

### 4. Cliente novo sem cobrança acumulada

`TotalCharges` é o único campo opcional: pode ser omitido ou enviado como `null`.
O pipeline imputa o valor usando a mediana aprendida no treinamento.
Por exemplo, adapte o arquivo existente no PowerShell:

```powershell
$clienteNovo = Get-Content -Raw -Encoding UTF8 .\cliente.json | ConvertFrom-Json
$clienteNovo.tenure = 0
$clienteNovo.TotalCharges = $null
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict `
  -ContentType "application/json; charset=utf-8" -Body ($clienteNovo | ConvertTo-Json)
```

### 5. Validação de entrada e erros

| Campo ou grupo | Valores aceitos |
| --- | --- |
| `gender` | `Female`, `Male` |
| `SeniorCitizen` | `0`, `1` |
| `tenure` | Inteiro de 0 a 120 meses |
| `MonthlyCharges`, `TotalCharges` | Valores numéricos não negativos; `TotalCharges` também aceita `null` |
| `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling` | `Yes`, `No` |
| `MultipleLines` | `Yes`, `No`, `No phone service` |
| `InternetService` | `DSL`, `Fiber optic`, `No` |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | `Yes`, `No`, `No internet service` |
| `Contract` | `Month-to-month`, `One year`, `Two year` |
| `PaymentMethod` | `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)` |

Para experimentar um erro de validação, altere `"tenure": 2` para `"tenure": -1`
em `cliente.json` e repita a chamada. A API retorna **HTTP 422**, com os campos
inválidos em `detail`; o caminho `loc` identifica, por exemplo, `["body", "tenure"]`.
Restaure o valor válido após o teste.

| Situação | Como resolver |
| --- | --- |
| HTTP 422 | Confira os campos obrigatórios, categorias e limites acima. |
| HTTP 503 em `/predict` | Verifique se `models/champion_model.joblib` existe, treine se necessário e reinicie a API. |
| Conexão recusada | Inicie o servidor e confira o endereço e a porta usados na requisição. |
| Falha ao iniciar após carregar o modelo | Consulte o log e confirme que está usando o ambiente de dependências do projeto. |

Quando o modelo estiver ausente, `/predict` retorna:

```json
{
  "detail": "Modelo campeão ainda não carregado para inferência."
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
