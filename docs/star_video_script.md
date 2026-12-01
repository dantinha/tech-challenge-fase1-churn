# Roteiro Sincronizado para Narração — Vídeo STAR (4m 50s)

> **Como usar:** Dê play no arquivo [`deliverables/tech_challenge_star_video.mp4`](../deliverables/tech_challenge_star_video.mp4) (4 min 50 s, Full HD 1080p, sem áudio) e leia o texto correspondente a cada marcação de tempo. O ritmo de leitura natural (~130 palavras/minuto) encaixa exatamente nas transições visuais do vídeo.

---

## 🟦 [S] Situation — Situação e Contexto (00:00 – 00:50)

### 🎬 00:00 – 00:22 · Capa e Problema de Negócio
> "Olá! Eu sou o Gabriel Dantas e vou apresentar a nossa solução para o **Tech Challenge da Fase 1 da Pós Tech FIAP**.
>
> O problema de negócio que enfrentamos é crítico para operadoras de telecomunicações: a **perda acelerada de clientes**, o chamado *Churn*. Como conquistar um novo assinante custa muito mais caro do que reter um cliente ativo, a diretoria precisa antecipar quem está em risco de saída."

### 🎬 00:22 – 00:36 · EDA Parte 1 (Contratos, Tenure e Limpeza)
> "Trabalhamos com o dataset *IBM Telco Customer Churn*, com **7.043 registros e 21 atributos**. Na análise exploratória identificamos três pontos centrais: um desbalanceamento de **26,54% de churn**, `11` valores em branco em `TotalCharges` para clientes com `tenure` igual a zero, e uma evasão acima de **42%** concentrada em contratos mensais."

### 🎬 00:36 – 00:50 · EDA Parte 2 (Internet e Mensalidade)
> "Também observamos que clientes com internet de **fibra óptica** e mensalidades mais altas — entre 70 e 105 dólares — cancelam em ritmo bem superior, desenhando um perfil claro de risco logo nos primeiros meses."

---

## 🟨 [T] Task — Tarefa e Objetivos Técnicos (00:50 – 01:40)

### 🎬 00:50 – 01:15 · ML Canvas e Custo Assimétrico
> "No nosso **ML Canvas**, definimos que acurácia isolada seria enganosa pelo desbalanceamento da base e pelo custo assimétrico de negócio: perder um cliente por Falso Negativo custa cerca de 600 dólares de LTV, contra 40 dólares de uma ação de retenção.
>
> Por isso, adotamos **ROC-AUC** e **F1-Score/Recall** como métricas principais, além de classificar as predições em faixas acionáveis de risco — Baixo, Médio e Alto — validadas em um **holdout estratificado de 20%**."

### 🎬 01:15 – 01:40 · Arquitetura Modular e Repositório
> "Estruturamos o repositório separando claramente experimentação em `notebooks/` e código produtivo em `src/`, com gerenciamento via `uv`, Python 3.12, `pyproject.toml`, `requirements.txt` espelhado e histórico limpo no GitHub com commits semânticos por etapa."

---

## 🟪 [A] Action — Decisões Técnicas e Engenharia (01:40 – 03:40)

### 🎬 01:40 – 02:10 · Pré-processamento Imutável e Anti-Leakage
> "Na camada de dados em `src/data/preprocessing.py`, aplicamos limpeza imutável sem alterar o DataFrame original e encapsulamos toda a imputação por mediana e moda, a padronização com `StandardScaler` e o `OneHotEncoder` dentro de um único **`Pipeline` do Scikit-Learn**.
>
> Essa decisão elimina qualquer *data leakage* entre folds e garante que a API em produção receba o JSON bruto do cliente exatamente como vem do CRM, inclusive tratando clientes novos sem histórico acumulado."

### 🎬 02:10 – 02:27 · Benchmark 5-Fold CV e Seleção do Campeão
> "Em `src/models/train.py`, comparamos três arquiteturas com validação cruzada estratificada de 5 folds e semente fixa 42: Regressão Logística como baseline, Random Forest e a rede neural `MLPClassifier`.
>
> Aqui surgiu um insight importante: o MLP teve a maior acurácia bruta (`78,9%`), mas como não possui balanceamento nativo de classes, deixou escapar mais da metade dos cancelamentos reais (`Recall` de `48,4%`). Já o **Random Forest** balanceado venceu em **ROC-AUC (`0.8464` em CV e `0.8419` no teste)** e em **F1-Score (`0.6215`)**."

### 🎬 02:27 – 02:45 · Curvas ROC e Reprodutibilidade CLI
> "Nas curvas ROC sobrepostas no conjunto holdout vemos a consistência do modelo campeão, que captura **77,3% dos churns reais** reduzindo falsos alarmes frente ao baseline. Todo o treinamento é reprodutível via linha de comando salvando o pipeline em `models/champion_model.joblib`."

### 🎬 02:45 – 03:10 · Interpretabilidade e Arquitetura FastAPI
> "Analisando a importância das variáveis no Random Forest, contrato mensal, tempo de casa, cobranças e fibra óptica lideram o ranking, confirmando a EDA.
>
> Para servir esse pipeline, construímos em `src/api/` uma API **FastAPI** com validação estrita via **Pydantic**, carregamento seguro no `lifespan` e os endpoints `/health` e `/predict`."

### 🎬 03:10 – 03:40 · Testes Automatizados (Pytest) e CI/CD
> "Na engenharia de qualidade, o linter `ruff` passa sem alertas e nossa suíte no `pytest` cobre pré-processamento, treino e integração da API com **23 testes aprovados e 94,27% de cobertura**. Além disso, configuramos **GitHub Actions** validando lint, testes e o build real do `Dockerfile` a cada push."

---

## 🟩 [R] Result — Resultados e Demonstração ao Vivo (03:40 – 04:50)

### 🎬 03:40 – 04:25 · Demonstração ao Vivo no Swagger UI (`/docs`)
> "Vamos ver o sistema funcionando ao vivo na documentação interativa **Swagger UI**:
> *(Pausa breve enquanto expande `/health`)* — Ao executar `GET /health`, a API responde `200 OK` confirmando `model_loaded: true` e versão `1.0.0`.
>
> *(Quando abre `/predict`)* — Agora no endpoint `POST /predict`, enviamos primeiro um perfil crítico — contrato mensal, fibra óptica, `tenure` de 2 meses e mensalidade alta. A resposta volta instantaneamente com **`churn_prediction: Yes`**, probabilidade de **`91,08%`** e faixa de risco **`Alto`**.
>
> *(Quando altera para cliente estável)* — Ao simular um cliente de 64 meses com contrato de 2 anos e serviços completos de suporte, o modelo reclassifica imediatamente para **`No`** com risco **`Baixo`**, pronto para consumo pelo CRM."

### 🎬 04:25 – 04:50 · Impacto Financeiro, Model Card e Encerramento
> "Em impacto de negócio simulado no holdout, os 289 cancelamentos identificados pelo campeão — assumindo apenas 35% de conversão em retenção — representam um **benefício líquido estimado de +38.450 dólares** já descontando o custo da campanha.
>
> Todas as limitações e cuidados éticos estão registrados no nosso **Model Card**, e o repositório completo está disponível no GitHub. Muito obrigado!"
