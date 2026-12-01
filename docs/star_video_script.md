# Roteiro de Apresentação (Vídeo de 5 Minutos — Método STAR)

> **Dica de gravação:** Abra no navegador ou terminal antes de gravar:
> 1. O repositório GitHub com a árvore de pastas (`src/`, `notebooks/`, `tests/`, `models/`, `docs/`).
> 2. O notebook `02_modeling_and_evaluation.ipynb` renderizado (gráficos de ROC e comparação).
> 3. A API FastAPI rodando localmente (ou na nuvem) na aba do Swagger (`http://localhost:8000/docs`).
> 4. Um terminal para rodar `uv run pytest` rapidamente ao vivo (ou mostrar o resultado já executado).

---

## ⏱️ [0:00 – 0:50] S — Situation (Situação e Contexto de Negócio)
**Tela sugerida:** Capa / README do repositório ou notebook `01_eda_and_baseline.ipynb`.

> "Olá! Eu sou o Gabriel Dantas e vou apresentar a nossa solução para o **Tech Challenge da Fase 1 da Pós Tech FIAP**.
>
> O problema de negócio que enfrentamos é crítico para operadoras de telecomunicações: **a perda acelerada de clientes (Churn)**. Como conquistar um novo cliente custa muito mais caro do que reter um atual, a diretoria precisa identificar antecipadamente quem está em risco de cancelamento.
>
> Para resolver isso, utilizamos a base clássica *Telco Customer Churn* da IBM com **7.043 registros e 21 atributos**. Logo na análise exploratória identificamos três pontos-chave: primeiro, um **desbalanceamento de 26,5% de churn**; segundo, valores em branco na coluna `TotalCharges` para clientes recém-chegados (`tenure = 0`); e terceiro, uma concentração fortíssima de cancelamentos em **contratos mensais (`Month-to-month`)** e nos primeiros meses de relacionamento."

---

## ⏱️ [0:50 – 1:40] T — Task (Tarefa e Objetivos Técnicos)
**Tela sugerida:** `docs/ml_canvas.md` e estrutura de pastas no VS Code (`src/`, `notebooks/`, `tests/`, `models/`, `docs/`).

> "Nossa tarefa foi construir um **pipeline preditivo de ponta a ponta**, aplicando boas práticas de engenharia de software desde a experimentação até a inferência em API REST.
>
> No nosso **ML Canvas**, definimos que a acurácia isolada seria enganosa pelo desbalanceamento dos dados e pelo custo assimétrico do negócio: perder um cliente que ia cancelar (Falso Negativo) custa muito mais caro que oferecer um benefício de retenção (Falso Positivo). Por isso, adotamos **ROC-AUC** e **F1-Score/Recall** como métricas principais.
>
> Tecnicamente, os objetivos foram: comparar três famílias no Scikit-Learn (Regressão Logística como baseline, Random Forest e rede neural MLPClassifier) com validação cruzada estratificada, refatorar o código produtivo para módulos em `src/`, garantir testes automatizados com `pytest` e servir o modelo campeão via **FastAPI**."

---

## ⏱️ [1:40 – 3:30] A — Action (Decisões Técnicas e Arquitetura)
**Tela sugerida:** Passar brevemente por `src/data/preprocessing.py`, `src/models/train.py`, `notebooks/02_modeling_and_evaluation.ipynb` e `src/api/app.py`.

> "Sobre as decisões técnicas tomadas em cada etapa:
>
> **1. Limpeza e Prevenção de Data Leakage:** Na pasta `src/data/`, separamos imediatamente **20% de holdout estratificado** intocado e encapsulamos toda a imputação (mediana para numéricos, corrigindo os vazios de `TotalCharges`), padronização (`StandardScaler`) e `OneHotEncoder(handle_unknown='ignore')` dentro de um único **`Pipeline` do Scikit-Learn**. Isso garante que a API em produção receba o JSON bruto exatamente como vem do CRM, sem duplicar lógica de transformação.
>
> **2. Modelagem e Validação Cruzada:** Em `src/models/train.py`, aplicamos **Stratified 5-Fold Cross Validation** com semente fixa (`42`) comparando os três modelos. Um insight muito rico desse experimento: o `MLPClassifier` teve a maior acurácia (`78,9%`), mas como não suporta balanceamento nativo de classes no Scikit-Learn, deixou escapar mais da metade dos cancelamentos (`Recall` de apenas `48,4%`). Já o **Random Forest** com `class_weight='balanced'` atingiu o maior **ROC-AUC** em validação cruzada (`0.8464`) e no teste (`0.8419`), além do maior **F1-Score (`0.6215`)**, capturando **77,3%** dos clientes que realmente cancelariam. Por isso ele foi selecionado e salvo em `models/champion_model.joblib`.
>
> **3. Engenharia, API e Testes:** Modularizamos a API em `src/api/` usando **FastAPI** e validação estrita com **Pydantic**, expondo os endpoints `/health` e `/predict` — que devolve não só a predição binária, mas também a probabilidade contínua e a faixa de risco acionável (`Baixo`, `Médio`, `Alto`). Também escrevemos **23 testes unitários e de integração com `pytest`**, alcançando **94% de cobertura**, além de pipeline de CI no GitHub Actions com `ruff` e validação de container Docker."

---

## ⏱️ [3:30 – 4:55] R — Result (Resultados e Demonstração ao Vivo)
**Tela sugerida:** Terminal com `pytest` verde + Swagger UI (`http://localhost:8000/docs`) executando `/health` e `/predict`.

> "Vamos ver o resultado funcionando na prática:
> *(Executa ou mostra o terminal com `uv run pytest`)* — Todos os **23 testes passam** com 94% de cobertura em `src/`.
>
> Agora na interface Swagger da nossa API FastAPI *(chama `GET /health`)*: `/health` retorna `status: ok` e `model_loaded: true`.
>
> E chamando `POST /predict` com o exemplo pré-configurado de um cliente com contrato mensal, fibra óptica, `tenure` de 2 meses e fatura alta *(clica em Execute no Swagger)*: a API retorna instantaneamente a probabilidade de churn, a classificação positiva e o risco **Alto**, pronta para disparar uma ação do time de retenção.
>
> Em impacto financeiro simulado no holdout, considerando um LTV médio de US$ 600 e custo de campanha de US$ 40, os 289 cancelamentos identificados pelo modelo campeão geram um benefício líquido positivo expressivo mesmo assumindo apenas 35% de conversão na retenção.
>
> Por fim, documentamos todas as limitações, vieses éticos e métricas de subgrupos no nosso **Model Card** em `docs/model_card.md`. Muito obrigado!"
