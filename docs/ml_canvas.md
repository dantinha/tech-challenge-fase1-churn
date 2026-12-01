# Machine Learning Canvas — Predição de Churn em Telecomunicações

## 1. Proposta de Valor (Value Proposition)
Reduzir a perda acelerada de receita recorrente em uma operadora de telecomunicações por meio da identificação proativa de clientes com alta propensão de cancelamento (*Churn*), permitindo que o time de Retenção atue com ofertas direcionadas antes da solicitação de cancelamento.

## 2. Stakeholders e Usuários
* **Diretoria Executiva / Financeiro:** Acompanhamento da taxa de evasão e ROI das ações de retenção.
* **Time de CRM / Retenção de Clientes:** Consumo diário das faixas de risco (`Baixo`, `Médio`, `Alto`) via API REST para disparo de campanhas e contato proativo.
* **Engenharia de Dados & ML:** Manutenção do pipeline de treinamento, monitoramento de *drift* e disponibilidade da API FastAPI.

## 3. Tarefa de Machine Learning
* **Tipo:** Classificação Binária Supervisionada (`Churn = Yes` vs. `No`).
* **Saída Operacional:** Probabilidade contínua (`0.0` a `1.0`), rótulo binário e faixa de risco acionável (`Baixo < 0.35`, `Médio 0.35–0.65`, `Alto >= 0.65`).
* **Arquiteturas Comparadas:** `LogisticRegression` (Baseline), `RandomForestClassifier` (Ensemble) e `MLPClassifier` (Rede Neural).

## 4. Fontes de Dados e Engenharia de Atributos
* **Dataset:** *IBM Telco Customer Churn* (`7.043` clientes, `21` colunas).
* **Sinais Principais:** Tempo de permanência (`tenure`), tipo de contrato (`Contract`), cobrança mensal (`MonthlyCharges`), serviço de internet (`InternetService`) e método de pagamento (`PaymentMethod`).
* **Tratamento Crítico:** Coerção de espaços em branco em `TotalCharges` para `NaN` com imputação por mediana dentro do `Pipeline` (evitando *data leakage*).

## 5. Decisões, Predições e Ações (Workflow em Produção)
1. O sistema de CRM consulta `POST /predict` com os atributos atuais do assinante.
2. Clientes classificados com risco **Alto** (`>= 0.65`) entram em fila prioritária de retenção ativa (contato consultivo + oferta de migração para contrato anual).
3. Clientes em risco **Médio** (`0.35–0.65`) recebem campanhas automatizadas de engajamento/benefícios.
4. Clientes em risco **Baixo** (`< 0.35`) seguem em fluxo padrão sem custo promocional desnecessário.

## 6. Métricas Técnicas e de Negócio
* **Métricas Técnicas Primárias:**
  * **ROC-AUC:** Capacidade de ordenação de risco em todos os limiares (métrica de seleção do campeão).
  * **F1-Score e Recall (classe `Churn=Yes`):** Equilíbrio entre cobertura de clientes que vão cancelar e controle de alarmes falsos. *Acurácia isolada foi descartada como métrica primária por mascarar baixos recalls em dados desbalanceados (26,5% churn).*
* **Métrica de Negócio (Análise Custo-Benefício):**
  * **Custo de Falso Negativo (FN):** Perda integral de LTV do assinante (~US$ 600 estimados em 12 meses).
  * **Custo de Falso Positivo (FP):** Custo operacional/promocional da abordagem de retenção (~US$ 40 por contato).
  * Como `Custo(FN) >> Custo(FP)`, priorizar **Recall** com balanceamento de classes (`class_weight="balanced"`) maximiza o benefício líquido retido: no conjunto Holdout (20% da base), os **289 True Positives** e **267 False Positives** do modelo campeão (`Random Forest`), assumindo 35% de taxa de conversão em retenção, geram **US\$ 60.690** de receita bruta retida contra **US\$ 22.240** de custo de campanha (**+US\$ 38.450 de ganho líquido** apenas em 20% da base).

## 7. Avaliação Offline e Monitoramento Online
* **Offline:** Divisão estratificada 80/20 (`5.634` treino / `1.409` teste) + `StratifiedKFold(k=5, random_state=42)`.
* **Online / Produção:** Verificação de disponibilidade via `GET /health`, validação estrita de contrato via Pydantic e acompanhamento periódico de taxa de conversão real das ações de retenção.
