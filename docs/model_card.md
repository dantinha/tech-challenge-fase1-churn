# Model Card — Telco Churn Prediction (`random_forest` v1.0.0)

Seguindo a estrutura proposta por *Mitchell et al. (2019)*, este documento detalha o funcionamento, desempenho, limitações e considerações éticas do modelo campeão de predição de churn.

---

## 1. Detalhes do Modelo
* **Desenvolvedor / Autoria:** Tech Challenge Fase 1 — Pós Tech FIAP.
* **Versão:** `1.0.0` (treinado com `RANDOM_SEED = 42`).
* **Tipo de Modelo:** `RandomForestClassifier` (`n_estimators=200`, `max_depth=10`, `min_samples_leaf=5`, `class_weight="balanced"`) encapsulado em `sklearn.pipeline.Pipeline` junto com `ColumnTransformer` (imputação por mediana/moda, `StandardScaler` e `OneHotEncoder(handle_unknown="ignore")`).
* **Artefato Serializado:** `models/champion_model.joblib`.

## 2. Uso Pretendido
* **Uso Principal:** Ranquear e classificar assinantes de telecomunicações conforme propensão de cancelamento (`Churn`), apoiando equipes de CRM e retenção na priorização de ofertas.
* **Fora de Escopo:** Não deve ser utilizado para bloqueio automático de contas, alteração unilateral de preços, negação de crédito ou decisões punitivas contra clientes.

## 3. Dados de Treinamento e Avaliação
* **Dataset:** *IBM Telco Customer Churn* (`7.043` registros, `21` atributos originais; `19` variáveis de entrada após remoção de `customerID` e separação do alvo `Churn`).
* **Proporção da Classe Alvo:** `26,54%` positivo (`Churn = Yes`) e `73,46%` negativo (`Churn = No`).
* **Particionamento:** Divisão estratificada (`80%` treino = `5.634` registros | `20%` holdout = `1.409` registros) + Validação Cruzada `StratifiedKFold(n_splits=5)`.

## 4. Desempenho Quantitativo

### Comparativo entre Modelos (5-Fold CV e Holdout Test Set)

| Modelo | CV ROC-AUC | CV F1 | Test ROC-AUC | Test F1 | Test Recall | Test Precision | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Campeão)** | **0.8464** (±0.0093) | **0.6313** | **0.8419** | **0.6215** | 0.7727 | 0.5198 | 0.7502 |
| Logistic Regression (Baseline) | 0.8459 (±0.0124) | 0.6279 | 0.8413 | 0.6136 | **0.7834** | 0.5043 | 0.7381 |
| MLPClassifier (Rede Neural) | 0.8410 (±0.0140) | 0.5813 | 0.8386 | 0.5493 | 0.4840 | **0.6351** | **0.7892** |

### Matriz de Confusão do Campeão no Holdout (`n = 1.409`)
* **True Negatives (TN):** `768`
* **False Positives (FP):** `267`
* **False Negatives (FN):** `85`
* **True Positives (TP):** `289`

### Justificativa da Escolha
Embora o `MLPClassifier` apresente a maior acurácia bruta (`78,92%`), a ausência de balanceamento nativo de classes no Scikit-Learn fez com que ele perdesse mais da metade dos cancelamentos reais (`Recall = 48,40%`, `193` falsos negativos). O **Random Forest** obteve o melhor **ROC-AUC** em validação cruzada (`0.8464`, com menor desvio padrão `0.0093`) e no teste (`0.8419`), além do maior **F1-Score (`0.6215`)**, capturando `77,27%` dos churns reais com menor taxa de alarmes falsos que o baseline linear.

## 5. Limitações Conhecidas
1. **Corte Transversal (Snapshot Estático):** O dataset não possui séries temporais de uso recente (ex.: queda de tráfego nos últimos 7 dias, chamados abertos no SAC ou histórico de atrasos), limitando a sensibilidade a eventos recentes de insatisfação.
2. **Desatualização de Portfólio / *Concept Drift*:** Produtos como `DSL` ou tarifas históricas do dataset IBM podem divergir da realidade comercial vigente, exigindo retreinamento periódico quando aplicado em outra operadora.
3. **Calibração de Probabilidade:** O uso de `class_weight="balanced"` eleva intencionalmente as probabilidades previstas para favorecer o *Recall*, razão pela qual os limites de risco (`0.35` e `0.65`) devem ser recalibrados caso a política comercial mude.

## 6. Considerações Éticas e Vieses Potenciais
* **Atributos Demográficos (`gender`, `SeniorCitizen`, `Partner`, `Dependents`):** Embora presentes no dataset original, o uso em campanhas comerciais deve garantir que clientes idosos (`SeniorCitizen=1`) não sejam penalizados com condições comerciais piores; o escore deve servir exclusivamente para **melhorar atendimento e oferecer benefícios de retenção**.
* **Generalização Regional:** O modelo foi treinado em base histórica norte-americana (valores em USD e métodos como `Electronic check` / `Mailed check`), não devendo ser aplicado diretamente sem adaptação de *features* em mercados com meios de pagamento distintos.
