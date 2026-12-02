# Predição de Churn e Segmentação de Clientes com Aprendizado de Máquina

Projeto desenvolvido para a disciplina de **Inteligência Artificial (22705 / 1001336)** — **UFSCar (2026/2, Turma B)**, ministrada pelo Prof. Dr. Murilo Naldi.

O trabalho implementa uma abordagem híbrida de **Aprendizado Não Supervisionado** e **Aprendizado Supervisionado** voltada ao apoio à retenção de clientes em uma plataforma global de e-commerce, utilizando o *Customer Engagement and Churn Analytics Dataset* (50.000 clientes e 25 atributos).

---

## Objetivo do Projeto

1. **Análise Exploratória (EDA):** diagnosticar balanceamento de classes (`71,10%` Ativos / `28,90%` Churned), valores ausentes, duplicatas, outliers e erros físicos de domínio.
2. **Segmentação de Clientes (Não Supervisionado):** aplicar **K-Means** (sem acesso ao rótulo `Churned`) para descobrir perfis comportamentais naturais e avaliar sua relação posterior com a evasão.
3. **Predição e Explicação de Churn (Supervisionado):** induzir e comparar dois paradigmas de classificação — **Árvore de Decisão (CART com pré-poda e pós-poda)** e **Naïve Bayes Gaussiano (`GaussianNB`)** — avaliando o compromisso entre capacidade preditiva, calibração de probabilidades, custo computacional e explicabilidade.

---

## Estrutura do Repositório

```text
Churn-Predicton-Using-ML/
├── data/
│   ├── raw/                     # Base original (ecommerce_churn.csv) — ignorada no Git
│   └── processed/               # Conjuntos 50/25/25 gerados pelos pipelines
│       └── kmeans/              # Conjuntos separados para o módulo não supervisionado
├── eda/                         # Scripts compartilhados de análise exploratória
│   ├── analise_exploratoria.py
│   ├── duplicates_analysis.py
│   └── outlier_analysis.py
├── supervised/                  # Módulo de Aprendizado Supervisionado
│   ├── preprocessing.py         # Limpeza de domínio, split 50/25/25, imputação, One-Hot e Z-score
│   ├── train_decision_tree.py   # Árvore de Decisão CART (overfitting, pré-poda e pós-poda)
│   └── train_naive_bayes.py     # GaussianNB (padrão vs. log1p, ajuste de limiar e comparação)
├── unsupervised/                # Módulo de Aprendizado Não Supervisionado
│   ├── separacao_dados.py       # Split estratificado 50/25/25 para clustering
│   ├── kmeans.py                # Experimentos A, B e C de K-Means (k=2..10)
│   └── README.md                # Documentação específica do módulo não supervisionado
├── models/                      # Modelos e transformadores salvos (.joblib) — ignorados no Git
├── notebooks/                   # Notebooks de exploração
├── reports/
│   ├── eda/                     # Relatórios e gráficos da EDA, duplicatas e outliers
│   ├── supervised/
│   │   ├── ad/                  # Relatório TXT e gráficos da Árvore de Decisão
│   │   └── nb/                  # Relatório TXT, probabilidades e comparação AD vs. NB
│   └── unsupervised/            # Resumos JSON/CSV e gráficos comparativos do K-Means
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Configuração do Ambiente

### 1. Clonar o repositório e criar o ambiente virtual

```bash
git clone <URL_DO_REPOSITORIO>
cd Churn-Predicton-Using-ML
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Adicionar o dataset

Baixe o *Customer Engagement and Churn Analytics Dataset* e salve o arquivo CSV em:

```text
data/raw/ecommerce_churn.csv
```

---

## Ordem de Execução

Todos os scripts devem ser executados a partir da **raiz do repositório**:

### 1. Pré-processamento e EDA

```bash
python supervised/preprocessing.py
python eda/analise_exploratoria.py
python eda/duplicates_analysis.py
python eda/outlier_analysis.py
```

### 2. Módulo Supervisionado (Árvore de Decisão e Naïve Bayes)

```bash
python supervised/train_decision_tree.py
python supervised/train_naive_bayes.py
```

### 3. Módulo Não Supervisionado (K-Means)

```bash
python unsupervised/separacao_dados.py
python unsupervised/kmeans.py
```

---

## Metodologia e Prevenção de *Data Leakage*

- **Divisão estratificada 50% / 25% / 25% (`random_state = 42`):** 25.000 clientes para treinamento, 12.500 para validação (ajuste de hiperparâmetros e limiar) e 12.500 para teste (avaliação final única).
- **Sanitização de erros físicos de domínio:** correção de idades impossíveis (`< 13` ou `> 100`), compras negativas (`< 0`) e taxas acima de `100%`, preservando outliers comportamentais reais.
- **Descarte de `City`:** remoção de atributo nominal de alta cardinalidade para evitar fragmentação em árvores e explosão dimensional.
- **Ajuste restrito ao treino:** imputação (mediana/moda), *One-Hot Encoding*, escalonamento (`StandardScaler` / `RobustScaler`) e seleção de hiperparâmetros são ajustados exclusivamente sem acesso ao conjunto de teste.

---

## Principais Resultados (Módulo Supervisionado — Teste)

Avaliação final sobre os **12.500 clientes inéditos** do conjunto de teste (piso trivial majoritário: `71,10%` de acurácia):

| Modelo | Acurácia | Precisão (`Churned=1`) | Recall (`Churned=1`) | F1-Score (`Churned=1`) | Predição (12,5k) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Árvore de Decisão (CART Pós-poda)** | **88,83%** | **85,34%** | **74,09%** | **79,32%** | **~5–8 ms** |
| **Naïve Bayes (`GaussianNB + log1p`, limiar `0,84`)** | 74,06% | 55,90% | 48,49% | 51,93% | 11,74 ms |

- A **Árvore de Decisão CART pós-podada** (`ccp_alpha = 0,000218`, profundidade 12, 131 folhas) reduziu em **93,8%** o número de folhas da árvore sem limite (2.119 folhas), superou a pré-poda (`max_depth = 10`) e produziu regras de negócio diretamente interpretáveis (tendo `Cart_Abandonment_Rate <= 73,35%` como nó raiz).
- O **Naïve Bayes Gaussiano** serviu como linha de base probabilística ultrarrápida (treino em ~27 ms), evidenciando na prática o impacto da violação da independência condicional e da premissa Gaussiana em dados comportamentais correlacionados.

Para detalhes completos do módulo de agrupamento, consulte [`unsupervised/README.md`](unsupervised/README.md).