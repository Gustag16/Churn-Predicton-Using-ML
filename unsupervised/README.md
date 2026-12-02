# Projeto K-Means — Ecommerce Churn

## Estrutura esperada

Coloque a base original em:

`data/raw/ecommerce_churn.csv`

Os scripts devem ficar na raiz do projeto (ou ajuste `BASE_DIR`).

## Instalação

```bash
pip install pandas numpy scikit-learn joblib
```

## Ordem de execução

```bash
python separacao_dados.py
python kmeans.py
```

## O que os scripts fazem

- Separação estratificada: 50% treino, 25% validação e 25% teste.
- `Churned` é salvo separadamente e não entra nas features do K-Means.
- Experimento A: todas as features disponíveis.
- Experimento B: variáveis numéricas com correlação absoluta com churn >= 0,15, calculada apenas no treino.
- Experimento C: conjunto comportamental previamente definido.
- Pré-processamento ajustado exclusivamente no treino: imputação, RobustScaler e OneHotEncoder.
- Teste de k entre 2 e 10.
- Métricas: Silhouette, Davies-Bouldin e Calinski-Harabasz.
- Estabilidade: ARI médio entre execuções com inicializações diferentes.
- Interpretação: tamanho e taxa de churn por cluster, calculados separadamente em treino, validação e teste.

## Arquivos principais de saída

Em `results/kmeans/`:

- `comparacao_experimentos.csv`: comparação resumida entre A, B e C.
- `metricas_*.csv`: métricas por k e conjunto.
- `perfil_*_*.csv`: tamanho e taxa de churn por cluster.
- `rotulos_*_*.csv`: cluster atribuído a cada registro e alvo separado.
- `correlacoes_treino_experimento_B.csv`: correlações usadas na seleção do experimento B.
- `kmeans_*.joblib` e `preprocessador_*.joblib`: modelos e transformadores ajustados.

## Cuidados de interpretação

1. O melhor k é escolhido pela Silhouette do treino. Não escolha o k pelo resultado de churn do teste.
2. A taxa de churn por cluster é uma análise posterior; K-Means não é um classificador de churn.
3. A estabilidade ARI mede concordância entre inicializações no mesmo conjunto de treino.
4. O script não remove automaticamente outliers nem corrige valores suspeitos. Antes de concluir, verifique a semântica de valores como idade 200, contagens negativas e taxas acima de 100.
5. O experimento B usa churn para selecionar variáveis, mas não o inclui no vetor de entrada do K-Means. Para uma análise estritamente não supervisionada, priorize A e C e trate B como experimento exploratório supervisionado na seleção de atributos.
