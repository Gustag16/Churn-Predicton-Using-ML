
"""

Análise exploratória da base Ecommerce Churn.

Objetivos:
- Investigar características associadas ao churn.
- Visualizar distribuições e outliers.
- Analisar variáveis numéricas e categóricas.
- Identificar correlações e possíveis redundâncias.
- Gerar informações para orientar o ML não supervisionado.

Execução:
    python eda/analise_exploratoria.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------
# CONFIGURAÇÕES
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "ecommerce_churn.csv"

REPORT_DIR = BASE_DIR / "reports" / "eda" / "analise_exploratoria"
GRAPH_DIR = REPORT_DIR / "graficos"
TABLE_DIR = REPORT_DIR / "tabelas"

TARGET_COL = "Churned"

IQR_FACTOR = 1.5
MIN_CATEGORY_COUNT = 10
MAX_CATEGORICAL_GRAPHS = 12

sns.set_theme(style="whitegrid", palette="deep")


# ---------------------------------------------------------
# CARREGAMENTO E INSPEÇÃO
# ---------------------------------------------------------

def carregar_base():

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset não encontrado: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH)

    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Coluna alvo '{TARGET_COL}' não encontrada."
        )

    df = df.dropna(subset=[TARGET_COL]).copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    if not set(df[TARGET_COL].unique()).issubset({0, 1}):
        raise ValueError(
            "A variável Churned deve conter apenas 0 e 1."
        )

    return df


def identificar_variaveis(df):

    num_cols = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    cat_cols = df.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    num_cols = [
        col for col in num_cols
        if col != TARGET_COL
    ]

    return num_cols, cat_cols


# ---------------------------------------------------------
# 1. PERFIL GERAL
# ---------------------------------------------------------

def analisar_distribuicao_churn(df):

    distribuicao = (
        df[TARGET_COL]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    percentuais = (
        distribuicao / len(df) * 100
    )

    resultado = pd.DataFrame({
        "Quantidade": distribuicao,
        "Percentual": percentuais
    })

    resultado.index = [
        "Clientes que permaneceram",
        "Clientes que cancelaram"
    ]

    resultado.to_csv(
        TABLE_DIR / "distribuicao_churn.csv"
    )

    plt.figure(figsize=(8, 5))

    ax = sns.barplot(
        x=["Permaneceram", "Cancelaram"],
        y=distribuicao.values
    )

    plt.title("Distribuição da variável Churn")
    plt.xlabel("Situação do cliente")
    plt.ylabel("Quantidade de clientes")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f")

    plt.tight_layout()
    plt.savefig(
        GRAPH_DIR / "distribuicao_churn.png",
        dpi=300
    )
    plt.close()

    return resultado


# ---------------------------------------------------------
# 2. ESTATÍSTICAS DESCRITIVAS
# ---------------------------------------------------------

def analisar_estatisticas_numericas(df, num_cols):

    estatisticas = df[num_cols].describe().T

    estatisticas["Mediana"] = df[num_cols].median()
    estatisticas["Assimetria"] = df[num_cols].skew()
    estatisticas["Variancia"] = df[num_cols].var()

    estatisticas.to_csv(
        TABLE_DIR / "estatisticas_descritivas.csv"
    )

    return estatisticas


def analisar_perfil_por_churn(df, num_cols):

    dados = []

    for col in num_cols:

        for churn in [0, 1]:

            grupo = df.loc[
                df[TARGET_COL] == churn, col
            ]

            dados.append({
                "Variavel": col,
                "Churn": churn,
                "Quantidade": grupo.count(),
                "Media": grupo.mean(),
                "Mediana": grupo.median(),
                "Desvio_Padrao": grupo.std(),
                "Minimo": grupo.min(),
                "Maximo": grupo.max()
            })

    resultado = pd.DataFrame(dados)

    resultado.to_csv(
        TABLE_DIR / "perfil_por_churn.csv",
        index=False
    )

    return resultado


# ---------------------------------------------------------
# 3. DISTRIBUIÇÃO DAS VARIÁVEIS NUMÉRICAS
# ---------------------------------------------------------

def gerar_graficos_numericos(df, num_cols):

    if not num_cols:
        return

    n_cols = 3
    n_rows = int(np.ceil(len(num_cols) / n_cols))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(16, 5 * n_rows)
    )

    axes = np.array(axes).reshape(-1)

    for i, col in enumerate(num_cols):

        sns.histplot(
            data=df,
            x=col,
            hue=TARGET_COL,
            bins=30,
            kde=True,
            element="step",
            stat="density",
            common_norm=False,
            ax=axes[i]
        )

        axes[i].set_title(
            f"Distribuição de {col} por Churn"
        )

    for ax in axes[len(num_cols):]:
        ax.set_visible(False)

    fig.tight_layout()

    fig.savefig(
        GRAPH_DIR / "distribuicao_numericas.png",
        dpi=300
    )

    plt.close(fig)


# ---------------------------------------------------------
# 4. ANÁLISE DE OUTLIERS
# ---------------------------------------------------------

def analisar_outliers(df, num_cols):

    resultados = []

    for col in num_cols:

        dados = df[col].dropna()

        q1 = dados.quantile(0.25)
        q3 = dados.quantile(0.75)

        iqr = q3 - q1

        limite_inf = q1 - IQR_FACTOR * iqr
        limite_sup = q3 + IQR_FACTOR * iqr

        outliers = (
            (df[col] < limite_inf) |
            (df[col] > limite_sup)
        )

        for churn in [0, 1]:

            grupo = df[df[TARGET_COL] == churn]

            outliers_grupo = (
                (grupo[col] < limite_inf) |
                (grupo[col] > limite_sup)
            )

            resultados.append({
                "Variavel": col,
                "Churn": churn,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "Limite_Inferior": limite_inf,
                "Limite_Superior": limite_sup,
                "Total_Outliers": int(
                    outliers_grupo.sum()
                ),
                "Percentual_Outliers": (
                    outliers_grupo.sum() / len(grupo) * 100
                    if len(grupo) > 0 else 0
                )
            })

    resultado = pd.DataFrame(resultados)

    resultado.to_csv(
        TABLE_DIR / "analise_outliers.csv",
        index=False
    )

    # Boxplots separados por situação de churn
    if num_cols:

        n_cols = 3
        n_rows = int(np.ceil(len(num_cols) / n_cols))

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(16, 5 * n_rows)
        )

        axes = np.array(axes).reshape(-1)

        for i, col in enumerate(num_cols):

            sns.boxplot(
                data=df,
                x=TARGET_COL,
                y=col,
                ax=axes[i]
            )

            axes[i].set_title(
                f"Outliers em {col}"
            )

            axes[i].set_xticks([0, 1])
            axes[i].set_xticklabels(
                ["Permaneceram", "Cancelaram"]
            )

        for ax in axes[len(num_cols):]:
            ax.set_visible(False)

        fig.tight_layout()

        fig.savefig(
            GRAPH_DIR / "boxplots_outliers.png",
            dpi=300
        )

        plt.close(fig)

    return resultado


# ---------------------------------------------------------
# 5. ANÁLISE DAS VARIÁVEIS CATEGÓRICAS
# ---------------------------------------------------------

def analisar_categoricas(df, cat_cols):

    resultados = []

    for col in cat_cols:

        tabela = (
            df.groupby(col, dropna=False)[TARGET_COL]
            .agg(["count", "mean"])
            .reset_index()
        )

        tabela.columns = [
            "Categoria",
            "Quantidade",
            "Taxa_Churn"
        ]

        tabela["Variavel"] = col

        # Categorias com poucas ocorrências são
        # mantidas no CSV, mas não precisam aparecer no gráfico.
        tabela.to_csv(
            TABLE_DIR / f"categorica_{col}.csv",
            index=False
        )

        tabela_filtrada = tabela[
            tabela["Quantidade"] >= MIN_CATEGORY_COUNT
        ]

        if not tabela_filtrada.empty:

            tabela_plot = tabela_filtrada.sort_values(
                "Taxa_Churn",
                ascending=False
            ).head(MAX_CATEGORICAL_GRAPHS)

            plt.figure(figsize=(10, 6))

            ax = sns.barplot(
                data=tabela_plot,
                x="Taxa_Churn",
                y="Categoria"
            )

            ax.set_xlim(0, 1)

            plt.title(
                f"Taxa de Churn por {col}"
            )

            plt.xlabel("Taxa de Churn")
            plt.ylabel(col)

            plt.tight_layout()

            plt.savefig(
                GRAPH_DIR / f"churn_categoria_{col}.png",
                dpi=300
            )

            plt.close()

        resultados.append(tabela)

    if resultados:

        consolidado = pd.concat(
            resultados,
            ignore_index=True
        )

        consolidado.to_csv(
            TABLE_DIR / "taxas_churn_categoricas.csv",
            index=False
        )

        return consolidado

    return pd.DataFrame()


# ---------------------------------------------------------
# 6. CORRELAÇÕES NUMÉRICAS
# ---------------------------------------------------------

def analisar_correlacoes(df, num_cols):

    if not num_cols:
        return pd.DataFrame()

    correlacoes = df[
        num_cols + [TARGET_COL]
    ].corr(method="pearson")

    correlacoes.to_csv(
        TABLE_DIR / "correlacoes.csv"
    )

    plt.figure(
        figsize=(
            max(10, len(correlacoes.columns)),
            max(8, len(correlacoes.columns))
        )
    )

    sns.heatmap(
        correlacoes,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True
    )

    plt.title("Matriz de Correlação de Pearson")

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "correlacao_numericas.png",
        dpi=300
    )

    plt.close()

    # Ranking das correlações com Churned
    ranking = (
        correlacoes[TARGET_COL]
        .drop(TARGET_COL)
        .sort_values(
            key=abs,
            ascending=False
        )
        .reset_index()
    )

    ranking.columns = [
        "Variavel",
        "Correlacao_Com_Churn"
    ]

    ranking.to_csv(
        TABLE_DIR / "ranking_correlacoes_churn.csv",
        index=False
    )

    return correlacoes


# ---------------------------------------------------------
# 7. VALORES AUSENTES
# ---------------------------------------------------------

def analisar_valores_ausentes(df):

    ausentes = pd.DataFrame({
        "Quantidade": df.isna().sum(),
        "Percentual": (
            df.isna().sum() / len(df) * 100
        )
    })

    ausentes = ausentes[
        ausentes["Quantidade"] > 0
    ].sort_values(
        "Percentual",
        ascending=False
    )

    ausentes.to_csv(
        TABLE_DIR / "valores_ausentes.csv"
    )

    if not ausentes.empty:

        plt.figure(figsize=(10, 6))

        sns.barplot(
            x=ausentes["Percentual"],
            y=ausentes.index
        )

        plt.title("Percentual de Valores Ausentes")
        plt.xlabel("% de valores ausentes")
        plt.ylabel("Variável")

        plt.tight_layout()

        plt.savefig(
            GRAPH_DIR / "valores_ausentes.png",
            dpi=300
        )

        plt.close()

    return ausentes


# ---------------------------------------------------------
# 8. RELATÓRIO TEXTUAL
# ---------------------------------------------------------

def gerar_relatorio(
    df,
    churn,
    estatisticas,
    perfil,
    outliers,
    correlacoes,
    ausentes
):

    caminho = REPORT_DIR / "relatorio_exploratorio.txt"

    with open(caminho, "w", encoding="utf-8") as arquivo:

        arquivo.write("=" * 70 + "\n")
        arquivo.write("RELATORIO DE ANALISE EXPLORATORIA\n")
        arquivo.write("=" * 70 + "\n\n")

        arquivo.write("1. DIMENSOES DA BASE\n")
        arquivo.write(f"Registros: {len(df)}\n")
        arquivo.write(f"Variaveis: {len(df.columns)}\n\n")

        arquivo.write("2. DISTRIBUICAO DO CHURN\n")
        arquivo.write(churn.to_string())
        arquivo.write("\n\n")

        arquivo.write("3. ESTATISTICAS DESCRITIVAS\n")
        arquivo.write(estatisticas.to_string())
        arquivo.write("\n\n")

        arquivo.write("4. PERFIL NUMERICO POR CHURN\n")
        arquivo.write(perfil.to_string(index=False))
        arquivo.write("\n\n")

        arquivo.write("5. OUTLIERS POR VARIAVEL E CHURN\n")
        arquivo.write(outliers.to_string(index=False))
        arquivo.write("\n\n")

        arquivo.write("6. CORRELACOES COM CHURN\n")

        if not correlacoes.empty:

            ranking = (
                correlacoes[TARGET_COL]
                .drop(TARGET_COL)
                .sort_values(key=abs, ascending=False)
            )

            arquivo.write(ranking.to_string())

        arquivo.write("\n\n")

        arquivo.write("7. VALORES AUSENTES\n")
        arquivo.write(
            ausentes.to_string()
            if not ausentes.empty
            else "Nenhum valor ausente encontrado."
        )

        arquivo.write("\n\n")
        arquivo.write("=" * 70 + "\n")
        arquivo.write("FIM DO RELATORIO\n")

    print(f"Relatorio salvo em: {caminho}")


# ---------------------------------------------------------
# EXECUÇÃO PRINCIPAL
# ---------------------------------------------------------

def executar_analise():

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    print("\nCarregando base...")
    df = carregar_base()

    num_cols, cat_cols = identificar_variaveis(df)

    print(f"Registros: {len(df)}")
    print(f"Variaveis numericas: {len(num_cols)}")
    print(f"Variaveis categoricas: {len(cat_cols)}")

    print("\n1. Distribuicao do churn...")
    churn = analisar_distribuicao_churn(df)

    print("\n2. Estatisticas descritivas...")
    estatisticas = analisar_estatisticas_numericas(
        df, num_cols
    )

    perfil = analisar_perfil_por_churn(
        df, num_cols
    )

    print("\n3. Distribuicoes numericas...")
    gerar_graficos_numericos(
        df, num_cols
    )

    print("\n4. Analise de outliers...")
    outliers = analisar_outliers(
        df, num_cols
    )

    print("\n5. Analise categorica...")
    analisar_categoricas(
        df, cat_cols
    )

    print("\n6. Correlacoes...")
    correlacoes = analisar_correlacoes(
        df, num_cols
    )

    print("\n7. Valores ausentes...")
    ausentes = analisar_valores_ausentes(df)

    print("\n8. Gerando relatorio...")
    gerar_relatorio(
        df,
        churn,
        estatisticas,
        perfil,
        outliers,
        correlacoes,
        ausentes
    )

    print("\n" + "=" * 60)
    print("ANALISE EXPLORATORIA CONCLUIDA!")
    print(f"Resultados: {REPORT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    executar_analise()


