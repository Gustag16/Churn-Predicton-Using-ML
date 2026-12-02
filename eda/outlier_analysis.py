
"""
src/analise_outliers.py

Análise independente de outliers utilizando o método IQR.

- Calcula limites utilizando exclusivamente o conjunto de treino.
- Analisa treino, validação e teste com os mesmos limites.
- Não modifica os datasets originais.
- Gera relatórios CSV e TXT para documentação do projeto.

Execução:
    python eda/outlier_analysis.py
"""

from pathlib import Path
import pandas as pd

# ---------------------------------------------------------
# CONFIGURAÇÕES
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports" / "eda" / "outliers"

TRAIN_FILE = PROCESSED_DIR / "X_train_unscaled.csv"
VAL_FILE = PROCESSED_DIR / "X_val_unscaled.csv"
TEST_FILE = PROCESSED_DIR / "X_test_unscaled.csv"

IQR_FACTOR = 1.5


# ---------------------------------------------------------
# CARREGAMENTO
# ---------------------------------------------------------

def carregar_datasets():
    """Carrega os conjuntos já processados."""

    for arquivo in [TRAIN_FILE, VAL_FILE, TEST_FILE]:
        if not arquivo.exists():
            raise FileNotFoundError(
                f"Arquivo não encontrado: {arquivo}"
            )

    train = pd.read_csv(TRAIN_FILE)
    val = pd.read_csv(VAL_FILE)
    test = pd.read_csv(TEST_FILE)

    return train, val, test


# ---------------------------------------------------------
# IDENTIFICAÇÃO DAS VARIÁVEIS
# ---------------------------------------------------------

def identificar_colunas_numericas(df):
    """
    Seleciona somente as variáveis numéricas originais.

    As colunas com prefixo 'num__' são provenientes
    das variáveis numéricas do preprocessing.py.

    Colunas categóricas codificadas com One-Hot são
    desconsideradas.
    """

    return [
        col for col in df.columns
        if col.startswith("num__")
    ]


# ---------------------------------------------------------
# CÁLCULO DOS LIMITES IQR
# ---------------------------------------------------------

def calcular_limites_iqr(train, num_cols):
    """
    Calcula os limites inferior e superior utilizando
    exclusivamente os dados de treinamento.
    """

    limites = {}

    for col in num_cols:

        q1 = train[col].quantile(0.25)
        q3 = train[col].quantile(0.75)

        iqr = q3 - q1

        limite_inferior = q1 - IQR_FACTOR * iqr
        limite_superior = q3 + IQR_FACTOR * iqr

        limites[col] = {
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "Limite_Inferior": limite_inferior,
            "Limite_Superior": limite_superior
        }

    return limites


# ---------------------------------------------------------
# ANÁLISE DOS OUTLIERS
# ---------------------------------------------------------

def analisar_dataset(df, limites, nome_dataset):
    """
    Identifica outliers utilizando os limites calculados
    a partir do conjunto de treinamento.

    Não remove nem modifica valores.
    """

    resultados = []
    linhas_com_outlier = set()

    for col, valores in limites.items():

        limite_inf = valores["Limite_Inferior"]
        limite_sup = valores["Limite_Superior"]

        abaixo = df[col] < limite_inf
        acima = df[col] > limite_sup

        outliers = abaixo | acima

        indices = df.index[outliers]
        linhas_com_outlier.update(indices)

        resultados.append({
            "Dataset": nome_dataset,
            "Variavel": col.replace("num__", ""),
            "Q1_Treino": valores["Q1"],
            "Q3_Treino": valores["Q3"],
            "IQR_Treino": valores["IQR"],
            "Limite_Inferior": limite_inf,
            "Limite_Superior": limite_sup,
            "Valor_Minimo": df[col].min(),
            "Valor_Maximo": df[col].max(),
            "Outliers_Inferiores": int(abaixo.sum()),
            "Outliers_Superiores": int(acima.sum()),
            "Total_Outliers": int(outliers.sum()),
            "Percentual_Outliers": (
                outliers.sum() / len(df) * 100
                if len(df) > 0 else 0
            )
        })

    total_registros = len(df)
    registros_com_outlier = len(linhas_com_outlier)

    resumo = {
        "Dataset": nome_dataset,
        "Total_Registros": total_registros,
        "Total_Variaveis": len(limites),
        "Registros_Com_Outlier": registros_com_outlier,
        "Registros_Sem_Outlier": (
            total_registros - registros_com_outlier
        ),
        "Percentual_Registros_Com_Outlier": (
            registros_com_outlier / total_registros * 100
            if total_registros > 0 else 0
        )
    }

    return resultados, resumo


# ---------------------------------------------------------
# GERAÇÃO DO RELATÓRIO TXT
# ---------------------------------------------------------

def gerar_relatorio_txt(detalhes, resumos):
    """Gera um relatório textual com os principais resultados."""

    caminho = REPORT_DIR / "relatorio_outliers.txt"

    with open(caminho, "w", encoding="utf-8") as arquivo:

        arquivo.write("=" * 70 + "\n")
        arquivo.write("RELATORIO DE ANALISE DE OUTLIERS\n")
        arquivo.write("Metodo: Intervalo Interquartil (IQR)\n")
        arquivo.write(f"Fator IQR: {IQR_FACTOR}\n")
        arquivo.write("=" * 70 + "\n\n")

        arquivo.write(
            "Os limites foram calculados exclusivamente "
            "com o conjunto de treinamento.\n"
        )
        arquivo.write(
            "Os mesmos limites foram aplicados à validação e ao teste.\n\n"
        )

        for resumo in resumos:

            arquivo.write("-" * 70 + "\n")
            arquivo.write(f"CONJUNTO: {resumo['Dataset']}\n")
            arquivo.write("-" * 70 + "\n")

            arquivo.write(
                f"Total de registros: "
                f"{resumo['Total_Registros']}\n"
            )

            arquivo.write(
                f"Variaveis analisadas: "
                f"{resumo['Total_Variaveis']}\n"
            )

            arquivo.write(
                f"Registros com outliers: "
                f"{resumo['Registros_Com_Outlier']}\n"
            )

            arquivo.write(
                f"Registros sem outliers: "
                f"{resumo['Registros_Sem_Outlier']}\n"
            )

            arquivo.write(
                f"Percentual de registros com outliers: "
                f"{resumo['Percentual_Registros_Com_Outlier']:.2f}%\n\n"
            )

            arquivo.write("Outliers por variavel:\n")

            for item in detalhes:

                if item["Dataset"] != resumo["Dataset"]:
                    continue

                arquivo.write(
                    f"\n{item['Variavel']}:\n"
                    f"  Limite inferior: {item['Limite_Inferior']:.4f}\n"
                    f"  Limite superior: {item['Limite_Superior']:.4f}\n"
                    f"  Outliers inferiores: {item['Outliers_Inferiores']}\n"
                    f"  Outliers superiores: {item['Outliers_Superiores']}\n"
                    f"  Total: {item['Total_Outliers']}\n"
                    f"  Percentual: {item['Percentual_Outliers']:.2f}%\n"
                )

            arquivo.write("\n")

    print(f"Relatorio TXT salvo em: {caminho}")


# ---------------------------------------------------------
# EXECUÇÃO PRINCIPAL
# ---------------------------------------------------------

def executar_analise():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nCarregando datasets...")
    train, val, test = carregar_datasets()

    num_cols = identificar_colunas_numericas(train)

    if not num_cols:
        raise ValueError(
            "Nenhuma coluna numérica com prefixo 'num__' encontrada."
        )

    print(f"\nVariaveis numericas encontradas: {len(num_cols)}")

    print("\nCalculando limites IQR com o treinamento...")
    limites = calcular_limites_iqr(train, num_cols)

    datasets = [
        ("Treinamento", train),
        ("Validacao", val),
        ("Teste", test)
    ]

    todos_detalhes = []
    todos_resumos = []

    for nome, df in datasets:

        print(f"\nAnalisando conjunto: {nome}")

        detalhes, resumo = analisar_dataset(
            df,
            limites,
            nome
        )

        todos_detalhes.extend(detalhes)
        todos_resumos.append(resumo)

        print(
            f"Registros com outliers: "
            f"{resumo['Registros_Com_Outlier']} "
            f"({resumo['Percentual_Registros_Com_Outlier']:.2f}%)"
        )

    # -----------------------------------------------------
    # SALVAMENTO DOS RESULTADOS
    # -----------------------------------------------------

    df_detalhes = pd.DataFrame(todos_detalhes)
    df_resumos = pd.DataFrame(todos_resumos)

    df_detalhes.to_csv(
        REPORT_DIR / "outliers_por_variavel.csv",
        index=False
    )

    df_resumos.to_csv(
        REPORT_DIR / "resumo_outliers.csv",
        index=False
    )

    gerar_relatorio_txt(todos_detalhes, todos_resumos)

    print("\n" + "=" * 60)
    print("ANALISE CONCLUIDA!")
    print(f"Resultados salvos em: {REPORT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    executar_analise()