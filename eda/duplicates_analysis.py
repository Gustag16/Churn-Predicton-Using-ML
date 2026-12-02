
"""
Análise independente de registros duplicados.

- Identifica duplicatas dentro de cada conjunto.
- Identifica duplicatas entre treino, validação e teste.
- Calcula estatísticas e percentuais.
- Gera relatórios CSV e TXT.
- Não remove nem modifica os datasets originais.

Execução:
    python eda/duplicates_analysis.py
"""

from pathlib import Path
import pandas as pd

# ---------------------------------------------------------
# CONFIGURAÇÕES
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports" / "eda" / "duplicatas"

TRAIN_FILE = PROCESSED_DIR / "X_train_unscaled.csv"
VAL_FILE = PROCESSED_DIR / "X_val_unscaled.csv"
TEST_FILE = PROCESSED_DIR / "X_test_unscaled.csv"


# ---------------------------------------------------------
# CARREGAMENTO
# ---------------------------------------------------------

def carregar_datasets():
    """Carrega os conjuntos de dados já processados."""

    arquivos = {
        "Treinamento": TRAIN_FILE,
        "Validacao": VAL_FILE,
        "Teste": TEST_FILE
    }

    datasets = {}

    for nome, caminho in arquivos.items():

        if not caminho.exists():
            raise FileNotFoundError(
                f"Arquivo não encontrado: {caminho}"
            )

        datasets[nome] = pd.read_csv(caminho)

    return datasets


# ---------------------------------------------------------
# ANÁLISE DE DUPLICATAS INTERNAS
# ---------------------------------------------------------

def analisar_duplicatas_internas(datasets):
    """
    Identifica registros duplicados dentro de cada conjunto.

    keep='first' significa que a primeira ocorrência
    é considerada original e as seguintes são duplicatas.
    """

    resultados = []

    for nome, df in datasets.items():

        duplicatas = df.duplicated(keep="first")

        total = len(df)
        quantidade = int(duplicatas.sum())

        percentual = (
            quantidade / total * 100
            if total > 0 else 0
        )

        resultados.append({
            "Dataset": nome,
            "Total_Registros": total,
            "Registros_Duplicados": quantidade,
            "Registros_Unicos": total - quantidade,
            "Percentual_Duplicatas": percentual
        })

    return pd.DataFrame(resultados)


# ---------------------------------------------------------
# ANÁLISE DE DUPLICATAS ENTRE CONJUNTOS
# ---------------------------------------------------------

def analisar_duplicatas_entre_conjuntos(datasets):
    """
    Identifica registros iguais presentes em conjuntos diferentes.

    Cada linha recebe uma identificação baseada no conteúdo
    completo de suas colunas.

    A análise considera também a ocorrência de registros
    repetidos dentro de um mesmo conjunto.
    """

    registros = []

    for nome, df in datasets.items():

        # Normaliza os índices para facilitar a identificação
        df = df.reset_index(drop=True)

        for indice, linha in df.iterrows():

            registros.append({
                "Dataset": nome,
                "Indice_Original": indice,
                "Assinatura": tuple(linha.tolist())
            })

    df_registros = pd.DataFrame(registros)

    # Agrupa registros com conteúdo integralmente igual
    grupos = df_registros.groupby(
        "Assinatura",
        dropna=False,
        sort=False
    )

    detalhes = []
    resumo = []

    for assinatura, grupo in grupos:

        conjuntos = grupo["Dataset"].unique().tolist()

        # Só interessa a comparação entre conjuntos diferentes
        if len(conjuntos) <= 1:
            continue

        ocorrencias = len(grupo)

        detalhes.append({
            "Assinatura": repr(assinatura),
            "Conjuntos_Encontrados": ", ".join(conjuntos),
            "Quantidade_Conjuntos": len(conjuntos),
            "Total_Ocorrencias": ocorrencias,
            "Indices_Originais": "; ".join(
                f"{row.Dataset}:{row.Indice_Original}"
                for row in grupo.itertuples()
            )
        })

        resumo.append({
            "Conjuntos_Encontrados": ", ".join(conjuntos),
            "Quantidade_Conjuntos": len(conjuntos),
            "Total_Ocorrencias": ocorrencias
        })

    df_detalhes = pd.DataFrame(detalhes)

    if df_detalhes.empty:
        df_detalhes = pd.DataFrame(columns=[
            "Assinatura",
            "Conjuntos_Encontrados",
            "Quantidade_Conjuntos",
            "Total_Ocorrencias",
            "Indices_Originais"
        ])

    return df_detalhes


# ---------------------------------------------------------
# RESUMO GERAL
# ---------------------------------------------------------

def gerar_resumo_geral(datasets, duplicatas_internas,
                       duplicatas_entre):

    total_registros = sum(
        len(df) for df in datasets.values()
    )

    total_duplicatas_internas = int(
        duplicatas_internas["Registros_Duplicados"].sum()
    )

    total_grupos_entre = len(duplicatas_entre)

    # Cada grupo entre conjuntos possui pelo menos
    # duas ocorrências. Contamos as ocorrências adicionais.
    ocorrencias_adicionais = int(
        (
            duplicatas_entre["Total_Ocorrencias"] - 1
        ).sum()
    ) if total_grupos_entre > 0 else 0

    return pd.DataFrame([{
        "Total_Registros": total_registros,
        "Total_Duplicatas_Internas": total_duplicatas_internas,
        "Grupos_Duplicados_Entre_Conjuntos": total_grupos_entre,
        "Ocorrencias_Adicionais_Entre_Conjuntos": (
            ocorrencias_adicionais
        )
    }])


# ---------------------------------------------------------
# RELATÓRIO TXT
# ---------------------------------------------------------

def gerar_relatorio_txt(
    duplicatas_internas,
    duplicatas_entre,
    resumo_geral
):
    """Gera relatório textual com os resultados da análise."""

    caminho = REPORT_DIR / "relatorio_duplicatas.txt"

    with open(caminho, "w", encoding="utf-8") as arquivo:

        arquivo.write("=" * 70 + "\n")
        arquivo.write("RELATORIO DE ANALISE DE DUPLICATAS\n")
        arquivo.write("=" * 70 + "\n\n")

        arquivo.write("1. RESUMO GERAL\n")
        arquivo.write("-" * 70 + "\n")

        for coluna, valor in resumo_geral.iloc[0].items():

            arquivo.write(f"{coluna}: {valor}\n")

        arquivo.write("\n2. DUPLICATAS INTERNAS\n")
        arquivo.write("-" * 70 + "\n")

        for _, linha in duplicatas_internas.iterrows():

            arquivo.write(f"\nConjunto: {linha['Dataset']}\n")
            arquivo.write(
                f"Total de registros: {linha['Total_Registros']}\n"
            )
            arquivo.write(
                f"Duplicatas: {linha['Registros_Duplicados']}\n"
            )
            arquivo.write(
                f"Registros únicos: {linha['Registros_Unicos']}\n"
            )
            arquivo.write(
                f"Percentual de duplicatas: "
                f"{linha['Percentual_Duplicatas']:.2f}%\n"
            )

        arquivo.write("\n3. DUPLICATAS ENTRE CONJUNTOS\n")
        arquivo.write("-" * 70 + "\n")

        if duplicatas_entre.empty:

            arquivo.write(
                "Nenhuma duplicata entre conjuntos foi identificada.\n"
            )

        else:

            for _, linha in duplicatas_entre.iterrows():

                arquivo.write(
                    f"\nConjuntos: {linha['Conjuntos_Encontrados']}\n"
                )

                arquivo.write(
                    f"Quantidade de conjuntos: "
                    f"{linha['Quantidade_Conjuntos']}\n"
                )

                arquivo.write(
                    f"Total de ocorrências: "
                    f"{linha['Total_Ocorrencias']}\n"
                )

                arquivo.write(
                    f"Índices: {linha['Indices_Originais']}\n"
                )

        arquivo.write("\n" + "=" * 70 + "\n")
        arquivo.write("FIM DO RELATORIO\n")
        arquivo.write("=" * 70 + "\n")

    print(f"Relatório TXT salvo em: {caminho}")


# ---------------------------------------------------------
# EXECUÇÃO PRINCIPAL
# ---------------------------------------------------------

def executar_analise():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nCarregando datasets...")
    datasets = carregar_datasets()

    print("\nAnalisando duplicatas internas...")
    duplicatas_internas = analisar_duplicatas_internas(
        datasets
    )

    print("\nAnalisando duplicatas entre conjuntos...")
    duplicatas_entre = analisar_duplicatas_entre_conjuntos(
        datasets
    )

    print("\nGerando resumo geral...")
    resumo_geral = gerar_resumo_geral(
        datasets,
        duplicatas_internas,
        duplicatas_entre
    )

    # -----------------------------------------------------
    # SALVAMENTO DOS RESULTADOS
    # -----------------------------------------------------

    duplicatas_internas.to_csv(
        REPORT_DIR / "duplicatas_internas.csv",
        index=False
    )

    duplicatas_entre.to_csv(
        REPORT_DIR / "duplicatas_entre_conjuntos.csv",
        index=False
    )

    resumo_geral.to_csv(
        REPORT_DIR / "resumo_geral.csv",
        index=False
    )

    gerar_relatorio_txt(
        duplicatas_internas,
        duplicatas_entre,
        resumo_geral
    )

    # -----------------------------------------------------
    # EXIBIÇÃO NO TERMINAL
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("RESULTADO DA ANALISE DE DUPLICATAS")
    print("=" * 60)

    print("\nDuplicatas internas:")
    print(duplicatas_internas.to_string(index=False))

    print("\nDuplicatas entre conjuntos:")
    print(
        f"Grupos encontrados: {len(duplicatas_entre)}"
    )

    print("\nResumo geral:")
    print(resumo_geral.to_string(index=False))

    print("\n" + "=" * 60)
    print("ANALISE CONCLUIDA!")
    print(f"Resultados salvos em: {REPORT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    executar_analise()