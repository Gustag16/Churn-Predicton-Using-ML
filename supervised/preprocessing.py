"""
src/preprocessing.py

Pipeline compartilhado de limpeza, divisão estratificada (50/25/25)
e pré-processamento sem vazamento de dados (data leakage).

Uso:
    python supervised/preprocessing.py
"""

from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Configurações globais (alinhadas entre os dois integrantes)
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TARGET_COL = "Churned"
COLS_TO_DROP = ["City"]  # Alta cardinalidade: prejudica árvores e distâncias

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "ecommerce_churn.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"


def limpar_erros_dominio(df: pd.DataFrame) -> pd.DataFrame:
    """
    Corrige apenas valores fisicamente impossiveis identificados na EDA
    (regras fixas de dominio -> nao causam data leakage).
    Outliers comportamentais reais sao preservados.
    """
    df = df.copy()

    # Idades impossiveis (< 13 ou > 100) viram NaN para imputacao pela mediana do treino
    df.loc[(df["Age"] < 13) | (df["Age"] > 100), "Age"] = np.nan

    # Quantidade negativa de compras vira NaN para imputacao pela mediana do treino
    df.loc[df["Total_Purchases"] < 0, "Total_Purchases"] = np.nan

    # Taxas percentuais limitadas ao intervalo valido [0, 100]
    for col in ["Cart_Abandonment_Rate", "Discount_Usage_Rate", "Returns_Rate", "Email_Open_Rate"]:
        if col in df.columns:
            df[col] = df[col].clip(lower=0, upper=100)

    return df


def inspecionar_base(df: pd.DataFrame) -> None:
    """Imprime um resumo rápido da base bruta para conferência inicial."""
    print("=" * 60)
    print(f"Dimensões da base bruta: {df.shape[0]} linhas x {df.shape[1]} colunas")
    print("\nDistribuição da variável alvo (Churned):")
    print(df[TARGET_COL].value_counts(dropna=False, normalize=True).mul(100).round(2))

    nulos = df.isna().sum()
    nulos = nulos[nulos > 0]
    print("\nColunas com valores ausentes (NaN):")
    if nulos.empty:
        print("Nenhum valor ausente encontrado.")
    else:
        print(nulos.sort_values(ascending=False))
    print("=" * 60)


def criar_preprocessadores(num_cols: list[str], cat_cols: list[str]):
    """
    Cria dois ColumnTransformers:
      1. scaled:   imputação + Z-score nos numéricos + One-Hot nos categóricos
                   (usado por k-NN, MLP, Naïve Bayes e K-Means)
      2. unscaled: imputação sem Z-score nos numéricos + One-Hot nos categóricos
                   (usado por Árvore de Decisão para manter regras legíveis)
    """
    num_pipeline_scaled = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),  # Z-score: z = (x - media) / desvio_padrao
    ])

    num_pipeline_unscaled = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor_scaled = ColumnTransformer(
        transformers=[
            ("num", num_pipeline_scaled, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
    )

    preprocessor_unscaled = ColumnTransformer(
        transformers=[
            ("num", num_pipeline_unscaled, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
    )

    return preprocessor_scaled, preprocessor_unscaled


def transformar_para_df(preprocessor: ColumnTransformer, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
    """Aplica fit_transform (no treino) ou transform (validação/teste) preservando nomes das colunas."""
    matriz = preprocessor.fit_transform(X) if fit else preprocessor.transform(X)
    nomes_colunas = preprocessor.get_feature_names_out()
    return pd.DataFrame(matriz, columns=nomes_colunas, index=X.index)


def executar_preprocessamento() -> None:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado em '{RAW_DATA_PATH}'. "
            "Baixe o dataset e salve-o com esse nome antes de rodar o script."
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Carregamento e inspeção rápida
    df = pd.read_csv(RAW_DATA_PATH)
    inspecionar_base(df)

    df = limpar_erros_dominio(df)

    # Remove linhas que porventura tenham o alvo ausente e garante tipo inteiro (0/1)
    df = df.dropna(subset=[TARGET_COL]).copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    # Remove colunas descartadas (ex.: City)
    df = df.drop(columns=COLS_TO_DROP, errors="ignore")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # Detecta automaticamente colunas numéricas e categóricas
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()
    print(f"Atributos numéricos ({len(num_cols)}): {num_cols}")
    print(f"Atributos categóricos ({len(cat_cols)}): {cat_cols}\n")

    # 2. Divisão estratificada 50% Treino / 25% Validação / 25% Teste
    #    FEITA ANTES de qualquer imputação ou Z-score para evitar data leakage
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.50,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )

    print(f"Split concluído -> Treino: {len(X_train)} | Validação: {len(X_val)} | Teste: {len(X_test)}")

    # 3. Ajuste (.fit) SOMENTE no treino e aplicação (.transform) em validação e teste
    prep_scaled, prep_unscaled = criar_preprocessadores(num_cols, cat_cols)

    X_train_scaled = transformar_para_df(prep_scaled, X_train, fit=True)
    X_val_scaled = transformar_para_df(prep_scaled, X_val, fit=False)
    X_test_scaled = transformar_para_df(prep_scaled, X_test, fit=False)

    X_train_unscaled = transformar_para_df(prep_unscaled, X_train, fit=True)
    X_val_unscaled = transformar_para_df(prep_unscaled, X_val, fit=False)
    X_test_unscaled = transformar_para_df(prep_unscaled, X_test, fit=False)

    # 4. Salvando os conjuntos processados (usados pelos notebooks e scripts de treino)
    X_train_scaled.to_csv(PROCESSED_DIR / "X_train_scaled.csv", index=False)
    X_val_scaled.to_csv(PROCESSED_DIR / "X_val_scaled.csv", index=False)
    X_test_scaled.to_csv(PROCESSED_DIR / "X_test_scaled.csv", index=False)

    X_train_unscaled.to_csv(PROCESSED_DIR / "X_train_unscaled.csv", index=False)
    X_val_unscaled.to_csv(PROCESSED_DIR / "X_val_unscaled.csv", index=False)
    X_test_unscaled.to_csv(PROCESSED_DIR / "X_test_unscaled.csv", index=False)

    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_val.to_csv(PROCESSED_DIR / "y_val.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    # 5. Salvando os pré-processadores treinados (para o simulador Streamlit)
    joblib.dump(prep_scaled, MODELS_DIR / "preprocessor_scaled.joblib")
    joblib.dump(prep_unscaled, MODELS_DIR / "preprocessor_unscaled.joblib")

    print("\nArquivos salvos com sucesso em 'data/processed/' e 'models/'!")


if __name__ == "__main__":
    executar_preprocessamento()