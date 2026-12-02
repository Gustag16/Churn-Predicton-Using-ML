"""
separacao_dados.py

Separa a base original em treino (50%), validacao (25%) e teste (25%),
mantendo a proporcao de Churned em cada conjunto.

O alvo Churned e salvo separadamente. City e descartada, conforme o
pre-processamento utilizado anteriormente no projeto.

Execucao:
    python separacao_dados.py
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------- CONFIGURACAO ----------------
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "raw" / "ecommerce_churn.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "kmeans"
REPORT_DIR = BASE_DIR / "reports" / "unsupervised"

TARGET = "Churned"
DROP_COLUMNS = ["City"]       # manter alinhado ao preprocessing anterior
RANDOM_STATE = 42
TEST_SIZE = 0.25
VALIDATION_SIZE_OF_REMAINDER = 1 / 3  # 25% do total, apos separar 25% teste
# ----------------------------------------------


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Base nao encontrada: {INPUT_FILE}\n"
            "Coloque ecommerce_churn.csv em data/raw/ ou ajuste INPUT_FILE."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)
    if TARGET not in df.columns:
        raise ValueError(f"A coluna alvo '{TARGET}' nao existe na base.")

    # Remove linhas sem alvo: nao e possivel estratificar sem a classe.
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="raise").astype(int)

    valores_alvo = set(df[TARGET].unique())
    if not valores_alvo.issubset({0, 1}):
        raise ValueError(
            f"'{TARGET}' deve estar codificada como 0/1. Valores encontrados: "
            f"{sorted(valores_alvo)}"
        )

    # A base de features nao deve conter o alvo.
    drop_existentes = [c for c in DROP_COLUMNS if c in df.columns]
    X = df.drop(columns=[TARGET] + drop_existentes)
    y = df[TARGET]

    # 50% treino e 50% temporario; depois divide o temporario em 25% + 25%.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.50,
        stratify=y,
        random_state=RANDOM_STATE
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE
    )

    conjuntos = {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }

    for nome, (X_part, y_part) in conjuntos.items():
        X_part.to_csv(OUTPUT_DIR / f"X_{nome}.csv", index=False)
        y_part.to_frame(TARGET).to_csv(
            OUTPUT_DIR / f"y_{nome}.csv", index=False
        )

    resumo = []
    for nome, (X_part, y_part) in conjuntos.items():
        resumo.append({
            "conjunto": nome,
            "registros": len(X_part),
            "churn_0": int((y_part == 0).sum()),
            "churn_1": int((y_part == 1).sum()),
            "taxa_churn": float(y_part.mean()),
        })

    resumo_df = pd.DataFrame(resumo)
    resumo_df.to_csv(REPORT_DIR / "resumo_separacao.csv", index=False)

    print("\nSeparacao concluida.")
    print(resumo_df.to_string(index=False))
    print(f"\nArquivos salvos em: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
