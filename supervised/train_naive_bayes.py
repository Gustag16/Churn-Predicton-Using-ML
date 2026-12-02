"""
supervised/train_naive_bayes.py

Experimento completo de Naïve Bayes Gaussiano (GaussianNB) sobre o dataset de Churn:
  1. Comparação na Validação: GaussianNB padrão vs. GaussianNB com log1p nos atributos muito assimétricos
  2. Ajuste de limiar de probabilidade (threshold) na Validação (F1-Score para Churned = 1)
  3. Avaliação final única no conjunto de Teste (12.500 clientes)
  4. Demonstração prática de probabilidades individuais de churn (predict_proba)
  5. Comparação direta com a Árvore de Decisão salva (models/decision_tree.joblib)

Uso:
    python supervised/train_naive_bayes.py
"""

from pathlib import Path
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "reports" / "supervised" / "nb"
MODELS_DIR = BASE_DIR / "models"

# 5 atributos com maior assimetria positiva identificados na EDA (skew > 1.4)
SKEWED_COLS = [
    "Average_Order_Value",
    "Returns_Rate",
    "Total_Purchases",
    "Days_Since_Last_Purchase",
    "Lifetime_Value",
]


def limpar_nomes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.replace("num__", "").replace("cat__", "") for c in df.columns]
    return df


def carregar_dados():
    """Carrega versões scaled e unscaled preservando exatamente a mesma divisão 50/25/25."""
    X_train_scaled = limpar_nomes(pd.read_csv(PROCESSED_DIR / "X_train_scaled.csv"))
    X_val_scaled = limpar_nomes(pd.read_csv(PROCESSED_DIR / "X_val_scaled.csv"))
    X_test_scaled = limpar_nomes(pd.read_csv(PROCESSED_DIR / "X_test_scaled.csv"))

    X_train_unscaled = limpar_nomes(pd.read_csv(PROCESSED_DIR / "X_train_unscaled.csv"))
    X_val_unscaled = limpar_nomes(pd.read_csv(PROCESSED_DIR / "X_val_unscaled.csv"))
    X_test_unscaled = limpar_nomes(pd.read_csv(PROCESSED_DIR / "X_test_unscaled.csv"))

    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze()
    y_val = pd.read_csv(PROCESSED_DIR / "y_val.csv").squeeze()
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze()

    return (
        X_train_scaled, X_val_scaled, X_test_scaled,
        X_train_unscaled, X_val_unscaled, X_test_unscaled,
        y_train, y_val, y_test,
    )


def preparar_versao_log(X_train_unscaled, X_val_unscaled, X_test_unscaled):
    """
    Aplica log(1 + x) nos atributos muito assimétricos (regra fixa, sem leakage)
    e padroniza com StandardScaler ajustado APENAS no treino.
    """
    X_tr = X_train_unscaled.copy()
    X_va = X_val_unscaled.copy()
    X_te = X_test_unscaled.copy()

    cols_existentes = [c for c in SKEWED_COLS if c in X_tr.columns]
    for df in (X_tr, X_va, X_te):
        for col in cols_existentes:
            df[col] = np.log1p(np.clip(df[col], 0, None))

    scaler = StandardScaler()
    X_tr_arr = scaler.fit_transform(X_tr)
    X_va_arr = scaler.transform(X_va)
    X_te_arr = scaler.transform(X_te)

    X_tr_df = pd.DataFrame(X_tr_arr, columns=X_tr.columns, index=X_tr.index)
    X_va_df = pd.DataFrame(X_va_arr, columns=X_va.columns, index=X_va.index)
    X_te_df = pd.DataFrame(X_te_arr, columns=X_te.columns, index=X_te.index)

    return X_tr_df, X_va_df, X_te_df, scaler


def calcular_metricas(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def ajustar_limiar_validacao(probs_val, y_val):
    """Testa limiares de probabilidade de 0.10 a 0.90 na validação para maximizar F1 (Churn=1)."""
    limiares = np.arange(0.10, 0.91, 0.02)
    registros = []

    for limiar in limiares:
        preds = (probs_val >= limiar).astype(int)
        m = calcular_metricas(y_val, preds)
        registros.append({"limiar": float(limiar), **m})

    df_res = pd.DataFrame(registros)
    melhor = df_res.loc[df_res["f1"].idxmax()]

    # Gráfico: Limiar vs Precisão, Recall e F1 na Validação
    plt.figure(figsize=(8, 5))
    plt.plot(df_res["limiar"], df_res["precision"] * 100, label="Precisão (Churn=1)")
    plt.plot(df_res["limiar"], df_res["recall"] * 100, label="Recall (Churn=1)")
    plt.plot(df_res["limiar"], df_res["f1"] * 100, linewidth=2.5, label="F1-Score (Churn=1)")
    plt.axvline(0.50, color="gray", linestyle=":", label="Limiar padrão (0.50)")
    plt.axvline(
        melhor["limiar"],
        color="crimson",
        linestyle="--",
        label=f"Melhor limiar ({melhor['limiar']:.2f} -> F1={melhor['f1']*100:.1f}%)",
    )
    plt.title("Naïve Bayes: Ajuste do Limiar de Probabilidade na Validação")
    plt.xlabel("Limiar de probabilidade P(Churned=1 | x)")
    plt.ylabel("Métrica (%)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "nb_limiar_validacao.png", dpi=150)
    plt.close()

    return df_res, melhor


def salvar_graficos_nb(y_test, preds_test, probs_test, limiar_escolhido):
    """Gera Matriz de Confusão e Distribuição das Probabilidades de Churn no Teste."""
    # 1. Matriz de Confusão
    cm = confusion_matrix(y_test, preds_test)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Ativo (0)", "Churned (1)"])
    disp.plot(cmap="Oranges", values_format="d")
    plt.title(f"Matriz de Confusão - Naïve Bayes (Teste, limiar={limiar_escolhido:.2f})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "nb_matriz_confusao_teste.png", dpi=150)
    plt.close()

    # 2. Distribuição das Probabilidades Preditas por Classe Real
    plt.figure(figsize=(9, 5))
    plt.hist(
        probs_test[y_test == 0],
        bins=30,
        alpha=0.6,
        density=True,
        label="Classe Real: Ativo (0)",
        color="#2b6cb0",
    )
    plt.hist(
        probs_test[y_test == 1],
        bins=30,
        alpha=0.6,
        density=True,
        label="Classe Real: Churned (1)",
        color="#dd6b20",
    )
    plt.axvline(
        limiar_escolhido,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"Limiar de decisão ({limiar_escolhido:.2f})",
    )
    plt.title("Distribuição das Probabilidades de Churn Estimadas pelo Naïve Bayes (Teste)")
    plt.xlabel("Probabilidade estimada P(Churned=1 | x)")
    plt.ylabel("Densidade")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "nb_distribuicao_probabilidades.png", dpi=150)
    plt.close()


def comparar_com_arvore(m_nb_test, tempo_nb_ms, X_test_unscaled, y_test, log):
    """Carrega models/decision_tree.joblib (se existir) e compara no mesmo conjunto de Teste."""
    dt_path = MODELS_DIR / "decision_tree.joblib"
    if not dt_path.exists():
        log("\n[Aviso] 'models/decision_tree.joblib' não encontrado. Rode train_decision_tree.py para comparação.")
        return

    arvore = joblib.load(dt_path)
    t0 = time.perf_counter()
    preds_dt = arvore.predict(X_test_unscaled)
    tempo_dt_ms = (time.perf_counter() - t0) * 1000
    m_dt_test = calcular_metricas(y_test, preds_dt)

    log("\n" + "=" * 70)
    log("5) COMPARAÇÃO FINAL NO TESTE: ÁRVORE DE DECISÃO vs. NAÏVE BAYES")
    tabela = pd.DataFrame(
        [
            {
                "Modelo": "Árvore de Decisão (CART Pós-poda)",
                "Acurácia": m_dt_test["accuracy"],
                "Precisão (1)": m_dt_test["precision"],
                "Recall (1)": m_dt_test["recall"],
                "F1-Score (1)": m_dt_test["f1"],
                "Predição 12.5k (ms)": tempo_dt_ms,
            },
            {
                "Modelo": "Naïve Bayes (GaussianNB)",
                "Acurácia": m_nb_test["accuracy"],
                "Precisão (1)": m_nb_test["precision"],
                "Recall (1)": m_nb_test["recall"],
                "F1-Score (1)": m_nb_test["f1"],
                "Predição 12.5k (ms)": tempo_nb_ms,
            },
        ]
    )
    log(tabela.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Gráfico comparativo de barras
    metricas = ["Acurácia", "Precisão (1)", "Recall (1)", "F1-Score (1)"]
    vals_dt = [m_dt_test["accuracy"] * 100, m_dt_test["precision"] * 100, m_dt_test["recall"] * 100, m_dt_test["f1"] * 100]
    vals_nb = [m_nb_test["accuracy"] * 100, m_nb_test["precision"] * 100, m_nb_test["recall"] * 100, m_nb_test["f1"] * 100]

    x = np.arange(len(metricas))
    largura = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - largura / 2, vals_dt, largura, label="Árvore de Decisão (CART)", color="#2b6cb0")
    b2 = ax.bar(x + largura / 2, vals_nb, largura, label="Naïve Bayes (GaussianNB)", color="#dd6b20")

    ax.set_title("Comparação no Conjunto de Teste: Árvore de Decisão vs. Naïve Bayes")
    ax.set_ylabel("Desempenho (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(metricas)
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for barras in (b1, b2):
        for barra in barras:
            h = barra.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(barra.get_x() + barra.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "comparacao_ad_vs_nb.png", dpi=150)
    plt.close()


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    linhas_relatorio = []

    def log(texto: str = "") -> None:
        print(texto)
        linhas_relatorio.append(str(texto))

    (
        X_train_sc, X_val_sc, X_test_sc,
        X_train_un, X_val_un, X_test_un,
        y_train, y_val, y_test,
    ) = carregar_dados()

    # 1. Experimento na Validação: GaussianNB padrão vs. com transformação log1p
    log("=" * 70)
    log("1) COMPARAÇÃO DE REPRESENTAÇÃO NA VALIDAÇÃO (LIMIAR PADRÃO = 0.50)")

    t0 = time.perf_counter()
    nb_padrao = GaussianNB()
    nb_padrao.fit(X_train_sc, y_train)
    tempo_treino_padrao = (time.perf_counter() - t0) * 1000
    m_tr_padrao = calcular_metricas(y_train, nb_padrao.predict(X_train_sc))
    m_va_padrao = calcular_metricas(y_val, nb_padrao.predict(X_val_sc))

    log(f"Probabilidades a priori aprendidas -> Ativo (0): {nb_padrao.class_prior_[0]:.4f} | Churned (1): {nb_padrao.class_prior_[1]:.4f}")
    log(f"\n[A] GaussianNB Padrão (dados Z-score) — Treino em {tempo_treino_padrao:.2f} ms")
    log(f"    Treino    -> Acurácia: {m_tr_padrao['accuracy']:.4f} | F1 (Churn=1): {m_tr_padrao['f1']:.4f}")
    log(f"    Validação -> Acurácia: {m_va_padrao['accuracy']:.4f} | Precisão: {m_va_padrao['precision']:.4f} | Recall: {m_va_padrao['recall']:.4f} | F1: {m_va_padrao['f1']:.4f}")

    X_tr_log, X_va_log, X_te_log, scaler_log = preparar_versao_log(X_train_un, X_val_un, X_test_un)
    t0 = time.perf_counter()
    nb_log = GaussianNB()
    nb_log.fit(X_tr_log, y_train)
    tempo_treino_log = (time.perf_counter() - t0) * 1000
    m_tr_log = calcular_metricas(y_train, nb_log.predict(X_tr_log))
    m_va_log = calcular_metricas(y_val, nb_log.predict(X_va_log))

    log(f"\n[B] GaussianNB + log1p nos 5 atributos assimétricos — Treino em {tempo_treino_log:.2f} ms")
    log(f"    Treino    -> Acurácia: {m_tr_log['accuracy']:.4f} | F1 (Churn=1): {m_tr_log['f1']:.4f}")
    log(f"    Validação -> Acurácia: {m_va_log['accuracy']:.4f} | Precisão: {m_va_log['precision']:.4f} | Recall: {m_va_log['recall']:.4f} | F1: {m_va_log['f1']:.4f}")

    if m_va_log["f1"] > m_va_padrao["f1"]:
        modelo_vencedor = nb_log
        usa_log = True
        scaler_usado = scaler_log
        X_val_final, X_test_final = X_va_log, X_te_log
        nome_versao = "GaussianNB + log1p"
    else:
        modelo_vencedor = nb_padrao
        usa_log = False
        scaler_usado = None
        X_val_final, X_test_final = X_val_sc, X_test_sc
        nome_versao = "GaussianNB Padrão"

    log(f"\n-> Versão escolhida na Validação: {nome_versao}")

    # 2. Ajuste de limiar de probabilidade na Validação
    log("\n" + "=" * 70)
    log("2) AJUSTE DO LIMIAR DE DECISÃO P(Churned=1 | x) NA VALIDAÇÃO")
    probs_val = modelo_vencedor.predict_proba(X_val_final)[:, 1]
    _, melhor_limiar = ajustar_limiar_validacao(probs_val, y_val)
    limiar_escolhido = float(melhor_limiar["limiar"])
    log(
        f"Melhor limiar na Validação = {limiar_escolhido:.2f} -> "
        f"Acurácia: {melhor_limiar['accuracy']:.4f} | Precisão: {melhor_limiar['precision']:.4f} | "
        f"Recall: {melhor_limiar['recall']:.4f} | F1: {melhor_limiar['f1']:.4f}"
    )

    # 3. Avaliação Final Única no Teste (12.500 clientes intocados)
    log("\n" + "=" * 70)
    log(f"3) AVALIAÇÃO FINAL NO TESTE — {nome_versao} (limiar = {limiar_escolhido:.2f})")
    t0 = time.perf_counter()
    probs_test = modelo_vencedor.predict_proba(X_test_final)[:, 1]
    preds_test = (probs_test >= limiar_escolhido).astype(int)
    tempo_pred_ms = (time.perf_counter() - t0) * 1000

    m_nb_test = calcular_metricas(y_test, preds_test)
    log(f"Tempo de predição (12.500 clientes): {tempo_pred_ms:.2f} ms")
    log("\nRelatório de Classificação (Teste):")
    log(classification_report(y_test, preds_test, target_names=["Ativo (0)", "Churned (1)"], digits=4))

    # 4. Amostra prática: Probabilidade de Churn por cliente
    log("=" * 70)
    log("4) EXEMPLO PRÁTICO: PROBABILIDADE ESTIMADA DE CHURN (10 CLIENTES DO TESTE)")
    amostra = pd.DataFrame({
        "Cart_Abandon": X_test_un["Cart_Abandonment_Rate"].iloc[:10].round(1).values,
        "Suporte_Calls": X_test_un["Customer_Service_Calls"].iloc[:10].round(0).astype(int).values,
        "Dias_Sem_Compra": X_test_un["Days_Since_Last_Purchase"].iloc[:10].round(0).astype(int).values,
        "P(Churn=1)": (probs_test[:10] * 100).round(2),
        "Predito": preds_test[:10],
        "Real": y_test.iloc[:10].values,
    })
    log(amostra.to_string(index=False))

    # 5. Comparação direta com a Árvore de Decisão
    comparar_com_arvore(m_nb_test, tempo_pred_ms, X_test_un, y_test, log)

    # 6. Salva figuras, modelo e relatório TXT
    salvar_graficos_nb(y_test, preds_test, probs_test, limiar_escolhido)
    joblib.dump(
        {
            "model": modelo_vencedor,
            "threshold": limiar_escolhido,
            "usa_log": usa_log,
            "skewed_cols": SKEWED_COLS if usa_log else [],
            "scaler_log": scaler_usado,
        },
        MODELS_DIR / "naive_bayes.joblib",
    )

    caminho_txt = FIGURES_DIR / "relatorio_naive_bayes.txt"
    caminho_txt.write_text("\n".join(linhas_relatorio) + "\n", encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"Modelo salvo em '{MODELS_DIR / 'naive_bayes.joblib'}'")
    print(f"Relatório e gráficos salvos em '{FIGURES_DIR}'!")


if __name__ == "__main__":
    main()