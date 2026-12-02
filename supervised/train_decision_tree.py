"""
src/train_decision_tree.py

Experimento completo de Árvore de Decisão (CART) sobre o dataset de Churn:
  1. Árvore sem limite (diagnóstico de overfitting)
  2. Pré-poda via max_depth (curva de generalização Treino vs. Validação)
  3. Pós-poda por custo-complexidade via ccp_alpha (CART)
  4. Avaliação final única no conjunto de Teste (12.500 clientes)
  5. Extração de regras interpretáveis, importância de atributos e figuras

Uso:
    python supervised/train_decision_tree.py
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
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "reports" / "supervised" / "ad"
MODELS_DIR = BASE_DIR / "models"


def carregar_dados_unscaled():
    """Carrega os conjuntos sem Z-score (ideal para legibilidade das regras da AD)."""
    X_train = pd.read_csv(PROCESSED_DIR / "X_train_unscaled.csv")
    X_val = pd.read_csv(PROCESSED_DIR / "X_val_unscaled.csv")
    X_test = pd.read_csv(PROCESSED_DIR / "X_test_unscaled.csv")

    # Limpa prefixos 'num__' e 'cat__' para gráficos e regras mais bonitos
    for df in (X_train, X_val, X_test):
        df.columns = [c.replace("num__", "").replace("cat__", "") for c in df.columns]

    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze()
    y_val = pd.read_csv(PROCESSED_DIR / "y_val.csv").squeeze()
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze()

    return X_train, X_val, X_test, y_train, y_val, y_test


def avaliar_modelo(modelo, X, y):
    """Calcula métricas focadas na classe positiva (Churned = 1) e acurácia global."""
    preds = modelo.predict(X)
    return {
        "accuracy": accuracy_score(y, preds),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
    }


def experimento_pre_poda(X_train, y_train, X_val, y_val):
    """Varia max_depth de 1 a 20 para observar underfitting vs. overfitting."""
    profundidades = range(1, 21)
    resultados = []

    for depth in profundidades:
        clf = DecisionTreeClassifier(
            criterion="gini",
            max_depth=depth,
            random_state=RANDOM_STATE,
        )
        clf.fit(X_train, y_train)
        m_train = avaliar_modelo(clf, X_train, y_train)
        m_val = avaliar_modelo(clf, X_val, y_val)

        resultados.append({
            "max_depth": depth,
            "folhas": clf.get_n_leaves(),
            "train_acc": m_train["accuracy"],
            "val_acc": m_val["accuracy"],
            "train_f1": m_train["f1"],
            "val_f1": m_val["f1"],
            "modelo": clf,
        })

    df_res = pd.DataFrame(resultados)
    melhor_idx = df_res["val_f1"].idxmax()
    melhor = df_res.loc[melhor_idx]

    # Gráfico: Profundidade x Desempenho (Treino vs Validação)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(df_res["max_depth"], df_res["train_acc"] * 100, "o-", label="Treino")
    axes[0].plot(df_res["max_depth"], df_res["val_acc"] * 100, "s-", label="Validação")
    axes[0].axvline(melhor["max_depth"], color="gray", linestyle="--", label=f"Melhor prof. = {int(melhor['max_depth'])}")
    axes[0].set_title("Pré-poda: Profundidade vs. Acurácia")
    axes[0].set_xlabel("Profundidade máxima (max_depth)")
    axes[0].set_ylabel("Acurácia (%)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(df_res["max_depth"], df_res["train_f1"] * 100, "o-", label="Treino")
    axes[1].plot(df_res["max_depth"], df_res["val_f1"] * 100, "s-", label="Validação")
    axes[1].axvline(melhor["max_depth"], color="gray", linestyle="--", label=f"Melhor prof. = {int(melhor['max_depth'])}")
    axes[1].set_title("Pré-poda: Profundidade vs. F1-Score (Churned = 1)")
    axes[1].set_xlabel("Profundidade máxima (max_depth)")
    axes[1].set_ylabel("F1-Score (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ad_pre_poda_profundidade.png", dpi=150)
    plt.close()

    return df_res, melhor


def experimento_pos_poda(X_train, y_train, X_val, y_val):
    """Aplica poda por custo-complexidade (ccp_alpha) do algoritmo CART."""
    arvore_base = DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE)
    caminho = arvore_base.cost_complexity_pruning_path(X_train, y_train)
    alphas_todos = caminho.ccp_alphas[:-1]  # Remove o último alfa (árvore trivial com 1 folha)

    # Seleciona até 40 alfas representativos (evita treinar milhares de árvores)
    alphas_positivos = np.unique(alphas_todos[alphas_todos > 0])
    if len(alphas_positivos) > 40:
        indices = np.unique(np.geomspace(1, len(alphas_positivos), num=40).astype(int) - 1)
        alphas_testados = np.concatenate(([0.0], alphas_positivos[indices]))
    else:
        alphas_testados = np.concatenate(([0.0], alphas_positivos))

    resultados = []
    for alpha in alphas_testados:
        clf = DecisionTreeClassifier(
            criterion="gini",
            ccp_alpha=float(alpha),
            random_state=RANDOM_STATE,
        )
        clf.fit(X_train, y_train)
        m_train = avaliar_modelo(clf, X_train, y_train)
        m_val = avaliar_modelo(clf, X_val, y_val)

        resultados.append({
            "ccp_alpha": float(alpha),
            "profundidade": clf.get_depth(),
            "folhas": clf.get_n_leaves(),
            "train_acc": m_train["accuracy"],
            "val_acc": m_val["accuracy"],
            "train_f1": m_train["f1"],
            "val_f1": m_val["f1"],
            "modelo": clf,
        })

    df_res = pd.DataFrame(resultados)
    melhor_idx = df_res["val_f1"].idxmax()
    melhor = df_res.loc[melhor_idx]

    # Gráfico: Número de folhas (da maior para menor poda) vs F1-Score
    plt.figure(figsize=(8, 5))
    plt.plot(df_res["folhas"], df_res["train_f1"] * 100, "o-", label="Treino (F1)")
    plt.plot(df_res["folhas"], df_res["val_f1"] * 100, "s-", label="Validação (F1)")
    plt.axvline(melhor["folhas"], color="gray", linestyle="--",
                label=f"Melhor pós-poda ({int(melhor['folhas'])} folhas, alpha={melhor['ccp_alpha']:.5f})")
    plt.xscale("log")
    plt.title("Pós-poda (CART ccp_alpha): Complexidade vs. F1-Score")
    plt.xlabel("Número de folhas (escala log)")
    plt.ylabel("F1-Score - Classe Churned=1 (%)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ad_pos_poda_ccp_alpha.png", dpi=150)
    plt.close()

    return df_res, melhor


def salvar_graficos_modelo_final(modelo, X_test, y_test, feature_names):
    """Gera Matriz de Confusão, Importância de Atributos e Visualização da Árvore."""
    # 1. Matriz de Confusão no Teste
    preds_test = modelo.predict(X_test)
    cm = confusion_matrix(y_test, preds_test)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Ativo (0)", "Churned (1)"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Matriz de Confusão - Árvore de Decisão (Teste)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ad_matriz_confusao_teste.png", dpi=150)
    plt.close()

    # 2. Importância dos Atributos (Seleção Embarcada - Top 10)
    importancias = pd.Series(modelo.feature_importances_, index=feature_names)
    top10 = importancias.sort_values(ascending=True).tail(10)
    plt.figure(figsize=(8, 5))
    top10.plot(kind="barh", color="#2b6cb0")
    plt.title("Top 10 Atributos Mais Importantes (Árvore de Decisão)")
    plt.xlabel("Importância relativa (redução de Gini)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ad_importancia_atributos.png", dpi=150)
    plt.close()

    # 3. Visualização gráfica dos 3 primeiros níveis da árvore
    plt.figure(figsize=(18, 9))
    plot_tree(
        modelo,
        feature_names=feature_names,
        class_names=["Ativo", "Churned"],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=9,
    )
    plt.title("Primeiros 3 Níveis da Árvore de Decisão Vencedora")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ad_arvore_visualizacao.png", dpi=150)
    plt.close()


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    linhas_relatorio = []

    def log(texto: str = "") -> None:
        print(texto)
        linhas_relatorio.append(str(texto))

    X_train, X_val, X_test, y_train, y_val, y_test = carregar_dados_unscaled()
    feature_names = list(X_train.columns)

    # 1. Árvore sem limite (diagnóstico de overfitting)
    log("=" * 65)
    log("1) ÁRVORE SEM LIMITE (DIAGNÓSTICO DE OVERFITTING)")
    arvore_full = DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE)
    arvore_full.fit(X_train, y_train)
    m_tr = avaliar_modelo(arvore_full, X_train, y_train)
    m_va = avaliar_modelo(arvore_full, X_val, y_val)
    log(f"Profundidade: {arvore_full.get_depth()} | Folhas: {arvore_full.get_n_leaves()}")
    log(f"Treino    -> Acurácia: {m_tr['accuracy']:.4f} | F1 (Churn=1): {m_tr['f1']:.4f}")
    log(f"Validação -> Acurácia: {m_va['accuracy']:.4f} | F1 (Churn=1): {m_va['f1']:.4f}")

    # 2. Pré-poda (max_depth)
    log("\n" + "=" * 65)
    log("2) PRÉ-PODA (AJUSTE DE max_depth NA VALIDAÇÃO)")
    _, melhor_pre = experimento_pre_poda(X_train, y_train, X_val, y_val)
    log(
        f"Melhor max_depth = {int(melhor_pre['max_depth'])} "
        f"({int(melhor_pre['folhas'])} folhas) -> "
        f"Val Acurácia: {melhor_pre['val_acc']:.4f} | Val F1: {melhor_pre['val_f1']:.4f}"
    )

    # 3. Pós-poda (ccp_alpha)
    log("\n" + "=" * 65)
    log("3) PÓS-PODA CART (AJUSTE DE ccp_alpha NA VALIDAÇÃO)")
    _, melhor_pos = experimento_pos_poda(X_train, y_train, X_val, y_val)
    log(
        f"Melhor ccp_alpha = {melhor_pos['ccp_alpha']:.6f} "
        f"(prof={int(melhor_pos['profundidade'])}, {int(melhor_pos['folhas'])} folhas) -> "
        f"Val Acurácia: {melhor_pos['val_acc']:.4f} | Val F1: {melhor_pos['val_f1']:.4f}"
    )

    # 4. Escolhe o vencedor na Validação (pelo F1 da classe 1)
    if melhor_pos["val_f1"] >= melhor_pre["val_f1"]:
        vencedor = melhor_pos["modelo"]
        nome_vencedor = f"Pós-poda (ccp_alpha={melhor_pos['ccp_alpha']:.6f})"
    else:
        vencedor = melhor_pre["modelo"]
        nome_vencedor = f"Pré-poda (max_depth={int(melhor_pre['max_depth'])})"

    # 5. Avaliação Final Única no Teste (12.500 clientes intocados)
    log("\n" + "=" * 65)
    log(f"4) AVALIAÇÃO FINAL NO TESTE — Vencedor: {nome_vencedor}")
    t0 = time.perf_counter()
    preds_test = vencedor.predict(X_test)
    tempo_pred = time.perf_counter() - t0

    log(f"Profundidade final: {vencedor.get_depth()} | Folhas: {vencedor.get_n_leaves()}")
    log(f"Tempo de predição (12.500 clientes): {tempo_pred * 1000:.2f} ms")
    log("\nRelatório de Classificação (Teste):")
    log(classification_report(y_test, preds_test, target_names=["Ativo (0)", "Churned (1)"], digits=4))

    # 6. Salva figuras, modelo e relatório TXT em reports/supervised/ad/
    salvar_graficos_modelo_final(vencedor, X_test, y_test, feature_names)
    joblib.dump(vencedor, MODELS_DIR / "decision_tree.joblib")

    caminho_txt = FIGURES_DIR / "relatorio_arvore_decisao.txt"
    caminho_txt.write_text("\n".join(linhas_relatorio) + "\n", encoding="utf-8")

    print("=" * 65)
    print(f"Modelo salvo em '{MODELS_DIR / 'decision_tree.joblib'}'")
    print(f"Relatório e gráficos salvos em '{FIGURES_DIR}'!")


if __name__ == "__main__":
    main()