"""
kmeans.py

Executa experimentos de K-Means para segmentacao de clientes e gera graficos
comparativos em vez de dezenas de tabelas CSV.

Dependencias:
    pip install pandas numpy scikit-learn joblib matplotlib seaborn
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Permite salvar graficos sem precisar de interface grafica
import matplotlib.pyplot as plt
import seaborn as sns

from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

# ---------------- CONFIGURACAO ----------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed" / "kmeans"
OUTPUT_DIR = BASE_DIR / "reports" / "unsupervised" / "kmeans"
PLOTS_DIR = OUTPUT_DIR / "graficos"
MODELS_DIR = BASE_DIR / "models" / "kmeans"

TARGET = "Churned"
RANDOM_STATE = 42
K_VALUES = range(2, 11)
CORRELATION_THRESHOLD = 0.15
STABILITY_RUNS = 10

FEATURES_C = [
    "Customer_Service_Calls",
    "Cart_Abandonment_Rate",
    "Pages_Per_Session",
    "Session_Duration_Avg",
    "Mobile_App_Usage",
    "Email_Open_Rate",
    "Login_Frequency",
    "Wishlist_Items",
    "Social_Media_Engagement_Score",
    "Product_Reviews_Written",
    "Total_Purchases",
    "Days_Since_Last_Purchase",
    "Average_Order_Value",
    "Membership_Years",
]

NOMES_CURTOS = {
    "A_todas_features": "Exp A (Todas)",
    "B_correlacao_abs_ge_015": "Exp B (|r| >= 0.15)",
    "C_features_comportamentais": "Exp C (Comportamental)",
}

sns.set_theme(style="whitegrid", context="notebook")
# ----------------------------------------------


def carregar_conjuntos():
    conjuntos = {}
    for split in ("train", "val", "test"):
        x_path = DATA_DIR / f"X_{split}.csv"
        y_path = DATA_DIR / f"y_{split}.csv"
        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                f"Arquivos de {split} nao encontrados em {DATA_DIR}. "
                "Execute primeiro: python unsupervised/separacao_dados.py"
            )
        X = pd.read_csv(x_path)
        y = pd.read_csv(y_path)[TARGET].astype(int)
        conjuntos[split] = (X, y)
    return conjuntos


def criar_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def preparar_features(X_train, X_outros, feature_names):
    feature_names = [c for c in feature_names if c in X_train.columns]
    if not feature_names:
        raise ValueError("O experimento ficou sem features disponiveis.")

    Xtr = X_train[feature_names].copy()
    outros = {nome: X[feature_names].copy() for nome, X in X_outros.items()}

    num_cols = Xtr.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in feature_names if c not in num_cols]

    transformers = []
    if num_cols:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ])
        transformers.append(("num", num_pipe, num_cols))

    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", criar_one_hot_encoder()),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    Xtr_array = preprocessor.fit_transform(Xtr)
    arrays = {
        "train": Xtr_array,
        **{
            nome: preprocessor.transform(X_part)
            for nome, X_part in outros.items()
        },
    }

    return preprocessor, arrays, feature_names


def calcular_metricas(X, labels):
    n_clusters = len(np.unique(labels))
    if n_clusters < 2 or n_clusters >= len(labels):
        return {
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
        }

    sil = silhouette_score(
        X, labels,
        sample_size=min(10000, len(labels)),
        random_state=RANDOM_STATE,
    )
    return {
        "silhouette": sil,
        "davies_bouldin": davies_bouldin_score(X, labels),
        "calinski_harabasz": calinski_harabasz_score(X, labels),
    }


def escolher_features(conjuntos):
    X_train, y_train = conjuntos["train"]
    todas = X_train.columns.tolist()

    numericas = X_train.select_dtypes(include=np.number).columns.tolist()
    correlacoes = (
        X_train[numericas]
        .assign(**{TARGET: y_train.to_numpy()})
        .corr(numeric_only=True)[TARGET]
        .drop(TARGET)
    )
    features_b = correlacoes[
        correlacoes.abs() >= CORRELATION_THRESHOLD
    ].index.tolist()

    features_c = [c for c in FEATURES_C if c in todas]

    df_corr = pd.DataFrame({
        "feature": correlacoes.index,
        "correlacao": correlacoes.values,
        "selecionada": [c in features_b for c in correlacoes.index],
    })

    experimentos = {
        "A_todas_features": todas,
        "B_correlacao_abs_ge_015": features_b,
        "C_features_comportamentais": features_c,
    }

    print("\nQuantidade de features por experimento:")
    for nome, cols in experimentos.items():
        print(f"  {NOMES_CURTOS.get(nome, nome)}: {len(cols)} features")
        if not cols:
            warnings.warn(f"{nome} nao possui features; sera ignorado.")

    return {k: v for k, v in experimentos.items() if v}, df_corr


def avaliar_estabilidade(X_train, k):
    rotulos = []
    for seed in range(STABILITY_RUNS):
        modelo = KMeans(n_clusters=k, random_state=seed, n_init=10)
        rotulos.append(modelo.fit_predict(X_train))

    aris = [
        adjusted_rand_score(rotulos[i], rotulos[j])
        for i in range(len(rotulos))
        for j in range(i + 1, len(rotulos))
    ]
    return float(np.mean(aris)), float(np.std(aris))


def executar_experimento(nome, features, conjuntos):
    X_train, y_train = conjuntos["train"]
    X_outros = {split: conjuntos[split][0] for split in ("val", "test")}

    preprocessor, arrays, features_usadas = preparar_features(
        X_train, X_outros, features
    )
    Xtr = arrays["train"]

    linhas_metricas = []
    modelos_por_k = {}

    for k in K_VALUES:
        if k >= len(Xtr):
            continue

        modelo = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels_train = modelo.fit_predict(Xtr)
        modelos_por_k[k] = modelo

        for split in ("train", "val", "test"):
            X_split = arrays[split]
            labels = labels_train if split == "train" else modelo.predict(X_split)
            metricas = calcular_metricas(X_split, labels)

            linhas_metricas.append({
                "experimento": nome,
                "exp_label": NOMES_CURTOS.get(nome, nome),
                "k": k,
                "conjunto": split,
                **metricas,
            })

    metricas_df = pd.DataFrame(linhas_metricas)

    treino = metricas_df[
        (metricas_df["conjunto"] == "train") & metricas_df["silhouette"].notna()
    ]
    if treino.empty:
        raise RuntimeError(f"Nao foi possivel avaliar valores de k em {nome}.")

    melhor_linha = treino.loc[treino["silhouette"].idxmax()]
    melhor_k = int(melhor_linha["k"])
    melhor_modelo = modelos_por_k[melhor_k]
    ari_media, ari_std = avaliar_estabilidade(Xtr, melhor_k)

    # Salva os artefatos de modelo em models/kmeans/
    dump(preprocessor, MODELS_DIR / f"preprocessador_{nome}.joblib")
    dump(melhor_modelo, MODELS_DIR / f"kmeans_{nome}.joblib")

    # Coleta perfil de churn no conjunto de TESTE apenas para o melhor k
    labels_test = melhor_modelo.predict(arrays["test"])
    y_test = conjuntos["test"][1].to_numpy()
    perfil_test_df = (
        pd.DataFrame({"cluster": labels_test, TARGET: y_test})
        .groupby("cluster")
        .agg(clientes=(TARGET, "size"), taxa_churn=(TARGET, "mean"))
        .reset_index()
    )
    perfil_test_df["experimento"] = nome
    perfil_test_df["exp_label"] = f"{NOMES_CURTOS.get(nome, nome)} (k={melhor_k})"

    # Metricas no conjunto de TESTE para o melhor k
    teste_melhor_k = metricas_df[
        (metricas_df["conjunto"] == "test") & (metricas_df["k"] == melhor_k)
    ].iloc[0]

    resumo = {
        "experimento": nome,
        "exp_label": NOMES_CURTOS.get(nome, nome),
        "quantidade_features": len(features_usadas),
        "melhor_k": melhor_k,
        "silhouette_treino": float(melhor_linha["silhouette"]),
        "silhouette_teste": float(teste_melhor_k["silhouette"]),
        "davies_bouldin_teste": float(teste_melhor_k["davies_bouldin"]),
        "calinski_harabasz_teste": float(teste_melhor_k["calinski_harabasz"]),
        "ari_media": ari_media,
        "ari_std": ari_std,
    }

    with open(OUTPUT_DIR / f"resumo_{nome}.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=4)

    print(
        f"-> {resumo['exp_label']}: Melhor k={melhor_k} | "
        f"Silhouette Teste={resumo['silhouette_teste']:.4f} | "
        f"ARI={ari_media:.4f}"
    )

    return metricas_df, resumo, perfil_test_df


# ==================== GERACAO DE GRAFICOS ====================

def plotar_curvas_por_k(todas_metricas_df):
    """Grafico 1: Evolucao de Silhouette, Davies-Bouldin e Calinski-Harabasz por k."""
    metricas_info = [
        ("silhouette", "Silhouette (Maior = Melhor)"),
        ("davies_bouldin", "Davies-Bouldin (Menor = Melhor)"),
        ("calinski_harabasz", "Calinski-Harabasz (Maior = Melhor)"),
    ]
    splits = [("train", "Treino"), ("val", "Validacao"), ("test", "Teste")]

    fig, axes = plt.subplots(3, 3, figsize=(16, 12), sharex=True)

    for row_idx, (col_metrica, titulo_metrica) in enumerate(metricas_info):
        for col_idx, (split_cod, titulo_split) in enumerate(splits):
            ax = axes[row_idx, col_idx]
            subset = todas_metricas_df[todas_metricas_df["conjunto"] == split_cod]

            sns.lineplot(
                data=subset,
                x="k",
                y=col_metrica,
                hue="exp_label",
                style="exp_label",
                markers=True,
                dashes=False,
                linewidth=2.2,
                markersize=7,
                ax=ax,
                legend=(row_idx == 0 and col_idx == 2),
            )

            if row_idx == 0:
                ax.set_title(titulo_split, fontsize=13, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(titulo_metrica, fontsize=10, fontweight="bold")
            else:
                ax.set_ylabel("")
            ax.set_xlabel("Numero de Clusters (k)" if row_idx == 2 else "")
            ax.set_xticks(list(K_VALUES))

    axes[0, 2].legend(title="Experimento", loc="best", frameon=True)
    fig.suptitle(
        "Comparacao das Metricas de Clusterizacao por k (Experimentos A, B e C)",
        fontsize=15,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "1_curvas_metricas_por_k.png", dpi=300)
    plt.close()


def plotar_comparacao_melhor_k(resumos_df):
    """Grafico 2: Comparacao direta no melhor k de cada experimento (conjunto de Teste)."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    palette = sns.color_palette("viridis", len(resumos_df))

    labels_x = [
        f"{row['exp_label']}\n(k={row['melhor_k']})"
        for _, row in resumos_df.iterrows()
    ]

    # 1. Silhouette (Teste)
    bars0 = axes[0].bar(labels_x, resumos_df["silhouette_teste"], color=palette)
    axes[0].set_title("Silhouette no Teste\n(Maior = Melhor)", fontweight="bold")
    axes[0].bar_label(bars0, fmt="%.3f", padding=3)

    # 2. Davies-Bouldin (Teste)
    bars1 = axes[1].bar(labels_x, resumos_df["davies_bouldin_teste"], color=palette)
    axes[1].set_title("Davies-Bouldin no Teste\n(Menor = Melhor)", fontweight="bold")
    axes[1].bar_label(bars1, fmt="%.3f", padding=3)

    # 3. Calinski-Harabasz (Teste)
    bars2 = axes[2].bar(labels_x, resumos_df["calinski_harabasz_teste"], color=palette)
    axes[2].set_title("Calinski-Harabasz no Teste\n(Maior = Melhor)", fontweight="bold")
    axes[2].bar_label(bars2, fmt="%.1f", padding=3)

    # 4. Estabilidade ARI (Treino)
    bars3 = axes[3].bar(
        labels_x,
        resumos_df["ari_media"],
        yerr=resumos_df["ari_std"],
        capsize=5,
        color=palette,
    )
    axes[3].set_title("Estabilidade ARI (Treino)\n(Mais perto de 1.0 = Melhor)", fontweight="bold")
    axes[3].set_ylim(0, 1.15)
    axes[3].bar_label(bars3, fmt="%.3f", padding=3)

    for ax in axes:
        ax.tick_params(axis="x", rotation=15)
        ax.margins(y=0.15)

    fig.suptitle(
        "Desempenho Final no Melhor k de Cada Experimento",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "2_comparacao_melhor_k.png", dpi=300)
    plt.close()


def plotar_taxa_churn_clusters(perfis_df, taxa_global_teste):
    """Grafico 3: Taxa de Churn (%) e volume de clientes por cluster no Teste."""
    experimentos = perfis_df["exp_label"].unique()
    fig, axes = plt.subplots(1, len(experimentos), figsize=(6 * len(experimentos), 5), sharey=True)
    if len(experimentos) == 1:
        axes = [axes]

    for ax, exp in zip(axes, experimentos):
        sub = perfis_df[perfis_df["exp_label"] == exp].sort_values("cluster")
        bars = ax.bar(
            sub["cluster"].astype(str),
            sub["taxa_churn"] * 100,
            color="#3b7ea1",
        )
        ax.axhline(
            taxa_global_teste * 100,
            color="#d9534f",
            linestyle="--",
            linewidth=1.5,
            label=f"Media Geral ({taxa_global_teste*100:.1f}%)",
        )

        # Rotulo com % de churn e quantidade de clientes (n)
        rotulos_barras = [
            f"{row['taxa_churn']*100:.1f}%\n(n={int(row['clientes'])})"
            for _, row in sub.iterrows()
        ]
        ax.bar_label(bars, labels=rotulos_barras, padding=4, fontsize=9)

        ax.set_title(exp, fontweight="bold")
        ax.set_xlabel("Cluster")
        ax.set_ylim(0, max(perfis_df["taxa_churn"].max() * 125, 40))
        ax.legend(loc="upper right")

    axes[0].set_ylabel("Taxa de Churn (%)", fontweight="bold")
    fig.suptitle(
        "Separacao de Churn por Cluster no Conjunto de Teste (Melhor k)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "3_taxa_churn_clusters.png", dpi=300)
    plt.close()


def plotar_correlacoes_exp_b(df_corr):
    """Grafico 4: Correlacao de Pearson com Churned e linha de corte do Exp B."""
    df_sorted = df_corr.sort_values("correlacao", key=abs, ascending=True)
    cores = ["#2ca02c" if sel else "#b0b0b0" for sel in df_sorted["selecionada"]]

    fig, ax = plt.subplots(figsize=(10, max(5, len(df_sorted) * 0.35)))
    ax.barh(df_sorted["feature"], df_sorted["correlacao"], color=cores)
    ax.axvline(CORRELATION_THRESHOLD, color="red", linestyle="--", linewidth=1.2, label=f"Corte (+-{CORRELATION_THRESHOLD})")
    ax.axvline(-CORRELATION_THRESHOLD, color="red", linestyle="--", linewidth=1.2)
    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_title("Selecao de Features do Experimento B (Correlacao com Churned no Treino)", fontweight="bold")
    ax.set_xlabel("Correlacao de Pearson (r)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "4_correlacao_experimento_b.png", dpi=300)
    plt.close()


# =============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    conjuntos = carregar_conjuntos()
    experimentos, df_corr = escolher_features(conjuntos)

    lista_metricas = []
    lista_resumos = []
    lista_perfis = []

    print("\nExecutando K-Means (k=2..10):")
    for nome, features in experimentos.items():
        metricas_df, resumo, perfil_df = executar_experimento(nome, features, conjuntos)
        lista_metricas.append(metricas_df)
        lista_resumos.append(resumo)
        lista_perfis.append(perfil_df)

    todas_metricas_df = pd.concat(lista_metricas, ignore_index=True)
    resumos_df = pd.DataFrame(lista_resumos)
    perfis_df = pd.concat(lista_perfis, ignore_index=True)

    # Salva apenas UMA tabela consolidada leve para referencia rapida
    resumos_df.to_csv(OUTPUT_DIR / "resumo_geral.csv", index=False)

    # Gera os 4 graficos comparativos
    print("\nGerando graficos comparativos...")
    plotar_curvas_por_k(todas_metricas_df)
    plotar_comparacao_melhor_k(resumos_df)
    taxa_churn_teste = conjuntos["test"][1].mean()
    plotar_taxa_churn_clusters(perfis_df, taxa_churn_teste)
    plotar_correlacoes_exp_b(df_corr)

    print(f"\nConcluido! Graficos salvos em: {PLOTS_DIR}")


if __name__ == "__main__":
    main()