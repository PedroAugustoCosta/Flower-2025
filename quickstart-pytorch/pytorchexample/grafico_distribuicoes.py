from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from torch.utils.data import Subset

from pytorchexample.task import load_data


# ============================================================
# CONFIGURAÇÕES (mantenha igual ao seu pyproject.toml)
# ============================================================
NUM_CLIENTS = 10
NUM_CLASSES = 10
BATCH_SIZE = 32
ALPHA = 0.5
BIAS = 0.7
SEED = 42

PASTA_SAIDA = Path(
    r"D:\IC\Flower2025\quickstart-tensorflow\quickstart-pytorch\Resultados_Multirun_Logs\Graficos_Distribuicoes"
)

DISTRIBUICOES = [
    ("iid", "IID"),
    ("dirichlet_fixo", f"Dirichlet Fixo (α={ALPHA})"),
    ("feddynamic", f"FedDynamic (bias={BIAS})"),
    ("adap_case1", "ADAP Case 1"),
    ("adap_case2", "ADAP Case 2"),
    ("adap_non_iid", "ADAP Non-IID"),
]


# ============================================================
# 1. EXTRAÇÃO DA MATRIZ CLIENTES x CLASSES
# ============================================================
def _contar_classes_dataloader(dataloader, num_classes: int = 10) -> np.ndarray:
    """Extrai a contagem por classe rapidamente (desempacotando Subsets quando possível)."""
    ds = dataloader.dataset
    indices = None
    while isinstance(ds, Subset):
        idx_atual = np.asarray(ds.indices, dtype=int)
        indices = idx_atual if indices is None else idx_atual[indices]
        ds = ds.dataset

    if hasattr(ds, "targets"):
        targets = ds.targets
        targets = targets.cpu().numpy() if hasattr(targets, "cpu") else np.asarray(targets)
        labels = targets[indices] if indices is not None else targets
        return np.bincount(labels.astype(int), minlength=num_classes)[:num_classes]

    contagens = np.zeros(num_classes, dtype=int)
    for _, labels in dataloader:
        for label in labels:
            contagens[int(label)] += 1
    return contagens


def obter_matriz_distribuicao(
    distribuicao: str,
    num_clients: int = NUM_CLIENTS,
    num_classes: int = NUM_CLASSES,
    batch_size: int = BATCH_SIZE,
    alpha: float = ALPHA,
    bias: float = BIAS,
    seed: int = SEED,
) -> pd.DataFrame:
    """Retorna DataFrame (Clientes x Classes) com a contagem absoluta de amostras de treino."""
    matriz = np.zeros((num_clients, num_classes), dtype=int)

    for cid in range(num_clients):
        trainloader, _ = load_data(
            partition_id=cid,
            num_partitions=num_clients,
            distribuicao=distribuicao,
            batch_size=batch_size,
            alpha=alpha,
            bias=bias,
            seed=seed,
        )
        matriz[cid] = _contar_classes_dataloader(trainloader, num_classes=num_classes)

    return pd.DataFrame(
        matriz,
        index=[f"C{i}" for i in range(num_clients)],
        columns=[f"Classe {c}" for c in range(num_classes)],
    )


def _desenhar_barras_empilhadas(ax, df: pd.DataFrame, titulo: str, mostrar_legenda: bool = False):
    """Desenha barras empilhadas (altura = volume total, cores = classes) com totais anotados."""
    cores = plt.get_cmap("tab10").colors
    df.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=cores[: df.shape[1]],
        edgecolor="white",
        linewidth=0.5,
        width=0.75,
        legend=mostrar_legenda,
    )

    totais = df.sum(axis=1)
    total_geral = int(totais.sum())
    y_max = max(int(totais.max()), 1)

    for i, total in enumerate(totais):
        ax.text(
            i,
            total + y_max * 0.015,
            f"{int(total)}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Caixa com o total geral de imagens da partição
    ax.text(
        0.02,
        0.96,
        f"Total Geral: {total_geral:,} amostras".replace(",", "."),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )

    ax.set_title(titulo, fontsize=11, fontweight="bold")
    ax.set_xlabel("Clientes", fontsize=10)
    ax.set_ylabel("Quantidade de Imagens", fontsize=10)
    ax.set_ylim(0, y_max * 1.18)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", linestyle=":", alpha=0.6)


# ============================================================
# 2. GERAÇÃO DOS PAINÉIS E TABELA ESTATÍSTICA
# ============================================================
def gerar_graficos_distribuicoes(
    distribuicoes: list[tuple[str, str]] = DISTRIBUICOES,
    pasta_saida: Path = PASTA_SAIDA,
    salvar_individuais: bool = True,
) -> pd.DataFrame:
    pasta_saida.mkdir(parents=True, exist_ok=True)
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")

    matrizes: dict[str, pd.DataFrame] = {}
    resumo_estatistico = []
    dist_ideal = np.ones(NUM_CLASSES) / NUM_CLASSES

    for chave, titulo in distribuicoes:
        df = obter_matriz_distribuicao(chave)
        matrizes[chave] = df

        totais = df.sum(axis=1)
        classes_por_cliente = (df > 0).sum(axis=1)
        dts = [
            wasserstein_distance(row / max(row.sum(), 1), dist_ideal)
            for _, row in df.iterrows()
        ]
        resumo_estatistico.append(
            {
                "distribuicao": chave,
                "total_amostras": int(totais.sum()),
                "min_cliente": int(totais.min()),
                "max_cliente": int(totais.max()),
                "media_classes_cliente": round(float(classes_por_cliente.mean()), 2),
                "Dt_wasserstein_medio": round(float(np.mean(dts)), 4),
            }
        )

    n = len(distribuicoes)
    n_cols = 3 if n >= 3 else n
    n_rows = int(np.ceil(n / n_cols))

    # --------------------------------------------------------
    # PAINEL 1: BARRAS EMPILHADAS (QUANTIDADE + CLASSES)
    # --------------------------------------------------------
    fig1, axes1 = plt.subplots(
        n_rows, n_cols, figsize=(6.2 * n_cols, 4.4 * n_rows), squeeze=False
    )
    handles, labels = [], []

    for idx, (chave, titulo) in enumerate(distribuicoes):
        ax = axes1[idx // n_cols, idx % n_cols]
        _desenhar_barras_empilhadas(ax, matrizes[chave], titulo, mostrar_legenda=False)
        if not handles:
            handles, labels = ax.get_legend_handles_labels()

    for idx in range(n, n_rows * n_cols):
        axes1[idx // n_cols, idx % n_cols].set_visible(False)

    fig1.suptitle(
        f"Distribuição de Dados por Cliente nas Partições (MNIST | {NUM_CLIENTS} Clientes | seed={SEED})",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig1.legend(
        handles,
        labels,
        title="Classes (Dígitos MNIST)",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=NUM_CLASSES,
        frameon=True,
        fontsize=9,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])

    arq_barras_png = pasta_saida / "painel_distribuicoes_barras.png"
    arq_barras_pdf = pasta_saida / "painel_distribuicoes_barras.pdf"
    fig1.savefig(arq_barras_png, dpi=300, bbox_inches="tight")
    fig1.savefig(arq_barras_pdf, bbox_inches="tight")

    # --------------------------------------------------------
    # PAINEL 2: HEATMAPS PERCENTUAIS (% DE CADA CLASSE POR CLIENTE)
    # --------------------------------------------------------
    fig2, axes2 = plt.subplots(
        n_rows, n_cols, figsize=(5.8 * n_cols, 4.4 * n_rows), squeeze=False
    )
    im_ref = None

    for idx, (chave, titulo) in enumerate(distribuicoes):
        ax = axes2[idx // n_cols, idx % n_cols]
        df = matrizes[chave]
        df_pct = df.div(df.sum(axis=1).replace(0, 1), axis=0) * 100.0

        im_ref = ax.imshow(df_pct.values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
        ax.set_title(f"{titulo} (% por cliente)", fontsize=11, fontweight="bold")
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_xticklabels([str(c) for c in range(NUM_CLASSES)])
        ax.set_yticks(range(NUM_CLIENTS))
        ax.set_yticklabels(df.index)
        ax.set_xlabel("Classe (Dígito)", fontsize=10)
        ax.set_ylabel("Cliente", fontsize=10)

        for r in range(df_pct.shape[0]):
            for c in range(df_pct.shape[1]):
                val = df_pct.iat[r, c]
                if val > 0:
                    cor_txt = "white" if val >= 55 else "black"
                    ax.text(c, r, f"{val:.0f}", ha="center", va="center", color=cor_txt, fontsize=7.5)

    for idx in range(n, n_rows * n_cols):
        axes2[idx // n_cols, idx % n_cols].set_visible(False)

    fig2.suptitle(
        f"Proporção Percentual das Classes por Cliente (MNIST | seed={SEED})",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    if im_ref is not None:
        cbar = fig2.colorbar(im_ref, ax=axes2.ravel().tolist(), shrink=0.75, pad=0.02)
        cbar.set_label("Participação da Classe no Cliente (%)", fontsize=10)

    arq_heat_png = pasta_saida / "painel_distribuicoes_heatmap.png"
    arq_heat_pdf = pasta_saida / "painel_distribuicoes_heatmap.pdf"
    fig2.savefig(arq_heat_png, dpi=300, bbox_inches="tight")
    fig2.savefig(arq_heat_pdf, bbox_inches="tight")

    # --------------------------------------------------------
    # GRÁFICOS INDIVIDUAIS (OPCIONAL PARA COLOCAR NO RELATÓRIO)
    # --------------------------------------------------------
    if salvar_individuais:
        for chave, titulo in distribuicoes:
            fig_ind, ax_ind = plt.subplots(figsize=(10, 5.5))
            _desenhar_barras_empilhadas(ax_ind, matrizes[chave], f"Distribuição: {titulo}")
            ax_ind.legend(
                title="Classes", loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=True
            )
            plt.tight_layout()
            fig_ind.savefig(pasta_saida / f"distribuicao_{chave}.png", dpi=300, bbox_inches="tight")
            fig_ind.savefig(pasta_saida / f"distribuicao_{chave}.pdf", bbox_inches="tight")
            plt.close(fig_ind)

    df_resumo = pd.DataFrame(resumo_estatistico)
    df_resumo.to_csv(pasta_saida / "resumo_estatistico_distribuicoes.csv", index=False)

    print("\n=== RESUMO ESTATÍSTICO DAS DISTRIBUIÇÕES ===")
    print(df_resumo.to_string(index=False))
    print(f"\nGráficos salvos em: {pasta_saida}")
    plt.show()
    return df_resumo


if __name__ == "__main__":
    gerar_graficos_distribuicoes()