from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURAÇÕES
# ============================================================
BASE_DIR = Path(
    r"D:\IC\Flower2025\quickstart-tensorflow\quickstart-pytorch\Resultados_Multirun_Logs"
)

# Informe uma ou mais datas (útil se a bateria virar a meia-noite).
# Deixe None para pegar automaticamente a pasta de data mais recente.
DATAS: list[str] | None = None  # Ex.: ["2026-12-12", "2026-12-13"]

# Escolha quais métricas de RAM entram no painel ao lado da Acurácia:
#   - Só Pico do cliente (2 colunas por distribuição):
#       METRICAS_RAM = [("media_ram_memprof_peak_mb", "RAM Pico Cliente (MB)")]
#   - Pico do cliente + RAM Total Python (3 colunas por distribuição):
METRICAS_RAM = [
    ("media_ram_memprof_peak_mb", "RAM Pico Cliente - memory_usage (MB)"),
    ("media_ram_total_python_mb", "RAM Total Python - psutil (MB)"),
]

NOMES_ALGORITMOS = {
    "FedAvg": "FedAvg",
    "AlgoritmoFedADAP": "FedAdp",
    "AlgoritmoFedDynamic": "FedDynamic",
}

NOMES_DISTRIBUICOES = {
    "iid": "IID",
    "dirichlet_fixo": "Dirichlet Fixo",
    "feddynamic": "FedDynamic",
    "adap_case1": "ADAP Case 1",
    "adap_case2": "ADAP Case 2",
    "adap_non_iid": "ADAP Non-IID",
}

ESTILO_ALGORITMOS = {
    "FedAvg": {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
    "AlgoritmoFedADAP": {"color": "#9467bd", "marker": "s", "linestyle": "--"},
    "AlgoritmoFedDynamic": {"color": "#d62728", "marker": "^", "linestyle": "-."},
}


# ============================================================
# 1. CARREGAMENTO E AGREGAÇÃO DAS X RODAGENS
# ============================================================
def carregar_dados_consolidados(
    base_dir: Path, datas: list[str] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    if datas is None:
        pastas_data = sorted([p for p in base_dir.iterdir() if p.is_dir()])
        if not pastas_data:
            raise FileNotFoundError(f"Nenhuma pasta de data encontrada em: {base_dir}")
        pastas_alvo = [pastas_data[-1]]
    else:
        pastas_alvo = [base_dir / d for d in datas]

    dfs_hist, dfs_resumo = [], []
    for pasta in pastas_alvo:
        arq_hist = pasta / "historico_rodadas_consolidado.csv"
        arq_resumo = pasta / "resumo_geral_experimentos.csv"
        if arq_hist.exists():
            dfs_hist.append(pd.read_csv(arq_hist))
        if arq_resumo.exists():
            dfs_resumo.append(pd.read_csv(arq_resumo))

    if not dfs_hist:
        raise FileNotFoundError(
            "Nenhum 'historico_rodadas_consolidado.csv' encontrado nas pastas informadas."
        )

    df_hist = pd.concat(dfs_hist, ignore_index=True)
    # Remove duplicatas caso a mesma rodagem tenha sido reexecutada (mantém a mais recente)
    df_hist = df_hist.drop_duplicates(
        subset=["algoritmo", "distribuicao", "execucao", "round"], keep="last"
    )

    colunas_num = [
        "execucao",
        "round",
        "accuracy_global",
        "media_ram_total_python_mb",
        "media_ram_memprof_peak_mb",
        "tempo_rodada_s",
    ]
    for col in colunas_num:
        if col in df_hist.columns:
            df_hist[col] = pd.to_numeric(df_hist[col], errors="coerce")

    if dfs_resumo:
        df_resumo = pd.concat(dfs_resumo, ignore_index=True).drop_duplicates(
            subset=["algoritmo", "distribuicao", "execucao"], keep="last"
        )
    else:
        df_resumo = pd.DataFrame()

    pasta_saida = pastas_alvo[-1]
    return df_hist, df_resumo, pasta_saida


def calcular_medias_entre_rodagens(
    df_hist: pd.DataFrame, df_resumo: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcula média e desvio-padrão por (algoritmo, distribuição, round) entre as X rodagens."""
    curvas = (
        df_hist.groupby(["algoritmo", "distribuicao", "round"], as_index=False)
        .agg(
            n_rodagens=("execucao", "nunique"),
            acc_mean=("accuracy_global", "mean"),
            acc_std=("accuracy_global", "std"),
            ram_memprof_mean=("media_ram_memprof_peak_mb", "mean"),
            ram_memprof_std=("media_ram_memprof_peak_mb", "std"),
            ram_python_mean=("media_ram_total_python_mb", "mean"),
            ram_python_std=("media_ram_total_python_mb", "std"),
        )
        .sort_values(["distribuicao", "algoritmo", "round"])
    )

    if not df_resumo.empty:
        tabela_resumo = (
            df_resumo.groupby(["distribuicao", "algoritmo"], as_index=False)
            .agg(
                rodagens=("execucao", "nunique"),
                acc_final_media=("accuracy_global_final", "mean"),
                acc_final_std=("accuracy_global_final", "std"),
                acc_max_media=("accuracy_global_max", "mean"),
                tempo_medio_s=("tempo_total_s", "mean"),
                tempo_std_s=("tempo_total_s", "std"),
                ram_cliente_media_mb=("media_geral_ram_memprof_peak_mb", "mean"),
                ram_cliente_std_mb=("media_geral_ram_memprof_peak_mb", "std"),
                ram_python_media_mb=("media_geral_ram_python_mb", "mean"),
                ram_python_std_mb=("media_geral_ram_python_mb", "std"),
            )
            .round(4)
        )
    else:
        tabela_resumo = pd.DataFrame()

    return curvas, tabela_resumo


# ============================================================
# 2. GERAÇÃO DO PAINEL COMPARATIVO (ACURÁCIA + RAM)
# ============================================================
def gerar_painel_comparativo(
    base_dir: Path = BASE_DIR,
    datas: list[str] | None = DATAS,
    metricas_ram: list[tuple[str, str]] = METRICAS_RAM,
    mostrar_faixa_std: bool = True,
    nome_arquivo: str = "painel_comparativo_acuracia_ram",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_hist, df_resumo, pasta_saida = carregar_dados_consolidados(base_dir, datas)
    curvas, tabela_resumo = calcular_medias_entre_rodagens(df_hist, df_resumo)

    # Ordem das distribuições e algoritmos (mantém ordem padrão + extras que surgirem)
    ordem_dists = list(NOMES_DISTRIBUICOES.keys())
    dists_presentes = [d for d in ordem_dists if d in curvas["distribuicao"].unique()]
    dists_extras = [d for d in curvas["distribuicao"].unique() if d not in dists_presentes]
    distribuicoes = dists_presentes + sorted(dists_extras)

    ordem_algs = list(NOMES_ALGORITMOS.keys())
    algs_presentes = [a for a in ordem_algs if a in curvas["algoritmo"].unique()]
    algs_extras = [a for a in curvas["algoritmo"].unique() if a not in algs_presentes]
    algoritmos = algs_presentes + sorted(algs_extras)

    # Mapeia nomes das colunas de média/std para cada métrica de RAM selecionada
    mapa_ram = {
        "media_ram_memprof_peak_mb": ("ram_memprof_mean", "ram_memprof_std"),
        "media_ram_total_python_mb": ("ram_python_mean", "ram_python_std"),
    }

    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")

    n_rows = len(distribuicoes)
    n_cols = 1 + len(metricas_ram)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(6.2 * n_cols, 3.6 * n_rows),
        squeeze=False,
    )

    # Quantidade de rodagens detectada para exibir no título
    contagem_runs = df_hist.groupby(["algoritmo", "distribuicao"])["execucao"].nunique()
    min_r, max_r = int(contagem_runs.min()), int(contagem_runs.max())
    texto_runs = f"{max_r} rodagem" if max_r == 1 else (
        f"média de {max_r} rodagens" if min_r == max_r else f"média de {min_r}–{max_r} rodagens"
    )

    handles_legenda, labels_legenda = [], []

    for row_idx, dist in enumerate(distribuicoes):
        nome_dist = NOMES_DISTRIBUICOES.get(dist, dist)
        df_dist = curvas[curvas["distribuicao"] == dist]

        # ---- COLUNA 0: ACURÁCIA GLOBAL × ROUND ----
        ax_acc = axes[row_idx, 0]
        for alg in algoritmos:
            sub = df_dist[df_dist["algoritmo"] == alg].dropna(subset=["acc_mean"])
            if sub.empty:
                continue

            estilo = ESTILO_ALGORITMOS.get(alg, {"marker": "o", "linestyle": "-"})
            label = NOMES_ALGORITMOS.get(alg, alg)

            (linha,) = ax_acc.plot(
                sub["round"],
                sub["acc_mean"],
                label=label,
                linewidth=2.0,
                markersize=4.5,
                **estilo,
            )

            if label not in labels_legenda:
                handles_legenda.append(linha)
                labels_legenda.append(label)

            if mostrar_faixa_std and (sub["n_rodagens"] > 1).any():
                std = sub["acc_std"].fillna(0.0)
                ax_acc.fill_between(
                    sub["round"],
                    np.clip(sub["acc_mean"] - std, 0.0, 1.0),
                    np.clip(sub["acc_mean"] + std, 0.0, 1.0),
                    color=linha.get_color(),
                    alpha=0.15,
                )

        ax_acc.set_title(f"{nome_dist} — Acurácia Global", fontsize=11, fontweight="bold")
        ax_acc.set_ylabel("Acurácia de Teste", fontsize=10)
        ax_acc.set_xlim(left=0)
        ax_acc.set_ylim(0.0, 1.05)
        ax_acc.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        if row_idx == n_rows - 1:
            ax_acc.set_xlabel("Rounds de Comunicação", fontsize=10)

        # ---- COLUNAS 1..K: CONSUMO DE RAM × ROUND ----
        for col_offset, (col_ram, titulo_ram) in enumerate(metricas_ram, start=1):
            ax_ram = axes[row_idx, col_offset]
            col_mean, col_std = mapa_ram[col_ram]

            for alg in algoritmos:
                sub_ram = df_dist[df_dist["algoritmo"] == alg].dropna(subset=[col_mean])
                if sub_ram.empty:
                    continue

                estilo = ESTILO_ALGORITMOS.get(alg, {"marker": "o", "linestyle": "-"})
                label = NOMES_ALGORITMOS.get(alg, alg)

                (linha,) = ax_ram.plot(
                    sub_ram["round"],
                    sub_ram[col_mean],
                    label=label,
                    linewidth=2.0,
                    markersize=4.5,
                    **estilo,
                )

                if mostrar_faixa_std and (sub_ram["n_rodagens"] > 1).any():
                    std = sub_ram[col_std].fillna(0.0)
                    ax_ram.fill_between(
                        sub_ram["round"],
                        sub_ram[col_mean] - std,
                        sub_ram[col_mean] + std,
                        color=linha.get_color(),
                        alpha=0.15,
                    )

            ax_ram.set_title(f"{nome_dist} — {titulo_ram}", fontsize=11, fontweight="bold")
            ax_ram.set_ylabel("RAM (MB)", fontsize=10)
            ax_ram.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
            if row_idx == n_rows - 1:
                ax_ram.set_xlabel("Rounds de Comunicação", fontsize=10)

    # Título geral e legenda única no topo
    fig.suptitle(
        f"Comparativo de Acurácia e Consumo de RAM por Distribuição ({texto_runs})",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    if handles_legenda:
        fig.legend(
            handles_legenda,
            labels_legenda,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.965),
            ncol=len(labels_legenda),
            frameon=True,
            fontsize=11,
        )

    plt.tight_layout(rect=[0, 0, 1, 0.945])

    # Salva ANTES do show() em PNG (300 dpi) e PDF vetorial (ideal para LaTeX/relatório)
    caminho_png = pasta_saida / f"{nome_arquivo}.png"
    caminho_pdf = pasta_saida / f"{nome_arquivo}.pdf"
    fig.savefig(caminho_png, dpi=300, bbox_inches="tight")
    fig.savefig(caminho_pdf, bbox_inches="tight")

    # Salva também a tabela consolidada de médias entre rodagens em CSV
    if not tabela_resumo.empty:
        caminho_csv = pasta_saida / "resumo_medias_entre_rodagens.csv"
        tabela_resumo.to_csv(caminho_csv, index=False, encoding="utf-8")
        print("\n=== RESUMO MÉDIO ENTRE RODAGENS ===")
        print(tabela_resumo.to_string(index=False))
        print(f"\nTabela salva em: {caminho_csv}")

    print(f"Painel salvo em:\n - {caminho_png}\n - {caminho_pdf}")
    plt.show()
    return curvas, tabela_resumo


if __name__ == "__main__":
    gerar_painel_comparativo()