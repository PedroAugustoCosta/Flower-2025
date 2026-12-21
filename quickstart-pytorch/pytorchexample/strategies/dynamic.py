from collections import OrderedDict
from collections.abc import Iterable
import time
import numpy as np
import torch
from scipy.stats import wasserstein_distance
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg

from pytorchexample.monitor_ram import (
    consolidar_logs_rodada,
    salvar_media_ram_rodada_servidor,
)


class AlgoritmoFedDynamic(FedAvg):
    def __init__(
        self,
        taxa_aprendizado_global: float,
        beta: float,
        algoritmo: str,
        distribuicao: str,
        execucao: int,
        data_execucao: str,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.versao_global = 0
        self.taxa_aprendizado_global = taxa_aprendizado_global
        self.current_global_weights = None
        self.beta = beta
        self.ultima_acuracia_global = 0.0
        self.ultimos_pesos_pk = None
        self.acuracia_media_atual = 0.0

        # Metadados do padrão atual (logs de RAM e tempos)
        self.algoritmo = algoritmo
        self.distribuicao = distribuicao
        self.execucao = execucao
        self.data_execucao = data_execucao
        self._array_keys: list[str] = []
        self.medias_rodadas_python: list[float] = []
        self.medias_rodadas_memprof: list[float] = []
        self._inicio_rodada: dict[int, float] = {}
        self.tempos_rodadas_s: dict[int, float] = {}

    def _injetar_metadados(self, server_round: int, config: ConfigRecord) -> ConfigRecord:
        cfg = ConfigRecord(dict(config))
        cfg["server-round"] = server_round
        cfg["data-execucao"] = self.data_execucao
        cfg["algoritmo"] = self.algoritmo
        cfg["execucao"] = self.execucao
        return cfg

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        self._inicio_rodada[server_round] = time.perf_counter()
        self._array_keys = list(arrays.keys())
        cfg = self._injetar_metadados(server_round, config)

        # Lógica original de sinalização (inalterada)
        is_first_round = 1 if server_round == 1 else 0
        diferenca_acc = float(
            abs(self.acuracia_media_atual - self.ultima_acuracia_global)
        )
        recompute_df = 1 if diferenca_acc > self.beta else 0

        cfg["is_first_round"] = is_first_round
        cfg["recompute_df"] = recompute_df

        return super().configure_train(server_round, arrays, cfg, grid)

    def configure_evaluate(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        cfg = self._injetar_metadados(server_round, config)
        return super().configure_evaluate(server_round, arrays, cfg, grid)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        replies_list = list(replies)
        valid_replies = [msg for msg in replies_list if not msg.has_error()]
        if not valid_replies:
            return None, None

        start_time = time.time()

        # ==========================================
        # LÓGICA DE AGREGAÇÃO ADAPTATIVA ORIGINAL (INALTERADA)
        # ==========================================
        if self.current_global_weights is None:
            self.current_global_weights = valid_replies[0].content[
                "arrays"
            ].to_numpy_ndarrays()
        global_model_atual = self.current_global_weights

        parametros_cada_cliente = []

        listas_sk = []
        cdt_bruto = []
        cdf_bruto = []
        cpt_bruto = []

        for msg in valid_replies:
            parametros_cada_cliente.append(
                msg.content["arrays"].to_numpy_ndarrays()
            )
            metrics_cli = msg.content["metrics"]

            cdt_bruto.append(float(metrics_cli.get("Dt", 0.0)))
            cdf_bruto.append(float(metrics_cli.get("Df", 0.0)))
            cpt_bruto.append(float(metrics_cli.get("accuracy", 0.0)))

        self.ultima_acuracia_global = self.acuracia_media_atual
        self.acuracia_media_atual = float(np.mean(cpt_bruto)) if cpt_bruto else 0.0

        # Normalização original (Acurácia NÃO leva Min-Max)
        cdt = normalize(cdt_bruto)
        cdf = normalize(cdf_bruto)
        cpt = cpt_bruto

        listas_sk = []
        for k in range(len(cdf)):
            sk = cpt[k] + cpt[k] * cdt[k] + cpt[k] * cdt[k] * cdf[k]
            listas_sk.append(sk)

        somatorio_si = sum(listas_sk)
        listas_pk = [s / somatorio_si for s in listas_sk]

        # Agrega os modelos usando o novo peso adaptativo (pk)
        w_global = [np.zeros_like(p) for p in parametros_cada_cliente[0]]
        for i, modelo_cliente in enumerate(parametros_cada_cliente):
            for camada in range(len(w_global)):
                w_global[camada] += float(listas_pk[i]) * modelo_cliente[camada]

        delta_global = [
            w_new - w_old for w_new, w_old in zip(w_global, global_model_atual)
        ]
        self.current_global_weights = w_global

        # ==========================================
        # CONSOLIDAÇÃO DE LOGS E SAÍDA NO PADRÃO ATUAL
        # ==========================================
        tempo_servidor = time.time() - start_time

        consolidar_logs_rodada(
            data_execucao=self.data_execucao,
            algoritmo=self.algoritmo,
            distribuicao=self.distribuicao,
            execucao=self.execucao,
            round_num=server_round,
        )

        consumos_python = [
            float(msg.content["metrics"]["ram_total_python_mb"])
            for msg in valid_replies
            if "ram_total_python_mb" in msg.content["metrics"]
        ]
        consumos_memprof = [
            float(msg.content["metrics"]["ram_memprof_peak_mb"])
            for msg in valid_replies
            if "ram_memprof_peak_mb" in msg.content["metrics"]
        ]
        train_losses = [
            float(msg.content["metrics"]["train_loss"])
            for msg in valid_replies
            if "train_loss" in msg.content["metrics"]
        ]

        metrics_dict = {
            "servidor_tempo_agregacao_s": round(float(tempo_servidor), 4),
            "train_loss": (
                sum(train_losses) / len(train_losses) if train_losses else 0.0
            ),
        }

        if consumos_python:
            media_python, media_memprof = salvar_media_ram_rodada_servidor(
                data_execucao=self.data_execucao,
                algoritmo=self.algoritmo,
                distribuicao=self.distribuicao,
                execucao=self.execucao,
                round_num=server_round,
                consumos_python_mb=consumos_python,
                consumos_memprof_peak_mb=consumos_memprof,
            )
            self.medias_rodadas_python.append(media_python)
            self.medias_rodadas_memprof.append(media_memprof)
            metrics_dict["ram_total_python_mb"] = round(media_python, 2)
            metrics_dict["ram_memprof_peak_mb"] = round(media_memprof, 2)

        if server_round in self._inicio_rodada:
            self.tempos_rodadas_s[server_round] = (
                time.perf_counter() - self._inicio_rodada[server_round]
            )

        state_dict_global = OrderedDict(
            (k, torch.from_numpy(np.asarray(v, dtype=parametros_cada_cliente[0][idx].dtype)))
            for idx, (k, v) in enumerate(zip(self._array_keys, w_global))
        )
        return ArrayRecord(state_dict_global), MetricRecord(metrics_dict)

    def aggregate_evaluate(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> MetricRecord | None:
        metrics = super().aggregate_evaluate(server_round, replies)
        consolidar_logs_rodada(
            data_execucao=self.data_execucao,
            algoritmo=self.algoritmo,
            distribuicao=self.distribuicao,
            execucao=self.execucao,
            round_num=server_round,
        )
        if server_round in self._inicio_rodada:
            self.tempos_rodadas_s[server_round] = (
                time.perf_counter() - self._inicio_rodada[server_round]
            )
        return metrics


def calcula_data_quality(histograma, distribuicao_global):
    distancia_local = np.array(histograma) / np.sum(histograma)
    distancia = wasserstein_distance(distancia_local, distribuicao_global)
    return distancia


def normalize(lista):
    min_v, max_v = min(lista), max(lista)
    if max_v == min_v:
        return [0.5 for _ in lista]
    return [((v - min_v) / (max_v - min_v)) for v in lista]