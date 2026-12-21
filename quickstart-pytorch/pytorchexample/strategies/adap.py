from collections import OrderedDict
from collections.abc import Iterable
import time
import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg

from pytorchexample.monitor_ram import (
    consolidar_logs_rodada,
    salvar_media_ram_rodada_servidor,
)


class AlgoritmoFedADAP(FedAvg):
    def __init__(
        self,
        taxa_aprendizado_global: float,
        alpha: float,
        algoritmo: str,
        distribuicao: str,
        execucao: int,
        data_execucao: str,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.versao_global = 0
        self.history_angles = {}
        self.alpha = alpha
        self.taxa_aprendizado_global = taxa_aprendizado_global
        self.current_global_weights = None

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
        # LÓGICA DE AGREGAÇÃO ORIGINAL (INALTERADA)
        # ==========================================
        amostras_dos_clientes = {}
        lista_de_deltas = []
        pesos = []
        total_amostras = sum(
            [int(msg.content["metrics"]["num-examples"]) for msg in valid_replies]
        )

        for i, msg in enumerate(valid_replies):
            lista_completa = msg.content["arrays"].to_numpy_ndarrays()
            mid = len(lista_completa) // 2
            w_local = lista_completa[:mid]

            pesos.append(w_local)
            amostras_dos_clientes[i] = int(msg.content["metrics"]["num-examples"])

            if self.current_global_weights is None:
                delta_i = [np.zeros_like(camada) for camada in w_local]
            else:
                delta_i = lista_completa[mid:]

            lista_de_deltas.append(delta_i)

        gradiente_global, gradientes_por_clientes = calcula_gradiente_global(
            lista_de_deltas,
            amostras_dos_clientes,
            total_amostras,
            lista_de_deltas[0],
            self.taxa_aprendizado_global,
        )

        lista_f_i = {}
        for i, _msg in enumerate(valid_replies):
            gradiente_global_flatten = np.concatenate(
                [g.flatten() for g in gradiente_global]
            )
            gradiente_cliente_flatten = np.concatenate(
                [g.flatten() for g in gradientes_por_clientes[i]]
            )

            numerador = np.dot(gradiente_global_flatten, gradiente_cliente_flatten)
            denominador = (
                np.linalg.norm(gradiente_global_flatten)
                * np.linalg.norm(gradiente_cliente_flatten)
                + 1e-8
            )
            angulo = np.arccos(numerador / denominador)

            if server_round == 1 or i not in self.history_angles:
                self.history_angles[i] = angulo
            else:
                self.history_angles[i] = calcula_smoothed_angle(
                    self.history_angles[i], server_round, angulo
                )

            f_i = calcula_f_i(self.history_angles[i], self.alpha)
            lista_f_i[i] = f_i

        weighting = calcular_ponderacao(lista_f_i, amostras_dos_clientes)

        modelo_global_final = [np.zeros_like(camada) for camada in pesos[0]]

        for i, modelo_cliente in enumerate(pesos):
            for camada in range(len(modelo_global_final)):
                modelo_global_final[camada] += float(weighting[i]) * modelo_cliente[camada]

        self.current_global_weights = modelo_global_final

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
            (k, torch.from_numpy(np.asarray(v, dtype=pesos[0][idx].dtype)))
            for idx, (k, v) in enumerate(zip(self._array_keys, self.current_global_weights))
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


def calcula_gradiente_global(
    lista_de_deltas,
    amostras_dos_clientes,
    total_amostras,
    deltas_primeiro_cliente,
    taxa_de_aprendizado_global,
):
    gradiente_global = [np.zeros_like(d) for d in deltas_primeiro_cliente]
    gradientes_por_cliente = {}

    for i, delta_i in enumerate(lista_de_deltas):
        peso = amostras_dos_clientes[i] / total_amostras

        grad_local = [-camada / taxa_de_aprendizado_global for camada in delta_i]

        gradientes_por_cliente[i] = grad_local

        for camada in range(len(gradiente_global)):
            gradiente_global[camada] += float(peso) * grad_local[camada]

    return gradiente_global, gradientes_por_cliente


def calcula_smoothed_angle(angulo_antigo, server_round, angulo_novo):
    return ((server_round - 1) / server_round) * angulo_antigo + (
        1 / server_round
    ) * angulo_novo


def calcula_f_i(angulo, alpha):
    return alpha * (1 - np.exp(-np.exp(-alpha * (angulo - 1))))


def calcular_ponderacao(f_i_values, amostras_dos_clientes):
    """
    f_i_values: dicionário ou lista com os scores calculados para cada cliente.
    """
    scores = {}
    for i in range(len(f_i_values)):
        f_theta = np.exp(f_i_values[i])
        scores[i] = f_theta * amostras_dos_clientes[i]

    total = sum(scores.values())

    weighting = {k: v / total for k, v in scores.items()}
    return weighting