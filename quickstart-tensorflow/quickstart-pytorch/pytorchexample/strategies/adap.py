from collections import OrderedDict
from collections.abc import Iterable
import time
import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg

from pytorchexample.monitor_cpu import (
    consolidar_logs_cpu_rodada,
    salvar_media_cpu_rodada_servidor,
)
from pytorchexample.monitor_gpu import (
    consolidar_logs_gpu_rodada,
    executar_com_monitor_gpu,
    salvar_media_gpu_rodada_servidor,
)
from pytorchexample.monitor_ram import (
    consolidar_logs_rodada,
    executar_com_monitor_ram_servidor,
    profile_to_file,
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
        modo_captura: str = "ram",
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.versao_global = 0
        self.history_angles = {}
        self.alpha = alpha
        self.taxa_aprendizado_global = taxa_aprendizado_global
        self.current_global_weights = None

        # Metadados do padrão atual (logs de RAM/CPU/GPU e tempos)
        self.algoritmo = algoritmo
        self.distribuicao = distribuicao
        self.execucao = execucao
        self.data_execucao = data_execucao
        self.modo_captura = modo_captura.strip().lower()
        self._array_keys: list[str] = []
        self.medias_rodadas_python: list[float] = []
        self.medias_rodadas_cpu: list[float] = []
        self.medias_rodadas_wall: list[float] = []
        self.medias_rodadas_cpu_pct: list[float] = []
        self.medias_rodadas_gpu_aloc: list[float] = []
        self.medias_rodadas_gpu_res: list[float] = []
        self.medias_rodadas_gpu_util: list[float] = []
        self.metricas_servidor_por_rodada: dict[int, dict] = {}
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

    @profile_to_file("server_aggregate_train")
    def _executar_agregacao_servidor(
        self,
        server_round: int,
        valid_replies: list[Message],
    ) -> tuple[ArrayRecord, float]:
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

        tempo_servidor = time.time() - start_time

        state_dict_global = OrderedDict(
            (k, torch.from_numpy(np.asarray(v, dtype=pesos[0][idx].dtype)))
            for idx, (k, v) in enumerate(zip(self._array_keys, self.current_global_weights))
        )
        return ArrayRecord(state_dict_global), tempo_servidor

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        replies_list = list(replies)
        valid_replies = [msg for msg in replies_list if not msg.has_error()]
        if not valid_replies:
            return None, None

        # ==========================================
        # CAPTURA DE RAM E GPU DO SERVIDOR NA AGREGAÇÃO
        # ==========================================
        usar_ram_srv = self.modo_captura in ("ram", "ram_gpu", "ram_leve", "ambos_leve", "tudo_leve")
        usar_gpu_srv = self.modo_captura in ("gpu", "ram_gpu", "ambos_leve", "tudo_leve","cpu_gpu")

        met_srv_ram: dict = {}
        met_srv_gpu: dict = {}
        fn_agg = lambda: self._executar_agregacao_servidor(server_round, valid_replies)

        if usar_gpu_srv:

            def fn_agg(f=fn_agg):
                nonlocal met_srv_gpu
                res, met_srv_gpu = executar_com_monitor_gpu(
                    f,
                    algoritmo=self.algoritmo,
                    distribuicao=self.distribuicao,
                    execucao=self.execucao,
                    round_num=server_round,
                    data_execucao=self.data_execucao,
                    papel="Servidor",
                    etapa="Agregacao",
                )
                return res

        if usar_ram_srv:

            def fn_agg(f=fn_agg):
                nonlocal met_srv_ram
                res, met_srv_ram = executar_com_monitor_ram_servidor(
                    f,
                    algoritmo=self.algoritmo,
                    distribuicao=self.distribuicao,
                    execucao=self.execucao,
                    round_num=server_round,
                    etapa="Agregacao",
                    data_execucao=self.data_execucao,
                )
                return res

        arrays_global, tempo_servidor = fn_agg()

        if met_srv_ram or met_srv_gpu:
            self.metricas_servidor_por_rodada.setdefault(server_round, {}).update(
                {**met_srv_ram, **met_srv_gpu}
            )

        # ==========================================
        # CONSOLIDAÇÃO DE LOGS E SAÍDA NO PADRÃO ATUAL
        # ==========================================
        consolidar_logs_rodada(
            data_execucao=self.data_execucao,
            algoritmo=self.algoritmo,
            distribuicao=self.distribuicao,
            execucao=self.execucao,
            round_num=server_round,
        )
        consolidar_logs_cpu_rodada(
            data_execucao=self.data_execucao,
            algoritmo=self.algoritmo,
            distribuicao=self.distribuicao,
            execucao=self.execucao,
            round_num=server_round,
        )
        consolidar_logs_gpu_rodada(
            data_execucao=self.data_execucao,
            algoritmo=self.algoritmo,
            distribuicao=self.distribuicao,
            execucao=self.execucao,
            round_num=server_round,
        )

        consumos_python: list[float] = []
        cpus: list[float] = []
        walls: list[float] = []
        pcts: list[float] = []
        gpu_aloc: list[float] = []
        gpu_res: list[float] = []
        gpu_util: list[float] = []
        train_losses: list[float] = []

        for msg in valid_replies:
            mc = msg.content["metrics"]
            if "ram_total_python_mb" in mc:
                consumos_python.append(float(mc["ram_total_python_mb"]))
            if "cpu_processo_s" in mc:
                cpus.append(float(mc["cpu_processo_s"]))
            if "wall_time_treino_s" in mc:
                walls.append(float(mc["wall_time_treino_s"]))
            if "cpu_utilizacao_nucleo_pct" in mc:
                pcts.append(float(mc["cpu_utilizacao_nucleo_pct"]))
            if "gpu_vram_pico_alocada_mb" in mc:
                gpu_aloc.append(float(mc["gpu_vram_pico_alocada_mb"]))
            if "gpu_vram_pico_reservada_mb" in mc:
                gpu_res.append(float(mc["gpu_vram_pico_reservada_mb"]))
            if "gpu_utilizacao_pct" in mc:
                gpu_util.append(float(mc["gpu_utilizacao_pct"]))
            if "train_loss" in mc:
                train_losses.append(float(mc["train_loss"]))

        metrics_dict = {
            "servidor_tempo_agregacao_s": round(float(tempo_servidor), 4),
            "train_loss": (
                sum(train_losses) / len(train_losses) if train_losses else 0.0
            ),
        }

        if consumos_python:
            media_python = salvar_media_ram_rodada_servidor(
                data_execucao=self.data_execucao,
                algoritmo=self.algoritmo,
                distribuicao=self.distribuicao,
                execucao=self.execucao,
                round_num=server_round,
                consumos_python_mb=consumos_python,
            )
            self.medias_rodadas_python.append(media_python)
            metrics_dict["ram_total_python_mb"] = round(media_python, 2)

        if cpus:
            m_cpu, m_wall, m_pct = salvar_media_cpu_rodada_servidor(
                data_execucao=self.data_execucao,
                algoritmo=self.algoritmo,
                distribuicao=self.distribuicao,
                execucao=self.execucao,
                round_num=server_round,
                cpu_processo_lista=cpus,
                wall_time_lista=walls,
                utilizacao_lista=pcts,
            )
            self.medias_rodadas_cpu.append(m_cpu)
            self.medias_rodadas_wall.append(m_wall)
            self.medias_rodadas_cpu_pct.append(m_pct)
            metrics_dict["cpu_processo_s"] = round(m_cpu, 4)
            metrics_dict["wall_time_treino_s"] = round(m_wall, 4)
            metrics_dict["cpu_utilizacao_nucleo_pct"] = round(m_pct, 2)

        if gpu_aloc:
            m_aloc, m_res, m_util = salvar_media_gpu_rodada_servidor(
                data_execucao=self.data_execucao,
                algoritmo=self.algoritmo,
                distribuicao=self.distribuicao,
                execucao=self.execucao,
                round_num=server_round,
                vram_pico_lista=gpu_aloc,
                vram_reservada_lista=gpu_res,
                gpu_util_lista=gpu_util,
            )
            self.medias_rodadas_gpu_aloc.append(m_aloc)
            self.medias_rodadas_gpu_res.append(m_res)
            self.medias_rodadas_gpu_util.append(m_util)
            metrics_dict["gpu_vram_pico_alocada_mb"] = round(m_aloc, 2)
            metrics_dict["gpu_vram_pico_reservada_mb"] = round(m_res, 2)
            metrics_dict["gpu_utilizacao_pct"] = round(m_util, 2)

        if server_round in self._inicio_rodada:
            self.tempos_rodadas_s[server_round] = (
                time.perf_counter() - self._inicio_rodada[server_round]
            )

        return arrays_global, MetricRecord(metrics_dict)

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
