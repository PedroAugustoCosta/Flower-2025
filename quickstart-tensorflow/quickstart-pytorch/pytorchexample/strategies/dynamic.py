from collections import OrderedDict
from collections.abc import Iterable
import time
import numpy as np
import torch
from scipy.stats import wasserstein_distance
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


class AlgoritmoFedDynamic(FedAvg):
    def __init__(
        self,
        taxa_aprendizado_global: float,
        beta: float,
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
        self.taxa_aprendizado_global = taxa_aprendizado_global
        self.current_global_weights = None
        self.beta = beta
        self.ultima_acuracia_global = 0.0
        self.ultimos_pesos_pk = None
        self.acuracia_media_atual = 0.0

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

    @profile_to_file("server_aggregate_train")
    def _executar_agregacao_servidor(
        self,
        valid_replies: list[Message],
    ) -> tuple[ArrayRecord, float]:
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

        tempo_servidor = time.time() - start_time

        state_dict_global = OrderedDict(
            (k, torch.from_numpy(np.asarray(v, dtype=parametros_cada_cliente[0][idx].dtype)))
            for idx, (k, v) in enumerate(zip(self._array_keys, w_global))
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
        fn_agg = lambda: self._executar_agregacao_servidor(valid_replies)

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


def calcula_data_quality(histograma, distribuicao_global):
    distancia_local = np.array(histograma) / np.sum(histograma)
    distancia = wasserstein_distance(distancia_local, distribuicao_global)
    return distancia


def normalize(lista):
    min_v, max_v = min(lista), max(lista)
    if max_v == min_v:
        return [0.5 for _ in lista]
    return [((v - min_v) / (max_v - min_v)) for v in lista]
