from collections.abc import Iterable
from datetime import datetime
import time
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from pytorchexample.monitor_cpu import (
    consolidar_logs_cpu_rodada,
    limpar_logs_rodagem_cpu,
    salvar_media_cpu_rodada_servidor,
    salvar_resumo_final_cpu_servidor,
)
from pytorchexample.monitor_gpu import (
    consolidar_logs_gpu_rodada,
    executar_com_monitor_gpu,
    limpar_logs_rodagem_gpu,
    salvar_media_gpu_rodada_servidor,
    salvar_resumo_final_gpu_prop_servidor,
    salvar_resumo_final_gpu_servidor,
)
from pytorchexample.monitor_ram import (
    consolidar_logs_rodada,
    definir_contexto_profile,
    definir_profile_ram_ativo,
    executar_com_monitor_ram_servidor,
    limpar_logs_rodagem_ram,
    profile_to_file,
    salvar_media_ram_rodada_servidor,
    salvar_resultados_experimento,
    salvar_resumo_final_ram_prop_servidor,
    salvar_resumo_final_ram_servidor,
)
from pytorchexample.strategies.adap import AlgoritmoFedADAP
from pytorchexample.strategies.dynamic import AlgoritmoFedDynamic
from pytorchexample.task import Net, load_centralized_dataset, test

app = ServerApp()


class FedAvgComMonitorRAM(FedAvg):
    """FedAvg com monitoramento de RAM/CPU/GPU nos clientes e RAM/GPU na agregação do servidor."""

    def __init__(
        self,
        algoritmo: str,
        distribuicao: str,
        execucao: int,
        data_execucao: str,
        modo_captura: str = "ram",
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.algoritmo = algoritmo
        self.distribuicao = distribuicao
        self.execucao = execucao
        self.data_execucao = data_execucao
        self.modo_captura = modo_captura.strip().lower()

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
        replies_list: list[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        return super().aggregate_train(server_round, replies_list)

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        replies_list = list(replies)

        usar_ram_srv = self.modo_captura in ("ram", "ram_gpu", "ram_leve", "ambos_leve", "tudo_leve",)
        usar_gpu_srv = self.modo_captura in ("gpu", "ram_gpu", "ambos_leve", "tudo_leve","cpu_gpu")

        met_srv_ram: dict = {}
        met_srv_gpu: dict = {}
        fn_agg = lambda: self._executar_agregacao_servidor(server_round, replies_list)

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

        arrays, metrics = fn_agg()

        if met_srv_ram or met_srv_gpu:
            self.metricas_servidor_por_rodada.setdefault(server_round, {}).update(
                {**met_srv_ram, **met_srv_gpu}
            )

        # --- Consolidação dos logs da rodada ---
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

        # --- Médias de RAM, CPU e GPU dos clientes ---
        consumos_python: list[float] = []
        cpus: list[float] = []
        walls: list[float] = []
        pcts: list[float] = []
        gpu_aloc: list[float] = []
        gpu_res: list[float] = []
        gpu_util: list[float] = []

        for msg in replies_list:
            if msg.has_error():
                continue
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
            if metrics is not None:
                metrics["ram_total_python_mb"] = round(media_python, 2)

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
            if metrics is not None:
                metrics["cpu_processo_s"] = round(m_cpu, 4)
                metrics["wall_time_treino_s"] = round(m_wall, 4)
                metrics["cpu_utilizacao_nucleo_pct"] = round(m_pct, 2)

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
            if metrics is not None:
                metrics["gpu_vram_pico_alocada_mb"] = round(m_aloc, 2)
                metrics["gpu_vram_pico_reservada_mb"] = round(m_res, 2)
                metrics["gpu_utilizacao_pct"] = round(m_util, 2)

        if server_round in self._inicio_rodada:
            self.tempos_rodadas_s[server_round] = (
                time.perf_counter() - self._inicio_rodada[server_round]
            )

        return arrays, metrics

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


def _criar_estrategia(
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    data_execucao: str,
    modo_captura: str,
    context: Context,
):
    alg_norm = algoritmo.strip().lower()
    fraction_train: float = context.run_config["fraction-train"]
    taxa_global: float = float(context.run_config.get("taxa-aprendizado-global", 0.01))

    if "adap" in alg_norm:
        alpha_adap: float = float(context.run_config.get("alpha-adap", 5.0))
        return AlgoritmoFedADAP(
            taxa_aprendizado_global=taxa_global,
            alpha=alpha_adap,
            algoritmo=algoritmo,
            distribuicao=distribuicao,
            execucao=execucao,
            data_execucao=data_execucao,
            fraction_train=fraction_train,
        )

    if "dynamic" in alg_norm:
        beta: float = float(context.run_config.get("beta", 0.02))
        return AlgoritmoFedDynamic(
            taxa_aprendizado_global=taxa_global,
            beta=beta,
            algoritmo=algoritmo,
            distribuicao=distribuicao,
            execucao=execucao,
            data_execucao=data_execucao,
            fraction_train=fraction_train,
        )

    return FedAvgComMonitorRAM(
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        data_execucao=data_execucao,
        modo_captura=modo_captura,
        fraction_train=fraction_train,
    )


@app.main()
def main(grid: Grid, context: Context) -> None:
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["lr"]
    distribuicao: str = str(context.run_config["distribuicao"])
    algoritmo: str = str(context.run_config.get("algoritmo", "FedAvg"))
    execucao: int = int(context.run_config.get("execucao", 1))
    modo_captura: str = str(context.run_config.get("modo-captura", "ram")).strip().lower()
    data_execucao: str = datetime.now().strftime("%Y-%m-%d")

    usar_ram = modo_captura in ("ram", "ram_gpu", "ram_leve", "ambos_leve", "tudo_leve")
    usar_cpu = modo_captura in ("cpu", "cpu_leve", "ambos_leve", "tudo_leve","cpu_gpu")
    usar_gpu = modo_captura in ("gpu", "ram_gpu", "ambos_leve", "tudo_leve","cpu_gpu")

    if usar_ram:
        limpar_logs_rodagem_ram(data_execucao, algoritmo, distribuicao, execucao)
    if usar_cpu:
        limpar_logs_rodagem_cpu(data_execucao, algoritmo, distribuicao, execucao)
    if usar_gpu:
        limpar_logs_rodagem_gpu(data_execucao, algoritmo, distribuicao, execucao)

    definir_profile_ram_ativo(modo_captura in ("ram", "ram_gpu"))
    definir_contexto_profile(
        data_execucao=data_execucao,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        round_num=0,
        papel="Servidor",
    )

    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())
    strategy = _criar_estrategia(
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        data_execucao=data_execucao,
        modo_captura=modo_captura,
        context=context,
    )
    if not hasattr(strategy, "metricas_servidor_por_rodada"):
        strategy.metricas_servidor_por_rodada = {}

    def _global_evaluate_monitorado(server_round: int, arrs: ArrayRecord) -> MetricRecord:
        met_eval_ram: dict = {}
        met_eval_gpu: dict = {}
        fn_eval = lambda: global_evaluate(server_round, arrs)

        if usar_gpu:

            def fn_eval(f=fn_eval):
                nonlocal met_eval_gpu
                res, met_eval_gpu = executar_com_monitor_gpu(
                    f,
                    algoritmo=algoritmo,
                    distribuicao=distribuicao,
                    execucao=execucao,
                    round_num=server_round,
                    data_execucao=data_execucao,
                    papel="Servidor",
                    etapa="Avaliacao_Global",
                )
                return res

        if usar_ram:

            def fn_eval(f=fn_eval):
                nonlocal met_eval_ram
                res, met_eval_ram = executar_com_monitor_ram_servidor(
                    f,
                    algoritmo=algoritmo,
                    distribuicao=distribuicao,
                    execucao=execucao,
                    round_num=server_round,
                    etapa="Avaliacao_Global",
                    data_execucao=data_execucao,
                )
                return res

        metric_record = fn_eval()

        # Mantém o maior valor registrado na rodada entre Agregação e Avaliação Global
        atual = strategy.metricas_servidor_por_rodada.setdefault(server_round, {})
        for k, v in {**met_eval_ram, **met_eval_gpu}.items():
            if k not in atual or float(v) > float(atual[k]):
                atual[k] = v

        return metric_record

    t_inicio = time.perf_counter()
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=_global_evaluate_monitorado,
    )
    tempo_total_s = time.perf_counter() - t_inicio

    consolidar_logs_rodada(
        data_execucao=data_execucao,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        round_num=None,
    )
    consolidar_logs_cpu_rodada(
        data_execucao=data_execucao,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        round_num=None,
    )
    consolidar_logs_gpu_rodada(
        data_execucao=data_execucao,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        round_num=None,
    )

    salvar_resumo_final_ram_servidor(
        data_execucao=data_execucao,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        medias_rodadas_python=getattr(strategy, "medias_rodadas_python", []),
    )
    salvar_resumo_final_ram_prop_servidor(
        data_execucao=data_execucao,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        metricas_servidor_por_rodada=strategy.metricas_servidor_por_rodada,
    )

    salvar_resumo_final_cpu_servidor(
        data_execucao=data_execucao,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        medias_cpu=getattr(strategy, "medias_rodadas_cpu", []),
        medias_wall=getattr(strategy, "medias_rodadas_wall", []),
        medias_pct=getattr(strategy, "medias_rodadas_cpu_pct", []),
    )

    salvar_resumo_final_gpu_servidor(
        data_execucao=data_execucao,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        medias_vram_pico=getattr(strategy, "medias_rodadas_gpu_aloc", []),
        medias_vram_res=getattr(strategy, "medias_rodadas_gpu_res", []),
        medias_gpu_util=getattr(strategy, "medias_rodadas_gpu_util", []),
    )
    salvar_resumo_final_gpu_prop_servidor(
        data_execucao=data_execucao,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        metricas_servidor_por_rodada=strategy.metricas_servidor_por_rodada,
    )

    salvar_resultados_experimento(
        data_execucao=data_execucao,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        result=result,
        tempo_total_s=tempo_total_s,
        tempos_rodadas_s=strategy.tempos_rodadas_s,
        metricas_servidor_por_rodada=strategy.metricas_servidor_por_rodada,
    )

    torch.save(result.arrays.to_torch_state_dict(), "final_model.pt")


@profile_to_file("server_global_evaluate")
def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    testloader = load_centralized_dataset()
    loss, accuracy = test(model, testloader, device)

    return MetricRecord({"accuracy": accuracy, "loss": loss})
