from collections.abc import Iterable
from datetime import datetime
import time
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from pytorchexample.monitor_ram import (
    consolidar_logs_rodada,
    definir_contexto_profile,
    profile_to_file,
    salvar_media_ram_rodada_servidor,
    salvar_resultados_experimento,
    salvar_resumo_final_ram_servidor,
)
from pytorchexample.strategies.adap import AlgoritmoFedADAP
from pytorchexample.strategies.dynamic import AlgoritmoFedDynamic
from pytorchexample.task import Net, load_centralized_dataset, test

app = ServerApp()


class FedAvgComMonitorRAM(FedAvg):
    """FedAvg que envia metadados de rodada/data, consolida logs e calcula a média de RAM."""

    def __init__(
        self,
        algoritmo: str,
        distribuicao: str,
        execucao: int,
        data_execucao: str,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.algoritmo = algoritmo
        self.distribuicao = distribuicao
        self.execucao = execucao
        self.data_execucao = data_execucao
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
        arrays, metrics = super().aggregate_train(server_round, replies_list)

        consolidar_logs_rodada(
            data_execucao=self.data_execucao,
            algoritmo=self.algoritmo,
            distribuicao=self.distribuicao,
            execucao=self.execucao,
            round_num=server_round,
        )

        consumos_python: list[float] = []
        consumos_memprof: list[float] = []
        for msg in replies_list:
            if msg.has_error():
                continue
            metricas_cliente = msg.content["metrics"]
            if "ram_total_python_mb" in metricas_cliente:
                consumos_python.append(float(metricas_cliente["ram_total_python_mb"]))
            if "ram_memprof_peak_mb" in metricas_cliente:
                consumos_memprof.append(float(metricas_cliente["ram_memprof_peak_mb"]))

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

            if metrics is not None:
                metrics["ram_total_python_mb"] = round(media_python, 2)
                metrics["ram_memprof_peak_mb"] = round(media_memprof, 2)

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
        fraction_train=fraction_train,
    )


@app.main()
def main(grid: Grid, context: Context) -> None:
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["lr"]
    distribuicao: str = str(context.run_config["distribuicao"])
    algoritmo: str = str(context.run_config.get("algoritmo", "FedAvg"))
    execucao: int = int(context.run_config.get("execucao", 1))
    data_execucao: str = datetime.now().strftime("%Y-%m-%d")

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
        context=context,
    )

    t_inicio = time.perf_counter()
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=global_evaluate,
    )
    tempo_total_s = time.perf_counter() - t_inicio

    consolidar_logs_rodada(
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
        medias_rodadas_python=strategy.medias_rodadas_python,
        medias_rodadas_memprof=strategy.medias_rodadas_memprof,
    )

    salvar_resultados_experimento(
        data_execucao=data_execucao,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        result=result,
        tempo_total_s=tempo_total_s,
        tempos_rodadas_s=strategy.tempos_rodadas_s,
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