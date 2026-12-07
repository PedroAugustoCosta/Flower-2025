import csv
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from pytorchexample.monitor_ram import (
    BASE_LOG_DIR,
    definir_rotulo_profile,
    executar_com_monitor_ram,
    profile_to_file,
)
from pytorchexample.task import Net, load_centralized_dataset, test

app = ServerApp()
LOG_CSV = BASE_LOG_DIR / "comparativo_ram.csv"


@app.main()
def main(grid: Grid, context: Context) -> None:
    fraction_train: float = context.run_config["fraction-train"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["lr"]
    distribuicao: str = context.run_config["distribuicao"]

    definir_rotulo_profile(distribuicao, "servidor")

    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())
    strategy = FedAvg(fraction_train=fraction_train)

    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=global_evaluate,
    )

    _salvar_comparativo_csv(result, distribuicao)
    torch.save(result.arrays.to_torch_state_dict(), "final_model.pt")


@profile_to_file("server_global_evaluate")
def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    testloader = load_centralized_dataset()
    (loss, accuracy), metricas_ram = executar_com_monitor_ram(
        test, model, testloader, device
    )

    return MetricRecord({"accuracy": accuracy, "loss": loss, **metricas_ram})


def _salvar_comparativo_csv(result, distribuicao: str) -> None:
    colunas = [
        "distribuicao",
        "round",
        "origem",
        "ram_legado_total_python_mb",
        "ram_psutil_pid_rss_mb",
        "ram_psutil_pid_uss_mb",
        "ram_memprof_peak_mb",
        "accuracy",
        "loss",
    ]
    escrever_cabecalho = not LOG_CSV.exists()

    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=colunas)
        if escrever_cabecalho:
            writer.writeheader()

        for r, m in result.train_metrics_clientapp.items():
            writer.writerow({
                "distribuicao": distribuicao,
                "round": r,
                "origem": "clientes_train_media",
                "ram_legado_total_python_mb": m.get("ram_legado_total_python_mb", 0.0),
                "ram_psutil_pid_rss_mb": m.get("ram_psutil_pid_rss_mb", 0.0),
                "ram_psutil_pid_uss_mb": m.get("ram_psutil_pid_uss_mb", 0.0),
                "ram_memprof_peak_mb": m.get("ram_memprof_peak_mb", 0.0),
                "accuracy": "",
                "loss": m.get("train_loss", ""),
            })

        for r, m in result.evaluate_metrics_clientapp.items():
            writer.writerow({
                "distribuicao": distribuicao,
                "round": r,
                "origem": "clientes_eval_media",
                "ram_legado_total_python_mb": m.get("ram_legado_total_python_mb", 0.0),
                "ram_psutil_pid_rss_mb": m.get("ram_psutil_pid_rss_mb", 0.0),
                "ram_psutil_pid_uss_mb": m.get("ram_psutil_pid_uss_mb", 0.0),
                "ram_memprof_peak_mb": m.get("ram_memprof_peak_mb", 0.0),
                "accuracy": m.get("eval_acc", ""),
                "loss": m.get("eval_loss", ""),
            })

        for r, m in result.evaluate_metrics_serverapp.items():
            writer.writerow({
                "distribuicao": distribuicao,
                "round": r,
                "origem": "servidor_global",
                "ram_legado_total_python_mb": m.get("ram_legado_total_python_mb", 0.0),
                "ram_psutil_pid_rss_mb": m.get("ram_psutil_pid_rss_mb", 0.0),
                "ram_psutil_pid_uss_mb": m.get("ram_psutil_pid_uss_mb", 0.0),
                "ram_memprof_peak_mb": m.get("ram_memprof_peak_mb", 0.0),
                "accuracy": m.get("accuracy", ""),
                "loss": m.get("loss", ""),
            })