import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from collections import OrderedDict
from datetime import datetime
import gc
import numpy as np
import torch

torch.set_num_threads(1)

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from pytorchexample.monitor_cpu import executar_com_monitor_cpu, registrar_profile_cpu
from pytorchexample.monitor_gpu import executar_com_monitor_gpu
from pytorchexample.monitor_ram import (
    definir_profile_ram_ativo,
    executar_com_monitor_ram,
    profile_to_file,
)
from pytorchexample.task import Net, load_data
from pytorchexample.task import test as test_fn
from pytorchexample.task import train as train_fn

app = ClientApp()


def _carregar_dados_cliente(context: Context):
    return load_data(
        partition_id=context.node_config["partition-id"],
        num_partitions=context.node_config["num-partitions"],
        distribuicao=context.run_config["distribuicao"],
        batch_size=context.run_config["batch-size"],
        alpha=context.run_config["alpha"],
        bias=context.run_config["bias"],
        seed=context.run_config["seed"],
    )


def _normalizar_algoritmo(nome: str) -> str:
    n = nome.strip().lower()
    if "adap" in n:
        return "adap"
    if "dynamic" in n:
        return "dynamic"
    return "fedavg"


# ==========================================
# AUXILIARES ORIGINAIS DO client_dynamic.py
# ==========================================
def ler_memoria(context: Context) -> dict:
    if "memoria" in context.state:
        return {k: float(v) for k, v in context.state["memoria"].items()}
    return {"Dt": 0.0, "Df": 0.0}


def salvar_memoria(context: Context, memoria_dict: dict) -> None:
    memoria_formatada = {k: round(float(v), 4) for k, v in memoria_dict.items()}
    context.state["memoria"] = MetricRecord(memoria_formatada)


def get_distribuicao_percentual(trainloader, num_classes: int = 10):
    contagens = np.zeros(num_classes, dtype=float)
    for _, labels in trainloader:
        for label in labels:
            contagens[int(label)] += 1
    total_amostras = np.sum(contagens)
    distribuicao = contagens / total_amostras
    return distribuicao


@profile_to_file("client_train")
@registrar_profile_cpu
def _executar_treino_cliente(msg: Message, context: Context, tipo_alg: str):
    cfg = msg.content["config"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = Net()
    trainloader, valloader = _carregar_dados_cliente(context)
    epochs = context.run_config["local-epochs"]
    lr = cfg["lr"]

    # ------------------------------------------
    # 1. LÓGICA ORIGINAL: client_ADAP.py
    # ------------------------------------------
    if tipo_alg == "adap":
        gc.collect()
        model.to(device)
        model.load_state_dict(msg.content["arrays"].to_torch_state_dict())

        initial_weights = [param.detach().clone() for param in model.parameters()]

        train_loss = train_fn(model, trainloader, epochs, lr, device)

        final_weights = [param.detach().clone() for param in model.parameters()]
        deltas = [
            final - initial for final, initial in zip(final_weights, initial_weights)
        ]

        combined_params = [p.cpu().numpy() for p in final_weights] + [
            d.cpu().numpy() for d in deltas
        ]
        model_record = ArrayRecord(
            OrderedDict(
                (str(idx), torch.from_numpy(arr))
                for idx, arr in enumerate(combined_params)
            )
        )
        num_examples = len(trainloader)
        extra_metrics = {}
        return model_record, train_loss, num_examples, extra_metrics

    # ------------------------------------------
    # 2. LÓGICA ORIGINAL: client_dynamic.py
    # ------------------------------------------
    if tipo_alg == "dynamic":
        gc.collect()
        parameters = msg.content["arrays"].to_numpy_ndarrays()
        peso_global_ultima_camada = parameters[-1]

        model.to(device)
        model.load_state_dict(msg.content["arrays"].to_torch_state_dict())

        train_loss = train_fn(model, trainloader, epochs, lr, device)

        is_first_round = bool(cfg.get("is_first_round", 0))
        mudanca_model = bool(cfg.get("recompute_df", 0))
        num_classes = int(context.run_config.get("num-classes", 10))
        memoria = ler_memoria(context)

        if is_first_round:
            from scipy.stats import wasserstein_distance

            histograma = get_distribuicao_percentual(trainloader, num_classes)
            distribuicao_ideal = np.ones(num_classes) / num_classes
            memoria["Dt"] = float(
                wasserstein_distance(histograma, distribuicao_ideal)
            )

            pesos_treinados = [val.cpu().numpy() for _, val in model.state_dict().items()]
            memoria["Df"] = float(
                np.linalg.norm(peso_global_ultima_camada - pesos_treinados[-1])
            )

        elif mudanca_model:
            pesos_treinados = [val.cpu().numpy() for _, val in model.state_dict().items()]
            memoria["Df"] = float(
                np.linalg.norm(peso_global_ultima_camada - pesos_treinados[-1])
            )

        if is_first_round or mudanca_model or ("accuracy" not in memoria):
            _, accuracy = test_fn(model, valloader, device)
            memoria["accuracy"] = float(accuracy)

        salvar_memoria(context, memoria)

        model_record = ArrayRecord(model.state_dict())
        num_examples = len(trainloader.dataset)
        extra_metrics = {
            "Dt": round(memoria.get("Dt", 0.0), 4),
            "Df": round(memoria.get("Df", 0.0), 4),
            "accuracy": round(memoria.get("accuracy", 0.0), 4),
        }
        return model_record, train_loss, num_examples, extra_metrics

    # ------------------------------------------
    # 3. PADRÃO: FedAvg
    # ------------------------------------------
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    train_loss = train_fn(model, trainloader, epochs, lr, device)
    model_record = ArrayRecord(model.state_dict())
    num_examples = len(trainloader.dataset)
    return model_record, train_loss, num_examples, {}


@app.train()
def train(msg: Message, context: Context):
    cfg = msg.content["config"]
    round_num = int(cfg.get("server-round", 0))
    data_execucao = str(cfg.get("data-execucao", datetime.now().strftime("%Y-%m-%d")))
    algoritmo = str(cfg.get("algoritmo", context.run_config.get("algoritmo", "FedAvg")))
    execucao = int(cfg.get("execucao", context.run_config.get("execucao", 1)))
    distribuicao = str(context.run_config["distribuicao"])
    client_id = int(context.node_config["partition-id"])
    tipo_alg = _normalizar_algoritmo(algoritmo)

    modo = str(context.run_config.get("modo-captura", "ram")).strip().lower()
    usar_ram = modo in ("ram", "ram_gpu", "ram_leve", "ambos_leve", "tudo_leve")
    usar_ram_linhas = modo in ("ram", "ram_gpu")
    usar_cpu = modo in ("cpu", "cpu_leve", "ambos_leve", "tudo_leve","cpu_gpu")
    usar_cpu_linhas = modo in ("cpu","cpu_gpu")
    usar_gpu = modo in ("gpu", "ram_gpu", "ambos_leve", "tudo_leve","cpu_gpu")

    # Liga/desliga @profile_to_file antes de entrar no treino (vale para client_train, task_train e task_test)
    definir_profile_ram_ativo(usar_ram_linhas)

    metricas_ram: dict = {}
    metricas_cpu: dict = {}
    metricas_gpu: dict = {}

    fn_exec = lambda: _executar_treino_cliente(msg, context, tipo_alg)

    if usar_gpu:

        def fn_exec(f=fn_exec):
            nonlocal metricas_gpu
            res, metricas_gpu = executar_com_monitor_gpu(
                f,
                algoritmo=algoritmo,
                distribuicao=distribuicao,
                execucao=execucao,
                round_num=round_num,
                data_execucao=data_execucao,
                papel="Cliente",
                client_id=client_id,
                etapa="Treino",
            )
            return res

    if usar_cpu:

        def fn_exec(f=fn_exec):
            nonlocal metricas_cpu
            res, metricas_cpu = executar_com_monitor_cpu(
                f,
                algoritmo=algoritmo,
                distribuicao=distribuicao,
                execucao=execucao,
                round_num=round_num,
                client_id=client_id,
                data_execucao=data_execucao,
                ativar_line_profiler=usar_cpu_linhas,
            )
            return res

    if usar_ram:

        def fn_exec(f=fn_exec):
            nonlocal metricas_ram
            res, metricas_ram = executar_com_monitor_ram(
                f,
                algoritmo=algoritmo,
                distribuicao=distribuicao,
                execucao=execucao,
                round_num=round_num,
                client_id=client_id,
                data_execucao=data_execucao,
            )
            return res

    model_record, train_loss, num_examples, extra_metrics = fn_exec()

    metrics = {
        "train_loss": float(train_loss),
        "num-examples": num_examples,
        **extra_metrics,
        **metricas_ram,
        **metricas_cpu,
        **metricas_gpu,
    }
    return Message(
        content=RecordDict({"arrays": model_record, "metrics": MetricRecord(metrics)}),
        reply_to=msg,
    )


@app.evaluate()
@profile_to_file("client_evaluate")
def evaluate(msg: Message, context: Context):
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    _, valloader = _carregar_dados_cliente(context)
    eval_loss, eval_acc = test_fn(model, valloader, device)

    cfg = msg.content.get("config", {})
    algoritmo = str(cfg.get("algoritmo", context.run_config.get("algoritmo", "FedAvg")))
    if _normalizar_algoritmo(algoritmo) == "dynamic":
        memoria = ler_memoria(context)
        memoria["accuracy"] = float(eval_acc)
        salvar_memoria(context, memoria)

    metrics = {
        "eval_loss": float(eval_loss),
        "eval_acc": float(eval_acc),
        "num-examples": len(valloader.dataset),
    }
    return Message(
        content=RecordDict({"metrics": MetricRecord(metrics)}),
        reply_to=msg,
    )
