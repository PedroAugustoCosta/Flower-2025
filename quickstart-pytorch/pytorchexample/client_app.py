import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from pytorchexample.monitor_ram import definir_rotulo_profile, executar_com_monitor_ram, profile_to_file
from pytorchexample.monitor_ram import executar_com_monitor_ram, profile_to_file
from pytorchexample.task import Net, load_data
from pytorchexample.task import test as test_fn
from pytorchexample.task import train as train_fn

app = ClientApp()



def _carregar_dados_cliente(context: Context):
    partition_id = context.node_config["partition-id"]
    distribuicao = context.run_config["distribuicao"]

    # Nomeia os logs deste cliente (vale também para task_train e task_test)
    definir_rotulo_profile(distribuicao, f"client{partition_id}")

    return load_data(
        partition_id=partition_id,
        num_partitions=context.node_config["num-partitions"],
        distribuicao=distribuicao,
        batch_size=context.run_config["batch-size"],
        alpha=context.run_config["alpha"],
        bias=context.run_config["bias"],
        seed=context.run_config["seed"],
    )

@app.train()
@profile_to_file("client_train")
def train(msg: Message, context: Context):
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    trainloader, _ = _carregar_dados_cliente(context)

    train_loss, metricas_ram = executar_com_monitor_ram(
        train_fn,
        model,
        trainloader,
        context.run_config["local-epochs"],
        msg.content["config"]["lr"],
        device,
    )

    model_record = ArrayRecord(model.state_dict())
    metrics = {
        "train_loss": train_loss,
        "num-examples": len(trainloader.dataset),
        **metricas_ram,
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
    (eval_loss, eval_acc), metricas_ram = executar_com_monitor_ram(
        test_fn, model, valloader, device
    )

    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(valloader.dataset),
        **metricas_ram,
    }
    return Message(
        content=RecordDict({"metrics": MetricRecord(metrics)}),
        reply_to=msg,
    )