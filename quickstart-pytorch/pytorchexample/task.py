import gc
import tempfile
from pathlib import Path

from filelock import FileLock
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import MNIST
from torchvision.transforms import Compose, Normalize, ToTensor
from pytorchexample.monitor_cpu import registrar_profile_cpu
from pytorchexample.distribuicoes import (
    distribuicao_adap_case1,
    distribuicao_adap_case2,
    distribuicao_adap_non_iid,
    distribuicao_fedDynamic,
    distribuicao_iid,
    distribuir_non_iid,
    set_seed,
)
from pytorchexample.monitor_ram import profile_to_file

_CACHE_PARTICOES = {}
_LOCK_MNIST = Path(tempfile.gettempdir()) / "flwr_mnist_load.lock"


class Net(nn.Module):
    """CNN padrão para MNIST (1 canal, 28x28, 10 classes)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def get_MNIST(data_path: str = "./data"):
    tr = Compose([ToTensor(), Normalize((0.1307,), (0.3081,))])
    trainset = MNIST(data_path, train=True, download=True, transform=tr)
    testset = MNIST(data_path, train=False, download=True, transform=tr)
    return trainset, testset


def _obter_particoes(
    distribuicao: str,
    num_partitions: int,
    alpha: float = 0.5,
    bias: float = 0.7,
    seed: int = 42,
):
    chave = (distribuicao, num_partitions, alpha, bias, seed)
    if chave not in _CACHE_PARTICOES:
        with FileLock(str(_LOCK_MNIST)):
            if chave not in _CACHE_PARTICOES:
                set_seed(seed)
                trainset, testset = get_MNIST()

                if distribuicao == "iid":
                    dict_train, dict_val, val_do_treino = distribuicao_iid(
                        trainset, testset, num_clients=num_partitions, seed=seed
                    )
                elif distribuicao == "dirichlet_fixo":
                    dict_train, dict_val, val_do_treino = distribuir_non_iid(
                        trainset, testset, num_clients=num_partitions, alpha=alpha
                    )
                elif distribuicao == "feddynamic":
                    dict_train, dict_val, val_do_treino = distribuicao_fedDynamic(
                        trainset, testset, num_clients=num_partitions, bias=bias
                    )
                elif distribuicao == "adap_case1":
                    dict_train, dict_val, val_do_treino = distribuicao_adap_case1(
                        trainset, testset, num_clients=num_partitions
                    )
                elif distribuicao == "adap_case2":
                    dict_train, dict_val, val_do_treino = distribuicao_adap_case2(
                        trainset, testset, num_clients=num_partitions
                    )
                elif distribuicao == "adap_non_iid":
                    dict_train, dict_val, val_do_treino = distribuicao_adap_non_iid(
                        trainset, testset, num_clients=num_partitions
                    )
                else:
                    raise ValueError(f"Distribuição desconhecida: {distribuicao}")

                _CACHE_PARTICOES[chave] = (
                    trainset,
                    testset,
                    dict_train,
                    dict_val,
                    val_do_treino,
                )
                gc.collect()

    return _CACHE_PARTICOES[chave]


def load_data(
    partition_id: int,
    num_partitions: int,
    distribuicao: str = "dirichlet_fixo",
    batch_size: int = 32,
    alpha: float = 0.5,
    bias: float = 0.7,
    seed: int = 42,
):
    trainset, testset, dict_train, dict_val, val_do_treino = _obter_particoes(
        distribuicao=distribuicao,
        num_partitions=num_partitions,
        alpha=alpha,
        bias=bias,
        seed=seed,
    )

    dataset_val = trainset if val_do_treino else testset

    trainloader = DataLoader(
        Subset(trainset, dict_train[partition_id]),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    valloader = DataLoader(
        Subset(dataset_val, dict_val[partition_id]),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    return trainloader, valloader


def load_centralized_dataset(batch_size: int = 128):
    """Dataset de teste global (10.000 imagens IID do MNIST) para o servidor."""
    _, testset = get_MNIST()
    return DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=0)


@profile_to_file("task_train")
@registrar_profile_cpu
def train(net, trainloader, epochs, lr, device):
    net.to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    net.train()

    running_loss = 0.0
    for _ in range(epochs):
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(net(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

    return running_loss / max(len(trainloader) * epochs, 1)


@profile_to_file("task_test")
@registrar_profile_cpu
def test(net, testloader, device):
    net.to(device)
    criterion = nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    net.eval()

    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()

    accuracy = correct / len(testloader.dataset)
    loss = loss / max(len(testloader), 1)
    return loss, accuracy