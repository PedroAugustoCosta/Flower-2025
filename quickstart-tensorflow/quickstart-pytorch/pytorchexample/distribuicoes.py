import random
from random import randint
import numpy as np
import torch
from torch.utils.data import random_split


def set_seed(seed: int):
    """Fixa as sementes para garantir partições idênticas em todos os workers."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _dividir_testset_iid(testset, num_clients: int):
    """Divide o testset em fatias IID disjuntas para validação local."""
    partes_testset = len(testset) // num_clients
    indices_test = list(range(len(testset)))
    np.random.shuffle(indices_test)

    dict_test = {}
    for i in range(num_clients):
        start = i * partes_testset
        end = start + partes_testset
        dict_test[i] = indices_test[start:end]
    return dict_test


# =====================================================================
# 1. IID (adaptado de dataset.py)
# =====================================================================
def distribuicao_iid(trainset, testset, num_clients: int = 10, val_ratio: float = 0.1, seed: int = 2023):
    num_images_per_partition = len(trainset) // num_clients
    partition_sizes = [num_images_per_partition] * num_clients
    partition_sizes[-1] += len(trainset) % num_clients

    gen = torch.Generator().manual_seed(seed)
    trainsets = random_split(trainset, partition_sizes, generator=gen)

    dict_train = {}
    dict_val = {}
    for client_id, subset_client in enumerate(trainsets):
        num_total = len(subset_client)
        num_val = int(val_ratio * num_total)
        num_train = num_total - num_val
        for_train, for_val = random_split(subset_client, [num_train, num_val], generator=gen)

        # Extrai os índices originais do trainset
        dict_train[client_id] = [subset_client.indices[i] for i in for_train.indices]
        dict_val[client_id] = [subset_client.indices[i] for i in for_val.indices]

    # Retorna também a flag indicando que a validação vem do trainset
    return dict_train, dict_val, True


# =====================================================================
# 2. Dirichlet Fixo (adaptado de dataset_non_iid.py)
# =====================================================================
def distribuir_non_iid(trainset, testset, num_clients: int = 10, alpha: float = 0.5):
    labels = trainset.targets.numpy()
    divisao_classes = {i: list(np.where(labels == i)[0]) for i in range(10)}
    dict_usuarios = {i: [] for i in range(num_clients)}

    for cliente in range(num_clients):
        if not divisao_classes:
            break

        qtd_classes = random.randint(2, 5) if cliente < 5 else random.randint(6, 10)
        qtd_classes = min(qtd_classes, len(divisao_classes))

        classes_escolhidas = random.sample(list(divisao_classes.keys()), qtd_classes)
        proporcoes_classes = np.random.dirichlet([alpha] * qtd_classes)

        for idx, cls in enumerate(classes_escolhidas):
            orcamento = 6000 if cliente > 5 else 8000
            qtd_da_classe = int(orcamento * proporcoes_classes[idx])

            dados_treino = divisao_classes[cls][:qtd_da_classe]
            divisao_classes[cls] = divisao_classes[cls][qtd_da_classe:]
            if len(divisao_classes[cls]) == 0:
                del divisao_classes[cls]
            dict_usuarios[cliente].extend(dados_treino)

        if cliente == num_clients - 1:
            for cls in list(divisao_classes.keys()):
                dict_usuarios[cliente].extend(divisao_classes[cls])

    dict_test = _dividir_testset_iid(testset, num_clients)
    return dict_usuarios, dict_test, False


# =====================================================================
# 3. FedDynamic (adaptado de distribuicao_FEDDynamic.py)
# =====================================================================
def distribuicao_fedDynamic(trainset, testset, num_clients: int = 10, M: int = 2000, bias: float = 0.7):
    labels = np.array(trainset.targets)
    indices_disponiveis = {i: list(np.where(labels == i)[0]) for i in range(10)}
    for k in indices_disponiveis:
        np.random.shuffle(indices_disponiveis[k])

    clients = {i: [] for i in range(num_clients)}
    for client in range(num_clients):
        grupo_labels = list(range(5)) if client < 5 else list(range(5, 10))
        for i in grupo_labels:
            porcentagem = bias if client == i else (1.0 - bias) / 4
            qtd = int(M * porcentagem)
            clients[client].extend(indices_disponiveis[i][:qtd])
            indices_disponiveis[i] = indices_disponiveis[i][qtd:]

    dict_test = _dividir_testset_iid(testset, num_clients)
    return clients, dict_test, False


# =====================================================================
# 4. Adap Case 1, Case 2 e Non-IID (adaptado de distribuicao_adap.py)
# =====================================================================
def distribuicao_adap_case1(trainset, testset, num_clients: int = 10, M: int = 6000):
    labels = np.array(trainset.targets)
    indices_disponiveis = {i: list(np.where(labels == i)[0]) for i in range(10)}
    for k in indices_disponiveis:
        np.random.shuffle(indices_disponiveis[k])

    clients = {i: [] for i in range(num_clients)}
    for client in range(num_clients):
        limite = len(indices_disponiveis)
        if limite == 0:
            break

        qtd_classes = randint(min(2, limite), limite)
        classes = np.random.choice(list(indices_disponiveis.keys()), size=qtd_classes, replace=False)

        for i in classes:
            qtd_cada_client = M // qtd_classes
            clients[client].extend(indices_disponiveis[i][:qtd_cada_client])
            indices_disponiveis[i] = indices_disponiveis[i][qtd_cada_client:]
            if len(indices_disponiveis[i]) == 0:
                del indices_disponiveis[i]

        if client == num_clients - 1:
            for chave_sobra in list(indices_disponiveis.keys()):
                clients[client].extend(indices_disponiveis[chave_sobra])

    dict_test = _dividir_testset_iid(testset, num_clients)
    return clients, dict_test, False


def distribuicao_adap_case2(trainset, testset, num_clients: int = 10, M: int = 6000):
    labels = np.array(trainset.targets)
    indices_disponiveis = {i: list(np.where(labels == i)[0]) for i in range(10)}
    for k in indices_disponiveis:
        np.random.shuffle(indices_disponiveis[k])

    clients = {i: [] for i in range(num_clients)}
    for client in range(num_clients):
        limite = len(indices_disponiveis)
        if limite == 0:
            break

        if client < 5:
            qtd_classes = randint(1, min(6, limite))
        else:
            qtd_classes = randint(6 if 6 < limite else limite, limite)

        classes = np.random.choice(list(indices_disponiveis.keys()), size=qtd_classes, replace=False)
        for i in classes:
            qtd_client = M // qtd_classes
            clients[client].extend(indices_disponiveis[i][:qtd_client])
            indices_disponiveis[i] = indices_disponiveis[i][qtd_client:]
            if len(indices_disponiveis[i]) == 0:
                del indices_disponiveis[i]

        if client == num_clients - 1:
            for chave_sobra in list(indices_disponiveis.keys()):
                clients[client].extend(indices_disponiveis[chave_sobra])

    dict_test = _dividir_testset_iid(testset, num_clients)
    return clients, dict_test, False


def distribuicao_adap_non_iid(
    trainset,
    testset,
    num_clients: int = 10,
    M: int = 6000,
    qtd_non_iid: int = 5,
    qtd_classes: int = 2,
):
    labels = np.array(trainset.targets)
    indices_disponiveis = {i: list(np.where(labels == i)[0]) for i in range(10)}
    for k in indices_disponiveis:
        np.random.shuffle(indices_disponiveis[k])

    clients = {i: [] for i in range(num_clients)}
    for client in range(num_clients):
        if not indices_disponiveis:
            break

        if client < qtd_non_iid:
            k_escolher = min(qtd_classes, len(indices_disponiveis))
            classes = np.random.choice(list(indices_disponiveis.keys()), size=k_escolher, replace=False)
            for classe in classes:
                qtd_cada_client = M // k_escolher
                clients[client].extend(indices_disponiveis[classe][:qtd_cada_client])
                indices_disponiveis[classe] = indices_disponiveis[classe][qtd_cada_client:]
                if len(indices_disponiveis[classe]) == 0:
                    del indices_disponiveis[classe]
        else:
            classes_disponiveis = list(indices_disponiveis.keys())
            qtd = M // len(classes_disponiveis)
            for classe in classes_disponiveis:
                clients[client].extend(indices_disponiveis[classe][:qtd])
                indices_disponiveis[classe] = indices_disponiveis[classe][qtd:]
                if len(indices_disponiveis[classe]) == 0:
                    del indices_disponiveis[classe]

        if client == num_clients - 1:
            for classe in list(indices_disponiveis.keys()):
                clients[client].extend(indices_disponiveis[classe])

    dict_test = _dividir_testset_iid(testset, num_clients)
    return clients, dict_test, False