import csv
import functools
import io
import json
import os
import shutil
import statistics
import sys
from datetime import datetime
from pathlib import Path
import psutil
from memory_profiler import profile

BASE_RESULTADOS_DIR = Path(
    r"D:\IC\Flower2025\quickstart-tensorflow\quickstart-pytorch\Resultados_Multirun_Logs"
)

_PROFILE_RAM_ATIVO: bool = True

# Contexto do processo atual para nomear/organizar o @profile_to_file linha a linha
_CONTEXTO_PROFILE: dict = {
    "data_execucao": datetime.now().strftime("%Y-%m-%d"),
    "algoritmo": "FedAvg",
    "distribuicao": "desconhecida",
    "execucao": 1,
    "round_num": 0,
    "papel": "desconhecido",
}

COLUNAS_RODADAS = [
    "data",
    "algoritmo",
    "distribuicao",
    "execucao",
    "round",
    "accuracy_global",
    "loss_global",
    "eval_acc_clientes",
    "eval_loss_clientes",
    "train_loss_clientes",
    "media_ram_total_python_mb",
    "servidor_ram_total_python_mb",
    "servidor_ram_pid_rss_mb",
    "media_cpu_processo_s",
    "media_wall_time_treino_s",
    "media_cpu_utilizacao_nucleo_pct",
    "media_gpu_vram_pico_alocada_mb",
    "media_gpu_vram_pico_reservada_mb",
    "media_gpu_utilizacao_pct",
    "servidor_gpu_vram_pico_alocada_mb",
    "servidor_gpu_vram_pico_reservada_mb",
    "servidor_gpu_utilizacao_pct",
    "tempo_rodada_s",
    "tempo_acumulado_s",
]

METRICAS_NUMERICAS_RODADA = [
    c
    for c in COLUNAS_RODADAS
    if c not in ("data", "algoritmo", "distribuicao", "execucao", "round")
]

COLUNAS_RESUMO = [
    "data",
    "algoritmo",
    "distribuicao",
    "execucao",
    "num_rounds",
    "tempo_total_s",
    "accuracy_global_final",
    "accuracy_global_max",
    "media_geral_ram_python_mb",
    "media_geral_servidor_ram_python_mb",
    "media_geral_servidor_ram_pid_rss_mb",
    "media_geral_cpu_processo_s",
    "media_geral_wall_time_treino_s",
    "media_geral_cpu_utilizacao_nucleo_pct",
    "media_geral_gpu_vram_pico_alocada_mb",
    "media_geral_gpu_utilizacao_pct",
    "media_geral_servidor_gpu_vram_pico_alocada_mb",
    "media_geral_servidor_gpu_utilizacao_pct",
]

METRICAS_NUMERICAS_RESUMO = [
    c
    for c in COLUNAS_RESUMO
    if c not in ("data", "algoritmo", "distribuicao", "execucao", "num_rounds")
]


def definir_profile_ram_ativo(ativo: bool) -> None:
    """Liga ou desliga o @profile_to_file (memory_profiler linha a linha) no processo atual."""
    global _PROFILE_RAM_ATIVO
    _PROFILE_RAM_ATIVO = bool(ativo)


def obter_pasta_rodagem(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
) -> Path:
    """Retorna e cria: Resultados_Multirun_Logs\<DATA>\<Alg>_<Dist>\Rodagem_<N>"""
    pasta = (
        BASE_RESULTADOS_DIR
        / data_execucao
        / f"{algoritmo}_{distribuicao}"
        / f"Rodagem_{int(execucao)}"
    )
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def obter_pasta_ram_cliente(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int = 1,
) -> Path:
    """Retorna e cria: ...\<Alg>_<Dist>\Rodagem_<N>\Hardware\Cliente\RAM"""
    pasta = (
        obter_pasta_rodagem(data_execucao, algoritmo, distribuicao, execucao)
        / "Hardware"
        / "Cliente"
        / "RAM"
    )
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def obter_pasta_ram_servidor(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int = 1,
) -> Path:
    """Retorna e cria: ...\<Alg>_<Dist>\Rodagem_<N>\Hardware\Servidor\RAM"""
    pasta = (
        obter_pasta_rodagem(data_execucao, algoritmo, distribuicao, execucao)
        / "Hardware"
        / "Servidor"
        / "RAM"
    )
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def obter_pasta_metricas(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int = 1,
) -> Path:
    """Retorna e cria: ...\<Alg>_<Dist>\Rodagem_<N>\Metricas"""
    pasta = (
        obter_pasta_rodagem(data_execucao, algoritmo, distribuicao, execucao)
        / "Metricas"
    )
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def obter_pasta_media_combinacao(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
) -> Path:
    """Retorna e cria: ...\<DATA>\<Alg>_<Dist>\Media_e_Agregados"""
    pasta = (
        BASE_RESULTADOS_DIR
        / data_execucao
        / f"{algoritmo}_{distribuicao}"
        / "Media_e_Agregados"
    )
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def limpar_logs_rodagem_ram(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
) -> None:
    """Limpa logs anteriores de RAM (Cliente e Servidor) apenas desta rodagem."""
    for pasta in (
        obter_pasta_ram_cliente(data_execucao, algoritmo, distribuicao, execucao),
        obter_pasta_ram_servidor(data_execucao, algoritmo, distribuicao, execucao),
    ):
        for item in pasta.iterdir():
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)


def definir_contexto_profile(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int,
    papel: str,
) -> None:
    """Atualiza o contexto do processo atual para os logs de @profile_to_file."""
    _CONTEXTO_PROFILE.update(
        {
            "data_execucao": str(data_execucao),
            "algoritmo": str(algoritmo),
            "distribuicao": str(distribuicao),
            "execucao": int(execucao),
            "round_num": int(round_num),
            "papel": str(papel),
        }
    )


def _atualizar_contexto_dos_args(tag: str, args: tuple, kwargs: dict) -> None:
    """Extrai automaticamente metadados de Message/Context do Flower quando presentes."""
    todos_args = list(args) + list(kwargs.values())

    msg_cfg = None
    ctx = None
    for arg in todos_args:
        if hasattr(arg, "content") and isinstance(getattr(arg, "content", None), dict):
            if "config" in arg.content:
                msg_cfg = arg.content["config"]
        elif hasattr(arg, "node_config") and hasattr(arg, "run_config"):
            ctx = arg

    if ctx is not None:
        modo = str(ctx.run_config.get("modo-captura", "ram")).strip().lower()
        definir_profile_ram_ativo(modo in ("ram", "ram_gpu"))

        dist = str(ctx.run_config.get("distribuicao", _CONTEXTO_PROFILE["distribuicao"]))
        alg = str(ctx.run_config.get("algoritmo", _CONTEXTO_PROFILE["algoritmo"]))
        execucao = int(ctx.run_config.get("execucao", _CONTEXTO_PROFILE["execucao"]))
        cid = ctx.node_config.get("partition-id")
        papel = f"Cliente {cid}" if cid is not None else "Servidor"
        round_num = _CONTEXTO_PROFILE["round_num"]
        data_exec = _CONTEXTO_PROFILE["data_execucao"]

        if msg_cfg is not None:
            round_num = int(msg_cfg.get("server-round", round_num))
            data_exec = str(msg_cfg.get("data-execucao", data_exec))
            alg = str(msg_cfg.get("algoritmo", alg))
            execucao = int(msg_cfg.get("execucao", execucao))

        definir_contexto_profile(data_exec, alg, dist, execucao, round_num, papel)
    elif tag == "server_global_evaluate" and args and isinstance(args[0], int):
        _CONTEXTO_PROFILE["round_num"] = int(args[0])
        _CONTEXTO_PROFILE["papel"] = "Servidor"


def profile_to_file(tag: str, precision: int = 2):
    """
    Decorador do memory_profiler linha a linha.
    Quando modo-captura não for 'ram' nem 'ram_gpu', executa a função pura sem ativar sys.settrace.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            _atualizar_contexto_dos_args(tag, args, kwargs)

            if not _PROFILE_RAM_ATIVO:
                return func(*args, **kwargs)

            buf = io.StringIO()
            trace_anterior = sys.gettrace()
            try:
                wrapped = profile(func, stream=buf, precision=precision)
                resultado = wrapped(*args, **kwargs)
            finally:
                sys.settrace(trace_anterior)

            tabela = buf.getvalue().strip()
            if tabela:
                ctx = dict(_CONTEXTO_PROFILE)
                eh_servidor = ctx["papel"] == "Servidor"
                ram_dir = (
                    obter_pasta_ram_servidor(
                        ctx["data_execucao"],
                        ctx["algoritmo"],
                        ctx["distribuicao"],
                        ctx["execucao"],
                    )
                    if eh_servidor
                    else obter_pasta_ram_cliente(
                        ctx["data_execucao"],
                        ctx["algoritmo"],
                        ctx["distribuicao"],
                        ctx["execucao"],
                    )
                )
                tmp_dir = ram_dir / ".tmp_profile"
                tmp_dir.mkdir(parents=True, exist_ok=True)

                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                cabecalho = (
                    f"[{timestamp}] === Algoritmo: {ctx['algoritmo']} | Dist: {ctx['distribuicao']} "
                    f"| Execução: {ctx['execucao']} | Round {ctx['round_num']} | {ctx['papel']} "
                    f"| Função: {tag} | PID: {os.getpid()} ===\n"
                )
                bloco = cabecalho + tabela + "\n\n"

                papel_str = ctx["papel"]
                if papel_str.startswith("Cliente "):
                    cid_num = papel_str.replace("Cliente ", "").strip()
                    ordem_papel = f"c{int(cid_num):04d}" if cid_num.isdigit() else papel_str
                else:
                    ordem_papel = "z_servidor"

                ordem_func = {
                    "client_train": "1_client_train",
                    "task_train": "2_task_train",
                    "client_evaluate": "3_client_evaluate",
                    "task_test": "4_task_test",
                    "server_aggregate_train": "5_server_aggregate_train",
                    "server_global_evaluate": "6_server_global_evaluate",
                }.get(tag, f"9_{tag}")

                arq_tmp = tmp_dir / f"r{int(ctx['round_num']):04d}_{ordem_papel}_{ordem_func}.txt"
                with open(arq_tmp, "a", encoding="utf-8") as f:
                    f.write(bloco)

            return resultado

        return wrapper

    return decorator


def _rotular_processo_python(
    cmdline: list[str] | None,
    algoritmo: str,
    distribuicao: str,
) -> str:
    """Gera um rótulo legível para o processo Python a partir da linha de comando."""
    args = cmdline or []
    cmd_str = " ".join(args)
    cmd_lower = cmd_str.lower()

    if "dashboard.py" in cmd_lower:
        return "python [Ray_Engine: dashboard.py]"
    if "ray" in cmd_lower or "clientappactor" in cmd_lower or "default_worker" in cmd_lower:
        detalhe = (
            "ClientAppActor"
            if "clientapp" in cmd_lower
            else (args[1] if len(args) > 1 else "worker")
        )
        return f"python [Ray_Engine: {os.path.basename(detalhe)}]"
    if "superlink" in cmd_lower:
        return f"python [Flower_SuperLink | {algoritmo} - {distribuicao}]"
    if "serverapp" in cmd_lower:
        return f"python [Flower_ServerApp | {algoritmo} - {distribuicao}]"
    if "clientapp" in cmd_lower:
        return f"python [Flower_ClientApp | {algoritmo} - {distribuicao}]"
    if "main.py" in cmd_lower:
        return f"python [Main_Servidor_Hydra | {algoritmo} - {distribuicao}]"

    script = os.path.basename(args[1]) if len(args) > 1 else "python"
    return f"python [{script}]"


def _coletar_processos_python_ram(
    algoritmo: str,
    distribuicao: str,
) -> tuple[list[tuple[int, str, float]], float]:
    """Percorre todos os processos Python ativos via psutil e retorna (lista_processos, soma_mb)."""
    processos: list[tuple[int, str, float]] = []
    total_ram_bytes = 0

    for proc in psutil.process_iter(["pid", "name", "cmdline", "memory_info"]):
        try:
            nome = (proc.info["name"] or "").lower()
            mem_info = proc.info["memory_info"]
            if "python" in nome and mem_info is not None:
                rss_bytes = mem_info.rss
                total_ram_bytes += rss_bytes
                ram_mb = rss_bytes / (1024 * 1024)
                rotulo = _rotular_processo_python(
                    proc.info.get("cmdline"), algoritmo, distribuicao
                )
                processos.append((proc.info["pid"], rotulo, ram_mb))
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    processos.sort(key=lambda item: item[0])
    return processos, total_ram_bytes / (1024 * 1024)


def obter_ram_total_python_mb(
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int,
    client_id: int | str,
    momento: str,
    data_execucao: str,
    usar_staging_rodada: bool = True,
) -> float:
    """
    Soma o RSS de todos os processos Python ativos na máquina (MB) e salva
    o detalhamento por PID e nome do processo dentro de Rodagem_<N>.
    """
    processos, total_mb = _coletar_processos_python_ram(algoritmo, distribuicao)
    total_gb = total_mb / 1024.0

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    linhas = [
        f"[{timestamp}] === Algoritmo: {algoritmo} | Dist: {distribuicao} | Execução: {execucao} | Round {round_num} | Cliente {client_id} - {momento} ===",
        f"Soma Total Python: {total_mb:.2f} MB ({total_gb:.2f} GB) | Qtd Processos Python: {len(processos)}",
        "-" * 105,
    ]
    for pid, rotulo, ram_mb in processos:
        linhas.append(f"PID: {pid:<8} | Processo: {rotulo:<72} | RAM: {ram_mb:>8.2f} MB")

    bloco = "\n".join(linhas) + "\n\n"

    ram_dir = obter_pasta_ram_cliente(data_execucao, algoritmo, distribuicao, execucao)
    if usar_staging_rodada:
        tmp_dir = ram_dir / ".tmp_processos"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        cid_str = f"{int(client_id):04d}" if str(client_id).isdigit() else str(client_id)
        log_path = tmp_dir / f"r{int(round_num):04d}_c{cid_str}.txt"
    else:
        log_path = ram_dir / f"{algoritmo}_{distribuicao}_rodagem_{execucao}_processos_ram.txt"

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(bloco)

    return total_mb


def _drenar_staging(tmp_dir: Path, destino: Path, padrao: str) -> None:
    """Anexa arquivos temporários ordenados ao arquivo único final e limpa a pasta vazia."""
    if not tmp_dir.exists():
        return

    arquivos = sorted(tmp_dir.glob(padrao))
    if arquivos:
        with open(destino, "a", encoding="utf-8") as out:
            for arq in arquivos:
                out.write(arq.read_text(encoding="utf-8"))
                arq.unlink(missing_ok=True)

    try:
        if tmp_dir.exists() and not any(tmp_dir.iterdir()):
            tmp_dir.rmdir()
    except OSError:
        pass


def consolidar_logs_rodada(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int | None = None,
) -> None:
    """Consolida os logs de RAM (Cliente e Servidor) em arquivos ordenados dentro de Rodagem_<N>."""
    prefixo = f"{algoritmo}_{distribuicao}_rodagem_{execucao}"
    padrao = f"r{int(round_num):04d}_*.txt" if round_num is not None else "r*.txt"

    ram_dir = obter_pasta_ram_cliente(data_execucao, algoritmo, distribuicao, execucao)
    _drenar_staging(ram_dir / ".tmp_processos", ram_dir / f"{prefixo}_processos_ram.txt", padrao)
    _drenar_staging(
        ram_dir / ".tmp_profile", ram_dir / f"{prefixo}_profile_linha_a_linha.txt", padrao
    )

    srv_dir = obter_pasta_ram_servidor(data_execucao, algoritmo, distribuicao, execucao)
    _drenar_staging(
        srv_dir / ".tmp_profile",
        srv_dir / f"{prefixo}_profile_linha_a_linha_servidor.txt",
        padrao,
    )


def executar_com_monitor_ram(
    func,
    *args,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int,
    client_id: int | str,
    data_execucao: str,
    **kwargs,
):
    """
    Executa `func(*args, **kwargs)` coletando dentro de Rodagem_<N>\Hardware\Cliente\RAM\:
      1. Somatório de todos os processos Python via psutil (ANTES e DEPOIS do treino) -> ..._processos_ram.txt
      2. Profiling linha a linha via @profile_to_file (quando modo-captura in ('ram', 'ram_gpu')) -> ..._profile_linha_a_linha.txt
    """
    definir_contexto_profile(
        data_execucao=data_execucao,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        round_num=round_num,
        papel=f"Cliente {client_id}",
    )

    ram_python_antes_mb = obter_ram_total_python_mb(
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        round_num=round_num,
        client_id=client_id,
        momento="ANTES do Treino",
        data_execucao=data_execucao,
        usar_staging_rodada=True,
    )

    resultado = func(*args, **kwargs)

    ram_python_depois_mb = obter_ram_total_python_mb(
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        round_num=round_num,
        client_id=client_id,
        momento="DEPOIS do Treino",
        data_execucao=data_execucao,
        usar_staging_rodada=True,
    )

    metricas = {
        "ram_total_python_mb": round(float(ram_python_depois_mb), 2),
        "ram_total_python_antes_mb": round(float(ram_python_antes_mb), 2),
    }
    return resultado, metricas


def executar_com_monitor_ram_servidor(
    func,
    *args,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int,
    etapa: str,
    data_execucao: str,
    **kwargs,
):
    """
    Espelha executar_com_monitor_ram para o Servidor (aggregate_train / global_evaluate),
    salvando em Rodagem_<N>\Hardware\Servidor\RAM\ (psutil todos os processos + @profile linha a linha).
    """
    definir_contexto_profile(
        data_execucao=data_execucao,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        round_num=round_num,
        papel="Servidor",
    )

    srv_dir = obter_pasta_ram_servidor(data_execucao, algoritmo, distribuicao, execucao)
    prefixo = f"{algoritmo}_{distribuicao}_rodagem_{execucao}"
    proc_log_path = srv_dir / f"{prefixo}_processos_ram_servidor.txt"

    def _foto_processos_servidor(momento: str) -> float:
        processos, total_mb = _coletar_processos_python_ram(algoritmo, distribuicao)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        linhas = [
            f"[{ts}] === Algoritmo: {algoritmo} | Dist: {distribuicao} | Execução: {execucao} | Round {round_num} | Servidor ({etapa}) - {momento} ===",
            f"Soma Total Python: {total_mb:.2f} MB ({total_mb / 1024:.2f} GB) | Qtd Processos Python: {len(processos)}",
            "-" * 105,
        ]
        for pid, rotulo, ram_mb in processos:
            linhas.append(f"PID: {pid:<8} | Processo: {rotulo:<72} | RAM: {ram_mb:>8.2f} MB")
        with open(proc_log_path, "a", encoding="utf-8") as f:
            f.write("\n".join(linhas) + "\n\n")
        return total_mb

    ram_total_antes_mb = _foto_processos_servidor("ANTES")
    resultado = func(*args, **kwargs)
    ram_total_depois_mb = _foto_processos_servidor("DEPOIS")
    rss_pid_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

    metricas_srv = {
        "servidor_ram_total_python_antes_mb": round(float(ram_total_antes_mb), 2),
        "servidor_ram_total_python_mb": round(float(ram_total_depois_mb), 2),
        "servidor_ram_pid_rss_mb": round(float(rss_pid_mb), 2),
    }
    return resultado, metricas_srv


def salvar_media_ram_rodada_servidor(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int,
    consumos_python_mb: list[float],
) -> float:
    """Calcula e salva em TXT a média aritmética de RAM Total Python dos clientes na rodada."""
    media_python_mb = (
        sum(consumos_python_mb) / len(consumos_python_mb) if consumos_python_mb else 0.0
    )

    ram_dir = obter_pasta_ram_cliente(data_execucao, algoritmo, distribuicao, execucao)
    txt_path = (
        ram_dir / f"{algoritmo}_{distribuicao}_rodagem_{execucao}_media_ram_clientes.txt"
    )

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(txt_path, "a", encoding="utf-8") as f_txt:
        f_txt.write(
            f"[{timestamp}] Round {round_num:>2} | Clientes: {len(consumos_python_mb):>2} | "
            f"Média RAM Total Python: {media_python_mb:>8.2f} MB ({media_python_mb / 1024:.2f} GB)\n"
        )

    return media_python_mb


def salvar_resumo_final_ram_servidor(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    medias_rodadas_python: list[float],
) -> None:
    """Grava a média geral de RAM dos clientes ao final desta rodagem."""
    if not medias_rodadas_python:
        return

    media_geral_python = sum(medias_rodadas_python) / len(medias_rodadas_python)

    ram_dir = obter_pasta_ram_cliente(data_execucao, algoritmo, distribuicao, execucao)
    txt_path = (
        ram_dir / f"{algoritmo}_{distribuicao}_rodagem_{execucao}_media_ram_clientes.txt"
    )
    with open(txt_path, "a", encoding="utf-8") as f_txt:
        f_txt.write("-" * 105 + "\n")
        f_txt.write(
            f"MÉDIA GERAL ({len(medias_rodadas_python)} rodadas) | "
            f"RAM Total Python: {media_geral_python:.2f} MB ({media_geral_python / 1024:.2f} GB)\n"
        )


def salvar_resumo_final_ram_prop_servidor(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    metricas_servidor_por_rodada: dict[int, dict],
) -> None:
    """Grava resumo por rodada e MÉDIA GERAL de RAM do servidor em Hardware\Servidor\RAM\."""
    totais = [
        m["servidor_ram_total_python_mb"]
        for m in metricas_servidor_por_rodada.values()
        if "servidor_ram_total_python_mb" in m
    ]
    if not totais:
        return

    rss_lista = [
        m.get("servidor_ram_pid_rss_mb", 0.0)
        for m in metricas_servidor_por_rodada.values()
        if "servidor_ram_total_python_mb" in m
    ]

    srv_dir = obter_pasta_ram_servidor(data_execucao, algoritmo, distribuicao, execucao)
    prefixo = f"{algoritmo}_{distribuicao}_rodagem_{execucao}"
    destino = srv_dir / f"{prefixo}_resumo_ram_servidor.txt"

    linhas = [
        f"Resumo RAM do Servidor ({algoritmo} | {distribuicao} | Rodagem {execucao})",
        "=" * 105,
    ]
    for r in sorted(metricas_servidor_por_rodada.keys()):
        m = metricas_servidor_por_rodada[r]
        if "servidor_ram_total_python_mb" not in m:
            continue
        linhas.append(
            f"Round {r:>2} | RAM Total Python: {m['servidor_ram_total_python_mb']:>8.2f} MB "
            f"({m['servidor_ram_total_python_mb'] / 1024:.2f} GB) | "
            f"RSS PID Servidor: {m.get('servidor_ram_pid_rss_mb', 0.0):>8.2f} MB"
        )
    linhas.append("-" * 105)
    media_total = sum(totais) / len(totais)
    media_rss = sum(rss_lista) / len(rss_lista)
    linhas.append(
        f"MÉDIA GERAL ({len(totais)} rodadas) | "
        f"RAM Total Python: {media_total:.2f} MB ({media_total / 1024:.2f} GB) | "
        f"RSS PID Servidor: {media_rss:.2f} MB\n"
    )
    destino.write_text("\n".join(linhas), encoding="utf-8")


# ==============================================================================
# CONSOLIDAÇÃO E MÉDIAS ENTRE RODAGENS (<Alg>_<Dist>\Media_e_Agregados\)
# ==============================================================================
def _extrair_float(metric_record, chave: str) -> float | None:
    if metric_record is None or chave not in metric_record:
        return None
    return float(metric_record[chave])


def _para_float(valor) -> float | None:
    if valor is None:
        return None
    s = str(valor).strip()
    if s == "" or s.lower() == "none":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _media_e_desvio(valores: list[float]) -> tuple[float | None, float | None]:
    if not valores:
        return None, None
    media = statistics.mean(valores)
    desvio = statistics.stdev(valores) if len(valores) > 1 else 0.0
    return round(media, 4), round(desvio, 4)


def _fmt_md(media, std) -> str:
    if media is None:
        return "-"
    return f"{media} ± {std}"


def _chave_ordenacao(linha: dict, chaves: tuple[str, ...]) -> tuple:
    partes = []
    for k in chaves:
        val = linha.get(k, "")
        if k in ("execucao", "round"):
            try:
                partes.append(int(float(val)))
            except (ValueError, TypeError):
                partes.append(0)
        else:
            partes.append(str(val))
    return tuple(partes)


def _mesclar_csv_por_chave(
    csv_path: Path,
    novas_linhas: list[dict],
    colunas: list[str],
    chaves: tuple[str, ...],
) -> list[dict]:
    """
    Mescla novas linhas no CSV deduplicando por `chaves`.
    Preserva colunas já preenchidas quando a mesma rodagem é executada em outro modo (ex.: RAM e depois CPU/GPU).
    """
    registros: dict[tuple, dict] = {}

    if csv_path.exists():
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                base = {
                    c: (row.get(c) if row.get(c) not in ("", None) else None)
                    for c in colunas
                }
                chave = _chave_ordenacao(base, chaves)
                registros[chave] = base

    for linha in novas_linhas:
        chave = _chave_ordenacao(linha, chaves)
        if chave in registros:
            atual = registros[chave]
            for c in colunas:
                novo_val = linha.get(c)
                if novo_val is not None and str(novo_val).strip() != "":
                    atual[c] = novo_val
        else:
            registros[chave] = {c: linha.get(c) for c in colunas}

    linhas_ordenadas = [registros[k] for k in sorted(registros.keys())]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=colunas, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(linhas_ordenadas)

    return linhas_ordenadas


def _salvar_medias_por_rodada(linhas_hist: list[dict], destino_csv: Path) -> None:
    """Agrupa por round entre as N rodagens desta combinação e grava média e desvio-padrão."""
    grupos: dict[tuple[str, str, int], list[dict]] = {}
    for row in linhas_hist:
        alg = str(row.get("algoritmo", ""))
        dist = str(row.get("distribuicao", ""))
        rnd = int(float(row.get("round", 0)))
        grupos.setdefault((alg, dist, rnd), []).append(row)

    colunas = ["algoritmo", "distribuicao", "round", "qtd_rodagens"]
    for met in METRICAS_NUMERICAS_RODADA:
        colunas.extend([f"{met}_media", f"{met}_std"])

    saida: list[dict] = []
    for (alg, dist, rnd) in sorted(grupos.keys()):
        itens = grupos[(alg, dist, rnd)]
        rodagens_unicas = {str(x.get("execucao")) for x in itens}
        linha = {
            "algoritmo": alg,
            "distribuicao": dist,
            "round": rnd,
            "qtd_rodagens": len(rodagens_unicas),
        }
        for met in METRICAS_NUMERICAS_RODADA:
            vals = [v for x in itens if (v := _para_float(x.get(met))) is not None]
            m, d = _media_e_desvio(vals)
            linha[f"{met}_media"] = m
            linha[f"{met}_std"] = d
        saida.append(linha)

    with open(destino_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=colunas)
        writer.writeheader()
        writer.writerows(saida)


def _salvar_medias_gerais(
    linhas_resumo: list[dict],
    destino_csv: Path,
    destino_txt: Path,
) -> None:
    """Calcula a média e desvio-padrão geral entre todas as rodagens desta combinação."""
    grupos: dict[tuple[str, str], list[dict]] = {}
    for row in linhas_resumo:
        alg = str(row.get("algoritmo", ""))
        dist = str(row.get("distribuicao", ""))
        grupos.setdefault((alg, dist), []).append(row)

    colunas = ["algoritmo", "distribuicao", "qtd_rodagens"]
    for met in METRICAS_NUMERICAS_RESUMO:
        colunas.extend([f"{met}_media", f"{met}_std"])

    saida: list[dict] = []
    for (alg, dist) in sorted(grupos.keys()):
        itens = grupos[(alg, dist)]
        rodagens_unicas = {str(x.get("execucao")) for x in itens}
        linha = {
            "algoritmo": alg,
            "distribuicao": dist,
            "qtd_rodagens": len(rodagens_unicas),
        }
        for met in METRICAS_NUMERICAS_RESUMO:
            vals = [v for x in itens if (v := _para_float(x.get(met))) is not None]
            m, d = _media_e_desvio(vals)
            linha[f"{met}_media"] = m
            linha[f"{met}_std"] = d
        saida.append(linha)

    with open(destino_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=colunas)
        writer.writeheader()
        writer.writerows(saida)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    linhas_txt = [f"Atualizado em: {ts}", "=" * 95]
    for s in saida:
        linhas_txt.extend(
            [
                f"Algoritmo: {s['algoritmo']} | Distribuição: {s['distribuicao']} | Rodagens agregadas: {s['qtd_rodagens']}",
                f"  Acurácia Global Final         : {_fmt_md(s['accuracy_global_final_media'], s['accuracy_global_final_std'])}",
                f"  Acurácia Global Máx.          : {_fmt_md(s['accuracy_global_max_media'], s['accuracy_global_max_std'])}",
                f"  Tempo Total (s)               : {_fmt_md(s['tempo_total_s_media'], s['tempo_total_s_std'])}",
                f"  RAM Total Python Cliente (MB) : {_fmt_md(s['media_geral_ram_python_mb_media'], s['media_geral_ram_python_mb_std'])}",
                f"  RAM Total Python Servidor (MB): {_fmt_md(s['media_geral_servidor_ram_python_mb_media'], s['media_geral_servidor_ram_python_mb_std'])}",
                f"  RAM RSS PID Servidor (MB)     : {_fmt_md(s['media_geral_servidor_ram_pid_rss_mb_media'], s['media_geral_servidor_ram_pid_rss_mb_std'])}",
                f"  CPU Processo Cliente (s)      : {_fmt_md(s['media_geral_cpu_processo_s_media'], s['media_geral_cpu_processo_s_std'])}",
                f"  Wall Treino Cliente (s)       : {_fmt_md(s['media_geral_wall_time_treino_s_media'], s['media_geral_wall_time_treino_s_std'])}",
                f"  Uso Núcleo CPU Cliente (%)    : {_fmt_md(s['media_geral_cpu_utilizacao_nucleo_pct_media'], s['media_geral_cpu_utilizacao_nucleo_pct_std'])}",
                f"  GPU VRAM Pico Cliente (MB)    : {_fmt_md(s['media_geral_gpu_vram_pico_alocada_mb_media'], s['media_geral_gpu_vram_pico_alocada_mb_std'])}",
                f"  GPU Uso Cliente (%)           : {_fmt_md(s['media_geral_gpu_utilizacao_pct_media'], s['media_geral_gpu_utilizacao_pct_std'])}",
                f"  GPU VRAM Pico Servidor (MB)   : {_fmt_md(s['media_geral_servidor_gpu_vram_pico_alocada_mb_media'], s['media_geral_servidor_gpu_vram_pico_alocada_mb_std'])}",
                f"  GPU Uso Servidor (%)          : {_fmt_md(s['media_geral_servidor_gpu_utilizacao_pct_media'], s['media_geral_servidor_gpu_utilizacao_pct_std'])}",
                "-" * 95,
            ]
        )
    destino_txt.write_text("\n".join(linhas_txt) + "\n", encoding="utf-8")


def salvar_resultados_experimento(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    result,
    tempo_total_s: float,
    tempos_rodadas_s: dict[int, float] | None = None,
    metricas_servidor_por_rodada: dict[int, dict] | None = None,
) -> None:
    """
    Salva:
      1. Arquivos individuais da rodagem em <Alg>_<Dist>\Rodagem_<N>\Metricas\
      2. Médias e agregados entre rodagens em <Alg>_<Dist>\Media_e_Agregados\
    """
    tempos_rodadas_s = tempos_rodadas_s or {}
    metricas_servidor_por_rodada = metricas_servidor_por_rodada or {}
    eval_srv = result.evaluate_metrics_serverapp or {}
    eval_cli = result.evaluate_metrics_clientapp or {}
    train_cli = result.train_metrics_clientapp or {}

    rodadas = sorted(
        set(eval_srv.keys())
        | set(eval_cli.keys())
        | set(train_cli.keys())
        | set(metricas_servidor_por_rodada.keys())
    )

    linhas_rodadas: list[dict] = []
    tempo_acumulado = 0.0
    for r in rodadas:
        t_rodada = tempos_rodadas_s.get(r)
        if t_rodada is not None:
            tempo_acumulado += t_rodada

        srv_r = eval_srv.get(r)
        cli_eval_r = eval_cli.get(r)
        cli_train_r = train_cli.get(r)
        hw_srv_r = metricas_servidor_por_rodada.get(r, {})

        linhas_rodadas.append(
            {
                "data": data_execucao,
                "algoritmo": algoritmo,
                "distribuicao": distribuicao,
                "execucao": execucao,
                "round": r,
                "accuracy_global": _extrair_float(srv_r, "accuracy"),
                "loss_global": _extrair_float(srv_r, "loss"),
                "eval_acc_clientes": _extrair_float(cli_eval_r, "eval_acc"),
                "eval_loss_clientes": _extrair_float(cli_eval_r, "eval_loss"),
                "train_loss_clientes": _extrair_float(cli_train_r, "train_loss"),
                "media_ram_total_python_mb": _extrair_float(cli_train_r, "ram_total_python_mb"),
                "servidor_ram_total_python_mb": hw_srv_r.get("servidor_ram_total_python_mb"),
                "servidor_ram_pid_rss_mb": hw_srv_r.get("servidor_ram_pid_rss_mb"),
                "media_cpu_processo_s": _extrair_float(cli_train_r, "cpu_processo_s"),
                "media_wall_time_treino_s": _extrair_float(cli_train_r, "wall_time_treino_s"),
                "media_cpu_utilizacao_nucleo_pct": _extrair_float(
                    cli_train_r, "cpu_utilizacao_nucleo_pct"
                ),
                "media_gpu_vram_pico_alocada_mb": _extrair_float(
                    cli_train_r, "gpu_vram_pico_alocada_mb"
                ),
                "media_gpu_vram_pico_reservada_mb": _extrair_float(
                    cli_train_r, "gpu_vram_pico_reservada_mb"
                ),
                "media_gpu_utilizacao_pct": _extrair_float(cli_train_r, "gpu_utilizacao_pct"),
                "servidor_gpu_vram_pico_alocada_mb": hw_srv_r.get(
                    "servidor_gpu_vram_pico_alocada_mb"
                ),
                "servidor_gpu_vram_pico_reservada_mb": hw_srv_r.get(
                    "servidor_gpu_vram_pico_reservada_mb"
                ),
                "servidor_gpu_utilizacao_pct": hw_srv_r.get("servidor_gpu_utilizacao_pct"),
                "tempo_rodada_s": round(t_rodada, 2) if t_rodada is not None else None,
                "tempo_acumulado_s": round(tempo_acumulado, 2) if t_rodada is not None else None,
            }
        )

    # --- 1. Arquivos individuais dentro de Rodagem_<N>\Metricas\ ---
    pasta_metricas = obter_pasta_metricas(data_execucao, algoritmo, distribuicao, execucao)
    prefixo = f"{algoritmo}_{distribuicao}_rodagem_{execucao}"

    if linhas_rodadas:
        with open(pasta_metricas / f"{prefixo}_metricas.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUNAS_RODADAS)
            writer.writeheader()
            writer.writerows(linhas_rodadas)

    def _media_col(nome_col: str, casas: int = 2) -> float | None:
        vals = [l[nome_col] for l in linhas_rodadas if l[nome_col] is not None]
        return round(sum(vals) / len(vals), casas) if vals else None

    acuracias_globais = [
        l["accuracy_global"] for l in linhas_rodadas if l["accuracy_global"] is not None
    ]

    linha_resumo = {
        "data": data_execucao,
        "algoritmo": algoritmo,
        "distribuicao": distribuicao,
        "execucao": execucao,
        "num_rounds": max(rodadas) if rodadas else 0,
        "tempo_total_s": round(tempo_total_s, 2),
        "accuracy_global_final": acuracias_globais[-1] if acuracias_globais else None,
        "accuracy_global_max": max(acuracias_globais) if acuracias_globais else None,
        "media_geral_ram_python_mb": _media_col("media_ram_total_python_mb", 2),
        "media_geral_servidor_ram_python_mb": _media_col("servidor_ram_total_python_mb", 2),
        "media_geral_servidor_ram_pid_rss_mb": _media_col("servidor_ram_pid_rss_mb", 2),
        "media_geral_cpu_processo_s": _media_col("media_cpu_processo_s", 4),
        "media_geral_wall_time_treino_s": _media_col("media_wall_time_treino_s", 4),
        "media_geral_cpu_utilizacao_nucleo_pct": _media_col(
            "media_cpu_utilizacao_nucleo_pct", 2
        ),
        "media_geral_gpu_vram_pico_alocada_mb": _media_col("media_gpu_vram_pico_alocada_mb", 2),
        "media_geral_gpu_utilizacao_pct": _media_col("media_gpu_utilizacao_pct", 2),
        "media_geral_servidor_gpu_vram_pico_alocada_mb": _media_col(
            "servidor_gpu_vram_pico_alocada_mb", 2
        ),
        "media_geral_servidor_gpu_utilizacao_pct": _media_col("servidor_gpu_utilizacao_pct", 2),
    }

    resumo_json = {
        **linha_resumo,
        "rounds": [l["round"] for l in linhas_rodadas],
        "accuracy": [l["accuracy_global"] for l in linhas_rodadas],
        "loss": [l["loss_global"] for l in linhas_rodadas],
        "detalhes_rodadas": linhas_rodadas,
    }
    with open(pasta_metricas / f"{prefixo}_metricas.json", "w", encoding="utf-8") as f:
        json.dump(resumo_json, f, indent=2, ensure_ascii=False)

    with open(pasta_metricas / f"{prefixo}_tempo.txt", "w", encoding="utf-8") as f:
        f.write(
            f"Algoritmo: {algoritmo} | Distribuição: {distribuicao} | Execução: {execucao}\n"
            f"Tempo Total de Rodagem: {tempo_total_s:.2f}s ({tempo_total_s / 60:.2f} min)\n"
            f"Acurácia Global Final: {linha_resumo['accuracy_global_final']}\n"
            f"Acurácia Global Máxima: {linha_resumo['accuracy_global_max']}\n"
        )

    # --- 2. Media_e_Agregados apenas desta combinação (<Alg>_<Dist>\Media_e_Agregados\) ---
    pasta_media_comb = obter_pasta_media_combinacao(data_execucao, algoritmo, distribuicao)
    hist_comb = _mesclar_csv_por_chave(
        pasta_media_comb / "historico_rodadas_agregado.csv",
        linhas_rodadas,
        COLUNAS_RODADAS,
        chaves=("algoritmo", "distribuicao", "execucao", "round"),
    )
    resumo_comb = _mesclar_csv_por_chave(
        pasta_media_comb / "resumo_rodagens.csv",
        [linha_resumo],
        COLUNAS_RESUMO,
        chaves=("algoritmo", "distribuicao", "execucao"),
    )
    _salvar_medias_por_rodada(hist_comb, pasta_media_comb / "media_por_rodada.csv")
    _salvar_medias_gerais(
        resumo_comb,
        pasta_media_comb / "media_geral_rodagens.csv",
        destino_txt=pasta_media_comb / "media_geral_rodagens.txt",
    )
