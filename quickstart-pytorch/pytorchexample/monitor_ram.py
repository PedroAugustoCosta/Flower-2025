import csv
import functools
import io
import json
import os
import sys
from datetime import datetime
from pathlib import Path
import psutil
from memory_profiler import memory_usage, profile
import threading
BASE_RESULTADOS_DIR = Path(
    r"D:\IC\Flower2025\quickstart-tensorflow\quickstart-pytorch\Resultados_Multirun_Logs"
)

# Contexto do processo atual para nomear/organizar o @profile_to_file linha a linha
_CONTEXTO_PROFILE: dict = {
    "data_execucao": datetime.now().strftime("%Y-%m-%d"),
    "algoritmo": "FedAvg",
    "distribuicao": "desconhecida",
    "execucao": 1,
    "round_num": 0,
    "papel": "desconhecido",
}


def obter_pasta_ram_cliente(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
) -> Path:
    """Retorna e cria: Resultados_Multirun_Logs\\<DATA>\\<Algoritmo>_<Dist>\\Hardware\\Cliente\\RAM"""
    pasta = (
        BASE_RESULTADOS_DIR
        / data_execucao
        / f"{algoritmo}_{distribuicao}"
        / "Hardware"
        / "Cliente"
        / "RAM"
    )
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def obter_pasta_metricas(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
) -> Path:
    """Retorna e cria: Resultados_Multirun_Logs\\<DATA>\\<Algoritmo>_<Dist>\\Metricas"""
    pasta = BASE_RESULTADOS_DIR / data_execucao / f"{algoritmo}_{distribuicao}" / "Metricas"
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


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
    Grava em staging temporário por (round, cliente, função) para o servidor
    consolidar tudo em um único arquivo organizado sem conflito de escrita no Ray.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            _atualizar_contexto_dos_args(tag, args, kwargs)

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
                ram_dir = obter_pasta_ram_cliente(
                    ctx["data_execucao"], ctx["algoritmo"], ctx["distribuicao"]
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
                    "server_global_evaluate": "5_server_global_evaluate",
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
    o detalhamento por PID e nome do processo no formato de log do projeto.
    """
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
    total_mb = total_ram_bytes / (1024 * 1024)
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

    ram_dir = obter_pasta_ram_cliente(data_execucao, algoritmo, distribuicao)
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


def _salvar_log_memory_usage_cliente(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int,
    client_id: int | str,
    amostras_mb: list[float],
    interval: float,
) -> tuple[float, float]:
    """Salva o memory_usage em staging para consolidação em um único arquivo ordenado."""
    pid_atual = os.getpid()
    try:
        cmdline = psutil.Process(pid_atual).cmdline()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        cmdline = []
    rotulo = _rotular_processo_python(cmdline, algoritmo, distribuicao)

    pico_mb = max(amostras_mb)
    media_mb = sum(amostras_mb) / len(amostras_mb)
    inicial_mb = amostras_mb[0]
    final_mb = amostras_mb[-1]

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    linhas = [
        f"[{timestamp}] === Algoritmo: {algoritmo} | Dist: {distribuicao} | Execução: {execucao} | Round {round_num} | Cliente {client_id} - memory_usage ===",
        f"PID: {pid_atual:<8} | Processo: {rotulo}",
        f"Pico: {pico_mb:.2f} MB | Média: {media_mb:.2f} MB | Inicial: {inicial_mb:.2f} MB | Final: {final_mb:.2f} MB | Amostras ({interval}s): {len(amostras_mb)}",
        "-" * 105,
        "",
    ]

    ram_dir = obter_pasta_ram_cliente(data_execucao, algoritmo, distribuicao)
    tmp_dir = ram_dir / ".tmp_memory_usage"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cid_str = f"{int(client_id):04d}" if str(client_id).isdigit() else str(client_id)
    log_path = tmp_dir / f"r{int(round_num):04d}_c{cid_str}.txt"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")

    return pico_mb, media_mb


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
    """
    Consolida os 3 logs de clientes em arquivos únicos ordenados por Round e Cliente:
      - ..._processos_ram.txt
      - ..._memory_usage.txt
      - ..._profile_linha_a_linha.txt
    Se round_num for None, drena tudo o que restou (usado no encerramento).
    """
    ram_dir = obter_pasta_ram_cliente(data_execucao, algoritmo, distribuicao)
    prefixo = f"{algoritmo}_{distribuicao}_rodagem_{execucao}"
    padrao = f"r{int(round_num):04d}_*.txt" if round_num is not None else "r*.txt"

    _drenar_staging(ram_dir / ".tmp_processos", ram_dir / f"{prefixo}_processos_ram.txt", padrao)
    _drenar_staging(
        ram_dir / ".tmp_memory_usage", ram_dir / f"{prefixo}_memory_usage.txt", padrao
    )
    _drenar_staging(
        ram_dir / ".tmp_profile", ram_dir / f"{prefixo}_profile_linha_a_linha.txt", padrao
    )

def _medir_memory_usage_sem_spawn(func, args, kwargs, interval: float = 0.05):
    """
    Usa memory_profiler.memory_usage por PID em uma thread leve (sem multiprocessing.spawn),
    evitando duplicar processos do Ray (default_worker.py) e estourar a RAM no Windows.
    """
    pid_atual = os.getpid()
    amostras_mb: list[float] = []
    parar = threading.Event()

    def _coletar_amostra() -> None:
        leitura = memory_usage(
            pid_atual,
            interval=0.0,
            max_iterations=1,
            max_usage=False,
        )
        if isinstance(leitura, (list, tuple)):
            if leitura:
                amostras_mb.append(float(leitura[0]))
        else:
            amostras_mb.append(float(leitura))

    def _loop_amostragem() -> None:
        while not parar.wait(interval):
            try:
                _coletar_amostra()
            except Exception:
                break

    _coletar_amostra()
    monitor_thread = threading.Thread(target=_loop_amostragem, daemon=True)
    monitor_thread.start()
    try:
        resultado = func(*args, **kwargs)
    finally:
        parar.set()
        monitor_thread.join(timeout=1.0)
        try:
            _coletar_amostra()
        except Exception:
            pass

    return amostras_mb, resultado
def executar_com_monitor_ram(
    func,
    *args,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int,
    client_id: int | str,
    data_execucao: str,
    interval: float = 0.05,
    **kwargs,
):
    """
    Executa `func(*args, **kwargs)` coletando:
      1. Somatório de processos Python (ANTES e DEPOIS do treino) -> ..._processos_ram.txt
      2. memory_usage durante o treino -> ..._memory_usage.txt (unificado)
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

    amostras_brutas, resultado = _medir_memory_usage_sem_spawn(
        func,
        args,
        kwargs,
        interval=interval,
    )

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

    if isinstance(amostras_brutas, (int, float)):
        amostras_mb = [float(amostras_brutas)]
    else:
        amostras_mb = [float(v) for v in amostras_brutas]

    pico_memprof_mb, media_memprof_mb = _salvar_log_memory_usage_cliente(
        data_execucao=data_execucao,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        round_num=round_num,
        client_id=client_id,
        amostras_mb=amostras_mb,
        interval=interval,
    )

    metricas = {
        "ram_total_python_mb": round(float(ram_python_depois_mb), 2),
        "ram_total_python_antes_mb": round(float(ram_python_antes_mb), 2),
        "ram_memprof_peak_mb": round(float(pico_memprof_mb), 2),
        "ram_memprof_media_mb": round(float(media_memprof_mb), 2),
    }
    return resultado, metricas


def salvar_media_ram_rodada_servidor(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int,
    consumos_python_mb: list[float],
    consumos_memprof_peak_mb: list[float],
) -> tuple[float, float]:
    """Calcula e salva em TXT a média aritmética do consumo de RAM dos clientes na rodada."""
    media_python_mb = (
        sum(consumos_python_mb) / len(consumos_python_mb) if consumos_python_mb else 0.0
    )
    media_memprof_mb = (
        sum(consumos_memprof_peak_mb) / len(consumos_memprof_peak_mb)
        if consumos_memprof_peak_mb
        else 0.0
    )

    ram_dir = obter_pasta_ram_cliente(data_execucao, algoritmo, distribuicao)
    txt_path = (
        ram_dir / f"{algoritmo}_{distribuicao}_rodagem_{execucao}_media_ram_clientes.txt"
    )

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(txt_path, "a", encoding="utf-8") as f_txt:
        f_txt.write(
            f"[{timestamp}] Round {round_num:>2} | Clientes: {len(consumos_python_mb):>2} | "
            f"Média RAM Total Python: {media_python_mb:>8.2f} MB ({media_python_mb / 1024:.2f} GB) | "
            f"Média Pico memory_usage: {media_memprof_mb:>8.2f} MB\n"
        )

    return media_python_mb, media_memprof_mb


def salvar_resumo_final_ram_servidor(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    medias_rodadas_python: list[float],
    medias_rodadas_memprof: list[float],
) -> None:
    """Grava a média geral de todas as rodadas ao final da simulação."""
    if not medias_rodadas_python:
        return

    media_geral_python = sum(medias_rodadas_python) / len(medias_rodadas_python)
    media_geral_memprof = (
        sum(medias_rodadas_memprof) / len(medias_rodadas_memprof)
        if medias_rodadas_memprof
        else 0.0
    )

    ram_dir = obter_pasta_ram_cliente(data_execucao, algoritmo, distribuicao)
    txt_path = (
        ram_dir / f"{algoritmo}_{distribuicao}_rodagem_{execucao}_media_ram_clientes.txt"
    )
    with open(txt_path, "a", encoding="utf-8") as f_txt:
        f_txt.write("-" * 105 + "\n")
        f_txt.write(
            f"MÉDIA GERAL ({len(medias_rodadas_python)} rodadas) | "
            f"RAM Total Python: {media_geral_python:.2f} MB ({media_geral_python / 1024:.2f} GB) | "
            f"Pico memory_usage: {media_geral_memprof:.2f} MB\n"
        )


def _extrair_float(metric_record, chave: str) -> float | None:
    if metric_record is None or chave not in metric_record:
        return None
    return float(metric_record[chave])


def salvar_resultados_experimento(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    result,
    tempo_total_s: float,
    tempos_rodadas_s: dict[int, float] | None = None,
) -> None:
    """Salva acurácia, loss, RAM média e tempos em Metricas\\ e nos consolidados da data."""
    tempos_rodadas_s = tempos_rodadas_s or {}
    eval_srv = result.evaluate_metrics_serverapp or {}
    eval_cli = result.evaluate_metrics_clientapp or {}
    train_cli = result.train_metrics_clientapp or {}

    rodadas = sorted(set(eval_srv.keys()) | set(eval_cli.keys()) | set(train_cli.keys()))

    linhas_rodadas: list[dict] = []
    tempo_acumulado = 0.0
    for r in rodadas:
        t_rodada = tempos_rodadas_s.get(r)
        if t_rodada is not None:
            tempo_acumulado += t_rodada

        srv_r = eval_srv.get(r)
        cli_eval_r = eval_cli.get(r)
        cli_train_r = train_cli.get(r)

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
                "media_ram_memprof_peak_mb": _extrair_float(cli_train_r, "ram_memprof_peak_mb"),
                "tempo_rodada_s": round(t_rodada, 2) if t_rodada is not None else None,
                "tempo_acumulado_s": round(tempo_acumulado, 2) if t_rodada is not None else None,
            }
        )

    pasta_metricas = obter_pasta_metricas(data_execucao, algoritmo, distribuicao)
    prefixo = f"{algoritmo}_{distribuicao}_rodagem_{execucao}"
    colunas_rodadas = list(linhas_rodadas[0].keys()) if linhas_rodadas else []

    if linhas_rodadas:
        with open(pasta_metricas / f"{prefixo}_metricas.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=colunas_rodadas)
            writer.writeheader()
            writer.writerows(linhas_rodadas)

    acuracias_globais = [
        l["accuracy_global"] for l in linhas_rodadas if l["accuracy_global"] is not None
    ]
    rams_python = [
        l["media_ram_total_python_mb"]
        for l in linhas_rodadas
        if l["media_ram_total_python_mb"] is not None
    ]
    rams_memprof = [
        l["media_ram_memprof_peak_mb"]
        for l in linhas_rodadas
        if l["media_ram_memprof_peak_mb"] is not None
    ]

    resumo_json = {
        "data": data_execucao,
        "algoritmo": algoritmo,
        "distribuicao": distribuicao,
        "execucao": execucao,
        "num_rounds": max(rodadas) if rodadas else 0,
        "tempo_total_s": round(tempo_total_s, 2),
        "accuracy_global_final": acuracias_globais[-1] if acuracias_globais else None,
        "accuracy_global_max": max(acuracias_globais) if acuracias_globais else None,
        "media_geral_ram_python_mb": (
            round(sum(rams_python) / len(rams_python), 2) if rams_python else None
        ),
        "media_geral_ram_memprof_peak_mb": (
            round(sum(rams_memprof) / len(rams_memprof), 2) if rams_memprof else None
        ),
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
            f"Acurácia Global Final: {resumo_json['accuracy_global_final']}\n"
            f"Acurácia Global Máxima: {resumo_json['accuracy_global_max']}\n"
        )

    pasta_data = BASE_RESULTADOS_DIR / data_execucao
    pasta_data.mkdir(parents=True, exist_ok=True)

    csv_hist = pasta_data / "historico_rodadas_consolidado.csv"
    escrever_cab_hist = not csv_hist.exists()
    if linhas_rodadas:
        with open(csv_hist, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=colunas_rodadas)
            if escrever_cab_hist:
                writer.writeheader()
            writer.writerows(linhas_rodadas)

    csv_resumo = pasta_data / "resumo_geral_experimentos.csv"
    linha_resumo = {
        "data": data_execucao,
        "algoritmo": algoritmo,
        "distribuicao": distribuicao,
        "execucao": execucao,
        "num_rounds": resumo_json["num_rounds"],
        "tempo_total_s": resumo_json["tempo_total_s"],
        "accuracy_global_final": resumo_json["accuracy_global_final"],
        "accuracy_global_max": resumo_json["accuracy_global_max"],
        "media_geral_ram_python_mb": resumo_json["media_geral_ram_python_mb"],
        "media_geral_ram_memprof_peak_mb": resumo_json["media_geral_ram_memprof_peak_mb"],
    }
    escrever_cab_resumo = not csv_resumo.exists()
    with open(csv_resumo, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(linha_resumo.keys()))
        if escrever_cab_resumo:
            writer.writeheader()
        writer.writerow(linha_resumo)