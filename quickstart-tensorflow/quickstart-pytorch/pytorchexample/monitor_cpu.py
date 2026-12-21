from datetime import datetime
import io
import os
from pathlib import Path
import shutil
import time
import psutil

BASE_RESULTS_DIR = Path(
    r"D:\IC\Flower2025\quickstart-tensorflow\quickstart-pytorch\Resultados_Multirun_Logs"
)

_FUNCOES_CPU_PROFILE: list = []


def registrar_profile_cpu(func):
    """Registra a função para o line_profiler sem alterar sua execução (overhead zero quando desativado)."""
    alvo = getattr(func, "__wrapped__", func)
    if alvo not in _FUNCOES_CPU_PROFILE:
        _FUNCOES_CPU_PROFILE.append(alvo)
    return func


def _dir_cpu_cliente(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
) -> Path:
    pasta = (
        BASE_RESULTS_DIR
        / data_execucao
        / f"{algoritmo}_{distribuicao}"
        / f"Rodagem_{int(execucao)}"
        / "Hardware"
        / "Cliente"
        / "CPU"
    )
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def _prefixo(algoritmo: str, distribuicao: str, execucao: int) -> str:
    return f"{algoritmo}_{distribuicao}_rodagem_{execucao}"


def _rotular_processo_python(
    cmdline: list[str] | None,
    algoritmo: str,
    distribuicao: str,
) -> str:
    """Mesmo padrão de rótulo do monitor_ram.py para os processos Python."""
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


def _capturar_snapshot_processos_cpu(
    algoritmo: str,
    distribuicao: str,
) -> dict[int, tuple[str, float, float, float]]:
    """Retorna {pid: (rotulo, user_s, system_s, total_s)} de todos os processos Python ativos."""
    snapshot: dict[int, tuple[str, float, float, float]] = {}
    for proc in psutil.process_iter(["pid", "name", "cmdline", "cpu_times"]):
        try:
            nome = (proc.info["name"] or "").lower()
            ct = proc.info["cpu_times"]
            if "python" in nome and ct is not None:
                user_s = float(ct.user)
                sys_s = float(ct.system)
                total_s = user_s + sys_s
                rotulo = _rotular_processo_python(
                    proc.info.get("cmdline"), algoritmo, distribuicao
                )
                snapshot[proc.info["pid"]] = (rotulo, user_s, sys_s, total_s)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return snapshot


def _gravar_log_processos_cpu(
    tmp_dir: Path,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int,
    client_id: int,
    momento: str,
    snapshot_atual: dict[int, tuple[str, float, float, float]],
    snapshot_antes: dict[int, tuple[str, float, float, float]] | None = None,
    wall_time_s: float | None = None,
) -> float:
    """
    Grava o bloco de processos Python no mesmo formato de processos_ram.txt.
    Retorna a soma total de CPU acumulada (ou delta total quando snapshot_antes é informado).
    """
    pids_ordenados = sorted(snapshot_atual.keys())
    soma_acum_s = sum(snapshot_atual[pid][3] for pid in pids_ordenados)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if snapshot_antes is not None and wall_time_s is not None:
        deltas: dict[int, float] = {}
        for pid in pids_ordenados:
            total_depois = snapshot_atual[pid][3]
            total_antes = snapshot_antes[pid][3] if pid in snapshot_antes else 0.0
            deltas[pid] = max(0.0, total_depois - total_antes)
        soma_delta_s = sum(deltas.values())

        linhas = [
            f"[{ts}] === Algoritmo: {algoritmo} | Dist: {distribuicao} | Execução: {execucao} | Round {round_num} | Cliente {client_id} - {momento} ===",
            f"Soma CPU Acumulada Python: {soma_acum_s:.4f}s | Delta CPU Treino: +{soma_delta_s:.4f}s | Wall: {wall_time_s:.4f}s | Qtd Processos Python: {len(pids_ordenados)}",
            "-" * 115,
        ]
        for pid in pids_ordenados:
            rotulo, _, _, total_s = snapshot_atual[pid]
            delta_s = deltas[pid]
            uso_pct = (delta_s / max(wall_time_s, 1e-9)) * 100.0
            linhas.append(
                f"PID: {pid:<8} | Processo: {rotulo:<62} | CPU: {total_s:>9.4f}s | Delta: +{delta_s:>7.4f}s ({uso_pct:>6.2f}%)"
            )
        retorno = soma_delta_s
    else:
        linhas = [
            f"[{ts}] === Algoritmo: {algoritmo} | Dist: {distribuicao} | Execução: {execucao} | Round {round_num} | Cliente {client_id} - {momento} ===",
            f"Soma CPU Acumulada Python: {soma_acum_s:.4f}s | Qtd Processos Python: {len(pids_ordenados)}",
            "-" * 115,
        ]
        for pid in pids_ordenados:
            rotulo, user_s, sys_s, total_s = snapshot_atual[pid]
            linhas.append(
                f"PID: {pid:<8} | Processo: {rotulo:<62} | CPU: {total_s:>9.4f}s (User: {user_s:>8.4f}s | Sys: {sys_s:>7.4f}s)"
            )
        retorno = soma_acum_s

    arq = tmp_dir / f"proc_r{int(round_num):04d}_c{int(client_id):04d}.txt"
    with open(arq, "a", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n\n")

    return retorno


def limpar_logs_rodagem_cpu(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
) -> None:
    """Limpa logs anteriores de CPU apenas desta rodagem para evitar blocos duplicados."""
    pasta_cpu = _dir_cpu_cliente(data_execucao, algoritmo, distribuicao, execucao)
    for item in pasta_cpu.iterdir():
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        else:
            item.unlink(missing_ok=True)


def executar_com_monitor_cpu(
    func,
    *args,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int,
    client_id: int,
    data_execucao: str,
    ativar_line_profiler: bool = False,
    **kwargs,
):
    """
    Espelha executar_com_monitor_ram para CPU, salvando em Rodagem_<N>\Hardware\Cliente\CPU\:
      1. Snapshot de todos os processos Python (ANTES e DEPOIS) -> ..._processos_cpu.txt
      2. Medição isolada do PID atual (cpu_times + wall_time)   -> ..._cpu_usage.txt
      3. Relatório linha a linha via line_profiler (se ativo)   -> ..._profile_cpu_linha_a_linha.txt
    """
    pasta_cpu = _dir_cpu_cliente(data_execucao, algoritmo, distribuicao, execucao)
    tmp_dir = pasta_cpu / ".tmp_cpu"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1a. Foto de todos os processos Python ANTES do treino (fora do cronômetro do treino)
    snap_antes = _capturar_snapshot_processos_cpu(algoritmo, distribuicao)
    _gravar_log_processos_cpu(
        tmp_dir=tmp_dir,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        round_num=round_num,
        client_id=client_id,
        momento="ANTES do Treino",
        snapshot_atual=snap_antes,
    )

    # 2. Medição isolada do PID atual + line_profiler opcional
    proc = psutil.Process(os.getpid())
    pid = proc.pid
    ts_inicio = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cpu_antes = proc.cpu_times()
    wall_antes = time.perf_counter()

    lp = None
    if ativar_line_profiler:
        from line_profiler import LineProfiler

        lp = LineProfiler()
        alvo_principal = getattr(func, "__wrapped__", func)
        if getattr(alvo_principal, "__name__", "") != "<lambda>":
            lp.add_function(alvo_principal)
        for fn in _FUNCOES_CPU_PROFILE:
            if fn is not alvo_principal:
                lp.add_function(fn)
        resultado = lp.runcall(func, *args, **kwargs)
    else:
        resultado = func(*args, **kwargs)

    wall_depois = time.perf_counter()
    cpu_depois = proc.cpu_times()

    cpu_user_s = max(0.0, float(cpu_depois.user - cpu_antes.user))
    cpu_system_s = max(0.0, float(cpu_depois.system - cpu_antes.system))
    cpu_total_s = cpu_user_s + cpu_system_s
    wall_time_s = max(1e-9, float(wall_depois - wall_antes))
    cpu_nucleo_pct = (cpu_total_s / wall_time_s) * 100.0

    # 1b. Foto de todos os processos Python DEPOIS do treino (com delta por PID)
    snap_depois = _capturar_snapshot_processos_cpu(algoritmo, distribuicao)
    delta_total_python_s = _gravar_log_processos_cpu(
        tmp_dir=tmp_dir,
        algoritmo=algoritmo,
        distribuicao=distribuicao,
        execucao=execucao,
        round_num=round_num,
        client_id=client_id,
        momento="DEPOIS do Treino",
        snapshot_atual=snap_depois,
        snapshot_antes=snap_antes,
        wall_time_s=wall_time_s,
    )

    # Resumo psutil do PID do cliente
    linha_cpu = (
        f"[{ts_inicio}] Round {round_num} | Cliente {client_id} (PID {pid}) | "
        f"CPU Processo: {cpu_total_s:.4f}s (User: {cpu_user_s:.4f}s | Sys: {cpu_system_s:.4f}s) | "
        f"Delta Total Python: +{delta_total_python_s:.4f}s | "
        f"Wall: {wall_time_s:.4f}s | Uso Núcleo: {cpu_nucleo_pct:.2f}%\n"
    )
    (tmp_dir / f"usage_r{int(round_num):04d}_c{int(client_id):04d}.txt").write_text(
        linha_cpu, encoding="utf-8"
    )

    # Relatório linha a linha do line_profiler
    if lp is not None:
        buf = io.StringIO()
        buf.write(
            f"\n=== [{ts_inicio}] Algoritmo: {algoritmo} | Dist: {distribuicao} | "
            f"Execução: {execucao} | Round {round_num} | Cliente {client_id} (PID {pid}) ===\n"
        )
        lp.print_stats(stream=buf, output_unit=1e-3)  # milissegundos (ms)
        (tmp_dir / f"lineprof_r{int(round_num):04d}_c{int(client_id):04d}.txt").write_text(
            buf.getvalue(), encoding="utf-8"
        )

    metricas_cpu = {
        "cpu_processo_s": round(cpu_total_s, 4),
        "cpu_user_s": round(cpu_user_s, 4),
        "cpu_system_s": round(cpu_system_s, 4),
        "cpu_total_python_delta_s": round(delta_total_python_s, 4),
        "wall_time_treino_s": round(wall_time_s, 4),
        "cpu_utilizacao_nucleo_pct": round(cpu_nucleo_pct, 2),
    }
    return resultado, metricas_cpu


def _drenar(tmp_dir: Path, destino: Path, padrao: str, cabecalho: str | None = None) -> None:
    arquivos = sorted(tmp_dir.glob(padrao))
    if arquivos:
        with open(destino, "a", encoding="utf-8") as f_out:
            if cabecalho:
                f_out.write(cabecalho)
            for arq in arquivos:
                f_out.write(arq.read_text(encoding="utf-8"))
                arq.unlink(missing_ok=True)


def consolidar_logs_cpu_rodada(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int | None = None,
) -> None:
    """Consolida os 3 logs de CPU da rodada em ordem Cliente 0..9 dentro de Rodagem_<N>."""
    pasta_cpu = _dir_cpu_cliente(data_execucao, algoritmo, distribuicao, execucao)
    tmp_dir = pasta_cpu / ".tmp_cpu"
    if not tmp_dir.exists():
        return

    pref = _prefixo(algoritmo, distribuicao, execucao)
    sufixo = f"r{int(round_num):04d}_c*.txt" if round_num is not None else "r*.txt"

    _drenar(tmp_dir, pasta_cpu / f"{pref}_processos_cpu.txt", f"proc_{sufixo}")
    _drenar(
        tmp_dir,
        pasta_cpu / f"{pref}_cpu_usage.txt",
        f"usage_{sufixo}",
        cabecalho=f"\n--- Round {round_num} ---\n" if round_num is not None else None,
    )
    _drenar(tmp_dir, pasta_cpu / f"{pref}_profile_cpu_linha_a_linha.txt", f"lineprof_{sufixo}")

    try:
        if tmp_dir.exists() and not any(tmp_dir.iterdir()):
            tmp_dir.rmdir()
    except OSError:
        pass


def salvar_media_cpu_rodada_servidor(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int,
    cpu_processo_lista: list[float],
    wall_time_lista: list[float],
    utilizacao_lista: list[float],
) -> tuple[float, float, float]:
    """Salva a média aritmética de CPU dos clientes nesta rodada dentro de Rodagem_<N>."""
    media_cpu = sum(cpu_processo_lista) / len(cpu_processo_lista)
    media_wall = sum(wall_time_lista) / len(wall_time_lista)
    media_pct = sum(utilizacao_lista) / len(utilizacao_lista)

    pasta_cpu = _dir_cpu_cliente(data_execucao, algoritmo, distribuicao, execucao)
    pref = _prefixo(algoritmo, distribuicao, execucao)
    destino = pasta_cpu / f"{pref}_media_cpu_clientes.txt"

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(destino, "a", encoding="utf-8") as f_out:
        f_out.write(
            f"[{ts}] Round {round_num:>2} | Clientes: {len(cpu_processo_lista):>2} | "
            f"Média CPU Processo: {media_cpu:.4f}s | Média Wall: {media_wall:.4f}s | "
            f"Média Uso Núcleo: {media_pct:.2f}%\n"
        )
    return media_cpu, media_wall, media_pct


def salvar_resumo_final_cpu_servidor(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    medias_cpu: list[float],
    medias_wall: list[float],
    medias_pct: list[float],
) -> None:
    """Grava a linha final de MÉDIA GERAL no arquivo _media_cpu_clientes.txt de Rodagem_<N>."""
    if not medias_cpu:
        return
    pasta_cpu = _dir_cpu_cliente(data_execucao, algoritmo, distribuicao, execucao)
    pref = _prefixo(algoritmo, distribuicao, execucao)
    destino = pasta_cpu / f"{pref}_media_cpu_clientes.txt"

    with open(destino, "a", encoding="utf-8") as f_out:
        f_out.write("-" * 105 + "\n")
        f_out.write(
            f"MÉDIA GERAL ({len(medias_cpu)} rodadas) | "
            f"CPU Processo: {sum(medias_cpu)/len(medias_cpu):.4f}s | "
            f"Wall: {sum(medias_wall)/len(medias_wall):.4f}s | "
            f"Uso Núcleo: {sum(medias_pct)/len(medias_pct):.2f}%\n"
        )
