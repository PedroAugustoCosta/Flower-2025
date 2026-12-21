from datetime import datetime
import os
from pathlib import Path
import shutil
import torch

BASE_RESULTS_DIR = Path(
    r"D:\IC\Flower2025\quickstart-tensorflow\quickstart-pytorch\Resultados_Multirun_Logs"
)

try:
    import pynvml

    _PYNVML_DISPONIVEL = True
except ImportError:
    pynvml = None
    _PYNVML_DISPONIVEL = False


def _dir_gpu(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    papel: str = "Cliente",
) -> Path:
    subpasta = "Servidor" if papel.lower() == "servidor" else "Cliente"
    pasta = (
        BASE_RESULTS_DIR
        / data_execucao
        / f"{algoritmo}_{distribuicao}"
        / f"Rodagem_{int(execucao)}"
        / "Hardware"
        / subpasta
        / "GPU"
    )
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def _prefixo(algoritmo: str, distribuicao: str, execucao: int) -> str:
    return f"{algoritmo}_{distribuicao}_rodagem_{execucao}"


def limpar_logs_rodagem_gpu(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
) -> None:
    """Limpa logs anteriores de GPU (Cliente e Servidor) apenas desta rodagem."""
    for papel in ("Cliente", "Servidor"):
        pasta = _dir_gpu(data_execucao, algoritmo, distribuicao, execucao, papel=papel)
        for item in pasta.iterdir():
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)


def _ler_snapshot_nvml(device_index: int = 0) -> dict:
    """Lê telemetria da placa inteira e processos ativos na GPU via nvidia-ml-py (NVML)."""
    vazio = {
        "disponivel": False,
        "nome_gpu": "Indisponível (CPU)",
        "vram_placa_usada_mb": 0.0,
        "vram_placa_total_mb": 0.0,
        "gpu_utilizacao_pct": 0.0,
        "mem_utilizacao_pct": 0.0,
        "temperatura_c": 0.0,
        "processos": [],
    }
    if not _PYNVML_DISPONIVEL:
        return vazio

    iniciado = False
    try:
        pynvml.nvmlInit()
        iniciado = True
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        nome = pynvml.nvmlDeviceGetName(handle)
        if isinstance(nome, bytes):
            nome = nome.decode("utf-8", errors="ignore")

        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        try:
            temp = float(
                pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            )
        except Exception:
            temp = 0.0

        processos_gpu: list[tuple[int, float]] = []
        try:
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            for p in procs:
                vram_mb = (
                    float(p.usedGpuMemory) / (1024 * 1024)
                    if p.usedGpuMemory not in (None, pynvml.NVML_VALUE_NOT_AVAILABLE)
                    else 0.0
                )
                processos_gpu.append((int(p.pid), vram_mb))
        except Exception:
            pass

        processos_gpu.sort(key=lambda item: item[0])
        return {
            "disponivel": True,
            "nome_gpu": str(nome),
            "vram_placa_usada_mb": float(mem.used) / (1024 * 1024),
            "vram_placa_total_mb": float(mem.total) / (1024 * 1024),
            "gpu_utilizacao_pct": float(util.gpu),
            "mem_utilizacao_pct": float(util.memory),
            "temperatura_c": temp,
            "processos": processos_gpu,
        }
    except Exception:
        return vazio
    finally:
        if iniciado:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def _formatar_bloco_processos_gpu(
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int,
    identificador: str,
    momento: str,
    snap: dict,
) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    linhas = [
        f"[{ts}] === Algoritmo: {algoritmo} | Dist: {distribuicao} | Execução: {execucao} | Round {round_num} | {identificador} - {momento} ===",
        f"GPU: {snap['nome_gpu']} | VRAM Placa: {snap['vram_placa_usada_mb']:.2f} / {snap['vram_placa_total_mb']:.2f} MB | "
        f"Uso GPU: {snap['gpu_utilizacao_pct']:.1f}% | Uso Mem: {snap['mem_utilizacao_pct']:.1f}% | "
        f"Temp: {snap['temperatura_c']:.0f}°C | Qtd Processos Compute: {len(snap['processos'])}",
        "-" * 110,
    ]
    if snap["processos"]:
        for pid, vram_mb in snap["processos"]:
            linhas.append(f"PID: {pid:<8} | VRAM Compute: {vram_mb:>8.2f} MB")
    else:
        linhas.append("Nenhum processo CUDA Compute reportado pelo driver NVML neste instante.")
    return "\n".join(linhas) + "\n\n"


def executar_com_monitor_gpu(
    func,
    *args,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int,
    data_execucao: str,
    papel: str = "Cliente",
    client_id: int | str | None = None,
    etapa: str = "Treino",
    **kwargs,
):
    """
    Mede GPU (VRAM isolada via torch.cuda + telemetria da placa via NVML) para Cliente ou Servidor.
    Fallback seguro para 0.0 quando torch.cuda.is_available() for False.
    """
    eh_servidor = papel.lower() == "servidor"
    identificador = f"Servidor ({etapa})" if eh_servidor else f"Cliente {client_id}"
    pid_atual = os.getpid()
    cuda_ativo = torch.cuda.is_available()

    pasta_gpu = _dir_gpu(data_execucao, algoritmo, distribuicao, execucao, papel=papel)
    pref = _prefixo(algoritmo, distribuicao, execucao)

    snap_antes = _ler_snapshot_nvml(0)

    if cuda_ativo:
        torch.cuda.synchronize()
        vram_inicial_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        torch.cuda.reset_peak_memory_stats()
    else:
        vram_inicial_mb = 0.0

    resultado = func(*args, **kwargs)

    if cuda_ativo:
        torch.cuda.synchronize()
        vram_final_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        vram_pico_alocada_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        vram_pico_reservada_mb = torch.cuda.max_memory_reserved() / (1024 * 1024)
    else:
        vram_final_mb = 0.0
        vram_pico_alocada_mb = 0.0
        vram_pico_reservada_mb = 0.0

    snap_depois = _ler_snapshot_nvml(0)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    bloco_proc = _formatar_bloco_processos_gpu(
        algoritmo, distribuicao, execucao, round_num, identificador, f"ANTES ({etapa})", snap_antes
    ) + _formatar_bloco_processos_gpu(
        algoritmo, distribuicao, execucao, round_num, identificador, f"DEPOIS ({etapa})", snap_depois
    )

    modo_str = "CUDA" if cuda_ativo else "CPU (CUDA inativo)"
    linha_usage = (
        f"[{ts}] Round {round_num:>2} | {identificador} (PID {pid_atual}) | Modo: {modo_str} | "
        f"VRAM Alocada (Ini/Fim/Pico): {vram_inicial_mb:.2f} / {vram_final_mb:.2f} / {vram_pico_alocada_mb:.2f} MB | "
        f"VRAM Pico Reservada: {vram_pico_reservada_mb:.2f} MB | "
        f"Placa VRAM: {snap_depois['vram_placa_usada_mb']:.2f} MB | "
        f"Uso GPU: {snap_depois['gpu_utilizacao_pct']:.1f}% | Temp: {snap_depois['temperatura_c']:.0f}°C\n"
    )

    if eh_servidor:
        with open(pasta_gpu / f"{pref}_processos_gpu_servidor.txt", "a", encoding="utf-8") as f:
            f.write(bloco_proc)
        with open(pasta_gpu / f"{pref}_gpu_usage_servidor.txt", "a", encoding="utf-8") as f:
            f.write(linha_usage)

        metricas_gpu = {
            "servidor_gpu_vram_pico_alocada_mb": round(float(vram_pico_alocada_mb), 2),
            "servidor_gpu_vram_pico_reservada_mb": round(float(vram_pico_reservada_mb), 2),
            "servidor_gpu_placa_usada_mb": round(float(snap_depois["vram_placa_usada_mb"]), 2),
            "servidor_gpu_utilizacao_pct": round(float(snap_depois["gpu_utilizacao_pct"]), 2),
        }
    else:
        tmp_dir = pasta_gpu / ".tmp_gpu"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        cid_str = f"{int(client_id):04d}" if str(client_id).isdigit() else str(client_id)
        (tmp_dir / f"proc_r{int(round_num):04d}_c{cid_str}.txt").write_text(
            bloco_proc, encoding="utf-8"
        )
        (tmp_dir / f"usage_r{int(round_num):04d}_c{cid_str}.txt").write_text(
            linha_usage, encoding="utf-8"
        )

        metricas_gpu = {
            "gpu_vram_pico_alocada_mb": round(float(vram_pico_alocada_mb), 2),
            "gpu_vram_pico_reservada_mb": round(float(vram_pico_reservada_mb), 2),
            "gpu_placa_usada_mb": round(float(snap_depois["vram_placa_usada_mb"]), 2),
            "gpu_utilizacao_pct": round(float(snap_depois["gpu_utilizacao_pct"]), 2),
        }

    return resultado, metricas_gpu


def _drenar_gpu(tmp_dir: Path, destino: Path, padrao: str, cabecalho: str | None = None) -> None:
    arquivos = sorted(tmp_dir.glob(padrao))
    if arquivos:
        with open(destino, "a", encoding="utf-8") as f_out:
            if cabecalho:
                f_out.write(cabecalho)
            for arq in arquivos:
                f_out.write(arq.read_text(encoding="utf-8"))
                arq.unlink(missing_ok=True)


def consolidar_logs_gpu_rodada(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int | None = None,
) -> None:
    """Consolida os logs de GPU dos clientes em ordem Cliente 0..9 dentro de Rodagem_<N>."""
    pasta_gpu = _dir_gpu(data_execucao, algoritmo, distribuicao, execucao, papel="Cliente")
    tmp_dir = pasta_gpu / ".tmp_gpu"
    if not tmp_dir.exists():
        return

    pref = _prefixo(algoritmo, distribuicao, execucao)
    sufixo = f"r{int(round_num):04d}_c*.txt" if round_num is not None else "r*.txt"

    _drenar_gpu(tmp_dir, pasta_gpu / f"{pref}_processos_gpu.txt", f"proc_{sufixo}")
    _drenar_gpu(
        tmp_dir,
        pasta_gpu / f"{pref}_gpu_usage.txt",
        f"usage_{sufixo}",
        cabecalho=f"\n--- Round {round_num} ---\n" if round_num is not None else None,
    )

    try:
        if tmp_dir.exists() and not any(tmp_dir.iterdir()):
            tmp_dir.rmdir()
    except OSError:
        pass


def salvar_media_gpu_rodada_servidor(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    round_num: int,
    vram_pico_lista: list[float],
    vram_reservada_lista: list[float],
    gpu_util_lista: list[float],
) -> tuple[float, float, float]:
    """Salva a média aritmética de GPU dos clientes nesta rodada."""
    m_aloc = sum(vram_pico_lista) / len(vram_pico_lista)
    m_res = sum(vram_reservada_lista) / len(vram_reservada_lista) if vram_reservada_lista else 0.0
    m_util = sum(gpu_util_lista) / len(gpu_util_lista) if gpu_util_lista else 0.0

    pasta_gpu = _dir_gpu(data_execucao, algoritmo, distribuicao, execucao, papel="Cliente")
    pref = _prefixo(algoritmo, distribuicao, execucao)
    destino = pasta_gpu / f"{pref}_media_gpu_clientes.txt"

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(destino, "a", encoding="utf-8") as f_out:
        f_out.write(
            f"[{ts}] Round {round_num:>2} | Clientes: {len(vram_pico_lista):>2} | "
            f"Média VRAM Pico Alocada: {m_aloc:>7.2f} MB | "
            f"Média VRAM Pico Reservada: {m_res:>7.2f} MB | "
            f"Média Uso GPU: {m_util:>5.1f}%\n"
        )
    return m_aloc, m_res, m_util


def salvar_resumo_final_gpu_servidor(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    medias_vram_pico: list[float],
    medias_vram_res: list[float],
    medias_gpu_util: list[float],
) -> None:
    """Grava a linha de MÉDIA GERAL de GPU dos clientes em Rodagem_<N>."""
    if not medias_vram_pico:
        return
    pasta_gpu = _dir_gpu(data_execucao, algoritmo, distribuicao, execucao, papel="Cliente")
    pref = _prefixo(algoritmo, distribuicao, execucao)
    destino = pasta_gpu / f"{pref}_media_gpu_clientes.txt"

    with open(destino, "a", encoding="utf-8") as f_out:
        f_out.write("-" * 110 + "\n")
        f_out.write(
            f"MÉDIA GERAL ({len(medias_vram_pico)} rodadas) | "
            f"VRAM Pico Alocada: {sum(medias_vram_pico)/len(medias_vram_pico):.2f} MB | "
            f"VRAM Pico Reservada: {sum(medias_vram_res)/len(medias_vram_res):.2f} MB | "
            f"Uso GPU: {sum(medias_gpu_util)/len(medias_gpu_util):.1f}%\n"
        )


def salvar_resumo_final_gpu_prop_servidor(
    data_execucao: str,
    algoritmo: str,
    distribuicao: str,
    execucao: int,
    metricas_servidor_por_rodada: dict[int, dict],
) -> None:
    """Grava o resumo consolidado de GPU do próprio Servidor em Hardware\Servidor\GPU\."""
    picos = [
        m["servidor_gpu_vram_pico_alocada_mb"]
        for m in metricas_servidor_por_rodada.values()
        if "servidor_gpu_vram_pico_alocada_mb" in m
    ]
    if not picos:
        return

    res = [
        m.get("servidor_gpu_vram_pico_reservada_mb", 0.0)
        for m in metricas_servidor_por_rodada.values()
        if "servidor_gpu_vram_pico_alocada_mb" in m
    ]
    utils = [
        m.get("servidor_gpu_utilizacao_pct", 0.0)
        for m in metricas_servidor_por_rodada.values()
        if "servidor_gpu_vram_pico_alocada_mb" in m
    ]

    pasta_gpu = _dir_gpu(data_execucao, algoritmo, distribuicao, execucao, papel="Servidor")
    pref = _prefixo(algoritmo, distribuicao, execucao)
    destino = pasta_gpu / f"{pref}_resumo_gpu_servidor.txt"

    linhas = [
        f"Resumo GPU do Servidor ({algoritmo} | {distribuicao} | Rodagem {execucao})",
        "=" * 105,
    ]
    for r in sorted(metricas_servidor_por_rodada.keys()):
        m = metricas_servidor_por_rodada[r]
        if "servidor_gpu_vram_pico_alocada_mb" not in m:
            continue
        linhas.append(
            f"Round {r:>2} | VRAM Pico Alocada: {m['servidor_gpu_vram_pico_alocada_mb']:>7.2f} MB | "
            f"VRAM Pico Reservada: {m.get('servidor_gpu_vram_pico_reservada_mb', 0.0):>7.2f} MB | "
            f"Uso GPU: {m.get('servidor_gpu_utilizacao_pct', 0.0):>5.1f}%"
        )
    linhas.append("-" * 105)
    linhas.append(
        f"MÉDIA GERAL ({len(picos)} medições) | "
        f"VRAM Pico Alocada: {sum(picos)/len(picos):.2f} MB | "
        f"VRAM Pico Reservada: {sum(res)/len(res):.2f} MB | "
        f"Uso GPU: {sum(utils)/len(utils):.1f}%\n"
    )
    destino.write_text("\n".join(linhas), encoding="utf-8")
