import functools
import os
from pathlib import Path
import psutil
from memory_profiler import memory_usage, profile

BASE_LOG_DIR = Path(r"D:\IC\Flower2025\quickstart-tensorflow\quickstart-pytorch\logs_estudo_ram")
PROFILE_DIR = BASE_LOG_DIR / "profile_linha_a_linha"
PROFILE_DIR.mkdir(parents=True, exist_ok=True)

_ROTULO_ATUAL = "desconhecido"


def definir_rotulo_profile(distribuicao: str, papel: str) -> None:
    """Define o prefixo dos arquivos de profile (ex: 'iid_client0' ou 'iid_servidor')."""
    global _ROTULO_ATUAL
    _ROTULO_ATUAL = f"{distribuicao}_{papel}"


def profile_to_file(tag: str, precision: int = 2):
    """Decorador que só cria o arquivo quando a função roda, já com rótulo + PID."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for arg in list(args) + list(kwargs.values()):
                if hasattr(arg, "node_config") and hasattr(arg, "run_config"):
                    dist = arg.run_config.get("distribuicao", "dist")
                    cid = arg.node_config.get("partition-id", "x")
                    definir_rotulo_profile(dist, f"client{cid}")
                    break

            log_path = PROFILE_DIR / f"{_ROTULO_ATUAL}_{tag}_pid{os.getpid()}.txt"
            with open(log_path, "a", encoding="utf-8") as stream:
                wrapped = profile(func, stream=stream, precision=precision)
                return wrapped(*args, **kwargs)

        return wrapper

    return decorator


def obter_ram_total_python_mb() -> float:
    """Método legado: soma o RSS de TODOS os processos Python ativos na máquina (MiB)."""
    total_ram_bytes = 0
    for proc in psutil.process_iter(["pid", "name", "memory_info"]):
        try:
            nome = (proc.info["name"] or "").lower()
            if "python" in nome and proc.info["memory_info"] is not None:
                total_ram_bytes += proc.info["memory_info"].rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return total_ram_bytes / (1024 * 1024)


def obter_ram_processo_atual_mb() -> tuple[float, float]:
    """psutil isolado por PID: retorna (RSS, USS) apenas deste processo (MiB)."""
    proc = psutil.Process(os.getpid())
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    try:
        uss_mb = proc.memory_full_info().uss / (1024 * 1024)
    except (psutil.AccessDenied, AttributeError):
        uss_mb = rss_mb
    return rss_mb, uss_mb


def executar_com_monitor_ram(func, *args, interval: float = 0.05, **kwargs):
    """Executa func medindo memory_profiler (pico), psutil (PID) e método legado (global)."""
    memprof_peak_mb, resultado = memory_usage(
        (func, args, kwargs),
        interval=interval,
        max_usage=True,
        retval=True,
    )

    rss_mb, uss_mb = obter_ram_processo_atual_mb()
    total_python_mb = obter_ram_total_python_mb()

    metricas = {
        "ram_legado_total_python_mb": round(float(total_python_mb), 2),
        "ram_psutil_pid_rss_mb": round(float(rss_mb), 2),
        "ram_psutil_pid_uss_mb": round(float(uss_mb), 2),
        "ram_memprof_peak_mb": round(float(memprof_peak_mb), 2),
    }
    return resultado, metricas