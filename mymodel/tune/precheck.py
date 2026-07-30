############
### HEAD ###
############
"""Machine prechecks for local training runs: refuse to start on a busy box.

The 4090 is shared with the desktop (KWin/Xwayland hold ~2-3GB) and transient jobs
(marker OCR has held 9GB), and system RAM is the box's real pressure point — so a
training run must *prove* the machine is idle enough before allocating anything
(`salt` memory-guard incident, 2026-07-11). Parsing is pure and unit-tested; only
`snapshot()` touches the live machine.
"""

### STANDARD
from __future__ import annotations
import subprocess
from pathlib import Path

### EXTERNAL
import pydantic as pyd

############
### DATA ###
############
#: Refuse when the GPU already holds more than this (desktop ~2-3GB is fine; a 9GB
#: marker job is not).
DEFAULT_MAX_GPU_USED_MIB = 6144

#: Refuse when the GPU is busier than this — someone is actively computing on it.
DEFAULT_MAX_GPU_UTIL_PCT = 25

#: Refuse when less than this much system RAM is available for dataset/CUDA staging.
DEFAULT_MIN_RAM_AVAILABLE_GIB = 12.0

_SMI_QUERY = 'memory.used,memory.total,utilization.gpu'


class GpuSnapshot(pyd.BaseModel):
    """One GPU's occupancy at a point in time (device 0 — the training card)."""

    used_mib: int
    total_mib: int
    util_pct: int


class PrecheckError(RuntimeError):
    """The machine is not idle enough to train; the message lists every violation."""


############
### BODY ###
############
def parse_smi_csv(text: str) -> GpuSnapshot:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader` output.

    Multi-GPU boxes report one line per device; the first line (device 0) is the
    training card here.
    """
    first = text.strip().splitlines()[0]
    used, total, util = (field.strip().split()[0] for field in first.split(','))
    return GpuSnapshot(used_mib=int(used), total_mib=int(total), util_pct=int(util))


def parse_meminfo_available_gib(text: str) -> float:
    """`MemAvailable` from `/proc/meminfo` content, in GiB."""
    for line in text.splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / (1024 * 1024)
    raise ValueError('no MemAvailable line in meminfo text')


def violations(
    gpu: GpuSnapshot,
    ram_available_gib: float,
    *,
    max_gpu_used_mib: int = DEFAULT_MAX_GPU_USED_MIB,
    max_gpu_util_pct: int = DEFAULT_MAX_GPU_UTIL_PCT,
    min_ram_available_gib: float = DEFAULT_MIN_RAM_AVAILABLE_GIB,
) -> list[str]:
    """Every threshold the current machine state breaks; empty means clear to train."""
    found: list[str] = []
    if gpu.used_mib > max_gpu_used_mib:
        found.append(f'GPU memory in use: {gpu.used_mib}MiB > {max_gpu_used_mib}MiB allowed')
    if gpu.util_pct > max_gpu_util_pct:
        found.append(f'GPU utilization: {gpu.util_pct}% > {max_gpu_util_pct}% allowed')
    if ram_available_gib < min_ram_available_gib:
        found.append(
            f'RAM available: {ram_available_gib:.1f}GiB < {min_ram_available_gib:.1f}GiB required'
        )
    return found


def snapshot() -> tuple[GpuSnapshot, float]:
    """Live machine state: (device-0 GPU snapshot, available RAM in GiB)."""
    smi = subprocess.run(
        ['nvidia-smi', f'--query-gpu={_SMI_QUERY}', '--format=csv,noheader'],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    meminfo = Path('/proc/meminfo').read_text(encoding='utf-8')
    return parse_smi_csv(smi.stdout), parse_meminfo_available_gib(meminfo)


def assert_ready(
    *,
    max_gpu_used_mib: int = DEFAULT_MAX_GPU_USED_MIB,
    max_gpu_util_pct: int = DEFAULT_MAX_GPU_UTIL_PCT,
    min_ram_available_gib: float = DEFAULT_MIN_RAM_AVAILABLE_GIB,
) -> None:
    """Raise `PrecheckError` (listing every violation) unless the box is idle enough."""
    gpu, ram = snapshot()
    found = violations(
        gpu,
        ram,
        max_gpu_used_mib=max_gpu_used_mib,
        max_gpu_util_pct=max_gpu_util_pct,
        min_ram_available_gib=min_ram_available_gib,
    )
    if found:
        raise PrecheckError('machine not idle enough to train: ' + '; '.join(found))
