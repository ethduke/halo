"""How much memory a Lean REPL holds, and the guard that stops one before the host runs out.

A footprint is a process's private memory wherever it sits: in RAM, compressed or swapped. ``ps`` RSS is not: it drops
the pages macOS compresses under pressure, and it counts the Mathlib ``.olean`` files every REPL maps and shares.
"""

import ctypes
import errno
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

if sys.platform != "darwin" and not sys.platform.startswith("linux"):
    raise RuntimeError(f"the Lean checker reads process memory on macOS and Linux only, not {sys.platform}")

_MACOS = sys.platform == "darwin"
_LIBC = ctypes.CDLL(None, use_errno=True) if _MACOS else None
_PROC = Path("/proc")
# A cgroup v2 container's memory limit, which sysconf does not report: it reads the host's RAM.
_CGROUP_MEMORY_MAX = Path("/sys/fs/cgroup/memory.max")
_RUSAGE_INFO_V0 = 0
# kern.memorystatus_vm_pressure_level reads 1 (normal), 2 (warn) or 4 (critical).
_MACOS_PRESSURE_WARN = 2
# Linux reports no pressure level: under this share of MemTotal available counts as pressure.
_LINUX_AVAILABLE_FLOOR = 0.1


class _RusageInfoV0(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class Reading:
    footprint_mb: float
    stop: str | None = None  # memory_limit | memory_pressure: the REPL must stop now
    detail: str = ""


def _kb_fields(text: str) -> dict[str, int]:
    """The ``Name: <n> kB`` lines of a ``/proc`` status or meminfo file."""
    fields = {}
    for line in text.splitlines():
        name, _, value = line.partition(":")
        parts = value.split()
        if len(parts) == 2 and parts[1] == "kB":
            fields[name] = int(parts[0])
    return fields


def get_footprint_mb(pid: int) -> float:
    """The footprint of ``pid`` in MB, 0 once it exited: macOS ``phys_footprint``; Linux anonymous RSS plus swap, or
    all of RSS where the kernel does not split it (gVisor).

    Raises ``OSError`` when the process exists but cannot be read, so a cap never goes blind.
    """
    if _MACOS:
        info = _RusageInfoV0()
        if _LIBC.proc_pid_rusage(pid, _RUSAGE_INFO_V0, ctypes.byref(info)) != 0:
            code = ctypes.get_errno()
            if code == errno.ESRCH:
                return 0.0
            raise OSError(code, f"proc_pid_rusage({pid}) failed: {os.strerror(code)}")
        return info.ri_phys_footprint / 2**20
    try:
        fields = _kb_fields((_PROC / str(pid) / "status").read_text())
    except (FileNotFoundError, ProcessLookupError):
        return 0.0
    rss = fields.get("RssAnon", fields.get("VmRSS"))
    if rss is None:  # an exited process not yet reaped keeps a status file with no memory lines
        return 0.0
    return (rss + fields.get("VmSwap", 0)) / 1024


def is_host_under_memory_pressure() -> bool:
    """True while macOS reports memory pressure (warn or critical), or Linux has under a tenth of its RAM available."""
    if _MACOS:
        level = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(level))
        name = b"kern.memorystatus_vm_pressure_level"
        if _LIBC.sysctlbyname(name, ctypes.byref(level), ctypes.byref(size), None, 0) != 0:
            code = ctypes.get_errno()
            raise OSError(code, f"sysctl {name.decode()} failed: {os.strerror(code)}")
        return level.value >= _MACOS_PRESSURE_WARN
    fields = _kb_fields((_PROC / "meminfo").read_text())
    return fields["MemAvailable"] < _LINUX_AVAILABLE_FLOOR * fields["MemTotal"]


def resolve_usable_memory_mb() -> float:
    """The RAM this process may use, in MB: the host's, or a cgroup v2 container's limit when that is lower. A cgroup
    nested inside the container's own (a Slurm job, a systemd scope) is not read."""
    host = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**20
    if _MACOS or not _CGROUP_MEMORY_MAX.is_file():
        return host
    limit = _CGROUP_MEMORY_MAX.read_text().strip()
    return host if limit == "max" else min(host, int(limit) / 2**20)


def reject_over_budget(workers: int, limit_mb: float, budget_mb: float) -> None:
    """Refuse ``workers`` REPLs whose caps add up past ``budget_mb``, the most the run may hold at once."""
    if workers * limit_mb <= budget_mb:
        return
    fits = int(budget_mb // limit_mb)
    remedy = f"run --workers {fits} or fewer" if fits else f"lower --memory_limit_mb to {budget_mb:.0f} or less"
    raise SystemExit(
        f"{workers} workers capped at {limit_mb:.0f} MB each may hold {workers * limit_mb:.0f} MB, over the "
        f"{budget_mb:.0f} MB memory budget: {remedy}, or raise --memory_budget_mb on a host with the RAM to spare"
    )


class MemoryGuard:
    """Shared by a run's REPLs: one stops when it passes its own cap or, while the host is under memory pressure,
    when it is the largest of them."""

    def __init__(self, limit_mb: float):
        self.limit_mb = limit_mb
        self._lock = threading.Lock()
        self._footprints: dict[int, float] = {}

    def poll(self, pid: int) -> Reading:
        """Read the footprint of the REPL ``pid`` and say whether it must stop."""
        footprint = get_footprint_mb(pid)
        with self._lock:
            self._footprints[pid] = footprint
            largest = max(self._footprints, key=self._footprints.__getitem__)
        if footprint > self.limit_mb:
            detail = f"footprint {footprint:.0f} MB over the {self.limit_mb:.0f} MB cap"
            return Reading(footprint, "memory_limit", detail)
        if pid == largest and is_host_under_memory_pressure():
            detail = f"host memory pressure; the run's largest REPL at {footprint:.0f} MB"
            return Reading(footprint, "memory_pressure", detail)
        return Reading(footprint)

    def forget(self, pid: int) -> None:
        """Drop a REPL that exited, so it no longer counts as the largest."""
        with self._lock:
            self._footprints.pop(pid, None)
