"""The Lean checker's memory guard: the footprint it reads, the caps it enforces, and the budget it refuses past."""

import json
import mmap
import os
import sys

import pytest

from scripts.environments.lean import check_proofs, memory_guard
from scripts.environments.lean.memory_guard import (
    MemoryGuard,
    get_footprint_mb,
    is_host_under_memory_pressure,
    reject_over_budget,
    resolve_usable_memory_mb,
)
from scripts.environments.lean.repl_session import ReplSession
from scripts.environments.lean.toolchains import Install

_SIZE = 256 * 2**20
_PAGE = 4096


def test_footprint_counts_written_memory_but_not_a_mapped_file(tmp_path):
    """A REPL's Mathlib files are mapped and shared, and must not count; what it writes itself must."""
    pid = os.getpid()
    path = tmp_path / "mapped.bin"
    with path.open("wb") as f:
        for _ in range(_SIZE // 2**20):
            f.write(b"\1" * 2**20)
    before = get_footprint_mb(pid)
    private = bytearray(_SIZE)
    private[::_PAGE] = b"\2" * (_SIZE // _PAGE)
    written = get_footprint_mb(pid)
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
        assert sum(mapped[i] for i in range(0, _SIZE, _PAGE)) == _SIZE // _PAGE
        mapped_in = get_footprint_mb(pid)
    assert written - before > 0.9 * _SIZE / 2**20, (before, written)
    assert mapped_in - written < 0.1 * _SIZE / 2**20, (written, mapped_in)
    del private


def test_an_exited_process_reads_zero():
    assert get_footprint_mb(2**22 + 1) == 0.0


@pytest.fixture
def linux(monkeypatch, tmp_path):
    """The Linux readers, pointed at a fake ``/proc`` and cgroup."""
    monkeypatch.setattr(memory_guard, "_MACOS", False)
    monkeypatch.setattr(memory_guard, "_PROC", tmp_path / "proc")
    monkeypatch.setattr(memory_guard, "_CGROUP_MEMORY_MAX", tmp_path / "memory.max")
    (tmp_path / "proc" / "7").mkdir(parents=True)
    return tmp_path


def test_linux_footprint_is_anonymous_rss_plus_swap(linux):
    status = linux / "proc" / "7" / "status"
    status.write_text(
        "Name:\trepl\nVmRSS:\t9000000 kB\nRssAnon:\t1048576 kB\nRssFile:\t7951424 kB\nVmSwap:\t1048576 kB\n"
    )
    assert get_footprint_mb(7) == 2048
    status.write_text("Name:\trepl\nVmRSS:\t3145728 kB\n")  # gVisor splits no RssAnon out of VmRSS
    assert get_footprint_mb(7) == 3072
    status.write_text("Name:\trepl\nState:\tZ (zombie)\n")  # exited, not yet reaped
    assert get_footprint_mb(7) == 0.0
    assert get_footprint_mb(8) == 0.0


def test_linux_pressure_reads_the_available_memory(linux):
    meminfo = linux / "proc" / "meminfo"
    meminfo.write_text("MemTotal:\t1000000 kB\nMemAvailable:\t200000 kB\n")
    assert not is_host_under_memory_pressure()
    meminfo.write_text("MemTotal:\t1000000 kB\nMemAvailable:\t50000 kB\n")
    assert is_host_under_memory_pressure()


def test_a_container_limit_bounds_the_usable_memory(linux):
    host = resolve_usable_memory_mb()
    (linux / "memory.max").write_text("max\n")
    assert resolve_usable_memory_mb() == host
    (linux / "memory.max").write_text(f"{4 * 2**30}\n")
    assert resolve_usable_memory_mb() == 4096


@pytest.fixture
def host(monkeypatch):
    """Fake footprints by pid and a fake host pressure flag for the guard to read."""
    state = {"footprints": {}, "pressure": False}
    monkeypatch.setattr(memory_guard, "get_footprint_mb", lambda pid: state["footprints"][pid])
    monkeypatch.setattr(memory_guard, "is_host_under_memory_pressure", lambda: state["pressure"])
    return state


def test_a_repl_over_its_cap_stops(host):
    guard = MemoryGuard(limit_mb=8000)
    host["footprints"] = {1: 7999.0, 2: 8001.0}
    assert guard.poll(1).stop is None
    reading = guard.poll(2)
    assert reading.stop == "memory_limit" and reading.footprint_mb == 8001.0 and "8001 MB" in reading.detail


def test_under_pressure_only_the_largest_repl_stops(host):
    guard = MemoryGuard(limit_mb=8000)
    host["footprints"] = {1: 3000.0, 2: 5000.0}
    assert guard.poll(1).stop is None and guard.poll(2).stop is None
    host["pressure"] = True
    assert guard.poll(1).stop is None
    assert guard.poll(2).stop == "memory_pressure"


def test_a_forgotten_repl_no_longer_counts_as_the_largest(host):
    guard = MemoryGuard(limit_mb=8000)
    host["footprints"] = {1: 3000.0, 2: 5000.0}
    guard.poll(1)
    guard.poll(2)
    host["pressure"] = True
    guard.forget(2)
    assert guard.poll(1).stop == "memory_pressure"


def test_the_budget_refuses_more_workers_than_fit():
    reject_over_budget(2, 8192, 16384)
    with pytest.raises(SystemExit, match="--workers 1 or fewer"):
        reject_over_budget(4, 12288, 16384)
    with pytest.raises(SystemExit, match="lower --memory_limit_mb to 4096 or less"):
        reject_over_budget(1, 8192, 4096)


def test_a_repl_that_died_between_commands_no_longer_counts_as_the_largest(monkeypatch, tmp_path):
    """A REPL that exits on its own must leave the guard, or its last footprint hides the live REPLs from the
    pressure stop."""
    script = tmp_path / "repl"
    script.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdin.readline()\nprint('{{\"env\": 0}}\\n', flush=True)\n"
    )
    script.chmod(0o755)
    seen: list[int] = []
    pressure = [False]

    def footprint(pid: int) -> float:
        if pid not in seen:
            seen.append(pid)
        return 5000.0 if pid == seen[0] else 100.0

    monkeypatch.setattr(memory_guard, "get_footprint_mb", footprint)
    monkeypatch.setattr(memory_guard, "is_host_under_memory_pressure", lambda: pressure[0])
    install = Install("fake", "", "", str(tmp_path), str(script))
    session = ReplSession(install, dict(os.environ), MemoryGuard(limit_mb=8000), header_timeout=10)
    try:
        assert session.run("first", None, 10).status == "ok"
        session._process.wait(timeout=10)  # the fake REPL exits after one answer
        pressure[0] = True
        assert session.run("second", None, 10).status == "memory_pressure"
    finally:
        session.close()


def _main_argv(tmp_path, *flags: str) -> list[str]:
    source = tmp_path / "rows.jsonl"
    source.write_text("".join(json.dumps({"id": i, "candidate": "x"}) + "\n" for i in range(2)))
    argv = ["--root", str(tmp_path), "--profile", "v4.22.0-rc4", "--input", str(source)]
    return [*argv, "--output", str(tmp_path / "out.jsonl"), *flags]


@pytest.mark.parametrize(
    "flags",
    [["--workers", "0"], ["--workers", "-1"], ["--memory_limit_mb", "0"], ["--memory_budget_mb", "0"]],
)
def test_check_proofs_refuses_sizes_below_one(tmp_path, flags):
    with pytest.raises(SystemExit) as refused:
        check_proofs.main(_main_argv(tmp_path, *flags))
    assert refused.value.code == 2


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_worker_that_dies_fails_the_run(monkeypatch, tmp_path):
    def check_row(row, session, args, cache):
        raise OSError("the memory guard could not read a REPL")

    monkeypatch.setattr(check_proofs, "load_install", lambda root, profile: None)
    monkeypatch.setattr(check_proofs, "lean_environment", lambda install: {})
    monkeypatch.setattr(check_proofs, "check_row", check_row)
    with pytest.raises(SystemExit, match="2 of 2 rows got no verdict"):
        check_proofs.main(_main_argv(tmp_path, "--workers", "1"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
