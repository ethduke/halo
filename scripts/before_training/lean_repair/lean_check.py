"""Compile open-math-agents proofs on the pinned formal-conjectures checkout and read the first error and goal state.

The workspace is a formal-conjectures checkout at open-math-agents' `upstreamCommit` with its Mathlib cache, into
which the merged statements and reductions are staged as the `OMAStatements` / `OMAReductions` libraries, the way
open-math-agents' `tools/check.sh` does. Checks go through one long-lived Lean REPL per worker: a file's imports are
loaded once as an environment, and the file's body (import lines blanked, so positions match the file) runs in it
with `allTactics`, which pairs an error with the goal state of the tactic it sits in. A REPL holds one import header:
the first import maps Mathlib's `.olean` files shared, every further header copies them into private memory (6-8 GB
for `import Mathlib`), so a new header starts a new process. A watcher kills a REPL whose private memory passes its
cap: macOS `phys_footprint` (`ps` RSS leaves out compressed pages), Linux anonymous RSS plus swap (mapped `.olean`
files are shared and not counted), or all of RSS where the kernel does not split it (gVisor).
"""

import ctypes
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
LIBRARIES = (("statements", "OMAStatements", "S_"), ("reductions", "OMAReductions", "R_"))
IMPORT_LINE = re.compile(r"^import\s+(\S+)\s*$")
BUILT_PREFIXES = ("OMAStatements.", "OMAReductions.", "FormalConjectures")
MEMORY_POLL_SECONDS = 1.0
_MACOS = sys.platform == "darwin"
_LIBC = ctypes.CDLL(None, use_errno=True)
_CGROUP_MEMORY_MAX = Path("/sys/fs/cgroup/memory.max")


class _RusageInfoV0(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        *(
            (name, ctypes.c_uint64)
            for name in (
                "ri_user_time",
                "ri_system_time",
                "ri_pkg_idle_wkups",
                "ri_interrupt_wkups",
                "ri_pageins",
                "ri_wired_size",
                "ri_resident_size",
                "ri_phys_footprint",
                "ri_proc_start_abstime",
                "ri_proc_exit_abstime",
            )
        ),
    ]


def get_footprint_mb(pid: int) -> float:
    """Private memory of `pid` in MB, in RAM, compressed or swapped; 0 once it exited."""
    if _MACOS:
        info = _RusageInfoV0()
        if _LIBC.proc_pid_rusage(pid, 0, ctypes.byref(info)) != 0:
            return 0.0
        return info.ri_phys_footprint / 2**20
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return 0.0
    fields = {
        k: int(v.split()[0])
        for k, _, v in (line.partition(":") for line in status.splitlines())
        if v.strip().endswith("kB")
    }
    # gVisor (Modal's sandbox) does not split RSS, so all of it counts there, mapped `.olean` files included
    rss = fields.get("RssAnon", fields.get("VmRSS", 0))
    return (rss + fields.get("VmSwap", 0)) / 1024


def resolve_memory_mb() -> float:
    """The RAM this process may use, in MB: the host's, or a cgroup v2 limit (a container's) when that is lower."""
    host = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**20
    if _MACOS or not _CGROUP_MEMORY_MAX.is_file():
        return host
    limit = _CGROUP_MEMORY_MAX.read_text().strip()
    return host if limit == "max" else min(host, int(limit) / 2**20)


def reject_over_budget(workers: int, limit_mb: float, fraction: float = 0.5) -> None:
    """Refuse REPL caps that add up past `fraction` of the RAM this process may use (half by default)."""
    budget = resolve_memory_mb() * fraction
    if workers * limit_mb > budget:
        raise SystemExit(
            f"{workers} REPLs capped at {limit_mb:.0f} MB may hold {workers * limit_mb:.0f} MB, over the "
            f"{budget:.0f} MB budget: lower --workers or --memory-limit-mb"
        )


def module_suffix(problem_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "_", problem_id)


def split_header(source: str) -> tuple[tuple[str, ...], str]:
    """The file's imports, and its text with every import line blanked so line numbers are unchanged."""
    imports, lines = [], source.splitlines()
    for i, line in enumerate(lines):
        match = IMPORT_LINE.match(line)
        if match:
            imports.append(match.group(1))
            lines[i] = ""
    return tuple(imports), "\n".join(lines)


@dataclass
class CheckResult:
    """Messages and tactic goal states of one compile, plus the axiom verdict when a theorem name was given."""

    messages: list[dict]
    tactics: list[dict]
    seconds: float
    timed_out: bool = False
    fault: str = ""
    axioms: set[str] | None = None
    errors: list[dict] = field(init=False)

    def __post_init__(self):
        self.errors = sorted(
            (m for m in self.messages if m.get("severity") == "error"),
            key=lambda m: (m["pos"]["line"], m["pos"]["column"]),
        )

    @property
    def compiles(self) -> bool:
        return not self.timed_out and not self.fault and not self.errors

    @property
    def accepted(self) -> bool:
        """Compiles, and its axioms stay within propext / Classical.choice / Quot.sound (so no `sorry`)."""
        return self.compiles and self.axioms is not None and self.axioms <= ALLOWED_AXIOMS


class LeanWorkspace:
    def __init__(self, fc_dir: Path, oma_dir: Path, repl_bin: Path, memory_limit_mb: float = 6000):
        self.fc_dir = fc_dir
        self.oma_dir = oma_dir
        self.repl_bin = repl_bin
        self.memory_limit_mb = memory_limit_mb
        self._built: dict[str, str] = {}
        self._lock = threading.Lock()
        self._lean_path: str | None = None

    def get_lean_path(self) -> str:
        """The workspace's `LEAN_PATH`, read once from `lake env`, so a REPL runs as its own process."""
        if self._lean_path is None:
            self._lean_path = subprocess.run(
                ["lake", "env", "printenv", "LEAN_PATH"], cwd=self.fc_dir, capture_output=True, text=True, check=True
            ).stdout.strip()
        return self._lean_path

    def stage(self) -> None:
        """Copy open-math-agents' statements and reductions into the checkout as Lean libraries (idempotent)."""
        lakefile = self.fc_dir / "lakefile.toml"
        text = lakefile.read_text()
        for src_dir, lib, prefix in LIBRARIES:
            dest = self.fc_dir / lib
            dest.mkdir(exist_ok=True)
            for src in (self.oma_dir / src_dir).glob("*.lean"):
                target = dest / f"{prefix}{module_suffix(src.stem)}.lean"
                content = src.read_bytes()
                if not target.exists() or target.read_bytes() != content:
                    target.write_bytes(content)
            if f'name = "{lib}"' not in text:
                text += f'\n[[lean_lib]]\nname = "{lib}"\nglobs = ["{lib}.+"]\n'
        lakefile.write_text(text)

    def prebuild(self, modules: set[str], timeout: int = 6 * 3600) -> int:
        """Build `modules` (those `build` would build) in one parallel `lake build`; returns how many it marked built.

        A failed batch marks nothing, so `build` then retries each module alone and records its own log.
        """
        wanted = sorted(m for m in modules if m.startswith(BUILT_PREFIXES) and m not in self._built)
        if not wanted:
            return 0
        proc = subprocess.run(
            ["lake", "build", *wanted], cwd=self.fc_dir, capture_output=True, text=True, timeout=timeout
        )
        if proc.returncode != 0:
            return 0
        with self._lock:
            self._built.update(dict.fromkeys(wanted, ""))
        return len(wanted)

    def build(self, imports: tuple[str, ...], timeout: int = 1800) -> str:
        """Build the OMA / formal-conjectures modules among `imports`; "" on success, else the build log's tail."""
        for module in imports:
            if not module.startswith(BUILT_PREFIXES):
                continue
            with self._lock:
                if module not in self._built:
                    try:
                        proc = subprocess.run(
                            ["lake", "build", module], cwd=self.fc_dir, capture_output=True, text=True, timeout=timeout
                        )
                        self._built[module] = "" if proc.returncode == 0 else (proc.stdout + proc.stderr)[-4000:]
                    except subprocess.TimeoutExpired:
                        self._built[module] = f"lake build {module} timed out after {timeout} s"
            if self._built[module]:
                return self._built[module]
        return ""


class ReplSession:
    """One Lean REPL process holding one import header; it restarts on a new header, a timeout or its memory cap."""

    def __init__(self, workspace: LeanWorkspace):
        self.workspace = workspace
        self.peak_footprint_mb = 0.0
        self._proc: subprocess.Popen | None = None
        self._imports: tuple[str, ...] | None = None
        self._env_id: int | None = None
        self._over_cap = threading.Event()

    def close(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
            self._proc = None
        self._imports, self._env_id = None, None

    def _start(self) -> None:
        self.close()
        self._over_cap = threading.Event()
        self._proc = subprocess.Popen(
            [str(self.workspace.repl_bin)],
            cwd=self.workspace.fc_dir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env={**os.environ, "LEAN_PATH": self.workspace.get_lean_path(), "LEAN_NUM_THREADS": "1"},
        )
        self._replies: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, args=(self._proc, self._replies), daemon=True).start()
        threading.Thread(target=self._watch, args=(self._proc, self._over_cap), daemon=True).start()

    def _watch(self, proc: subprocess.Popen, over_cap: threading.Event) -> None:
        while proc.poll() is None:
            footprint = get_footprint_mb(proc.pid)
            self.peak_footprint_mb = max(self.peak_footprint_mb, footprint)
            if footprint > self.workspace.memory_limit_mb:
                print(f"memory cap: REPL {proc.pid} at {footprint:.0f} MB killed", file=sys.stderr, flush=True)
                over_cap.set()
                proc.kill()
                return
            time.sleep(MEMORY_POLL_SECONDS)

    @staticmethod
    def _read(proc: subprocess.Popen, replies: queue.Queue) -> None:
        block: list[str] = []
        for line in proc.stdout:
            if line.strip():
                block.append(line)
            elif block:
                replies.put("".join(block))
                block = []
        replies.put(None)

    def _send(self, command: dict, timeout: float) -> dict | None:
        """The REPL's reply, or None when it timed out or died (the process is then discarded)."""
        if self._proc is None:
            self._start()
        self._proc.stdin.write(json.dumps(command) + "\n\n")
        self._proc.stdin.flush()
        try:
            reply = self._replies.get(timeout=timeout)
        except queue.Empty:
            reply = None
        if reply is None:
            self.close()
            return None
        return json.loads(reply)

    def _env(self, imports: tuple[str, ...], timeout: float) -> int | str:
        if self._proc is None or imports != self._imports:
            self._start()
            reply = self._send({"cmd": "\n".join(f"import {m}" for m in imports)}, timeout)
            if reply is None:
                return "memory_limit" if self._over_cap.is_set() else "import timed out"
            errors = [m["data"] for m in reply.get("messages", []) if m.get("severity") == "error"]
            if "env" not in reply or errors:
                self.close()
                return "; ".join(errors) or reply.get("message", "import failed")
            self._imports, self._env_id = imports, reply["env"]
        return self._env_id

    def check(self, source: str, theorem: str | None = None, timeout: float = 300) -> CheckResult:
        """Compile `source`; with `theorem`, also read its axioms through an appended `#print axioms`."""
        imports, body = split_header(source)
        fault = self.workspace.build(imports)
        if fault:
            return CheckResult([], [], 0.0, fault=fault)
        start = time.monotonic()
        env = self._env(imports, timeout=max(timeout, 600))
        if isinstance(env, str):
            return CheckResult([], [], time.monotonic() - start, fault=env)
        start = time.monotonic()
        text = body if theorem is None else f"{body.rstrip()}\n\n#print axioms {theorem}\n"
        reply = self._send({"cmd": text, "env": env, "allTactics": True}, timeout)
        seconds = time.monotonic() - start
        if reply is None:
            if self._over_cap.is_set():
                return CheckResult([], [], seconds, fault="memory_limit")
            return CheckResult([], [], seconds, timed_out=True)
        if "messages" not in reply and "message" in reply:
            return CheckResult([], [], seconds, fault=reply["message"])
        messages = reply.get("messages", [])
        axioms = None
        if theorem is not None:
            axiom_line = len(body.rstrip().splitlines()) + 2
            report = [m for m in messages if m["pos"]["line"] == axiom_line and m.get("severity") == "info"]
            messages = [m for m in messages if m["pos"]["line"] != axiom_line]
            axioms = _parse_axioms(report[0]["data"]) if report else None
        return CheckResult(messages, reply.get("tactics", []), seconds, axioms=axioms)


def _parse_axioms(report: str) -> set[str] | None:
    if "does not depend on any axioms" in report:
        return set()
    match = re.search(r"depends on axioms: \[(.*?)\]", report, re.S)
    return {a.strip() for a in match.group(1).split(",") if a.strip()} if match else None


def _contains(tactic: dict, line: int, col: int) -> bool:
    start, end = tactic["pos"], tactic.get("endPos") or tactic["pos"]
    return (start["line"], start["column"]) <= (line, col) <= (end["line"], end["column"])


def _span(tactic: dict) -> tuple[int, int]:
    start, end = tactic["pos"], tactic.get("endPos") or tactic["pos"]
    return (end["line"] - start["line"], end["column"] - start["column"])


def error_record(source: str, result: CheckResult) -> dict:
    """APRIL-style fields of the first error: `error`, `line`, `col`, `line_at_error`, `state_at_error`.

    `line` is 1-based and `col` 0-based, as Lean reports them. The state is the goal list before the innermost
    tactic whose range holds the error; with none (a term-mode proof), an `unsolved goals` error's own goals.
    """
    first = result.errors[0]
    line, col = first["pos"]["line"], first["pos"]["column"]
    lines = source.splitlines()
    enclosing = [t for t in result.tactics if _contains(t, line, col)]
    state = min(enclosing, key=_span)["goals"] if enclosing else ""
    if not state and first["data"].startswith("unsolved goals"):
        state = first["data"].split("\n", 1)[1] if "\n" in first["data"] else ""
    return {
        "error": first["data"],
        "line": line,
        "col": col,
        "line_at_error": lines[line - 1] if 0 < line <= len(lines) else "",
        "state_at_error": state,
    }
