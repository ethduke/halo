"""One Lean REPL process: commands over JSON lines, a wall-clock timeout per command, and the run's memory guard
polled while a command runs.

A process imports one header and reuses its environment for every command under it; a different header restarts
the process. A command that times out or that the guard stops kills the process; the next command starts a fresh one.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from scripts.environments.lean.memory_guard import MemoryGuard
from scripts.environments.lean.toolchains import Install

_MEMORY_POLL_SECONDS = 0.1


@dataclass
class ReplResult:
    status: str  # ok | timeout | memory_limit | memory_pressure | crash
    response: dict | None
    seconds: float
    peak_footprint_mb: float
    detail: str = ""


def lean_environment(install: Install) -> dict[str, str]:
    """The process environment ``lake env`` gives inside the project (``LEAN_PATH`` over every package's build)."""
    base = {
        **os.environ,
        "ELAN_HOME": install.elan_home,
        "PATH": f"{install.toolchain_bin}{os.pathsep}{os.environ['PATH']}",
    }
    dump = "import json, os; print(json.dumps(dict(os.environ)))"
    result = subprocess.run(
        [str(Path(install.toolchain_bin) / "lake"), "env", sys.executable, "-I", "-c", dump],
        cwd=install.project_dir,
        env=base,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"`lake env` failed in {install.project_dir}: {result.stderr.strip()[-2000:]}")
    return json.loads(result.stdout.strip().splitlines()[-1])


class ReplSession:
    def __init__(self, install: Install, env: dict[str, str], guard: MemoryGuard, header_timeout: float):
        self._install = install
        self._env = env
        self._guard = guard
        self._header_timeout = header_timeout
        self._process: subprocess.Popen | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._header: str | None = None
        self._header_env = 0
        self.commands_run = 0
        self.peak_footprint_mb = 0.0
        self.restarts = 0

    def run_in_header(self, header: str, cmd: str, timeout: float) -> ReplResult:
        """Run ``cmd`` in the environment ``header`` imports, in a fresh process unless this one imported it.

        Only a process's first import maps the module files it shares with every other REPL; a second one copies each
        module it loads into the process's own memory, several GB for Mathlib.
        """
        if header != self._header:
            self.close()
            result = self.run(header, None, self._header_timeout)
            if result.status != "ok" or "env" not in (result.response or {}):
                result.detail = f"header failed: {result.detail or json.dumps(result.response)[:2000]}"
                return result
            errors = [m for m in result.response.get("messages", []) if m.get("severity") == "error"]
            if errors:
                return ReplResult(
                    "header_error", result.response, result.seconds, result.peak_footprint_mb, errors[0]["data"]
                )
            self._header, self._header_env = header, result.response["env"]
        return self.run(cmd, self._header_env, timeout)

    def run(self, cmd: str, env: int | None, timeout: float) -> ReplResult:
        """Send one command and wait for its answer. Returns ``crash`` when the REPL exits or answers with no JSON."""
        self._ensure_started()
        request: dict = {"cmd": cmd}
        if env is not None:
            request["env"] = env
        start = time.monotonic()
        peak = 0.0
        try:
            self._process.stdin.write(json.dumps(request) + "\n\n")
            self._process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            self.close()
            return ReplResult("crash", None, 0.0, 0.0, f"REPL stdin closed: {exc}")
        buffer: list[str] = []
        next_poll = start
        while True:
            now = time.monotonic()
            if now - start > timeout:
                self.close()
                return ReplResult("timeout", None, now - start, peak, f"no answer within {timeout:g}s")
            if now >= next_poll:
                reading = self._guard.poll(self._process.pid)
                peak = max(peak, reading.footprint_mb)
                self.peak_footprint_mb = max(self.peak_footprint_mb, peak)
                next_poll = now + _MEMORY_POLL_SECONDS
                if reading.stop:
                    self.close()
                    return ReplResult(reading.stop, None, now - start, peak, reading.detail)
            try:
                line = self._lines.get(timeout=_MEMORY_POLL_SECONDS)
            except queue.Empty:
                continue
            if line is None:
                self.close()
                return ReplResult("crash", None, time.monotonic() - start, peak, "REPL exited")
            if line.strip() or not buffer:
                if line.strip():
                    buffer.append(line)
                continue
            break
        self.commands_run += 1
        seconds = time.monotonic() - start
        try:
            response = json.loads("".join(buffer))
        except json.JSONDecodeError:
            self.close()
            return ReplResult("crash", None, seconds, peak, "unparseable REPL output: " + "".join(buffer)[:2000])
        if "message" in response and "env" not in response:
            # The REPL's own refusal (an unknown env, a malformed request), not a Lean message.
            return ReplResult("crash", response, seconds, peak, response["message"])
        return ReplResult("ok", response, seconds, peak)

    def close(self) -> None:
        if self._process is not None:
            self._guard.forget(self._process.pid)
            self._process.kill()
            self._process.wait()
            self._process = None
            self._header = None
            self.restarts += 1
            self.commands_run = 0

    def _ensure_started(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        self.close()
        self._lines = queue.Queue()
        self._process = subprocess.Popen(
            [self._install.repl_binary],
            cwd=self._install.project_dir,
            env=self._env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        threading.Thread(target=self._pump, args=(self._process, self._lines), daemon=True).start()

    @staticmethod
    def _pump(process: subprocess.Popen, lines: "queue.Queue[str | None]") -> None:
        for line in process.stdout:
            lines.put(line)
        lines.put(None)
