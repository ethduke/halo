"""Compile open-math-agents proofs on the pinned formal-conjectures checkout and read the first error and goal state.

The workspace is a formal-conjectures checkout at open-math-agents' `upstreamCommit` with its Mathlib cache, into
which the merged statements and reductions are staged as the `OMAStatements` / `OMAReductions` libraries, the way
open-math-agents' `tools/check.sh` does. Checks go through one long-lived Lean REPL per worker: a file's imports are
loaded once as an environment, and the file's body (import lines blanked, so positions match the file) runs in it
with `allTactics`, which pairs an error with the goal state of the tactic it sits in.
"""

import json
import os
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
LIBRARIES = (("statements", "OMAStatements", "S_"), ("reductions", "OMAReductions", "R_"))
IMPORT_LINE = re.compile(r"^import\s+(\S+)\s*$")
BUILT_PREFIXES = ("OMAStatements.", "OMAReductions.", "FormalConjectures")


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
    def __init__(self, fc_dir: Path, oma_dir: Path, repl_bin: Path):
        self.fc_dir = fc_dir
        self.oma_dir = oma_dir
        self.repl_bin = repl_bin
        self._built: dict[str, str] = {}
        self._lock = threading.Lock()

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
    """One Lean REPL process; environments for import sets are cached and the process restarts on a timeout."""

    def __init__(self, workspace: LeanWorkspace, max_envs: int = 12):
        self.workspace = workspace
        self.max_envs = max_envs
        self._proc: subprocess.Popen | None = None
        self._envs: dict[tuple[str, ...], int] = {}

    def close(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
            self._proc = None
        self._envs = {}

    def _start(self) -> None:
        self.close()
        self._proc = subprocess.Popen(
            ["lake", "env", str(self.workspace.repl_bin)],
            cwd=self.workspace.fc_dir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env={**os.environ, "LEAN_NUM_THREADS": "1"},
        )
        self._replies: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, args=(self._proc, self._replies), daemon=True).start()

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
        if imports not in self._envs:
            if self._proc is None or len(self._envs) >= self.max_envs:
                self._start()
            reply = self._send({"cmd": "\n".join(f"import {m}" for m in imports)}, timeout)
            if reply is None:
                return "import timed out"
            errors = [m["data"] for m in reply.get("messages", []) if m.get("severity") == "error"]
            if "env" not in reply or errors:
                return "; ".join(errors) or reply.get("message", "import failed")
            self._envs[imports] = reply["env"]
        return self._envs[imports]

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
