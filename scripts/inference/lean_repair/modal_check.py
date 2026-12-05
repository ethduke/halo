"""Modal CPU job that runs the strict Lean checker (check_proofs.py) on a JSONL file, with the toolchain, Mathlib's
prebuilt cache and the REPL built into the image. The container's memory limit bounds the Lean processes, which a
laptop's resident-size reading does not. LEAN_CHECKER_ROOT names the directory holding scripts/environments/lean.

    LEAN_CHECKER_ROOT=<checker root> modal run scripts/inference/lean_repair/modal_check.py \
        --input check_input.jsonl --output verdicts.jsonl
"""

import json
import os
import subprocess
from pathlib import Path

import modal

PROFILE = "v4.22.0-rc4"
LEAN_ROOT = "/lean"
CHECKER = "/checker"
WORKERS = 3
MEMORY_LIMIT_MB = 24000  # per REPL: one with Mathlib imported already holds about 9 GB resident on Linux
CONTAINER_MEMORY_MB = 81920  # above WORKERS x MEMORY_LIMIT_MB
COMMANDS_PER_REPL = 24  # a REPL keeps every environment it made, so a long-lived one reaches the cap on a sound proof
ELAN_INSTALLER = "https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh"

app = modal.App("halo-lean-repair-check")
# Modal imports this file inside the container, where the local checker directory does not exist.
checker_root = Path(os.environ["LEAN_CHECKER_ROOT"]).expanduser() if modal.is_local() else Path("/")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "ca-certificates")
    .run_commands(f"curl -sSf {ELAN_INSTALLER} | sh -s -- -y --default-toolchain none")
    .env({"PATH": "/root/.elan/bin:/usr/local/bin:/usr/bin:/bin"})
    .add_local_dir(checker_root / "scripts", f"{CHECKER}/scripts", copy=True)
    .run_commands(
        f"cd {CHECKER} && PYTHONPATH=. python scripts/environments/lean/setup_toolchain.py "
        f"--root {LEAN_ROOT} --profile {PROFILE}"
    )
)


@app.function(image=image, cpu=8, memory=CONTAINER_MEMORY_MB, timeout=2 * 3600, retries=0)
def check_remote(rows: list[str], candidate_field: str, id_field: str) -> dict:
    """Verdict lines for `rows` (JSONL lines), with the checker's summary."""
    Path("/tmp/input.jsonl").write_text("".join(row + "\n" for row in rows))
    done = subprocess.run(
        [
            "python", "scripts/environments/lean/check_proofs.py",
            "--root", LEAN_ROOT, "--profile", PROFILE,
            "--input", "/tmp/input.jsonl", "--output", "/tmp/verdicts.jsonl",
            "--candidate_field", candidate_field, "--id_field", id_field,
            "--workers", str(WORKERS), "--memory_limit_mb", str(MEMORY_LIMIT_MB),
            "--memory_budget_mb", str(WORKERS * MEMORY_LIMIT_MB),
            "--max_commands_per_repl", str(COMMANDS_PER_REPL),
        ],
        cwd=CHECKER,
        env={**os.environ, "PYTHONPATH": "."},
        capture_output=True,
        text=True,
        check=False,
    )  # fmt: skip
    if done.returncode != 0:
        raise RuntimeError(f"check_proofs.py exited with {done.returncode}: {done.stderr[-4000:]}")
    return {"verdicts": Path("/tmp/verdicts.jsonl").read_text().splitlines(), "summary": done.stderr[-6000:]}


@app.local_entrypoint()
def main(input: str, output: str, candidate_field: str = "response", id_field: str = "id") -> None:
    rows = [line for line in Path(input).read_text().splitlines() if line.strip()]
    result = check_remote.remote(rows, candidate_field, id_field) if rows else {"verdicts": [], "summary": "{}"}
    if len(result["verdicts"]) != len(rows):
        raise SystemExit(f"{len(rows)} rows in, {len(result['verdicts'])} verdicts out")
    for line in result["verdicts"]:
        json.loads(line)
    Path(output).write_text("".join(line + "\n" for line in result["verdicts"]))
    print(result["summary"])
