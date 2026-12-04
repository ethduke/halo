"""Model answers graded on Modal CPU containers: the lean-checker's `check_proofs.py` run in the mutant job's image.

The image's workspace is the checker's `v4.33.1` profile (formal-conjectures at the same commit, REPL v4.33.0), so an
`install.json` pointing at it is all the checker needs. Rows whose reference imports open-math-agents or
formal-conjectures modules go to their own shards, which build those modules first in one parallel `lake build`.

    OMA=<open-math-agents checkout> LEAN_CHECKER=<lean-checker worktree> modal run \
        scripts/before_training/lean_repair/modal_check_answers.py --job round0 --rows check_input.jsonl \
        --out verdicts.jsonl [--plain-shards 1] [--project-shards 1]
"""

import io
import json
import os
import subprocess
import time
from pathlib import Path

import lean_check
import modal
import modal_mutants

CHECKER, ROOT = "/lc", "/halo-lean"
TOOLCHAIN_BIN = "/root/.elan/toolchains/leanprover--lean4---v4.33.1/bin"

checker_local = Path(os.environ["LEAN_CHECKER"]).expanduser() if modal.is_local() else Path("/")
app = modal.App("halo-lean-repair-answers")
image = modal_mutants.image.add_local_python_source("modal_mutants", "lean_check").add_local_dir(
    checker_local / "scripts/environments/lean", f"{CHECKER}/scripts/environments/lean", ignore=["__pycache__"]
)
volume = modal_mutants.volume


@app.function(
    image=image,
    cpu=modal_mutants.CPU,
    memory=modal_mutants.MEMORY_MB,
    timeout=3 * 3600,
    volumes={modal_mutants.VOLUME: volume},
)
def run_shard(job: str, shard: int) -> str:
    """Build the shard's imported modules, then grade its rows; returns the checker's summary."""
    volume.reload()
    job_dir = Path(modal_mutants.VOLUME) / job
    rows_path = job_dir / f"rows{shard}.jsonl"
    install = Path(ROOT, "v4.33.1", "install.json")
    install.parent.mkdir(parents=True, exist_ok=True)
    install.write_text(
        json.dumps(
            {
                "profile": "v4.33.1",
                "elan_home": "/root/.elan",
                "toolchain_bin": TOOLCHAIN_BIN,
                "project_dir": modal_mutants.FC,
                "repl_binary": f"{modal_mutants.REPL}/.lake/build/bin/repl",
            }
        )
    )
    workspace = lean_check.LeanWorkspace(Path(modal_mutants.FC), Path(modal_mutants.OMA), Path(modal_mutants.REPL))
    rows = [json.loads(line) for line in rows_path.open()]
    modules = {m for row in rows for m in lean_check.split_header(row["correct_proof"])[0]}
    started = time.monotonic()
    built = workspace.prebuild(modules)
    failed = sorted(m for m in modules if workspace.build((m,)))  # a failed batch falls back to one build each
    report = f"prebuilt {built} of {len(modules)} imported modules in {time.monotonic() - started:.0f} s"
    report += f", {len(failed)} failed to build: {failed[:10]}\n"
    proc = subprocess.run(
        [
            "python", "-m", "scripts.environments.lean.check_proofs", "--root", ROOT, "--profile", "v4.33.1",
            "--input", str(rows_path), "--output", str(job_dir / f"verdicts{shard}.jsonl"),
            "--candidate_field", "response", "--reference_field", "correct_proof", "--id_field", "id",
            "--workers", str(modal_mutants.WORKERS), "--memory_limit_mb", str(modal_mutants.REPL_LIMIT_MB),
        ],
        cwd=CHECKER, capture_output=True, text=True, check=False,
    )  # fmt: skip
    volume.commit()
    return report + f"EXIT {proc.returncode}\n" + proc.stderr[-4000:]


@app.local_entrypoint()
def main(job: str, rows: str, out: str, plain_shards: int = 1, project_shards: int = 1, limit: int = 0) -> None:
    """Grade `rows` on Mathlib-only and project-module shards; write every verdict to `out`.

    Project rows are sorted by header and cut into contiguous runs, so shards share few modules to build. A row's
    verdict is also written under each id in its `duplicates`, the identical answers checked once.
    """
    items = [json.loads(line) for line in Path(rows).read_text().splitlines()][: limit or None]
    built = [
        any(m.startswith(lean_check.BUILT_PREFIXES) for m in lean_check.split_header(r["correct_proof"])[0])
        for r in items
    ]
    plain = [r for r, b in zip(items, built, strict=True) if not b]
    project = sorted((r for r, b in zip(items, built, strict=True) if b), key=lambda r: r["correct_proof"][:400])
    size = max(1, -(-len(project) // project_shards))
    runs = [project[i : i + size] for i in range(0, len(project), size)]
    parts = [p for p in [*(plain[i::plain_shards] for i in range(plain_shards)), *runs] if p]
    with volume.batch_upload(force=True) as batch:
        for i, part in enumerate(parts):
            data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part).encode()
            batch.put_file(io.BytesIO(data), f"/{job}/rows{i}.jsonl")
    calls = [run_shard.spawn(job, i) for i in range(len(parts))]
    for i, call in enumerate(calls):
        try:
            print(f"shard {i} ({len(parts[i])} rows):\n{call.get()}")
        except Exception as error:
            print(f"shard {i} ended with {type(error).__name__}: {error}")
    duplicates = {r["id"]: r.get("duplicates", []) for r in items}
    written = {e.path.rsplit("/", 1)[-1] for e in volume.listdir(f"/{job}")}
    with Path(out).open("w") as f:
        for i in range(len(parts)):
            if f"verdicts{i}.jsonl" not in written:
                continue
            for line in b"".join(volume.read_file(f"/{job}/verdicts{i}.jsonl")).decode().splitlines():
                verdict = json.loads(line)
                for answer_id in [verdict["id"], *duplicates.get(verdict["id"], [])]:
                    f.write(json.dumps({**verdict, "id": answer_id}, ensure_ascii=False) + "\n")
