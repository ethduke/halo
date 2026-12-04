"""APRIL rows rechecked on Modal CPU containers: `check_april.py check` sharded over the mutant job's image.

The selected rows (`check_april.py select`) go to the `lean-repair` Volume; each shard appends its verdicts to its own
file there, committed every minute, so a stopped shard resumes from the fixed proofs it finished.

    OMA=<open-math-agents checkout> modal run scripts/before_training/lean_repair/modal_april.py \
        --job april --selected april_selected.jsonl --shards 10 [--only 0] [--download out_dir]
"""

import subprocess
import threading
import time
from pathlib import Path

import modal
import modal_mutants

app = modal.App("halo-lean-repair-april")
image = modal_mutants.image.add_local_python_source("modal_mutants")
volume = modal_mutants.volume


@app.function(
    image=image,
    cpu=modal_mutants.CPU,
    memory=modal_mutants.MEMORY_MB,
    timeout=24 * 3600,
    volumes={modal_mutants.VOLUME: volume},
)
def run_shard(job: str, shard: int, shards: int) -> str:
    """Run one shard to the end; returns the tail of its log."""
    volume.reload()
    job_dir = Path(modal_mutants.VOLUME) / job
    log = job_dir / f"shard{shard}.log"
    done = threading.Event()
    threading.Thread(target=modal_mutants.commit_until, args=(done,), daemon=True).start()
    started = time.monotonic()
    with log.open("a") as out:
        proc = subprocess.run(
            [
                "python", "check_april.py", "check", "--selected", str(job_dir / "selected.jsonl"),
                "--fc", modal_mutants.FC, "--oma", modal_mutants.OMA,
                "--repl", f"{modal_mutants.REPL}/.lake/build/bin/repl", "--shard", f"{shard}/{shards}",
                "--out", str(job_dir / f"shard{shard}.jsonl"), "--workers", str(modal_mutants.WORKERS),
                "--memory-limit-mb", str(modal_mutants.REPL_LIMIT_MB),
            ],
            cwd=modal_mutants.CODE, stdout=out, stderr=subprocess.STDOUT, check=False,
        )  # fmt: skip
        out.write(f"EXIT {proc.returncode} after {time.monotonic() - started:.0f} s\n")
    done.set()
    volume.commit()
    return log.read_text()[-3000:]


@app.local_entrypoint()
def main(job: str, selected: str, shards: int, only: int = -1, download: str = "", timeout_s: int = 24 * 3600) -> None:
    """`timeout_s` caps every shard's run time."""
    with volume.batch_upload(force=True) as batch:
        batch.put_file(selected, f"/{job}/selected.jsonl")
    indices = [only] if only >= 0 else list(range(shards))
    calls = [run_shard.with_options(timeout=timeout_s).spawn(job, i, shards) for i in indices]
    for i, call in zip(indices, calls, strict=True):
        try:
            print(f"shard {i}:\n{call.get()}")
        except Exception as error:  # a timed-out or killed shard still leaves its rows on the Volume
            print(f"shard {i} ended with {type(error).__name__}: {error}")
    if download:
        Path(download).mkdir(parents=True, exist_ok=True)
        for i in indices:
            for suffix in ("jsonl", "log"):
                if any(e.path.endswith(f"shard{i}.{suffix}") for e in volume.listdir(f"/{job}")):
                    Path(download, f"{job}.shard{i}.{suffix}").write_bytes(
                        b"".join(volume.read_file(f"/{job}/shard{i}.{suffix}"))
                    )
