"""Synthetic repair rows on Modal CPU containers: `build_synthetic_repairs.py` sharded over containers.

The image holds the Lean 4.33.1 workspace once (formal-conjectures at open-math-agents' `upstreamCommit` with
Mathlib's prebuilt cache, the REPL, the snapshot's statements and reductions staged as libraries). A job's sources
(`build_synthetic_repairs.py --export-sources`) go to the `lean-repair` Volume; each shard builds the modules its
sources import in one parallel `lake build`, then appends rows to its own file on the Volume, committed every
minute, so a stopped shard resumes from the rows it wrote.

    OMA=<open-math-agents checkout> modal run scripts/before_training/lean_repair/modal_mutants.py \
        --job train --sources train_sources.jsonl --shards 8 [--only 0] [--download out_dir]
"""

import io
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

FC_REPOSITORY = "https://github.com/google-deepmind/formal-conjectures"
FC_REV = "9097e2f90e66d2f6244209cb1c07f7120d17ec53"
REPL_REPOSITORY = "https://github.com/leanprover-community/repl.git"
REPL_TAG = "v4.33.0"  # built with the 4.33.1 toolchain written over its own
TOOLCHAIN = "leanprover/lean4:v4.33.1"
ELAN_INSTALLER = "https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh"
FC, REPL, OMA, CODE, VOLUME = "/fc", "/repl", "/oma", "/code", "/vol"
NAMES = "/names/mathlib_theorem_names.txt"
RENAMES = "/names/rename_map.json"
CPU = 8
MEMORY_MB = 65536
WORKERS = 3
REPL_LIMIT_MB = 10000  # WORKERS x this stays under half of MEMORY_MB, the checker's own rule
COMMIT_SECONDS = 60

here = Path(__file__).parent
# Modal imports this file inside the container too, where the local checkout does not exist.
oma_local = Path(os.environ["OMA"]).expanduser() if modal.is_local() else Path("/")
names_local = Path(os.environ.get("NAMES", "~/lean-repair/mutants/mathlib_theorem_names.txt")).expanduser()
renames_local = Path(os.environ.get("RENAMES", "~/lean-repair/mathlib-hist/rename_map.json")).expanduser()

app = modal.App("halo-lean-repair-mutants")
volume = modal.Volume.from_name("lean-repair", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "ca-certificates")
    .run_commands(f"curl -sSf {ELAN_INSTALLER} | sh -s -- -y --default-toolchain none")
    .env({"PATH": "/root/.elan/bin:/usr/local/bin:/usr/bin:/bin"})
    .run_commands(
        f"git init -q {FC} && cd {FC} && git remote add origin {FC_REPOSITORY}"
        f" && git fetch -q --depth 1 origin {FC_REV} && git checkout -q FETCH_HEAD",
        f"cd {FC} && lake exe cache get && lake build --no-build Mathlib",
        f"git clone -q --depth 1 --branch {REPL_TAG} {REPL_REPOSITORY} {REPL}"
        f" && echo {TOOLCHAIN} > {REPL}/lean-toolchain && cd {REPL} && lake build repl",
    )
    .add_local_dir(oma_local / "statements", f"{OMA}/statements", copy=True)
    .add_local_dir(oma_local / "reductions", f"{OMA}/reductions", copy=True)
    .add_local_dir(oma_local / "data", f"{OMA}/data", copy=True)
    .add_local_dir(here, CODE, copy=True, ignore=["__pycache__"])
    .run_commands(
        f'cd {CODE} && python -c "import lean_check; from pathlib import Path; '
        f"lean_check.LeanWorkspace(Path('{FC}'), Path('{OMA}'), Path('{REPL}')).stage()\""
    )
    .add_local_file(names_local, NAMES, copy=True)
    .add_local_file(renames_local, RENAMES, copy=True)
)


def commit_until(done: threading.Event) -> None:
    while not done.wait(COMMIT_SECONDS):
        volume.commit()


@app.function(image=image, cpu=CPU, memory=MEMORY_MB, timeout=24 * 3600, volumes={VOLUME: volume})
def run_shard(job: str, shard: int, shards: int, extra: list[str]) -> str:
    """Run one shard to the end; returns the tail of its log."""
    volume.reload()
    job_dir = Path(VOLUME) / job
    log = job_dir / f"shard{shard}.log"
    done = threading.Event()
    threading.Thread(target=commit_until, args=(done,), daemon=True).start()
    started = time.monotonic()
    with log.open("a") as out:
        proc = subprocess.run(
            [
                "python", "build_synthetic_repairs.py", "--split", "train",
                "--heldout", str(job_dir / "heldout_ids.jsonl"), "--oma", OMA, "--fc", FC,
                "--repl", f"{REPL}/.lake/build/bin/repl", "--names-cache", NAMES, "--renames", RENAMES,
                "--sources", str(job_dir / "sources.jsonl"), "--shard", f"{shard}/{shards}",
                "--out", str(job_dir / f"shard{shard}.jsonl"), "--prebuild",
                "--workers", str(WORKERS), "--memory-limit-mb", str(REPL_LIMIT_MB), *extra,
            ],
            cwd=CODE, stdout=out, stderr=subprocess.STDOUT, check=False,
        )  # fmt: skip
        out.write(f"EXIT {proc.returncode} after {time.monotonic() - started:.0f} s\n")
    done.set()
    volume.commit()
    return log.read_text()[-3000:]


@app.local_entrypoint()
def main(
    job: str,
    sources: str,
    shards: int,
    heldout: str = "competition/lean_repair/heldout_ids.jsonl",
    only: int = -1,
    download: str = "",
    extra: str = "",
    memory_mb: str = "",
    timeout_s: int = 24 * 3600,
) -> None:
    """`memory_mb` lists one container size per shard (comma-separated); `timeout_s` caps every shard's run time."""
    # The image's statements and reductions come from this checkout; every job records which commit they are.
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=oma_local, capture_output=True, text=True, check=True)
    with volume.batch_upload(force=True) as batch:
        batch.put_file(sources, f"/{job}/sources.jsonl")
        batch.put_file(heldout, f"/{job}/heldout_ids.jsonl")
        batch.put_file(io.BytesIO(commit.stdout.encode()), f"/{job}/oma_commit.txt")
    indices = [only] if only >= 0 else list(range(shards))
    sizes = [int(m) for m in memory_mb.split(",")] if memory_mb else [MEMORY_MB] * shards
    calls = [
        run_shard.with_options(memory=sizes[i], timeout=timeout_s).spawn(job, i, shards, extra.split())
        for i in indices
    ]
    for i, call in zip(indices, calls, strict=True):
        try:
            print(f"shard {i} ({sizes[i]} MB):\n{call.get()}")
        except Exception as error:  # a timed-out or killed shard still leaves its rows on the Volume
            print(f"shard {i} ({sizes[i]} MB) ended with {type(error).__name__}: {error}")
    if download:
        Path(download).mkdir(parents=True, exist_ok=True)
        for i in indices:
            for suffix in ("jsonl", "log"):
                if not any(e.path.endswith(f"shard{i}.{suffix}") for e in volume.listdir(f"/{job}")):
                    continue
                data = b"".join(volume.read_file(f"/{job}/shard{i}.{suffix}"))
                Path(download, f"{job}.shard{i}.{suffix}").write_bytes(data)
