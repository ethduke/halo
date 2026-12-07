"""Runs one of Halo's training scripts on one GPU (SFT unless the settings file names `script`) on a shipped recipe with
the keys of a settings file laid over it, or on its keys alone when it names no recipe, from the root of the Halo
checkout inside the Halo image, and writes the wall time and the peak GPU memory to result.json beside the
checkpoint. Environment variables in the settings file are expanded, so a dataset path can name a job's input directory.

    python run_sft.py --settings sft_smoke.yaml --output <run directory>
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

SFT_SCRIPT = "scripts/training/sft.py"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--settings", type=Path, required=True, help="YAML with `overrides`, optional `recipe`, `script`"
    )
    parser.add_argument("--output", type=Path, required=True, help="directory for the config, checkpoint and result")
    args = parser.parse_args()

    chosen = yaml.safe_load(os.path.expandvars(args.settings.read_text()))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path(chosen["recipe"]).read_text()) if chosen.get("recipe") else {}
    config.update(chosen["overrides"], output_dir=str(out / "checkpoints"), report_to="none")
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    started = time.monotonic()
    with (out / "gpu_memory.csv").open("w") as memory_log:
        sampler = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-l", "5"], stdout=memory_log
        )
        try:
            returncode = subprocess.run(
                [sys.executable, chosen.get("script", SFT_SCRIPT), str(out / "config.yaml")], check=False
            ).returncode
        finally:
            sampler.terminate()
            sampler.wait()
    samples = [int(v) for v in (out / "gpu_memory.csv").read_text().split()]
    result = {
        "returncode": returncode,
        "train_seconds": round(time.monotonic() - started, 1),
        "peak_gpu_memory_mib": max(samples, default=0),
        "gpu": subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip(),
        "checkpoint_files": sorted(str(p.relative_to(out)) for p in (out / "checkpoints").rglob("*") if p.is_file()),
    }
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
