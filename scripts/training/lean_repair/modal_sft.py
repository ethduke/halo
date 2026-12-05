"""Modal job that runs one of Halo's training scripts (SFT unless a settings file names `script`) on one GPU, on a
shipped recipe with the keys of the settings file laid over it, or on the settings' keys alone when it names no
recipe. The job runs the Halo release inside the image, not this checkout. Run from a machine with the Modal client
signed in.

    modal run scripts/training/lean_repair/modal_sft.py --settings scripts/training/lean_repair/sft_smoke.yaml
"""

import json
import shutil
import subprocess
import time
from pathlib import Path

import modal
import yaml

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOLUME_ROOT = "/mnt/halo"
SFT_SCRIPT = "scripts/training/sft.py"
LOG_TAIL_CHARACTERS = 6000
OVERLAY_ROOT = "/overlay"
# Halo 1.3.0 trains only the last segment of a turn the chat template writes in two (reasoning, then answer); these
# two files of the checkout train the whole turn, and a settings file's `overlay: true` lays them over the image's.
OVERLAY_FILES = ("halo/data/completion_spans.py", "halo/data/chat_render.py")

app = modal.App("halo-lean-repair-sft")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "TMPDIR": "/tmp",
            "HALO_DATA_ROOT": VOLUME_ROOT,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)
if modal.is_local():  # the container holds this file alone, with no checkout around it
    for overlay_file in OVERLAY_FILES:
        image = image.add_local_file(
            Path(__file__).resolve().parents[3] / overlay_file, f"{OVERLAY_ROOT}/{overlay_file}"
        )


# No retries: a run that cannot start must fail once, not hold a GPU in a loop.
@app.function(image=image, gpu="B200", cpu=16, volumes={VOLUME_ROOT: volume}, timeout=4 * 3600, retries=0)
def train(run: str, script: str, recipe: str | None, overrides: dict, overlay: bool) -> dict:
    """Run `script` on `recipe` (a path inside the image's /workspace, or None for `overrides` alone) with `overrides`
    laid over its keys; the checkpoint and the log go to the volume under <script name>/<run>. `overlay` first
    replaces OVERLAY_FILES in the Halo the image imports."""
    out = Path(VOLUME_ROOT) / Path(script).stem / run
    out.mkdir(parents=True, exist_ok=True)
    if overlay:
        # -P keeps the working directory off sys.path, so this is the package the training script imports.
        package = subprocess.run(
            ["python", "-P", "-c", "import halo; print(halo.__path__[0])"], capture_output=True, text=True, check=True
        ).stdout.strip()
        for overlay_file in OVERLAY_FILES:
            target = Path(package).parent / overlay_file
            shutil.copyfile(Path(OVERLAY_ROOT) / overlay_file, target)
            print(f"overlaid {target}", flush=True)
    config = yaml.safe_load((Path("/workspace") / recipe).read_text()) if recipe else {}
    config.update(overrides, output_dir=str(out / "checkpoints"), report_to="none")
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    memory_log = (out / "gpu_memory.csv").open("w")
    sampler = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-l", "5"], stdout=memory_log
    )
    started = time.monotonic()
    try:
        with (out / "train.log").open("w") as log:
            training = subprocess.Popen(
                ["python", script, str(out / "config.yaml")],
                cwd="/workspace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for line in training.stdout:
                print(line, end="", flush=True)
                log.write(line)
            returncode = training.wait()
    finally:
        sampler.terminate()
        memory_log.close()
        volume.commit()
    samples = [int(v) for v in (out / "gpu_memory.csv").read_text().split()]
    return {
        "returncode": returncode,
        "train_seconds": round(time.monotonic() - started, 1),
        "peak_gpu_memory_mib": max(samples, default=0),
        "checkpoint_files": sorted(str(p.relative_to(out)) for p in (out / "checkpoints").rglob("*") if p.is_file()),
        "log_tail": (out / "train.log").read_text()[-LOG_TAIL_CHARACTERS:],
    }


@app.local_entrypoint()
def main(settings: str, run: str = "") -> None:
    chosen = yaml.safe_load(Path(settings).read_text())
    start = time.monotonic()
    result = train.remote(
        run or Path(settings).stem,
        chosen.get("script", SFT_SCRIPT),
        chosen.get("recipe"),
        chosen["overrides"],
        chosen.get("overlay", False),
    )
    print(result.pop("log_tail"))
    print(json.dumps({**result, "wall_seconds": round(time.monotonic() - start, 1)}, indent=1))
    if result["returncode"] != 0:
        raise SystemExit(result["returncode"])
