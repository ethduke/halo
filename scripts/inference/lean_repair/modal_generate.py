"""Modal jobs for the Lean proof-repair base rate: a smoke test of the Halo image and batched chat generation
from gpt-oss on Halo's vLLM server image, one GPU each. Run from a machine with the Modal client signed in.

    modal run scripts/inference/lean_repair/modal_generate.py::smoke
    modal run scripts/inference/lean_repair/modal_generate.py::generate --requests r.jsonl --output g.jsonl \
        --config scripts/inference/lean_repair/base_rate.yaml
"""

import asyncio
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal
import yaml

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
CHAT_TEMPLATE = "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
# Modal imports this file inside the container as /root/modal_generate.py, where the checkout does not exist.
REPO_ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/")
VOLUME_ROOT = "/mnt/halo"
PORT = 8000

app = modal.App("halo-lean-repair-base-rate")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
cache_env = {"HF_HOME": f"{VOLUME_ROOT}/hf", "TMPDIR": "/tmp"}

halo_image = modal.Image.from_registry(HALO_IMAGE).entrypoint([]).env(cache_env)
vllm_image = (
    modal.Image.from_registry(
        VLLM_IMAGE,
        # The server image has python3 only, and Modal's runtime calls `python`.
        setup_dockerfile_commands=["RUN command -v python || ln -s \"$(command -v python3)\" /usr/local/bin/python"],
    )
    .entrypoint([])
    .env(cache_env)
    .add_local_file(REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja", CHAT_TEMPLATE)
)

with vllm_image.imports():
    import openai


def _shell(command: str) -> str:
    done = subprocess.run(command, shell=True, capture_output=True, text=True, check=False)
    return f"$ {command}\n{done.stdout}{done.stderr}"


@app.function(image=halo_image, gpu="B200", volumes={VOLUME_ROOT: volume}, timeout=1800)
def smoke_halo() -> str:
    """`nvidia-smi` and the Halo version inside the training image."""
    return "\n".join(
        _shell(c)
        for c in (
            "nvidia-smi",
            "cd /workspace && halo --version",
            "cd /workspace && python -c 'import torch, halo; print(torch.__version__, torch.cuda.get_device_name(0))'",
            f"df -h {VOLUME_ROOT} /tmp",
        )
    )


def _wait_for_server(server: subprocess.Popen, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited with code {server.returncode} before it was healthy")
        try:
            urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5)
            return
        except (urllib.error.URLError, OSError):
            time.sleep(5)
    raise RuntimeError(f"vllm serve was not healthy within {timeout:g} s")


async def _complete_all(requests: list[dict], config: dict) -> list[dict]:
    client = openai.AsyncOpenAI(base_url=f"http://localhost:{PORT}/v1", api_key="none", timeout=3600)
    gate = asyncio.Semaphore(config["concurrency"])

    async def complete(index: int, request: dict) -> dict:
        async with gate:
            try:
                reply = await client.chat.completions.create(
                    model=config["model"],
                    messages=request["messages"],
                    max_tokens=config["max_tokens"],
                    temperature=config["temperature"],
                    top_p=config["top_p"],
                    seed=config["seed"] + index,
                    extra_body={"reasoning_effort": config["reasoning_effort"]},
                )
            except openai.APIError as exc:
                return {"id": request["id"], "error": f"{type(exc).__name__}: {exc}"}
        choice = reply.choices[0]
        message = choice.message.model_dump()
        return {
            "id": request["id"],
            "content": message.get("content"),
            "reasoning": message.get("reasoning") or message.get("reasoning_content"),
            "finish_reason": choice.finish_reason,
            "prompt_tokens": reply.usage.prompt_tokens,
            "completion_tokens": reply.usage.completion_tokens,
            "seed": config["seed"] + index,
        }

    return await asyncio.gather(*(complete(i, r) for i, r in enumerate(requests)))


@app.function(image=vllm_image, gpu="H100", volumes={VOLUME_ROOT: volume}, timeout=3 * 3600)
def generate_remote(requests: list[dict], config: dict) -> dict:
    """Serve `config["model"]` with Halo's gpt-oss vLLM flags and answer every request once."""
    started = time.monotonic()
    log = open("/tmp/vllm.log", "w")
    server = subprocess.Popen(
        [
            "vllm", "serve", config["model"],
            "--port", str(PORT),
            "--dtype", "auto",
            "--moe-backend", "triton",
            "--enable-prefix-caching",
            "--chat-template", CHAT_TEMPLATE,
            "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser", "openai_gptoss",
            "--max-model-len", str(config["max_model_len"]),
            "--seed", str(config["seed"]),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )  # fmt: skip
    try:
        _wait_for_server(server, timeout=1800)
        ready = time.monotonic()
        rows = asyncio.run(_complete_all(requests, config))
        info = urllib.request.urlopen(f"http://localhost:{PORT}/server_info", timeout=30).read().decode()
    except Exception:
        log.flush()
        print(Path("/tmp/vllm.log").read_text()[-8000:])
        raise
    finally:
        server.terminate()
        volume.commit()
    return {
        "rows": rows,
        "load_seconds": round(ready - started, 1),
        "generate_seconds": round(time.monotonic() - ready, 1),
        "gpu": _shell("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
        "server_info": info[:4000],
    }


def _record_gpu_seconds(ledger: Path, job: str, seconds: float) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as f:
        f.write(json.dumps({"job": job, "wall_seconds": round(seconds, 1), "at": time.strftime("%FT%T%z")}) + "\n")


@app.local_entrypoint()
def smoke(ledger: str = "") -> None:
    start = time.monotonic()
    print(smoke_halo.remote())
    if ledger:
        _record_gpu_seconds(Path(ledger), "smoke_halo", time.monotonic() - start)


@app.local_entrypoint()
def generate(requests: str, output: str, config: str, ledger: str = "") -> None:
    settings = yaml.safe_load(Path(config).read_text())
    rows = [json.loads(line) for line in Path(requests).read_text().splitlines() if line.strip()]
    start = time.monotonic()
    result = generate_remote.remote(rows, settings)
    wall = time.monotonic() - start
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result.pop("rows")))
    print(json.dumps({**result, "wall_seconds": round(wall, 1)}, indent=1))
    if ledger:
        _record_gpu_seconds(Path(ledger), f"generate:{Path(output).name}", wall)
