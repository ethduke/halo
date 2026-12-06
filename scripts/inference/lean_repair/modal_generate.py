"""Modal jobs for the Lean proof-repair base rate: a smoke test of the Halo image and batched chat generation,
from Halo's vLLM server images or, for a model no engine serves, `model.generate` in the Halo image (one GPU each),
or from a hosted OpenAI-compatible API whose key is the Modal secret a model's `api_secret` names.
Run from a machine with the Modal client signed in.

    modal run scripts/inference/lean_repair/modal_generate.py::smoke
    modal run scripts/inference/lean_repair/modal_generate.py::generate --requests r.jsonl --output g.jsonl \
        --config scripts/inference/lean_repair/base_rate.yaml --model-key gpt-oss-20b
"""

import http.client
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
import yaml

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VLLM_INKLING2_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.1.dev25249-1.3.0"
CHAT_TEMPLATE = "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
# Modal imports this file inside the container as /root/modal_generate.py, where the checkout does not exist.
REPO_ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/")
VOLUME_ROOT = "/mnt/halo"
PORT = 8000
API_KEY_VARIABLE = "INFERENCE_API_KEY"  # the key a hosted API's Modal secret holds
API_ATTEMPTS = 5
API_PASSES = 6
ANSWER_MARKER = "<|content_text|>"  # Inkling 2 opens its answer with it, after the thinking message
THINKING_END = "<|end_message|><|message_model|>"  # closes the thinking message and opens the next one
_SPECIAL_TOKEN = re.compile(r"<\|[a-z_]+\|>")

app = modal.App("halo-lean-repair-base-rate")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
cache_env = {"HF_HOME": f"{VOLUME_ROOT}/hf", "TMPDIR": "/tmp"}

halo_image = modal.Image.from_registry(HALO_IMAGE).entrypoint([]).env(cache_env)


def _server_image(tag: str) -> modal.Image:
    # The server images' interpreter lacks the packages Modal's runtime imports, so the function runs on a Python
    # Modal adds beside it, with the client's packages installed there, and reaches vLLM through its CLI and HTTP API.
    return (
        modal.Image.from_registry(tag, add_python="3.12")
        .entrypoint([])
        .pip_install(f"modal=={modal.__version__}", "pyyaml")
        .env(cache_env)
        .add_local_file(REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja", CHAT_TEMPLATE)
    )


vllm_image = _server_image(VLLM_IMAGE)
vllm_inkling2_image = _server_image(VLLM_INKLING2_IMAGE)
api_image = modal.Image.debian_slim(python_version="3.12").pip_install("pyyaml")


with halo_image.imports():
    import torch
    import transformers

    from halo.checkpoint.tools.adapter_merge import apply_adapter
    from halo.model_loading.parallel.frozen_models import load_frozen_auxiliary_model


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


def _complete(index: int, request: dict, config: dict, base_url: str, api_key: str = "") -> dict:
    body = {
        "model": config["model"],
        "messages": request["messages"],
        "max_tokens": config["max_tokens"],
        "temperature": config["temperature"],
        "top_p": config["top_p"],
        "seed": config["seed"] + index,
        **config["request"],
    }
    headers = {"Content-Type": "application/json", "User-Agent": "lean-repair-base-rate"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    call = urllib.request.Request(f"{base_url}/chat/completions", data=json.dumps(body).encode(), headers=headers)
    for attempt in range(API_ATTEMPTS):
        try:
            raw = urllib.request.urlopen(call, timeout=3600).read()
            reply = json.loads(raw)
            if "choices" in reply:
                break
            error = f"no choices in the reply: {raw[:2000].decode(errors='replace')}"
        except urllib.error.HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:2000]}"
            if exc.code != 429 and exc.code < 500:
                return {"id": request["id"], "error": error}
        # A router can cut a long reply short: IncompleteRead is an HTTPException, not an OSError.
        except (urllib.error.URLError, OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        time.sleep(15 * (attempt + 1))
    else:
        return {"id": request["id"], "error": error}
    choice = reply["choices"][0]
    message = choice["message"]
    return {
        "id": request["id"],
        "content": message.get("content"),
        "reasoning": message.get("reasoning") or message.get("reasoning_content"),
        "finish_reason": choice["finish_reason"],
        "prompt_tokens": reply["usage"]["prompt_tokens"],
        "completion_tokens": reply["usage"]["completion_tokens"],
        "seed": body["seed"],
    }


def _complete_all(requests: list[dict], config: dict, base_url: str, api_key: str = "") -> list[dict]:
    with ThreadPoolExecutor(max_workers=config["concurrency"]) as pool:
        return list(pool.map(lambda pair: _complete(*pair, config, base_url, api_key), enumerate(requests)))


def _serve_and_complete(requests: list[dict], config: dict) -> dict:
    """Serve `config["model"]` with vLLM and answer every request once."""
    started = time.monotonic()
    with open("/tmp/vllm.log", "w") as log:
        server = subprocess.Popen(
            [
                "vllm", "serve", config["model"],
                "--port", str(PORT),
                "--dtype", "auto",
                "--enable-prefix-caching",
                "--max-model-len", str(config["max_model_len"]),
                "--seed", str(config["seed"]),
                *config["serve_args"],
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )  # fmt: skip
        try:
            _wait_for_server(server, timeout=1800)
            ready = time.monotonic()
            rows = _complete_all(requests, config, f"http://localhost:{PORT}/v1")
            info = urllib.request.urlopen(f"http://localhost:{PORT}/server_info", timeout=30).read().decode()
        except Exception:
            log.flush()
            print(Path("/tmp/vllm.log").read_text()[-12000:])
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


# No retries: a server that cannot start must fail once, not hold a GPU in a loop.
@app.function(image=vllm_image, gpu="H100", volumes={VOLUME_ROOT: volume}, timeout=2 * 3600, retries=0)
def generate_vllm(requests: list[dict], config: dict) -> dict:
    return _serve_and_complete(requests, config)


@app.function(image=vllm_inkling2_image, gpu="B200", volumes={VOLUME_ROOT: volume}, timeout=2 * 3600, retries=0)
def generate_vllm_inkling2(requests: list[dict], config: dict) -> dict:
    return _serve_and_complete(requests, config)


def _prefilled_prompts(tokenizer, batch: list[dict], template_args: dict) -> list[str]:
    """Each request's prompt followed by the first `thinking_tokens` tokens of its `thinking`, closed there, and
    the answer marker, so the model writes the answer next."""
    prompts = tokenizer.apply_chat_template(
        [r["messages"] for r in batch], add_generation_prompt=True, tokenize=False, **template_args
    )
    return [
        prompt
        + tokenizer.decode(tokenizer(r["thinking"], add_special_tokens=False)["input_ids"][: r["thinking_tokens"]])
        + THINKING_END
        + ANSWER_MARKER
        for prompt, r in zip(prompts, batch, strict=True)
    ]


@app.function(image=halo_image, gpu="B200", volumes={VOLUME_ROOT: volume}, timeout=3 * 3600, retries=0)
def generate_transformers(requests: list[dict], config: dict) -> dict:
    """Answer requests with `model.generate` in the Halo image, for a model no engine serves: left-padded batches,
    one seed per batch, and no new batch once `generate_budget_seconds` have passed, so fewer rows may come back.
    `config["chat_template_args"]` reaches the chat template (Inkling 2's `reasoning_effort`).
    `config["adapter"]`, a saved PEFT adapter directory on the volume, is loaded onto the model, and the load raises
    unless every saved tensor lands. `content` is the text after the last answer marker and `reasoning` everything
    before it. A request that carries `thinking` and `thinking_tokens` has that much of the thinking prefilled and
    closed, and its whole completion is the answer."""
    started = time.monotonic()
    tokenizer = transformers.AutoTokenizer.from_pretrained(config["model"])
    model = load_frozen_auxiliary_model(
        config["model"], dtype=torch.bfloat16, trust_remote_code=False, reset_sinks=False, download_tag=None
    )
    adapter = config.get("adapter")
    if adapter:
        model = apply_adapter(adapter, model, adapter_processor=None, base_processor=None, log=print)
    model.to("cuda").eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = model.generation_config.pad_token_id
    ready = time.monotonic()
    # Finished batches are kept on the volume, so a container Modal takes back resumes after its last one.
    partial = Path(VOLUME_ROOT) / "partial" / config["partial_name"] if config.get("partial_name") else None
    rows = [json.loads(line) for line in partial.read_text().splitlines()] if partial and partial.exists() else []
    for first in range(len(rows), len(requests), config["batch_size"]):
        if time.monotonic() - ready > config["generate_budget_seconds"]:
            break
        batch = requests[first : first + config["batch_size"]]
        template_args = config.get("chat_template_args", {})
        prefilled = "thinking" in batch[0]
        if prefilled:
            inputs = tokenizer(
                _prefilled_prompts(tokenizer, batch, template_args),
                add_special_tokens=False,
                padding=True,
                return_tensors="pt",
            ).to("cuda")
        else:
            inputs = tokenizer.apply_chat_template(
                [r["messages"] for r in batch],
                add_generation_prompt=True,
                **template_args,
                padding=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
        torch.manual_seed(config["seed"] + first)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=config["max_tokens"],
                do_sample=True,
                temperature=config["temperature"],
                top_p=config["top_p"],
            )
        for request, prompt_mask, row in zip(
            batch, inputs["attention_mask"], output[:, inputs["input_ids"].shape[-1] :], strict=True
        ):
            new_tokens = row[row != tokenizer.pad_token_id]
            text = tokenizer.decode(new_tokens, skip_special_tokens=False)
            thinking, marker, answer = ("", ANSWER_MARKER, text) if prefilled else text.rpartition(ANSWER_MARKER)
            rows.append(
                {
                    "id": request["id"],
                    "content": _SPECIAL_TOKEN.sub("", answer).strip() if marker else "",
                    "reasoning": thinking if marker else text,
                    "finish_reason": "stop" if new_tokens.numel() < config["max_tokens"] else "length",
                    "prompt_tokens": int(prompt_mask.sum()),
                    "completion_tokens": new_tokens.numel(),
                    "seed": config["seed"] + first,
                }
            )
        if partial:
            partial.parent.mkdir(parents=True, exist_ok=True)
            partial.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            volume.commit()
        reasoned = sum(bool(_SPECIAL_TOKEN.sub("", r["reasoning"]).strip()) for r in rows)
        print(
            f"{len(rows)}/{len(requests)} rows, {reasoned} with reasoning, {time.monotonic() - ready:.0f} s",
            flush=True,
        )
    return {
        "rows": rows,
        "load_seconds": round(ready - started, 1),
        "generate_seconds": round(time.monotonic() - ready, 1),
        "gpu": _shell("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader"),
        "server_info": f"transformers {transformers.__version__}, model.generate, batch size {config['batch_size']}"
        + (f", adapter {adapter}" if adapter else ""),
    }


@app.function(image=api_image, timeout=3 * 3600, retries=0)
def generate_api(requests: list[dict], config: dict) -> dict:
    """Answer every request once from the hosted API at `config["base_url"]`; a request the API refused is sent
    again with its own seed in up to API_PASSES later passes, and one still refused then raises."""
    started = time.monotonic()
    api_key = os.environ[API_KEY_VARIABLE]
    rows = _complete_all(requests, config, config["base_url"], api_key)
    for _ in range(API_PASSES):
        refused = [i for i, row in enumerate(rows) if "error" in row]
        if not refused:
            break
        print(f"{len(refused)} requests refused, first: {rows[refused[0]]['error'][:300]}", flush=True)
        time.sleep(60)
        with ThreadPoolExecutor(max_workers=config["concurrency"]) as pool:
            again = pool.map(lambda i: _complete(i, requests[i], config, config["base_url"], api_key), refused)
            for i, row in zip(refused, again, strict=True):
                rows[i] = row
    else:
        if any("error" in row for row in rows):
            raise RuntimeError(f"the API still refuses requests after {API_PASSES} more passes")
    return {
        "rows": rows,
        "load_seconds": 0.0,
        "generate_seconds": round(time.monotonic() - started, 1),
        "gpu": "none",
        "server_info": f"hosted API {config['base_url']}",
    }


SERVERS = {"vllm": generate_vllm, "vllm_inkling2": generate_vllm_inkling2, "transformers": generate_transformers}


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
def generate(
    requests: str,
    output: str,
    config: str,
    model_key: str,
    ledger: str = "",
    limit: int = 0,
    adapter: str = "",
    max_tokens: int = 0,
    batch_size: int = 0,
) -> None:
    settings = yaml.safe_load(Path(config).read_text())
    settings.update(settings.pop("models")[model_key])
    if adapter:
        settings["adapter"] = adapter
    if max_tokens:
        settings["max_tokens"] = max_tokens
    if batch_size:
        settings["batch_size"] = batch_size
    settings["partial_name"] = f"{model_key}.{Path(requests).parent.name}.{Path(output).name}"
    rows = [json.loads(line) for line in Path(requests).read_text().splitlines() if line.strip()]
    start = time.monotonic()
    rows = rows[:limit] if limit else rows
    if settings["server"] == "api":
        result = generate_api.with_options(secrets=[modal.Secret.from_name(settings["api_secret"])]).remote(
            rows, settings
        )
    else:
        result = SERVERS[settings["server"]].remote(rows, settings)
    wall = time.monotonic() - start
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result.pop("rows")))
    print(json.dumps({**result, "wall_seconds": round(wall, 1)}, indent=1))
    if ledger and settings["server"] != "api":
        _record_gpu_seconds(Path(ledger), f"generate:{model_key}:{Path(output).name}", wall)
