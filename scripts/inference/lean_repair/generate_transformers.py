"""Answers chat requests with `model.generate` on one GPU inside the Halo image, for a model no engine serves:
left-padded batches, one seed per batch, and no new batch once the model's `generate_budget_seconds` have passed, so
fewer rows may come back. `--model` names a local checkpoint (a merged adapter) in place of the Hub id of the config,
`--adapter` a saved PEFT adapter loaded onto the model, and the model's `chat_template_args` reach the chat template
(Inkling 2's `reasoning_effort`).

    python generate_transformers.py --requests r.jsonl --output g.jsonl --config base_rate.yaml --model-key inkling2-mini
"""

import argparse
import json
import re
import time
from pathlib import Path

import torch
import transformers
import yaml

from halo.checkpoint.tools.adapter_merge import apply_adapter
from halo.model_loading.parallel.frozen_models import load_frozen_auxiliary_model

ANSWER_MARKER = "<|content_text|>"  # Inkling 2 opens its answer with it, after the thinking message
_SPECIAL_TOKEN = re.compile(r"<\|[a-z_]+\|>")


def _rows_of_batch(
    batch: list[dict], inputs, output: torch.Tensor, tokenizer, max_tokens: int, seed: int
) -> list[dict]:
    """One row per request: `content` is the text after the last answer marker, `reasoning` everything before it."""
    rows = []
    completions = output[:, inputs["input_ids"].shape[-1] :]
    for request, prompt_mask, completion in zip(batch, inputs["attention_mask"], completions, strict=True):
        new_tokens = completion[completion != tokenizer.pad_token_id]
        text = tokenizer.decode(new_tokens, skip_special_tokens=False)
        thinking, marker, answer = text.rpartition(ANSWER_MARKER)
        rows.append(
            {
                "id": request["id"],
                "content": _SPECIAL_TOKEN.sub("", answer).strip() if marker else "",
                "reasoning": thinking if marker else text,
                "finish_reason": "stop" if new_tokens.numel() < max_tokens else "length",
                "prompt_tokens": int(prompt_mask.sum()),
                "completion_tokens": new_tokens.numel(),
                "seed": seed,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--requests", type=Path, required=True, help="JSONL of {id, messages}")
    parser.add_argument("--output", type=Path, required=True, help="JSONL of generations, written batch by batch")
    parser.add_argument("--config", type=Path, required=True, help="sampling settings with a `models` table")
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--model", default="", help="local checkpoint to load in place of the config's model")
    parser.add_argument("--adapter", default="", help="saved PEFT adapter directory to load onto the model")
    parser.add_argument("--limit", type=int, default=0, help="answer only the first N requests")
    parser.add_argument("--max-tokens", type=int, default=0, help="in place of the config's max_tokens")
    parser.add_argument("--batch-size", type=int, default=0, help="in place of the model's batch_size")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    config.update(config.pop("models")[args.model_key])
    config["max_tokens"] = args.max_tokens or config["max_tokens"]
    config["batch_size"] = args.batch_size or config["batch_size"]
    source = args.model or config["model"]
    requests = [json.loads(line) for line in args.requests.read_text().splitlines() if line.strip()]
    requests = requests[: args.limit] if args.limit else requests

    started = time.monotonic()
    tokenizer = transformers.AutoTokenizer.from_pretrained(source)
    model = load_frozen_auxiliary_model(
        source, dtype=torch.bfloat16, trust_remote_code=False, reset_sinks=False, download_tag=None
    )
    if args.adapter:
        # Raises unless every saved tensor lands on the model.
        model = apply_adapter(args.adapter, model, adapter_processor=None, base_processor=None, log=print)
    model.to("cuda").eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = model.generation_config.pad_token_id
    ready = time.monotonic()

    done = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as sink:
        for first in range(0, len(requests), config["batch_size"]):
            if time.monotonic() - ready > config["generate_budget_seconds"]:
                break
            batch = requests[first : first + config["batch_size"]]
            inputs = tokenizer.apply_chat_template(
                [r["messages"] for r in batch],
                add_generation_prompt=True,
                **config.get("chat_template_args", {}),
                padding=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
            seed = config["seed"] + first
            torch.manual_seed(seed)
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=config["max_tokens"],
                    do_sample=True,
                    temperature=config["temperature"],
                    top_p=config["top_p"],
                )
            for row in _rows_of_batch(batch, inputs, output, tokenizer, config["max_tokens"], seed):
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            done += len(batch)
            print(f"{done}/{len(requests)} rows, {time.monotonic() - ready:.0f} s", flush=True)

    summary = {
        "model": source,
        "adapter": args.adapter,
        "max_tokens": config["max_tokens"],
        "rows": done,
        "requests": len(requests),
        "load_seconds": round(ready - started, 1),
        "generate_seconds": round(time.monotonic() - ready, 1),
        "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() // 2**20,
        "server_info": f"transformers {transformers.__version__}, model.generate, batch size {config['batch_size']}",
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
