"""Build one Halo SFT row per round-0 prompt from Mini's or Inkling-2-Small's short strict pass, in the first-round
conversation the eval's repair loop sends, with the reply's reasoning inside the trained turn.

A prompt where Mini is weak (it passed at most `--weak-pass-rate` of its graded answers, or none of its reasoned
passes fits `--max-answer-tokens`) takes Small's strict pass when that fits; every other prompt takes Mini's shortest
reasoned pass that fits. Every input is read-only; the rows and a summary go to `--out`.

    python -m scripts.before_training.lean_repair.build_teacher_mix_rows --consolidated <dir> --items <items.jsonl>... \
        --generations <generations.jsonl>... --teacher-generations <file>... --teacher-verdicts <file>... \
        --tokenizer <dir or Hub id> --effort low --out <dir> --heldout-groups <file>... \
        [--heldout-items <eval items>...] [--max-answer-tokens 3000] [--weak-pass-rate 0.5] [--max-length 8192]
"""

import argparse
import collections
import json
from pathlib import Path

from transformers import AutoTokenizer

from scripts.before_training.lean_repair.build_preference_rows import graded_answers
from scripts.before_training.lean_repair.build_sft_rows import (
    LENGTH_QUANTILES,
    SELF_SOURCE,
    SPECIAL_TOKEN,
    RepairChain,
    apply_efforts,
    drop_heldout_statements,
    drop_overlong,
    eval_group,
    eval_item,
    load_group_lists,
    load_heldout_statements,
    quantile,
    reject_heldout_groups,
    token_lengths,
    validate_efforts,
)
from scripts.inference.lean_repair.repair_rounds import read_jsonl, write_jsonl

TEACHER_SOURCE = "small-r0"


def teacher_passes(generations: list[dict], verdicts: list[dict], max_tokens: int) -> dict[str, dict]:
    """Per round-0 item, Small's finished strict pass that carries reasoning and spends at most `max_tokens`."""
    passed = {v["id"] for v in verdicts if v["strict_pass"] and not v.get("cut_off")}
    fits = {}
    for generation in generations:
        reasoning = SPECIAL_TOKEN.sub("", generation.get("reasoning") or "").strip()
        if (
            generation["id"] in passed
            and generation["finish_reason"] == "stop"
            and reasoning
            and int(generation["completion_tokens"]) <= max_tokens
        ):
            fits[generation["id"].partition("#")[0]] = {
                "id": generation["id"],
                "completion_tokens": int(generation["completion_tokens"]),
                "content": SPECIAL_TOKEN.sub("", generation["content"] or "").strip(),
                "reasoning": reasoning,
            }
    return fits


def pick_reply(
    mini: list[dict], pass_rate: float, teacher: dict | None, max_tokens: int, weak_pass_rate: float
) -> tuple[str, dict | None]:
    """The source and reply a prompt trains on (reply None when its source has nothing that fits)."""
    short = [a for a in mini if a["passed"] and a["reasoning"] and a["completion_tokens"] <= max_tokens]
    if pass_rate > weak_pass_rate and short:
        return SELF_SOURCE, min(short, key=lambda a: (a["completion_tokens"], a["id"]))
    return TEACHER_SOURCE, teacher


def _chain(item: dict, source: str, reply: dict) -> RepairChain:
    return RepairChain(
        id=f"{source}/{reply['id']}",
        source=source,
        slice=item["error_type"],
        group=eval_group(item["group"]),
        item=eval_item(item),
        answer=reply["content"],
        reasoning=reply["reasoning"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--consolidated", type=Path, required=True, help="output directory of self_sampling consolidate")
    parser.add_argument("--items", type=Path, nargs="+", required=True, help="items.jsonl of every sampling run")
    parser.add_argument("--generations", type=Path, nargs="+", required=True, help="Mini's first-round answers")
    parser.add_argument("--teacher-generations", type=Path, nargs="+", required=True, help="Small's answers")
    parser.add_argument("--teacher-verdicts", type=Path, nargs="+", required=True, help="their checker verdicts")
    parser.add_argument("--tokenizer", required=True, help="Mini's tokenizer, which renders and measures the rows")
    parser.add_argument("--effort", required=True, help="reasoning-effort level every row trains at (e.g. low)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heldout-groups", type=Path, nargs="+", required=True)
    parser.add_argument("--heldout-items", type=Path, nargs="*", default=[], help="eval sets whose theorems stay out")
    parser.add_argument("--max-answer-tokens", type=int, default=3000)
    parser.add_argument("--weak-pass-rate", type=float, default=0.5, help="Mini at or below this share is weak")
    parser.add_argument("--max-length", type=int, default=8192, help="drop every row longer than this many tokens")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    efforts = {SELF_SOURCE: args.effort, TEACHER_SOURCE: args.effort}
    validate_efforts(tokenizer, efforts)
    items = {}
    for path in args.items:
        items |= {row["id"]: row for row in read_jsonl(path) if row["id"] not in items}
    generations = {g["id"]: g for path in args.generations for g in read_jsonl(path)}
    counts = {r["item_id"]: r for r in read_jsonl(args.consolidated / "item_pass_counts.jsonl")}
    mini = graded_answers(args.consolidated, generations)
    teacher = teacher_passes(
        [g for path in args.teacher_generations for g in read_jsonl(path)],
        [v for path in args.teacher_verdicts for v in read_jsonl(path)],
        args.max_answer_tokens,
    )

    chains, skipped = [], collections.Counter()
    for item_id in sorted(items):
        count = counts.get(item_id)
        pass_rate = count["passes"] / count["graded"] if count and count["graded"] else 0.0
        source, reply = pick_reply(
            mini.get(item_id, []), pass_rate, teacher.get(item_id), args.max_answer_tokens, args.weak_pass_rate
        )
        if reply is None:
            skipped["Mini weak and no short Small pass"] += 1
            continue
        chains.append(_chain(items[item_id], source, reply))
    reject_heldout_groups(chains, load_group_lists(args.heldout_groups))
    chains, dropped_heldout = drop_heldout_statements(chains, load_heldout_statements(args.heldout_items))
    rows = [chain.row() for chain in chains]
    apply_efforts(rows, efforts)
    rows, dropped_overlong = drop_overlong(rows, token_lengths(rows, tokenizer), args.max_length)
    lengths = token_lengths(rows, tokenizer)

    def quantiles(source: str) -> dict:
        values = sorted(trained for row, (_, trained) in zip(rows, lengths, strict=True) if row["source"] == source)
        return {f"p{round(q * 100)}": quantile(values, q) for q in LENGTH_QUANTILES} if values else {}

    summary = {
        "settings": {
            k: getattr(args, k) for k in ("effort", "max_answer_tokens", "weak_pass_rate", "max_length")
        }
        | {
            "consolidated": str(args.consolidated),
            "heldout_groups": [str(p) for p in args.heldout_groups],
            "heldout_items": [str(p) for p in args.heldout_items],
        },
        "prompts": len(items),
        "rows": len(rows),
        "rows_by_source": dict(sorted(collections.Counter(r["source"] for r in rows).items())),
        "rows_by_source_and_error_type": dict(
            sorted(collections.Counter(f"{r['source']}/{r['slice']}" for r in rows).items())
        ),
        "prompts_skipped": dict(skipped),
        "dropped_heldout_statements": dropped_heldout,
        "dropped_overlong": dropped_overlong,
        "trained_turn_tokens": {source: quantiles(source) for source in sorted(efforts)},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "sft_rows.jsonl", rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
