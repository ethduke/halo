"""Build Halo SFT rows in which a teacher repairs Inkling-2-Mini's failed attempt: the eval's repair conversation (the
broken proof and its error, Mini's failed answer, Lean's feedback on it) closed by the teacher's shortest strict pass,
its reasoning as the trained turn's `reasoning_content`. Reads a `self_sampling.py repair-requests` run whose
`<tag>.generations.jsonl` the strict checker graded into `<tag>.verdicts.jsonl`; every input is read-only.

    python scripts/before_training/lean_repair/build_small_repair_rows.py --run <dir> --tag sr --out <dir> \
        --heldout-groups <file>... [--heldout-items <eval.jsonl.gz>...] --tokenizer <dir or Hub id> \
        --effort low --max-length 8192 [--prefer-completion-tokens 3000]
"""

import argparse
import collections
import json
import statistics
from pathlib import Path

from transformers import AutoTokenizer

from scripts.before_training.lean_repair.build_sft_rows import (
    SPECIAL_TOKEN,
    Attempt,
    RepairChain,
    apply_efforts,
    drop_heldout_statements,
    drop_overlong,
    eval_group,
    eval_item,
    length_table,
    load_group_lists,
    load_heldout_statements,
    reject_duplicate_ids,
    reject_heldout_groups,
    token_lengths,
    validate_efforts,
)
from scripts.inference.lean_repair.repair_rounds import LEAN_FENCE, is_malformed, read_jsonl, write_jsonl

SOURCE = "small-repair"


def is_strict_pass(generation: dict, verdict: dict | None) -> bool:
    """A finished answer with a Lean block that the strict checker passed and did not mark cut off."""
    return (
        "error" not in generation
        and not is_malformed(generation)
        and verdict is not None
        and bool(verdict["strict_pass"])
        and not verdict.get("cut_off")
    )


def teacher_passes(items: list[dict], generations: list[dict], verdicts: list[dict]) -> dict[str, list[dict]]:
    """Each item's strictly passing teacher answers that carry reasoning, shortest first (completion tokens, then id)."""
    by_id = {verdict["id"]: verdict for verdict in verdicts}
    known = {item["id"] for item in items}
    passes = collections.defaultdict(list)
    for generation in generations:
        item_id = generation["id"].partition("#")[0]
        if item_id not in known:
            raise ValueError(f"answer {generation['id']} names no item of the run")
        reasoning = SPECIAL_TOKEN.sub("", generation.get("reasoning") or "").strip()
        if reasoning and is_strict_pass(generation, by_id.get(generation["id"])):
            passes[item_id].append(generation)
    for answers in passes.values():
        answers.sort(key=lambda generation: (generation["completion_tokens"], generation["id"]))
    return passes


def repair_chain(item: dict, generation: dict) -> RepairChain:
    """The repair conversation: the item, Mini's failed attempt with the feedback it got, the teacher's answer."""
    return RepairChain(
        id=f"{SOURCE}/{generation['id']}",
        source=SOURCE,
        slice=item["error_type"],
        group=eval_group(item["group"]),
        item=eval_item(item),
        answer=SPECIAL_TOKEN.sub("", generation["content"]).strip(),
        attempts=(Attempt(item["attempt_content"], item["attempt_verdict"]),),
        reasoning=SPECIAL_TOKEN.sub("", generation["reasoning"]).strip(),
    )


def labels(item: dict, generation: dict, answers_sent: int, teacher_pass_count: int) -> dict:
    return {
        "source": SOURCE,
        "teacher": "thinkingmachines/Inkling-2-Small",
        "rounds": 2,
        "error_type": item["error_type"],
        "attempt_id": item["attempt_id"],
        "attempt_kind": item["attempt_kind"],
        "mini_item_passes": item["item_passes"],
        "mini_item_graded": item["item_graded"],
        "mini_pass_rate": round(item["item_passes"] / item["item_graded"], 3),
        "mini_round2_passed": item["mini_round2_passed"],
        "teacher_passes": teacher_pass_count,
        "teacher_answers": answers_sent,
        "completion_tokens": generation["completion_tokens"],
        "prompt_tokens": generation["prompt_tokens"],
    }


def label_lengths(rows: list[dict], row_lengths: list[tuple[int, int]], tokenizer) -> None:
    """Adds each row's rendered and trained token counts and its final reply's reasoning, answer and proof tokens."""

    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    for row, (total, target) in zip(rows, row_lengths, strict=True):
        final = row["messages"][-1]
        blocks = LEAN_FENCE.findall(final["content"])
        row["labels"].update(
            row_tokens=total,
            trained_tokens=target,
            reasoning_tokens=count(final.get("reasoning_content", "")),
            answer_tokens=count(final["content"]),
            proof_tokens=count(blocks[-1]) if blocks else 0,
        )


def _buckets(rates: dict[str, float]) -> dict[str, list[str]]:
    """Item ids by Mini's first-round pass rate: never, at most a quarter, at most a half, at most three quarters,
    above."""
    buckets = collections.defaultdict(list)
    for item_id, rate in rates.items():
        name = (
            "0" if rate == 0 else "(0, 0.25]" if rate <= 0.25 else "(0.25, 0.5]" if rate <= 0.5 else
            "(0.5, 0.75]" if rate <= 0.75 else "(0.75, 1)"
        )  # fmt: skip
        buckets[name].append(item_id)
    return buckets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="the repair-requests run directory")
    parser.add_argument("--tag", required=True, help="its requests, generations and verdicts tag")
    parser.add_argument("--out", type=Path, required=True, help="output directory, outside the repository")
    parser.add_argument("--heldout-groups", type=Path, nargs="+", required=True, help="group lists no row may use")
    parser.add_argument(
        "--heldout-items", type=Path, nargs="+", default=[], help="eval items (.jsonl[.gz]) whose theorems no row uses"
    )
    parser.add_argument("--tokenizer", required=True, help="tokenizer with the chat template the rows render through")
    parser.add_argument("--effort", required=True, help="reasoning-effort level every row trains at")
    parser.add_argument("--max-length", type=int, required=True, help="drop every row longer than this many tokens")
    parser.add_argument(
        "--prefer-completion-tokens", type=int, default=3000, help="the pass length the summary counts as short"
    )
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    validate_efforts(tokenizer, {SOURCE: args.effort})

    items = read_jsonl(args.run / "items.jsonl")
    requests = {request["id"]: request["messages"] for request in read_jsonl(args.run / f"{args.tag}.requests.jsonl")}
    generations = read_jsonl(args.run / f"{args.tag}.generations.jsonl")
    verdicts = read_jsonl(args.run / f"{args.tag}.verdicts.jsonl")
    sent = collections.Counter(request_id.partition("#")[0] for request_id in requests)
    passes = teacher_passes(items, generations, verdicts)

    # Every pass of an item becomes a candidate; the shortest that fits --max-length whole is kept.
    candidates = []
    for item in items:
        for generation in passes.get(item["id"], []):
            chain = repair_chain(item, generation)
            row = chain.row()
            if row["messages"][:-1] != requests[generation["id"]]:
                raise ValueError(f"row {row['id']} does not replay the request its answer was sampled for")
            row["labels"] = labels(item, generation, sent[item["id"]], len(passes[item["id"]]))
            candidates.append((item, chain, row))
    chains = [chain for _, chain, _ in candidates]
    reject_heldout_groups(chains, load_group_lists(args.heldout_groups))
    kept_chains, dropped_statements = drop_heldout_statements(chains, load_heldout_statements(args.heldout_items))
    kept_ids = {chain.id for chain in kept_chains}
    reject_duplicate_ids(kept_chains)
    rows = [row for _, chain, row in candidates if chain.id in kept_ids]
    apply_efforts(rows, {SOURCE: args.effort})
    lengths = token_lengths(rows, tokenizer)
    label_lengths(rows, lengths, tokenizer)
    fitting, dropped_long = drop_overlong(rows, lengths, args.max_length)
    picked, seen = [], set()
    for row in fitting:  # candidates are in item order, each item's passes shortest first
        item_id = row["labels"]["attempt_id"].partition("#")[0]
        if item_id not in seen:
            seen.add(item_id)
            picked.append(row)
    picked_lengths = [(row["labels"]["row_tokens"], row["labels"]["trained_tokens"]) for row in picked]

    by_item = {item["id"]: item for item in items}
    completion = sorted(row["labels"]["completion_tokens"] for row in picked)
    never = {item["id"] for item in items if not item["item_passes"]}
    graded = collections.Counter()
    for generation in generations:
        graded["errors" if "error" in generation else "answers"] += 1
    short = args.prefer_completion_tokens
    summary = {
        "source": SOURCE,
        "effort": args.effort,
        "max_length": args.max_length,
        "prompts_sent": len(items),
        "answers": dict(graded),
        "answers_cut_off_at_max_tokens": sum(g.get("finish_reason") == "length" for g in generations),
        "strict_passes": sum(len(p) for p in passes.values()),
        "prompts_with_a_pass": len(passes),
        f"strict_passes_within_{short}_tokens": sum(
            g["completion_tokens"] <= short for p in passes.values() for g in p
        ),
        f"prompts_with_a_pass_within_{short}_tokens": sum(
            any(g["completion_tokens"] <= short for g in p) for p in passes.values()
        ),
        "prompts_mini_never_solved": {
            "sent": len(never),
            "with_a_pass": len(never & set(passes)),
            f"with_a_pass_within_{short}_tokens": sum(
                any(g["completion_tokens"] <= short for g in passes[i]) for i in never & set(passes)
            ),
        },
        "pass_rate_by_mini_pass_rate": {
            bucket: f"{sum(i in passes for i in ids)} of {len(ids)}"
            for bucket, ids in sorted(
                _buckets({i: by_item[i]["item_passes"] / by_item[i]["item_graded"] for i in by_item}).items()
            )
        },
        "pass_rate_by_attempt_kind": {
            kind: f"{sum(i['id'] in passes for i in items if i['attempt_kind'] == kind)} of "
            f"{sum(i['attempt_kind'] == kind for i in items)}"
            for kind in sorted({i["attempt_kind"] for i in items})
        },
        "prompts_where_mini_round2_failed_the_same_attempt": {
            "sent": sum(i["mini_round2_passed"] == 0 for i in items),
            "teacher_passed": sum(i["mini_round2_passed"] == 0 and i["id"] in passes for i in items),
        },
        "rows": len(picked),
        f"rows_within_{short}_completion_tokens": sum(c <= short for c in completion),
        "rows_on_prompts_mini_never_solved": sum(row["labels"]["mini_item_passes"] == 0 for row in picked),
        "row_completion_tokens": {
            "median": statistics.median(completion) if completion else None,
            "p90": completion[int(0.9 * (len(completion) - 1))] if completion else None,
        },
        "candidates_dropped_over_max_length": dropped_long,
        "dropped_heldout_theorems": dropped_statements,
        "rows_by_error_type": dict(sorted(collections.Counter(row["slice"] for row in picked).items())),
        "lengths": length_table(picked, picked_lengths) if picked else {},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "sft_rows.jsonl", picked)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "lengths"}, indent=1))


if __name__ == "__main__":
    main()
