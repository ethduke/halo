"""Build Halo DPO rows for the feedback round: on one repair conversation (the broken proof, Mini's failed attempt,
Lean's feedback on it), `chosen` is Inkling-2-Small's short strict pass and `rejected` is Mini's own longer finished
answer to the same request. Reads a `self_sampling.py repair-requests` run that both models answered under the same
request ids; one pair per item, the one with the widest length gap. Every input is read-only.

    python -m scripts.before_training.lean_repair.build_feedback_preference_rows --requests <mr.requests.jsonl> \
        --items <items.jsonl> --mini-generations <mr.generations.jsonl> --mini-verdicts <verdicts.jsonl>... \
        --teacher-generations <sr.generations.jsonl> --teacher-verdicts <sr.verdicts.jsonl> \
        --heldout-groups <file>... --heldout-items <eval.jsonl.gz>... [--eval-proofs <eval.jsonl>...] \
        [--drop-items <hits.jsonl>...] --tokenizer <dir or Hub id> --effort low --out <dir> \
        [--max-chosen-tokens 3000] [--min-gap-tokens 400] [--max-length 7168] [--max-pairs N]
"""

import argparse
import collections
import json
from pathlib import Path

from transformers import AutoTokenizer

from scripts.before_training.lean_repair.build_preference_rows import summarize
from scripts.before_training.lean_repair.build_sft_rows import (
    DECLARATION,
    SPECIAL_TOKEN,
    Attempt,
    RepairChain,
    _normalized_lean,
    drop_heldout_statements,
    eval_group,
    eval_item,
    load_group_lists,
    load_heldout_statements,
    reject_heldout_groups,
    validate_efforts,
)
from scripts.before_training.lean_repair.build_small_repair_rows import is_strict_pass
from scripts.inference.lean_repair.repair_rounds import is_malformed, read_jsonl, write_jsonl

TEACHER_SOURCE = "small-repair"
MINI_SOURCE = "mini-repair-r2"
# Chat-template tokens around the reply that `prompt_tokens + completion_tokens` leaves out.
RENDER_MARGIN_TOKENS = 32


def _clean(text: str | None) -> str:
    return SPECIAL_TOKEN.sub("", text or "").strip()


def _chain(item: dict, generation: dict, source: str) -> RepairChain:
    return RepairChain(
        id=f"{source}/{generation['id']}",
        source=source,
        slice=item["error_type"],
        group=eval_group(item["group"]),
        item=eval_item(item),
        answer=_clean(generation["content"]),
        attempts=(Attempt(item["attempt_content"], item["attempt_verdict"]),),
        reasoning=_clean(generation.get("reasoning")) or None,
    )


def candidate_pairs(
    requests: dict[str, list[dict]],
    mini: dict[str, dict],
    mini_verdicts: dict[str, dict],
    teacher: dict[str, dict],
    teacher_verdicts: dict[str, dict],
    max_chosen: int,
    min_gap: int,
    max_length: int,
) -> tuple[dict[str, tuple[dict, dict, bool | None]], collections.Counter]:
    """Per item, the request whose teacher pass and Mini answer are furthest apart in length: (teacher answer, Mini
    answer, whether Mini's passed or None where no verdict exists)."""
    best: dict[str, tuple[dict, dict, bool | None]] = {}
    skipped = collections.Counter()
    for request_id in sorted(requests):
        short, long = teacher.get(request_id), mini.get(request_id)
        if short is None or long is None:
            skipped["request one model did not answer"] += 1
        elif not (
            is_strict_pass(short, teacher_verdicts.get(request_id))
            and short["finish_reason"] == "stop"
            and _clean(short.get("reasoning"))
            and int(short["completion_tokens"]) <= max_chosen
        ):
            skipped["no short reasoned teacher pass"] += 1
        elif "error" in long or long["finish_reason"] != "stop" or is_malformed(long) or not _clean(long["content"]):
            skipped["Mini's answer cut off or malformed"] += 1
        elif int(long["completion_tokens"]) - int(short["completion_tokens"]) < min_gap:
            skipped["Mini's answer not longer by --min-gap-tokens"] += 1
        elif (
            int(long["prompt_tokens"]) + int(long["completion_tokens"]) + RENDER_MARGIN_TOKENS > max_length
        ):
            skipped["pair longer than --max-length"] += 1
        else:
            verdict = mini_verdicts.get(request_id)
            passed = None if verdict is None else bool(verdict["strict_pass"])
            item_id = request_id.partition("#")[0]
            gap = int(long["completion_tokens"]) - int(short["completion_tokens"])
            held = best.get(item_id)
            if held is None or gap > int(held[1]["completion_tokens"]) - int(held[0]["completion_tokens"]):
                best[item_id] = (short, long, passed)
    return best, skipped


def preference_row(item: dict, request: list[dict], short: dict, long: dict, passed: bool | None, effort: str):
    chosen, rejected = _chain(item, short, TEACHER_SOURCE), _chain(item, long, MINI_SOURCE)
    *prompt, chosen_reply = chosen.messages()
    if prompt != request:
        raise ValueError(f"pair {short['id']} does not replay the request its answers were sampled for")
    row = {
        "id": f"feedback-pair/{short['id']}",
        "item_id": item["id"],
        "source": item["source"],
        "group": chosen.group,
        "error_type": item["error_type"],
        "base_pass_rate": round(item["item_passes"] / item["item_graded"], 4),
        "chosen_id": short["id"],
        "chosen_source": TEACHER_SOURCE,
        "chosen_tokens": int(short["completion_tokens"]),
        "rejected_id": long["id"],
        "rejected_tokens": int(long["completion_tokens"]),
        "rejected_passed": passed,
        "reasoning_effort": effort,
        "prompt": prompt,
        "chosen": [chosen_reply],
        "rejected": [rejected.messages()[-1]],
    }
    return row, (chosen, rejected)


def eval_statements(paths: list[Path]) -> frozenset[str]:
    """Every statement an eval file's correct proofs declare, for sets whose items name no target theorem."""
    return frozenset(
        statement
        for path in paths
        for item in read_jsonl(path)
        for _, statement in DECLARATION.findall(_normalized_lean(item["correct_proof"]))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--mini-generations", type=Path, required=True)
    parser.add_argument("--mini-verdicts", type=Path, nargs="*", default=[])
    parser.add_argument("--teacher-generations", type=Path, required=True)
    parser.add_argument("--teacher-verdicts", type=Path, required=True)
    parser.add_argument("--heldout-groups", type=Path, nargs="+", required=True)
    parser.add_argument("--heldout-items", type=Path, nargs="*", default=[])
    parser.add_argument("--eval-proofs", type=Path, nargs="*", default=[], help="eval sets with no `theorem` field")
    parser.add_argument("--drop-items", type=Path, nargs="*", default=[], help="contract hit files of item ids")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--effort", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-chosen-tokens", type=int, default=3000)
    parser.add_argument("--min-gap-tokens", type=int, default=400)
    parser.add_argument("--max-length", type=int, default=7168)
    parser.add_argument("--max-pairs", type=int, default=None, help="keep the pairs with the widest length gap")
    args = parser.parse_args()

    validate_efforts(AutoTokenizer.from_pretrained(args.tokenizer), {TEACHER_SOURCE: args.effort})
    items = {item["id"]: item for item in read_jsonl(args.items)}
    requests = {request["id"]: request["messages"] for request in read_jsonl(args.requests)}
    best, skipped = candidate_pairs(
        requests,
        {g["id"]: g for g in read_jsonl(args.mini_generations)},
        {v["id"]: v for path in args.mini_verdicts for v in read_jsonl(path)},
        {g["id"]: g for g in read_jsonl(args.teacher_generations)},
        {v["id"]: v for v in read_jsonl(args.teacher_verdicts)},
        args.max_chosen_tokens,
        args.min_gap_tokens,
        args.max_length,
    )
    flagged = {hit["id"].removeprefix("pair/") for path in args.drop_items for hit in read_jsonl(path)}
    candidates = [
        preference_row(items[item_id], requests[short["id"]], short, long, passed, args.effort)
        for item_id, (short, long, passed) in sorted(best.items())
        if item_id not in flagged
    ]
    chains = [chain for _, sides in candidates for chain in sides]
    reject_heldout_groups(chains, load_group_lists(args.heldout_groups))
    statements = load_heldout_statements(args.heldout_items) | eval_statements(args.eval_proofs)
    kept_ids = {chain.id for chain in drop_heldout_statements(chains, statements)[0]}
    rows = [row for row, sides in candidates if all(chain.id in kept_ids for chain in sides)]
    dropped_heldout = len(candidates) - len(rows)
    if args.max_pairs is not None:
        rows = sorted(rows, key=lambda r: (r["chosen_tokens"] - r["rejected_tokens"], r["id"]))[: args.max_pairs]
        rows.sort(key=lambda r: r["id"])

    settings = {
        k: getattr(args, k) for k in ("effort", "max_chosen_tokens", "min_gap_tokens", "max_length", "max_pairs")
    } | {"heldout_items": [str(p) for p in [*args.heldout_items, *args.eval_proofs]]}
    summary = summarize([row | {"rejected_passed": bool(row["rejected_passed"])} for row in rows], skipped, dropped_heldout, settings)
    summary["items_flagged_by_contract"] = len(flagged & set(best))
    summary["rejected_verdict"] = dict(collections.Counter(str(row["rejected_passed"]) for row in rows))
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "pairs.jsonl", rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
