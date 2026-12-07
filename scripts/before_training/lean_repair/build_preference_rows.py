"""Build Halo DPO rows that prefer Mini's short verified repair over its own long one, from round-0 self-sampling.

Per round-0 item, one pair: `chosen` is the item's shortest strict first-round pass that carries reasoning and spends at
most `--max-chosen-tokens` completion tokens; `rejected` is the item's longest finished first-round answer (passed or
failed) over `--min-rejected-tokens`. An item with no such pass of its own takes Inkling-2-Small's strict pass that fits
(`--teacher-generations`, `--teacher-verdicts`) as `chosen`, against Mini's own long answer. Rejected answers are finished, never cut at the sampling cap: Halo drops a pair
whose reply holds only reasoning, and DPO's `max_length` cuts the long side to its opening tokens anyway. Every input
is read-only; the rows and a summary go to `--out`.

`--matched` builds correctness pairs instead: up to `--max-pairs-per-item` disjoint pairs per item of one of Mini's
reasoned passes against one of its finished, Lean-rejected answers, both within `--max-chosen-tokens` (and, with
`--max-total-tokens`, prompt plus answer within it), the longer at most `--max-length-ratio` times the shorter, matched
in a seeded random order so that length does not separate the sides. `--eval-share` of the item groups go to
`eval_pairs.jsonl` (one pair per item), and `--length-pairs` adds an earlier short-vs-long file's pairs whose rejected
answer failed, outside those groups.

    python -m scripts.before_training.lean_repair.build_preference_rows --consolidated <dir> \
        --items <items.jsonl>... --generations <generations.jsonl>... --tokenizer <dir or Hub id> --effort low \
        --out <dir> [--heldout-groups <file>...] [--heldout-items <eval.jsonl.gz>...] [--max-chosen-tokens 3000] [--min-rejected-tokens 4096] \
        [--min-pass-rate 0.0] [--teacher-generations <file>... --teacher-verdicts <file>...] \
        [--matched [--max-length-ratio 1.3] [--max-pairs-per-item 3] [--max-total-tokens 7000] [--eval-share 0.1] \
         [--length-pairs <pairs.jsonl>] [--seed 20261207]]
"""

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

from scripts.before_training.lean_repair.build_sft_rows import (
    LENGTH_QUANTILES,
    SELF_SOURCE,
    SPECIAL_TOKEN,
    RepairChain,
    drop_heldout_statements,
    eval_group,
    eval_item,
    load_group_lists,
    load_heldout_statements,
    quantile,
    reject_heldout_groups,
    validate_efforts,
)
from scripts.inference.lean_repair.repair_rounds import is_malformed, read_jsonl, write_jsonl

PASS_RATE_BANDS = (0.25, 0.5, 0.75, 1.0)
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
                "source": TEACHER_SOURCE,
                "passed": True,
                "completion_tokens": int(generation["completion_tokens"]),
                "content": SPECIAL_TOKEN.sub("", generation["content"] or "").strip(),
                "reasoning": reasoning,
            }
    return fits


def _answer(generation: dict, answer_id: str, passed: bool) -> dict:
    return {
        "id": answer_id,
        "source": SELF_SOURCE,
        "passed": passed,
        "completion_tokens": generation["completion_tokens"],
        "prompt_tokens": generation.get("prompt_tokens", 0),
        "content": SPECIAL_TOKEN.sub("", generation["content"] or "").strip(),
        "reasoning": SPECIAL_TOKEN.sub("", generation.get("reasoning") or "").strip(),
    }


def graded_answers(consolidated: Path, generations: dict[str, dict]) -> dict[str, list[dict]]:
    """Every graded first-round answer of each item that passed at least once: its passes from
    `first_round_passes.jsonl` and, for an item that also failed, its failures from `grpo_groups.jsonl`. Raises on an
    answer no `--generations` file holds, since its length and finish reason would be unknown."""
    answers: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    rows = [(row["item_id"], row["id"], True) for row in read_jsonl(consolidated / "first_round_passes.jsonl")]
    for group in read_jsonl(consolidated / "grpo_groups.jsonl"):
        rows += [(group["item_id"], c["id"], bool(c["reward"])) for c in group["completions"] if not c["reward"]]
    missing = sorted(answer_id for _, answer_id, _ in rows if answer_id not in generations)
    if missing:
        raise ValueError(
            f"{len(missing)} graded answers are in no --generations file (e.g. {missing[0]}); pass every run's "
            "first-round and top-up generations."
        )
    for item_id, answer_id, passed in rows:
        generation = generations[answer_id]
        if passed or not is_malformed(generation):
            answers[item_id][answer_id] = _answer(generation, answer_id, passed)
    return {item_id: list(by_id.values()) for item_id, by_id in answers.items()}


def pick_pair(
    answers: list[dict], max_chosen: int, min_rejected: int, teacher: dict | None = None
) -> tuple[dict, dict] | None:
    """The shortest reasoned pass within `max_chosen` tokens (the teacher's pass when the item has none) and the
    longest answer over `min_rejected`, or None."""
    chosen = [a for a in answers if a["passed"] and a["reasoning"] and a["completion_tokens"] <= max_chosen]
    if not chosen and teacher:
        chosen = [teacher]
    rejected = [a for a in answers if a["completion_tokens"] > min_rejected]
    if not chosen or not rejected:
        return None
    return (
        min(chosen, key=lambda a: (a["completion_tokens"], a["id"])),
        max(rejected, key=lambda a: (a["completion_tokens"], a["id"])),
    )


def pick_matched_pairs(
    answers: list[dict], max_tokens: int, max_total: int | None, max_ratio: float, max_pairs: int, rng: random.Random
) -> list[tuple[dict, dict]]:
    """Disjoint (pass, fail) pairs of one item's own answers: both reasoned and within `max_tokens` (and prompt plus
    answer within `max_total`), the longer at most `max_ratio` times the shorter. Passes and fails are visited in a
    random order, so neither the shortest pass nor the longest fail is favoured."""

    def fits(answer: dict) -> bool:
        total = answer["prompt_tokens"] + answer["completion_tokens"]
        return (
            answer["source"] == SELF_SOURCE
            and bool(answer["reasoning"])
            and answer["completion_tokens"] <= max_tokens
            and (max_total is None or total <= max_total)
        )

    passes = sorted((a for a in answers if a["passed"] and fits(a)), key=lambda a: a["id"])
    fails = sorted((a for a in answers if not a["passed"] and fits(a)), key=lambda a: a["id"])
    rng.shuffle(passes)
    rng.shuffle(fails)
    pairs = []
    for chosen in passes:
        match = next(
            (
                f
                for f in fails
                if max(f["completion_tokens"], chosen["completion_tokens"])
                <= max_ratio * min(f["completion_tokens"], chosen["completion_tokens"])
            ),
            None,
        )
        if match is None:
            continue
        fails.remove(match)
        pairs.append((chosen, match))
        if len(pairs) == max_pairs:
            break
    return pairs


def is_eval_group(group: str, share: float) -> bool:
    """A stable, seed-free draw of `share` of the item groups, so every pair of a held-out theorem stays out."""
    return int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < share


def _chain(item: dict, answer: dict) -> RepairChain:
    return RepairChain(
        id=f"{answer['source']}/{answer['id']}",
        source=answer["source"],
        slice=item["error_type"],
        group=eval_group(item["group"]),
        item=eval_item(item),
        answer=answer["content"],
        reasoning=answer["reasoning"] or None,
    )


def preference_row(
    item: dict, pass_rate: float, chosen: dict, rejected: dict, effort: str, row_id: str | None = None
) -> tuple[dict, tuple[RepairChain, RepairChain]]:
    """A DPO row (the eval's first-round prompt, then each reply with its reasoning) and the chains of both sides."""
    chosen_chain, rejected_chain = _chain(item, chosen), _chain(item, rejected)
    *prompt, chosen_reply = chosen_chain.messages()
    row = {
        "id": row_id or f"pair/{item['id']}",
        "item_id": item["id"],
        "source": item["source"],
        "group": chosen_chain.group,
        "error_type": item["error_type"],
        "base_pass_rate": round(pass_rate, 4),
        "chosen_id": chosen["id"],
        "chosen_source": chosen["source"],
        "chosen_tokens": chosen["completion_tokens"],
        "rejected_id": rejected["id"],
        "rejected_tokens": rejected["completion_tokens"],
        "rejected_passed": rejected["passed"],
        "reasoning_effort": effort,
        "prompt": prompt,
        "chosen": [chosen_reply],
        "rejected": [rejected_chain.messages()[-1]],
    }
    return row, (chosen_chain, rejected_chain)


def _band(pass_rate: float) -> str:
    upper = next(b for b in PASS_RATE_BANDS if pass_rate <= b)
    return f"<={upper}"


def summarize(rows: list[dict], skipped: collections.Counter, dropped_heldout: int, settings: dict) -> dict:
    def quantiles(key: str) -> dict:
        values = sorted(row[key] for row in rows)
        return {f"p{round(q * 100)}": quantile(values, q) for q in LENGTH_QUANTILES} if values else {}

    return {
        "settings": settings,
        "pairs": len(rows),
        "items_skipped": dict(sorted(skipped.items())),
        "dropped_heldout_statements": dropped_heldout,
        "by_base_pass_rate": dict(sorted(collections.Counter(_band(r["base_pass_rate"]) for r in rows).items())),
        "by_error_type": dict(sorted(collections.Counter(f"{r['source']}/{r['error_type']}" for r in rows).items())),
        "rejected_passed": sum(r["rejected_passed"] for r in rows),
        "chosen_by_source": dict(sorted(collections.Counter(r["chosen_source"] for r in rows).items())),
        "chosen_tokens": quantiles("chosen_tokens"),
        "rejected_tokens": quantiles("rejected_tokens"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--consolidated", type=Path, required=True, help="output directory of self_sampling consolidate"
    )
    parser.add_argument("--items", type=Path, nargs="+", required=True, help="items.jsonl of every sampling run")
    parser.add_argument("--generations", type=Path, nargs="+", required=True, help="first-round and top-up answers")
    parser.add_argument("--tokenizer", required=True, help="Mini's tokenizer, to validate the effort level")
    parser.add_argument("--effort", required=True, help="reasoning-effort level every row trains at (e.g. low)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heldout-groups", type=Path, nargs="*", default=[])
    parser.add_argument("--heldout-items", type=Path, nargs="*", default=[], help="eval sets whose theorems stay out")
    parser.add_argument("--max-chosen-tokens", type=int, default=3000)
    parser.add_argument("--min-rejected-tokens", type=int, default=4096)
    parser.add_argument("--teacher-generations", type=Path, nargs="*", default=[], help="Small's answers")
    parser.add_argument("--teacher-verdicts", type=Path, nargs="*", default=[], help="their checker verdicts")
    parser.add_argument("--min-pass-rate", type=float, default=0.0, help="keep items passed at least this share")
    parser.add_argument("--matched", action="store_true", help="pass vs fail pairs of similar length")
    parser.add_argument("--max-length-ratio", type=float, default=1.3)
    parser.add_argument("--max-pairs-per-item", type=int, default=3)
    parser.add_argument("--max-total-tokens", type=int, default=None, help="cap on prompt plus answer tokens")
    parser.add_argument("--eval-share", type=float, default=0.0, help="share of item groups held out for eval")
    parser.add_argument("--length-pairs", type=Path, default=None, help="short-vs-long pairs.jsonl to add")
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()

    validate_efforts(AutoTokenizer.from_pretrained(args.tokenizer), {SELF_SOURCE: args.effort})
    items = {}
    for path in args.items:
        items |= {row["id"]: row for row in read_jsonl(path) if row["id"] not in items}
    generations = {g["id"]: g for path in args.generations for g in read_jsonl(path)}
    counts = {r["item_id"]: r for r in read_jsonl(args.consolidated / "item_pass_counts.jsonl")}
    teacher = teacher_passes(
        [g for path in args.teacher_generations for g in read_jsonl(path)],
        [v for path in args.teacher_verdicts for v in read_jsonl(path)],
        args.max_chosen_tokens,
    )

    candidates, skipped = [], collections.Counter()
    rng = random.Random(args.seed)
    for item_id, answers in sorted(graded_answers(args.consolidated, generations).items()):
        pass_rate = counts[item_id]["passes"] / counts[item_id]["graded"]
        if pass_rate < args.min_pass_rate:
            skipped["pass rate under --min-pass-rate"] += 1
            continue
        if args.matched:
            pairs = pick_matched_pairs(
                answers,
                args.max_chosen_tokens,
                args.max_total_tokens,
                args.max_length_ratio,
                args.max_pairs_per_item,
                rng,
            )
            if not pairs:
                skipped["no pass and fail of similar length"] += 1
            candidates += [
                preference_row(items[item_id], pass_rate, c, r, args.effort, f"matched/{c['id']}~{r['id']}")
                for c, r in pairs
            ]
            continue
        pair = pick_pair(answers, args.max_chosen_tokens, args.min_rejected_tokens, teacher.get(item_id))
        if pair is None:
            skipped["no short reasoned pass or no long finished answer"] += 1
            continue
        candidates.append(preference_row(items[item_id], pass_rate, *pair, args.effort))
    chains = [chain for _, sides in candidates for chain in sides]
    reject_heldout_groups(chains, load_group_lists(args.heldout_groups))
    # A pair goes when either side declares a held-out theorem.
    kept, _ = drop_heldout_statements(chains, load_heldout_statements(args.heldout_items))
    kept_ids = {chain.id for chain in kept}
    rows = [row for row, sides in candidates if all(chain.id in kept_ids for chain in sides)]
    dropped_heldout = len(candidates) - len(rows)
    eval_rows = []
    if args.matched:
        held = {row["group"] for row in rows if is_eval_group(row["group"], args.eval_share)}
        seen = set()
        for row in rows:
            if row["group"] in held and row["item_id"] not in seen:
                seen.add(row["item_id"])
                eval_rows.append(row)
        rows = [row for row in rows if row["group"] not in held]
        if args.length_pairs:
            # The earlier file passed the same held-out filters; only its groups held out here must go.
            rows += [
                row for row in read_jsonl(args.length_pairs) if not row["rejected_passed"] and row["group"] not in held
            ]

    settings = {
        k: getattr(args, k)
        for k in (
            "effort",
            "max_chosen_tokens",
            "min_rejected_tokens",
            "min_pass_rate",
            "matched",
            "max_length_ratio",
            "max_pairs_per_item",
            "max_total_tokens",
            "eval_share",
            "seed",
        )
    } | {
        "length_pairs": str(args.length_pairs) if args.length_pairs else None,
        "consolidated": str(args.consolidated),
        "heldout_groups": [str(p) for p in args.heldout_groups],
        "heldout_items": [str(p) for p in args.heldout_items],
        "teacher_generations": [str(p) for p in args.teacher_generations],
    }
    summary = summarize(rows, skipped, dropped_heldout, settings)
    if args.matched:
        summary["eval_pairs"] = len(eval_rows)
        summary["pairs_by_id_prefix"] = dict(collections.Counter(r["id"].partition("/")[0] for r in rows))
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "pairs.jsonl", rows)
    if eval_rows:
        write_jsonl(args.out / "eval_pairs.jsonl", eval_rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
