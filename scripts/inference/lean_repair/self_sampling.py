"""Round-0 rejection sampling of the Lean proof-repair model on training prompts: pick prompts, write chat requests,
join answers for the strict checker (one row per distinct proof), build the top-up and second-round requests, and
gather the checked passes into SFT and GRPO files. Generation runs in modal_generate.py (run_chunked.sh) and the
verdicts come from the strict checker; every file lives in run directories outside the repository.

    python self_sampling.py prompts --april <kept.jsonl> --mutants <kept.jsonl> --eval-items <items.all.jsonl> \
        --run <dir> --per-source 750 --seed 20261205 --id-prefix r0m [--exclude <other run>/items.jsonl]
    python self_sampling.py requests --run <dir> --tag k4 --answers 4
    bash run_chunked.sh <dir> k4 <seed offset>                     # then:
    python self_sampling.py check-input --run <dir> --tag k4       # then the strict check writes k4.verdicts.jsonl
    python self_sampling.py followups --run <dir>                  # writes fu.requests.jsonl; generate and check it
    python self_sampling.py consolidate --runs <dir> [<dir> ...] --followups <dir> --out <dir> [--extra <dir>:<tag> ...]
    python self_sampling.py select --consolidated <dir> --out <dir> [--max-pass-rate 0.75 --max-completion-tokens 3000]
"""

import argparse
import collections
import json
import random
import re
from pathlib import Path

from repair_rounds import (
    LEAN_FENCE,
    SYSTEM_PROMPT,
    feedback_message,
    first_user_message,
    is_malformed,
    read_jsonl,
)

TOKEN_CAP = 8192  # prompt plus answer, the SFT recipe's max_length: a longer pass cannot become a training row
PROMPT_CHAR_LIMIT = 8000  # proof, infoview state and error together, so a prompt leaves room for its answer
FIRST_ROUND_ANSWERS = 4
TOPUP_ANSWERS = 4
ROUND2_PER_PROMPT = 2  # failed attempts sent back with their Lean feedback, distinct proofs first
# A verdict that cannot grade the answer: the item's own reference failed, or the REPL hit its memory cap.
UNGRADABLE_CHECKS = {"reference_failed", "memory_limit"}
ITEM_FIELDS = ("incorrect_proof", "correct_proof", "error", "line_at_error", "state_at_error", "error_type")


def _write_atomic(path: Path, rows: list[dict]) -> None:
    """Write `rows` under a temporary name and rename, so a watcher never reads a half-written file."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.rename(path)


def _first_messages(item: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": first_user_message(item)}]


def _proof_key(content: str) -> str | None:
    """The last Lean block with whitespace collapsed, so two answers with the same proof compare equal."""
    blocks = LEAN_FENCE.findall(content or "")
    return re.sub(r"\s+", " ", blocks[-1]).strip() if blocks else None


def _item_id(answer_id: str) -> str:
    return answer_id.split("#")[0]


def prompts(args: argparse.Namespace) -> None:
    """Pick `--per-source` prompts from each source, spread evenly over its error types, one row per group within a
    type; skip groups of the evaluated items and of `--exclude` runs, and prompts over PROMPT_CHAR_LIMIT."""
    eval_hashes = {r["src_hash"] for r in read_jsonl(args.eval_items)}
    excluded = {r["group"] for path in args.exclude for r in read_jsonl(path)}
    rng = random.Random(args.seed)
    picked = []
    for source, path, group_key in (("april", args.april, "src_hash"), ("mutant", args.mutants, "group")):
        by_type = collections.defaultdict(list)
        for row in read_jsonl(path):
            group = f"{source}:{row[group_key]}"
            size = len(row["incorrect_proof"]) + len(row.get("state_at_error") or "") + len(row["error"])
            if row.get("src_hash") in eval_hashes or group in excluded or size > PROMPT_CHAR_LIMIT:
                continue
            by_type[row["error_type"]].append(
                {"source": source, "group": group, **{k: row.get(k) for k in ITEM_FIELDS}}
            )
        types = sorted(by_type)
        for index, error_type in enumerate(types):
            quota = args.per_source // len(types) + (index < args.per_source % len(types))
            candidates = by_type[error_type][:]
            rng.shuffle(candidates)
            seen: set[str] = set()
            for row in candidates:
                if len(seen) == quota:
                    break
                if row["group"] not in seen:
                    seen.add(row["group"])
                    picked.append(row)
    for index, row in enumerate(picked):
        row["id"] = f"{args.id_prefix}-{index:04d}"
    args.run.mkdir(parents=True, exist_ok=True)
    _write_atomic(args.run / "items.jsonl", picked)
    print(
        json.dumps(
            {"items": len(picked), "by_type": collections.Counter(f"{r['source']}/{r['error_type']}" for r in picked)}
        )
    )


def requests(args: argparse.Namespace) -> None:
    """`--answers` first-round requests per item, ids `<item>#<k>`; the k-major order spreads a chunk over items."""
    items = read_jsonl(args.run / "items.jsonl")
    rows = [
        {"id": f"{item['id']}#{k}", "messages": _first_messages(item)} for k in range(args.answers) for item in items
    ]
    _write_atomic(args.run / f"{args.tag}.requests.jsonl", rows)
    print(json.dumps({"requests": len(rows)}))


def check_input(args: argparse.Namespace) -> None:
    """Rows for the strict checker: answers with a complete Lean block, one row per distinct proof of an item; the
    ids of the other answers with that proof go in `duplicates`, which receive the row's verdict."""
    items = {r["id"]: r for r in read_jsonl(args.run / "items.jsonl")}
    rows, skipped, seen = [], collections.Counter(), {}
    for generation in read_jsonl(args.run / f"{args.tag}.generations.jsonl"):
        if "error" in generation:
            skipped["refused"] += 1
            continue
        if is_malformed(generation):
            skipped["length" if generation.get("finish_reason") == "length" else "no_lean_block"] += 1
            continue
        item_id = _item_id(generation["id"])
        twin = seen.get((item_id, _proof_key(generation["content"])))
        if twin is not None:
            twin["duplicates"].append(generation["id"])
            skipped["duplicate"] += 1
            continue
        row = {
            **items[item_id],
            "id": generation["id"],
            "item_id": item_id,
            "response": generation["content"],
            "duplicates": [],
        }
        seen[(item_id, _proof_key(generation["content"]))] = row
        rows.append(row)
    _write_atomic(args.run / f"{args.tag}.check_input.jsonl", rows)
    print(json.dumps({"to_check": len(rows), "skipped": skipped}))


def _graded(generation: dict, verdict: dict | None) -> int | None:
    """1 for a strict pass that was not cut off, 0 for a fail, None when nothing graded the answer."""
    if "error" in generation:
        return None
    if is_malformed(generation):
        return 0
    if verdict is None or any(f["check"] in UNGRADABLE_CHECKS for f in verdict["failures"]):
        return None
    return int(bool(verdict["strict_pass"]) and not verdict.get("cut_off"))


def followups(args: argparse.Namespace) -> None:
    """After the first round's check: TOPUP_ANSWERS more first-round requests for each item that passed some but not
    all of its answers (ids `<item>#4`..), and second-round repairs, the failed answer and its Lean feedback as the
    eval sends them, for up to ROUND2_PER_PROMPT distinct failed answers per item (ids `<answer>.r2`). Items with an
    ungradable answer get neither."""
    items = {r["id"]: r for r in read_jsonl(args.run / "items.jsonl")}
    generations = {g["id"]: g for g in read_jsonl(args.run / "k4.generations.jsonl")}
    verdicts = {v["id"]: v for v in read_jsonl(args.run / "k4.verdicts.jsonl")}
    passes, failed, ungradable = collections.Counter(), collections.defaultdict(list), set()
    for answer_id, generation in sorted(generations.items()):
        outcome = _graded(generation, verdicts.get(answer_id))
        if outcome is None:
            ungradable.add(_item_id(answer_id))
        elif outcome:
            passes[_item_id(answer_id)] += 1
        else:
            failed[_item_id(answer_id)].append(answer_id)
    graded = sorted(set(items) - ungradable)
    topup = [
        {"id": f"{i}#{k}", "messages": _first_messages(items[i])}
        for k in range(FIRST_ROUND_ANSWERS, FIRST_ROUND_ANSWERS + TOPUP_ANSWERS)
        for i in graded
        if 0 < passes[i] < FIRST_ROUND_ANSWERS
    ]
    round2 = []
    for item_id in graded:
        seen: set[str | None] = set()
        for answer_id in failed[item_id]:
            key = _proof_key(generations[answer_id].get("content")) or answer_id
            if key in seen or len(seen) == ROUND2_PER_PROMPT:
                continue
            seen.add(key)
            generation = generations[answer_id]
            round2.append(
                {
                    "id": f"{answer_id}.r2",
                    "messages": _first_messages(items[item_id])
                    + [
                        {"role": "assistant", "content": generation.get("content") or ""},
                        {"role": "user", "content": feedback_message(generation, verdicts.get(answer_id))},
                    ],
                }
            )
    _write_atomic(args.run / "fu.requests.jsonl", topup + round2)
    print(json.dumps({"ungradable_items": len(ungradable), "topup": len(topup), "round2": len(round2)}))


def _run_and_tag(spec: str) -> tuple[Path, str]:
    run, _, tag = spec.rpartition(":")
    if not run or not tag:
        raise ValueError(f"--extra takes <dir>:<tag>, got {spec!r}")
    return Path(run), tag


def consolidate(args: argparse.Namespace) -> None:
    """Gather every graded answer of `--runs` (k4) and `--followups` (fu) into first-round passes, second-round
    passes with the attempt and feedback they answered, GRPO groups (items whose first-round answers both passed and
    failed, with 0/1 rewards) and a summary. Duplicate verdicts are already expanded by the checker. A second-round
    row carries the attempt and feedback its request showed, read from each run's `fu.requests.jsonl`. `--extra` adds
    first-round answers to the same items from later sampling runs, each as `<dir>:<tag>` for its
    `<tag>.generations.jsonl` and `<tag>.verdicts.jsonl`; their answer ids must not repeat an earlier run's."""
    items, generations, verdicts = {}, {}, {}
    sources = [(run, "k4") for run in args.runs] + [_run_and_tag(spec) for spec in args.extra]
    for run, tag in sources:
        items |= {r["id"]: r for r in read_jsonl(run / "items.jsonl") if r["id"] not in items}
        answers = read_jsonl(run / f"{tag}.generations.jsonl")
        repeated = {g["id"] for g in answers} & set(generations)
        if repeated:
            raise ValueError(
                f"{len(repeated)} answer ids of {run}:{tag} repeat an earlier run's, e.g. {min(repeated)}"
            )
        generations |= {g["id"]: g for g in answers}
        verdicts |= {v["id"]: v for v in read_jsonl(run / f"{tag}.verdicts.jsonl")}
    # What each second-round request actually showed the model; a later regrade must not rewrite its feedback.
    sent = {r["id"]: r["messages"] for run in args.runs for r in read_jsonl(run / "fu.requests.jsonl")}
    generations |= {g["id"]: g for g in read_jsonl(args.followups / "fu.generations.jsonl")}
    verdicts |= {v["id"]: v for v in read_jsonl(args.followups / "fu.verdicts.jsonl")}
    first, second = collections.defaultdict(list), collections.defaultdict(list)
    for answer_id, generation in generations.items():
        outcome = _graded(generation, verdicts.get(answer_id))
        if outcome is not None:
            (second if answer_id.endswith(".r2") else first)[_item_id(answer_id)].append((answer_id, outcome))

    def answer_row(answer_id: str) -> dict:
        item, generation = items[_item_id(answer_id)], generations[answer_id]
        return {
            "id": answer_id,
            "item_id": item["id"],
            **{k: item[k] for k in ("source", "group", "error_type")},
            "content": generation["content"],
            "reasoning": generation["reasoning"],
            "prompt_tokens": generation["prompt_tokens"],
            "completion_tokens": generation["completion_tokens"],
            "fits_token_cap": generation["prompt_tokens"] + generation["completion_tokens"] <= TOKEN_CAP,
        }

    first_passes = [answer_row(a) for i in sorted(first) for a, ok in first[i] if ok]
    second_passes, false_feedback = [], 0
    for item_id in sorted(second):
        for answer_id, ok in second[item_id]:
            if ok:
                attempt = answer_id.removesuffix(".r2")
                # A regrade can pass the attempt the second round answered: its feedback then named a fault the
                # proof did not have, so the row would teach a fix for nothing.
                if _graded(generations[attempt], verdicts.get(attempt)):
                    false_feedback += 1
                    continue
                if answer_id not in sent:
                    raise ValueError(f"no fu.requests.jsonl row of --runs sent the second-round answer {answer_id}")
                *_, shown_attempt, shown_feedback = sent[answer_id]
                second_passes.append(
                    {
                        **answer_row(answer_id),
                        "attempt1": shown_attempt["content"],
                        "feedback": shown_feedback["content"],
                    }
                )
    groups = [
        {
            "item_id": i,
            **{k: items[i][k] for k in ("source", "group", "error_type")},
            "completions": [
                {"id": a, "content": generations[a]["content"], "reasoning": generations[a]["reasoning"], "reward": ok}
                for a, ok in first[i]
            ],
        }
        for i in sorted(first)
        if 0 < sum(ok for _, ok in first[i]) < len(first[i])
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    _write_atomic(args.out / "first_round_passes.jsonl", first_passes)
    _write_atomic(args.out / "round2_passes.jsonl", second_passes)
    _write_atomic(args.out / "grpo_groups.jsonl", groups)
    _write_atomic(
        args.out / "item_pass_counts.jsonl",
        [{"item_id": i, "passes": sum(ok for _, ok in first[i]), "graded": len(first[i])} for i in sorted(first)],
    )
    no_pass = {i for i, answers in first.items() if not any(ok for _, ok in answers)}
    per_item = collections.Counter(p["item_id"] for p in first_passes if p["fits_token_cap"])
    by_type = collections.defaultdict(lambda: [0, 0])
    for item_id, answers in first.items():
        counts = by_type[f"{items[item_id]['source']}/{items[item_id]['error_type']}"]
        counts[0] += sum(ok for _, ok in answers)
        counts[1] += len(answers)
    summary = {
        "items": len(items),
        "graded_items": len(first),
        "first_round": {
            "answers": sum(len(a) for a in first.values()),
            "passes": len(first_passes),
            "fit_token_cap": sum(p["fits_token_cap"] for p in first_passes),
            "items_with_a_pass": len(first) - len(no_pass),
            "items_with_no_pass": len(no_pass),
            "rows_at_two_per_item": sum(min(2, c) for c in per_item.values()),
        },
        "round2": {
            "answers": sum(len(a) for a in second.values()),
            "passes": len(second_passes),
            "fit_token_cap": sum(p["fits_token_cap"] for p in second_passes),
            "no_pass_items_rescued": len({p["item_id"] for p in second_passes} & no_pass),
            "dropped_attempt_now_passes": false_feedback,
        },
        "grpo_groups": len(groups),
        "first_round_pass_rate_by_type": {t: round(p / n, 3) for t, (p, n) in sorted(by_type.items())},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def select(args: argparse.Namespace) -> None:
    """SFT picks from a consolidated directory: on each item whose first-round pass rate is at most
    `--max-pass-rate`, its `--per-item` shortest passes of at most `--max-completion-tokens`, from the first round
    and, apart, from the second. An item the base model nearly always solves teaches little, and a short pass keeps
    the answer inside the eval's token cap. First-round picks keep the generation fields `build_sft_rows.py
    --self-passes` reads."""
    counts = {r["item_id"]: r for r in read_jsonl(args.consolidated / "item_pass_counts.jsonl")}
    hard = {i for i, r in counts.items() if r["passes"] <= args.max_pass_rate * r["graded"]}

    def shortest(rows: list[dict]) -> tuple[list[dict], collections.Counter]:
        left_out, by_item = collections.Counter(), collections.defaultdict(list)
        for row in rows:
            if row["item_id"] not in hard:
                left_out["item solved too often"] += 1
            elif row["completion_tokens"] > args.max_completion_tokens or not row["fits_token_cap"]:
                left_out["too long"] += 1
            else:
                by_item[row["item_id"]].append(row)
        picked = []
        for item_id in sorted(by_item):
            ranked = sorted(by_item[item_id], key=lambda row: (row["completion_tokens"], row["id"]))
            picked += ranked[: args.per_item]
            left_out["longer pass of a picked item"] += len(ranked[args.per_item :])
        return picked, left_out

    first, first_left = shortest(read_jsonl(args.consolidated / "first_round_passes.jsonl"))
    second, second_left = shortest(read_jsonl(args.consolidated / "round2_passes.jsonl"))
    args.out.mkdir(parents=True, exist_ok=True)
    _write_atomic(args.out / "selected_first_round.jsonl", first)
    _write_atomic(args.out / "selected_round2.jsonl", second)
    summary = {
        "settings": {k: getattr(args, k) for k in ("max_pass_rate", "max_completion_tokens", "per_item")},
        "hard_items": len(hard),
        "first_round": {"picked": len(first), "left_out": dict(first_left)},
        "round2": {"picked": len(second), "left_out": dict(second_left)},
        "items_covered": len({r["item_id"] for r in first} | {r["item_id"] for r in second}),
    }
    (args.out / "selection.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("prompts")
    sub.set_defaults(handler=prompts)
    sub.add_argument("--april", type=Path, required=True, help="APRIL rows rechecked on the pinned Lean (kept.jsonl)")
    sub.add_argument("--mutants", type=Path, required=True, help="synthetic mutant rows (kept.jsonl)")
    sub.add_argument("--eval-items", type=Path, required=True, help="items whose source theorems stay out")
    sub.add_argument("--run", type=Path, required=True)
    sub.add_argument("--per-source", type=int, required=True)
    sub.add_argument("--seed", type=int, required=True)
    sub.add_argument("--id-prefix", required=True)
    sub.add_argument("--exclude", type=Path, nargs="*", default=[], help="items.jsonl of runs whose groups stay out")
    sub = commands.add_parser("requests")
    sub.set_defaults(handler=requests)
    sub.add_argument("--run", type=Path, required=True)
    sub.add_argument("--tag", required=True)
    sub.add_argument("--answers", type=int, default=FIRST_ROUND_ANSWERS)
    sub = commands.add_parser("check-input")
    sub.set_defaults(handler=check_input)
    sub.add_argument("--run", type=Path, required=True)
    sub.add_argument("--tag", required=True)
    sub = commands.add_parser("followups")
    sub.set_defaults(handler=followups)
    sub.add_argument("--run", type=Path, required=True)
    sub = commands.add_parser("consolidate")
    sub.set_defaults(handler=consolidate)
    sub.add_argument("--runs", type=Path, nargs="+", required=True)
    sub.add_argument("--followups", type=Path, required=True)
    sub.add_argument("--extra", nargs="*", default=[], help="<dir>:<tag> of later first-round sampling runs")
    sub.add_argument("--out", type=Path, required=True)
    sub = commands.add_parser("select")
    sub.set_defaults(handler=select)
    sub.add_argument("--consolidated", type=Path, required=True, help="the output directory of `consolidate`")
    sub.add_argument("--out", type=Path, required=True)
    sub.add_argument("--max-pass-rate", type=float, default=0.75, help="keep items passed at most this share of tries")
    sub.add_argument("--max-completion-tokens", type=int, default=3000, help="drop longer passes")
    sub.add_argument("--per-item", type=int, default=1, help="shortest passes kept per item and round")
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
