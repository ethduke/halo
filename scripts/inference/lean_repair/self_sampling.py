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
    python self_sampling.py hard-prompts --runs <dir> [<dir> ...] --followups <dir> --run <new dir> --seed 20261206
    python self_sampling.py hard-passes --run <new dir> --tags pilot rest    # after each tag is generated and checked
    python self_sampling.py repair-requests --runs <dir> [<dir> ...] --followups <dir> [--extra <dir>:<tag> ...] \
        --eval-items <items.all.jsonl> --heldout-groups <file>... --run <new dir> --tag sr --answers 2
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
    failure_type,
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
HARD_NO_PASS_ANSWERS = 16  # more first-round answers for a prompt none of whose answers passed
HARD_ONE_PASS_ANSWERS = 8  # and for a prompt with a single pass
HARD_PILOT_ITEMS = 100
# A verdict that cannot grade the answer: the item's own reference failed, or the REPL hit its memory cap.
UNGRADABLE_CHECKS = {"reference_failed", "memory_limit"}
ITEM_FIELDS = ("incorrect_proof", "correct_proof", "error", "line_at_error", "state_at_error", "error_type")
# A failed attempt a repair request replays, best first: a finished answer Lean rejected, one the checker rejected for
# `sorry` or axioms, then a reply with no complete Lean block. An attempt the checker refused for a changed statement
# is never replayed: that verdict differs between checker versions.
ATTEMPT_PREFERENCE = ("does_not_compile", "sorry_or_axiom", "malformed_output")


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


def _load_round0(
    runs: list[Path], followups_run: Path, extra: tuple[tuple[Path, str], ...] = ()
) -> tuple[dict, dict, dict, dict, dict]:
    """Items, generations and verdicts of `runs` (k4), of the later first-round runs `extra` (run, tag) and of
    `followups_run` (fu) by id, and each item's graded (answer id, outcome) pairs of the first and of the second
    round. Raises when a run's answer ids repeat an earlier run's."""
    items, generations, verdicts = {}, {}, {}
    for run, tag in [*((run, "k4") for run in runs), *extra]:
        items |= {r["id"]: r for r in read_jsonl(run / "items.jsonl") if r["id"] not in items}
        answers = read_jsonl(run / f"{tag}.generations.jsonl")
        repeated = {g["id"] for g in answers} & set(generations)
        if repeated:
            raise ValueError(
                f"{len(repeated)} answer ids of {run}:{tag} repeat an earlier run's, e.g. {min(repeated)}"
            )
        generations |= {g["id"]: g for g in answers}
        verdicts |= {v["id"]: v for v in read_jsonl(run / f"{tag}.verdicts.jsonl")}
    generations |= {g["id"]: g for g in read_jsonl(followups_run / "fu.generations.jsonl")}
    verdicts |= {v["id"]: v for v in read_jsonl(followups_run / "fu.verdicts.jsonl")}
    first, second = collections.defaultdict(list), collections.defaultdict(list)
    for answer_id, generation in generations.items():
        outcome = _graded(generation, verdicts.get(answer_id))
        if outcome is not None:
            (second if answer_id.endswith(".r2") else first)[_item_id(answer_id)].append((answer_id, outcome))
    return items, generations, verdicts, first, second


def _answer_row(item: dict, generation: dict) -> dict:
    return {
        "id": generation["id"],
        "item_id": item["id"],
        **{k: item[k] for k in ("source", "group", "error_type")},
        "content": generation["content"],
        "reasoning": generation["reasoning"],
        "prompt_tokens": generation["prompt_tokens"],
        "completion_tokens": generation["completion_tokens"],
        "fits_token_cap": generation["prompt_tokens"] + generation["completion_tokens"] <= TOKEN_CAP,
    }


def consolidate(args: argparse.Namespace) -> None:
    """Gather every graded answer of `--runs` (k4) and `--followups` (fu) into first-round passes, second-round
    passes with the attempt and feedback they answered, GRPO groups (items whose first-round answers both passed and
    failed, with 0/1 rewards) and a summary. Duplicate verdicts are already expanded by the checker. A second-round
    row carries the attempt and feedback its request showed, read from each run's `fu.requests.jsonl`. `--extra` adds
    first-round answers to the same items from later sampling runs, each as `<dir>:<tag>` for its
    `<tag>.generations.jsonl` and `<tag>.verdicts.jsonl`; their answer ids must not repeat an earlier run's."""
    items, generations, verdicts, first, second = _load_round0(
        args.runs, args.followups, tuple(_run_and_tag(spec) for spec in args.extra)
    )
    # What each second-round request actually showed the model; a later regrade must not rewrite its feedback.
    sent = {r["id"]: r["messages"] for run in args.runs for r in read_jsonl(run / "fu.requests.jsonl")}

    def answer_row(answer_id: str) -> dict:
        return _answer_row(items[_item_id(answer_id)], generations[answer_id])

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


def hard_prompts(args: argparse.Namespace) -> None:
    """The round-0 items with no first-round pass or exactly one, as a new run: `items.jsonl` with each item's
    `prior_answers` and `prior_passes`, and HARD_NO_PASS_ANSWERS or HARD_ONE_PASS_ANSWERS more first-round requests
    per item, ids continuing after the top-up's. HARD_PILOT_ITEMS items drawn with `--seed` go to
    `pilot.requests.jsonl`, the others to `rest.requests.jsonl`."""
    items, _, _, first, _ = _load_round0(args.runs, args.followups)
    passes = {i: sum(ok for _, ok in answers) for i, answers in first.items()}
    hard = [
        {**items[i], "prior_answers": len(first[i]), "prior_passes": passes[i]}
        for i in sorted(first)
        if passes[i] <= 1
    ]
    pilot = {item["id"] for item in random.Random(args.seed).sample(hard, min(HARD_PILOT_ITEMS, len(hard)))}
    start = FIRST_ROUND_ANSWERS + TOPUP_ANSWERS
    args.run.mkdir(parents=True, exist_ok=True)
    _write_atomic(args.run / "items.jsonl", hard)
    counts = {
        "no_pass_items": sum(not i["prior_passes"] for i in hard),
        "one_pass_items": sum(i["prior_passes"] for i in hard),
    }
    for tag, chosen in (("pilot", True), ("rest", False)):
        rows = [
            {"id": f"{item['id']}#{k}", "messages": _first_messages(item)}
            for k in range(start, start + HARD_NO_PASS_ANSWERS)
            for item in hard
            if (item["id"] in pilot) == chosen
            and k < start + (HARD_ONE_PASS_ANSWERS if item["prior_passes"] else HARD_NO_PASS_ANSWERS)
        ]
        _write_atomic(args.run / f"{tag}.requests.jsonl", rows)
        counts[f"{tag}_requests"] = len(rows)
    print(json.dumps(counts))


def hard_passes(args: argparse.Namespace) -> None:
    """Gather the graded answers of a hard-prompts run's `--tags` into `hard_passes.jsonl`, rows as in
    `first_round_passes.jsonl`, and `summary.json`; a tag not yet checked is an error, not a silent gap."""
    items = {r["id"]: r for r in read_jsonl(args.run / "items.jsonl")}
    answers, passes, skipped, cut_off = collections.defaultdict(list), [], collections.Counter(), 0
    for tag in args.tags:
        verdicts = {v["id"]: v for v in read_jsonl(args.run / f"{tag}.verdicts.jsonl")}
        for generation in read_jsonl(args.run / f"{tag}.generations.jsonl"):
            outcome = _graded(generation, verdicts.get(generation["id"]))
            if outcome is None:
                skipped["refused" if "error" in generation else "ungradable"] += 1
                continue
            cut_off += generation.get("finish_reason") == "length"
            item = items[_item_id(generation["id"])]
            answers[item["id"]].append(outcome)
            if outcome:
                passes.append(_answer_row(item, generation))
    passes.sort(key=lambda row: row["id"])
    _write_atomic(args.run / "hard_passes.jsonl", passes)

    def bucket(prior_passes: int) -> dict:
        chosen = {i for i in answers if items[i]["prior_passes"] == prior_passes}
        rows = [p for p in passes if p["item_id"] in chosen]
        fitting = collections.Counter(p["item_id"] for p in rows if p["fits_token_cap"])
        return {
            "prompts_sampled": len(chosen),
            "answers": sum(len(answers[i]) for i in chosen),
            "passes": len(rows),
            "passes_fit_token_cap": sum(fitting.values()),
            "prompts_with_a_pass": len({p["item_id"] for p in rows}),
            "prompts_with_a_fitting_pass": len(fitting),
        }

    def by_type(rows: list[dict]) -> dict:
        return dict(sorted(collections.Counter(f"{r['source']}/{r['error_type']}" for r in rows).items()))

    no_pass, one_pass = bucket(0), bucket(1)
    solved = {p["item_id"] for p in passes if not items[p["item_id"]]["prior_passes"]}
    summary = {
        "tags": args.tags,
        "prompts_sampled": len(answers),
        "answers": sum(len(a) for a in answers.values()),
        "passes": len(passes),
        "passes_fit_token_cap": sum(p["fits_token_cap"] for p in passes),
        "prompts_newly_solved": no_pass["prompts_with_a_pass"],
        "no_prior_pass": no_pass,
        "one_prior_pass": one_pass,
        "answers_cut_off_at_max_tokens": cut_off,
        "not_graded": dict(skipped),
        "passes_by_error_type": by_type(passes),
        "prompts_newly_solved_by_error_type": by_type([items[i] for i in solved]),
        "prompts_sampled_by_error_type": by_type([items[i] for i in answers]),
    }
    (args.run / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def select(args: argparse.Namespace) -> None:
    """SFT picks from a consolidated directory: on each item whose first-round pass rate is at most
    `--max-pass-rate`, its `--per-item` shortest passes of at most `--max-completion-tokens`, from the first round
    and, apart, from the second; a pass whose proof repeats a shorter picked one is skipped. An item the base model
    nearly always solves teaches little, and a short pass keeps the answer inside the eval's token cap. Picks keep the
    generation fields `build_sft_rows.py --self-passes` and `--self-repair-passes` read, plus the item's first-round
    `item_passes` and `item_graded`."""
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
            kept, proofs = [], set()
            for row in sorted(by_item[item_id], key=lambda row: (row["completion_tokens"], row["id"])):
                proof = _proof_key(row["content"])
                if len(kept) == args.per_item:
                    left_out["longer pass of a picked item"] += 1
                elif proof in proofs:
                    left_out["same proof as a picked pass"] += 1
                else:
                    kept.append(row)
                    proofs.add(proof)
            rate = {"item_passes": counts[item_id]["passes"], "item_graded": counts[item_id]["graded"]}
            picked += [{**row, **rate} for row in kept]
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


def _held_out_group(group: str) -> str:
    """A round-0 group in the held-out lists' form: a mutant's eval group bare, an APRIL theorem by 16 hash chars."""
    source, _, name = group.partition(":")
    return name if source == "mutant" else f"{source}:{name[:16]}"


def repair_requests(args: argparse.Namespace) -> None:
    """Second-round requests for a stronger model: on every graded round-0 item with a failed first-round answer, the
    item's first failed answer of the most useful kind (ATTEMPT_PREFERENCE) with the Lean feedback the eval sends,
    `--answers` times (ids `<item>#s<k>`, k-major). Writes `items.jsonl` (each item with its `attempt_*` fields and
    Mini's first-round `item_passes` / `item_graded`) and `<tag>.requests.jsonl`, the items Mini solves least often
    first, at most `--max-prompts`. Raises when an item's group is held out or its broken proof is an eval item's."""
    items, generations, verdicts, first, second = _load_round0(
        args.runs, args.followups, tuple(_run_and_tag(spec) for spec in args.extra)
    )
    eval_items = read_jsonl(args.eval_items)
    eval_hashes = {r["src_hash"] for r in eval_items}
    eval_proofs = {re.sub(r"\s+", " ", r["incorrect_proof"]).strip() for r in eval_items}
    heldout = {line.strip() for path in args.heldout_groups for line in path.read_text().splitlines() if line.strip()}
    reference_failed = {
        _item_id(v["id"]) for v in verdicts.values() if any(f["check"] == "reference_failed" for f in v["failures"])
    }
    picked, left_out = [], collections.Counter()
    for item_id in sorted(first):
        item = items[item_id]
        group = _held_out_group(item["group"])
        if group in heldout or (item["source"] == "april" and item["group"].partition(":")[2] in eval_hashes):
            raise ValueError(f"round-0 item {item_id} belongs to held-out group {group}")
        if re.sub(r"\s+", " ", item["incorrect_proof"]).strip() in eval_proofs:
            raise ValueError(f"round-0 item {item_id} repeats an eval item's broken proof")
        if item_id in reference_failed:
            left_out["reference failed"] += 1
            continue
        ranked = []
        for answer_id, ok in first[item_id]:
            generation, verdict = generations[answer_id], verdicts.get(answer_id)
            kind = failure_type(generation, verdict)
            # A cut-off reply that still holds a Lean block would be replayed as a finished one.
            if (
                ok
                or kind not in ATTEMPT_PREFERENCE
                or (kind == "malformed_output" and _proof_key(generation["content"]))
            ):
                continue
            ranked.append((ATTEMPT_PREFERENCE.index(kind), answer_id, kind))
        if not ranked:
            left_out[
                "no replayable failed answer" if any(not ok for _, ok in first[item_id]) else "no failed answer"
            ] += 1
            continue
        _, answer_id, kind = min(ranked)
        generation, verdict = generations[answer_id], verdicts.get(answer_id)
        repaired = dict(second.get(item_id, ())).get(f"{answer_id}.r2")
        picked.append(
            {
                **{k: item[k] for k in ("id", "source", "group", *ITEM_FIELDS)},
                "item_passes": sum(ok for _, ok in first[item_id]),
                "item_graded": len(first[item_id]),
                "attempt_id": answer_id,
                "attempt_kind": kind,
                "attempt_content": generation.get("content") or "",
                "attempt_finish_reason": generation.get("finish_reason"),
                "attempt_verdict": verdict,
                "mini_round2_passed": repaired,
                "messages": _first_messages(item)
                + [
                    {"role": "assistant", "content": generation.get("content") or ""},
                    {"role": "user", "content": feedback_message(generation, verdict)},
                ],
            }
        )
    picked.sort(key=lambda r: (r["item_passes"] / r["item_graded"], r["id"]))
    if args.max_prompts:
        left_out["over --max-prompts"] = max(0, len(picked) - args.max_prompts)
        picked = picked[: args.max_prompts]
    rows = [{"id": f"{r['id']}#s{k}", "messages": r["messages"]} for k in range(args.answers) for r in picked]
    args.run.mkdir(parents=True, exist_ok=True)
    _write_atomic(args.run / "items.jsonl", [{k: v for k, v in r.items() if k != "messages"} for r in picked])
    _write_atomic(args.run / f"{args.tag}.requests.jsonl", rows)
    print(
        json.dumps(
            {
                "prompts": len(picked),
                "requests": len(rows),
                "attempt_kinds": collections.Counter(r["attempt_kind"] for r in picked),
                "mini_never_passed": sum(not r["item_passes"] for r in picked),
                "left_out": left_out,
                "prompt_chars": sum(len(m["content"]) for r in picked for m in r["messages"]),
            },
            indent=1,
        )
    )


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
    sub = commands.add_parser("hard-prompts")
    sub.set_defaults(handler=hard_prompts)
    sub.add_argument("--runs", type=Path, nargs="+", required=True)
    sub.add_argument("--followups", type=Path, required=True)
    sub.add_argument("--run", type=Path, required=True)
    sub.add_argument("--seed", type=int, required=True)
    sub = commands.add_parser("hard-passes")
    sub.set_defaults(handler=hard_passes)
    sub.add_argument("--run", type=Path, required=True)
    sub.add_argument("--tags", nargs="+", required=True)
    sub = commands.add_parser("repair-requests")
    sub.set_defaults(handler=repair_requests)
    sub.add_argument("--runs", type=Path, nargs="+", required=True)
    sub.add_argument("--followups", type=Path, required=True)
    sub.add_argument("--extra", nargs="*", default=[], help="<dir>:<tag> of later first-round sampling runs")
    sub.add_argument("--eval-items", type=Path, required=True, help="eval items whose theorems and proofs stay out")
    sub.add_argument("--heldout-groups", type=Path, nargs="+", required=True, help="group lists no item may use")
    sub.add_argument("--run", type=Path, required=True)
    sub.add_argument("--tag", required=True)
    sub.add_argument("--answers", type=int, default=2)
    sub.add_argument("--max-prompts", type=int, default=0, help="keep the items Mini solves least often, 0 for all")
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
