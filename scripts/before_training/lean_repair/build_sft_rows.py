"""Build Halo SFT chat rows for Lean 4.33.1 proof repair in the conversation the eval's repair loop sends
(`scripts/inference/lean_repair/repair_rounds.py`): its system prompt, its first message (the broken proof and its Lean
error), then one masked failed attempt and the eval's feedback per extra round, closed by the passing proof, which is
the only turn a run trains (`train_on_last_assistant_only: true`). Every input is read-only; the rows go to `--out`.

    python scripts/before_training/lean_repair/build_sft_rows.py --out <dir> --heldout-groups <file>... \
        --real <real_checked.jsonl> --mutants <kept.jsonl> --april <kept.jsonl> \
        --axiom-port <axiom_port_broken.jsonl> [--axiom-repairs <dir>] [--single-shot]
        [--tokenizer <dir or Hub id> [--max-length <tokens>]]

An axiom-port repair row (`--axiom-repairs/*.jsonl`) holds the broken record's `id`, `fixed_proof` (the whole
declaration), `strict_pass`, an optional `note`, and `attempts`: the failed tries before it, oldest first, each
`{"content": <the reply>, "verdict": <check_proofs.py verdict>}`.
"""

import argparse
import collections
import hashlib
import json
import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from transformers import AutoTokenizer

from scripts.inference.lean_repair.repair_rounds import (
    INSTRUCTION,
    SYSTEM_PROMPT,
    feedback_message,
    first_user_message,
    read_jsonl,
    write_jsonl,
)

MUTANT_SOURCE = "oma-mutant"
APRIL_SOURCE = "april"
SINGLE_SHOT_SLICE = "single-shot"
REPAIR_NOTE = "This fixes the failing step and keeps the rest of the proof."
REWRITE_NOTE = "The broken proof's approach does not go through on Lean 4.33.1, so this is a different proof."
PORT_NOTE = "This updates the proof to the names and behaviour of Lean 4.33.1 and its Mathlib."
# An OMA target states its theorem on one line through `type_of%`, so the statement is the file up to its `:=`.
OMA_STATEMENT = re.compile(r"\A.*?^theorem OMA\.\w+ : type_of% [^\n]*?:=", re.DOTALL | re.MULTILINE)
LENGTH_QUANTILES = (0.5, 0.9, 0.99)
MAX_LENGTH_STEP = 1024


@dataclass(frozen=True)
class Attempt:
    """A failed reply and the checker verdict the eval's feedback reads it through."""

    content: str
    verdict: dict


@dataclass(frozen=True)
class RepairChain:
    """One repair conversation: the broken proof's eval item, every failed attempt in order, the passing reply."""

    id: str
    source: str
    slice: str
    group: str
    item: dict
    answer: str
    attempts: tuple[Attempt, ...] = field(default=())

    def messages(self) -> list[dict]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": first_user_message(self.item)},
        ]
        for attempt in self.attempts:
            generation = {"content": attempt.content, "finish_reason": "stop"}
            messages += [
                {"role": "assistant", "content": attempt.content},
                {"role": "user", "content": feedback_message(generation, attempt.verdict)},
            ]
        return [*messages, {"role": "assistant", "content": self.answer}]

    def row(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "slice": self.slice,
            "group": self.group,
            "rounds": len(self.attempts) + 1,
            "messages": self.messages(),
        }


def format_answer(note: str, proof: str) -> str:
    """The short reply the rows train: one note, then the whole proof in one closing ```lean block."""
    return f"{note}\n\n```lean\n{proof.rstrip()}\n```"


def error_verdict(line: int, column: int, message: str) -> dict:
    """A checker verdict holding one Lean error, the only message a stored record keeps."""
    return {
        "messages": [{"severity": "error", "line": line, "column": column, "data": message}],
        "failures": [{"check": "lean_error", "detail": message}],
    }


def proof_key(proof: str) -> str:
    return hashlib.sha256(proof.encode()).hexdigest()[:16]


def swap_note(record: dict) -> str:
    """Names the swapped lemma or tactic where the record keeps both names."""
    if record.get("incorrect_name") and record.get("correct_name"):
        return f"The step fails with `{record['incorrect_name']}`; it goes through with `{record['correct_name']}`."
    return REPAIR_NOTE


def eval_item(record: dict) -> dict:
    keys = ("incorrect_proof", "error", "line_at_error", "state_at_error")
    return {key: record[key] for key in keys}


def load_group_lists(paths: Iterable[Path]) -> frozenset[str]:
    return frozenset(
        line.strip() for path in paths for line in path.read_text().splitlines() if line.strip() and line[0] != "#"
    )


def reject_heldout_groups(chains: list[RepairChain], heldout: frozenset[str]) -> None:
    leaked = sorted({chain.group for chain in chains} & heldout)
    if leaked:
        raise ValueError(
            f"{len(leaked)} held-out groups reached training rows ({', '.join(leaked[:5])}): the input was split "
            "against another held-out list; rebuild it from the lists passed to --heldout-groups."
        )


def reject_duplicate_ids(chains: list[RepairChain]) -> None:
    duplicated = [key for key, count in collections.Counter(chain.id for chain in chains).items() if count > 1]
    if duplicated:
        raise ValueError(
            f"{len(duplicated)} row ids repeat ({', '.join(duplicated[:5])}): an input holds a row twice."
        )


def mutant_chains(records: list[dict]) -> Iterator[RepairChain]:
    """Each kept lemma, tactic or renamed-name swap; the note names the swap."""
    for record in records:
        if record["kind"] != "mutant" or record["verdict"] != "kept":
            continue
        yield RepairChain(
            id=f"{MUTANT_SOURCE}/{record['problem_id']}/{record['error_type']}/{proof_key(record['incorrect_proof'])}",
            source=MUTANT_SOURCE,
            slice=record["error_type"],
            group=record["group"],
            item=eval_item(record),
            answer=format_answer(swap_note(record), record["correct_proof"]),
        )


def april_chains(records: list[dict]) -> Iterator[RepairChain]:
    """Each APRIL pair whose broken proof fails and fixed proof passes on Lean 4.33.1, grouped by source theorem. APRIL
    lists a few pairs twice under different labels; the first copy is kept."""
    seen = set()
    for record in records:
        chain_id = f"{APRIL_SOURCE}/{record['fixed_id']}/{proof_key(record['incorrect_proof'])}"
        if record["verdict"] != "kept" or chain_id in seen:
            continue
        seen.add(chain_id)
        yield RepairChain(
            id=chain_id,
            source=APRIL_SOURCE,
            slice=record["error_type"],
            group=f"{APRIL_SOURCE}:{record['src_hash'][:16]}",
            item=eval_item(record),
            answer=format_answer(swap_note(record), record["correct_proof"]),
        )


def is_usable_real_pair(record: dict) -> bool:
    return record["strict_pass"] and record["old_verdict"] == "fails" and not record["heldout"]


def real_chains(records: list[dict]) -> Iterator[RepairChain]:
    """One chain per rejected PR pair, and one per multi-commit PR: its first failing commit opens the conversation,
    every later failing commit is a failed attempt, and the merged proof closes it."""
    by_pr: dict[tuple, list[dict]] = collections.defaultdict(list)
    for record in filter(is_usable_real_pair, records):
        if record["source"] == "multi_commit":
            by_pr[(record["pr"], record["problem_id"])].append(record)
        else:
            by_pr[(record["rejected_pr"], record["accepted_pr"], record["problem_id"])].append(record)
    for commits in by_pr.values():
        commits.sort(key=lambda record: record.get("commit_index", 0))
        first, last = commits[0], commits[-1]
        if len({record["correct_proof"] for record in commits}) != 1:
            raise ValueError(f"PR rows of {first['problem_id']} close on different merged proofs.")
        attempts = tuple(
            Attempt(format_answer(REPAIR_NOTE, record["incorrect_proof"]), error_verdict(record["line"], record["col"], record["error"]))
            for record in commits[1:]
        )  # fmt: skip
        note = REWRITE_NOTE if last["slice"] == "rewrite" else REPAIR_NOTE
        yield RepairChain(
            id=f"real-{first['source']}/{first['problem_id']}/{first['rejected_commit']}",
            source=f"real-{first['source']}",
            slice=last["slice"],
            group=first["group"],
            item=eval_item(first),
            answer=format_answer(note, last["correct_proof"]),
            attempts=attempts,
        )


def axiom_port_item(record: dict) -> dict:
    """The eval item of a broken declaration: its text and first error, at the error's line within the declaration."""
    error = record["errors"][0]
    return {
        "incorrect_proof": record["decl_text"],
        "error": error["message"],
        "line_at_error": record["decl_text"].splitlines()[error["decl_line"] - 1],
        "state_at_error": record["goal_state"] or "",
    }


def axiom_port_chains(broken: list[dict], repairs: list[dict]) -> Iterator[RepairChain]:
    """Each strictly passing repair of a training declaration; a repair of a held-out one raises."""
    by_id = {record["id"]: record for record in broken}
    for repair in repairs:
        if not repair["strict_pass"]:
            continue
        record = by_id[repair["id"]]
        if record["split"] != "train":
            raise ValueError(f"A repair of held-out declaration {repair['id']} reached the training rows.")
        yield RepairChain(
            id=record["id"],
            source=record["source"],
            slice="port",
            group=f"axiom-port:{record['repo']}",
            item=axiom_port_item(record),
            answer=format_answer(repair.get("note") or PORT_NOTE, repair["fixed_proof"]),
            attempts=tuple(Attempt(a["content"], a["verdict"]) for a in repair.get("attempts", ())),
        )


def single_shot_rows(chains: list[RepairChain]) -> list[dict]:
    """One statement-to-proof row per distinct OMA target: the statement closed by `sorry`, the proof as the answer."""
    rows, seen = [], set()
    for chain in chains:
        proof = chain.answer.rpartition("```lean\n")[2].removesuffix("\n```")
        statement = OMA_STATEMENT.match(proof)
        if statement is None or proof in seen:
            continue
        seen.add(proof)
        prompt = f"**Instruction:** {INSTRUCTION}\n\n**Context:**\n```lean\n{statement.group(0)} by\n  sorry\n```"
        rows.append(
            {
                "id": f"{SINGLE_SHOT_SLICE}/{chain.id}",
                "source": chain.source,
                "slice": SINGLE_SHOT_SLICE,
                "group": chain.group,
                "rounds": 0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": chain.answer},
                ],
            }
        )
    return rows


def quantile(sorted_values: list[int], q: float) -> int:
    """Nearest-rank quantile."""
    return sorted_values[max(0, math.ceil(q * len(sorted_values)) - 1)]


def token_lengths(rows: list[dict], tokenizer) -> list[tuple[int, int]]:
    """Each row's rendered length and the length of its trained (last) turn, in tokens."""
    lengths = []
    for row in rows:
        full = tokenizer.apply_chat_template(row["messages"], tokenize=False)
        prompt = tokenizer.apply_chat_template(row["messages"][:-1], tokenize=False)
        total = len(tokenizer(full, add_special_tokens=False)["input_ids"])
        lengths.append((total, total - len(tokenizer(prompt, add_special_tokens=False)["input_ids"])))
    return lengths


def drop_overlong(rows: list[dict], row_lengths: list[tuple[int, int]], max_length: int) -> tuple[list[dict], dict]:
    """The rows that fit `max_length` whole, and per source how many were dropped: a truncated row would lose the
    trained answer at its end."""
    fits = [total <= max_length for total, _ in row_lengths]
    dropped = collections.Counter(row["source"] for row, fit in zip(rows, fits, strict=True) if not fit)
    return [row for row, fit in zip(rows, fits, strict=True) if fit], dict(sorted(dropped.items()))


def length_table(rows: list[dict], row_lengths: list[tuple[int, int]]) -> dict:
    """Per source and per round class: row count and p50/p90/p99/max of the rendered row and of its trained turn."""
    lengths: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    for row, (total, target) in zip(rows, row_lengths, strict=True):
        rounds = "single-shot" if row["rounds"] == 0 else ("round-1" if row["rounds"] == 1 else "round-2+")
        for key in (row["source"], f"{row['source']} {rounds}", f"all {rounds}", "all"):
            lengths[key].append((total, target))
    table = {}
    for key, pairs in sorted(lengths.items()):
        totals, targets = sorted(p[0] for p in pairs), sorted(p[1] for p in pairs)
        table[key] = {
            "rows": len(pairs),
            "tokens": {**{f"p{round(q * 100)}": quantile(totals, q) for q in LENGTH_QUANTILES}, "max": totals[-1]},
            "trained_tokens": {**{f"p{round(q * 100)}": quantile(targets, q) for q in LENGTH_QUANTILES}, "max": targets[-1]},
        }  # fmt: skip
    # The p99 sets the cap: the few rows past it carry a whole infoview state or error dump, which SFT drops.
    cap = math.ceil(table["all"]["tokens"]["p99"] / MAX_LENGTH_STEP) * MAX_LENGTH_STEP
    over = collections.Counter(row["source"] for row, (total, _) in zip(rows, row_lengths, strict=True) if total > cap)
    table["recommended_max_length"] = {"max_length": cap, "rows_over": dict(sorted(over.items()))}
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="output directory, outside the repository")
    parser.add_argument("--heldout-groups", type=Path, nargs="+", required=True, help="group lists no row may use")
    parser.add_argument("--real", type=Path, help="real_checked.jsonl of the PR pairs checked on Lean 4.33.1")
    parser.add_argument("--mutants", type=Path, help="the synthetic mutants' kept training rows")
    parser.add_argument("--april", type=Path, help="the APRIL pairs kept by the Lean 4.33.1 recheck")
    parser.add_argument("--axiom-port", type=Path, help="axiom_port_broken.jsonl")
    parser.add_argument("--axiom-repairs", type=Path, help="directory of axiom-port repair *.jsonl")
    parser.add_argument("--single-shot", action="store_true", help="add one statement-to-proof row per OMA target")
    parser.add_argument("--tokenizer", help="tokenizer with the chat template, to measure the rows' lengths")
    parser.add_argument(
        "--max-length", type=int, help="drop every row longer than this many tokens (needs --tokenizer)"
    )
    args = parser.parse_args()
    if args.max_length and not args.tokenizer:
        parser.error("--max-length measures rows with --tokenizer; pass both.")

    chains = []
    if args.mutants:
        chains += mutant_chains(read_jsonl(args.mutants))
    if args.april:
        chains += april_chains(read_jsonl(args.april))
    if args.real:
        chains += real_chains(read_jsonl(args.real))
    if args.axiom_port:
        repairs = [r for path in sorted(args.axiom_repairs.glob("*.jsonl")) for r in read_jsonl(path)] if args.axiom_repairs else []  # fmt: skip
        chains += axiom_port_chains(read_jsonl(args.axiom_port), repairs)
    reject_heldout_groups(chains, load_group_lists(args.heldout_groups))
    reject_duplicate_ids(chains)
    rows = [chain.row() for chain in chains]
    if args.single_shot:
        rows += single_shot_rows(chains)

    measured = {}
    if args.tokenizer:
        row_lengths = token_lengths(rows, AutoTokenizer.from_pretrained(args.tokenizer))
        measured["lengths"] = length_table(rows, row_lengths)
        if args.max_length:
            rows, measured["dropped_over_max_length"] = drop_overlong(rows, row_lengths, args.max_length)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "sft_rows.jsonl", rows)
    counts = collections.Counter(f"{row['source']} {row['slice']} rounds={row['rounds']}" for row in rows)
    summary = {"rows": len(rows), "by_source_slice_rounds": dict(sorted(counts.items())), **measured}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
