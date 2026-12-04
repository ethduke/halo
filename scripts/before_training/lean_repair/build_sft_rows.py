"""Build Halo SFT chat rows for Lean 4.33.1 proof repair in the conversation the eval's repair loop sends
(`scripts/inference/lean_repair/repair_rounds.py`): its system prompt, its first message (the broken proof and its Lean
error), then one masked failed attempt and the eval's feedback per extra round, closed by a short diagnosis of the last
error and the passing proof, the only turn a run trains (`train_on_last_assistant_only: true`). Every input is
read-only; the rows go to `--out`.

    python scripts/before_training/lean_repair/build_sft_rows.py --out <dir> --heldout-groups <file>... \
        --real <real_checked.jsonl> --mutants <kept.jsonl> --april <kept.jsonl> \
        --axiom-port <axiom_port_broken.jsonl> [--axiom-repairs <dir>] [--single-shot] \
        [--tokenizer <dir or Hub id> [--max-length <tokens>]] \
        [--cap <source[/slice]=N>]... [--seed <n>]

An axiom-port repair row (`--axiom-repairs/*.jsonl`) holds the broken record's `id`, `fixed_proof` (the whole
declaration), `strict_pass`, an optional `note`, and `attempts`: the failed tries before it, oldest first, each
`{"content": <the reply>, "verdict": <check_proofs.py verdict>}`.
"""

import argparse
import collections
import hashlib
import json
import math
import random
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from difflib import SequenceMatcher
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
# A diagnosis quotes the head of Lean's message and at most this many short lines of the edit; a wider fix gets a note.
DIAGNOSIS_LINE_CHARS = 160
ERROR_HEAD_CHARS = 240
QUOTED_TERM_CHARS = 80
EDIT_LINES = 3
# Where Lean's message turns to the goal: a hypothesis `h : T`, the turnstile, or a case tag.
GOAL_LINE = re.compile(r"\A(?:[^\s:`]+(?: [^\s:`]+)* : |⊢|case )")
UNKNOWN_NAME = re.compile(r"\AUnknown (?:identifier|constant)")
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
    """The short reply the rows train: a brief diagnosis, then the whole proof in one closing ```lean block."""
    return f"{note}\n\n```lean\n{proof.rstrip()}\n```"


def _inline_code(lines: list[str]) -> str | None:
    """The lines as inline code, or None where one is too long or holds a backtick."""
    stripped = [line.strip() for line in lines]
    if any(len(line) > DIAGNOSIS_LINE_CHARS or "`" in line for line in stripped):
        return None
    return ", ".join(f"`{line}`" for line in stripped)


def error_head(error: str) -> str:
    """The prose head of a Lean message on one line: its wrapped sentence with the short terms it indents quoted
    inline, up to the hypotheses and goal."""
    parts: list[str] = []
    for line in error.strip().splitlines():
        if not line.strip() or (parts and GOAL_LINE.match(line)):
            break
        if line[0].isspace():
            term = line.strip()
            piece = f"`{term}`" if len(term) <= QUOTED_TERM_CHARS and "`" not in term else "…"
        else:
            piece = line.strip()
        if sum(len(part) + 1 for part in parts) + len(piece) > ERROR_HEAD_CHARS:
            parts.append(piece[: max(0, ERROR_HEAD_CHARS - sum(len(part) + 1 for part in parts))].rstrip() + "…")
            break
        if not (piece == "…" and parts and parts[-1].endswith("…")):
            parts.append(piece)
    return " ".join(parts).rstrip(".:") or "an error"


def error_sentence(error: str, line_at_error: str) -> str:
    """What Lean reports, read from the stored Lean 4.33.1 error, and the source line it points at."""
    message = error_head(error)
    line = _inline_code([line_at_error]) if line_at_error.strip() else None
    return f"Lean stops at {line}: {message}." if line else f"Lean stops: {message}."


def edit_sentence(broken: str, fixed: str) -> str | None:
    """The one small edit that turns the broken proof into the fixed one, or None when the fix is wider."""
    old, new = ([line for line in proof.splitlines() if line.strip()] for proof in (broken, fixed))
    edits = [op for op in SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes() if op[0] != "equal"]
    if len(edits) != 1 or max(edits[0][2] - edits[0][1], edits[0][4] - edits[0][3]) > EDIT_LINES:
        return None
    _, i1, i2, j1, j2 = edits[0]
    removed, added = _inline_code(old[i1:i2]), _inline_code(new[j1:j2])
    if removed is None or added is None:
        return None
    if not removed:
        return f"The fix adds {added}."
    return f"The fix removes {removed}." if not added else f"The fix changes {removed} to {added}."


def fix_sentence(record: dict) -> str:
    """The fix of a swap record: the swapped names where it keeps both, else its one small edit, else a note."""
    wrong, right = record.get("incorrect_name"), record.get("correct_name")
    if wrong and right:
        if record["error_type"] == "rename" and UNKNOWN_NAME.match(record["error"].strip()):
            return f"`{wrong}` is not a name in this Mathlib; it is `{right}`."
        return f"The step fails with `{wrong}`; it goes through with `{right}`."
    return edit_sentence(record["incorrect_proof"], record["correct_proof"]) or REPAIR_NOTE


def diagnosed_answer(record: dict, fix: str) -> str:
    return format_answer(f"{error_sentence(record['error'], record['line_at_error'])} {fix}", record["correct_proof"])


def error_verdict(line: int, column: int, message: str) -> dict:
    """A checker verdict holding one Lean error, the only message a stored record keeps."""
    return {
        "messages": [{"severity": "error", "line": line, "column": column, "data": message}],
        "failures": [{"check": "lean_error", "detail": message}],
    }


def proof_key(proof: str) -> str:
    return hashlib.sha256(proof.encode()).hexdigest()[:16]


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
            answer=diagnosed_answer(record, fix_sentence(record)),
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
            answer=diagnosed_answer(record, fix_sentence(record)),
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
        # The answer replies to the latest failing commit, whose error the conversation's last user turn shows.
        if last["slice"] == "rewrite":
            fix = REWRITE_NOTE
        else:
            fix = edit_sentence(last["incorrect_proof"], last["correct_proof"]) or REPAIR_NOTE
        yield RepairChain(
            id=f"real-{first['source']}/{first['problem_id']}/{first['rejected_commit']}",
            source=f"real-{first['source']}",
            slice=last["slice"],
            group=first["group"],
            item=eval_item(first),
            answer=diagnosed_answer(last, fix),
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
        item = axiom_port_item(record)
        note = f"{error_sentence(item['error'], item['line_at_error'])} {repair.get('note') or PORT_NOTE}"
        yield RepairChain(
            id=record["id"],
            source=record["source"],
            slice="port",
            group=f"axiom-port:{record['repo']}",
            item=item,
            answer=format_answer(note, repair["fixed_proof"]),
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
                    {"role": "assistant", "content": f"```lean\n{proof}\n```"},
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


def sample_capped(rows: list[dict], caps: dict[str, int], seed: int) -> list[dict]:
    """At most `caps[key]` rows per `source/slice` or `source` key (the slice key wins), drawn round-robin over groups
    so no one theorem fills a cap; rows no key matches all stay. Raises on a key that matches no row."""
    rng = random.Random(seed)
    buckets: dict[str | None, list[dict]] = collections.defaultdict(list)
    for row in rows:
        keys = (f"{row['source']}/{row['slice']}", row["source"])
        buckets[next((key for key in keys if key in caps), None)].append(row)
    unmatched = sorted(set(caps) - set(buckets))
    if unmatched:
        raise ValueError(f"--cap keys {unmatched} match no row; a key is a row's source or source/slice.")
    kept = buckets.pop(None, [])
    for key, bucket in sorted(buckets.items()):
        rng.shuffle(bucket)
        seen: collections.Counter[str] = collections.Counter()
        ranked = []
        for row in bucket:
            ranked.append((seen[row["group"]], row))
            seen[row["group"]] += 1
        ranked.sort(key=lambda pair: pair[0])
        kept += [row for _, row in ranked[: caps[key]]]
    rng.shuffle(kept)
    return kept


def _cap(value: str) -> tuple[str, int]:
    key, _, count = value.rpartition("=")
    if not key or not count.isdigit():
        raise argparse.ArgumentTypeError(f"--cap takes source[/slice]=N, not {value!r}.")
    return key, int(count)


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
    parser.add_argument("--cap", type=_cap, action="append", default=[], help="source[/slice]=N, at most N such rows")
    parser.add_argument("--seed", type=int, default=0, help="seed of the capped draw")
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

    # Rows over the cap are dropped before the capped draw, so each cap counts rows that train.
    measured = {}
    if args.tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        lengths = dict(zip((row["id"] for row in rows), token_lengths(rows, tokenizer), strict=True))
        if args.max_length:
            fits = [lengths[row["id"]] for row in rows]
            rows, measured["dropped_over_max_length"] = drop_overlong(rows, fits, args.max_length)
    if args.cap:
        rows = sample_capped(rows, dict(args.cap), args.seed)
        measured["caps"] = dict(args.cap)
    if args.tokenizer:
        measured["lengths"] = length_table(rows, [lengths[row["id"]] for row in rows])
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "sft_rows.jsonl", rows)
    counts = collections.Counter(f"{row['source']} {row['slice']} rounds={row['rounds']}" for row in rows)
    summary = {"rows": len(rows), "by_source_slice_rounds": dict(sorted(counts.items())), **measured}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
