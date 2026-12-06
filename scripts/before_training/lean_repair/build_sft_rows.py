"""Build Halo SFT chat rows for Lean 4.33.1 proof repair in the conversation the eval's repair loop sends
(`scripts/inference/lean_repair/repair_rounds.py`): its system prompt, its first message (the broken proof and its Lean
error), then one masked failed attempt and the eval's feedback per extra round, closed by the passing reply (a short
diagnosis of the last error and the gold proof, or Mini's own reasoning and answer), the only turn a run trains
(`train_on_last_assistant_only: true`). Every input is read-only; the rows go to `--out`.

    python scripts/before_training/lean_repair/build_sft_rows.py --out <dir> --heldout-groups <file>... \
        [--heldout-repos <file>...] [--heldout-items <eval.jsonl.gz>...] \
        --real <real_checked.jsonl> --mutants <kept.jsonl> --april <kept.jsonl> \
        --axiom-port <axiom_port_broken.jsonl> --axiom-fixes <fixes.jsonl>... [--single-shot] \
        --self-items <items.jsonl>... (--self-generations <file>... --self-verdicts <file>... | --self-passes <file>...) \
        --tokenizer <dir or Hub id> --effort <source=level>... [--max-length <tokens>] \
        [--cap <source[/slice]=N>]... [--seed <n>]

Every source needs an `--effort` level (`none`, `low`, ... as the chat template names them), written to each row's
`reasoning_effort` for SFT's `reasoning_effort_field`. A round-0 generation row holds `id` (`<item id>#<sample>`),
`content`, `reasoning` and `finish_reason`; its verdict holds the same `id`, `strict_pass` and an optional `cut_off`.

An axiom-port fix row (`--axiom-fixes`) holds the broken record's `id`, `fixed_proof` (the whole declaration),
`strict_pass`, and `attempts`: the failed tries before it, oldest first, each
`{"content": <the reply>, "verdict": <check_proofs.py verdict, or its repr>}`.
"""

import argparse
import ast
import collections
import gzip
import hashlib
import json
import math
import random
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from jinja2 import TemplateError
from transformers import AutoTokenizer

from scripts.inference.lean_repair.repair_rounds import (
    INSTRUCTION,
    LEAN_FENCE,
    SYSTEM_PROMPT,
    feedback_message,
    first_user_message,
    is_malformed,
    read_jsonl,
    write_jsonl,
)

MUTANT_SOURCE = "oma-mutant"
APRIL_SOURCE = "april"
SELF_SOURCE = "self-r0"
SELF_REPAIR_SOURCE = "self-r2"
SINGLE_SHOT_SLICE = "single-shot"
# Fields of a checked self-sample pass carried onto its row's labels.
SELF_LABELS = ("completion_tokens", "item_passes", "item_graded")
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
# A declaration's statement (binders and type, comments blanked, whitespace collapsed) up to its first `:=`, in tactic
# or term mode; a statement never runs past the next declaration keyword.
LEAN_COMMENT = re.compile(r"/-.*?-/|--[^\n]*", re.DOTALL)
DECLARATION = re.compile(
    r"\b(?:theorem|lemma)\s+([^\s:({\[]+)\s*"
    r"((?:(?!\b(?:theorem|lemma|def|abbrev|instance|example|structure|class|inductive)\b).)*?)\s*:="
)
# Role and content tokens a decoded reply can carry; the template writes its own around the stored text.
SPECIAL_TOKEN = re.compile(r"<\|[a-z_]+\|>")
LENGTH_QUANTILES = (0.5, 0.9, 0.99)
MAX_LENGTH_STEP = 1024


@dataclass(frozen=True)
class Attempt:
    """A failed reply and the checker verdict the eval's feedback reads it through, or the feedback text a recorded
    request actually showed."""

    content: str
    verdict: dict
    feedback: str | None = None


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
    reasoning: str | None = None
    repo: str | None = None
    labels: dict | None = None

    def messages(self) -> list[dict]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": first_user_message(self.item)},
        ]
        for attempt in self.attempts:
            generation = {"content": attempt.content, "finish_reason": "stop"}
            feedback = feedback_message(generation, attempt.verdict) if attempt.feedback is None else attempt.feedback
            messages += [
                {"role": "assistant", "content": attempt.content},
                {"role": "user", "content": feedback},
            ]
        # Only the trained turn carries reasoning: the eval resends earlier replies without theirs.
        reasoning = {"reasoning_content": self.reasoning} if self.reasoning else {}
        return [*messages, {"role": "assistant", "content": self.answer, **reasoning}]

    def row(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "slice": self.slice,
            "group": self.group,
            "rounds": len(self.attempts) + 1,
            "messages": self.messages(),
            **({"labels": dict(self.labels)} if self.labels else {}),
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


def drop_heldout_repos(chains: list[RepairChain], repos: frozenset[str]) -> tuple[list[RepairChain], dict]:
    """The chains from no held-out repo (owner/name, case ignored), and per source how many were dropped."""
    held = {repo.lower() for repo in repos}
    dropped = collections.Counter(chain.source for chain in chains if chain.repo and chain.repo.lower() in held)
    return [chain for chain in chains if not (chain.repo and chain.repo.lower() in held)], dict(
        sorted(dropped.items())
    )


def _normalized_lean(text: str) -> str:
    return " ".join(LEAN_COMMENT.sub(" ", text).split())


def load_heldout_statements(paths: Iterable[Path]) -> frozenset[str]:
    """The statement of each held-out eval item's target theorem (its `theorem` field), read only to exclude it.
    Raises on an item whose target the builder cannot find, as that theorem would go unchecked."""
    statements = set()
    for path in paths:
        with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as lines:
            for item in map(json.loads, filter(str.strip, lines)):
                found = {
                    statement
                    for name, statement in DECLARATION.findall(_normalized_lean(item["correct_proof"]))
                    if name == item["theorem"]
                }
                if len(found) != 1:
                    raise ValueError(
                        f"Held-out item {item['id']} of {path}: no single statement of {item['theorem']}."
                    )
                statements |= found
    return frozenset(statements)


def drop_heldout_statements(chains: list[RepairChain], statements: frozenset[str]) -> tuple[list[RepairChain], dict]:
    """The chains whose broken proof and answer declare no held-out statement under any name, and per source how
    many were dropped."""
    kept, dropped = [], collections.Counter()
    for chain in chains:
        text = _normalized_lean(f"{chain.item['incorrect_proof']}\n{chain.answer}")
        if statements & {statement for _, statement in DECLARATION.findall(text)}:
            dropped[chain.source] += 1
        else:
            kept.append(chain)
    return kept, dict(sorted(dropped.items()))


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


def eval_group(group: str) -> str:
    """A round-0 item's group in the form the held-out lists and the gold rows use: the sampler prefixes a mutant's
    eval group with `mutant:` and names an APRIL theorem by its whole source hash."""
    if group.startswith("mutant:"):
        return group.removeprefix("mutant:")
    if group.startswith(f"{APRIL_SOURCE}:"):
        return f"{APRIL_SOURCE}:{group.removeprefix(f'{APRIL_SOURCE}:')[:16]}"
    return group


def self_pass_chains(items: list[dict], passes: list[dict]) -> tuple[list[RepairChain], dict]:
    """Mini's own checked passes (`id` `<item id>#<sample>`, `content`, `reasoning`) that carry reasoning, in sample
    order, and how many were left out without it. Raises when none carries reasoning. A second-round pass (it holds
    the `attempt1` and `feedback` its request showed) replays that attempt and feedback under `SELF_REPAIR_SOURCE`.
    A pass's `completion_tokens` and its item's `item_passes` / `item_graded`, where present, become row labels."""
    by_item = {item["id"]: item for item in items}
    chains, left_out = [], collections.Counter()
    for generation in sorted(passes, key=lambda generation: generation["id"]):
        item = by_item[generation["id"].partition("#")[0]]
        reasoning = SPECIAL_TOKEN.sub("", generation.get("reasoning") or "").strip()
        if not reasoning:
            left_out["passed without reasoning"] += 1
            continue
        repair = "attempt1" in generation
        source = SELF_REPAIR_SOURCE if repair else SELF_SOURCE
        labels = {key: generation[key] for key in SELF_LABELS if key in generation}
        chains.append(
            RepairChain(
                id=f"{source}/{generation['id']}",
                source=source,
                slice=item["error_type"],
                group=eval_group(item["group"]),
                item=eval_item(item),
                answer=SPECIAL_TOKEN.sub("", generation["content"]).strip(),
                attempts=(Attempt(generation["attempt1"], {}, generation["feedback"]),) if repair else (),
                reasoning=reasoning,
                labels=labels or None,
            )
        )
    if passes and not chains:
        raise ValueError(
            f"All {len(passes)} passing self-samples hold no reasoning: the provider did not return it, so the rows "
            "would train bare proofs. Sample through a route that returns `reasoning`."
        )
    return chains, dict(left_out)


def self_sample_chains(
    items: list[dict], generations: list[dict], verdicts: list[dict]
) -> tuple[list[RepairChain], dict]:
    """The chains of `self_pass_chains` over Mini's strictly passing, complete first-round replies, and the count of
    each reason a reply was left out."""
    verdict_by_id = {verdict["id"]: verdict for verdict in verdicts}
    passes, left_out = [], collections.Counter()
    for generation in generations:
        verdict = verdict_by_id.get(generation["id"])
        if verdict is None or is_malformed(generation):
            left_out["unchecked or malformed"] += 1
        elif not verdict["strict_pass"] or verdict.get("cut_off"):
            left_out["failed or cut off"] += 1
        else:
            passes.append(generation)
    chains, without_reasoning = self_pass_chains(items, passes)
    return chains, dict(sorted((left_out + collections.Counter(without_reasoning)).items()))


def limit_per_prompt(rows: list[dict], per_prompt: int) -> tuple[list[dict], int]:
    """At most `per_prompt` self-sample rows per round-0 item and round, its earliest samples first, and how many were
    left out; every other row stays. Run after the length drop, so a prompt's long pass gives way to one that fits."""
    kept, taken, over = [], collections.Counter(), 0
    for row in rows:
        if row["source"] in (SELF_SOURCE, SELF_REPAIR_SOURCE):
            prompt = (row["source"], row["id"].rpartition("#")[0])
            if taken[prompt] >= per_prompt:
                over += 1
                continue
            taken[prompt] += 1
        kept.append(row)
    return kept, over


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


def _stored_verdict(verdict: dict | str) -> dict:
    """A checker verdict as stored: a mapping, or its Python repr where a fixer wrote it as text."""
    if isinstance(verdict, str):
        verdict = ast.literal_eval(verdict)
    if not isinstance(verdict, dict) or "messages" not in verdict or "failures" not in verdict:
        raise ValueError(f"An attempt's verdict is not a checker verdict: {str(verdict)[:200]}")
    return verdict


def axiom_port_chains(broken: list[dict], fixes: list[dict]) -> tuple[list[RepairChain], dict]:
    """Each strictly passing fix of a training declaration that changes its proof, once per broken and fixed text, with
    the count of each reason a fix was left out; a fix of a held-out one raises."""
    by_id = {record["id"]: record for record in broken}
    chains, left_out, seen = [], collections.Counter(), set()
    for fix in fixes:
        record = by_id[fix["id"]]
        if record["split"] != "train":
            raise ValueError(f"A fix of held-out declaration {fix['id']} reached the training rows.")
        pair = (record["decl_text"].strip(), fix["fixed_proof"].strip())
        if not fix["strict_pass"]:
            left_out["not a strict pass"] += 1
        elif pair[0] == pair[1]:
            # Another declaration's fix repaired it; its own text shows nothing to change.
            left_out["proof unchanged"] += 1
        elif pair in seen:
            left_out["repeat of an earlier fix"] += 1
        else:
            seen.add(pair)
            item = axiom_port_item(record)
            fix_note = edit_sentence(record["decl_text"], fix["fixed_proof"]) or PORT_NOTE
            chains.append(
                RepairChain(
                    id=record["id"],
                    source=record["source"],
                    slice="port",
                    group=f"axiom-port:{record['repo']}",
                    repo=record["repo"],
                    item=item,
                    answer=format_answer(f"{error_sentence(item['error'], item['line_at_error'])} {fix_note}", fix["fixed_proof"]),
                    attempts=tuple(Attempt(a["content"], _stored_verdict(a["verdict"])) for a in fix.get("attempts", ())),
                )
            )  # fmt: skip
    return chains, dict(sorted(left_out.items()))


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


def validate_efforts(tokenizer, efforts: dict[str, str]) -> None:
    """Raises on a level the chat template refuses, rendering each once instead of keeping a copy of its level map."""
    for source, level in efforts.items():
        try:
            tokenizer.apply_chat_template([{"role": "user", "content": "q"}], tokenize=False, reasoning_effort=level)
        except TemplateError as exc:
            raise ValueError(f"--effort {source}={level}: the chat template refuses this level ({exc}).") from exc


def apply_efforts(rows: list[dict], efforts: dict[str, str]) -> None:
    """Gives every row its source's reasoning-effort level; a source with none raises, as a row without one trains at
    the template's default level."""
    missing = sorted({row["source"] for row in rows} - set(efforts))
    if missing:
        raise ValueError(f"No --effort level for sources {missing}; give each source one (--effort source=level).")
    for row in rows:
        row["reasoning_effort"] = efforts[row["source"]]


def token_lengths(rows: list[dict], tokenizer) -> list[tuple[int, int]]:
    """Each row's rendered length at its own reasoning-effort level and the length of its trained (last) turn."""
    lengths = []
    for row in rows:
        level = {"reasoning_effort": row["reasoning_effort"]}
        full = tokenizer.apply_chat_template(row["messages"], tokenize=False, **level)
        prompt = tokenizer.apply_chat_template(row["messages"][:-1], tokenize=False, **level)
        total = len(tokenizer(full, add_special_tokens=False)["input_ids"])
        lengths.append((total, total - len(tokenizer(prompt, add_special_tokens=False)["input_ids"])))
    return lengths


def label_lengths(rows: list[dict], row_lengths: list[tuple[int, int]], tokenizer) -> None:
    """Adds to each labelled row its rendered and trained token counts and the tokens of its final reply's reasoning,
    answer and last Lean block."""

    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    for row, (total, target) in zip(rows, row_lengths, strict=True):
        if "labels" not in row:
            continue
        final = row["messages"][-1]
        blocks = LEAN_FENCE.findall(final["content"])
        row["labels"].update(
            row_tokens=total,
            trained_tokens=target,
            reasoning_tokens=count(final.get("reasoning_content", "")),
            answer_tokens=count(final["content"]),
            proof_tokens=count(blocks[-1]) if blocks else 0,
        )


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


def _effort(value: str) -> tuple[str, str]:
    source, _, level = value.rpartition("=")
    if not source or not level:
        raise argparse.ArgumentTypeError(f"--effort takes source=level, not {value!r}.")
    return source, level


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
    trained = collections.Counter()
    for row, (_, target) in zip(rows, row_lengths, strict=True):
        trained[f"{row['source']} {row['reasoning_effort']}"] += target
    table["trained_tokens_by_source_effort"] = dict(sorted(trained.items()))
    # The p99 sets the cap: the few rows past it carry a whole infoview state or error dump, which SFT drops.
    cap = math.ceil(table["all"]["tokens"]["p99"] / MAX_LENGTH_STEP) * MAX_LENGTH_STEP
    over = collections.Counter(row["source"] for row, (total, _) in zip(rows, row_lengths, strict=True) if total > cap)
    table["recommended_max_length"] = {"max_length": cap, "rows_over": dict(sorted(over.items()))}
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="output directory, outside the repository")
    parser.add_argument("--heldout-groups", type=Path, nargs="+", required=True, help="group lists no row may use")
    parser.add_argument(
        "--heldout-repos", type=Path, nargs="+", default=[], help="owner/name lists whose rows are dropped"
    )
    parser.add_argument(
        "--heldout-items", type=Path, nargs="+", default=[], help="eval items (.jsonl[.gz]) whose theorems no row uses"
    )
    parser.add_argument("--real", type=Path, help="real_checked.jsonl of the PR pairs checked on Lean 4.33.1")
    parser.add_argument("--mutants", type=Path, help="the synthetic mutants' kept training rows")
    parser.add_argument("--april", type=Path, help="the APRIL pairs kept by the Lean 4.33.1 recheck")
    parser.add_argument("--axiom-port", type=Path, help="axiom_port_broken.jsonl")
    parser.add_argument("--axiom-fixes", type=Path, nargs="+", default=[], help="axiom-port fixes.jsonl files")
    parser.add_argument("--single-shot", action="store_true", help="add one statement-to-proof row per OMA target")
    parser.add_argument("--self-items", type=Path, nargs="+", default=[], help="round-0 items the self-samples answer")
    parser.add_argument(
        "--self-passes",
        type=Path,
        nargs="+",
        default=[],
        help="round-0 checked passes (first-round or second-round), as an alternative",
    )
    parser.add_argument("--self-generations", type=Path, nargs="+", default=[], help="round-0 generation files")
    parser.add_argument("--self-verdicts", type=Path, nargs="+", default=[], help="their checker verdict files")
    parser.add_argument("--self-per-prompt", type=int, default=2, help="at most this many passes per round-0 item")
    parser.add_argument("--tokenizer", required=True, help="tokenizer with the chat template the rows render through")
    parser.add_argument(
        "--effort", type=_effort, action="append", default=[], help="source=level, required for every source"
    )
    parser.add_argument("--max-length", type=int, help="drop every row longer than this many tokens")
    parser.add_argument("--cap", type=_cap, action="append", default=[], help="source[/slice]=N, at most N such rows")
    parser.add_argument("--seed", type=int, default=0, help="seed of the capped draw")
    args = parser.parse_args()
    if bool(args.self_generations) != bool(args.self_verdicts) or bool(args.self_items) != bool(
        args.self_generations or args.self_passes
    ):
        parser.error("--self-items takes --self-generations with --self-verdicts, or --self-passes.")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    efforts = dict(args.effort)
    validate_efforts(tokenizer, efforts)

    chains = []
    if args.mutants:
        chains += mutant_chains(read_jsonl(args.mutants))
    if args.april:
        chains += april_chains(read_jsonl(args.april))
    if args.real:
        chains += real_chains(read_jsonl(args.real))
    if bool(args.axiom_port) != bool(args.axiom_fixes):
        parser.error("--axiom-port and --axiom-fixes go together.")
    left_out = {}
    if args.axiom_port:
        fixes = [fix for path in args.axiom_fixes for fix in read_jsonl(path)]
        port_chains, left_out["axiom-port"] = axiom_port_chains(read_jsonl(args.axiom_port), fixes)
        chains += port_chains
    if args.self_items:
        items = [item for path in args.self_items for item in read_jsonl(path)]
        if args.self_passes:
            passes = [generation for path in args.self_passes for generation in read_jsonl(path)]
            self_chains, left_out[SELF_SOURCE] = self_pass_chains(items, passes)
        else:
            self_chains, left_out[SELF_SOURCE] = self_sample_chains(
                items,
                [g for path in args.self_generations for g in read_jsonl(path)],
                [v for path in args.self_verdicts for v in read_jsonl(path)],
            )
        chains += self_chains
    reject_heldout_groups(chains, load_group_lists(args.heldout_groups))
    chains, dropped_repos = drop_heldout_repos(chains, load_group_lists(args.heldout_repos))
    chains, dropped_statements = drop_heldout_statements(chains, load_heldout_statements(args.heldout_items))
    reject_duplicate_ids(chains)
    rows = [chain.row() for chain in chains]
    if args.single_shot:
        rows += single_shot_rows(chains)
    apply_efforts(rows, efforts)

    # Rows over the cap are dropped before the capped draw, so each cap counts rows that train.
    measured = {
        "efforts": efforts,
        "left_out_by_reason": left_out,
        "dropped_heldout_repos": dropped_repos,
        "dropped_heldout_theorems": dropped_statements,
    }
    lengths = dict(zip((row["id"] for row in rows), token_lengths(rows, tokenizer), strict=True))
    label_lengths(rows, [lengths[row["id"]] for row in rows], tokenizer)
    if args.max_length:
        fits = [lengths[row["id"]] for row in rows]
        rows, measured["dropped_over_max_length"] = drop_overlong(rows, fits, args.max_length)
    if args.self_items:
        rows, left_out[SELF_SOURCE]["over the per-prompt limit"] = limit_per_prompt(rows, args.self_per_prompt)
    if args.cap:
        rows = sample_capped(rows, dict(args.cap), args.seed)
        measured["caps"] = dict(args.cap)
    measured["lengths"] = length_table(rows, [lengths[row["id"]] for row in rows])
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "sft_rows.jsonl", rows)
    counts = collections.Counter(f"{row['source']} {row['slice']} rounds={row['rounds']}" for row in rows)
    summary = {"rows": len(rows), "by_source_slice_rounds": dict(sorted(counts.items())), **measured}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
