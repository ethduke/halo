#!/usr/bin/env python
"""Check repaired Lean 4 proofs from a JSONL file and write one verdict per row, under both the paper rule and the
strict rule (``verdicts.py``). Runs on a CPU host with a profile ``setup_toolchain.py`` installed; imports no
``halo`` module.

    PYTHONPATH=. python scripts/environments/lean/check_proofs.py --root ~/halo-lean --profile v4.22.0-rc4 \\
        --input generations.jsonl --output verdicts.jsonl --candidate_field response
"""

import argparse
import dataclasses
import json
import os
import statistics
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from queue import Empty, Queue

from scripts.environments.lean.memory_guard import MemoryGuard, reject_over_budget, resolve_usable_memory_mb
from scripts.environments.lean.proof_text import DEFAULT_HEADER, THEOREM_KINDS, extract_lean_block, parse_source
from scripts.environments.lean.repl_session import ReplSession, lean_environment
from scripts.environments.lean.toolchains import PROFILES, load_install
from scripts.environments.lean.verdicts import CheckLimits, ReferenceTypes, check_candidate

# The statement a repair must keep: the gold file first, since a mutation can land in the input's statement.
REFERENCE_FIELDS = ("correct_proof", "incorrect_proof")


def _reference_text(row: dict, field: str | None) -> str:
    fields = (field,) if field else REFERENCE_FIELDS
    for name in fields:
        if isinstance(row.get(name), str) and row[name].strip():
            return row[name]
    raise ValueError(f"row has none of the reference fields {', '.join(fields)}")


def _declaration_text(answer: str, target: str) -> str:
    """An answer to an in-file declaration without an import header of its own. An answer that repeats the file
    (it opens with imports) is read from its last theorem or lemma named like ``target`` on."""
    source = parse_source(answer)
    if not source.body_line_offset:
        return answer
    short = target.rsplit(".", 1)[-1]
    starts = [
        c.line for c in source.commands if c.kind in THEOREM_KINDS and (c.name or "").rsplit(".", 1)[-1] == short
    ]
    lines = answer.split("\n")
    return "\n".join(lines[starts[-1] - 1 :] if starts else lines[source.body_line_offset :])


def check_row(row: dict, session: ReplSession, args: argparse.Namespace, cache: ReferenceTypes) -> dict:
    """The verdict on one input row; a row the checker cannot read fails both modes with the reason. A row with a
    context (``--context_field``) is one declaration: candidate and reference are it appended to the context, and
    message lines count from the declaration's first line."""
    raw = row.get(args.candidate_field)
    if not isinstance(raw, str):
        return _unchecked(f"no string field {args.candidate_field!r}")
    candidate_text, cut_off = extract_lean_block(raw)
    if candidate_text is None:
        return _unchecked("the response has code fences but no Lean block", check="no_lean_block")
    reference_text = _reference_text(row, args.reference_field)
    context = row.get(args.context_field) if args.context_field else None
    if context is not None:
        if not row.get(args.target_field):
            return _unchecked(f"a row with a context names its target in {args.target_field!r}")
        candidate_text = context + _declaration_text(candidate_text, row[args.target_field])
        reference_text = context + reference_text
    reference = parse_source(reference_text, args.default_header)
    candidate = parse_source(candidate_text, args.default_header)
    target = row.get(args.target_field) if args.target_field else None
    if not target:
        names = reference.theorem_names()
        if not names:
            return _unchecked("the reference declares no theorem or lemma", check="reference_failed")
        target = names[-1]  # the paper's files end with the theorem; earlier ones are its helper lemmas
    limits = CheckLimits(timeout=args.timeout, probe_timeout=args.probe_timeout)
    verdict = check_candidate(session, candidate, reference, target, limits, cache)
    if context is not None:
        shift = context.count("\n")
        for message in verdict["messages"]:
            if message["line"] is not None:
                message["line"] -= shift
    return {"target": target, "cut_off": cut_off, **verdict}


def _unchecked(detail: str, check: str = "bad_row") -> dict:
    return {
        "target": None,
        "cut_off": False,
        "compiles": False,
        "paper_pass": False,
        "strict_pass": False,
        "failures": [{"check": check, "detail": detail}],
        "messages": [],
        "axioms": None,
        "seconds": 0.0,
        "reference_seconds": 0.0,
        "header_added": False,
    }


def _worker(
    worker_id: int,
    rows: "Queue[tuple[int, dict]]",
    write,
    args: argparse.Namespace,
    install,
    env: dict[str, str],
    guard: MemoryGuard,
    cache: ReferenceTypes,
    stats: dict,
) -> None:
    session = ReplSession(install, env, guard, header_timeout=args.header_timeout)
    try:
        while True:
            try:
                index, row = rows.get_nowait()
            except Empty:
                break
            if session.commands_run >= args.max_commands_per_repl:
                session.close()
            try:
                verdict = check_row(row, session, args, cache)
            except ValueError as exc:
                verdict = _unchecked(str(exc))
            out = {"index": index, "profile": args.profile, **verdict}
            if args.id_field:
                out = {"id": row.get(args.id_field), **out}
            write(out)
    finally:
        stats[worker_id] = {
            "peak_footprint_mb": round(session.peak_footprint_mb, 1),
            "repl_starts": session.restarts + 1,
        }
        session.close()


def _summary(verdicts: list[dict], stats: dict, wall: float) -> dict:
    seconds = [v["seconds"] for v in verdicts if v["seconds"]]
    reasons = Counter(f["check"] for v in verdicts for f in v["failures"])
    return {
        "rows": len(verdicts),
        "paper_pass": sum(v["paper_pass"] for v in verdicts),
        "strict_pass": sum(v["strict_pass"] for v in verdicts),
        "cut_off": sum(v["cut_off"] for v in verdicts),
        "failure_checks": dict(reasons.most_common()),
        "seconds_per_check_median": round(statistics.median(seconds), 2) if seconds else None,
        "seconds_per_check_mean": round(statistics.fmean(seconds), 2) if seconds else None,
        "seconds_per_check_max": round(max(seconds), 2) if seconds else None,
        "wall_seconds": round(wall, 1),
        "workers": stats,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, required=True, help="the --root setup_toolchain.py installed into")
    parser.add_argument("--profile", required=True, choices=sorted(PROFILES))
    parser.add_argument("--input", type=Path, required=True, help="JSONL rows to check")
    parser.add_argument("--output", type=Path, required=True, help="JSONL verdicts, one per row, in completion order")
    parser.add_argument("--candidate_field", default="candidate", help="field holding the repaired proof or the "
                        "model's response (its last fenced Lean block is checked)")  # fmt: skip
    parser.add_argument("--reference_field", help="field whose theorem statement is the reference "
                        f"(default: the first present of {', '.join(REFERENCE_FIELDS)})")  # fmt: skip
    parser.add_argument("--target_field", default="target", help="field naming the target declaration in full; "
                        "absent or empty, the reference's last theorem or lemma is the target")  # fmt: skip
    parser.add_argument("--id_field", help="field copied into each verdict as `id`")
    parser.add_argument("--context_field", help="field holding a file's text up to one declaration; a row with it "
                        "is checked as that declaration appended to it, and must name its target")  # fmt: skip
    parser.add_argument("--project_dir", type=Path, help="Lake project to check in, built against the profile's "
                        "Mathlib (default: the profile's own project)")  # fmt: skip
    parser.add_argument(
        "--default_header",
        default=DEFAULT_HEADER,
        help="header for a file with no import line (default: Lean Workbook's)",
    )
    parser.add_argument("--workers", type=int, help="parallel REPL processes (default: as many as the memory "
                        "budget holds, at most one per CPU)")  # fmt: skip
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per candidate (and per reference)")
    parser.add_argument("--probe_timeout", type=float, default=30.0, help="seconds for the type and axiom probe")
    parser.add_argument("--header_timeout", type=float, default=600.0, help="seconds to import a header")
    parser.add_argument("--memory_limit_mb", type=float, default=8192.0, help="footprint cap per REPL process: "
                        "its private memory in RAM, compressed or swapped")  # fmt: skip
    parser.add_argument("--memory_budget_mb", type=float, help="the most the REPLs may hold together, which "
                        "--workers × --memory_limit_mb must fit (default: half the RAM this process may use)")  # fmt: skip
    parser.add_argument("--max_commands_per_repl", type=int, default=200, help="restart a REPL after this many "
                        "commands, since it keeps every environment it made")  # fmt: skip
    parser.add_argument("--limit", type=int, help="check only the first N rows")
    args = parser.parse_args(argv)
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.memory_limit_mb <= 0 or (args.memory_budget_mb is not None and args.memory_budget_mb <= 0):
        parser.error("--memory_limit_mb and --memory_budget_mb must be positive")
    budget_mb = resolve_usable_memory_mb() / 2 if args.memory_budget_mb is None else args.memory_budget_mb
    workers = args.workers
    if workers is None:
        workers = max(1, min(os.cpu_count() or 1, int(budget_mb // args.memory_limit_mb)))
    reject_over_budget(workers, args.memory_limit_mb, budget_mb)

    install = load_install(args.root.expanduser().resolve(), args.profile)
    if args.project_dir is not None:
        install = dataclasses.replace(install, project_dir=str(args.project_dir.expanduser().resolve()))
    env = lean_environment(install)
    rows: Queue[tuple[int, dict]] = Queue()
    with args.input.open(encoding="utf-8") as f:
        for index, line in enumerate(f):
            if args.limit is not None and index >= args.limit:
                break
            if line.strip():
                rows.put((index, json.loads(line)))
    total = rows.qsize()

    verdicts: list[dict] = []
    lock = threading.Lock()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out = args.output.open("w", encoding="utf-8")

    def write(verdict: dict) -> None:
        with lock:
            verdicts.append(verdict)
            out.write(json.dumps(verdict, ensure_ascii=False) + "\n")
            out.flush()

    guard = MemoryGuard(args.memory_limit_mb)
    cache = ReferenceTypes()
    stats: dict = {}
    start = time.monotonic()
    threads = [
        threading.Thread(target=_worker, args=(i, rows, write, args, install, env, guard, cache, stats))
        for i in range(workers)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    out.close()
    summary = _summary(verdicts, stats, time.monotonic() - start)
    print(json.dumps(summary, indent=2), file=sys.stderr)
    if len(verdicts) != total:
        raise SystemExit(
            f"{total - len(verdicts)} of {total} rows got no verdict: a worker stopped on the error above"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
