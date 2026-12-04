"""APRIL repair rows rechecked on this workspace's Lean and Mathlib: fixed proof strict, broken text failing.

`select` takes a stratified sample of APRIL rows (by error type, in proportion) whose two texts fit the size cap and
prove the same statement, with every import header rewritten to `import Mathlib` (header-less files get Lean
Workbook's `set_option` and `open` lines, the header APRIL was compiled under), so one environment serves every
check. `check` compiles each fixed proof once (no error, standard axioms only) and then its broken texts; a row is
kept when its broken text fails with an error, which becomes the row's error and goal state on this pin.

    python scripts/before_training/lean_repair/check_april.py select --april <dir of *_train.jsonl> --rows 20000 \
        --out april_selected.jsonl
    python scripts/before_training/lean_repair/check_april.py check --selected april_selected.jsonl \
        --fc <workspace> --oma <checkout> --repl <repl binary> --out april_checked.jsonl [--shard i/N]
"""

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

import check_pool
import lean_check
import oma_corpus

ERROR_TYPES = ("thme", "tme", "lme", "mlme")
DECLARATION = re.compile(r"^(?:theorem|lemma)\s+(\S+)(.*?):=", re.M | re.S)
WORKBOOK_LINES = ("set_option maxHeartbeats 400000", "open BigOperators Real Nat Topology Rat")
KEPT_FIELDS = ("src_hash", "error_type", "correct_name", "incorrect_name", "explanation", "fix_suggestion", "source")
RESTART_EVERY = 300  # a REPL keeps every command's environment, so a long-lived one only grows


def normalize_header(text: str) -> str:
    """The file with its imports replaced by `import Mathlib` on the first import line (others blanked)."""
    lines = text.splitlines()
    imports = [i for i, line in enumerate(lines) if lean_check.IMPORT_LINE.match(line)]
    if not imports:
        return "\n".join(("import Mathlib", *WORKBOOK_LINES, *lines))
    for i in imports:
        lines[i] = ""
    lines[imports[0]] = "import Mathlib"
    return "\n".join(lines)


def find_statement(text: str) -> tuple[str, str] | None:
    """(name, statement) of the file's last theorem or lemma, whitespace-normalized."""
    found = DECLARATION.findall(oma_corpus.strip_comments(text))
    return (found[-1][0], " ".join(found[-1][1].split())) if found else None


def fits(text: str, max_lines: int, max_chars: int) -> bool:
    return len(oma_corpus.code_body(text).splitlines()) <= max_lines and len(text) <= max_chars


def select(args: argparse.Namespace) -> None:
    eligible: dict[str, list[dict]] = collections.defaultdict(list)
    skipped = collections.Counter()
    for kind in ERROR_TYPES:
        for line in (args.april / f"{kind}_train.jsonl").open():
            row = json.loads(line)
            correct, broken = row["correct_proof"] or "", row["incorrect_proof"] or ""
            if not (
                fits(correct, args.max_code_lines, args.max_chars)
                and fits(broken, args.max_code_lines, args.max_chars)
            ):
                skipped["over_cap"] += 1
                continue
            statement = find_statement(correct)
            if statement is None or statement != find_statement(broken):
                skipped["statement_changed_or_missing"] += 1
                continue
            fixed = normalize_header(correct)
            eligible[kind].append(
                {
                    "fixed_id": hashlib.sha1(" ".join(fixed.split()).encode()).hexdigest()[:16],
                    "theorem": statement[0],
                    "correct_proof": fixed,
                    "incorrect_proof": normalize_header(broken),
                    "april_error": row["error"],
                    **{k: row[k] for k in KEPT_FIELDS},
                }
            )
    total = sum(map(len, eligible.values()))
    quotas = {k: args.rows * len(v) / total for k, v in eligible.items()}
    taken = {k: int(q) for k, q in quotas.items()}
    for k in sorted(quotas, key=lambda k: taken[k] - quotas[k])[: args.rows - sum(taken.values())]:
        taken[k] += 1
    rng = random.Random(args.seed)
    picked = []
    for kind in ERROR_TYPES:
        rng.shuffle(eligible[kind])
        picked += eligible[kind][: taken.get(kind, 0)]
    with args.out.open("w") as out:
        for row in picked:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "eligible": {k: len(v) for k, v in eligible.items()},
        "skipped": dict(skipped),
        "selected": taken,
        "fixed_proofs": len({r["fixed_id"] for r in picked}),
    }
    print(json.dumps(summary), flush=True)


def check(args: argparse.Namespace) -> None:
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for line in args.selected.open():
        row = json.loads(line)
        groups[row["fixed_id"]].append(row)
    index, count = map(int, args.shard.split("/"))
    keys = sorted(groups)[index::count]
    done = {json.loads(line)["fixed_id"] for line in args.out.open()} if args.out.exists() else set()
    keys = [k for k in keys if k not in done]
    print(f"{len(keys)} fixed proofs to check in shard {args.shard}", flush=True)

    lean_check.reject_over_budget(args.workers, args.memory_limit_mb)
    workspace = lean_check.LeanWorkspace(args.fc, args.oma, args.repl, args.memory_limit_mb)
    checks: collections.Counter = collections.Counter()

    def run(session: lean_check.ReplSession, text: str, **kwargs) -> lean_check.CheckResult:
        if checks[id(session)] >= RESTART_EVERY:
            session.close()
            checks[id(session)] = 0
        checks[id(session)] += 1
        result = session.check(text, **kwargs)
        if result.fault == "memory_limit":  # the cap kills the grown REPL; a fresh one decides the text
            checks[id(session)] = 1
            result = session.check(text, **kwargs)
        return result

    def handle(session: lean_check.ReplSession, key: str, rows: list[dict]) -> list[dict]:
        fixed = run(session, rows[0]["correct_proof"], theorem=rows[0]["theorem"], timeout=args.fixed_timeout)
        if not fixed.accepted:
            reason = fixed.fault[-500:] or ("timeout" if fixed.timed_out else "")
            reason = reason or (
                fixed.errors[0]["data"][:500] if fixed.errors else f"axioms {sorted(fixed.axioms or [])}"
            )
            return [{**row, "verdict": "fixed_fails", "reason": reason} for row in rows]
        out = []
        for row in rows:
            result = run(session, row["incorrect_proof"], timeout=args.broken_timeout)
            if result.timed_out or result.fault or not result.errors:
                verdict = "broken_timeout" if result.timed_out else "fault" if result.fault else "broken_compiles"
                out.append({**row, "verdict": verdict})
                continue
            out.append(
                {
                    **row,
                    "verdict": "kept",
                    **lean_check.error_record(row["incorrect_proof"], result),
                    "error_count": len(result.errors),
                }
            )
        return out

    with args.out.open("a") as out:

        def on_done(key: str, rows: list[dict]) -> None:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()

        check_pool.run_grouped(workspace, ((k, groups[k]) for k in keys), handle, args.workers, on_done)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    pick = commands.add_parser("select")
    pick.add_argument("--april", type=Path, required=True)
    pick.add_argument("--rows", type=int, default=20000)
    pick.add_argument("--max-code-lines", type=int, default=150)
    pick.add_argument("--max-chars", type=int, default=8000)
    pick.add_argument("--seed", type=int, default=20261203)
    pick.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("check")
    run.add_argument("--selected", type=Path, required=True)
    run.add_argument("--fc", type=Path, required=True)
    run.add_argument("--oma", type=Path, required=True)
    run.add_argument("--repl", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--shard", default="0/1")
    run.add_argument("--workers", type=int, default=2)
    run.add_argument("--memory-limit-mb", type=float, default=6000)
    run.add_argument("--fixed-timeout", type=float, default=120)
    run.add_argument("--broken-timeout", type=float, default=60)
    args = parser.parse_args()
    select(args) if args.command == "select" else check(args)


if __name__ == "__main__":
    main()
