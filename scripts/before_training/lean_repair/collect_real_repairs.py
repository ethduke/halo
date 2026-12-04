"""Real repair pairs from open-math-agents pull requests: a rejected proof that fails to compile, and the accepted one.

Input is a CSV of rejected-then-accepted proof pairs (`problem_id`, `failed_pr_numbers`, `failed_authors`,
`failed_created`, `accepted_pr`, `accepted_author`, `accepted_created`, space-separated where a column holds several
PRs). Both proofs are read from the PRs' head commits (`refs/pull/<n>/head`, fetched into the checkout) and compiled
on Lean 4.33.1. A pair is kept when the rejected proof has an error-severity message, so a rejection for a lint
reason drops out, and the accepted proof compiles with only the standard axioms. `--multi-commit` adds the
candidates `find_multicommit_pairs.py` writes (an earlier commit's proof and the merged one), checked the same way.

    python scripts/before_training/lean_repair/collect_real_repairs.py --pairs pairs_strict.csv --multi-commit multi.jsonl \
        --oma <checkout> --fc <formal-conjectures workspace> --repl <repl binary> --out real_repairs.jsonl
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import check_pool
import lean_check
import oma_corpus
import problem_ids

FETCH_CHUNK = 200


def git(oma_dir: Path, *args: str, stdin: str | None = None) -> str:
    return subprocess.run(["git", *args], cwd=oma_dir, input=stdin, capture_output=True, text=True, check=True).stdout


def fetch_pr_files(oma_dir: Path, wanted: dict[int, str]) -> dict[int, str]:
    """`{pr: path}` -> `{pr: file text}` at each PR's head; a PR whose head lacks the path is left out."""
    numbers = sorted(wanted)
    for i in range(0, len(numbers), FETCH_CHUNK):
        refspecs = [f"+refs/pull/{n}/head:refs/oma-pr/{n}" for n in numbers[i : i + FETCH_CHUNK]]
        try:
            git(oma_dir, "fetch", "-q", "--no-tags", "origin", *refspecs)
        except subprocess.CalledProcessError:
            # one ref GitHub no longer serves fails the whole fetch; the others are fetched alone
            for refspec in refspecs:
                subprocess.run(["git", "fetch", "-q", "--no-tags", "origin", refspec], cwd=oma_dir, check=False)
    oids = {}
    for n in numbers:
        if (
            subprocess.run(
                ["git", "rev-parse", "-q", "--verify", f"refs/oma-pr/{n}"], cwd=oma_dir, capture_output=True
            ).returncode
            != 0
        ):
            continue
        # ls-tree reads only trees, which a blobless clone holds, so no blob is fetched one at a time here
        entry = git(oma_dir, "ls-tree", f"refs/oma-pr/{n}", wanted[n]).split()
        if len(entry) == 4 and entry[1] == "blob":
            oids[n] = entry[2]
    oid_list = sorted(set(oids.values()))
    for i in range(0, len(oid_list), FETCH_CHUNK):
        git(oma_dir, "fetch", "-q", "--no-tags", "--filter=blob:none", "origin", *oid_list[i : i + FETCH_CHUNK])
    return {n: git(oma_dir, "cat-file", "blob", oid) for n, oid in oids.items()}


def read_pairs(path: Path) -> list[dict]:
    pairs = []
    for row in csv.DictReader(path.open()):
        if row.get("artifact_type", "proofs") != "proofs":
            continue
        accepted = int(row["accepted_pr"])
        for pr, author, created in zip(
            row["failed_pr_numbers"].split(), row["failed_authors"].split(), row["failed_created"].split(), strict=True
        ):
            pairs.append(
                {
                    "problem_id": row["problem_id"],
                    "rejected_pr": int(pr),
                    "accepted_pr": accepted,
                    "same_author": author == row["accepted_author"],
                    "rejected_before_accepted": created < row["accepted_created"],
                }
            )
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pairs", type=Path, help="CSV of rejected-then-accepted PRs (find_repair_pairs.py)")
    parser.add_argument(
        "--multi-commit", type=Path, help="JSONL of multi-commit candidates (find_multicommit_pairs.py)"
    )
    parser.add_argument("--oma", type=Path, required=True)
    parser.add_argument("--fc", type=Path, required=True)
    parser.add_argument("--repl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--memory-limit-mb", type=float, default=6000, help="cap on each REPL's phys_footprint")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()

    if not (args.pairs or args.multi_commit):
        raise SystemExit("give --pairs, --multi-commit or both")
    catalog = problem_ids.Catalog(args.oma / "data" / "catalog.json")
    triples = []
    if args.pairs:
        pairs = read_pairs(args.pairs)
        wanted = {}
        for pair in pairs:
            path = f"proofs/{pair['problem_id']}.lean"
            wanted[pair["rejected_pr"]] = path
            wanted[pair["accepted_pr"]] = path
        texts = fetch_pr_files(args.oma, wanted)
        print(f"{len(pairs)} rejected PRs; {len(texts)} of {len(wanted)} PR files read", flush=True)
        for pair in pairs:
            rejected, accepted = texts.get(pair["rejected_pr"]), texts.get(pair["accepted_pr"])
            if rejected is not None and accepted is not None:
                triples.append(({**pair, "source": "rejected_pr"}, rejected, accepted))
    if args.multi_commit:
        for line in args.multi_commit.open():
            row = json.loads(line)
            rejected, accepted = row.pop("incorrect_proof"), row.pop("correct_proof")
            triples.append(({**row, "source": "multi_commit"}, rejected, accepted))

    jobs: dict[tuple, list] = {}
    for pair, rejected, accepted in triples:
        if rejected.strip() != accepted.strip():
            jobs.setdefault(lean_check.split_header(accepted)[0], []).append((pair, rejected, accepted))
    print(f"{sum(map(len, jobs.values()))} pairs to check under {len(jobs)} import headers", flush=True)

    lean_check.reject_over_budget(args.workers, args.memory_limit_mb)
    workspace = lean_check.LeanWorkspace(args.fc, args.oma, args.repl, args.memory_limit_mb)
    workspace.stage()

    def handle(session: lean_check.ReplSession, _key, items: list) -> list:
        rows = []
        for pair, rejected, accepted in items:
            bad = session.check(rejected, timeout=args.timeout)
            good = session.check(
                accepted, theorem=oma_corpus.LeanFile("", "", Path(), accepted).main_theorem, timeout=args.timeout
            )
            verdict = "kept"
            if bad.fault or bad.timed_out:
                verdict = "rejected_unchecked"
            elif not bad.errors:
                verdict = "rejected_compiles"
            elif not good.accepted:
                verdict = "accepted_fails"
            row = {**pair, "verdict": verdict, "group": catalog.group_key(pair["problem_id"])}
            if verdict == "kept":
                row.update(
                    incorrect_proof=rejected,
                    correct_proof=accepted,
                    **lean_check.error_record(rejected, bad),
                    error_count=len(bad.errors),
                    check_seconds=round(bad.seconds + good.seconds, 1),
                )
            rows.append(row)
        return rows

    with args.out.open("w") as out:

        def on_done(_key, rows: list) -> None:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()

        check_pool.run_grouped(workspace, sorted(jobs.items()), handle, args.workers, on_done)


if __name__ == "__main__":
    main()
