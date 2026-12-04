"""Filter real repair-pair candidates before any Lean runs: size, the CI verdict on the broken commit, edit size.

Candidates are the rejected-then-accepted PRs of `find_repair_pairs.py` (broken text at the rejected PR's head,
fixed text at the merge that first added the proof on main) and the earlier versions of `find_multicommit_pairs.py`.
Both texts must fit the mutant size cap. The broken commit's `check` run gives the verdict: its job log holds one
`rejected - <reason>` line; a commit with no `check` run is `unknown`. Each row also gets a line-level edit ratio
(Levenshtein distance over comment-free code lines / the longer line count) and, from `--rewrite-ratio`, a
`rewrite` flag. Rows are written with their verdict class; the caller keeps compile failures, content lints and
unknowns.

    python scripts/before_training/lean_repair/filter_real_candidates.py --oma <checkout> --pairs pairs_strict.csv \
        --multi-commit multi.jsonl --reasons-cache reasons.jsonl --out candidates.jsonl
"""

import argparse
import collections
import csv
import json
import re
import subprocess
import time
from pathlib import Path

import collect_real_repairs
import find_repair_pairs
import oma_corpus

REPO = "lefttosolve2/open-math-agents"
REJECTED_LINE = re.compile(r"^\S+ rejected - (.+)$", re.M)
CHECK_WORKFLOW = "check-proof.yml"
# A lint reason names its rule; these rules judge the proof's content, the others the PR's state.
CONTENT_LINT = re.compile(
    r"set_option|irreducible|theorem|axiom|sorry|native_decide|admit|opaque|implemented_by", re.I
)
KEPT_CLASSES = ("compile", "content_lint", "unknown")


def gh_api(*args: str) -> str | None:
    """The response body, or None on a 404; waits out the hourly REST limit and retries server errors."""
    for attempt in range(5):
        run = subprocess.run(["gh", "api", *args], capture_output=True, text=True)
        if run.returncode == 0:
            return run.stdout
        if "HTTP 404" in run.stderr:
            return None
        if "rate limit" in run.stderr.lower():
            reset = json.loads(subprocess.run(["gh", "api", "rate_limit"], capture_output=True, text=True).stdout)
            time.sleep(max(reset["resources"]["core"]["reset"] - time.time(), 0) + 5)
            continue
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"gh api {' '.join(args)} failed: {run.stderr.strip()}")


def read_verdict(sha: str) -> dict:
    """The `check` job of the check-proof workflow run on `sha`: its conclusion and, from its log, the
    `rejected - <reason>` text. Read through the Actions API: the check-runs endpoint mostly returns 502 here."""
    body = gh_api(f"repos/{REPO}/actions/runs?head_sha={sha}&per_page=20")
    runs = [r for r in json.loads(body)["workflow_runs"] if r["path"].endswith(CHECK_WORKFLOW)] if body else []
    if not runs:
        return {"conclusion": None, "reason": None}
    run = max(runs, key=lambda r: r["run_started_at"] or "")
    jobs = json.loads(gh_api(f"repos/{REPO}/actions/runs/{run['id']}/jobs") or '{"jobs": []}')["jobs"]
    job = next((j for j in jobs if j["name"] == "check"), None)
    conclusion = (job or run)["conclusion"]
    reason = None
    if job is not None and conclusion == "failure":
        log = gh_api(f"repos/{REPO}/actions/jobs/{job['id']}/logs") or ""
        found = REJECTED_LINE.findall(log)
        reason = found[-1].strip() if found else None
    return {"conclusion": conclusion, "reason": reason}


def classify(verdict: dict) -> str:
    conclusion, reason = verdict["conclusion"], verdict["reason"]
    if conclusion is None:
        return "unknown"
    if conclusion == "api_error":
        return "api_error"
    if conclusion == "success":
        return "passed"
    if conclusion in ("cancelled", "skipped", "stale"):
        return "cancelled"
    if reason is None:
        return "no_reason"
    if "does not compile" in reason:
        return "compile"
    if reason.startswith("lint:") and CONTENT_LINT.search(reason):
        return "content_lint"
    return "state"


def line_edit_ratio(a: str, b: str) -> float:
    x, y = oma_corpus.code_body(a).splitlines(), oma_corpus.code_body(b).splitlines()
    if not x and not y:
        return 0.0
    previous = list(range(len(y) + 1))
    for i, line in enumerate(x, 1):
        current = [i]
        for j, other in enumerate(y, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (line != other)))
        previous = current
    return previous[-1] / max(len(x), len(y))


def fits(text: str, max_code_lines: int, max_chars: int) -> bool:
    lean_file = oma_corpus.LeanFile("", "proofs", Path(), text)
    return lean_file.code_lines <= max_code_lines and len(text) <= max_chars


def load_rejected_prs(oma_dir: Path, pairs_csv: Path) -> list[dict]:
    rows = list(csv.DictReader(pairs_csv.open()))
    adds = find_repair_pairs.first_proof_adds(oma_dir)
    pairs = [p for p in collect_real_repairs.read_pairs(pairs_csv) if p["problem_id"] in adds]
    wanted = {p["rejected_pr"]: f"proofs/{p['problem_id']}.lean" for p in pairs}
    texts = collect_real_repairs.fetch_pr_files(oma_dir, wanted)
    ids = sorted({p["problem_id"] for p in pairs})
    # rev-parse reads trees only; the blobs are then fetched in batches instead of one lazy fetch each
    oids = collect_real_repairs.git(oma_dir, "rev-parse", *(f"{adds[i][2]}:proofs/{i}.lean" for i in ids)).split()
    unique = sorted(set(oids))
    for i in range(0, len(unique), collect_real_repairs.FETCH_CHUNK):
        chunk = unique[i : i + collect_real_repairs.FETCH_CHUNK]
        collect_real_repairs.git(oma_dir, "fetch", "-q", "--no-tags", "--filter=blob:none", "origin", *chunk)
    accepted = {
        i: collect_real_repairs.git(oma_dir, "cat-file", "blob", oid) for i, oid in zip(ids, oids, strict=True)
    }
    print(
        f"{len(rows)} ids / {len(pairs)} rejected PRs in the CSV; {len(texts)} rejected heads hold the proof file",
        flush=True,
    )
    out = []
    for p in pairs:
        if p["rejected_pr"] not in texts:
            continue
        sha = collect_real_repairs.git(oma_dir, "rev-parse", f"refs/oma-pr/{p['rejected_pr']}").strip()
        out.append(
            {
                **p,
                "source": "rejected_pr",
                "rejected_commit": sha,
                "incorrect_proof": texts[p["rejected_pr"]],
                "correct_proof": accepted[p["problem_id"]],
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--oma", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--multi-commit", type=Path, required=True)
    parser.add_argument("--reasons-cache", type=Path, required=True, help="JSONL of commit verdicts, reused")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-code-lines", type=int, default=150)
    parser.add_argument("--max-chars", type=int, default=8000)
    parser.add_argument(
        "--rewrite-ratio", type=float, default=0.5, help="edit ratio at or above which a pair is a rewrite"
    )
    args = parser.parse_args()

    rows = load_rejected_prs(args.oma, args.pairs)
    multi = [json.loads(line) for line in args.multi_commit.open()]
    rows += [{**row, "source": "multi_commit", "same_author": True} for row in multi]
    counts = collections.Counter(row["source"] for row in rows)
    print(f"candidates with both texts: {dict(counts)}", flush=True)

    rows = [row for row in rows if row["incorrect_proof"].strip() != row["correct_proof"].strip()]
    rows = [
        row
        for row in rows
        if all(fits(row[k], args.max_code_lines, args.max_chars) for k in ("incorrect_proof", "correct_proof"))
    ]
    print(
        f"texts differ and both fit the size cap: {dict(collections.Counter(r['source'] for r in rows))}", flush=True
    )

    cache = {}
    if args.reasons_cache.exists():
        cache = {(entry := json.loads(line))["sha"]: entry for line in args.reasons_cache.open()}
    with args.reasons_cache.open("a") as out:
        for i, row in enumerate(rows):
            sha = row["rejected_commit"]
            if sha not in cache:
                try:
                    verdict = read_verdict(sha)
                except RuntimeError:  # GitHub kept failing on this commit; counted apart, not as unknown
                    verdict = {"conclusion": "api_error", "reason": None}
                cache[sha] = {"sha": sha, **verdict}
                out.write(json.dumps(cache[sha]) + "\n")
                out.flush()
            if i % 200 == 0:
                print(f"verdicts read for {i} of {len(rows)} rows", flush=True)

    classes = collections.Counter()
    with args.out.open("w") as out:
        for row in rows:
            verdict = cache[row["rejected_commit"]]
            row.update(
                check_conclusion=verdict["conclusion"], check_reason=verdict["reason"], verdict_class=classify(verdict)
            )
            row["edit_ratio"] = round(line_edit_ratio(row["incorrect_proof"], row["correct_proof"]), 4)
            row["rewrite"] = row["edit_ratio"] >= args.rewrite_ratio
            classes[(row["source"], row["verdict_class"])] += 1
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    for (source, verdict_class), n in sorted(classes.items()):
        print(f"{source}\t{verdict_class}\t{n}", flush=True)


if __name__ == "__main__":
    main()
