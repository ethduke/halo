"""Rejected-then-accepted proof pairs of lefttosolve2/open-math-agents, as the CSV `collect_real_repairs.py` reads.

The rejected set is every unmerged PR GitHub's search marks `status:failure`, sliced by creation time until each
slice is under the search cap. A rejected PR's problem id is its title with a leading `proof:`-style tag stripped;
a batch PR (`[batch] N files from @user`) names its files only in its file list, which is read through the API.
The accepted PR of an id is the squash-merge commit on main that first added `proofs/<id>.lean`, so a pair is
always a proof pair; whether the rejected PR's head holds that file is checked when its proof is read.

    python scripts/before_training/lean_repair/find_repair_pairs.py --oma <blobless checkout> --out pairs_strict.csv
"""

import argparse
import csv
import datetime
import json
import re
import subprocess
import time
from pathlib import Path

REPO = "lefttosolve2/open-math-agents"
SEARCH_CAP = 1000
SEARCH_INTERVAL_SECONDS = 2.1
TITLE_TAG = re.compile(r"^\s*(?:proof|reduction|statement fix|statement)\s*:\s*", re.I)
BATCH_TITLE = re.compile(r"^\[batch\]")
PR_SUFFIX = re.compile(r"\(#(\d+)\)$")
PROOF_PATH = re.compile(r"^proofs/(.+)\.lean$")
AUTHOR_BATCH = 50


def gh(*args: str) -> dict | list:
    for attempt in range(4):
        run = subprocess.run(["gh", "api", *args], capture_output=True, text=True)
        if run.returncode == 0:
            return json.loads(run.stdout)
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"gh api {' '.join(args)} failed: {run.stderr.strip()}")


def search_slice(start: datetime.datetime, end: datetime.datetime) -> list[dict]:
    """Every failed unmerged PR created in [start, end), halving the window while it exceeds the search cap."""
    stamp = "%Y-%m-%dT%H:%M:%SZ"
    query = f"repo:{REPO} is:pr is:unmerged status:failure created:{start.strftime(stamp)}..{end.strftime(stamp)}"
    items, page = [], 1
    while True:
        time.sleep(SEARCH_INTERVAL_SECONDS)
        result = gh("-X", "GET", "search/issues", "-f", f"q={query}", "-F", "per_page=100", "-F", f"page={page}")
        if page == 1 and result["total_count"] >= SEARCH_CAP:
            middle = start + (end - start) / 2
            return search_slice(start, middle) + search_slice(middle, end)
        items += result["items"]
        if len(result["items"]) < 100:
            return items
        page += 1


def first_proof_adds(oma_dir: Path) -> dict[str, tuple[int, str, str]]:
    """`{problem id: (PR, commit date, merge commit)}` for the merge on main that first added each proof file."""
    log = subprocess.run(
        [
            "git",
            "log",
            "--first-parent",
            "--diff-merges=first-parent",
            "--reverse",
            "--diff-filter=A",
            "--name-only",
            "--format=@%s%x09%cI%x09%H",
            "main",
            "--",
            "proofs/",
        ],
        cwd=oma_dir,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    adds: dict[str, tuple[int, str, str]] = {}
    pr, date, sha = None, "", ""
    for line in log.splitlines():
        if line.startswith("@"):
            subject, date, sha = line[1:].rsplit("\t", 2)
            match = PR_SUFFIX.search(subject)
            pr = int(match.group(1)) if match else None
        elif (path := PROOF_PATH.match(line)) and pr is not None:
            adds.setdefault(path.group(1), (pr, date, sha))
    return adds


def pr_metadata(numbers: list[int]) -> dict[int, tuple[str, str]]:
    """`{PR: (author login, created at)}`, read in GraphQL batches of aliased lookups."""
    owner, name = REPO.split("/")
    out = {}
    for i in range(0, len(numbers), AUTHOR_BATCH):
        chunk = numbers[i : i + AUTHOR_BATCH]
        fields = " ".join(f"p{n}: pullRequest(number: {n}) {{ author {{ login }} createdAt }}" for n in chunk)
        query = f'query={{ repository(owner: "{owner}", name: "{name}") {{ {fields} }} }}'
        # A number GitHub cannot resolve fails the call but leaves the others' nodes in its partial data.
        run = subprocess.run(["gh", "api", "graphql", "-f", query], capture_output=True, text=True)
        try:
            nodes = json.loads(run.stdout)["data"]["repository"]
        except (json.JSONDecodeError, KeyError, TypeError):
            nodes = gh("graphql", "-f", query)["data"]["repository"]
        for n in chunk:
            node = nodes.get(f"p{n}")
            out[n] = ((node["author"] or {}).get("login", "ghost"), node["createdAt"]) if node else ("unknown", "")
    return out


def find_batch_proof_ids(number: int) -> list[str] | None:
    """The proof ids a batch PR's file list names, or None when GitHub will not serve the list."""
    try:
        files = gh("-X", "GET", f"repos/{REPO}/pulls/{number}/files", "-F", "per_page=100")
    except RuntimeError:
        return None
    return [m.group(1) for f in files if (m := PROOF_PATH.match(f["filename"]))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--oma", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--failed-cache", type=Path, help="JSONL of the search results, reused when present")
    parser.add_argument("--since", default="2026-11-20T00:00:00Z")
    args = parser.parse_args()

    if args.failed_cache and args.failed_cache.exists():
        failed = [json.loads(line) for line in args.failed_cache.open()]
    else:
        start = datetime.datetime.fromisoformat(args.since.replace("Z", "+00:00"))
        failed = search_slice(start, datetime.datetime.now(datetime.UTC))
        failed = list({item["number"]: item for item in failed}.values())
        if args.failed_cache:
            args.failed_cache.write_text("".join(json.dumps(item) + "\n" for item in failed))
    print(f"{len(failed)} failed unmerged PRs", flush=True)

    adds = first_proof_adds(args.oma)
    print(f"{len(adds)} proof files added on main", flush=True)

    rejected: dict[str, list[dict]] = {}
    batches = unreadable = 0
    for item in failed:
        title = item["title"]
        if BATCH_TITLE.match(title):
            batches += 1
            ids = find_batch_proof_ids(item["number"])
            if ids is None:
                unreadable += 1
                continue
        else:
            ids = [TITLE_TAG.sub("", title).strip()]
        for problem_id in ids:
            if problem_id in adds and adds[problem_id][0] != item["number"]:
                rejected.setdefault(problem_id, []).append(item)
    print(f"{batches} batch PRs ({unreadable} file lists unreadable); {len(rejected)} ids paired", flush=True)

    meta = pr_metadata(sorted({adds[problem_id][0] for problem_id in rejected}))
    with args.out.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "problem_id",
                "artifact_type",
                "failed_pr_numbers",
                "failed_created",
                "failed_authors",
                "accepted_pr",
                "accepted_created",
                "accepted_merged",
                "accepted_author",
            ]
        )
        for problem_id, items in sorted(rejected.items()):
            items.sort(key=lambda item: item["created_at"])
            accepted, merged, _ = adds[problem_id]
            author, created = meta[accepted]
            writer.writerow(
                [
                    problem_id,
                    "proofs",
                    " ".join(str(item["number"]) for item in items),
                    " ".join(item["created_at"] for item in items),
                    " ".join((item["user"] or {}).get("login", "ghost") for item in items),
                    accepted,
                    created,
                    merged,
                    author,
                ]
            )


if __name__ == "__main__":
    main()
