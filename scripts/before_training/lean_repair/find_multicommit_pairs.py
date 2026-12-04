"""Candidate repair pairs from merged open-math-agents PRs with several commits: an earlier version of a proof file
and the version the PR merged.

Main merges each PR with a merge commit whose second parent is the PR head, so a blobless checkout already holds
every merged PR's commits: they are the commits reached from the second parent along first parents before main's
own first-parent chain. A candidate is kept only if the earlier text differs from the merged one; whether the
earlier text failed to compile is decided by `collect_real_repairs.py --multi-commit`.

    python scripts/before_training/lean_repair/find_multicommit_pairs.py --oma <blobless checkout> --out multi.jsonl
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

PR_SUFFIX = re.compile(r"\(#(\d+)\)$")
PROOF_PATH = re.compile(r"^proofs/(.+)\.lean$")
FETCH_CHUNK = 200


def git(oma_dir: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=oma_dir, capture_output=True, text=True, check=True).stdout


def merged_proof_prs(oma_dir: Path) -> list[dict]:
    """Main's first-parent merges that add or change proof files: merge commit, both parents, PR and proof paths."""
    log = git(
        oma_dir,
        "log",
        "--first-parent",
        "--diff-merges=first-parent",
        "--merges",
        "--name-status",
        "--format=@%H %P%x09%s",
        "main",
        "--",
        "proofs/",
    )
    prs, current = [], None
    for line in log.splitlines():
        if line.startswith("@"):
            shas, subject = line[1:].split("\t", 1)
            merge, first, second = shas.split()[:3]
            match = PR_SUFFIX.search(subject)
            current = {
                "merge": merge,
                "first": first,
                "second": second,
                "pr": int(match.group(1)) if match else None,
                "paths": [],
            }
            prs.append(current)
        elif line and current is not None:
            status, *paths = line.split("\t")
            if status[0] in "AM" and PROOF_PATH.match(paths[-1]):
                current["paths"].append(paths[-1])
    return [pr for pr in prs if pr["paths"] and pr["pr"] is not None]


def pr_commits(main_chain: set[str], parents: dict[str, list[str]], head: str) -> list[str]:
    """The PR's commits, oldest first: first parents from `head` until main's first-parent chain."""
    commits = []
    while head not in main_chain and head in parents:
        commits.append(head)
        head = parents[head][0] if parents[head] else ""
    return commits[::-1]


def blob_oid(oma_dir: Path, commit: str, path: str) -> str | None:
    entry = git(oma_dir, "ls-tree", commit, path).split()
    return entry[2] if len(entry) == 4 and entry[1] == "blob" else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--oma", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    main_chain = set(git(args.oma, "rev-list", "--first-parent", "main").split())
    parents = {}
    for line in git(args.oma, "log", "--format=%H %P", "main").splitlines():
        sha, *rest = line.split()
        parents[sha] = rest
    prs = merged_proof_prs(args.oma)
    print(f"{len(prs)} merged PRs touch proofs/", flush=True)

    candidates, multi = [], 0
    for pr in prs:
        commits = pr_commits(main_chain, parents, pr["second"])
        if len(commits) < 2:
            continue
        multi += 1
        for path in pr["paths"]:
            final = blob_oid(args.oma, pr["merge"], path)
            seen = {final}
            for index, commit in enumerate(commits[:-1]):
                earlier = blob_oid(args.oma, commit, path)
                if earlier is None or earlier in seen:
                    continue
                seen.add(earlier)
                candidates.append(
                    {
                        "problem_id": PROOF_PATH.match(path).group(1),
                        "pr": pr["pr"],
                        "commits": len(commits),
                        "commit_index": index,
                        "rejected_commit": commit,
                        "rejected_oid": earlier,
                        "accepted_oid": final,
                    }
                )
    print(
        f"{multi} of them have 2+ commits; {len(candidates)} earlier proof versions differ from the merged one",
        flush=True,
    )

    oids = sorted({c[key] for c in candidates for key in ("rejected_oid", "accepted_oid") if c[key]})
    for i in range(0, len(oids), FETCH_CHUNK):
        git(args.oma, "fetch", "-q", "--no-tags", "--filter=blob:none", "origin", *oids[i : i + FETCH_CHUNK])
    with args.out.open("w") as out:
        for c in candidates:
            if c["accepted_oid"] is None:
                continue
            c["incorrect_proof"] = git(args.oma, "cat-file", "blob", c.pop("rejected_oid"))
            c["correct_proof"] = git(args.oma, "cat-file", "blob", c.pop("accepted_oid"))
            out.write(json.dumps(c, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
