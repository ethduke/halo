"""The `reservoir` eval slice: kept mutants of licensed Reservoir repo theorems, capped per theorem and per repo.

Each candidate's source is a repo file prefix ending at one tactic-proved theorem renamed `OMA.solution`, so its
statement is that file with the theorem's proof replaced by `sorry`. Rows take eval v0's schema plus the repo, commit,
path, declaration and licence each item came from; rename mutants, the scarcest type, are taken first.

    python scripts/before_training/lean_repair/build_reservoir_eval.py --candidates candidates_dedup.jsonl \
        --out ~/lean-repair/eval/reservoir_v0
"""

import argparse
import collections
import gzip
import json
import random
import re
from pathlib import Path

import assemble_eval
import oma_corpus

THEOREM = "OMA.solution"
SOLUTION = re.compile(r"^(?:theorem|lemma)\s+OMA\.solution\b.*?:=", re.M | re.S)
ATTRIBUTION = ("repo", "commit", "path", "decl", "licence")


def statement_of(text: str) -> str:
    """The file up to `OMA.solution`'s `:=`, closed with `sorry`."""
    found = list(SOLUTION.finditer(text))
    if not found:
        raise ValueError(f"no `theorem {THEOREM}` in a candidate's correct_proof")
    return text[: found[-1].end()] + " sorry\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-theorem", type=int, default=2)
    parser.add_argument("--per-repo", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.candidates.open()]
    random.Random(args.seed).shuffle(rows)
    rows.sort(key=lambda row: row["error_type"] != "rename")
    per_theorem, per_repo, selected = collections.Counter(), collections.Counter(), []
    for row in rows:
        theorem = (row["repo"], row["path"], row["decl"])
        if row.get("verdict") != "kept" or per_theorem[theorem] >= args.per_theorem:
            continue
        if per_repo[row["repo"]] >= args.per_repo:
            continue
        per_theorem[theorem] += 1
        per_repo[row["repo"]] += 1
        selected.append(
            {
                **row,
                "statement": statement_of(row["correct_proof"]),
                "theorem": THEOREM,
                "src_hash": oma_corpus.sha256(row["correct_proof"]),
                "origin": "mutation",
            }
        )
    args.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out / "eval.jsonl.gz", "wt") as f:
        for n, row in enumerate(selected):
            fields = {k: row.get(k) for k in (*assemble_eval.SCHEMA, *ATTRIBUTION)}
            f.write(json.dumps({"id": n, **fields}, ensure_ascii=False) + "\n")
    summary = {
        "candidates": len(rows),
        "selected": len(selected),
        "caps": {"per_theorem": args.per_theorem, "per_repo": args.per_repo},
        "selected_by_type": dict(collections.Counter(r["error_type"] for r in selected)),
        "selected_by_repo": dict(per_repo.most_common()),
        "selected_by_licence": dict(collections.Counter(r["licence"] for r in selected)),
        "theorems": len(per_theorem),
        "max_proof_containment": max(r["max_proof_containment"] for r in selected),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
