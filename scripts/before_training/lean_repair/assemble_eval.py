"""Assemble the Lean proof-repair eval: dedup the candidate rows against everything training can reach, then balance.

Training can reach every open-math-agents proof, statement and reduction outside the held-out groups, every
formal-conjectures file whose problem is not held out, and the PR proofs fetched for real repair pairs outside the
held-out groups. A row is dropped as an exact duplicate when its normalised correct or incorrect proof, or its
statement, equals a training text, and as a near duplicate when one training text holds at least `--containment` of
its token 5-gram shingles. Rows are then sampled per `error_type` up to `--per-type`.

    python scripts/before_training/lean_repair/assemble_eval.py --oma <checkout> --fc <formal-conjectures checkout> \
        --heldout competition/lean_repair/heldout_ids.jsonl --candidates real.jsonl synthetic.jsonl \
        --out competition/lean_repair
"""

import argparse
import collections
import gzip
import json
import random
import re
import subprocess
from pathlib import Path

import oma_corpus
import problem_ids

TOKEN = re.compile(r"[\w'.!?]+|[^\s\w]")
SHINGLE = 5
COMMON_SHARE = 0.05
SCHEMA = (
    "incorrect_proof",
    "correct_proof",
    "error",
    "line",
    "col",
    "line_at_error",
    "state_at_error",
    "error_type",
    "source",
    "src_hash",
    "statement",
    "theorem",
    "correct_name",
    "incorrect_name",
    "problem_id",
    "group",
    "origin",
    "rejected_pr",
    "accepted_pr",
    "same_author",
    "rejected_before_accepted",
    "error_count",
    "check_seconds",
)


def normalise(text: str) -> str:
    return " ".join(TOKEN.findall(oma_corpus.code_body(text)))


def shingles(text: str) -> set[int]:
    tokens = TOKEN.findall(oma_corpus.code_body(text))
    return {hash(tuple(tokens[i : i + SHINGLE])) for i in range(max(len(tokens) - SHINGLE + 1, 1))}


def statement_text(oma_dir: Path, fc_dir: Path, catalog: problem_ids.Catalog, problem_id: str) -> str:
    """The statement a proof proves: its reduction step's file, its OMA statement, or its formal-conjectures file."""
    root = problem_ids.root_id(problem_id)
    if root != problem_id:
        reduction = oma_dir / "reductions" / f"{problem_id.rsplit('.H', 1)[0]}.lean"
        if reduction.exists():
            return reduction.read_text()
    statement = oma_dir / "statements" / f"{root}.lean"
    if statement.exists():
        return statement.read_text()
    entry = catalog.find_entry(root)
    return (fc_dir / entry["file"]).read_text() if entry else ""


def training_texts(oma_dir: Path, fc_dir: Path, catalog: problem_ids.Catalog, held: set[str], extra: list[dict]):
    """(label, text) for every text outside the held-out groups that a training pipeline could read."""
    for kind in oma_corpus.KINDS:
        for problem_id, lean_file in oma_corpus.load(oma_dir, kind).items():
            if catalog.group_key(problem_id) not in held:
                yield f"oma:{kind}/{problem_id}", lean_file.text
    file_groups = collections.defaultdict(set)
    for entry in catalog.problems.values():
        file_groups[entry["file"]].add(catalog.group_key(entry["id"]))
    for path in sorted((fc_dir / "FormalConjectures").rglob("*.lean")):
        rel = str(path.relative_to(fc_dir))
        if not file_groups.get(rel, set()) & held:
            yield f"fc:{rel}", path.read_text(errors="replace")
    for row in extra:
        if row["group"] not in held:
            for field in ("incorrect_proof", "correct_proof"):
                if row.get(field):
                    yield f"pr:{row['rejected_pr']}/{field}", row[field]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--oma", type=Path, required=True)
    parser.add_argument("--fc", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--containment", type=float, default=0.8)
    parser.add_argument("--per-type", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()

    catalog = problem_ids.Catalog(args.oma / "data" / "catalog.json")
    held = {json.loads(line)["group"] for line in args.heldout.open()}
    candidates, extra = [], []
    for path in args.candidates:
        for line in path.open():
            row = json.loads(line)
            if "rejected_pr" in row and row.get("verdict") == "kept" and row["group"] not in held:
                extra.append(row)
            if row.get("verdict") == "kept" and row["group"] in held:
                row["origin"] = "pr_repair" if "rejected_pr" in row else "mutation"
                row.setdefault("error_type", "real")
                candidates.append(row)
    for row in candidates:
        row["statement"] = statement_text(args.oma, args.fc, catalog, row["problem_id"])
        row["theorem"] = oma_corpus.LeanFile("", "", Path(), row["correct_proof"]).main_theorem
        row["source"] = "open-math-agents"
        row["src_hash"] = oma_corpus.sha256(row["correct_proof"])

    exact = collections.defaultdict(list)
    for i, row in enumerate(candidates):
        for field in ("correct_proof", "incorrect_proof", "statement"):
            if row[field]:
                exact[oma_corpus.sha256(normalise(row[field]))].append((i, field))
    row_shingles = [shingles(row["correct_proof"]) | shingles(row["incorrect_proof"]) for row in candidates]
    statement_shingles = [shingles(row["statement"]) if row["statement"] else set() for row in candidates]
    frequency = collections.Counter(h for s in row_shingles for h in s)
    common = {h for h, n in frequency.items() if n > COMMON_SHARE * len(candidates)}
    lookup = collections.defaultdict(list)
    for i, s in enumerate(row_shingles):
        for h in s - common:
            lookup[h].append(("proof", i))
    for i, s in enumerate(statement_shingles):
        for h in s - common:
            lookup[h].append(("statement", i))

    best = {}
    exact_hits = collections.defaultdict(list)
    scanned = collections.Counter()
    for label, text in training_texts(args.oma, args.fc, catalog, held, extra):
        scanned[label.split(":")[0]] += 1
        for i, field in exact.get(oma_corpus.sha256(normalise(text)), ()):
            exact_hits[i].append(f"{field}={label}")
        counts = collections.Counter(key for h in shingles(text) for key in lookup.get(h, ()))
        for (what, i), n in counts.items():
            size = len((row_shingles if what == "proof" else statement_shingles)[i] - common)
            share = n / size if size else 0.0
            if share > best.get((what, i), (0.0, ""))[0]:
                best[(what, i)] = (share, label)

    kept, dropped = [], collections.Counter()
    for i, row in enumerate(candidates):
        proof_share, proof_label = best.get(("proof", i), (0.0, ""))
        statement_share, statement_label = best.get(("statement", i), (0.0, ""))
        row["max_proof_containment"] = round(proof_share, 3)
        row["max_statement_containment"] = round(statement_share, 3)
        if exact_hits.get(i):
            dropped["exact"] += 1
        elif proof_share >= args.containment:
            dropped["near_proof"] += 1
        elif statement_share >= args.containment:
            dropped["near_statement"] += 1
        else:
            kept.append(row)
            continue
        row["dup_of"] = exact_hits.get(i) or [proof_label if proof_share >= args.containment else statement_label]

    rng = random.Random(args.seed)
    by_type = collections.defaultdict(list)
    for row in kept:
        by_type[row["error_type"]].append(row)
    selected = []
    for error_type in sorted(by_type):
        rows = sorted(by_type[error_type], key=lambda r: (r["problem_id"], r["incorrect_proof"]))
        rng.shuffle(rows)
        selected += rows[: args.per_type]
    selected.sort(key=lambda r: (r["error_type"], r["problem_id"], r["line"]))

    args.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out / "eval.jsonl.gz", "wt") as f:
        for n, row in enumerate(selected):
            f.write(json.dumps({"id": n, **{k: row.get(k) for k in SCHEMA}}, ensure_ascii=False) + "\n")
    oma_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=args.oma, capture_output=True, text=True, check=True)
    report = {
        "oma_commit": oma_commit.stdout.strip(),
        "candidates": len(candidates),
        "dropped": dict(dropped),
        "containment_threshold": args.containment,
        "shingle_tokens": SHINGLE,
        "common_shingle_share": COMMON_SHARE,
        "training_texts_scanned": dict(scanned),
        "selected": len(selected),
        "selected_by_type": dict(collections.Counter(r["error_type"] for r in selected)),
        "selected_by_origin": dict(collections.Counter(r["origin"] for r in selected)),
        "selected_groups": len({r["group"] for r in selected}),
        "selected_source_proofs": len({r["problem_id"] for r in selected}),
        "proof_containment_histogram": dict(
            sorted(collections.Counter(min(int(r["max_proof_containment"] * 10), 9) / 10 for r in candidates).items())
        ),
        "statement_containment_histogram": dict(
            sorted(
                collections.Counter(min(int(r["max_statement_containment"] * 10), 9) / 10 for r in candidates).items()
            )
        ),
        "check_seconds_total": round(sum(r.get("check_seconds") or 0 for r in selected), 1),
        "dropped_rows": [
            {"problem_id": r["problem_id"], "error_type": r["error_type"], "dup_of": r["dup_of"][:3]}
            for r in candidates
            if "dup_of" in r
        ],
    }
    (args.out / "dedup_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "dropped_rows"}, indent=1))


if __name__ == "__main__":
    main()
