"""Choose the source problems held out for the Lean proof-repair eval, stratified by family, catalog kind and length.

The unit is the source-problem group (`problem_ids.Catalog.group_key`): an upstream statement, its OMA-native twin
and every reduction step under either stay on one side. Writes the held-out group keys (the rule training applies
to any id) and the snapshot's held-out ids of proofs, statements and reductions.

    python scripts/before_training/lean_repair/build_heldout_split.py --oma <open-math-agents checkout> \
        --out competition/lean_repair [--force-groups <file of group keys>]
"""

import argparse
import collections
import json
import random
from pathlib import Path

import oma_corpus
import problem_ids

LENGTH_BUCKETS = (25, 100, 400)


def length_bucket(code_lines: int | None) -> str:
    if code_lines is None:
        return "no_proof"
    for bound in LENGTH_BUCKETS:
        if code_lines <= bound:
            return f"<={bound}"
    return f">{LENGTH_BUCKETS[-1]}"


def build_groups(oma_dir: Path, catalog: problem_ids.Catalog) -> dict[str, dict]:
    groups: dict[str, dict] = collections.defaultdict(lambda: {kind: [] for kind in oma_corpus.KINDS})
    proof_lines = {}
    for kind in oma_corpus.KINDS:
        for problem_id, lean_file in oma_corpus.load(oma_dir, kind).items():
            groups[catalog.group_key(problem_id)][kind].append(problem_id)
            if kind == "proofs":
                proof_lines[problem_id] = lean_file.code_lines
    for key, members in groups.items():
        lines = [proof_lines[p] for p in members["proofs"]]
        first = (members["proofs"] or members["statements"] or members["reductions"])[0]
        members["stratum"] = (
            problem_ids.family(first),
            catalog.kind(first),
            length_bucket(min(lines) if lines else None),
        )
        members["short_proofs"] = sum(n <= LENGTH_BUCKETS[1] for n in lines)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--oma", type=Path, required=True, help="open-math-agents checkout (proofs/ statements/ ...)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=0.04, help="share of eligible groups held out per stratum")
    parser.add_argument("--max-group-proofs", type=int, default=40, help="larger groups always stay in training")
    parser.add_argument("--force-groups", type=Path, help="group keys held out regardless of sampling")
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()

    catalog = problem_ids.Catalog(args.oma / "data" / "catalog.json")
    groups = build_groups(args.oma, catalog)
    forced = set(args.force_groups.read_text().split()) if args.force_groups else set()
    unknown = forced - groups.keys()
    if unknown:
        raise SystemExit(f"--force-groups names groups with no file in the checkout: {sorted(unknown)[:10]}")

    strata: dict[tuple, list[str]] = collections.defaultdict(list)
    for key in sorted(groups):
        if len(groups[key]["proofs"]) <= args.max_group_proofs and key not in forced:
            strata[groups[key]["stratum"]].append(key)
    rng = random.Random(args.seed)
    held = set(forced)
    for stratum in sorted(strata):
        keys = strata[stratum]
        quota = len(keys) * args.fraction
        take = int(quota) + (rng.random() < quota - int(quota))
        held.update(rng.sample(keys, take))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "heldout_groups.txt").write_text("".join(f"{k}\n" for k in sorted(held)))
    rows = [
        {"id": pid, "type": kind, "group": key}
        for key in sorted(held)
        for kind in oma_corpus.KINDS
        for pid in groups[key][kind]
    ]
    (args.out / "heldout_ids.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    summary = collections.Counter()
    for key in held:
        family, kind, bucket = groups[key]["stratum"]
        summary[("groups", family, kind, bucket)] += 1
    by_type = collections.Counter(r["type"] for r in rows)
    total = {kind: sum(len(g[kind]) for g in groups.values()) for kind in oma_corpus.KINDS}
    report = {
        "seed": args.seed,
        "fraction": args.fraction,
        "max_group_proofs": args.max_group_proofs,
        "groups_total": len(groups),
        "groups_eligible": sum(len(v) for v in strata.values()) + len(forced),
        "groups_held": len(held),
        "groups_forced": len(forced),
        "ids_held": dict(by_type),
        "ids_total": total,
        "short_proofs_held": sum(groups[k]["short_proofs"] for k in held),
        "held_by_stratum": {"/".join(k[1:]): v for k, v in sorted(summary.items())},
    }
    (args.out / "heldout_summary.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "held_by_stratum"}, indent=1))


if __name__ == "__main__":
    main()
