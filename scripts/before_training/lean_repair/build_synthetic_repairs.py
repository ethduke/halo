"""Synthetic repair rows: APRIL-style mutants of held-out or training proofs that fail to compile, with goal state.

Each source proof is compiled first and must pass (no error, standard axioms only, inside the time limit); its
tactic list then seeds theorem- and tactic-substitution mutants (`mutations.py`), and a mutant is kept when it
fails with an error-severity message. A mutant that times out or still compiles is dropped. `--split heldout` reads
the proofs `--heldout` lists; `--split train` reads every proof whose source-problem group is not held out.

    python scripts/before_training/lean_repair/build_synthetic_repairs.py --split heldout \
        --heldout competition/lean_repair/heldout_ids.jsonl \
        --oma <checkout> --fc <formal-conjectures workspace> --repl <repl binary> --out synthetic_repairs.jsonl
"""

import argparse
import json
import random
from pathlib import Path

import check_pool
import lean_check
import mutations
import oma_corpus
import problem_ids

NAMES_PROGRAM = """
open Lean in
#eval show CoreM Unit from do
  let env ← getEnv
  let mut out : Array String := #[]
  for (name, info) in env.constants.map₁.toList do
    if info matches .thmInfo _ then
      if !name.isInternal then
        if let some idx := env.getModuleIdxFor? name then
          if (`Mathlib).isPrefixOf env.header.moduleNames[idx.toNat]! then
            out := out.push name.toString
  IO.FS.writeFile "{path}" ("\\n".intercalate (out.qsort (· < ·)).toList)
"""


def load_theorem_names(session: lean_check.ReplSession, cache: Path) -> list[str]:
    """Every non-internal Mathlib theorem name, dumped once from a REPL environment and cached as text."""
    if not cache.exists():
        result = session.check(
            "import Mathlib\n" + NAMES_PROGRAM.replace("{path}", str(cache.resolve())), timeout=1800
        )
        if result.errors or result.fault or result.timed_out or not cache.exists():
            raise RuntimeError(f"could not dump Mathlib theorem names: {result.errors or result.fault or 'timeout'}")
    return cache.read_text().split("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", choices=("heldout", "train"), required=True)
    parser.add_argument("--heldout", type=Path, required=True, help="held-out ids; train mode excludes their groups")
    parser.add_argument("--oma", type=Path, required=True)
    parser.add_argument("--fc", type=Path, required=True)
    parser.add_argument("--repl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--names-cache", type=Path, required=True, help="text file of Mathlib theorem names")
    parser.add_argument("--max-code-lines", type=int, default=150)
    parser.add_argument("--max-chars", type=int, default=8000)
    parser.add_argument("--max-sources", type=int, default=600)
    parser.add_argument("--per-type", type=int, default=3, help="mutants tried per source and mutation type")
    parser.add_argument("--keep-per-type", type=int, default=2, help="failing mutants kept per source and type")
    parser.add_argument("--source-timeout", type=float, default=120)
    parser.add_argument("--mutant-timeout", type=float, default=60)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--memory-limit-mb", type=float, default=6000, help="cap on each REPL's phys_footprint")
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()

    held = [json.loads(line) for line in args.heldout.open()]
    proofs = oma_corpus.load(args.oma, "proofs")
    if args.split == "heldout":
        sources = [
            (row["group"], proofs[row["id"]]) for row in held if row["type"] == "proofs" and row["id"] in proofs
        ]
    else:
        catalog = problem_ids.Catalog(args.oma / "data" / "catalog.json")
        held_groups = {row["group"] for row in held}
        sources = [
            (group, lean_file)
            for problem_id, lean_file in sorted(proofs.items())
            if (group := catalog.group_key(problem_id)) not in held_groups
        ]
    sources = [
        (group, f)
        for group, f in sources
        if f.code_lines <= args.max_code_lines and len(f.text) <= args.max_chars and f.main_theorem
    ]
    rng = random.Random(args.seed)
    rng.shuffle(sources)
    sources = sources[: args.max_sources]
    print(f"{len(sources)} source proofs", flush=True)

    done = set()
    if args.out.exists():
        done = {json.loads(line)["problem_id"] for line in args.out.open()}
    lean_check.reject_over_budget(args.workers, args.memory_limit_mb)
    workspace = lean_check.LeanWorkspace(args.fc, args.oma, args.repl, args.memory_limit_mb)
    workspace.stage()
    names_session = lean_check.ReplSession(workspace)
    index = mutations.NameIndex(load_theorem_names(names_session, args.names_cache))
    names_session.close()

    def handle(session: lean_check.ReplSession, group: str, items: list) -> list:
        rows = []
        for lean_file in items:
            source = lean_file.text
            base = session.check(source, theorem=lean_file.main_theorem, timeout=args.source_timeout)
            status = {"problem_id": lean_file.problem_id, "group": group, "kind": "source"}
            if not base.accepted:
                rows.append({**status, "verdict": "source_fails", "fault": bool(base.fault or base.timed_out)})
                continue
            rows.append(
                {
                    **status,
                    "verdict": "source_ok",
                    "check_seconds": round(base.seconds, 1),
                    "repl_peak_mb": round(session.peak_footprint_mb),
                }
            )
            mutant_rng = random.Random(f"{args.seed}:{lean_file.problem_id}")
            candidates = mutations.theorem_substitutions(source, base.tactics, index, mutant_rng, args.per_type)
            candidates += mutations.tactic_substitutions(source, base.tactics, mutant_rng, args.per_type)
            kept: dict[str, int] = {}
            for mutant in candidates:
                if kept.get(mutant["error_type"], 0) >= args.keep_per_type:
                    continue
                result = session.check(mutant["incorrect_proof"], timeout=args.mutant_timeout)
                if result.timed_out or result.fault or not result.errors:
                    rows.append(
                        {
                            **status,
                            "kind": "mutant",
                            "error_type": mutant["error_type"],
                            "verdict": "timeout" if result.timed_out else "compiles" if not result.fault else "fault",
                        }
                    )
                    continue
                kept[mutant["error_type"]] = kept.get(mutant["error_type"], 0) + 1
                rows.append(
                    {
                        **status,
                        "kind": "mutant",
                        "verdict": "kept",
                        **mutant,
                        "correct_proof": source,
                        **lean_check.error_record(mutant["incorrect_proof"], result),
                        "error_count": len(result.errors),
                        "check_seconds": round(base.seconds + result.seconds, 1),
                    }
                )
        return rows

    groups: dict[tuple, list] = {}
    for group, lean_file in sources:
        if lean_file.problem_id not in done:
            groups.setdefault((lean_check.split_header(lean_file.text)[0], group), []).append(lean_file)
    with args.out.open("a") as out:

        def on_done(key, rows: list) -> None:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()

        check_pool.run_grouped(
            workspace, ((k[1], v) for k, v in sorted(groups.items())), handle, args.workers, on_done
        )


if __name__ == "__main__":
    main()
