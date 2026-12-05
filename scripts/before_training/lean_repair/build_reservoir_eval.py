"""The `reservoir` eval slice: mutants of theorems from licensed Reservoir repos on Lean 4.33, never used in training.

`sources` cuts each sampled file at one tactic-proved theorem renamed `OMA.solution` (read-only GitHub, no Lean);
`modal_mutants.py` mutates and checks them; `filter` keeps mutants edited inside that theorem and drops any close to
a text training or eval v0 can read; `select` caps them per theorem and per repo into eval v0's schema.

    python scripts/before_training/lean_repair/build_reservoir_eval.py sources --repos gh_filter.jsonl --out src.jsonl
    python scripts/before_training/lean_repair/build_reservoir_eval.py filter --mutants <modal job out dir> \
        --sources src.jsonl --oma <checkout> --fc <workspace> --sft-rows <dir> --eval-v0 eval.jsonl.gz --out cand.jsonl
    python scripts/before_training/lean_repair/build_reservoir_eval.py select --candidates cand.jsonl \
        --out ~/lean-repair/eval/reservoir_v0
"""

import argparse
import base64
import collections
import gzip
import json
import random
import re
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import assemble_eval
import oma_corpus
import problem_ids

THEOREM = "OMA.solution"
SOURCE = "reservoir-4.33"
# Repos whose files training already reads, or that only vendor another project.
EXCLUDED_REPOS = frozenset(
    {
        "google-deepmind/formal-conjectures",
        "AxiomMath/PrimeGapsLib",
        "SAIRcompetition/equational-theories-lean-stage2",
        "leanprover-community/LeanProject",
    }
)
LIBRARY_IMPORT = re.compile(r"^(Mathlib|Batteries|Aesop|Qq|Plausible|ProofWidgets|Init|Std|Lean)(\.|$)")
IMPORT = re.compile(r"^import\s+(\S+)\s*$")
DECLARATION = re.compile(r"^((?:@\[[^\]]*\]\s*)?(?:(?:private|protected|nonrec)\s+)*)(theorem|lemma)\s+([^\s:(\[{]+)")
SOLUTION = re.compile(r"^(?:theorem|lemma)\s+OMA\.solution\b.*?:=", re.M | re.S)
PROOF_LINES = (3, 40)
MAX_HEAD_LINES = 15
ATTRIBUTION = ("repo", "commit", "path", "decl", "licence")


def find_targets(text: str, max_chars: int) -> list[tuple[str, str]]:
    """(name, prefix) for each tactic-proved theorem the file could end at, renamed `OMA.solution`.

    Only files importing nothing beyond Mathlib and its dependencies, with no `sorry`, qualify; a theorem's proof
    takes 3 to 40 lines and never names the theorem itself.
    """
    lines = text.split("\n")
    imports = [m.group(1) for m in map(IMPORT.match, lines) if m]
    if not imports or not all(map(LIBRARY_IMPORT.match, imports)) or "sorry" in text or "admit" in text:
        return []
    targets = []
    for i, line in enumerate(lines):
        match = DECLARATION.match(line)
        if not match:
            continue
        end = i + 1
        while end < len(lines) and (not lines[end].strip() or lines[end][0] in " \t)" or lines[end].startswith("--")):
            end += 1
        head, by, proof = "\n".join(lines[i:end]).rstrip().partition(":= by")
        name = match.group(3)
        short = re.escape(name.rsplit(".", 1)[-1])
        if not by or not PROOF_LINES[0] <= len(proof.strip().split("\n")) <= PROOF_LINES[1]:
            continue
        if len(head.split("\n")) > MAX_HEAD_LINES or "termination_by" in proof:
            continue
        if re.search(rf"(?<![\w.']){short}(?![\w'])", proof):
            continue
        renamed = DECLARATION.sub(lambda m: f"{m.group(1)}{m.group(2)} {THEOREM}", line, count=1)
        prefix = "\n".join([*lines[:i], renamed, *lines[i + 1 : end]]).rstrip() + "\n"
        if len(prefix) <= max_chars:
            targets.append((name, prefix))
    return targets


def sources(args: argparse.Namespace) -> None:
    token = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=True).stdout.strip()

    def get(path: str) -> dict:
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
        with urllib.request.urlopen(
            urllib.request.Request(f"https://api.github.com/{path}", headers=headers), timeout=60
        ) as r:
            return json.load(r)

    def repo_sources(record: dict) -> tuple[str, int, list[dict]]:
        repo, rng = record["repo"], random.Random(record["repo"])
        commit = get(f"repos/{repo}/commits/{get(f'repos/{repo}')['default_branch']}")["sha"]
        files = [
            entry
            for entry in get(f"repos/{repo}/git/trees/{commit}?recursive=1")["tree"]
            if entry["type"] == "blob"
            and entry["path"].endswith(".lean")
            and not entry["path"].startswith((".lake/", "lake-packages/"))
            and entry.get("size", 0) < args.max_file_bytes
        ]
        rng.shuffle(files)
        picked = []
        for entry in files[: args.files_per_repo]:
            blob = get(f"repos/{repo}/git/blobs/{entry['sha']}")["content"]
            targets = find_targets(base64.b64decode(blob).decode("utf-8", "replace"), args.max_chars)
            if targets:
                name, prefix = rng.choice(targets)
                picked.append(
                    {
                        "problem_id": f"rsv:{repo}:{entry['path']}:{name}",
                        "group": f"rsv:{repo}",
                        "text": prefix,
                        "repo": repo,
                        "commit": commit,
                        "path": entry["path"],
                        "decl": name,
                        "licence": record["licence"],
                    }
                )
            if len(picked) >= args.sources_per_repo:
                break
        return repo, len(files), picked

    records = [json.loads(line) for line in args.repos.open()]
    repos = [
        r
        for r in records
        if r.get("status") == "kept"
        and r["toolchains"]
        and (r["toolchains"][-1]["toolchain"] or "").startswith(args.toolchain)
        and r["repo"] not in EXCLUDED_REPOS
    ]
    with args.out.open("w") as out, ThreadPoolExecutor(args.workers) as pool:
        for repo, file_count, picked in pool.map(repo_sources, repos):
            print(f"{repo}: {file_count} lean files, {len(picked)} sources", flush=True)
            for row in picked:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")


def edit_inside_target(row: dict) -> bool:
    """Whether the mutant's first differing character lies at or after `OMA.solution`."""
    correct, broken = row["correct_proof"], row["incorrect_proof"]
    first = next(
        (k for k, (a, b) in enumerate(zip(correct, broken, strict=False)) if a != b), min(map(len, (correct, broken)))
    )
    return first >= correct.index(THEOREM)


def readable_texts(args: argparse.Namespace):
    """(label, text) for all of open-math-agents and formal-conjectures (held-out groups included), every SFT row
    file and eval v0: anything an eval item must not repeat."""
    catalog = problem_ids.Catalog(args.oma / "data" / "catalog.json")
    yield from assemble_eval.training_texts(args.oma, args.fc, catalog, set(), [])
    for path in sorted(args.sft_rows.rglob("*.jsonl")):
        for line in path.open():
            yield f"sft:{path.name}", line
    with gzip.open(args.eval_v0, "rt") as f:
        for line in f:
            yield "eval-v0", json.loads(line)["correct_proof"]


def filter_candidates(args: argparse.Namespace) -> None:
    provenance = {(row := json.loads(line))["problem_id"]: row for line in args.sources.open()}
    rows = [json.loads(line) for path in sorted(args.mutants.glob("*.jsonl")) for line in path.open()]
    kept = [r for r in rows if r.get("verdict") == "kept"]
    inside = [
        {**r, "source": SOURCE, **{k: provenance[r["problem_id"]][k] for k in ATTRIBUTION}}
        for r in kept
        if edit_inside_target(r)
    ]
    proof_shingles = [assemble_eval.shingles(r["correct_proof"]) for r in inside]
    frequency = collections.Counter(h for s in proof_shingles for h in s)
    common = {h for h, n in frequency.items() if n > assemble_eval.COMMON_SHARE * len(inside)}
    lookup = collections.defaultdict(list)
    for i, shingle_set in enumerate(proof_shingles):
        for h in shingle_set - common:
            lookup[h].append(i)
    exact = {oma_corpus.sha256(assemble_eval.normalise(r["correct_proof"])): i for i, r in enumerate(inside)}
    best: dict[int, tuple[float, str]] = {}
    duplicates, scanned = set(), collections.Counter()
    for label, text in readable_texts(args):
        scanned[label.split(":")[0]] += 1
        if (i := exact.get(oma_corpus.sha256(assemble_eval.normalise(text)))) is not None:
            duplicates.add(i)
        for i, n in collections.Counter(i for h in assemble_eval.shingles(text) for i in lookup.get(h, ())).items():
            share = n / max(len(proof_shingles[i] - common), 1)
            if share > best.get(i, (0.0, ""))[0]:
                best[i] = (share, label)
    selected, dropped = [], collections.Counter()
    for i, row in enumerate(inside):
        share, label = best.get(i, (0.0, ""))
        if i in duplicates:
            dropped["exact"] += 1
        elif share >= args.containment:
            dropped[f"near:{label.split(':')[0]}"] += 1
        else:
            selected.append({**row, "max_proof_containment": round(share, 3)})
    with args.out.open("w") as out:
        for row in selected:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "verdicts": {
            f"{k}:{v}": n for (k, v), n in collections.Counter((r["kind"], r["verdict"]) for r in rows).items()
        },
        "kept_mutants": len(kept),
        "inside_target": len(inside),
        "scanned": dict(scanned),
        "dropped": dict(dropped),
        "candidates": len(selected),
    }
    print(json.dumps(summary), flush=True)


def statement_of(text: str) -> str:
    """The file up to `OMA.solution`'s `:=`, closed with `sorry`."""
    found = list(SOLUTION.finditer(text))
    if not found:
        raise ValueError(f"no `theorem {THEOREM}` in a candidate's correct_proof")
    return text[: found[-1].end()] + " sorry\n"


def select(args: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in args.candidates.open()]
    random.Random(args.seed).shuffle(rows)
    rows.sort(key=lambda row: row["error_type"] != "rename")  # the scarcest type goes first
    per_theorem, per_repo, selected = collections.Counter(), collections.Counter(), []
    for row in rows:
        theorem = (row["repo"], row["path"], row["decl"])
        if per_theorem[theorem] >= args.per_theorem or per_repo[row["repo"]] >= args.per_repo:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    pick = commands.add_parser("sources", help="cut sampled repo files at one theorem each")
    pick.add_argument(
        "--repos", type=Path, required=True, help="Reservoir filter output (status, toolchains, licence)"
    )
    pick.add_argument("--out", type=Path, required=True)
    pick.add_argument("--toolchain", default="4.33", help="the newest toolchain a repo must be on")
    pick.add_argument("--files-per-repo", type=int, default=120)
    pick.add_argument("--sources-per-repo", type=int, default=12)
    pick.add_argument("--max-file-bytes", type=int, default=200_000)
    pick.add_argument("--max-chars", type=int, default=8000)
    pick.add_argument("--workers", type=int, default=6)
    screen = commands.add_parser("filter", help="keep mutants inside the target with no near-duplicate")
    screen.add_argument("--mutants", type=Path, required=True, help="the modal_mutants.py job's shard JSONL dir")
    screen.add_argument("--sources", type=Path, required=True)
    screen.add_argument("--oma", type=Path, required=True)
    screen.add_argument("--fc", type=Path, required=True)
    screen.add_argument("--sft-rows", type=Path, required=True)
    screen.add_argument("--eval-v0", type=Path, required=True)
    screen.add_argument("--containment", type=float, default=0.8)
    screen.add_argument("--out", type=Path, required=True)
    cap = commands.add_parser("select", help="cap per theorem and per repo into eval v0's schema")
    cap.add_argument("--candidates", type=Path, required=True)
    cap.add_argument("--out", type=Path, required=True)
    cap.add_argument("--per-theorem", type=int, default=2)
    cap.add_argument("--per-repo", type=int, default=12)
    cap.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    {"sources": sources, "filter": filter_candidates, "select": select}[args.command](args)


if __name__ == "__main__":
    main()
