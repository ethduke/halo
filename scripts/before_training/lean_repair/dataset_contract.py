"""Apply the dataset contract to Lean repair SFT row sets and their source pools: provenance on every row, and every
row that matches an eval item removed.

A row is matched against every eval text: the 194 APRIL scoring items (the 64 dev items among them, tagged apart),
reservoir_v0, the OMA eval slices and every open-math-agents file of the held-out groups (settled conjectures among
them). It is a hit when its group is held out, when a Lean block's normalised text equals an eval proof, when a
declared statement (binders and type, name ignored) equals or nearly equals an APRIL or reservoir_v0 target's
(STATEMENT_SIMILARITY), or when one eval text holds at least
`--containment` of the row's 5-gram shingles, or the row holds that share of an eval text's (shingles common to more
than 5% of eval texts ignored, texts under `--min-shingles` skipped). Filtered copies, the hits and a report go to
`--out`, with `split_manifest.json`; inputs are never written, and a kept row in an eval group or repo raises.

    python scripts/before_training/lean_repair/dataset_contract.py --out <dir> --provenance <provenance.json> \
        --row-sets <name>=<sft_rows.jsonl>... --pools <name>=<file.jsonl>... \
        --april-items <items.jsonl> --dev-ids <ids.txt> --reservoir <eval.jsonl.gz> --oma-eval <eval.jsonl.gz>... \
        --oma <checkout> --heldout-ids <heldout_ids.jsonl> --settled-groups <file> --heldout-groups <file>... \\
        --heldout-repos <file>...

`--provenance` maps each row `source` to its family, checker, statement and axiom checks, and each family to its
licence; an AxiomMath row takes the licence its broken record names (`--axiom-broken`).
"""

import argparse
import collections
import gzip
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from scripts.before_training.lean_repair import oma_corpus
from scripts.before_training.lean_repair.build_sft_rows import DECLARATION, LEAN_COMMENT, eval_group, load_group_lists
from scripts.before_training.lean_repair.oma_corpus import COMMON_SHARE, TOKEN, normalise, shingles

# The body of a fenced Lean block; the fence must end its line, so an inline "```lean```" opens nothing.
LEAN_BLOCK = re.compile(r"```(?:lean4?|Lean4?)?[ \t]*\n(.*?)```", re.DOTALL)
POOL_TEXT_FIELDS = (
    "incorrect_proof",
    "correct_proof",
    "content",
    "attempt1",
    "broken_proof",
    "fixed_proof",
    "decl_text",
    "statement",
)
HISTOGRAM_STEP = 0.1
# A row statement this similar (token SequenceMatcher ratio) to an eval target restates it with a symbol or a binder
# changed: `... > 5 * x` against `... ≥ 5 * x`, or one extra unused variable. Shorter statements match too easily.
STATEMENT_SIMILARITY = 0.9
STATEMENT_MIN_TOKENS = 8


def statements(text: str, names: frozenset[str] | None = None) -> set[str]:
    """Each declared theorem's binders and type, comments blanked and whitespace collapsed, its name left out; with
    `names`, only the theorems whose last name component is one of them. A term-mode `type_of%` target names a
    statement held in another file, so it is no statement of its own."""
    found = set()
    for m in DECLARATION.finditer(LEAN_COMMENT.sub(" ", text)):
        statement = " ".join(m.group(2).split())
        if statement and "type_of%" not in statement and (names is None or m.group(1).split(".")[-1] in names):
            found.add(statement)
    return found


def row_texts(row: dict) -> list[str]:
    """The Lean a row shows or trains: every fenced block of a chat row, else the pool record's text fields."""
    if "messages" in row:
        blocks = [b for m in row["messages"] for b in LEAN_BLOCK.findall(m.get("content") or "")]
        return blocks or [m["content"] for m in row["messages"][1:] if m.get("content")]
    texts = [row[k] for k in POOL_TEXT_FIELDS if isinstance(row.get(k), str) and row[k].strip()]
    return [b for t in texts for b in (LEAN_BLOCK.findall(t) or [t])]


class EvalIndex:
    """Every eval text with the eval sets it belongs to, indexed for exact, statement and shingle lookups."""

    def __init__(self, texts: list[tuple[str, frozenset[str], str, frozenset[str] | None]], min_shingles: int):
        self.labels = [label for label, *_ in texts]
        self.sets = [sets for _, sets, *_ in texts]
        self.exact = collections.defaultdict(set)
        self.statement = collections.defaultdict(set)
        for i, (_, _, text, targets) in enumerate(texts):
            self.exact[oma_corpus.sha256(normalise(text))].add(i)
            if targets:
                for s in statements(text, targets):
                    self.statement[s].add(i)
        self.targets = [
            (TOKEN.findall(s), ids)
            for s, ids in self.statement.items()
            if len(TOKEN.findall(s)) >= STATEMENT_MIN_TOKENS
        ]
        self._similar: dict[str, tuple[float, frozenset[int]]] = {}
        raw = [shingles(text) for _, _, text, _ in texts]
        frequency = collections.Counter(h for s in raw for h in s)
        self.common = {h for h, n in frequency.items() if n > COMMON_SHARE * len(texts)}
        self.shingles = [s - self.common for s in raw]
        self.lookup = collections.defaultdict(list)
        for i, s in enumerate(self.shingles):
            if len(s) >= min_shingles:
                for h in s:
                    self.lookup[h].append(i)
        self.min_shingles = min_shingles

    def similar(self, statement: str) -> tuple[float, frozenset[int]]:
        """The best token similarity of one statement to an eval target statement, and the eval texts stating it."""
        if statement not in self._similar:
            tokens = TOKEN.findall(statement)
            best = (0.0, frozenset())
            if len(tokens) >= STATEMENT_MIN_TOKENS:
                for target, ids in self.targets:
                    if 0.8 * len(target) <= len(tokens) <= 1.25 * len(target):
                        matcher = SequenceMatcher(None, tokens, target, autojunk=False)
                        if matcher.quick_ratio() > best[0] and (ratio := matcher.ratio()) > best[0]:
                            best = (ratio, frozenset(ids))
            self._similar[statement] = best
        return self._similar[statement]

    def match(self, texts: list[str]) -> dict:
        """Exact proof hits, statements equal or at least STATEMENT_SIMILARITY alike to an eval target (with the best
        ratio), and the best shingle containment in each direction with the eval text it names."""
        exact = sorted({i for t in texts for i in self.exact.get(oma_corpus.sha256(normalise(t)), ())})
        row_statements = {s for t in texts for s in statements(t)}
        stated = {i for s in row_statements for i in self.statement.get(s, ())}
        best_statement = max((self.similar(s) for s in row_statements), default=(0.0, frozenset()))
        if best_statement[0] >= STATEMENT_SIMILARITY:
            stated |= best_statement[1]
        stated = sorted(stated)
        row = set().union(*(shingles(t) for t in texts)) - self.common if texts else set()
        overlap = collections.Counter(i for h in row for i in self.lookup.get(h, ()))
        best_eval, best_row = (0.0, None), (0.0, None)
        for i, n in overlap.items():
            best_eval = max(best_eval, (n / len(self.shingles[i]), i))
            if len(row) >= self.min_shingles:
                best_row = max(best_row, (n / len(row), i))
        return {
            "exact": exact,
            "statement": stated,
            "statement_similarity": best_statement[0],
            "eval_in_row": best_eval,
            "row_in_eval": best_row,
        }


def load_eval(args: argparse.Namespace) -> list[tuple[str, frozenset[str], str, frozenset[str] | None]]:
    """(label, eval sets, text, target theorem names) for every eval proof, broken proof and statement. Only an item
    that states its target in its own text names it (APRIL's last declaration, reservoir_v0's `theorem`): an OMA
    target's statement is the statement file, which the exact and shingle checks already read."""
    texts = []
    dev = {line.strip() for line in args.dev_ids.read_text().splitlines() if line.strip()}
    for item in map(json.loads, args.april_items.open()):
        sets = frozenset({"april194", *(("dev64",) if item["id"] in dev else ())})
        names = [m.group(1).split(".")[-1] for m in DECLARATION.finditer(LEAN_COMMENT.sub(" ", item["correct_proof"]))]
        for field in ("correct_proof", "incorrect_proof"):
            texts.append((f"april194:{item['id']}/{field}", sets, item[field], frozenset(names[-1:])))
    for path, name in [(args.reservoir, "reservoir_v0"), *((p, f"oma_eval:{p.parent.name}") for p in args.oma_eval)]:
        with gzip.open(path, "rt") as f:
            items = [json.loads(line) for line in f]
        for item in items:
            targets = (
                frozenset({item["theorem"].split(".")[-1]}) if name == "reservoir_v0" and item.get("theorem") else None
            )
            for field in ("correct_proof", "incorrect_proof", "statement"):
                if item.get(field):
                    texts.append(
                        (f"{name}:{item['id']}/{field}", frozenset({name.split(":")[0]}), item[field], targets)
                    )
    settled = load_group_lists([args.settled_groups])
    for entry in map(json.loads, args.heldout_ids.open()):
        path = args.oma / entry["type"] / f"{entry['id']}.lean"
        if path.exists():
            sets = frozenset({"heldout_groups", *(("settled",) if entry["group"] in settled else ())})
            texts.append((f"oma:{entry['type']}/{entry['id']}", sets, path.read_text(), None))
    return texts


def provenance(row: dict, table: dict, axiom_licences: dict) -> dict:
    """The contract fields of one row, from its source's entry in the provenance table."""
    source = table["sources"][row["source"]]
    family = source["family"]
    repo = row["group"].removeprefix("axiom-port:") if family == "axiommath" else source.get("repo")
    return {
        "lean": table["lean"],
        "mathlib": table["mathlib"],
        "checker": source["checker"],
        "statement_unchanged": source["statement_unchanged"],
        "axiom_check": source["axiom_check"],
        "source": family,
        "licence": axiom_licences.get(repo) if family == "axiommath" else table["licences"][family],
        "repo": repo,
        "group": eval_group(row["group"]),
    }


SPLIT_RULE = (
    "A row's group is its theorem group in eval form: an open-math-agents problem group (catalog group key), "
    "april:<src_hash[:16]> for an APRIL source theorem, axiom-port:<owner/repo> for an AxiomMath port, and the item's "
    "group for a self-sampled or teacher row. A group is eval when it is held out (the held-out groups lists) or names "
    "a held-out repo; every other group is train. No group is both, and a train row that matches an eval text "
    "(exact proof, equal or near-equal target statement, or shingle containment) is removed even when its group differs."
)


def build_manifest(
    args: argparse.Namespace, kept_groups: dict[str, set[str]], kept_repos: dict[str, set[str]]
) -> dict:
    """The split rule, a digest of every eval list it reads, and the check that no kept row's group or repo is eval."""
    held_repos = {repo.lower() for repo in load_group_lists(args.heldout_repos)}
    held_groups = load_group_lists(args.heldout_groups)
    lists = [*args.heldout_groups, *args.heldout_repos, args.heldout_ids, args.settled_groups, args.april_items]
    return {
        "rule": SPLIT_RULE,
        "eval_lists": {
            str(path): {"sha256": oma_corpus.sha256(path.read_text()), "lines": len(path.read_text().splitlines())}
            for path in lists
        },
        "eval_groups": len(held_groups),
        "eval_repos": len(held_repos),
        "row_sets": {
            name: {
                "train_groups": len(groups),
                "groups_also_eval": sorted(groups & held_groups),
                "repos_also_eval": sorted(r for r in kept_repos[name] if r.lower() in held_repos),
            }
            for name, groups in kept_groups.items()
        },
    }


def _named(values: list[str]) -> list[tuple[str, Path]]:
    return [(name, Path(path)) for name, _, path in (value.partition("=") for value in values)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--axiom-broken", type=Path, required=True, help="axiom_port_broken.jsonl, for repo licences")
    parser.add_argument("--row-sets", nargs="+", required=True, help="name=sft_rows.jsonl")
    parser.add_argument("--pools", nargs="*", default=[], help="name=records.jsonl; only hit ids are written")
    parser.add_argument("--april-items", type=Path, required=True)
    parser.add_argument("--dev-ids", type=Path, required=True)
    parser.add_argument("--reservoir", type=Path, required=True)
    parser.add_argument("--oma-eval", type=Path, nargs="+", required=True)
    parser.add_argument("--oma", type=Path, required=True)
    parser.add_argument("--heldout-ids", type=Path, required=True)
    parser.add_argument("--settled-groups", type=Path, required=True)
    parser.add_argument("--heldout-groups", type=Path, nargs="+", required=True)
    parser.add_argument("--heldout-repos", type=Path, nargs="+", required=True, help="owner/name lists held out")
    parser.add_argument("--containment", type=float, default=0.8)
    parser.add_argument("--min-shingles", type=int, default=20)
    args = parser.parse_args()

    table = json.loads(args.provenance.read_text())
    axiom_licences = {r["repo"]: r["licence"] for r in map(json.loads, args.axiom_broken.open())}
    held_groups = load_group_lists(args.heldout_groups)
    texts = load_eval(args)
    index = EvalIndex(texts, args.min_shingles)
    cache: dict[str, dict] = {}

    def verdict(row: dict) -> dict:
        lean = row_texts(row)
        key = oma_corpus.sha256("\x00".join(lean))
        if key not in cache:
            cache[key] = index.match(lean)
        found = cache[key]
        reasons = []
        if "group" in row and eval_group(row["group"]) in held_groups:
            reasons.append("group")
        if found["exact"]:
            reasons.append("exact_proof")
        if found["statement"]:
            reasons.append("statement")
        if found["eval_in_row"][0] >= args.containment:
            reasons.append("near_eval_in_row")
        if found["row_in_eval"][0] >= args.containment:
            reasons.append("near_row_in_eval")
        hit_ids = found["exact"] + found["statement"]
        hit_ids += [i for share, i in (found["eval_in_row"], found["row_in_eval"]) if share >= args.containment]
        return {
            "reasons": reasons,
            "eval_sets": sorted({s for i in hit_ids for s in index.sets[i]}),
            "matched": sorted({index.labels[i] for i in hit_ids})[:5],
            "statement_similarity": round(found["statement_similarity"], 3),
            "eval_in_row": round(found["eval_in_row"][0], 3),
            "row_in_eval": round(found["row_in_eval"][0], 3),
            "nearest": index.labels[found["eval_in_row"][1]] if found["eval_in_row"][1] is not None else None,
        }

    report = {
        "containment": args.containment,
        "min_shingles": args.min_shingles,
        "eval_texts": collections.Counter(s for sets in index.sets for s in sets),
        "row_sets": {},
        "pools": {},
    }
    histogram = collections.Counter()
    kept_groups, kept_repos = {}, {}
    for name, path in _named(args.row_sets):
        rows = [json.loads(line) for line in path.open()]
        kept, hits = [], []
        before, after = collections.Counter(r["source"] for r in rows), collections.Counter()
        by_reason, by_set = collections.Counter(), collections.Counter()
        for row in rows:
            v = verdict(row)
            histogram[round(max(v["eval_in_row"], v["row_in_eval"]) // HISTOGRAM_STEP * HISTOGRAM_STEP, 1)] += 1
            if v["reasons"]:
                hits.append({"id": row["id"], "source": row["source"], **v})
                by_reason.update(v["reasons"])
                by_set.update(v["eval_sets"])
                continue
            after[row["source"]] += 1
            kept.append({**row, "provenance": provenance(row, table, axiom_licences)})
        kept_groups[name] = {r["provenance"]["group"] for r in kept}
        kept_repos[name] = {r["provenance"]["repo"] for r in kept if r["provenance"]["repo"]}
        out = args.out / "row_sets" / name
        out.mkdir(parents=True, exist_ok=True)
        with (out / "sft_rows.jsonl").open("w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
        with (out / "hits.jsonl").open("w") as f:
            f.writelines(json.dumps(h, ensure_ascii=False) + "\n" for h in hits)
        report["row_sets"][name] = {
            "rows_before": len(rows),
            "rows_after": len(kept),
            "by_source_before": dict(sorted(before.items())),
            "by_source_after": dict(sorted(after.items())),
            "hits_by_reason": dict(sorted(by_reason.items())),
            "hits_by_eval_set": dict(sorted(by_set.items())),
        }
        print(name, report["row_sets"][name], flush=True)
    for name, path in _named(args.pools):
        total, hits = 0, []
        by_reason, by_set = collections.Counter(), collections.Counter()
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as f:
            for n, line in enumerate(f):
                record = json.loads(line)
                total += 1
                v = verdict(record)
                if v["reasons"]:
                    record_id = record.get("id") or record.get("fixed_id") or record.get("problem_id") or n
                    hits.append({"id": record_id, "line": n, **v})
                    by_reason.update(v["reasons"])
                    by_set.update(v["eval_sets"])
        out = args.out / "pools"
        out.mkdir(parents=True, exist_ok=True)
        with (out / f"{name}.hits.jsonl").open("w") as f:
            f.writelines(json.dumps(h, ensure_ascii=False) + "\n" for h in hits)
        report["pools"][name] = {
            "records": total,
            "hits": len(hits),
            "hits_by_reason": dict(sorted(by_reason.items())),
            "hits_by_eval_set": dict(sorted(by_set.items())),
        }
        print(name, report["pools"][name], flush=True)
    report["max_containment_histogram_rows"] = {f"{k:.1f}": n for k, n in sorted(histogram.items()) if n}
    (args.out / "report.json").write_text(json.dumps(report, indent=1, default=dict) + "\n")
    manifest = build_manifest(args, kept_groups, kept_repos)
    (args.out / "split_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    leaks = {n: v for n, v in manifest["row_sets"].items() if v["groups_also_eval"] or v["repos_also_eval"]}
    if leaks:
        raise ValueError(f"Kept rows share a group or repo with the eval: {leaks}")


if __name__ == "__main__":
    main()
