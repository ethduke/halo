"""Apply the dataset contract to Lean repair SFT row sets and their source pools: provenance, credit and labels on
every row, and every row that matches an eval item or carries an unlicensed broken proof removed.

A row is matched against every eval text: the 194 APRIL scoring items (the 64 dev items among them, tagged apart),
the 64 fresh APRIL items, reservoir_v0, the OMA eval slices and every open-math-agents file of the held-out groups
(settled conjectures among them). It is a hit when its group is held out, when a Lean block's normalised text equals
an eval proof, when a declared statement (binders and type, name ignored) equals or nearly equals an APRIL or
reservoir_v0 target's (STATEMENT_SIMILARITY), or when one eval text holds at least `--containment` of the row's
5-gram shingles, or the row holds that share of an eval text's (shingles common to more than 5% of eval texts
ignored, texts under `--min-shingles` skipped). A Left to Solve pair whose broken proof no licence covers
(`--pr-licence`) is a `licence` hit. Filtered copies, the hits, per-pool labels and a report go to `--out`, with
`split_manifest.json`; inputs are never written, and a kept row in an eval group or repo raises.

    python scripts/before_training/lean_repair/dataset_contract.py --out <dir> --provenance <provenance.json> \
        --axiom-broken <axiom_port_broken.jsonl> --row-sets <name>=<sft_rows.jsonl>... \
        --pools <name>=<family>:<file.jsonl>... --tokenizer <dir> --round0-items <items.jsonl>... \
        --round0-pass-counts <item_pass_counts.jsonl> --small-verdicts <verdicts.jsonl>... \
        --pr-licence <lts_pr_licence.jsonl> --credits <oma_credits.jsonl> --mutant-records <kept.jsonl> \
        --april-records <kept.jsonl> --april-items <items.jsonl> --dev-ids <ids.txt> \
        --fresh-items competition/lean_repair/fresh_eval64.jsonl --reservoir <eval.jsonl.gz> \
        --oma-eval <eval.jsonl.gz>... --oma <checkout> --heldout-ids <heldout_ids.jsonl> --settled-groups <file> \
        --heldout-groups <file>... --heldout-repos <file>...

`--provenance` maps each row `source` to its family, checker, statement and axiom checks, and each family to its
licence; an AxiomMath row takes the licence its broken record names (`--axiom-broken`), an APRIL row names the dataset
its proof came from, and a Left to Solve-derived row the accounts its proof is credited to (`oma_credits.py`).
"""

import argparse
import collections
import gzip
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from transformers import AutoTokenizer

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
SPLIT_RULE = (
    "A row's group is its theorem group in eval form: an open-math-agents problem group (catalog group key), "
    "april:<src_hash[:16]> for an APRIL source theorem, axiom-port:<owner/repo> for an AxiomMath port, and the item's "
    "group for a self-sampled or teacher row. A group is eval when it is held out (the held-out groups lists) or names "
    "a held-out repo; every other group is train. No group is both, and a train row that matches an eval text "
    "(exact proof, equal or near-equal target statement, or shingle containment) is removed even when its group differs."
)
LABEL_FIELDS = (
    "source",
    "error_type",
    "rounds_to_fix",
    "completion_tokens",
    "reasoning_tokens",
    "proof_tokens",
    "mini_pass",
    "small_pass",
)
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
    for path, name in ((args.april_items, "april194"), (args.fresh_items, "fresh64")):
        for item in map(json.loads, path.open()):
            sets = frozenset({name, *(("dev64",) if name == "april194" and item["id"] in dev else ())})
            names = [
                m.group(1).split(".")[-1] for m in DECLARATION.finditer(LEAN_COMMENT.sub(" ", item["correct_proof"]))
            ]
            for field in ("correct_proof", "incorrect_proof"):
                texts.append((f"{name}:{item['id']}/{field}", sets, item[field], frozenset(names[-1:])))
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


class Upstream:
    """What a row owes its upstream sources beyond the family licence: whether a Left to Solve pair's broken proof
    carries a licence grant, the GitHub accounts a Left to Solve proof is credited to, and the dataset an APRIL row's
    proof came from."""

    def __init__(self, pr_licence: list[dict], credits: list[dict], mutants: list[dict], april: list[dict]):
        self.pr = {r["commit"]: r for r in pr_licence}
        self.credit = {r["problem_id"]: r["credit"] for r in credits}
        self.mutant_problem = {oma_corpus.sha256(normalise(r["incorrect_proof"])): r["problem_id"] for r in mutants}
        self.april_source = {r["fixed_id"]: r["source"] for r in april}

    def unlicensed(self, row: dict) -> dict | None:
        """The PR record of a Left to Solve pair whose broken proof no licence covers, else None."""
        commit = row.get("rejected_commit") or (row["id"].rsplit("/", 1)[-1] if "id" in row else None)
        record = (
            self.pr.get(commit)
            if str(row.get("source", "")).startswith(("real", "rejected_pr", "multi_commit"))
            else None
        )
        return record if record and not record["broken_side_licensed"] else None

    def credits(self, row: dict, family: str, broken: str | None) -> list[str] | None:
        """The accounts a Left to Solve-derived row is credited to: its proof's, then a real pair's PR authors; None
        for a row from no Left to Solve proof."""
        if family == "mutant":
            handles = [self.credit.get(row["id"].split("/")[1])]
        elif family == "real":
            record = self.pr.get(row["id"].rsplit("/", 1)[-1], {})
            handles = [
                self.credit.get(row["id"].split("/")[1]),
                record.get("fixed_author"),
                record.get("broken_author"),
            ]
        elif row["group"].startswith(("april:", "axiom-port:")) or broken is None:
            return None
        else:
            problem = self.mutant_problem.get(oma_corpus.sha256(normalise(broken)))
            if problem is None:
                return None
            handles = [self.credit.get(problem)]
        return list(dict.fromkeys(h for h in handles if h))

    def april_upstream(self, row: dict) -> str | None:
        return self.april_source.get(row["id"].split("/")[1]) if row["source"] == "april" else None


def provenance(row: dict, table: dict, axiom_licences: dict, upstream: Upstream) -> dict:
    """The contract fields of one row, from its source's entry in the provenance table and its upstream records."""
    source = table["sources"][row["source"]]
    family = source["family"]
    repo = row["group"].removeprefix("axiom-port:") if family == "axiommath" else source.get("repo")
    broken = LEAN_BLOCK.findall(row["messages"][1]["content"])
    extra = {}
    if (credit := upstream.credits(row, family, broken[0] if broken else None)) is not None:
        extra["credit"] = credit
    if (dataset := upstream.april_upstream(row)) is not None:
        extra["upstream"] = {"dataset": dataset, **table["april_upstreams"][dataset]}
        if row["slice"] in table["april_mutation_model"]["slices"]:
            extra["mutation_model"] = table["april_mutation_model"]["model"]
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
        **extra,
    }


def _sampled_item(answer_id: str) -> str:
    return answer_id.partition("#")[0]


class Labeller:
    """Item labels in one schema for rows and pool records. Pass rates come only from the round-0 training prompts:
    Mini's first-round k of n, and Inkling-2-Small's strict passes of its own answers; any other prompt, and a round-0
    prompt that matches an eval text, gets `null`."""

    def __init__(self, tokenizer, items: list[dict], pass_counts: list[dict], small: list[dict], excluded: set[str]):
        self.tokenizer = tokenizer
        self.item_ids = {item["id"] for item in items}
        self.error_types = {item["id"]: item["error_type"] for item in items}
        self.by_broken = {oma_corpus.sha256(normalise(item["incorrect_proof"])): item["id"] for item in items}
        self.mini = {r["item_id"]: (r["passes"], r["graded"]) for r in pass_counts if r["item_id"] not in excluded}
        small_counts = collections.defaultdict(lambda: [0, 0])
        for verdict in small:
            item = _sampled_item(verdict["id"])
            if item not in self.item_ids:
                raise ValueError(f"Small verdict {verdict['id']} answers no round-0 training prompt.")
            small_counts[item][0] += bool(verdict["strict_pass"] and not verdict.get("cut_off"))
            small_counts[item][1] += 1
        self.small = {item: tuple(kn) for item, kn in small_counts.items() if item not in excluded}

    def item_of(self, answer_id: str | None, broken: str | None) -> str | None:
        """The round-0 item a row or record answers: its own id's prefix, else the item with its broken proof."""
        if answer_id and _sampled_item(answer_id.rpartition("/")[2]) in self.item_ids:
            return _sampled_item(answer_id.rpartition("/")[2])
        return self.by_broken.get(oma_corpus.sha256(normalise(broken))) if broken else None

    def count(self, text: str | None) -> int | None:
        return None if text is None else len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def label(self, family: str, error_type: str | None, rounds: int, item: str | None, answer: dict) -> dict:
        """`answer` holds the trained reply's `reasoning` and `content` (either may be absent) and its `proof`; a
        record without an error type takes its round-0 item's."""
        reasoning, content = self.count(answer.get("reasoning")), self.count(answer.get("content"))
        mini, small = self.mini.get(item), self.small.get(item)
        return {
            "source": family,
            "error_type": error_type or self.error_types.get(item),
            "rounds_to_fix": rounds,
            "completion_tokens": None if content is None else content + (reasoning or 0),
            "reasoning_tokens": reasoning,
            "proof_tokens": self.count(answer.get("proof")),
            "round0_item": item,
            "mini_pass": {"k": mini[0], "n": mini[1]} if mini else None,
            "small_pass": {"k": small[0], "n": small[1]} if small else None,
        }


def _last_block(text: str | None) -> str | None:
    blocks = LEAN_BLOCK.findall(text or "")
    return blocks[-1] if blocks else text


def row_labels(row: dict, family: str, labeller: Labeller) -> dict:
    """The labels of one chat row: its slice, rounds, broken proof's round-0 item and final reply."""
    broken = LEAN_BLOCK.findall(row["messages"][1]["content"])
    final = row["messages"][-1]
    answer = {
        "reasoning": final.get("reasoning_content"),
        "content": final["content"],
        "proof": _last_block(final["content"]),
    }
    item = labeller.item_of(row["id"], broken[0] if broken else None)
    return labeller.label(family, row["slice"], row["rounds"], item, answer)


def record_labels(record: dict, family: str, labeller: Labeller) -> dict:
    """The labels of one source-pool record: a sampled answer, or a gold pair whose fix is the proof."""
    if "content" in record:
        answer = {
            "reasoning": record.get("reasoning"),
            "content": record["content"],
            "proof": _last_block(record["content"]),
        }
    else:
        answer = {"proof": record.get("correct_proof") or record.get("fixed_proof")}
    family = record["source"] if family == "record" else family
    rounds = int(record["round"]) if "round" in record else (2 if "attempt1" in record else 1)
    error_type = record.get("error_type") or record.get("slice") or ("port" if family == "axiommath" else None)
    item = labeller.item_of(record.get("item_id") or record.get("id"), record.get("incorrect_proof"))
    return labeller.label(family, error_type, rounds, item, answer)


def label_coverage(labels: list[dict]) -> dict:
    """Per label field, the share of labelled items that carry a value."""
    return {
        f: round(sum(lab[f] is not None for lab in labels) / len(labels), 4) if labels else 0.0 for f in LABEL_FIELDS
    }


def build_manifest(
    args: argparse.Namespace, kept_groups: dict[str, set[str]], kept_repos: dict[str, set[str]]
) -> dict:
    """The split rule, a digest of every eval list it reads, and the check that no kept row's group or repo is eval."""
    held_repos = {repo.lower() for repo in load_group_lists(args.heldout_repos)}
    held_groups = load_group_lists(args.heldout_groups)
    lists = [
        *args.heldout_groups,
        *args.heldout_repos,
        args.heldout_ids,
        args.settled_groups,
        args.april_items,
        args.fresh_items,
    ]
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
    parser.add_argument(
        "--pools",
        nargs="*",
        default=[],
        help="name=family:records.jsonl (family `record`: each record's own `source`); hit ids and labels, no copies",
    )
    parser.add_argument("--tokenizer", required=True, help="Mini's tokenizer, for the label lengths")
    parser.add_argument("--round0-items", type=Path, nargs="+", required=True, help="the sampled training prompts")
    parser.add_argument("--round0-pass-counts", type=Path, required=True, help="consolidate's item_pass_counts.jsonl")
    parser.add_argument("--small-verdicts", type=Path, nargs="*", default=[], help="Inkling-2-Small verdict files")
    parser.add_argument("--pr-licence", type=Path, required=True, help="each Left to Solve pair's licence verdict")
    parser.add_argument("--credits", type=Path, required=True, help="oma_credits.py output")
    parser.add_argument("--mutant-records", type=Path, required=True, help="the mutants' kept records")
    parser.add_argument("--april-records", type=Path, required=True, help="the APRIL recheck's kept records")
    parser.add_argument("--april-items", type=Path, required=True)
    parser.add_argument("--dev-ids", type=Path, required=True)
    parser.add_argument("--fresh-items", type=Path, required=True, help="the fresh APRIL eval items")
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
    upstream = Upstream(
        *([json.loads(line) for line in path.open()] for path in (args.pr_licence, args.credits)),
        *([json.loads(line) for line in path.open()] for path in (args.mutant_records, args.april_records)),
    )
    held_groups = load_group_lists(args.heldout_groups)
    texts = load_eval(args)
    index = EvalIndex(texts, args.min_shingles)
    cache: dict[str, dict] = {}
    round0_items = [json.loads(line) for path in args.round0_items for line in path.open()]
    in_eval_group = sorted(i["id"] for i in round0_items if eval_group(i["group"]) in held_groups)
    if in_eval_group:
        raise ValueError(f"Round-0 prompts {in_eval_group[:5]} sit in eval groups, so no label may come from them.")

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
        unlicensed = upstream.unlicensed(row)
        if unlicensed:
            reasons.append("licence")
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
            **(
                {"licence": {k: unlicensed[k] for k in ("broken_pr", "broken_pr_created", "basis")}}
                if unlicensed
                else {}
            ),
        }

    excluded = {item["id"] for item in round0_items if verdict(item)["reasons"]}
    labeller = Labeller(
        AutoTokenizer.from_pretrained(args.tokenizer),
        round0_items,
        [json.loads(line) for line in args.round0_pass_counts.open()],
        [json.loads(line) for path in args.small_verdicts for line in path.open()],
        excluded,
    )
    all_row_labels: dict[str, dict] = {}
    report = {
        "containment": args.containment,
        "round0_prompts_matching_eval": len(excluded),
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
            contract = provenance(row, table, axiom_licences, upstream)
            labels = {**row.get("labels", {}), **row_labels(row, contract["source"], labeller)}
            all_row_labels[row["id"]] = labels
            kept.append({**row, "provenance": contract, "labels": labels})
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
    pool_labels: list[dict] = []
    for name, spec in _named(args.pools):
        family, _, path = str(spec).partition(":")
        path = Path(path)
        total, hits, labels = 0, [], []
        by_reason, by_set = collections.Counter(), collections.Counter()
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as f:
            for n, line in enumerate(f):
                record = json.loads(line)
                total += 1
                v = verdict(record)
                record_id = record.get("id") or record.get("fixed_id") or record.get("problem_id") or n
                labels.append({"id": record_id, "line": n, **record_labels(record, family, labeller)})
                if v["reasons"]:
                    hits.append({"id": record_id, "line": n, **v})
                    by_reason.update(v["reasons"])
                    by_set.update(v["eval_sets"])
        out = args.out / "pools"
        out.mkdir(parents=True, exist_ok=True)
        with (out / f"{name}.hits.jsonl").open("w") as f:
            f.writelines(json.dumps(h, ensure_ascii=False) + "\n" for h in hits)
        with (out / f"{name}.labels.jsonl").open("w") as f:
            f.writelines(json.dumps(lab, ensure_ascii=False) + "\n" for lab in labels)
        pool_labels += labels
        report["pools"][name] = {
            "records": total,
            "hits": len(hits),
            "hits_by_reason": dict(sorted(by_reason.items())),
            "hits_by_eval_set": dict(sorted(by_set.items())),
            "label_coverage": label_coverage(labels),
        }
        print(name, report["pools"][name], flush=True)
    report["label_coverage"] = {
        "rows_distinct": len(all_row_labels),
        "rows": label_coverage(list(all_row_labels.values())),
        "pool_items": len(pool_labels),
        "pools": label_coverage(pool_labels),
    }
    report["max_containment_histogram_rows"] = {f"{k:.1f}": n for k, n in sorted(histogram.items()) if n}
    (args.out / "report.json").write_text(json.dumps(report, indent=1, default=dict) + "\n")
    manifest = build_manifest(args, kept_groups, kept_repos)
    (args.out / "split_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    leaks = {n: v for n, v in manifest["row_sets"].items() if v["groups_also_eval"] or v["repos_also_eval"]}
    if leaks:
        raise ValueError(f"Kept rows share a group or repo with the eval: {leaks}")


if __name__ == "__main__":
    main()
