"""Label Lean repair DPO pairs from stored checker verdicts: the line and token diff of the two Lean blocks with the
differing character spans of each answer, the rejected answer's error type read from its Lean message, and a
minimal-edit or wholesale tag. Nothing is re-checked; the pairs file is read-only and the labelled rows, the labels by
pair id and a count summary go to `--out`.

    python -m scripts.before_training.lean_repair.label_pairs --pairs <pairs.jsonl> --verdicts <verdicts.jsonl>... \
        --out <dir> [--pass-counts <item_pass_counts.jsonl>] [--max-edit-lines 4]
"""

import argparse
import collections
import difflib
import json
import re
from pathlib import Path

from scripts.inference.lean_repair.repair_rounds import read_jsonl, write_jsonl

# The body of a fenced Lean block, as the dataset contract reads it; an answer's last block is its proof.
LEAN_BLOCK = re.compile(r"```(?:lean4?|Lean4?)?[ \t]*\n(.*?)```", re.DOTALL)
PAIR_KINDS = {"matched": "matched", "pair": "short_long"}
# The first pattern that matches the first line of the first Lean error names its type; `timeout` searches the whole
# message, since a resource limit is often the nested error under a `Tactic ... failed` line.
TIMEOUT = re.compile(r"timeout|maximum number of heartbeats|maximum recursion depth")
ERROR_TYPES = (
    (
        "simp_no_progress",
        re.compile(
            r"^(Tactic )?`(simp|simp_all|dsimp|simp only|field_simp|norm_num)\b[^`]*` made no "
            r"progress|^(simp|simp_all|dsimp|norm_num) made no progress"
        ),
    ),
    (
        "unknown_identifier",
        re.compile(r"^[Uu]nknown (identifier|constant|namespace)|The environment does not contain"),
    ),
    ("instance_synth", re.compile(r"failed to synthesize|typeclass instance problem is stuck|type class instance")),
    # `Function expected` is a term whose type is not the function type its application needs.
    (
        "type_mismatch",
        re.compile(r"^(Application )?[Tt]ype mismatch|^mod_cast has type|^Function expected|^invalid 'calc' step"),
    ),
    ("unsolved_goals", re.compile(r"^unsolved goals")),
    (
        "tactic_failed",
        re.compile(
            r"^Tactic `|^`[^`]+` made no progress|^[\w']+ failed|^'\w+' tactic failed|could not prove the goal|"
            r"^failed to prove|^The \w+ tactic|^No goals|^No applicable extensionality|^not a positivity goal|"
            r"^Invalid rewrite argument"
        ),
    ),
)
ERROR_TYPE_NAMES = (*(name for name, _ in ERROR_TYPES), "timeout", "other", "no_message")
EDIT_TAGS = ("minimal_edit", "wholesale")
# The dataset contract's label fields; a pair fills those its rows carry and adds its own after them.
CONTRACT_FIELDS = (
    "source",
    "error_type",
    "rounds_to_fix",
    "completion_tokens",
    "reasoning_tokens",
    "proof_tokens",
    "round0_item",
    "mini_pass",
    "small_pass",
)


def lean_lines(content: str) -> list[tuple[str, int, int]]:
    """The normalised lines of `content`'s last Lean block, each with its (start, end) character offsets in
    `content`: trailing whitespace stripped, a run of blank lines kept as one, leading and trailing blanks dropped.
    Raises when the answer holds no complete Lean block."""
    blocks = list(LEAN_BLOCK.finditer(content))
    if not blocks:
        raise ValueError(f"no complete Lean block in answer starting {content[:80]!r}")
    start = blocks[-1].start(1)
    lines: list[tuple[str, int, int]] = []
    for raw in blocks[-1].group(1).splitlines(keepends=True):
        text = raw.rstrip()
        if text or (lines and lines[-1][0]):
            lines.append((text, start, start + len(text)))
        start += len(raw)
    while lines and not lines[-1][0]:
        lines.pop()
    return lines


def _spans(lines: list[tuple[str, int, int]], ranges: list[tuple[int, int]]) -> list[list[int]]:
    """Character spans of the line index ranges, adjacent ranges merged; an empty range adds none."""
    spans: list[list[int]] = []
    for lo, hi in ranges:
        if lo < hi:
            if spans and spans[-1][2] == lo:
                spans[-1][1], spans[-1][2] = lines[hi - 1][2], hi
            else:
                spans.append([lines[lo][1], lines[hi - 1][2], hi])
    return [[s, e] for s, e, _ in spans]


def diff_labels(chosen: str, rejected: str) -> dict:
    """The diff of two answers' last Lean blocks after normalisation: `diff_lines` counts removed plus added lines,
    `diff_tokens` removed plus added whitespace-separated tokens, `first_diff_line` is the 1-based line of the chosen
    block where they first differ (None when equal), and the spans are character offsets into each answer's content
    of the lines that differ."""
    a, b = lean_lines(chosen), lean_lines(rejected)
    lines = difflib.SequenceMatcher(None, [t for t, *_ in a], [t for t, *_ in b], autojunk=False).get_opcodes()
    changed = [op for op in lines if op[0] != "equal"]
    tokens_a = " ".join(t for t, *_ in a).split()
    tokens_b = " ".join(t for t, *_ in b).split()
    tokens = difflib.SequenceMatcher(None, tokens_a, tokens_b, autojunk=False).get_opcodes()
    return {
        "diff_lines": sum(i2 - i1 + j2 - j1 for _, i1, i2, j1, j2 in changed),
        "diff_tokens": sum(i2 - i1 + j2 - j1 for op, i1, i2, j1, j2 in tokens if op != "equal"),
        "diff_token_unit": "whitespace",
        "first_diff_line": changed[0][1] + 1 if changed else None,
        "chosen_lines": len(a),
        "rejected_lines": len(b),
        "chosen_diff_spans": _spans(a, [(i1, i2) for _, i1, i2, _, _ in changed]),
        "rejected_diff_spans": _spans(b, [(j1, j2) for *_, j1, j2 in changed]),
    }


def error_type(verdict: dict | None) -> tuple[str, str | None]:
    """The rejected answer's error type and the Lean message it was read from: the first `lean_error` failure's
    detail, `timeout` for a checker timeout, `other` for a checker refusal with no Lean error (a changed statement, a
    missing target, `sorry`, axioms), and `no_message` when no failure is stored."""
    failures = (verdict or {}).get("failures") or []
    if not failures:
        return "no_message", None
    message = next((f["detail"] or "" for f in failures if f["check"] == "lean_error"), None)
    if message is None:
        return ("timeout" if any(f["check"] == "timeout" for f in failures) else "other"), None
    if TIMEOUT.search(message):
        return "timeout", message
    first = message.lstrip().split("\n", 1)[0]
    return next((name for name, pattern in ERROR_TYPES if pattern.search(first)), "other"), message


def edit_tag(diff: dict, max_lines: int) -> str:
    """`minimal_edit` when the blocks differ in at most `max_lines` removed plus added lines, else `wholesale`."""
    return "minimal_edit" if diff["diff_lines"] <= max_lines else "wholesale"


def pair_kind(pair_id: str) -> str:
    prefix = pair_id.split("/", 1)[0]
    if prefix not in PAIR_KINDS:
        raise ValueError(f"pair id {pair_id!r} has prefix {prefix!r}; expected one of {sorted(PAIR_KINDS)}")
    return PAIR_KINDS[prefix]


def pair_labels(pair: dict, verdict: dict | None, pass_count: dict | None, max_edit_lines: int) -> dict:
    """The labels of one pair: the contract fields the pair carries, then its diff, edit tag and rejected error."""
    diff = diff_labels(pair["chosen"][-1]["content"], pair["rejected"][-1]["content"])
    rejected_type, message = error_type(verdict)
    return {
        **dict.fromkeys(CONTRACT_FIELDS),
        "source": pair["source"],
        "error_type": pair["error_type"],
        "rounds_to_fix": 1,
        "completion_tokens": pair["chosen_tokens"],
        "round0_item": pair["item_id"],
        "mini_pass": {"k": pass_count["passes"], "n": pass_count["graded"]} if pass_count else None,
        "pair_kind": pair_kind(pair["id"]),
        **diff,
        "edit_tag": edit_tag(diff, max_edit_lines),
        "rejected_error_type": rejected_type,
        "rejected_checks": sorted({f["check"] for f in (verdict or {}).get("failures") or []}),
        "rejected_error": message[:500] if message else None,
    }


def summarize(labels: list[dict]) -> dict:
    """Per pair kind and overall: counts per edit tag, per rejected error type and per tag x error type, and the
    histograms of `diff_lines` and `diff_tokens`."""
    kinds = {"all": labels} | {k: [lab for lab in labels if lab["pair_kind"] == k] for k in PAIR_KINDS.values()}
    return {
        kind: {
            "pairs": len(rows),
            "by_tag": dict(collections.Counter(lab["edit_tag"] for lab in rows)),
            "by_error_type": dict(collections.Counter(lab["rejected_error_type"] for lab in rows).most_common()),
            "tag_x_error_type": {
                tag: dict(
                    collections.Counter(
                        lab["rejected_error_type"] for lab in rows if lab["edit_tag"] == tag
                    ).most_common()
                )
                for tag in EDIT_TAGS
            },
            "diff_lines": dict(sorted(collections.Counter(lab["diff_lines"] for lab in rows).items())),
            "diff_tokens": dict(sorted(collections.Counter(lab["diff_tokens"] for lab in rows).items())),
        }
        for kind, rows in kinds.items()
        if rows
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=Path, required=True, help="a build_preference_rows pairs file")
    parser.add_argument(
        "--verdicts", type=Path, nargs="+", required=True, help="strict-checker verdicts; a later file's id wins"
    )
    parser.add_argument("--pass-counts", type=Path, default=None, help="round-0 item_pass_counts.jsonl")
    parser.add_argument("--max-edit-lines", type=int, default=4, help="largest diff_lines tagged minimal_edit")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    verdicts = {v["id"]: v for path in args.verdicts for v in read_jsonl(path)}
    counts = {r["item_id"]: r for r in read_jsonl(args.pass_counts)} if args.pass_counts else {}
    pairs = read_jsonl(args.pairs)
    labels = {
        p["id"]: pair_labels(p, verdicts.get(p["rejected_id"]), counts.get(p["item_id"]), args.max_edit_lines)
        for p in pairs
    }
    if len(labels) != len(pairs):
        raise ValueError(f"{args.pairs} repeats {len(pairs) - len(labels)} pair ids")
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.pairs.stem
    write_jsonl(
        args.out / f"{stem}.jsonl", [{**p, "labels": {**p.get("labels", {}), **labels[p["id"]]}} for p in pairs]
    )
    (args.out / f"{stem}.labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1) + "\n")
    summary = {
        "pairs": str(args.pairs),
        "max_edit_lines": args.max_edit_lines,
        "counts": summarize(list(labels.values())),
    }
    (args.out / f"{stem}.summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(
        json.dumps(
            {kind: {k: v[k] for k in ("pairs", "by_tag", "by_error_type")} for kind, v in summary["counts"].items()}
        )
    )


if __name__ == "__main__":
    main()
