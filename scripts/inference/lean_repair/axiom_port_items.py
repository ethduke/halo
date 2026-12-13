"""Eval items from AxiomMath port breakages: one declaration of a held-out repository that broke when its project moved
from Lean 4.36.0 to 4.33.1, checked at its place in the repository's own Lake project.

Each item carries ``context``, the build copy's file up to the declaration (the text the checker compiles before the
answer, ``check_proofs.py --context_field``), and ``prompt_context``, the part of it the model sees: the file's
scope commands plus its last lines, within ``--context_tokens``. There is no reference fix, so the reference is the
broken declaration itself: the strict check keeps its statement and refuses ``sorry`` and axioms.

    PYTHONPATH=. python scripts/inference/lean_repair/axiom_port_items.py --rows <axiom_port_broken.jsonl> \\
        --ids <headline ids> --build <dir of build copies> --tokenizer <tokenizer.json> --out <dir>
"""

import argparse
import collections
import json
import re
import statistics
from pathlib import Path

from tokenizers import Tokenizer

from scripts.environments.lean.proof_text import THEOREM_KINDS, blank_comments, parse_source
from scripts.inference.lean_repair.repair_rounds import SYSTEM_PROMPT, first_user_message, read_jsonl, write_jsonl

# Lake `leanOptions` that change elaboration or Lean's messages; the REPL reads no lakefile, so the context sets them.
LAKE_OPTIONS = ("autoImplicit", "relaxedAutoImplicit", "maxSynthPendingDepth", "maxHeartbeats", "maxRecDepth",
                "pp.unicode.fun")  # fmt: skip
SCOPE_KINDS = frozenset(
    {"open", "namespace", "section", "end", "variable", "universe", "set_option", "include", "omit"}
)
_OPEN_CLASSICAL = re.compile(r"^\s*open\b[^\n]*\bClassical\b(?![^\n]*\bin\s*$)", re.M)


def _lake_options(project: Path) -> list[str]:
    toml = project / "lakefile.toml"
    if not toml.exists():
        raise SystemExit(f"{project}: no lakefile.toml; only TOML lakefiles are read")
    section = re.search(r"(?ms)^\[leanOptions\]\n(.*?)(?=^\[)", toml.read_text())
    options = {}
    for line in (section.group(1) if section else "").splitlines():
        match = re.match(r"\s*([\w.]+)\s*=\s*([\w.]+)", line)
        if match and match.group(1) in LAKE_OPTIONS:
            options[match.group(1)] = match.group(2)
    return [f"set_option {name} {value}" for name, value in options.items()]


def _uses(name: str, text: str) -> bool:
    """Whether ``text`` names the declaration ``name``, by its last component, so dot notation counts as a use."""
    short = re.escape(name.split(".")[-1])
    return re.search(rf"(?<![\w']){short}(?![\w'])", blank_comments(text)) is not None


def _as_axiom(text: str) -> str | None:
    """A build copy's sorried theorem (``theorem name ... := sorry``) as ``axiom name ...``, lines kept; ``None`` when
    the text is not of that form."""
    blanked = blank_comments(text)
    keyword = re.search(r"(?<![\w.'])(theorem|lemma)(?![\w'])", blanked)
    proof = re.search(r"\s*:=\s*sorry(?=\s*$)", blanked)
    if keyword is None or proof is None:
        return None
    return text[: keyword.start()] + "axiom" + text[keyword.end() : proof.start()] + text[proof.end() :]


def build_context(
    lines: list[str], start: int, earlier: list[dict], decl: str, options: list[str]
) -> tuple[str, list]:
    """The build copy's lines before line ``start``, the lake options after the import header. Each earlier broken
    declaration of the file, `sorry` in the build copy, is blanked out when neither the later context nor ``decl``
    names it, and a named theorem becomes an axiom: the context then holds no `sorry`, and a target that relies on
    one fails the axiom check. Returns (context, ids of named earlier declarations that are not theorems)."""
    kept_lines = list(lines[: start - 1])
    held = []
    for row in earlier:
        a, b = row["decl_start_line"] - 1, row["decl_end_line"]
        if not _uses(row["full_name"], "\n".join(lines[b : start - 1]) + "\n" + decl):
            kept_lines[a:b] = [""] * (b - a)
        elif (axiom := _as_axiom("\n".join(lines[a:b]))) is not None:
            kept_lines[a:b] = axiom.split("\n")
        else:
            held.append(row["id"])
    header_end = parse_source("\n".join(kept_lines)).body_line_offset
    extra = list(options)
    if _OPEN_CLASSICAL.search("\n".join(kept_lines)):
        extra.append("set_option pp.fullNames true")  # under `open Classical` `#print axioms` prints `choice`
    out = kept_lines[:header_end] + [""] + extra + kept_lines[header_end:]
    return "\n".join(out) + "\n", held


def prompt_excerpt(context: str, budget: int, count) -> str:
    """The import header, every scope command (open, namespace, section, end, variable, ...) of the context, and as
    many of its last lines as fit ``budget`` tokens, an elision comment where lines are left out."""
    source = parse_source(context)
    lines = context.rstrip("\n").split("\n")
    header = lines[: source.body_line_offset]
    scope = {}
    for command in source.commands:
        if command.kind in SCOPE_KINDS:
            for k in range(command.text.count("\n") + 1):
                scope[command.line - 1 + k] = lines[command.line - 1 + k]
    used = count("\n".join(header + list(scope.values())))
    tail_start = len(lines)
    while tail_start > source.body_line_offset:
        cost = count(lines[tail_start - 1]) + 1
        if used + cost > budget:
            break
        used += cost
        tail_start -= 1
    out, skipped = list(header), 0
    for i in range(source.body_line_offset, tail_start):
        if i in scope:
            if skipped:
                out.append(f"-- ... ({skipped} lines omitted)")
                skipped = 0
            out.append(scope[i])
        else:
            skipped += 1
    if skipped:
        out.append(f"-- ... ({skipped} lines omitted)")
    text = "\n".join(out + lines[tail_start:])
    return re.sub(r"\n{3,}", "\n\n", text).replace("```", "~~~")  # a fence in a doc comment would end the prompt's


def _error_text(row: dict) -> tuple[str, str]:
    errors = sorted(row["errors"], key=lambda e: (e["decl_line"], e["col"]))
    text = "\n\n".join(f"Line {e['decl_line']}, column {e['col']}:\n{e['message']}" for e in errors)
    first_line = row["decl_text"].split("\n")[errors[0]["decl_line"] - 1] if errors else ""
    return text, first_line


def _neighbour(
    row: dict, lines: list[str], broken: list[dict], earlier: list[dict], options: list[str]
) -> dict | None:
    """A check row for the unbroken theorem right above ``row``, which compiles in the same project and must pass;
    ``None`` when the declaration above is not an unbroken theorem."""
    start = row["decl_start_line"]
    commands = parse_source("\n".join(lines[: start - 1])).commands
    if not commands or commands[-1].kind not in THEOREM_KINDS or not commands[-1].name:
        return None
    above = commands[-1]
    if any(r["decl_start_line"] < start and r["decl_end_line"] >= above.line for r in broken):
        return None
    decl = "\n".join(lines[above.line - 1 : start - 1]).rstrip() + "\n"
    context, held = build_context(lines, above.line, earlier, decl, options)
    if held:
        return None
    return {"id": f"neighbour/{row['id']}", "project": row["source_copy"].split("/", 2)[1], "target": above.name,
            "context": context, "incorrect_proof": decl, "response": decl}  # fmt: skip


def drop_reason(row: dict) -> str | None:
    """Why the eval cannot judge the row fairly from its record alone; the dependency probe on the built project
    decides the rest (a statement or original proof naming a constant that depends on ``sorryAx``)."""
    if row["kind"] not in THEOREM_KINDS:
        return f"not a theorem ({row['kind']})"
    if row["error_in_statement"]:
        return "error in the statement"
    if row["statement"] is None:
        return "no top-level := in the declaration"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", type=Path, required=True, help="axiom_port_broken.jsonl")
    parser.add_argument("--ids", type=Path, required=True, help="the ids to convert, one per line")
    parser.add_argument("--build", type=Path, required=True, help="directory of the ported build copies")
    parser.add_argument("--tokenizer", type=Path, required=True, help="the model's tokenizer.json")
    parser.add_argument("--context_tokens", type=int, default=3000, help="token budget of the shown file context")
    parser.add_argument("--neighbours", type=int, default=5, help="unbroken declarations written for the check")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    rows = read_jsonl(args.rows)
    wanted = set(args.ids.read_text().split())
    by_file = collections.defaultdict(list)
    for row in rows:
        by_file[(row["repo"], row["file"])].append(row)
    items, dropped, neighbours = [], {}, []
    for row in sorted((r for r in rows if r["id"] in wanted), key=lambda r: r["id"]):
        project = row["source_copy"].split("/", 2)[1]
        path = args.build / project / row["source_copy"].split("/", 2)[2]
        lines = path.read_text().split("\n")
        start = row["decl_start_line"]
        earlier = sorted((r for r in by_file[(row["repo"], row["file"])] if r["decl_start_line"] < start),
                         key=lambda r: r["decl_start_line"])  # fmt: skip
        options = _lake_options(args.build / project)
        context, held = build_context(lines, start, earlier, row["decl_text"], options)
        reason = drop_reason(row)
        if reason is None and held:
            reason = f"the file's context names sorried definitions: {', '.join(held)}"
        if reason is None and re.search(r"(?<![\w.'])(sorry|admit)(?![\w'])", blank_comments(context)):
            reason = "the file's context holds a sorry"
        if reason:
            dropped[row["id"]] = reason
            continue
        error, line_at_error = _error_text(row)
        item = {
            "id": row["id"],
            "source": row["source"],
            "error_type": row["repo"].split("/", 1)[1],
            "project": project,
            "file": row["file"],
            "decl_start_line": start,
            "target": row["full_name"],
            "upstream_nonproof_sorried": row["upstream_nonproof_sorried"],
            "upstream_sorried": len(row["upstream_sorried"]),
            "context": context,
            "prompt_context": prompt_excerpt(context, args.context_tokens, count),
            "incorrect_proof": row["decl_text"],
            "statement": row["statement"],
            "error": error,
            "line_at_error": line_at_error,
            "state_at_error": row["goal_state"],
            "recorded_errors": [{k: e[k] for k in ("decl_line", "col", "message")} for e in row["errors"]],
        }
        item["prompt_tokens"] = count(SYSTEM_PROMPT) + count(first_user_message(item))
        items.append(item)
        neighbour = _neighbour(row, lines, by_file[(row["repo"], row["file"])], earlier, options)
        if neighbour is not None:
            neighbours.append(neighbour)

    by_repo = collections.defaultdict(list)
    for neighbour in neighbours:
        by_repo[neighbour["id"].split("/")[2]].append(neighbour)
    rounds = zip(*(v + [None] * (len(neighbours) - len(v)) for v in by_repo.values()), strict=True)
    neighbours = [n for group in rounds for n in group if n is not None][: args.neighbours]  # spread over repos
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "items.jsonl", items)
    write_jsonl(args.out / "neighbours.check_input.jsonl", neighbours)
    # The checker's own fail test: each kept item's broken declaration, answered unchanged, must fail as recorded.
    write_jsonl(args.out / "broken.check_input.jsonl", [{**i, "response": i["incorrect_proof"]} for i in items])
    tokens = sorted(i["prompt_tokens"] for i in items)
    context_lines = sorted(i["context"].count("\n") for i in items)
    report = {
        "rows": len(wanted),
        "kept": len(items),
        "kept_by_repo": dict(collections.Counter(i["error_type"] for i in items)),
        "kept_upstream_nonproof_sorried": sum(i["upstream_nonproof_sorried"] for i in items),
        "dropped": dropped,
        "dropped_by_repo": dict(collections.Counter(i.split("/")[1] for i in dropped)),
        "context_tokens_budget": args.context_tokens,
        "first_prompt_tokens": {
            "min": tokens[0], "median": statistics.median(tokens), "mean": round(statistics.fmean(tokens), 1),
            "p90": tokens[int(0.9 * (len(tokens) - 1))], "max": tokens[-1],
        },
        "checked_context_lines": {"median": statistics.median(context_lines), "max": context_lines[-1]},
        "neighbours": [n["id"] for n in neighbours],
    }  # fmt: skip
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "dropped"}, indent=1))
    print(json.dumps(collections.Counter(r.split(":")[0] for r in dropped.values()), indent=1))


if __name__ == "__main__":
    main()
