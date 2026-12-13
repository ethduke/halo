"""Local bookkeeping of the Lean proof-repair base rate: sample items, write each round's chat requests, join
generations for the checker and score the verdicts. Generation runs in modal_generate.py and the verdicts come from
the strict checker's check_proofs.py; every file of a run lives in one directory outside the repository.

    python repair_rounds.py sample --april-test <dir of *_test.jsonl> --run <dir> --config base_rate.yaml
    python repair_rounds.py requests --run <dir> --round 1        # then generate, then:
    python repair_rounds.py check-input --run <dir> --round 1     # then check_proofs.py, then the next round
    python repair_rounds.py score --run <dir> --config base_rate.yaml
"""

import argparse
import collections
import json
import math
import random
import re
import statistics
from pathlib import Path

import yaml

SYSTEM_PROMPT = (
    "You are a Lean 4 programmer diagnosing a single failing proof. Assume you only see the incorrect proof text, "
    "the infoview state near the failure, and Lean's error message."
)
INSTRUCTION = (
    "Provide the full corrected Lean 4 theorem/proof in a single ```lean``` code block. Keep the imports and the "
    "theorem statement exactly as given, and do not use `sorry` or new axioms."
)
# An item with a `context` is one declaration of a repository file (axiom_port_items.py): the answer is that
# declaration alone, compiled after the file's text above it.
DECLARATION_INSTRUCTION = (
    "This declaration of a Lean 4 project stopped compiling when the project moved to Lean 4.33.1 and an older "
    "Mathlib. Provide the corrected declaration in a single ```lean``` code block: it replaces the broken one at the "
    "same place in the file, after the file context shown. Keep its name and statement exactly as given, do not "
    "repeat the file context or its imports, and do not use `sorry` or new axioms."
)
LEAN_FENCE = re.compile(r"```(?:lean4?|Lean4?)?[ \t]*\n.*?```", re.DOTALL)
FEEDBACK_ERRORS = 3
# The report's failure types, by the checker's `failures[].check` names; the first type that matches wins.
FAILURE_TYPES = (
    ("does_not_compile", {"lean_error", "timeout", "memory_limit", "crash", "header_error"}),
    ("sorry_or_axiom", {"sorry", "axioms"}),
    (
        "statement_changed",
        {"statement_changed", "target_missing", "target_not_theorem", "changed_definitions", "forbidden_command",
         "forbidden_option"},
    ),
)  # fmt: skip


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def instruction(item: dict) -> str:
    return DECLARATION_INSTRUCTION if item.get("context") else INSTRUCTION


def first_user_message(item: dict) -> str:
    if item.get("context"):
        return (
            f"**Instruction:** {DECLARATION_INSTRUCTION}\n\n**File context** (`{item['file']}` up to the declaration; "
            f"it compiles):\n```lean\n{item['prompt_context'].rstrip()}\n```\n"
            f"**Declaration to repair** (line 1 is its first line):\n```lean\n{item['incorrect_proof'].rstrip()}\n```\n"
            f"Infoview state:\n{item['state_at_error'] or '(none)'}\n"
            f"Line at error:\n{item['line_at_error'] or '(none)'}\n"
            f"Lean errors:\n{item['error']}"
        )
    return (
        f"**Instruction:** {INSTRUCTION}\n\n**Context:**\n```lean\n{item['incorrect_proof'].rstrip()}\n```\n"
        f"Infoview state:\n{item['state_at_error'] or '(none)'}\n"
        f"Line at error:\n{item['line_at_error'] or '(none)'}\n"
        f"Lean error:\n{item['error']}"
    )


def is_malformed(generation: dict) -> bool:
    """No answer the checker can read: a failed or cut-off request, an empty final message or no Lean block."""
    content = generation.get("content") or ""
    return generation.get("finish_reason") != "stop" or not LEAN_FENCE.search(content)


def failure_type(generation: dict, verdict: dict | None) -> str:
    if verdict is None or is_malformed(generation):
        return "malformed_output"
    checks = {f["check"] for f in verdict["failures"]}
    for name, members in FAILURE_TYPES:
        if checks & members:
            return name
    return "checker_fault"


def feedback_message(generation: dict, verdict: dict | None, item: dict | None = None) -> str:
    """The user turn after a rejected reply; ``item`` (default: an APRIL item) picks the instruction and wording."""
    item = item or {}
    kind = failure_type(generation, verdict)
    if kind == "malformed_output":
        problem = "Your reply held no complete ```lean``` code block, so nothing was compiled."
    else:
        parts = []
        errors = [m for m in verdict["messages"] if m["severity"] == "error"][:FEEDBACK_ERRORS]
        parts += [f"Lean error at line {m['line']}, column {m['column']}:\n{m['data']}" for m in errors]
        for failure in verdict["failures"]:
            if failure["check"] == "sorry" and item.get("context"):
                parts.append(
                    "The proof uses `sorry`, or a declaration of the project that is itself unproven "
                    "(`sorry`) in this build, which is not accepted."
                )
            elif failure["check"] == "sorry":
                parts.append("The proof uses `sorry`, which is not accepted.")
            elif failure["check"] == "axioms":
                parts.append(f"The proof depends on axioms that are not accepted: {failure['detail']}")
            elif failure["check"] not in ("lean_error", "reference_failed"):
                parts.append(f"The file was rejected ({failure['check']}): {failure['detail'][:1500]}")
        problem = "Your corrected file was checked and is not accepted.\n\n" + "\n\n".join(parts)
    return f"{problem}\n\n**Instruction:** {instruction(item)}"


class Run:
    def __init__(self, directory: Path):
        self.directory = directory
        self.items = {r["id"]: r for r in read_jsonl(directory / "items.jsonl")}

    def path(self, round_: int, name: str) -> Path:
        return self.directory / f"round{round_}.{name}.jsonl"

    def rounds_done(self) -> int:
        n = 0
        while self.path(n + 1, "verdicts").exists():
            n += 1
        return n

    def round_results(self, round_: int) -> dict[str, tuple[dict, dict | None]]:
        """(generation, verdict) per item id of a finished round; the verdict is None for an unchecked reply."""
        generations = {g["id"]: g for g in read_jsonl(self.path(round_, "generations"))}
        verdicts = {v["id"]: v for v in read_jsonl(self.path(round_, "verdicts"))}
        return {i: (g, verdicts.get(i)) for i, g in generations.items()}

    def passed(self, generation: dict, verdict: dict | None, rule: str = "strict_pass") -> bool:
        return verdict is not None and not is_malformed(generation) and bool(verdict[rule])


def sample(args: argparse.Namespace) -> None:
    config = yaml.safe_load(args.config.read_text())
    by_theorem: dict[str, list[dict]] = collections.defaultdict(list)
    for path in sorted(args.april_test.glob("*_test.jsonl")):
        for index, row in enumerate(read_jsonl(path)):
            if row["incorrect_proof"].strip() != row["correct_proof"].strip() and row.get("error"):
                by_theorem[row["src_hash"]].append({"id": f"{row['error_type']}-{index}", **row})
    rng = random.Random(config["seed"])
    theorems = rng.sample(sorted(by_theorem), min(config["sample_size"], len(by_theorem)))
    keep = ("id", "src_hash", "source", "error_type", "correct_proof", "incorrect_proof", "error", "line_at_error",
            "state_at_error")  # fmt: skip
    items = [{k: row.get(k) for k in keep} for row in (rng.choice(by_theorem[t]) for t in theorems)]
    args.run.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.run / "items.all.jsonl", items)
    # The gold proofs go through the checker first (candidate = correct_proof); `filter-gold` keeps what passes.
    write_jsonl(args.run / "gold.check_input.jsonl", [{**i, "response": i["correct_proof"]} for i in items])
    print(json.dumps({"items": len(items), "by_type": collections.Counter(i["error_type"] for i in items)}))


def filter_gold(args: argparse.Namespace) -> None:
    verdicts = {v["id"]: v for v in read_jsonl(args.run / "gold.verdicts.jsonl")}
    items = read_jsonl(args.run / "items.all.jsonl")
    kept = [i for i in items if verdicts.get(i["id"], {}).get("strict_pass")]
    dropped = collections.Counter(
        f["check"]
        for i in items
        if i not in kept
        for f in verdicts.get(i["id"], {"failures": [{"check": "unchecked"}]})["failures"]
    )
    write_jsonl(args.run / "items.jsonl", kept)
    print(json.dumps({"sampled": len(items), "kept": len(kept), "dropped_by_check": dropped}))


def requests(args: argparse.Namespace) -> None:
    run = Run(args.run)
    histories = {
        i: [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": first_user_message(item)}]
        for i, item in run.items.items()
    }
    for earlier in range(1, args.round):
        for item_id, (generation, verdict) in run.round_results(earlier).items():
            if run.passed(generation, verdict):
                histories.pop(item_id)
                continue
            histories[item_id] += [
                {"role": "assistant", "content": generation.get("content") or ""},
                {"role": "user", "content": feedback_message(generation, verdict, run.items[item_id])},
            ]
        histories = {i: h for i, h in histories.items() if len(h) == 2 * earlier + 2}
    write_jsonl(run.path(args.round, "requests"), [{"id": i, "messages": h} for i, h in histories.items()])
    print(json.dumps({"round": args.round, "requests": len(histories)}))


def check_input(args: argparse.Namespace) -> None:
    run = Run(args.run)
    rows = [
        {**run.items[g["id"]], "response": g["content"]}
        for g in read_jsonl(run.path(args.round, "generations"))
        if not is_malformed(g)
    ]
    write_jsonl(run.path(args.round, "check_input"), rows)
    print(json.dumps({"round": args.round, "to_check": len(rows)}))


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    centre = (successes + z * z / 2) / (n + z * z)
    half = z * math.sqrt(successes * (n - successes) / n + z * z / 4) / (n + z * z)
    return (round(centre - half, 4), round(centre + half, 4))


def score(args: argparse.Namespace) -> None:
    run = Run(args.run)
    config = yaml.safe_load(args.config.read_text())
    n = len(run.items)
    rounds = run.rounds_done()
    first_pass: dict[str, dict[str, int]] = {"strict_pass": {}, "paper_pass": {}}
    tokens: dict[str, int] = collections.Counter()
    last: dict[str, tuple[dict, dict | None]] = {}
    per_round = []
    for round_ in range(1, rounds + 1):
        results = run.round_results(round_)
        for item_id, (generation, verdict) in results.items():
            tokens[item_id] += generation.get("completion_tokens") or 0
            last[item_id] = (generation, verdict)
            for rule, firsts in first_pass.items():
                if run.passed(generation, verdict, rule):
                    firsts.setdefault(item_id, round_)
        per_round.append(
            {
                "round": round_,
                "requests": len(results),
                "finish_reasons": collections.Counter(
                    str(g.get("finish_reason", "error")) for g, _ in results.values()
                ),
                "completion_tokens": sum(g.get("completion_tokens") or 0 for g, _ in results.values()),
            }
        )

    def rate(rule: str, within: int) -> dict:
        k = sum(r <= within for r in first_pass[rule].values())
        return {"passed": k, "items": n, "rate": round(k / n, 4), "wilson95": wilson(k, n)}

    failed = {i: last[i] for i in run.items if i not in first_pass["strict_pass"]}
    by_type = collections.defaultdict(lambda: [0, 0])
    for item_id, item in run.items.items():
        by_type[item["error_type"]][0] += item_id in first_pass["strict_pass"]
        by_type[item["error_type"]][1] += 1
    token_counts = [tokens[i] for i in run.items]
    report = {
        "items": n,
        "rounds_scored": rounds,
        "sampling": {k: config[k] for k in ("seed", "temperature", "top_p", "max_tokens")},
        "strict": {f"within_{r}": rate("strict_pass", r) for r in range(1, rounds + 1)},
        "paper_rule": {f"within_{r}": rate("paper_pass", r) for r in range(1, rounds + 1)},
        "final_failure_types": collections.Counter(failure_type(g, v) for g, v in failed.values()),
        "round1_failure_types": collections.Counter(
            failure_type(g, v) for g, v in run.round_results(1).values() if not run.passed(g, v)
        ),
        "strict_within_last_round_by_error_type": {k: f"{a}/{b}" for k, (a, b) in sorted(by_type.items())},
        "completion_tokens_per_item": {
            "mean": round(statistics.fmean(token_counts), 1),
            "median": statistics.median(token_counts),
            "max": max(token_counts),
            "round1_mean": round(per_round[0]["completion_tokens"] / n, 1),
        },
        "per_round": per_round,
    }
    (args.run / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("sample", sample), ("filter-gold", filter_gold), ("requests", requests),
                          ("check-input", check_input), ("score", score)):  # fmt: skip
        sub = commands.add_parser(name)
        sub.set_defaults(handler=handler)
        sub.add_argument("--run", type=Path, required=True, help="run directory, outside the repository")
        if name in ("sample", "score"):
            sub.add_argument("--config", type=Path, required=True)
        if name == "sample":
            sub.add_argument("--april-test", type=Path, required=True, help="directory of APRIL's *_test.jsonl")
        if name in ("requests", "check-input"):
            sub.add_argument("--round", type=int, required=True)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
