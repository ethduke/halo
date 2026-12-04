"""Build the trace dataset of a Lean proof-repair base-rate run: one Parquet row per attempt with the conversation
sent, the model's reasoning and answer, the checker's verdict and the feedback it led to, plus a per-item outcome
table and the items. It reads a run directory of repair_rounds.py and writes outside the repository.

    python trace_dataset.py --run <run dir> --config base_rate.yaml --runs trace_runs.yaml \
        --results base_rate_results.yaml --out <dir>
"""

import argparse
import collections
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from repair_rounds import Run, failure_type, feedback_message, read_jsonl

MESSAGE = pa.struct([("role", pa.string()), ("content", pa.string())])
ATTEMPT_SCHEMA = pa.schema(
    [
        ("run", pa.string()),
        ("model", pa.string()),
        ("serving", pa.string()),
        ("provider", pa.string()),
        ("adapter", pa.string()),
        ("request_options", pa.string()),
        ("temperature", pa.float64()),
        ("top_p", pa.float64()),
        ("max_tokens", pa.int64()),
        ("seed", pa.int64()),
        ("resent_after_rate_limit", pa.bool_()),
        ("item_id", pa.string()),
        ("src_hash", pa.string()),
        ("source", pa.string()),
        ("error_type", pa.string()),
        ("round", pa.int64()),
        ("messages", pa.list_(MESSAGE)),
        ("reasoning", pa.string()),
        ("answer", pa.string()),
        ("finish_reason", pa.string()),
        ("prompt_tokens", pa.int64()),
        ("completion_tokens", pa.int64()),
        ("outcome", pa.string()),
        ("strict_pass", pa.bool_()),
        ("paper_pass", pa.bool_()),
        ("checked", pa.bool_()),
        ("compiles", pa.bool_()),
        ("checker_failures", pa.list_(pa.struct([("check", pa.string()), ("detail", pa.string())]))),
        (
            "checker_messages",
            pa.list_(
                pa.struct(
                    [("severity", pa.string()), ("line", pa.int64()), ("column", pa.int64()), ("data", pa.string())]
                )
            ),
        ),
        ("axioms", pa.list_(pa.string())),
        ("feedback", pa.string()),
        ("feedback_sent", pa.bool_()),
    ]
)
OUTCOME_SCHEMA = pa.schema(
    [
        ("run", pa.string()),
        ("model", pa.string()),
        ("item_id", pa.string()),
        ("src_hash", pa.string()),
        ("source", pa.string()),
        ("error_type", pa.string()),
        ("rounds_attempted", pa.int64()),
        ("solved_round", pa.int64()),
        ("final_outcome", pa.string()),
        ("round_outcomes", pa.list_(pa.string())),
        ("round_finish_reasons", pa.list_(pa.string())),
        ("completion_tokens", pa.int64()),
    ]
)
PASS = "pass"


def rate_limited_ids(run: Run, round_: int) -> set[str]:
    """Item ids whose first request of the round the hosted API refused, read from the round's first-pass file."""
    path = run.path(round_, "generations.firstpass")
    return {g["id"] for g in read_jsonl(path) if "error" in g} if path.exists() else set()


def attempt_rows(key: str, run: Run, config: dict, launch: dict) -> list[dict]:
    """One row per request of every scored round; raises if a stored request differs from the history rebuilt here."""
    entry = config["models"][launch["entry"]]
    model, _, provider = entry["model"].partition(":")
    fixed = {
        "run": key,
        "model": model,
        "serving": entry["server"],
        "provider": provider or None,
        "adapter": launch.get("adapter"),
        "request_options": json.dumps(entry.get("request") or entry.get("chat_template_args", {}), sort_keys=True),
        **{k: launch.get(k, config[k]) for k in ("temperature", "top_p", "max_tokens")},
    }
    rows = []
    feedback_of: dict[str, str] = {}
    for round_ in range(1, run.rounds_done() + 1):
        requests = {r["id"]: r["messages"] for r in read_jsonl(run.path(round_, "requests"))}
        resent = rate_limited_ids(run, round_)
        results = run.round_results(round_)
        for item_id, feedback in feedback_of.items():
            if item_id in requests and requests[item_id][-1]["content"] != feedback:
                raise ValueError(f"{key} round {round_} {item_id}: the stored request does not end in the feedback")
        sent_on = {i for i in feedback_of if i in requests}
        for row in rows:
            if row["round"] == round_ - 1:
                row["feedback_sent"] = row["item_id"] in sent_on
        feedback_of = {}
        for item_id, (generation, verdict) in results.items():
            item = run.items[item_id]
            passed = run.passed(generation, verdict)
            feedback = None if passed else feedback_message(generation, verdict)
            if feedback:
                feedback_of[item_id] = feedback
            rows.append(
                {
                    **fixed,
                    "seed": generation.get("seed"),
                    "resent_after_rate_limit": item_id in resent,
                    "item_id": item_id,
                    **{k: item[k] for k in ("src_hash", "source", "error_type")},
                    "round": round_,
                    "messages": requests[item_id],
                    "reasoning": generation.get("reasoning"),
                    "answer": generation.get("content") or "",
                    "finish_reason": generation.get("finish_reason"),
                    "prompt_tokens": generation.get("prompt_tokens"),
                    "completion_tokens": generation.get("completion_tokens"),
                    "outcome": PASS if passed else failure_type(generation, verdict),
                    "strict_pass": passed,
                    "paper_pass": run.passed(generation, verdict, "paper_pass"),
                    "checked": verdict is not None,
                    "compiles": verdict["compiles"] if verdict else None,
                    "checker_failures": verdict["failures"] if verdict else None,
                    "checker_messages": verdict["messages"] if verdict else None,
                    "axioms": verdict["axioms"] if verdict else None,
                    "feedback": feedback,
                    "feedback_sent": False,
                }
            )
    return rows


def outcome_rows(attempts: list[dict]) -> list[dict]:
    by_item: dict[str, list[dict]] = collections.defaultdict(list)
    for row in attempts:
        by_item[row["item_id"]].append(row)
    rows = []
    for item_rows in by_item.values():
        first, last = item_rows[0], item_rows[-1]
        rows.append(
            {
                **{k: first[k] for k in ("run", "model", "item_id", "src_hash", "source", "error_type")},
                "rounds_attempted": len(item_rows),
                "solved_round": last["round"] if last["strict_pass"] else None,
                "final_outcome": last["outcome"],
                "round_outcomes": [r["outcome"] for r in item_rows],
                "round_finish_reasons": [r["finish_reason"] for r in item_rows],
                "completion_tokens": sum(r["completion_tokens"] or 0 for r in item_rows),
            }
        )
    return rows


def verify_against_record(key: str, outcomes: list[dict], measured: dict) -> None:
    """Raise unless the rows reproduce the strict pass counts of `measured`, a run's report or its recorded results."""
    for within, expected in measured["strict"].items():
        limit = int(within.removeprefix("within_"))
        passed = sum(o["solved_round"] is not None and o["solved_round"] <= limit for o in outcomes)
        if passed != expected["passed"] or len(outcomes) != measured["items"]:
            raise ValueError(
                f"{key} {within}: {passed} of {len(outcomes)} rows pass, the record holds "
                f"{expected['passed']} of {measured['items']}"
            )


def write_parquet(path: Path, rows: list[dict], schema: pa.Schema | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="directory holding one run directory per model")
    parser.add_argument("--config", type=Path, required=True, help="base_rate.yaml of the run")
    parser.add_argument("--runs", type=Path, required=True, help="trace_runs.yaml naming the run directories")
    parser.add_argument("--results", type=Path, required=True, help="base_rate_results.yaml the rows must reproduce")
    parser.add_argument("--out", type=Path, required=True, help="output directory, outside the repository")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    measured = yaml.safe_load(args.results.read_text())["models"]
    stats: dict = {"attempts": {}, "strict_passed_within": {}}
    all_outcomes = []
    for key, launch in yaml.safe_load(args.runs.read_text())["runs"].items():
        run = Run(args.run / key)
        attempts = attempt_rows(key, run, config, launch)
        outcomes = outcome_rows(attempts)
        verify_against_record(key, outcomes, json.loads((run.directory / "report.json").read_text()))
        if key in measured:
            verify_against_record(key, outcomes, measured[key])
        write_parquet(args.out / "attempts" / f"{key}.parquet", attempts, ATTEMPT_SCHEMA)
        all_outcomes += outcomes
        by_round = collections.Counter(a["round"] for a in attempts)
        stats["attempts"][key] = {f"round_{r}": n for r, n in sorted(by_round.items())}
        stats["strict_passed_within"][key] = {
            f"within_{r}": sum(o["solved_round"] is not None and o["solved_round"] <= r for o in outcomes)
            for r in sorted(by_round)
        }
    write_parquet(args.out / "outcomes" / "outcomes.parquet", all_outcomes, OUTCOME_SCHEMA)
    items = read_jsonl(args.run / "items.jsonl")
    write_parquet(args.out / "items" / "items.parquet", items)
    stats["outcome_rows"] = len(all_outcomes)
    stats["items"] = len(items)
    stats["file_bytes"] = {str(p.relative_to(args.out)): p.stat().st_size for p in sorted(args.out.rglob("*.parquet"))}
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
