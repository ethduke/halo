"""Build the trace dataset of a Lean proof-repair base-rate run: one Parquet row per attempt with the conversation
sent, the model's reasoning and answer, the checker's verdict, a later checker's verdict on the same answer and the
feedback sent, plus a per-item outcome table, the items and the answers forced from prefilled reasoning. It reads a
run directory of repair_rounds.py and writes outside the repository.

    python trace_dataset.py --run <run dir> --scores <scoring dir> --config base_rate.yaml --runs trace_runs.yaml \
        --results base_rate_results.yaml --diagnostics length_diagnostics_results.yaml --regrade <regrade dir> \
        --out <dir>
"""

import argparse
import collections
import itertools
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from repair_rounds import Run, failure_type, feedback_message, is_malformed, read_jsonl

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
        ("checker", pa.string()),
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
        ("regrade_checker", pa.string()),
        ("regrade_strict_pass", pa.bool_()),
        ("regrade_paper_pass", pa.bool_()),
        ("regrade_cut_off", pa.bool_()),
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
        ("regrade_solved_round", pa.int64()),
    ]
)
FORCED_ONLY = {
    "continuation_id": pa.string(),
    "continues_run": pa.string(),
    "reasoning_tokens_kept": pa.int64(),
    "source_reasoning": pa.string(),
}
FORCED_DROPPED = {
    "adapter",
    "resent_after_rate_limit",
    "round",
    "reasoning",
    "feedback",
    "feedback_sent",
    "regrade_checker",
    "regrade_strict_pass",
    "regrade_paper_pass",
    "regrade_cut_off",
}
FORCED_SCHEMA = pa.schema(
    [*FORCED_ONLY.items(), *((f.name, f.type) for f in ATTEMPT_SCHEMA if f.name not in FORCED_DROPPED)]
)
PASS = "pass"


class ResumedRun(Run):
    """A run whose later rounds were generated and checked by another job, which wrote them to its own directory
    as `<prefix>.roundN.<name>.jsonl`."""

    def __init__(self, directory: Path, resumed: Path, prefix: str):
        super().__init__(directory)
        self.resumed = resumed
        self.prefix = prefix

    def path(self, round_: int, name: str) -> Path:
        elsewhere = self.resumed / f"{self.prefix}.round{round_}.{name}.jsonl"
        return elsewhere if elsewhere.exists() else super().path(round_, name)

    def is_resumed(self, round_: int) -> bool:
        return self.path(round_, "verdicts").parent == self.resumed


def rate_limited_ids(run: Run, round_: int) -> set[str]:
    """Item ids whose first request of the round the hosted API refused, read from the round's first-pass file."""
    path = run.path(round_, "generations.firstpass")
    return {g["id"] for g in read_jsonl(path) if "error" in g} if path.exists() else set()


def regrade_verdicts(directory: Path, key: str, launch: dict) -> dict[tuple[int, str], dict]:
    """The later checker's verdict per (round, item id) of a run, from the regrade directory or the run's own file."""
    if "regrade_file" in launch:
        return {(1, v["id"]): v for v in read_jsonl(directory / launch["regrade_file"])}
    verdicts = {}
    for verdict in read_jsonl(directory / "verdicts.jsonl"):
        run_key, round_, item_id = verdict["id"].split("|")
        if run_key == key:
            verdicts[int(round_.removeprefix("round")), item_id] = verdict
    return verdicts


def attempt_rows(key: str, run: Run, config: dict, launch: dict, regrade: dict, regrade_checker: str) -> list[dict]:
    """One row per request of every scored round; raises if a stored request differs from the history rebuilt here,
    or if a finished answer the run's checker read has no verdict of the later checker."""
    entry = config["models"][launch["entry"]]
    model, _, provider = entry["model"].partition(":")
    fixed = {
        "run": key,
        "model": model,
        "serving": entry["server"],
        "provider": provider or None,
        "adapter": launch.get("adapter"),
        "checker": launch.get("checker"),
        "regrade_checker": regrade_checker,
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
        checkers = {}
        if isinstance(run, ResumedRun) and run.is_resumed(round_):
            checkers = {"checker": launch["resumed"]["checker"]}
            if regrade_checker == launch.get("checker"):
                checkers["regrade_checker"] = launch["resumed"]["checker"]
        for item_id, (generation, verdict) in results.items():
            item = run.items[item_id]
            passed = run.passed(generation, verdict)
            again = verdict if launch.get("checker") == regrade_checker else regrade.get((round_, item_id))
            if verdict is not None and again is None and not is_malformed(generation):
                raise ValueError(f"{key} round {round_} {item_id}: a finished answer is missing from the regrade")
            feedback = None if passed else feedback_message(generation, verdict)
            if feedback:
                feedback_of[item_id] = feedback
            rows.append(
                {
                    **fixed,
                    **checkers,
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
                    "regrade_strict_pass": bool(again["strict_pass"]) if again else None,
                    "regrade_paper_pass": bool(again["paper_pass"]) if again else None,
                    "regrade_cut_off": bool(again["cut_off"]) if again else None,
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
                "regrade_solved_round": next((r["round"] for r in item_rows if r["regrade_strict_pass"]), None),
            }
        )
    return rows


def passed_within(outcomes: list[dict], column: str = "solved_round") -> list[int]:
    """Items passed within 1, 2, ... rounds, up to the run's last round."""
    rounds = max(o["rounds_attempted"] for o in outcomes)
    return [sum(o[column] is not None and o[column] <= r for o in outcomes) for r in range(1, rounds + 1)]


def verify_against_record(key: str, counts: list[int], recorded: list[int]) -> None:
    """Raise unless the rows' pass counts within each round equal a recorded list of them."""
    if counts != recorded:
        raise ValueError(f"{key}: the rows pass {counts} within each round, the record holds {recorded}")


def forced_rows(run: Run, source: Run, config: dict, launch: dict) -> list[dict]:
    """One row per answer continued from the first tokens of a cut answer's reasoning; raises unless each request
    repeats its source request and carries that answer's reasoning, less the marker that closed it."""
    entry = config["models"][launch["entry"]]
    fixed = {
        "run": run.directory.name,
        "continues_run": source.directory.name,
        "model": entry["model"],
        "serving": entry["server"],
        "provider": None,
        "checker": launch["checker"],
        "request_options": json.dumps(entry.get("chat_template_args", {}), sort_keys=True),
        **{k: launch.get(k, config[k]) for k in ("temperature", "top_p", "max_tokens")},
    }
    source_requests = {r["id"]: r["messages"] for r in read_jsonl(source.path(1, "requests"))}
    cut = {i: g for i, (g, _) in source.round_results(1).items() if g["finish_reason"] == "length"}
    requests = {r["id"]: r for r in read_jsonl(run.path(1, "requests"))}
    rows = []
    for continuation_id, (generation, verdict) in run.round_results(1).items():
        request = requests[continuation_id]
        item_id, _, kept = continuation_id.partition("@")
        if request["messages"] != source_requests[item_id] or int(kept) != request["thinking_tokens"]:
            raise ValueError(f"{continuation_id}: the request differs from its source request or its id")
        if request["thinking"] != cut[item_id]["reasoning"].removesuffix(launch["closing_marker"]):
            raise ValueError(f"{continuation_id}: the prefilled reasoning is not the cut answer's")
        item = run.items[continuation_id]
        rows.append(
            {
                **fixed,
                "continuation_id": continuation_id,
                "item_id": item_id,
                "reasoning_tokens_kept": request["thinking_tokens"],
                "source_reasoning": request["thinking"],
                "seed": generation["seed"],
                **{k: item[k] for k in ("src_hash", "source", "error_type")},
                "messages": request["messages"],
                "answer": generation["content"],
                "finish_reason": generation["finish_reason"],
                "prompt_tokens": generation["prompt_tokens"],
                "completion_tokens": generation["completion_tokens"],
                "outcome": PASS if run.passed(generation, verdict) else failure_type(generation, verdict),
                "strict_pass": run.passed(generation, verdict),
                "paper_pass": run.passed(generation, verdict, "paper_pass"),
                "checked": verdict is not None,
                "compiles": verdict["compiles"] if verdict else None,
                "checker_failures": verdict["failures"] if verdict else None,
                "checker_messages": verdict["messages"] if verdict else None,
                "axioms": verdict["axioms"] if verdict else None,
            }
        )
    if {r["item_id"] for r in rows} != set(cut):
        raise ValueError("the continued items are not the source run's cut round-1 answers")
    return rows


def summarize_forced(rows: list[dict]) -> dict:
    """The counts of the forced answers in the layout of the diagnostics record."""
    answers: dict[int, dict[str, str]] = collections.defaultdict(dict)
    for row in rows:
        answers[row["reasoning_tokens_kept"]][row["item_id"]] = row["answer"]
    cuts = sorted(answers)
    return {
        "by_reasoning_tokens_kept": {
            kept: {
                "continuations": len(answers[kept]),
                "hit_answer_limit": sum(
                    r["finish_reason"] == "length" for r in rows if r["reasoning_tokens_kept"] == kept
                ),
                "strict_pass": sum(r["strict_pass"] for r in rows if r["reasoning_tokens_kept"] == kept),
            }
            for kept in cuts
        },
        "items_passing_at_any_cut_point": len({r["item_id"] for r in rows if r["strict_pass"]}),
        "identical_answers": {
            f"{a}_and_{b}": sum(answers[a][i] == answers[b][i] for i in answers[a])
            for a, b in itertools.pairwise(cuts)
        },
    }


def verify_forced_against_record(counts: dict, recorded: dict) -> None:
    """Raise unless the forced answers' counts equal the diagnostics record's, key for key."""
    for key, value in counts.items():
        kept = (
            {cut: {k: recorded[key][cut][k] for k in by} for cut, by in value.items()}
            if key == "by_reasoning_tokens_kept"
            else recorded[key]
        )
        if value != kept:
            raise ValueError(f"forced answers {key}: the rows give {value}, the record holds {kept}")


def write_runs(
    runs: dict,
    roots: dict[str, Path],
    config: dict,
    results: dict,
    regrade_root: Path,
    regrade_checker: str | None,
    out: Path,
) -> tuple[dict, list[dict], dict[str, dict]]:
    """Write one attempts file per run under `out`, raising unless each run's rows reproduce its recorded pass
    counts. With no `regrade_checker` a run's own checker fills the regrade columns. Returns the counts written,
    the runs' outcome rows and each run's items."""
    stats: dict = {"attempts": {}, "strict_passed_within": {}, "regrade_strict_passed_within": {}}
    all_outcomes, items = [], {}
    for key, launch in runs.items():
        directory = roots[launch.get("root", "run")] / launch.get("directory", key)
        if "resumed" in launch:
            resumed = launch["resumed"]
            run = ResumedRun(directory, roots[resumed["root"]] / resumed["directory"], resumed["prefix"])
        else:
            run = Run(directory)
        later = regrade_checker or launch["checker"]
        regrade = regrade_verdicts(regrade_root, key, launch) if regrade_checker else {}
        attempts = attempt_rows(key, run, config, launch, regrade, later)
        outcomes = outcome_rows(attempts)
        records = [launch["strict_passed_within"]] if "strict_passed_within" in launch else []
        if (run.directory / "report.json").exists():
            report = json.loads((run.directory / "report.json").read_text())
            records.append([w["passed"] for w in report["strict"].values()])
        if key in results["models"]:
            records.append([w["passed"] for w in results["models"][key]["strict"].values()])
        if not records:
            raise ValueError(f"{key}: no report.json, no entry in the results file and no strict_passed_within")
        for recorded in records:
            verify_against_record(key, passed_within(outcomes), recorded)
        if key in results.get(f"regrade_{regrade_checker}", {}):
            verify_against_record(
                f"{key} regraded",
                passed_within(outcomes, "regrade_solved_round"),
                results[f"regrade_{regrade_checker}"][key]["strict"],
            )
        write_parquet(out / f"{key}.parquet", attempts, ATTEMPT_SCHEMA)
        all_outcomes += outcomes
        items[key] = run.items
        by_round = collections.Counter(a["round"] for a in attempts)
        stats["attempts"][key] = {f"round_{r}": n for r, n in sorted(by_round.items())}
        stats["strict_passed_within"][key] = passed_within(outcomes)
        stats["regrade_strict_passed_within"][key] = passed_within(outcomes, "regrade_solved_round")
        stats.setdefault("cut_at_token_limit", {})[key] = [
            sum(a["finish_reason"] == "length" for a in attempts if a["round"] == r) for r in sorted(by_round)
        ]
    return stats, all_outcomes, items


def write_parquet(path: Path, rows: list[dict], schema: pa.Schema | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="directory holding one run directory per model")
    parser.add_argument("--scores", type=Path, required=True, help="directory holding the later scoring runs")
    parser.add_argument("--config", type=Path, required=True, help="base_rate.yaml of the run")
    parser.add_argument("--runs", type=Path, required=True, help="trace_runs.yaml naming the run directories")
    parser.add_argument("--results", type=Path, required=True, help="base_rate_results.yaml the rows must reproduce")
    parser.add_argument("--diagnostics", type=Path, required=True, help="length_diagnostics_results.yaml")
    parser.add_argument("--regrade", type=Path, required=True, help="directory of the later checker's verdicts")
    parser.add_argument("--out", type=Path, required=True, help="output directory, outside the repository")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    results = yaml.safe_load(args.results.read_text())
    traced = yaml.safe_load(args.runs.read_text())
    roots = {"run": args.run, "scores": args.scores}
    stats, outcomes, _ = write_runs(
        traced["runs"], roots, config, results, args.regrade, traced["regrade_checker"], args.out / "attempts"
    )
    write_parquet(args.out / "outcomes" / "outcomes.parquet", outcomes, OUTCOME_SCHEMA)
    stats["outcome_rows"] = len(outcomes)
    fresh, fresh_outcomes, fresh_items = write_runs(
        traced["fresh_eval"]["runs"], roots, config, results, args.regrade, None, args.out / "fresh_eval"
    )
    write_parquet(args.out / "fresh_eval_outcomes" / "outcomes.parquet", fresh_outcomes, OUTCOME_SCHEMA)
    if len({json.dumps(i, sort_keys=True) for i in fresh_items.values()}) != 1:
        raise ValueError("the fresh eval's runs do not share one item file")
    fresh_item_rows = list(next(iter(fresh_items.values())).values())
    write_parquet(args.out / "fresh_eval_items" / "items.parquet", fresh_item_rows)
    stats["fresh_eval"] = {**fresh, "outcome_rows": len(fresh_outcomes), "items": len(fresh_item_rows)}
    forced = traced["forced_answers"]
    forced_answers = forced_rows(Run(args.run / forced["run"]), Run(args.run / forced["continues"]), config, forced)
    stats["forced_answers"] = summarize_forced(forced_answers)
    verify_forced_against_record(
        stats["forced_answers"], yaml.safe_load(args.diagnostics.read_text())[forced["record"]]
    )
    write_parquet(args.out / "forced_answers" / "forced_answers.parquet", forced_answers, FORCED_SCHEMA)
    items = read_jsonl(args.run / "items.jsonl")
    write_parquet(args.out / "items" / "items.parquet", items)
    stats["items"] = len(items)
    stats["file_bytes"] = {str(p.relative_to(args.out)): p.stat().st_size for p in sorted(args.out.rglob("*.parquet"))}
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
