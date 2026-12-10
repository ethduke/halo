"""Build the self-sampling configs of the Lean proof-repair trace dataset: one Parquet row per answer to a training
prompt in the round-0 rejection sampling (the base model's first-round answers, its second-round repairs, the later
resampling of rarely solved prompts and a larger model's first answers and repairs, passes and fails), with the
conversation sent and the checker's verdict, plus the prompts' items. It reads the sampling run directories and
writes outside the repository.

    python sampling_traces.py --sampling <round0 dir> --hard <hard-prompt dir> --teacher <teacher dir> \\
        --teacher-results small_teacher_pilot_results.yaml --repair <repair dir> \\
        --repair-results small_repair_results.yaml --config base_rate.yaml --runs trace_runs.yaml --out <dir>
"""

import argparse
import collections
import json
from pathlib import Path

import pyarrow as pa
import yaml
from repair_rounds import failure_type, is_malformed, read_jsonl
from trace_dataset import ATTEMPT_SCHEMA, PASS, write_parquet

UNGRADED = "ungraded"
ROUND2_SUFFIX = ".r2"
VERDICT_COLUMNS = ("compiles", "checker_failures", "checker_messages", "axioms")
SAMPLING_SCHEMA = pa.schema(
    [
        ("answer_id", pa.string()),
        ("item_id", pa.string()),
        ("sampling_run", pa.string()),
        ("stage", pa.string()),
        ("answers_to", pa.string()),
        ("group", pa.string()),
        *[
            ATTEMPT_SCHEMA.field(name)
            for name in (
                "model",
                "serving",
                "provider",
                "request_options",
                "temperature",
                "top_p",
                "max_tokens",
                "seed",
                "source",
                "error_type",
                "round",
                "messages",
                "reasoning",
                "answer",
                "finish_reason",
                "prompt_tokens",
                "completion_tokens",
                "checker",
                "outcome",
                "strict_pass",
                "paper_pass",
                "checked",
                *VERDICT_COLUMNS,
            )
        ],
        ("graded", pa.bool_()),
    ]
)


def is_gradable(generation: dict, verdict: dict | None, ungradable_checks: set[str]) -> bool:
    """Whether the answer counts as a pass or a fail: an unreadable answer is a fail, and an answer with no verdict,
    or with a verdict that says nothing about the proof, counts as neither."""
    if is_malformed(generation):
        return True
    return verdict is not None and not any(f["check"] in ungradable_checks for f in verdict["failures"])


def answer_row(
    generation: dict, messages: list[dict], verdict: dict | None, item: dict, ungradable_checks: set[str]
) -> dict:
    """The columns of one answer that its generation, request, verdict and item give."""
    answer_id = generation["id"]
    second = answer_id.endswith(ROUND2_SUFFIX)
    graded = is_gradable(generation, verdict, ungradable_checks)
    readable = verdict is not None and not is_malformed(generation)
    passed = graded and readable and bool(verdict["strict_pass"]) and not verdict.get("cut_off")
    paper = graded and readable and bool(verdict["paper_pass"])
    return {
        "answer_id": answer_id,
        "item_id": item["id"],
        "answers_to": answer_id.removesuffix(ROUND2_SUFFIX) if second else None,
        **{k: item[k] for k in ("group", "source", "error_type")},
        "seed": generation["seed"],
        "round": 2 if second else 1,
        "messages": messages,
        "reasoning": generation.get("reasoning"),
        "answer": generation.get("content") or "",
        "finish_reason": generation.get("finish_reason"),
        "prompt_tokens": generation.get("prompt_tokens"),
        "completion_tokens": generation.get("completion_tokens"),
        "graded": graded,
        "outcome": PASS if passed else failure_type(generation, verdict) if graded else UNGRADED,
        "strict_pass": passed if graded else None,
        "paper_pass": paper if graded else None,
        "checked": verdict is not None,
        "compiles": verdict["compiles"] if verdict else None,
        "checker_failures": verdict["failures"] if verdict else None,
        "checker_messages": verdict["messages"] if verdict else None,
        "axioms": verdict["axioms"] if verdict else None,
    }


def served_by(config: dict, entry_key: str) -> dict:
    """The columns every answer shares: the model, its route and the sampling settings."""
    entry = config["models"][entry_key]
    model, _, provider = entry["model"].partition(":")
    return {
        "model": model,
        "serving": entry["server"],
        "provider": provider or None,
        "request_options": json.dumps(entry.get("request", {}), sort_keys=True),
        **{k: config[k] for k in ("temperature", "top_p", "max_tokens")},
    }


def answer_rows(sampling: Path, config: dict, launch: dict) -> list[dict]:
    """One row per answer of the sampling runs; raises if an answer has no stored request or item."""
    fixed = served_by(config, launch["entry"])
    ungradable = set(launch["ungradable_checks"])
    regraded = {v["id"] for v in read_jsonl(sampling / launch["regrade_file"])}
    followup_verdicts = {v["id"]: v for v in read_jsonl(sampling / launch["followup_verdicts"])}
    rows = []
    for name in launch["runs"]:
        run = sampling / name
        items = {r["id"]: r for r in read_jsonl(run / "items.jsonl")}
        first_verdicts = {v["id"]: v for v in read_jsonl(run / "k4.verdicts.jsonl")}
        for tag, verdicts in (("k4", first_verdicts), ("fu", followup_verdicts)):
            requests = {r["id"]: r["messages"] for r in read_jsonl(run / f"{tag}.requests.jsonl")}
            for generation in read_jsonl(run / f"{tag}.generations.jsonl"):
                answer_id = generation["id"]
                item = items[answer_id.split("#")[0]]
                row = answer_row(generation, requests[answer_id], verdicts.get(answer_id), item, ungradable)
                checker = launch["first_round_checker"] if tag == "k4" else launch["followup_checker"]
                rows.append(
                    {
                        **fixed,
                        **row,
                        "sampling_run": name,
                        "stage": "second_round" if row["round"] == 2 else "first_four" if tag == "k4" else "top_up",
                        "checker": launch["regrade_checker"] if answer_id in regraded else checker,
                    }
                )
    return rows


def hard_rows(directory: Path, config: dict, launch: dict) -> list[dict]:
    """One row per answer of the later first-round sampling of the rarely solved prompts, as `answer_rows` gives."""
    fixed = served_by(config, launch["entry"])
    ungradable = set(launch["ungradable_checks"])
    hard = launch["hard"]
    items = {r["id"]: r for r in read_jsonl(directory / "items.jsonl")}
    rows = []
    for tag in hard["tags"]:
        requests = {r["id"]: r["messages"] for r in read_jsonl(directory / f"{tag}.requests.jsonl")}
        verdicts = {v["id"]: v for v in read_jsonl(directory / f"{tag}.verdicts.jsonl")}
        for generation in read_jsonl(directory / f"{tag}.generations.jsonl"):
            answer_id = generation["id"]
            item = items[answer_id.split("#")[0]]
            row = answer_row(generation, requests[answer_id], verdicts.get(answer_id), item, ungradable)
            rows.append(
                {**fixed, **row, "sampling_run": f"hard-{tag}", "stage": "hard_resample", "checker": hard["checker"]}
            )
    return rows


def teacher_rows(directory: Path, config: dict, launch: dict) -> list[dict]:
    """One row per answer of the teacher model to the sampling's prompts, one answer a prompt, as `answer_rows` gives."""
    teacher = launch["teacher"]
    fixed = served_by(config, teacher["entry"])
    ungradable = set(launch["ungradable_checks"])
    verdicts = {v["id"]: v for v in read_jsonl(directory / teacher["verdicts"])}
    rows = []
    for tag, items_file in teacher["parts"].items():
        items = {r["id"]: r for r in read_jsonl(directory / items_file)}
        requests = {r["id"]: r["messages"] for r in read_jsonl(directory / f"{tag}.requests.jsonl")}
        for generation in read_jsonl(directory / f"{tag}.generations.jsonl"):
            answer_id = generation["id"]
            item = items[answer_id.split("#")[0]]
            row = answer_row(generation, requests[answer_id], verdicts.get(answer_id), item, ungradable)
            rows.append(
                {
                    **fixed,
                    **row,
                    "sampling_run": f"teacher-{tag}",
                    "stage": "teacher_first",
                    "checker": teacher["checker"],
                }
            )
    return rows


def repair_rows(directory: Path, config: dict, launch: dict) -> list[dict]:
    """One row per answer of the teacher model to a failed first-round answer and its feedback, as `answer_rows`
    gives; raises unless each request shows the attempt its item names. The stored ids repeat the teacher's
    first-round ids, so `answer_id` is the attempt's id with `.s` and the answer's number."""
    teacher = launch["teacher"]
    repair = teacher["repair"]
    fixed = served_by(config, teacher["entry"])
    ungradable = set(launch["ungradable_checks"])
    items = {r["id"]: r for r in read_jsonl(directory / "items.jsonl")}
    requests = {r["id"]: r["messages"] for r in read_jsonl(directory / f"{repair['tag']}.requests.jsonl")}
    verdicts = {v["id"]: v for v in read_jsonl(directory / f"{repair['tag']}.verdicts.jsonl")}
    rows = []
    for generation in read_jsonl(directory / f"{repair['tag']}.generations.jsonl"):
        answer_id = generation["id"]
        item = items[answer_id.split("#")[0]]
        if requests[answer_id][2]["content"] != item["attempt_content"]:
            raise ValueError(f"{answer_id}: the request does not show the attempt its item names")
        row = answer_row(generation, requests[answer_id], verdicts.get(answer_id), item, ungradable)
        rows.append(
            {
                **fixed,
                **row,
                "answer_id": f"{item['attempt_id']}.s{answer_id.rpartition('#s')[2]}",
                "round": 2,
                "answers_to": item["attempt_id"],
                "sampling_run": "teacher-repair",
                "stage": "teacher_second",
                "checker": repair["checker"],
            }
        )
    return rows


def summarize_repair(rows: list[dict], directory: Path, token_mark: int) -> dict:
    """The counts of the teacher's repair rows under the keys of that sampling's results file."""
    items = read_jsonl(directory / "items.jsonl")
    unsolved = {i["id"] for i in items if i["item_passes"] == 0}
    passes = [r for r in rows if r["strict_pass"]]
    short = [r for r in passes if r["completion_tokens"] <= token_mark]
    return {
        "prompts": {
            "count": len(items),
            "attempt_kinds": dict(collections.Counter(i["attempt_kind"] for i in items)),
            "mini_passed_none_of_its_graded_answers": len(unsolved),
        },
        "answers": len(rows),
        "answers_cut_off_at_max_tokens": sum(r["finish_reason"] == "length" for r in rows),
        "strict_pass": len(passes),
        "prompts_with_a_pass": len({r["item_id"] for r in passes}),
        f"strict_pass_within_{token_mark}_tokens": len(short),
        f"prompts_with_a_pass_within_{token_mark}_tokens": len({r["item_id"] for r in short}),
        "where_mini_passed_none": {
            "prompts": len(unsolved),
            "with_a_pass": len({r["item_id"] for r in passes} & unsolved),
            f"with_a_pass_within_{token_mark}_tokens": len({r["item_id"] for r in short} & unsolved),
        },
    }


def summarize_teacher(rows: list[dict]) -> dict:
    """The counts of the teacher rows under the keys of that sampling's results file."""
    pilot = [r for r in rows if r["sampling_run"] == "teacher-pilot"]
    return {
        "small_low": {
            "strict_pass": sum(bool(r["strict_pass"]) for r in pilot),
            "stopped_at_token_limit": sum(r["finish_reason"] == "length" for r in pilot),
        },
        "full_set": {
            "prompts": len({r["item_id"] for r in rows}),
            "finished_and_graded": sum(r["checked"] for r in rows),
            "stopped_at_token_limit": sum(r["finish_reason"] == "length" for r in rows),
            "strict_pass": sum(bool(r["strict_pass"]) for r in rows),
        },
    }


def summarize_hard(rows: list[dict], directory: Path, token_cap: int) -> dict:
    """The counts of the hard-prompt rows under the keys of that sampling's own summary.json."""
    prior = {r["id"]: r["prior_passes"] for r in read_jsonl(directory / "items.jsonl")}

    def counts(answers: list[dict]) -> dict:
        passes = [r for r in answers if r["strict_pass"]]
        fitting = [r for r in passes if r["prompt_tokens"] + r["completion_tokens"] <= token_cap]
        return {
            "prompts_sampled": len({r["item_id"] for r in answers}),
            "answers": len(answers),
            "passes": len(passes),
            "passes_fit_token_cap": len(fitting),
            "prompts_with_a_pass": len({r["item_id"] for r in passes}),
            "prompts_with_a_fitting_pass": len({r["item_id"] for r in fitting}),
        }

    graded = [r for r in rows if r["graded"]]
    total = counts(graded)
    return {
        **{k: total[k] for k in ("prompts_sampled", "answers", "passes", "passes_fit_token_cap")},
        "no_prior_pass": counts([r for r in graded if prior[r["item_id"]] == 0]),
        "one_prior_pass": counts([r for r in graded if prior[r["item_id"]] == 1]),
        "answers_cut_off_at_max_tokens": sum(r["finish_reason"] == "length" for r in rows),
        "not_graded": {"ungradable": len(rows) - len(graded)},
    }


def summarize(rows: list[dict], token_cap: int) -> dict:
    """The counts of `rows` under the keys of the sampling's own summary.json, for the ones this table can give."""
    graded = [r for r in rows if r["graded"]]
    first = [r for r in graded if r["round"] == 1]
    second = [r for r in graded if r["round"] == 2]
    passed = {r["answer_id"] for r in graded if r["strict_pass"]}
    per_item = collections.defaultdict(list)
    for row in first:
        per_item[row["item_id"]].append(row["strict_pass"])
    # A second-round pass counts only where the attempt it answered still fails.
    kept_second = [r for r in second if r["strict_pass"] and r["answers_to"] not in passed]

    def fit(answers: list[dict]) -> int:
        return sum(r["prompt_tokens"] + r["completion_tokens"] <= token_cap for r in answers)

    return {
        "items": len({r["item_id"] for r in rows}),
        "graded_items": len(per_item),
        "first_round": {
            "answers": len(first),
            "passes": sum(r["strict_pass"] for r in first),
            "fit_token_cap": fit([r for r in first if r["strict_pass"]]),
            "items_with_a_pass": sum(any(p) for p in per_item.values()),
            "items_with_no_pass": sum(not any(p) for p in per_item.values()),
        },
        "round2": {
            "answers": len(second),
            "passes": len(kept_second),
            "fit_token_cap": fit(kept_second),
            "dropped_attempt_now_passes": sum(r["strict_pass"] for r in second) - len(kept_second),
        },
        "grpo_groups": sum(any(p) and not all(p) for p in per_item.values()),
    }


def verify_against_summary(counts: dict, recorded: dict) -> None:
    """Raise unless every count of `counts` equals the recorded summary's, key for key."""
    for key, value in counts.items():
        expected = recorded[key]
        if isinstance(value, dict):
            expected = {k: expected[k] for k in value}
        if value != expected:
            raise ValueError(f"{key}: the rows give {value}, the sampling's summary holds {expected}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sampling", type=Path, required=True, help="directory holding the sampling run directories")
    parser.add_argument("--hard", type=Path, required=True, help="directory of the hard-prompt sampling")
    parser.add_argument("--teacher", type=Path, required=True, help="directory of the teacher model's sampling")
    parser.add_argument("--teacher-results", type=Path, required=True, help="results file the teacher rows reproduce")
    parser.add_argument("--repair", type=Path, required=True, help="directory of the teacher model's repairs")
    parser.add_argument("--repair-results", type=Path, required=True, help="results file the repair rows reproduce")
    parser.add_argument("--config", type=Path, required=True, help="base_rate.yaml the answers were generated with")
    parser.add_argument("--runs", type=Path, required=True, help="trace_runs.yaml, for its self_sampling section")
    parser.add_argument("--out", type=Path, required=True, help="output directory, outside the repository")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    launch = yaml.safe_load(args.runs.read_text())["self_sampling"]
    rows = answer_rows(args.sampling, config, launch)
    hard = hard_rows(args.hard, config, launch)
    if len({r["answer_id"] for r in rows + hard}) != len(rows) + len(hard):
        raise ValueError("two answers of the sampling runs share an id")
    counts = summarize(rows, launch["token_cap"])
    verify_against_summary(counts, json.loads((args.sampling / launch["summary"]).read_text()))
    hard_counts = summarize_hard(hard, args.hard, launch["token_cap"])
    verify_against_summary(hard_counts, json.loads((args.hard / launch["hard"]["summary"]).read_text()))
    both = summarize(rows + hard, launch["token_cap"])
    verify_against_summary(both, json.loads((args.sampling / launch["hard"]["summary_with_first"]).read_text()))
    teacher = teacher_rows(args.teacher, config, launch)
    teacher_counts = summarize_teacher(teacher)
    verify_against_summary(teacher_counts, yaml.safe_load(args.teacher_results.read_text()))
    repairs = repair_rows(args.repair, config, launch)
    known = {r["answer_id"] for r in rows + hard}
    if len(known | {r["answer_id"] for r in teacher + repairs}) != len(rows + hard + teacher + repairs):
        raise ValueError("two answers of the teacher's sampling share an id with each other or with the base model's")
    if any(r["answers_to"] not in known for r in repairs):
        raise ValueError("a teacher repair answers an attempt that is not among the sampled answers")
    repair_counts = summarize_repair(repairs, args.repair, launch["teacher"]["repair"]["token_mark"])
    verify_against_summary(repair_counts, yaml.safe_load(args.repair_results.read_text()))
    stats: dict = {
        "teacher_repair_summary": repair_counts,
        "summary": counts,
        "hard_summary": hard_counts,
        "summary_with_hard": both,
    }
    stats |= {"teacher_summary": teacher_counts, "rows": {}, "file_bytes": {}}
    splits = {
        "first_round": [r for r in rows if r["round"] == 1],
        "second_round": [r for r in rows if r["round"] == 2],
        "hard_first_round": hard,
        "teacher_first_round": teacher,
        "teacher_second_round": repairs,
    }
    for split, answers in splits.items():
        write_parquet(args.out / "self_sampling" / f"{split}.parquet", answers, SAMPLING_SCHEMA)
        stats["rows"][split] = {
            "answers": len(answers),
            "outcomes": dict(collections.Counter(r["outcome"] for r in answers).most_common()),
            "stages": dict(collections.Counter(r["stage"] for r in answers)),
            "cut_at_token_limit": sum(r["finish_reason"] == "length" for r in answers),
        }
    items = [item for name in launch["runs"] for item in read_jsonl(args.sampling / name / "items.jsonl")]
    write_parquet(args.out / "self_sampling_items" / "items.parquet", items)
    stats["rows"]["items"] = len(items)
    for config_name in ("self_sampling", "self_sampling_items"):
        for path in sorted((args.out / config_name).glob("*.parquet")):
            stats["file_bytes"][str(path.relative_to(args.out))] = path.stat().st_size
    (args.out / "self_sampling_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
