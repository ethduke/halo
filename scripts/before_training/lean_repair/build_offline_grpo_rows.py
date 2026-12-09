"""Build Halo offline GRPO rows from round-0 self-sampling: one row per item group, every first-round answer of Mini
as a completion (reasoning in `reasoning_content`, as the DPO rows carry it) under the eval's first-round prompt.

Reward: 1 - `--length-penalty` * tokens / `--max-pass-tokens` for a strict pass that finished within
`--max-pass-tokens` completion tokens, otherwise 0. Groups whose rewards all tie carry no advantage and are dropped.
`--within-cap-only` first drops every answer that did not finish within `--max-pass-tokens`, so no fail is a cut
answer; with `--length-penalty 0` a row then rewards the strict check alone.
Held-out groups raise (the input was split against other lists); a group any answer of which declares a held-out
eval theorem is dropped, and so is the group of any APRIL theorem a `--heldout-april` eval file (rows with `src_hash`,
no `theorem`) holds. Every input is read-only; the rows and a summary go to `--out`.

    python -m scripts.before_training.lean_repair.build_offline_grpo_rows --consolidated <dir> \
        --items <items.jsonl>... --generations <generations.jsonl>... --tokenizer <dir or Hub id> --effort low \
        --out <dir> [--heldout-groups <file>...] [--heldout-items <eval.jsonl.gz>...] [--heldout-april <eval.jsonl>...] \
        [--max-pass-tokens 4096] \
        [--length-penalty 0.1] [--within-cap-only]
"""

import argparse
import collections
import json
from pathlib import Path

from transformers import AutoTokenizer

from scripts.before_training.lean_repair.build_sft_rows import (
    APRIL_SOURCE,
    LENGTH_QUANTILES,
    SELF_SOURCE,
    SPECIAL_TOKEN,
    RepairChain,
    drop_heldout_statements,
    eval_group,
    eval_item,
    load_group_lists,
    load_heldout_statements,
    quantile,
    reject_heldout_groups,
    validate_efforts,
)
from scripts.inference.lean_repair.repair_rounds import read_jsonl, write_jsonl


def load_april_groups(paths: list[Path]) -> frozenset[str]:
    """The eval group (`april:<hash head>`, as `eval_group` names it) of every APRIL item of `paths`."""
    return frozenset(
        eval_group(f"{APRIL_SOURCE}:{row['src_hash']}")
        for path in paths
        for row in read_jsonl(path)
        if row["source"] == APRIL_SOURCE
    )


def answer_reward(passed: bool, generation: dict, max_pass_tokens: int, length_penalty: float) -> float:
    """A strict pass that stopped within `max_pass_tokens` scores 1 less a length tie-break; anything else 0."""
    if not passed or not is_within_cap(generation, max_pass_tokens):
        return 0.0
    return round(1.0 - length_penalty * int(generation["completion_tokens"]) / max_pass_tokens, 6)


def is_within_cap(generation: dict, max_pass_tokens: int) -> bool:
    """Whether the answer stopped by itself within `max_pass_tokens` completion tokens."""
    return generation["finish_reason"] == "stop" and int(generation["completion_tokens"]) <= max_pass_tokens


def group_chains(item: dict, group: dict) -> list[RepairChain]:
    """One chain per answer of the group that holds any text, in the group's order."""
    chains = []
    for completion in group["completions"]:
        content = SPECIAL_TOKEN.sub("", completion["content"] or "").strip()
        reasoning = SPECIAL_TOKEN.sub("", completion.get("reasoning") or "").strip()
        if content or reasoning:
            chains.append(
                RepairChain(
                    id=f"{SELF_SOURCE}/{completion['id']}",
                    source=SELF_SOURCE,
                    slice=item["error_type"],
                    group=eval_group(item["group"]),
                    item=eval_item(item),
                    answer=content,
                    reasoning=reasoning or None,
                )
            )
    return chains


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--consolidated", type=Path, required=True, help="output directory of self_sampling consolidate"
    )
    parser.add_argument("--items", type=Path, nargs="+", required=True, help="items.jsonl of every sampling run")
    parser.add_argument("--generations", type=Path, nargs="+", required=True, help="first-round and top-up answers")
    parser.add_argument("--tokenizer", required=True, help="Mini's tokenizer, to validate the effort level")
    parser.add_argument("--effort", required=True, help="reasoning-effort level every row trains at (e.g. low)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--heldout-groups", type=Path, nargs="*", default=[])
    parser.add_argument("--heldout-items", type=Path, nargs="*", default=[], help="eval sets whose theorems stay out")
    parser.add_argument("--heldout-april", type=Path, nargs="*", default=[], help="APRIL eval sets keyed by src_hash")
    parser.add_argument("--max-pass-tokens", type=int, default=4096)
    parser.add_argument("--length-penalty", type=float, default=0.1)
    parser.add_argument("--within-cap-only", action="store_true", help="drop answers cut or over --max-pass-tokens")
    args = parser.parse_args()

    validate_efforts(AutoTokenizer.from_pretrained(args.tokenizer), {SELF_SOURCE: args.effort})
    items = {}
    for path in args.items:
        items |= {row["id"]: row for row in read_jsonl(path) if row["id"] not in items}
    generations = {g["id"]: g for path in args.generations for g in read_jsonl(path)}
    groups = read_jsonl(args.consolidated / "grpo_groups.jsonl")
    missing = sorted(c["id"] for g in groups for c in g["completions"] if c["id"] not in generations)
    if missing:
        raise ValueError(
            f"{len(missing)} graded answers are in no --generations file (e.g. {missing[0]}); pass every run's "
            "first-round and top-up generations."
        )

    candidates = [(group, group_chains(items[group["item_id"]], group)) for group in groups]
    reject_heldout_groups(
        [chain for _, chains in candidates for chain in chains], load_group_lists(args.heldout_groups)
    )
    statements = load_heldout_statements(args.heldout_items)
    april_groups = load_april_groups(args.heldout_april)
    rows, skipped, completion_tokens, prompt_tokens = [], collections.Counter(), [], []
    answers_over_cap = pass_shorter_rows = 0
    for group, chains in candidates:
        if eval_group(group["group"]) in april_groups:
            skipped["theorem of a --heldout-april set"] += 1
            continue
        kept, _ = drop_heldout_statements(chains, statements)
        if len(kept) != len(chains):
            skipped["declares a held-out theorem"] += 1
            continue
        by_id = {c["id"]: c for c in group["completions"]}
        if args.within_cap_only:
            answered = len(chains)
            chains = [
                chain
                for chain in chains
                if is_within_cap(generations[chain.id.removeprefix(f"{SELF_SOURCE}/")], args.max_pass_tokens)
            ]
            answers_over_cap += answered - len(chains)
        answer_ids = [chain.id.removeprefix(f"{SELF_SOURCE}/") for chain in chains]
        rewards = [
            answer_reward(bool(int(by_id[a]["reward"])), generations[a], args.max_pass_tokens, args.length_penalty)
            for a in answer_ids
        ]
        if len(set(rewards)) < 2:
            skipped["rewards all tie"] += 1
            continue
        *prompt, _ = chains[0].messages()
        rows.append(
            {
                "prompt": prompt,
                "completions": [[chain.messages()[-1]] for chain in chains],
                "rewards": rewards,
                "reasoning_effort": args.effort,
            }
        )
        tokens = [int(generations[a]["completion_tokens"]) for a in answer_ids]
        rewarded = [t for t, r in zip(tokens, rewards, strict=True) if r > 0]
        unrewarded = [t for t, r in zip(tokens, rewards, strict=True) if r == 0]
        pass_shorter_rows += sum(rewarded) / len(rewarded) < sum(unrewarded) / len(unrewarded)
        completion_tokens += tokens
        prompt_tokens.append(int(generations[answer_ids[0]].get("prompt_tokens", 0)))

    def quantiles(values: list[int]) -> dict:
        values = sorted(values)
        return {f"p{round(q * 100)}": quantile(values, q) for q in (*LENGTH_QUANTILES, 1.0)} if values else {}

    rewards = [r for row in rows for r in row["rewards"]]
    summary = {
        "settings": {
            "consolidated": str(args.consolidated),
            "effort": args.effort,
            "max_pass_tokens": args.max_pass_tokens,
            "length_penalty": args.length_penalty,
            "within_cap_only": args.within_cap_only,
            "heldout_groups": [str(p) for p in args.heldout_groups],
            "heldout_items": [str(p) for p in args.heldout_items],
            "heldout_april": [str(p) for p in args.heldout_april],
        },
        "groups_in": len(groups),
        "rows": len(rows),
        "completions": len(rewards),
        "rewarded_completions": sum(r > 0 for r in rewards),
        "answers_dropped_over_cap": answers_over_cap,
        "rows_whose_rewarded_answers_are_shorter_on_average": pass_shorter_rows,
        "groups_skipped": dict(sorted(skipped.items())),
        "group_sizes": dict(sorted(collections.Counter(len(row["rewards"]) for row in rows).items())),
        "completion_tokens": quantiles(completion_tokens),
        "prompt_tokens": quantiles(prompt_tokens),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "offline_grpo.jsonl", rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
