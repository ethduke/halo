#!/usr/bin/env python
"""The Lean repair SFT rows replay the eval's repair conversation in order (system, the broken proof and its error, then
a failed attempt and the eval's feedback per extra round) and, under Inkling 2's message framing and
`train_on_last_assistant_only`, train only the closing passing proof."""

import re

import pytest

from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
from scripts.before_training.lean_repair.build_sft_rows import (
    REPAIR_NOTE,
    april_chains,
    drop_overlong,
    mutant_chains,
    real_chains,
    reject_duplicate_ids,
    reject_heldout_groups,
    single_shot_rows,
    token_lengths,
)
from scripts.inference.lean_repair.repair_rounds import SYSTEM_PROMPT, first_user_message
from tests.common.tiny_models import word_level_tokenizer
from tests.common.trained_spans import trained_pieces

MARKER = "<|message_model|>"
TERMINATOR = "<|content_model_end_sampling|>"
SPECIALS = ["<|message_system|>", "<|message_user|>", MARKER, "<|content_text|>", "<|end_message|>", TERMINATOR]
# Inkling 2's release template on text-only messages: one framed message per turn, each model turn terminated.
INKLING2_TEXT_TEMPLATE = (
    "{%- set role = {'system': '<|message_system|>', 'user': '<|message_user|>', 'assistant': '<|message_model|>'} -%}"
    "{%- for m in messages -%}{{ role[m.role] }}<|content_text|>{{ m.content }}<|end_message|>"
    "{%- if m.role == 'assistant' -%}<|content_model_end_sampling|>{%- endif -%}{%- endfor -%}"
)
STATEMENT = "import Mathlib\n\ntheorem OMA.solution : type_of% @OMA.S_mo_1.main :="
HEADER = f"{STATEMENT} by\n"


def _commit(index: int, proof: str, error: str) -> dict:
    return {
        "source": "multi_commit",
        "pr": 7,
        "problem_id": "mo-1",
        "commit_index": index,
        "rejected_commit": f"c{index}",
        "group": "mo:1",
        "slice": "repair",
        "strict_pass": True,
        "old_verdict": "fails",
        "heldout": False,
        "incorrect_proof": HEADER + proof,
        "correct_proof": HEADER + "  norm_num",
        "error": error,
        "line": 4,
        "col": 2,
        "line_at_error": proof.strip(),
        "state_at_error": "⊢ 1 + 1 = 2",
    }


CHAIN = [_commit(1, "  simp_all", "simp_all made no progress"), _commit(0, "  rfl", "The rfl tactic failed")]


def _tokenizer(rows: list[dict]):
    text = "".join(m["content"] for row in rows for m in row["messages"])
    tokenizer = word_level_tokenizer(sorted(set(re.findall(r"\w+|[^\w\s]+", text))))
    tokenizer.add_tokens(SPECIALS, special_tokens=True)
    tokenizer.chat_template = INKLING2_TEXT_TEMPLATE
    return tokenizer


def _trained(row: dict, tokenizer, last_only: bool = True) -> list[str]:
    ids = tokenizer(tokenizer.apply_chat_template(row["messages"], tokenize=False), add_special_tokens=False)
    ids = ids["input_ids"]
    collator = DataCollatorForCompletionOnlyLM(
        MARKER,
        tokenizer=tokenizer,
        train_on_last_assistant_only=last_only,
        eos_token_ids=frozenset({tokenizer.convert_tokens_to_ids(TERMINATOR)}),
    )
    return trained_pieces(tokenizer, ids, collator([{"input_ids": ids}])["labels"][0].tolist())


def _rendered(tokenizer, message: dict) -> str:
    return tokenizer.decode(tokenizer(tokenizer.apply_chat_template([message], tokenize=False))["input_ids"])


def test_a_multi_commit_pr_replays_eval_round_two():
    """The first failing commit opens with the eval's first message, the later one is the masked attempt answered by
    the eval's feedback on its error, and the merged proof closes the row."""
    (chain,) = real_chains(CHAIN)
    row = chain.row()
    roles = [m["role"] for m in row["messages"]]
    assert roles == ["system", "user", "assistant", "user", "assistant"] and row["rounds"] == 2
    assert row["messages"][0]["content"] == SYSTEM_PROMPT
    assert row["messages"][1]["content"] == first_user_message(CHAIN[1])
    assert "rfl tactic failed" in row["messages"][1]["content"]
    attempt, feedback, answer = (m["content"] for m in row["messages"][2:])
    assert "simp_all" in attempt and "norm_num" not in attempt
    assert feedback.startswith("Your corrected file was checked and is not accepted.")
    assert "Lean error at line 4, column 2:\nsimp_all made no progress" in feedback
    assert answer.endswith(f"```lean\n{HEADER}  norm_num\n```")
    assert (row["source"], row["slice"], row["group"]) == ("real-multi_commit", "repair", "mo:1")


def test_only_the_passing_proof_trains():
    (chain,) = real_chains(CHAIN)
    row = chain.row()
    tokenizer = _tokenizer([row])
    final = _rendered(tokenizer, row["messages"][-1])
    assert _trained(row, tokenizer) == [final]
    # Every model turn trains without the flag, so the masked attempt depends on it.
    assert _trained(row, tokenizer, last_only=False) == [_rendered(tokenizer, row["messages"][2]), final]


def test_a_mutant_is_eval_round_one():
    mutant = {
        **_commit(0, "  simp", "simp made no progress"),
        "kind": "mutant",
        "verdict": "kept",
        "error_type": "tme",
        "incorrect_name": "simp",
        "correct_name": "norm_num",
    }
    (chain,) = mutant_chains([mutant, {**mutant, "verdict": "compiles"}])
    row = chain.row()
    assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"] and row["rounds"] == 1
    assert row["messages"][1]["content"] == first_user_message(mutant)
    assert row["messages"][2]["content"].startswith("The step fails with `simp`; it goes through with `norm_num`.")
    tokenizer = _tokenizer([row])
    assert _trained(row, tokenizer) == [_rendered(tokenizer, row["messages"][2])]


def test_april_pairs_group_by_source_theorem_and_train_the_fix():
    pair = {
        **_commit(0, "  ring", "ring failed"),
        "fixed_id": "f1",
        "src_hash": "ab" * 32,
        "verdict": "kept",
        "error_type": "lme",
        "incorrect_name": None,
        "correct_name": None,
    }
    other = {**pair, "incorrect_proof": HEADER + "  omega", "error_type": "thme", "incorrect_name": "add_comm"}
    relabeled = {**pair, "error_type": "tme"}
    chains = list(
        april_chains([pair, {**other, "correct_name": "mul_comm"}, relabeled, {**pair, "verdict": "fixed_fails"}])
    )
    assert [chain.group for chain in chains] == ["april:" + "ab" * 8] * 2
    no_names, named = (chain.row() for chain in chains)
    assert no_names["messages"][1]["content"] == first_user_message(pair)
    assert no_names["messages"][2]["content"].startswith(REPAIR_NOTE)
    assert named["messages"][2]["content"].startswith(
        "The step fails with `add_comm`; it goes through with `mul_comm`."
    )
    reject_duplicate_ids(chains)
    with pytest.raises(ValueError, match="row ids repeat"):
        reject_duplicate_ids([*chains, chains[0]])


def test_rows_over_max_length_are_dropped_whole_and_counted_per_source():
    (multi,) = real_chains(CHAIN)
    (mutant,) = mutant_chains([{**CHAIN[1], "kind": "mutant", "verdict": "kept", "error_type": "tme"}])
    rows = [multi.row(), mutant.row()]
    tokenizer = _tokenizer(rows)
    lengths = token_lengths(rows, tokenizer)
    (short, _), (long, _) = sorted(lengths)
    assert short < long
    kept, dropped = drop_overlong(rows, lengths, short)
    assert len(kept) == 1 and kept[0]["messages"] == rows[lengths.index(min(lengths))]["messages"]
    assert dropped == {rows[lengths.index(max(lengths))]["source"]: 1}
    assert drop_overlong(rows, lengths, long) == (rows, {})


def test_a_single_shot_row_states_the_theorem_and_trains_the_proof():
    (chain,) = real_chains(CHAIN)
    (row,) = single_shot_rows([chain, chain])
    assert row["messages"][1]["content"].endswith(f"```lean\n{STATEMENT} by\n  sorry\n```")
    assert row["messages"][2]["content"] == chain.answer


def test_heldout_groups_and_unusable_pairs_stay_out():
    assert list(real_chains([{**CHAIN[0], "heldout": True}, {**CHAIN[1], "old_verdict": "compiles"}])) == []
    with pytest.raises(ValueError, match="held-out groups reached training rows"):
        reject_heldout_groups(list(real_chains(CHAIN)), frozenset({"mo:1"}))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
