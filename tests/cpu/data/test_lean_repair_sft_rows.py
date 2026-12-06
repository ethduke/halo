#!/usr/bin/env python
"""The Lean repair SFT rows replay the eval's repair conversation in order (system, the broken proof and its error, then
a failed attempt and the eval's feedback per extra round) and, under Inkling 2's message framing and
`train_on_last_assistant_only`, train only the closing passing reply, its reasoning segment included."""

import collections
import gzip
import json
import re

import pytest

from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
from scripts.before_training.lean_repair.build_sft_rows import (
    REPAIR_NOTE,
    SELF_REPAIR_SOURCE,
    SELF_SOURCE,
    apply_efforts,
    april_chains,
    axiom_port_chains,
    drop_heldout_repos,
    drop_heldout_statements,
    drop_overlong,
    edit_sentence,
    error_head,
    label_lengths,
    limit_per_prompt,
    load_heldout_statements,
    mutant_chains,
    real_chains,
    reject_duplicate_ids,
    reject_heldout_groups,
    sample_capped,
    self_pass_chains,
    self_sample_chains,
    single_shot_rows,
    token_lengths,
    validate_efforts,
)
from scripts.inference.lean_repair.repair_rounds import SYSTEM_PROMPT, first_user_message
from tests.common.tiny_models import word_level_tokenizer
from tests.common.trained_spans import trained_pieces

MARKER = "<|message_model|>"
TERMINATOR = "<|content_model_end_sampling|>"
THINKING = "<|content_thinking|>"
SPECIALS = [
    "<|message_system|>",
    "<|message_user|>",
    MARKER,
    "<|content_text|>",
    THINKING,
    "<|end_message|>",
    TERMINATOR,
]
# Inkling 2's release template on text messages: the effort line, one framed message per turn, a reply's reasoning as
# its own model segment closed by <|end_message|> before the answer, each model turn terminated; unknown levels raise.
INKLING2_TEXT_TEMPLATE = (
    "{%- set role = {'system': '<|message_system|>', 'user': '<|message_user|>', 'assistant': '<|message_model|>'} -%}"
    "{%- set levels = {'none': '0', 'low': '0.2'} -%}"
    "{%- if reasoning_effort is defined and reasoning_effort not in levels -%}"
    "{{ raise_exception('Unknown reasoning_effort: ' ~ reasoning_effort) }}{%- endif -%}"
    "{%- if reasoning_effort is defined -%}"
    "<|message_system|><|content_text|>Thinking effort level: {{ levels[reasoning_effort] }}<|end_message|>"
    "{%- endif -%}"
    "{%- for m in messages -%}"
    "{%- if m.reasoning_content -%}<|message_model|><|content_thinking|>{{ m.reasoning_content }}<|end_message|>"
    "{%- endif -%}"
    "{{ role[m.role] }}<|content_text|>{{ m.content }}<|end_message|>"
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
    text = "".join(m["content"] + m.get("reasoning_content", "") for row in rows for m in row["messages"])
    tokenizer = word_level_tokenizer(sorted(set(re.findall(r"\w+|[^\w\s]+", text))))
    tokenizer.add_tokens(SPECIALS, special_tokens=True)
    tokenizer.chat_template = INKLING2_TEXT_TEMPLATE
    return tokenizer


def _trained(row: dict, tokenizer, last_only: bool = True) -> list[str]:
    level = {"reasoning_effort": row["reasoning_effort"]} if "reasoning_effort" in row else {}
    ids = tokenizer(tokenizer.apply_chat_template(row["messages"], tokenize=False, **level), add_special_tokens=False)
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
    # The answer diagnoses the latest error, the one the feedback turn shows, then gives the merged proof.
    assert answer == (
        "Lean stops at `simp_all`: simp_all made no progress. The fix changes `simp_all` to `norm_num`.\n\n"
        f"```lean\n{HEADER}  norm_num\n```"
    )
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
    assert row["messages"][2]["content"].startswith(
        "Lean stops at `simp`: simp made no progress. The step fails with `simp`; it goes through with `norm_num`."
    )
    tokenizer = _tokenizer([row])
    assert _trained(row, tokenizer) == [_rendered(tokenizer, row["messages"][2])]
    renamed, still_resolves = mutant_chains(
        [{**mutant, "error_type": "rename", "error": "Unknown identifier `simp`"}, {**mutant, "error_type": "rename"}]
    )
    assert "`simp` is not a name in this Mathlib; it is `norm_num`." in renamed.answer
    # A renamed name Lean still resolves fails another way, so its answer says only which name goes through.
    assert "The step fails with `simp`; it goes through with `norm_num`." in still_resolves.answer


def test_the_diagnosis_reads_lean_s_wrapped_message_up_to_the_goal():
    error = "Application type mismatch: The argument\n  two\nhas type\n  Nat\nh : 1 = 1\n⊢ Even 2"
    assert error_head(error) == "Application type mismatch: The argument `two` has type `Nat`"
    assert error_head("unsolved goals\nx : ℕ\n⊢ x = x") == "unsolved goals"


def test_a_fix_wider_than_one_small_edit_gets_no_edit_sentence():
    assert edit_sentence("a\nb\nc", "a\nB\nc") == "The fix changes `b` to `B`."
    assert edit_sentence("a\nc", "a\nb\nc") == "The fix adds `b`."
    assert edit_sentence("a\nb\nc\nd", "A\nb\nc\nD") is None
    assert edit_sentence("a\nb", "a\nx `y`") is None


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
    assert no_names["messages"][2]["content"].startswith(
        "Lean stops at `ring`: ring failed. The fix changes `ring` to `norm_num`."
    )
    assert "The step fails with `add_comm`; it goes through with `mul_comm`." in named["messages"][2]["content"]
    (wide,) = april_chains([{**pair, "correct_proof": "  norm_num\n" + HEADER + "  norm_num"}])
    assert f". {REPAIR_NOTE}\n" in wide.answer
    reject_duplicate_ids(chains)
    with pytest.raises(ValueError, match="row ids repeat"):
        reject_duplicate_ids([*chains, chains[0]])


def test_rows_over_max_length_are_dropped_whole_and_counted_per_source():
    (multi,) = real_chains(CHAIN)
    (mutant,) = mutant_chains([{**CHAIN[1], "kind": "mutant", "verdict": "kept", "error_type": "tme"}])
    rows = [multi.row(), mutant.row()]
    apply_efforts(rows, {"real-multi_commit": "none", "oma-mutant": "none"})
    tokenizer = _tokenizer(rows)
    lengths = token_lengths(rows, tokenizer)
    (short, _), (long, _) = sorted(lengths)
    assert short < long
    kept, dropped = drop_overlong(rows, lengths, short)
    assert len(kept) == 1 and kept[0]["messages"] == rows[lengths.index(min(lengths))]["messages"]
    assert dropped == {rows[lengths.index(max(lengths))]["source"]: 1}
    assert drop_overlong(rows, lengths, long) == (rows, {})


def test_caps_spread_over_groups_and_leave_uncapped_sources_whole():
    rows = [{"id": f"{g}{i}", "source": "m", "slice": "tme", "group": g} for g in "abc" for i in range(3)]
    rows += [{"id": "r", "source": "real", "slice": "repair", "group": "r"}]
    capped = sample_capped(rows, {"m/tme": 3}, seed=1)
    assert sorted(row["group"] for row in capped if row["source"] == "m") == ["a", "b", "c"]
    assert [row["id"] for row in capped if row["source"] == "real"] == ["r"]
    rows += [{"id": f"d{i}", "source": "m", "slice": "thme", "group": "d"} for i in range(2)]
    slices = collections.Counter(row["slice"] for row in sample_capped(rows, {"m/tme": 2, "m": 1}, seed=1))
    assert slices == {"tme": 2, "thme": 1, "repair": 1}
    with pytest.raises(ValueError, match="match no row"):
        sample_capped(rows, {"april": 5}, seed=1)


ITEM = {**CHAIN[0], "id": "r0-0001", "group": "mutant:mo:1", "error_type": "tme"}
PASS = {"content": f"Use norm_num.\n```lean\n{HEADER}  norm_num\n```", "finish_reason": "stop"}


def _self_samples():
    generations = [
        {**PASS, "id": "r0-0001#0", "reasoning": "<|message_model|><|content_thinking|>The goal is arithmetic."},
        {**PASS, "id": "r0-0001#1", "reasoning": "Another pass."},
        {**PASS, "id": "r0-0001#2", "reasoning": ""},
        {**PASS, "id": "r0-0001#3", "reasoning": "Cut."},
        {**PASS, "id": "r0-0001#4", "reasoning": "Wrong.", "content": "no lean block", "finish_reason": "length"},
    ]
    verdicts = [{"id": f"r0-0001#{i}", "strict_pass": True} for i in range(5)]
    verdicts[3]["cut_off"] = True
    return self_sample_chains([ITEM], generations, verdicts)


def test_a_self_sample_keeps_mini_s_stripped_reasoning_under_the_eval_group():
    chains, left_out = _self_samples()
    chain = chains[0]
    assert [c.id for c in chains] == ["self-r0/r0-0001#0", "self-r0/r0-0001#1"]
    assert (chain.source, chain.slice, chain.group) == (SELF_SOURCE, "tme", "mo:1")
    assert left_out == {"failed or cut off": 1, "passed without reasoning": 1, "unchecked or malformed": 1}
    final = chain.row()["messages"][-1]
    assert final == {"role": "assistant", "content": PASS["content"], "reasoning_content": "The goal is arithmetic."}
    assert chain.row()["messages"][1]["content"] == first_user_message(ITEM)
    # The sampler's `mutant:` prefix is stripped, so the held-out lists see the eval group.
    with pytest.raises(ValueError, match="held-out groups reached training rows"):
        reject_heldout_groups(chains, frozenset({"mo:1"}))
    with pytest.raises(ValueError, match="hold no reasoning"):
        self_sample_chains([ITEM], [{**PASS, "id": "r0-0001#0"}], [{"id": "r0-0001#0", "strict_pass": True}])


def test_a_checked_passes_file_builds_the_same_rows_as_generations_and_verdicts():
    checked = [{"id": "r0-0001#1", "content": PASS["content"], "reasoning": "Another pass."}]
    checked.append(
        {"id": "r0-0001#0", "content": PASS["content"], "reasoning": "<|content_thinking|>The goal is arithmetic."}
    )
    checked.append({"id": "r0-0001#2", "content": PASS["content"], "reasoning": ""})
    chains, left_out = self_pass_chains([ITEM], checked)
    assert [chain.row() for chain in chains] == [chain.row() for chain in _self_samples()[0]]
    assert left_out == {"passed without reasoning": 1}


def test_the_per_prompt_limit_keeps_a_prompt_s_earliest_rows_that_survived_the_length_drop():
    rows = [{"id": f"self-r0/r0-0001#{k}", "source": SELF_SOURCE} for k in (1, 2, 3)]
    rows += [{"id": "self-r0/r0-0002#0", "source": SELF_SOURCE}, {"id": "april/x/y", "source": "april"}]
    kept, over = limit_per_prompt(rows, 2)
    assert [row["id"] for row in kept] == [
        "self-r0/r0-0001#1",
        "self-r0/r0-0001#2",
        "self-r0/r0-0002#0",
        "april/x/y",
    ]
    assert over == 1


def test_a_second_round_pass_replays_the_attempt_and_feedback_its_request_showed_and_keeps_its_labels():
    shown = "Lean rejected the proof: simp_all made no progress. Fix it."
    first = {"id": "r0-0001#0", "content": PASS["content"], "reasoning": "Short.", "completion_tokens": 40}
    first |= {"item_passes": 2, "item_graded": 8}
    second = {**first, "id": "r0-0001#5.r2", "attempt1": "```lean\nbad\n```", "feedback": shown}
    chains, _ = self_pass_chains([ITEM], [second, first])
    rows = [chain.row() for chain in chains]
    assert [(row["id"], row["source"], row["rounds"]) for row in rows] == [
        (f"{SELF_SOURCE}/r0-0001#0", SELF_SOURCE, 1),
        (f"{SELF_REPAIR_SOURCE}/r0-0001#5.r2", SELF_REPAIR_SOURCE, 2),
    ]
    assert rows[1]["messages"][2:4] == [
        {"role": "assistant", "content": "```lean\nbad\n```"},
        {"role": "user", "content": shown},
    ]
    assert rows[1]["messages"][1]["content"] == first_user_message(ITEM)
    assert rows[0]["labels"] == {"completion_tokens": 40, "item_passes": 2, "item_graded": 8}
    apply_efforts(rows, {SELF_SOURCE: "low", SELF_REPAIR_SOURCE: "low"})
    tokenizer = _tokenizer(rows)
    lengths = token_lengths(rows, tokenizer)
    label_lengths(rows, lengths, tokenizer)
    labels = rows[0]["labels"]
    assert (labels["row_tokens"], labels["trained_tokens"]) == lengths[0]
    assert labels["reasoning_tokens"] == 2  # "Short" "."
    assert labels["proof_tokens"] < labels["answer_tokens"] < labels["trained_tokens"]
    # The per-prompt limit counts each round apart.
    more = [
        {"id": f"{source}/r0-0001#{k}", "source": source}
        for source in (SELF_SOURCE, SELF_REPAIR_SOURCE)
        for k in (1, 2)
    ]
    assert limit_per_prompt(more, 1)[1] == 2


def test_the_reasoning_segment_trains_with_the_answer_at_the_row_s_effort():
    chain = _self_samples()[0][0]
    (gold,) = real_chains(CHAIN)
    rows = [chain.row(), gold.row()]
    apply_efforts(rows, {SELF_SOURCE: "low", "real-multi_commit": "none"})
    tokenizer = _tokenizer(rows)
    for row, line in zip(rows, ("Thinking effort level: 0.2", "Thinking effort level: 0"), strict=True):
        assert line + "<|end_message|>" in tokenizer.apply_chat_template(
            row["messages"], tokenize=False, reasoning_effort=row["reasoning_effort"]
        )
    # Two model markers open the turn's reasoning and answer; the span runs through both.
    (trained,) = _trained(rows[0], tokenizer)
    assert trained == _rendered(tokenizer, rows[0]["messages"][-1])
    assert trained.split()[:6] == [MARKER, THINKING, "The", "goal", "is", "arithmetic"]
    assert trained.split().count(MARKER) == 2
    with pytest.raises(ValueError, match="No --effort level"):
        apply_efforts(rows, {SELF_SOURCE: "low"})
    with pytest.raises(ValueError, match="refuses this level"):
        validate_efforts(tokenizer, {SELF_SOURCE: "0.2"})


BROKEN_DECL = "theorem t : 1 + 1 = 2 := by\n  simp_arith"
FIXED_DECL = "theorem t : 1 + 1 = 2 := by\n  norm_num"


def _broken(index: int, split: str = "train") -> dict:
    return {
        "id": f"axiom-port/r/F.lean/t@{index}",
        "source": "axiommath-port-4.33.1",
        "repo": "AxiomMath/r",
        "split": split,
        "decl_text": BROKEN_DECL,
        "errors": [{"message": "unknown tactic", "decl_line": 2}],
        "goal_state": None,
    }


def test_an_axiom_port_fix_trains_once_and_only_where_it_changes_the_proof():
    failed = {"severity": "error", "line": 2, "column": 2, "data": "linarith failed"}
    tried = {
        "content": "Try linarith.\n\n```lean\ntheorem t : 1 + 1 = 2 := by\n  linarith\n```",
        "verdict": repr({"messages": [failed], "failures": [{"check": "lean_error"}]}),
    }
    fix = {"strict_pass": True, "meaning_changed": False, "fixed_proof": FIXED_DECL, "attempts": [tried]}
    fixes = [
        {**fix, "id": _broken(0)["id"]},
        {**fix, "id": _broken(1)["id"], "attempts": []},
        {**fix, "id": _broken(2)["id"], "meaning_changed": True, "fixed_proof": FIXED_DECL + "\n  -- kept"},
        {**fix, "id": _broken(3)["id"], "fixed_proof": BROKEN_DECL},
    ]
    chains, left_out = axiom_port_chains([_broken(i) for i in range(4)], fixes)
    assert left_out == {"proof unchanged": 1, "repeat of an earlier fix": 1}
    chain, meaning_changed = chains
    assert meaning_changed.answer.endswith("-- kept\n```")
    row = chain.row()
    assert row["rounds"] == 2 and (row["source"], row["group"]) == ("axiommath-port-4.33.1", "axiom-port:AxiomMath/r")
    # The stored repr verdict feeds the eval's feedback turn like a checked one.
    assert "linarith failed" in row["messages"][3]["content"]
    assert row["messages"][-1]["content"] == (
        "Lean stops at `simp_arith`: unknown tactic. The fix changes `simp_arith` to `norm_num`.\n\n"
        f"```lean\n{FIXED_DECL}\n```"
    )
    kept, dropped = drop_heldout_repos([*chains, chain], frozenset({"axiommath/R"}))
    assert kept == [] and dropped == {"axiommath-port-4.33.1": 3}
    assert drop_heldout_repos(chains, frozenset({"other/repo"})) == (chains, {})
    with pytest.raises(ValueError, match="held-out declaration"):
        axiom_port_chains([_broken(0, split="test")], fixes[:1])


def test_a_held_out_theorem_is_dropped_under_any_name_and_spacing(tmp_path):
    held = "import Mathlib\n\ntheorem OMA.solution {a b : ℕ} (h : a ≤ b) :\n    a + 0 ≤ b := by\n  simpa using h"
    term_mode = "theorem helper : True := trivial\n"
    items = tmp_path / "eval.jsonl.gz"
    with gzip.open(items, "wt") as out:
        out.write(json.dumps({"id": "0", "theorem": "OMA.solution", "correct_proof": term_mode + held}) + "\n")
    statements = load_heldout_statements([items])
    assert statements == {"{a b : ℕ} (h : a ≤ b) : a + 0 ≤ b"}
    scraped = {
        **CHAIN[0],
        "incorrect_proof": "/- doc -/\nlemma le_add_zero' {a b : ℕ}  (h : a ≤ b) : a + 0 ≤ b := by\n  omega",
    }
    (copied,) = real_chains([scraped, {**CHAIN[1], "incorrect_proof": scraped["incorrect_proof"]}])
    (other,) = mutant_chains([{**CHAIN[1], "kind": "mutant", "verdict": "kept", "error_type": "tme"}])
    assert drop_heldout_statements([copied, other], statements) == ([other], {"real-multi_commit": 1})
    missing = tmp_path / "missing.jsonl"
    missing.write_text(json.dumps({"id": "1", "theorem": "OMA.solution", "correct_proof": term_mode}) + "\n")
    with pytest.raises(ValueError, match="no single statement"):
        load_heldout_statements([missing])


def test_a_single_shot_row_states_the_theorem_and_trains_the_proof():
    (chain,) = real_chains(CHAIN)
    (row,) = single_shot_rows([chain, chain])
    assert row["messages"][1]["content"].endswith(f"```lean\n{STATEMENT} by\n  sorry\n```")
    assert row["messages"][2]["content"] == f"```lean\n{HEADER}  norm_num\n```"


def test_heldout_groups_and_unusable_pairs_stay_out():
    assert list(real_chains([{**CHAIN[0], "heldout": True}, {**CHAIN[1], "old_verdict": "compiles"}])) == []
    with pytest.raises(ValueError, match="held-out groups reached training rows"):
        reject_heldout_groups(list(real_chains(CHAIN)), frozenset({"mo:1"}))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
