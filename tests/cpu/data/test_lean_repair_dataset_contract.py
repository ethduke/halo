#!/usr/bin/env python
"""The dataset contract removes a training row that restates an eval item (its proof, its target statement with one
symbol changed, or most of its text) and keeps one that only shares a helper lemma or an OMA `type_of%` target."""

import argparse
import gzip
import json

import pytest

from scripts.before_training.lean_repair.dataset_contract import (
    EvalIndex,
    Labeller,
    Upstream,
    load_eval,
    record_labels,
    row_labels,
    row_texts,
    statements,
)

EVAL_PROOF = (
    "theorem t358 (x : ℝ) : 5 * x ^ 4 + x ^ 2 + 2 ≥ 5 * x := by\n"
    "  nlinarith [sq_nonneg (x ^ 2 - 1), sq_nonneg (x - 1), sq_nonneg (x + 1), sq_nonneg (x ^ 2 - x), sq_nonneg x]\n"
)
HELPER = "lemma a0 : a 0 = 1 := by simp [a]\n"
OMA_TARGET = "theorem OMA.solution : type_of% @OMA.S_oeis_a1.main := by\n  intro n\n  simp\n"


def _index() -> EvalIndex:
    # Unrelated texts, so the boilerplate rule (a shingle in over 5% of eval texts) leaves the two items' own shingles.
    filler = [
        (
            f"oma:proofs/f{i}",
            frozenset({"heldout_groups"}),
            f"theorem f{i} (n : ℕ) : n * {i} = {i} * n := by ring\n",
            None,
        )
        for i in range(40)
    ]
    texts = filler + [
        ("april194:tme-358/correct_proof", frozenset({"april194"}), EVAL_PROOF, frozenset({"t358"})),
        ("oma:proofs/oeis-a1", frozenset({"heldout_groups"}), HELPER + OMA_TARGET, None),
    ]
    return EvalIndex(texts, min_shingles=5)


def _chat(proof: str) -> dict:
    instruction = "Give the proof in a single ```lean``` code block."
    return {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": f"{instruction}\n\n**Context:**\n```lean\n{proof}```\n"},
            {"role": "assistant", "content": f"Fixed.\n```lean\n{proof}```"},
        ]
    }


def test_an_inline_fence_in_the_instruction_opens_no_block():
    assert row_texts(_chat("theorem a : True := trivial\n")) == ["theorem a : True := trivial\n"] * 2


def test_a_type_of_target_and_unnamed_theorems_state_nothing_of_their_own():
    assert statements(OMA_TARGET) == set()
    assert statements(EVAL_PROOF, frozenset({"other"})) == set()
    assert statements(EVAL_PROOF) == {"(x : ℝ) : 5 * x ^ 4 + x ^ 2 + 2 ≥ 5 * x"}


def test_a_restated_target_with_one_symbol_changed_is_a_statement_hit():
    found = _index().match(row_texts(_chat(EVAL_PROOF.replace("≥", ">").replace("t358", "w1") + "-- other\n")))
    assert found["statement"] == [40]
    assert 0.9 <= found["statement_similarity"] < 1.0


def test_an_eval_proof_inside_a_longer_row_is_a_near_hit_and_an_exact_copy_an_exact_hit():
    index = _index()
    longer = index.match(row_texts(_chat("theorem other (y : ℕ) : y = y := rfl\n\n" + EVAL_PROOF)))
    assert longer["eval_in_row"][0] == 1.0
    assert index.match([EVAL_PROOF.replace("\n  ", "\n    ")])["exact"] == [40]


def test_a_shared_helper_lemma_or_oma_target_alone_is_no_hit():
    found = _index().match(
        row_texts(_chat(HELPER + "theorem OMA.solution : type_of% @OMA.S_oeis_a2.main := by\n  omega\n"))
    )
    assert found["statement"] == [] and found["exact"] == []
    assert found["eval_in_row"][0] < 0.8


def test_a_fresh_eval_item_is_an_eval_text_and_a_row_copying_it_is_an_exact_hit(tmp_path):
    def jsonl(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    other = "theorem u (n : ℕ) : n + 0 = n := by simp\n"
    reservoir = tmp_path / "reservoir.jsonl.gz"
    with gzip.open(reservoir, "wt") as f:
        f.write("")
    args = argparse.Namespace(
        dev_ids=jsonl("dev.txt", []),
        april_items=jsonl("april.jsonl", [{"id": "tme-1", "correct_proof": other, "incorrect_proof": other}]),
        fresh_items=jsonl(
            "fresh.jsonl", [{"id": "fresh-000", "correct_proof": EVAL_PROOF, "incorrect_proof": HELPER}]
        ),
        reservoir=reservoir,
        oma_eval=[],
        oma=tmp_path,
        heldout_ids=jsonl("heldout.jsonl", []),
        settled_groups=jsonl("settled.txt", []),
    )
    texts = load_eval(args)
    index = EvalIndex(texts, min_shingles=5)
    hits = index.match(row_texts(_chat(EVAL_PROOF)))["exact"]
    assert [index.labels[i] for i in hits] == ["fresh64:fresh-000/correct_proof"]
    assert {s for i in hits for s in index.sets[i]} == {"fresh64"}


class _Words:
    """A whitespace tokenizer: one token per word."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def _labeller(excluded=frozenset()) -> Labeller:
    items = [
        {"id": "r0-0001", "incorrect_proof": "theorem a : 1 = 1 := by simp_arith", "error_type": "tme"},
        {"id": "r0-0002", "incorrect_proof": "theorem b : 2 = 2 := by simp_arith", "error_type": "lme"},
    ]
    counts = [{"item_id": "r0-0001", "passes": 3, "graded": 8}, {"item_id": "r0-0002", "passes": 0, "graded": 20}]
    small = [{"id": "r0-0001#s0", "strict_pass": True}, {"id": "r0-0002#s0", "strict_pass": True, "cut_off": True}]
    return Labeller(_Words(), items, counts, small, set(excluded))


def test_a_self_row_takes_its_prompt_s_pass_rates_and_its_reply_s_lengths():
    row = _chat("theorem a : 1 = 1 := by\n  rfl\n")
    row |= {"id": "self-r2/r0-0001#4.r2", "slice": "tme", "rounds": 2}
    row["messages"][-1]["reasoning_content"] = "one two three"
    labels = row_labels(row, "self", _labeller())
    assert labels["mini_pass"] == {"k": 3, "n": 8} and labels["small_pass"] == {"k": 1, "n": 1}
    assert (labels["round0_item"], labels["rounds_to_fix"], labels["error_type"]) == ("r0-0001", 2, "tme")
    assert labels["reasoning_tokens"] == 3
    assert labels["completion_tokens"] == 3 + len(row["messages"][-1]["content"].split())
    assert labels["proof_tokens"] == len("theorem a : 1 = 1 := by\n  rfl\n".split())


def test_a_gold_pair_finds_its_prompt_by_broken_proof_and_a_cut_off_teacher_answer_is_no_pass():
    gold = {"incorrect_proof": "theorem b : 2 = 2 :=  by simp_arith", "correct_proof": "theorem b : 2 = 2 := rfl"}
    labels = record_labels({**gold, "error_type": "thme"}, "april", _labeller())
    assert labels["round0_item"] == "r0-0002" and labels["mini_pass"] == {"k": 0, "n": 20}
    assert labels["small_pass"] == {"k": 0, "n": 1}
    assert labels["completion_tokens"] is None and labels["reasoning_tokens"] is None


def test_an_unsampled_prompt_or_one_matching_the_eval_has_no_pass_rate():
    unsampled = record_labels(
        {"incorrect_proof": "theorem c : 3 = 3 := by simp", "error_type": "tme"}, "mutant", _labeller()
    )
    assert unsampled["round0_item"] is None and unsampled["mini_pass"] is None and unsampled["small_pass"] is None
    matched = record_labels({"item_id": "r0-0001", "content": "x"}, "self", _labeller({"r0-0001"}))
    assert matched["mini_pass"] is None and matched["small_pass"] is None
    # A record without its own error type takes its prompt's.
    assert matched["error_type"] == "tme"


def _upstream() -> Upstream:
    pairs = [
        {"commit": "aaa", "broken_side_licensed": False, "fixed_author": "fixer", "broken_author": "early"}
        | {"broken_pr": 1, "broken_pr_created": "2026-11-28T00:00:00Z", "basis": "none"},
        {"commit": "bbb", "broken_side_licensed": True, "fixed_author": "fixer", "broken_author": "late"},
    ]
    credits = [{"problem_id": "oeis-a1", "credit": "prover"}, {"problem_id": "oeis-a2", "credit": None}]
    mutants = [{"incorrect_proof": "theorem m : 1 = 1 := by simp_arith", "problem_id": "oeis-a1"}]
    april = [{"fixed_id": "f1", "source": "numina_human"}]
    return Upstream(pairs, credits, mutants, april)


def test_a_pair_whose_broken_pr_predates_the_licence_clause_is_dropped_and_others_stay():
    upstream = _upstream()
    assert upstream.unlicensed({"id": "real-rejected_pr/oeis-a1/aaa", "source": "real-rejected_pr"})["broken_pr"] == 1
    assert upstream.unlicensed({"id": "real-multi_commit/oeis-a1/bbb", "source": "real-multi_commit"}) is None
    assert upstream.unlicensed({"rejected_commit": "aaa", "source": "rejected_pr"}) is not None
    # A commit id that only looks alike in another source is no Left to Solve pair.
    assert upstream.unlicensed({"id": "self-r0/aaa", "source": "self-r0"}) is None


def test_left_to_solve_rows_are_credited_to_the_proof_and_pr_accounts_and_others_to_none():
    upstream = _upstream()
    real = {"id": "real-rejected_pr/oeis-a1/bbb", "group": "oeis:1"}
    assert upstream.credits(real, "real", None) == ["prover", "fixer", "late"]
    assert upstream.credits({"id": "oma-mutant/oeis-a2/tme/x", "group": "oeis:2"}, "mutant", None) == []
    self_row = {"id": "self-r0/r0-0001#1", "group": "mutant:oeis:1"}
    assert upstream.credits(self_row, "self", "theorem m : 1 = 1 :=  by simp_arith") == ["prover"]
    assert (
        upstream.credits({"id": "april/f1/x", "group": "april:1"}, "april", "theorem m : 1 = 1 := by simp_arith")
        is None
    )
    assert upstream.april_upstream({"id": "april/f1/x", "source": "april"}) == "numina_human"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
