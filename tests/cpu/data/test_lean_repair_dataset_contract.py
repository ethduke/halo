#!/usr/bin/env python
"""The dataset contract removes a training row that restates an eval item (its proof, its target statement with one
symbol changed, or most of its text) and keeps one that only shares a helper lemma or an OMA `type_of%` target."""

import pytest

from scripts.before_training.lean_repair.dataset_contract import EvalIndex, row_texts, statements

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
