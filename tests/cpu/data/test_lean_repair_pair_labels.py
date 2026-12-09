#!/usr/bin/env python
"""Pair labels diff the normalised last Lean blocks of chosen and rejected, point the spans at the differing lines of
each answer, tag a diff of at most `max_lines` lines minimal and read the rejected error type from its Lean message."""

import pytest

from scripts.before_training.lean_repair.label_pairs import diff_labels, edit_tag, error_type, lean_lines, pair_kind

HEADER = "import Mathlib\n\ntheorem t (a b : ℕ) : a + b = b + a := by\n"


def _answer(body: str, prose: str = "Fixed.\n") -> str:
    return f"{prose}```lean\n{HEADER}{body}```\n"


@pytest.mark.cpu
def test_normalisation_strips_trailing_space_and_collapses_blank_runs():
    content = _answer("  omega   \n\n\n\n  rfl\n\n")
    lines = lean_lines(content)
    assert [t for t, *_ in lines] == [
        "import Mathlib",
        "",
        "theorem t (a b : ℕ) : a + b = b + a := by",
        "  omega",
        "",
        "  rfl",
    ]
    assert all(content[s:e] == t for t, s, e in lines)
    assert diff_labels(_answer("  omega\n\n  rfl\n"), content)["diff_lines"] == 0


@pytest.mark.cpu
def test_one_replaced_line_is_a_two_line_diff_with_spans_on_that_line():
    chosen = _answer("  have h := Nat.add_comm a b\n  exact h\n", prose="Use add_comm.\n")
    rejected = _answer("  have h := Nat.add_comm a b\n  exact h.symm\n")
    diff = diff_labels(chosen, rejected)
    assert diff["diff_lines"] == 2
    assert diff["diff_tokens"] == 2
    assert diff["first_diff_line"] == 5
    assert [chosen[s:e] for s, e in diff["chosen_diff_spans"]] == ["  exact h"]
    assert [rejected[s:e] for s, e in diff["rejected_diff_spans"]] == ["  exact h.symm"]


@pytest.mark.cpu
def test_identical_blocks_have_no_diff_and_the_last_block_is_compared():
    chosen = "Draft:\n```lean\nexample : True := by\n  simp\n```\n" + _answer("  omega\n")
    diff = diff_labels(chosen, _answer("  omega\n"))
    assert (diff["diff_lines"], diff["diff_tokens"], diff["first_diff_line"]) == (0, 0, None)
    assert diff["chosen_diff_spans"] == diff["rejected_diff_spans"] == []


@pytest.mark.cpu
def test_adjacent_changed_lines_merge_into_one_span_and_insertions_count():
    chosen = _answer("  have h1 := 1\n  have h2 := 2\n  omega\n")
    rejected = _answer("  omega\n")
    diff = diff_labels(chosen, rejected)
    assert diff["diff_lines"] == 2
    assert [chosen[s:e] for s, e in diff["chosen_diff_spans"]] == ["  have h1 := 1\n  have h2 := 2"]
    assert diff["rejected_diff_spans"] == []


@pytest.mark.cpu
def test_an_answer_without_a_lean_block_raises():
    with pytest.raises(ValueError, match="no complete Lean block"):
        diff_labels("no proof here", _answer("  omega\n"))


@pytest.mark.cpu
@pytest.mark.parametrize(("lines", "tag"), [(0, "minimal_edit"), (4, "minimal_edit"), (5, "wholesale")])
def test_edit_tag_threshold_is_inclusive(lines, tag):
    assert edit_tag({"diff_lines": lines}, 4) == tag


def _verdict(*failures: tuple[str, str]) -> dict:
    return {"failures": [{"check": check, "detail": detail} for check, detail in failures]}


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("verdict", "expected"),
    [
        (_verdict(("lean_error", "`simp` made no progress")), "simp_no_progress"),
        (_verdict(("lean_error", "Application type mismatch: The argument\n  h\nhas type")), "type_mismatch"),
        (_verdict(("lean_error", "Function expected at\n  f\nbut this term has type")), "type_mismatch"),
        (_verdict(("lean_error", "Unknown identifier `Nat.foo_bar`")), "unknown_identifier"),
        (_verdict(("lean_error", "Unknown constant `Real.baz`")), "unknown_identifier"),
        (_verdict(("lean_error", "failed to synthesize\n  Decidable p")), "instance_synth"),
        (_verdict(("lean_error", "Tactic `simp` failed with nested error:\nmaximum recursion depth")), "timeout"),
        (_verdict(("timeout", "")), "timeout"),
        (_verdict(("lean_error", "unsolved goals\n⊢ a + b = b + a")), "unsolved_goals"),
        (_verdict(("lean_error", "Tactic `rewrite` failed: Did not find an occurrence")), "tactic_failed"),
        (_verdict(("lean_error", "The rfl tactic failed.")), "tactic_failed"),
        (_verdict(("lean_error", "omega could not prove the goal:\na possible counterexample")), "tactic_failed"),
        (_verdict(("lean_error", "linarith failed to find a contradiction")), "tactic_failed"),
        (_verdict(("lean_error", "`ring_nf` made no progress")), "tactic_failed"),
        (_verdict(("lean_error", "unexpected token ','; expected term")), "other"),
        (_verdict(("statement_changed", "expected ...")), "other"),
        (_verdict(("target_missing", ""), ("lean_error", "unsolved goals\n⊢ False")), "unsolved_goals"),
        (_verdict(), "no_message"),
        (None, "no_message"),
    ],
)
def test_error_type_reads_the_first_lean_message(verdict, expected):
    assert error_type(verdict)[0] == expected


@pytest.mark.cpu
def test_pair_kind_names_the_builder_prefix_and_refuses_others():
    assert pair_kind("matched/r0-0001#4~r0-0001#7") == "matched"
    assert pair_kind("pair/r0m-1426") == "short_long"
    with pytest.raises(ValueError, match="prefix"):
        pair_kind("teacher/r0-0001")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
