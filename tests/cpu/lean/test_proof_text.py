"""The text layer of the Lean proof checker: header split, target naming, statement skeleton and the strict-mode
text rules. Needs no Lean, so it runs wherever pytest does."""

import pytest

from scripts.environments.lean.proof_text import (
    DEFAULT_HEADER,
    blank_comments,
    extract_lean_block,
    parse_source,
    statement_skeleton,
)
from scripts.environments.lean.verdicts import _text_failures

MODULE_FILE = """/-
Copyright 2025 The Formal Conjectures Authors.
-/
module

public import FormalConjecturesUtil

/-! # A docstring with theorem fake : False := sorry -/

@[expose] public section

namespace OeisA1

def a (n : ℕ) : ℕ := n + 1 -- theorem hidden : True

@[category test, AMS 11]
theorem a_0 : a 0 = 1 := by decide

end OeisA1
"""


def test_comments_and_strings_are_blanked_with_positions_kept():
    text = 'def s := "-- not a comment" /- a /- nested -/ b -/ -- tail\nx'
    blanked = blank_comments(text)
    assert len(blanked) == len(text) and blanked.count("\n") == 1
    assert "nested" not in blanked and "tail" not in blanked and "not a comment" not in blanked
    assert blanked.startswith("def s :=") and blanked.endswith("\nx")


def test_a_module_header_is_split_off_and_names_are_qualified():
    source = parse_source(MODULE_FILE)
    assert source.header == "module\npublic import FormalConjecturesUtil"
    assert not source.header_was_added
    assert source.theorem_names() == ["OeisA1.a_0"]
    assert source.find_command("OeisA1.a").kind == "def"
    target = source.find_command("OeisA1.a_0")
    assert target.kind == "theorem" and target.line == 16  # starts at the attribute line above it


def test_a_file_with_no_import_gets_the_default_header():
    source = parse_source("theorem t (n : ℕ) : n + 0 = n := by\n  simp\n")
    assert source.header == DEFAULT_HEADER and source.header_was_added
    assert source.body_line_offset == 0 and source.theorem_names() == ["t"]


def test_by_in_column_zero_continues_the_declaration():
    source = parse_source(
        "import Mathlib\n\nlemma l (n : ℕ) : n ≤ n + 1 :=\nby\n  omega\n\ntheorem t : True := trivial\n"
    )
    assert [c.kind for c in source.commands] == ["lemma", "theorem"]
    assert source.theorem_names() == ["l", "t"]


def test_the_skeleton_keeps_the_statement_and_drops_the_proof_and_later_commands():
    text = "import Mathlib\n\ntheorem t (f : ℕ → ℕ := fun _ => 0) (h : 0 < 1) :\n    1 = 1 := by\n  exact rfl\n\n#check t\n"
    skeleton = statement_skeleton(parse_source(text), "t")
    assert skeleton.rstrip().endswith("1 = 1 := by sorry")
    assert "(f : ℕ → ℕ := fun _ => 0)" in skeleton  # a binder's default value is not the statement's `:=`
    assert "exact rfl" not in skeleton and "#check" not in skeleton


def test_extract_lean_block_takes_the_last_fenced_block():
    response = "first\n```lean\ntheorem a : True := trivial\n```\nthen\n```lean4\ntheorem b : True := trivial\n```"
    block, cut_off = extract_lean_block(response)
    assert block.strip() == "theorem b : True := trivial" and not cut_off
    assert extract_lean_block("theorem c : True := trivial") == ("theorem c : True := trivial", False)
    assert extract_lean_block("```python\nprint(1)\n```") == (None, False)


def test_extract_lean_block_skips_other_languages_between_lean_blocks():
    response = "```lean\ntheorem a : True := trivial\n```\n```python\nprint(1)\n```\ndone"
    assert extract_lean_block(response) == ("theorem a : True := trivial\n", False)


def test_extract_lean_block_grades_the_final_draft_of_a_cut_off_answer():
    draft = "theorem b : True := by\n  trivial"
    response = f"```lean\ntheorem a : True := sorry\n```\nBetter:\n```lean4\n{draft}"
    assert extract_lean_block(response) == (draft, True)
    # Cut inside a non-Lean block: the last closed Lean block stands.
    assert extract_lean_block("```lean\ntheorem a : True := trivial\n```\n```python\nprint(") == (
        "theorem a : True := trivial\n",
        False,
    )


REFERENCE = "import Mathlib\n\ndef f (n : ℕ) : ℕ := n + 1\n\ntheorem t : f 1 = 2 := by decide\n"


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        (REFERENCE.replace("by decide", "by rfl"), set()),
        (REFERENCE.replace("n + 1", "2 * n"), {"changed_definitions"}),
        (REFERENCE.replace("theorem t", "def t"), {"target_not_theorem", "changed_definitions"}),
        (REFERENCE.replace("theorem t", "theorem t'"), {"target_missing"}),
        ("import Mathlib\n\naxiom cheat : False\n\n" + REFERENCE.split("\n", 2)[2], {"forbidden_command"}),
        (REFERENCE.replace("theorem t", "set_option debug.skipKernelTC true in\ntheorem t"), {"forbidden_option"}),
        (REFERENCE.replace("theorem t", "set_option maxHeartbeats 400000 in\ntheorem t"), set()),
        (REFERENCE + "\nrun_cmd pure ()\n", {"forbidden_command"}),
        (REFERENCE.replace("by decide", "by decide -- axiom opaque #eval"), set()),
    ],
    ids=[
        "proof-only",
        "def-changed",
        "def-target",
        "renamed",
        "axiom",
        "skip-kernel",
        "heartbeats",
        "meta",
        "comment",
    ],
)
def test_text_rules(candidate, expected):
    failures = _text_failures(parse_source(candidate), parse_source(REFERENCE), "t")
    assert {f["check"] for f in failures} == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_statement_skeleton_keeps_a_let_in_the_statement():
    text = (
        "import Mathlib\n\ntheorem t : let n := 2\n    have h : n = 2 := rfl\n    0 < n := by\n  intro n h\n  omega\n"
    )
    skeleton = statement_skeleton(parse_source(text), "t")
    assert skeleton.rstrip().endswith("0 < n := by sorry")
    assert "let n := 2" in skeleton and "have h : n = 2 := rfl" in skeleton and "omega" not in skeleton


def test_extract_lean_block_keeps_a_lean_file_whose_comments_hold_fences():
    text = "import Mathlib\n\n/-- Use it as\n```lean\nexample : t := t\n```\n-/\ntheorem t : True := trivial\n"
    assert extract_lean_block(text) == (text, False)
    # A response opening with prose is still a response, even when a quote leaves its fence inside a "string".
    response = 'Here is the "fix:\n```lean\ntheorem t : True := trivial\n```\n'
    assert extract_lean_block(response) == ("theorem t : True := trivial\n", False)
