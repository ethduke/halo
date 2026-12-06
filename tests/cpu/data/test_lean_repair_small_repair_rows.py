#!/usr/bin/env python
"""Teacher repair rows keep only strict passes that carry reasoning, rank an item's passes shortest first, and replay
Mini's failed attempt with exactly the feedback the teacher's request showed."""

import pytest

from scripts.before_training.lean_repair.build_small_repair_rows import repair_chain, teacher_passes
from scripts.inference.lean_repair.repair_rounds import SYSTEM_PROMPT, feedback_message, first_user_message

ATTEMPT = "Try this.\n```lean\ntheorem t : 1 = 1 := by\n  simp\n```"
VERDICT = {
    "id": "a#2",
    "strict_pass": False,
    "failures": [{"check": "lean_error", "detail": "x"}],
    "messages": [{"severity": "error", "line": 2, "column": 2, "data": "simp made no progress"}],
}


def _item() -> dict:
    return {
        "id": "a",
        "source": "mutant",
        "group": "mutant:arxiv:1",
        "error_type": "tme",
        "incorrect_proof": "theorem t : 1 = 1 := by\n  simp\n",
        "error": "simp made no progress",
        "line_at_error": "  simp",
        "state_at_error": "⊢ 1 = 1",
        "attempt_content": ATTEMPT,
        "attempt_verdict": VERDICT,
    }


def _answer(answer_id: str, tokens: int, reasoning: str = "think", finish_reason: str = "stop") -> dict:
    return {
        "id": answer_id,
        "content": "Fixed.\n```lean\ntheorem t : 1 = 1 := by\n  rfl\n```",
        "reasoning": reasoning,
        "finish_reason": finish_reason,
        "prompt_tokens": 100,
        "completion_tokens": tokens,
    }


def _verdict(answer_id: str, passed: bool, cut_off: bool = False) -> dict:
    return {"id": answer_id, "strict_pass": passed, "cut_off": cut_off, "failures": [], "messages": []}


def test_only_reasoned_finished_strict_passes_count_shortest_first():
    answers = [
        _answer("a#s0", 2500),
        _answer("a#s1", 900),
        _answer("a#s2", 300, reasoning=""),  # no reasoning to train
        _answer("a#s3", 200),  # failed
        _answer("a#s4", 100),  # cut off by the checker
        _answer("a#s5", 50, finish_reason="length"),
    ]
    verdicts = [
        _verdict("a#s0", True),
        _verdict("a#s1", True),
        _verdict("a#s2", True),
        _verdict("a#s3", False),
        _verdict("a#s4", True, cut_off=True),
        _verdict("a#s5", True),
    ]
    passes = teacher_passes([_item()], answers, verdicts)
    assert [g["id"] for g in passes["a"]] == ["a#s1", "a#s0"]


def test_an_answer_for_an_unknown_item_raises():
    with pytest.raises(ValueError, match="names no item"):
        teacher_passes([_item()], [_answer("b#s0", 10)], [])


def test_the_row_replays_the_request_and_trains_the_teacher_reasoning():
    sent = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": first_user_message(_item())},
        {"role": "assistant", "content": ATTEMPT},
        {"role": "user", "content": feedback_message({"content": ATTEMPT, "finish_reason": "stop"}, VERDICT)},
    ]
    row = repair_chain(_item(), _answer("a#s1", 900, reasoning="<|content_thinking|>think")).row()
    assert row["messages"][:-1] == sent
    assert row["messages"][-1]["reasoning_content"] == "think"
    assert row["rounds"] == 2 and row["group"] == "arxiv:1" and row["source"] == "small-repair"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
