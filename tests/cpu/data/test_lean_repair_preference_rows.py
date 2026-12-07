#!/usr/bin/env python
"""Matched correctness pairs pair one of an item's own reasoned passes with one of its own finished failures of similar
length, each answer at most once, and hold out whole item groups."""

import random

import pytest

from scripts.before_training.lean_repair.build_preference_rows import is_eval_group, pick_matched_pairs
from scripts.before_training.lean_repair.build_sft_rows import SELF_SOURCE


def _answer(answer_id: str, passed: bool, tokens: int, reasoning: str = "think", source: str = SELF_SOURCE) -> dict:
    return {
        "id": answer_id,
        "source": source,
        "passed": passed,
        "completion_tokens": tokens,
        "prompt_tokens": 1000,
        "content": "x",
        "reasoning": reasoning,
    }


@pytest.mark.cpu
def test_pairs_are_disjoint_matched_and_within_caps():
    answers = [
        _answer("p1", True, 1000),
        _answer("p2", True, 2000),
        _answer("p3", True, 3900),
        _answer("f1", False, 1100),
        _answer("f2", False, 2200),
        _answer("f3", False, 6000),  # over the token cap
        _answer("f4", False, 1050, reasoning=""),  # no reasoning
        _answer("t1", True, 1000, source="small-r0"),  # not Mini's own
    ]
    pairs = pick_matched_pairs(answers, 4000, 7000, 1.3, 3, random.Random(0))
    assert sorted((c["id"], r["id"]) for c, r in pairs) == [("p1", "f1"), ("p2", "f2")]


@pytest.mark.cpu
def test_total_cap_and_pair_limit():
    answers = [_answer(f"p{i}", True, 1000) for i in range(4)] + [_answer(f"f{i}", False, 1000) for i in range(4)]
    assert len(pick_matched_pairs(answers, 4000, None, 1.3, 2, random.Random(0))) == 2
    assert pick_matched_pairs(answers, 4000, 1500, 1.3, 3, random.Random(0)) == []


@pytest.mark.cpu
def test_eval_groups_are_stable_and_near_share():
    groups = [f"april:{i:016x}" for i in range(2000)]
    held = [g for g in groups if is_eval_group(g, 0.1)]
    assert held == [g for g in groups if is_eval_group(g, 0.1)]
    assert 150 < len(held) < 250
    assert not any(is_eval_group(g, 0.0) for g in groups)
