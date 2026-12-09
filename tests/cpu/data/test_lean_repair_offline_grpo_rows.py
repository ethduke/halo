"""The offline GRPO row builder's reward and its within-cap filter."""

import pytest

from scripts.before_training.lean_repair.build_offline_grpo_rows import answer_reward, is_within_cap

pytestmark = pytest.mark.cpu


def generation(tokens: int, finish_reason: str = "stop") -> dict:
    return {"completion_tokens": str(tokens), "finish_reason": finish_reason}


def test_within_cap_needs_a_stop_at_or_under_the_limit():
    assert is_within_cap(generation(4096), 4096)
    assert not is_within_cap(generation(4097), 4096)
    assert not is_within_cap(generation(4096, "length"), 4096)


def test_reward_without_a_length_penalty_is_the_strict_check_alone():
    assert answer_reward(True, generation(100), 4096, 0.0) == answer_reward(True, generation(4000), 4096, 0.0) == 1.0
    assert answer_reward(False, generation(100), 4096, 0.0) == 0.0


def test_reward_is_zero_for_a_pass_outside_the_cap_and_falls_with_length_inside_it():
    assert answer_reward(True, generation(5000), 4096, 0.1) == 0.0
    assert answer_reward(True, generation(4096, "length"), 4096, 0.1) == 0.0
    assert answer_reward(True, generation(2048), 4096, 0.1) == pytest.approx(0.95)
