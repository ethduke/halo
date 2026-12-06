#!/usr/bin/env python
"""Round-0 self-sampling bookkeeping: one check row per distinct proof, follow-ups only where they can teach, and
GRPO groups only over items whose answers both passed and failed."""

import argparse
import json

import pytest

from tests.common.repo import load_script_module

# self_sampling imports its sibling by bare name, as the script does when run from its own directory.
load_script_module("scripts/inference/lean_repair/repair_rounds.py", register=True)
self_sampling = load_script_module("scripts/inference/lean_repair/self_sampling.py")


def _item(item_id: str) -> dict:
    return {
        "id": item_id,
        "source": "mutant",
        "group": f"mutant:{item_id}",
        "error_type": "tme",
        "incorrect_proof": "theorem t : 1 = 1 := by\n  simp\n",
        "correct_proof": "theorem t : 1 = 1 := by\n  rfl\n",
        "error": "simp made no progress",
        "line_at_error": "  simp",
        "state_at_error": "⊢ 1 = 1",
    }


def _answer(answer_id: str, proof: str = "rfl", finish_reason: str = "stop") -> dict:
    return {
        "id": answer_id,
        "content": f"Fixed.\n```lean\ntheorem t : 1 = 1 := by\n  {proof}\n```",
        "reasoning": "think",
        "finish_reason": finish_reason,
        "prompt_tokens": 100,
        "completion_tokens": 200,
    }


def _verdict(answer_id: str, passed: bool, check: str = "lean_error") -> dict:
    failures = [] if passed else [{"check": check, "detail": "x"}]
    messages = [] if passed else [{"severity": "error", "line": 2, "column": 2, "data": "unknown tactic"}]
    return {"id": answer_id, "strict_pass": passed, "cut_off": False, "failures": failures, "messages": messages}


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_check_input_sends_one_row_per_distinct_proof_and_skips_unreadable_answers(tmp_path):
    _write(tmp_path / "items.jsonl", [_item("a"), _item("b")])
    _write(
        tmp_path / "k4.generations.jsonl",
        [
            _answer("a#0", "rfl"),
            _answer("a#1", "rfl   "),  # the same proof up to whitespace
            _answer("a#2", "norm_num"),
            _answer("a#3", "rfl", finish_reason="length"),
            _answer("b#0", "rfl"),  # the same text on another item is checked again
            {"id": "b#1", "error": "HTTP 429"},
        ],
    )
    self_sampling.check_input(argparse.Namespace(run=tmp_path, tag="k4"))
    rows = {r["id"]: r for r in _read(tmp_path / "k4.check_input.jsonl")}
    assert sorted(rows) == ["a#0", "a#2", "b#0"]
    assert rows["a#0"]["duplicates"] == ["a#1"]
    assert rows["a#2"]["duplicates"] == [] and rows["b#0"]["duplicates"] == []
    assert rows["a#0"]["correct_proof"] == _item("a")["correct_proof"] and rows["a#0"]["item_id"] == "a"


def _first_round(tmp_path, outcomes: dict[str, list]):
    """Items with four answers each; an outcome is True, False or a failure check name for an ungradable answer."""
    _write(tmp_path / "items.jsonl", [_item(i) for i in outcomes])
    generations, verdicts = [], []
    for item_id, results in outcomes.items():
        for k, result in enumerate(results):
            answer_id = f"{item_id}#{k}"
            generations.append(_answer(answer_id, "rfl" if result is True else f"tactic{k}"))
            if isinstance(result, str):
                verdicts.append(_verdict(answer_id, False, check=result))
            else:
                verdicts.append(_verdict(answer_id, result))
    _write(tmp_path / "k4.generations.jsonl", generations)
    _write(tmp_path / "k4.verdicts.jsonl", verdicts)


def test_followups_top_up_mixed_items_and_send_failed_answers_back_with_their_feedback(tmp_path):
    _first_round(
        tmp_path,
        {
            "mixed": [True, False, False, True],
            "solved": [True, True, True, True],
            "unsolved": [False, False, False, False],
            "ungradable": [True, False, "memory_limit", False],
        },
    )
    self_sampling.followups(argparse.Namespace(run=tmp_path))
    requests = {r["id"]: r for r in _read(tmp_path / "fu.requests.jsonl")}
    topup = sorted(i for i in requests if not i.endswith(".r2"))
    round2 = sorted(i for i in requests if i.endswith(".r2"))
    assert topup == ["mixed#4", "mixed#5", "mixed#6", "mixed#7"]
    # at most two distinct failed answers per item; none for an item whose answers were not all graded
    assert round2 == ["mixed#1.r2", "mixed#2.r2", "unsolved#0.r2", "unsolved#1.r2"]
    messages = requests["mixed#1.r2"]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert "tactic1" in messages[2]["content"] and "unknown tactic" in messages[3]["content"]


def test_consolidate_keeps_grpo_groups_mixed_and_counts_second_round_rescues(tmp_path):
    run, followups, out = tmp_path / "run", tmp_path / "fu", tmp_path / "out"
    run.mkdir()
    followups.mkdir()
    _first_round(
        run,
        {"mixed": [True, False, False, False], "solved": [True, True, True, True], "unsolved": [False] * 4},
    )
    _write(
        followups / "fu.generations.jsonl",
        [_answer("unsolved#0.r2", "rfl"), _answer("mixed#1.r2", "bad"), _answer("solved#0.r2", "rfl")],
    )
    # the feedback a request showed stays the row's feedback, whatever a later regrade of its attempt says
    sent = [{"role": "assistant", "content": "attempt tactic0"}, {"role": "user", "content": "sent: unknown tactic"}]
    _write(
        run / "fu.requests.jsonl",
        [{"id": i, "messages": sent} for i in ("unsolved#0.r2", "mixed#1.r2", "solved#0.r2")],
    )
    # solved#0 passes on the first round, so a second-round pass answering its old feedback must not become a row
    _write(
        followups / "fu.verdicts.jsonl",
        [_verdict("unsolved#0.r2", True), _verdict("mixed#1.r2", False), _verdict("solved#0.r2", True)],
    )
    self_sampling.consolidate(argparse.Namespace(runs=[run], followups=followups, out=out, extra=[]))
    groups = _read(out / "grpo_groups.jsonl")
    assert [g["item_id"] for g in groups] == ["mixed"]
    assert [c["reward"] for c in groups[0]["completions"]] == [1, 0, 0, 0]
    second = _read(out / "round2_passes.jsonl")
    assert [p["id"] for p in second] == ["unsolved#0.r2"]
    assert second[0]["attempt1"] == "attempt tactic0" and second[0]["feedback"] == "sent: unknown tactic"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["first_round"]["passes"] == 5
    assert summary["first_round"]["items_with_no_pass"] == 1
    assert summary["round2"]["no_pass_items_rescued"] == 1
    assert summary["round2"]["dropped_attempt_now_passes"] == 1


def test_consolidate_adds_a_later_runs_answers_to_the_same_items(tmp_path):
    run, later, followups, out = tmp_path / "run", tmp_path / "later", tmp_path / "fu", tmp_path / "out"
    for directory in (run, later, followups):
        directory.mkdir()
    _first_round(run, {"unsolved": [False] * 4})
    _write(later / "items.jsonl", [_item("unsolved")])
    _write(later / "hard.generations.jsonl", [_answer("unsolved#8", "rfl"), _answer("unsolved#9", "bad")])
    _write(later / "hard.verdicts.jsonl", [_verdict("unsolved#8", True), _verdict("unsolved#9", False)])
    _write(followups / "fu.generations.jsonl", [])
    _write(followups / "fu.verdicts.jsonl", [])
    _write(run / "fu.requests.jsonl", [])
    self_sampling.consolidate(argparse.Namespace(runs=[run], followups=followups, out=out, extra=[f"{later}:hard"]))
    assert _read(out / "item_pass_counts.jsonl") == [{"item_id": "unsolved", "passes": 1, "graded": 6}]
    assert [p["id"] for p in _read(out / "first_round_passes.jsonl")] == ["unsolved#8"]
    assert [len(g["completions"]) for g in _read(out / "grpo_groups.jsonl")] == [6]
    # a later run that reuses an answer id would silently overwrite an earlier answer
    _write(later / "hard.generations.jsonl", [_answer("unsolved#0", "rfl")])
    with pytest.raises(ValueError, match="repeat"):
        self_sampling.consolidate(
            argparse.Namespace(runs=[run], followups=followups, out=out, extra=[f"{later}:hard"])
        )


def test_select_keeps_the_shortest_pass_of_each_hard_item(tmp_path):
    consolidated, out = tmp_path / "consolidated", tmp_path / "out"
    consolidated.mkdir()
    _write(
        consolidated / "item_pass_counts.jsonl",
        [
            {"item_id": "hard", "passes": 2, "graded": 8},
            {"item_id": "easy", "passes": 8, "graded": 8},
            {"item_id": "none", "passes": 0, "graded": 8},
        ],
    )

    def passed(answer_id, tokens, fits=True):
        return {"id": answer_id, "item_id": answer_id.split("#")[0], "content": "c", "reasoning": "r",
                "completion_tokens": tokens, "fits_token_cap": fits}  # fmt: skip

    _write(
        consolidated / "first_round_passes.jsonl",
        [
            passed("hard#0", 3500),
            passed("hard#3", 900),
            passed("hard#4", 1100),
            passed("hard#5", 400, fits=False),
            passed("easy#0", 100),
        ],
    )
    _write(consolidated / "round2_passes.jsonl", [passed("none#1.r2", 1200), passed("none#2.r2", 5000)])
    self_sampling.select(
        argparse.Namespace(
            consolidated=consolidated, out=out, max_pass_rate=0.75, max_completion_tokens=3000, per_item=1
        )
    )
    assert [r["id"] for r in _read(out / "selected_first_round.jsonl")] == ["hard#3"]
    assert [r["id"] for r in _read(out / "selected_round2.jsonl")] == ["none#1.r2"]
    left_out = json.loads((out / "selection.json").read_text())["first_round"]["left_out"]
    assert left_out == {"item solved too often": 1, "too long": 2, "longer pass of a picked item": 1}


def test_select_keeps_a_second_shortest_pass_only_when_its_proof_differs(tmp_path):
    consolidated, out = tmp_path / "consolidated", tmp_path / "out"
    consolidated.mkdir()
    _write(consolidated / "item_pass_counts.jsonl", [{"item_id": "a", "passes": 8, "graded": 8}])

    def passed(answer_id, tokens, proof):
        return {"id": answer_id, "item_id": "a", "content": f"```lean\n{proof}\n```", "reasoning": "r",
                "completion_tokens": tokens, "fits_token_cap": True}  # fmt: skip

    _write(
        consolidated / "first_round_passes.jsonl",
        [
            passed("a#0", 100, "simp"),
            passed("a#1", 200, "simp  "),
            passed("a#2", 300, "omega"),
            passed("a#3", 400, "rfl"),
        ],
    )
    _write(consolidated / "round2_passes.jsonl", [])
    self_sampling.select(
        argparse.Namespace(
            consolidated=consolidated, out=out, max_pass_rate=1.0, max_completion_tokens=3000, per_item=2
        )
    )
    picked = _read(out / "selected_first_round.jsonl")
    assert [(r["id"], r["item_passes"], r["item_graded"]) for r in picked] == [("a#0", 8, 8), ("a#2", 8, 8)]
    left_out = json.loads((out / "selection.json").read_text())["first_round"]["left_out"]
    assert left_out == {"same proof as a picked pass": 1, "longer pass of a picked item": 1}


def _repair_run(tmp_path, eval_hash: str = "e" * 64):
    """A round-0 run whose items fail in different ways, its empty follow-ups, an eval list and a held-out list."""
    run, followups = tmp_path / "run", tmp_path / "fu"
    run.mkdir()
    followups.mkdir()
    _first_round(
        run,
        {
            "solved": [True, True, True, True],
            "rare": [True, False, False, False],
            "never": [False, "sorry", False, False],
        },
    )
    generations = _read(run / "k4.generations.jsonl")
    # rare#1 was cut off with no Lean block, so the finished rare#2 that Lean rejected is the attempt to replay
    generations[5] = {**generations[5], "content": "", "finish_reason": "length"}
    _write(run / "k4.generations.jsonl", generations)
    verdicts = _read(run / "k4.verdicts.jsonl")
    verdicts[9] = _verdict("never#1", False, check="sorry")  # a sorry ranks below a Lean error
    verdicts[8] = _verdict("never#0", False, check="statement_changed")  # never replayed
    _write(run / "k4.verdicts.jsonl", verdicts)
    _write(followups / "fu.generations.jsonl", [_answer("rare#2.r2", "rfl")])
    _write(followups / "fu.verdicts.jsonl", [_verdict("rare#2.r2", True)])
    _write(tmp_path / "eval.jsonl", [{"src_hash": eval_hash, "incorrect_proof": "theorem e : 2 = 2 := by\n  simp"}])
    (tmp_path / "heldout.txt").write_text("other-group\n")
    return argparse.Namespace(
        runs=[run],
        followups=followups,
        extra=[],
        eval_items=tmp_path / "eval.jsonl",
        heldout_groups=[tmp_path / "heldout.txt"],
        run=tmp_path / "repair",
        tag="sr",
        answers=2,
        max_prompts=0,
    )


def test_repair_requests_replay_one_finished_failed_attempt_per_item_hardest_first(tmp_path):
    args = _repair_run(tmp_path)
    self_sampling.repair_requests(args)
    items = _read(args.run / "items.jsonl")
    assert [(i["id"], i["attempt_id"], i["attempt_kind"]) for i in items] == [
        ("never", "never#2", "does_not_compile"),
        ("rare", "rare#2", "does_not_compile"),
    ]
    assert [i["mini_round2_passed"] for i in items] == [None, 1]
    assert (items[1]["item_passes"], items[1]["item_graded"]) == (1, 4)
    requests = _read(args.run / "sr.requests.jsonl")
    assert [r["id"] for r in requests] == ["never#s0", "rare#s0", "never#s1", "rare#s1"]
    messages = requests[1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert "tactic2" in messages[2]["content"] and "unknown tactic" in messages[3]["content"]
    args.max_prompts = 1
    self_sampling.repair_requests(args)
    assert [i["id"] for i in _read(args.run / "items.jsonl")] == ["never"]


def test_repair_requests_refuse_a_held_out_item(tmp_path):
    args = _repair_run(tmp_path)
    (tmp_path / "heldout.txt").write_text("rare\n")  # a mutant's held-out group in the list's bare form
    with pytest.raises(ValueError, match="held-out group rare"):
        self_sampling.repair_requests(args)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
