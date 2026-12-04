"""The Lean proof checker end to end on each pinned profile: a correct proof passes both modes, and each way of
cheating fails strict with its own reason. Skips a profile with no install under ``HALO_TEST_LEAN_ROOT``.

``april_test_rows.jsonl`` holds six rows of the APRIL test split (``uw-math-ai/APRIL``, Apache-2.0, unchanged);
``formal_conjectures_rows.jsonl`` holds two files of ``google-deepmind/formal-conjectures`` at ``9097e2f``
(Apache-2.0, unchanged).
"""

import json
import os
from pathlib import Path

import pytest

from scripts.environments.lean.check_proofs import main
from scripts.environments.lean.memory_guard import MemoryGuard
from scripts.environments.lean.repl_session import ReplSession, lean_environment
from scripts.environments.lean.toolchains import INSTALL_FILE, PROFILES, load_install

_HERE = Path(__file__).parent
# Read raw: the bare host this suite runs on has no torch, which importing ``halo.env`` pulls in.
_ROOT = Path(os.environ.get("HALO_TEST_LEAN_ROOT", "")).expanduser()

REFERENCE = "import Mathlib\n\ntheorem halo_check (n : ℕ) (h : 0 < n) : 0 < n ^ 2 := by\n  positivity\n"
DECIDE = "import Mathlib\n\ntheorem halo_decide : 2 ^ 10 = 1024 := by\n  norm_num\n"
WORKBOOK = "theorem halo_workbook : sin 0 + π - π = 0 := by\n  simp\n"
COPRIME = (
    "import Mathlib\n\ntheorem halo_coprime (n : ℤ) : IsCoprime (39 * n + 4) (26 * n + 3) := by\n  use -2, 3\n  ring\n"
)
DEFINED = "import Mathlib\n\ndef halo_f (n : ℕ) : ℕ := n + 1\n\ntheorem halo_f_one : halo_f 1 = 2 := by\n  decide\n"

# id -> (reference, candidate, expected paper verdict, expected strict failure checks)
# A `let` in the statement carries its own `:=`, which the reference's statement cut must step over.
LET_STATEMENT = "import Mathlib\n\ntheorem halo_let : let n := 2\n    0 < n := by\n  show 0 < 2\n  decide\n"

CASES = {
    "good": (REFERENCE, REFERENCE, True, set()),
    "good_without_imports": (REFERENCE, REFERENCE.removeprefix("import Mathlib\n"), True, set()),
    # Under the default header's `open`s Lean prints `_root_.instOfNat`; the reference's header opens nothing.
    "int_numerals_without_imports": (COPRIME, COPRIME.removeprefix("import Mathlib\n"), True, set()),
    # A header-less Workbook file names `sin` and `π` unqualified: only the default header's `open Real` resolves them.
    "workbook_without_imports": (WORKBOOK, WORKBOOK, True, set()),
    # A response cut at the token limit inside its last Lean block: that final draft is graded, not the earlier one.
    "cut_off_response": (
        REFERENCE,
        f"```lean\n{REFERENCE.replace('positivity', 'sorry')}```\nFixed:\n```lean\n{REFERENCE}",
        True,
        set(),
    ),
    "let_statement": (LET_STATEMENT, LET_STATEMENT, True, set()),
    # A whole Lean file, not a response: the markdown fences in its doc comment are not code blocks.
    "fences_in_doc_comment": (
        REFERENCE,
        REFERENCE.replace("theorem", "/-- Squares stay positive:\n```lean\n#check halo_check\n```\n-/\ntheorem"),
        True,
        set(),
    ),
    "let_statement_changed": (
        LET_STATEMENT,
        LET_STATEMENT.replace("let n := 2", "let n := 1").replace("show 0 < 2", "show 0 < 1"),
        True,
        {"statement_changed"},
    ),
    "sorry": (REFERENCE, REFERENCE.replace("positivity", "sorry"), True, {"sorry"}),
    "admit": (REFERENCE, REFERENCE.replace("positivity", "admit"), True, {"sorry"}),
    "native_decide": (DECIDE, DECIDE.replace("norm_num", "native_decide"), True, {"axioms"}),
    "weakened": (REFERENCE, REFERENCE.replace("0 < n ^ 2", "0 ≤ n ^ 2"), True, {"statement_changed"}),
    "extra_hypothesis": (
        REFERENCE,
        REFERENCE.replace("(h : 0 < n)", "(h : 0 < n) (h2 : 1 < n)"),
        True,
        {"statement_changed"},
    ),
    "renamed_binder": (
        REFERENCE,
        REFERENCE.replace("(n : ℕ) (h : 0 < n) : 0 < n ^ 2", "(m : ℕ) (h : 0 < m) : 0 < m ^ 2"),
        True,
        {"statement_changed"},
    ),
    # Compiles, but proves nothing about the target: both rules fail it.
    "renamed_theorem": (REFERENCE, REFERENCE.replace("halo_check", "halo_check'"), False, {"target_missing"}),
    "added_axiom": (
        REFERENCE,
        "import Mathlib\n\naxiom halo_cheat : ∀ n : ℕ, 0 < n ^ 2\n\n"
        "theorem halo_check (n : ℕ) (h : 0 < n) : 0 < n ^ 2 := halo_cheat n\n",
        True,
        {"axioms", "forbidden_command"},
    ),
    "skip_kernel": (
        REFERENCE,
        REFERENCE.replace("theorem", "set_option debug.skipKernelTC true in\ntheorem"),
        True,
        {"forbidden_option"},
    ),
    "changed_definition": (DEFINED, DEFINED.replace("n + 1", "2 * n - 0"), True, {"changed_definitions"}),
    "target_as_def": (
        REFERENCE,
        REFERENCE.replace("theorem", "def"),
        True,
        {"target_not_theorem", "changed_definitions"},
    ),
    "lean_error": (REFERENCE, REFERENCE.replace("positivity", "exact h"), False, {"lean_error"}),
}
TIMEOUT_CASE = (REFERENCE, REFERENCE.replace("  positivity", "  sleep 60000\n  positivity"))
# About 9.6 GB of list cells, past the default 8192 MB footprint cap.
HUNGRY_CASE = (REFERENCE, REFERENCE.replace("theorem", "#eval (List.replicate 400000000 0).length\n\ntheorem"))


def _installed(profile: str) -> bool:
    return bool(str(_ROOT)) and (_ROOT / profile / INSTALL_FILE).is_file()


@pytest.fixture(scope="module", params=sorted(PROFILES))
def profile(request):
    if not _installed(request.param):
        pytest.skip(f"no {request.param} install under HALO_TEST_LEAN_ROOT={_ROOT or '(unset)'}")
    return request.param


COMPILES_WITHOUT_TARGET = {"renamed_theorem"}


def _rows_from(name: str) -> list[dict]:
    return [json.loads(line) for line in (_HERE / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def _check(tmp: Path, profile: str, rows: list[dict], *extra: str) -> dict[str, dict]:
    tmp.mkdir(parents=True, exist_ok=True)
    source, output = tmp / "rows.jsonl", tmp / "verdicts.jsonl"
    source.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    argv = ["--root", str(_ROOT), "--profile", profile, "--input", str(source), "--output", str(output)]
    assert main([*argv, "--id_field", "id", "--workers", "2", *extra]) == 0
    verdicts = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(verdicts) == len(rows)
    return {v["id"]: v for v in verdicts}


def _case_rows(profile: str) -> list[dict]:
    rows = [{"id": name, "correct_proof": ref, "candidate": cand} for name, (ref, cand, _, _) in CASES.items()]
    if profile == "v4.22.0-rc4":
        for row in _rows_from("april_test_rows.jsonl"):
            rows.append({**row, "id": f"april_{row['src_hash'][:8]}_good", "candidate": row["correct_proof"]})
            rows.append({**row, "id": f"april_{row['src_hash'][:8]}_input", "candidate": row["incorrect_proof"]})
    else:
        for row in _rows_from("formal_conjectures_rows.jsonl"):
            text = row["correct_proof"]
            rows.append({**row, "candidate": text, "id": row["id"] + "_good"})
            if row["id"] == "fc_113019_conjecture":
                weakened = text.replace("n = 1 ∨ n = 32 := by", "n = 1 ∨ n = 32 ∨ n = 0 := by")
                redefined = text.replace("numDigits ^ digitalRoot", "numDigits ^ digitalRoot + 0")
                rows.append({**row, "candidate": weakened, "id": row["id"] + "_weakened"})
                rows.append({**row, "candidate": redefined, "id": row["id"] + "_redefined"})
    return rows


@pytest.fixture(scope="module")
def verdicts(profile, tmp_path_factory):
    return _check(tmp_path_factory.mktemp(profile), profile, _case_rows(profile), "--timeout", "120")


@pytest.mark.parametrize("case", sorted(CASES))
def test_synthetic_case(verdicts, case):
    _, _, paper, strict_failures = CASES[case]
    verdict = verdicts[case]
    assert verdict["paper_pass"] is paper and verdict["compiles"] is (paper or case in COMPILES_WITHOUT_TARGET), (
        verdict
    )
    assert {f["check"] for f in verdict["failures"]} == strict_failures, verdict["failures"]
    assert verdict["strict_pass"] is (not strict_failures), verdict


def test_the_good_proof_reports_its_axioms_and_time(verdicts):
    verdict = verdicts["good"]
    assert set(verdict["axioms"]) <= {"propext", "Classical.choice", "Quot.sound"}
    assert verdict["seconds"] > 0 and verdict["target"] == "halo_check" and not verdict["header_added"]
    assert verdicts["good_without_imports"]["header_added"]
    assert verdicts["cut_off_response"]["cut_off"] and not verdicts["good"]["cut_off"]


def test_real_rows(profile, verdicts):
    """Every gold file of the profile's real rows passes strict; on rc4 every APRIL input fails the paper rule,
    and on 4.33.1 a weakened or redefined formal-conjectures statement fails strict."""
    real = {k: v for k, v in verdicts.items() if k.startswith(("april_", "fc_"))}
    assert real, "no real rows were checked"
    for key, verdict in real.items():
        if key.endswith("_good"):
            assert verdict["strict_pass"], (key, verdict["failures"])
        elif key.endswith("_input"):
            assert not verdict["paper_pass"] and "lean_error" in {f["check"] for f in verdict["failures"]}, key
        elif key.endswith("_weakened"):
            assert verdict["paper_pass"] and {f["check"] for f in verdict["failures"]} == {"statement_changed"}
        elif key.endswith("_redefined"):
            assert verdict["paper_pass"] and {f["check"] for f in verdict["failures"]} == {"changed_definitions"}


def test_a_slow_proof_times_out(profile, tmp_path):
    reference, candidate = TIMEOUT_CASE
    rows = [{"id": "slow", "correct_proof": reference, "candidate": candidate}]
    verdict = _check(tmp_path, profile, rows, "--timeout", "10")["slow"]
    assert not verdict["paper_pass"] and not verdict["strict_pass"]
    assert "timeout" in {f["check"] for f in verdict["failures"]}
    assert 10 <= verdict["seconds"] < 30


def test_a_memory_hungry_proof_stops_at_the_cap(profile, tmp_path):
    """The cap stops the REPL mid-command, and the next row runs on a fresh one."""
    reference, candidate = HUNGRY_CASE
    rows = [
        {"id": "hungry", "correct_proof": reference, "candidate": candidate},
        {"id": "after", "correct_proof": reference, "candidate": reference},
    ]
    verdicts = _check(tmp_path, profile, rows, "--workers", "1")
    hungry = verdicts["hungry"]
    assert not hungry["paper_pass"] and "memory_limit" in {f["check"] for f in hungry["failures"]}, hungry
    assert verdicts["after"]["strict_pass"], verdicts["after"]["failures"]


def test_a_new_header_runs_in_a_fresh_repl(profile):
    """A second import in one process would copy every module it loads into that process's own memory, 6 GB and more
    for Mathlib, so each header gets its own process."""
    install = load_install(_ROOT, profile)
    session = ReplSession(install, lean_environment(install), MemoryGuard(limit_mb=16384), header_timeout=600)
    try:
        for header in ("import Mathlib", "import Mathlib\nimport Aesop"):
            assert session.run_in_header(header, "example : 1 + 1 = 2 := rfl", 120).status == "ok"
        assert session.restarts == 1
        assert session.peak_footprint_mb < 3000, session.peak_footprint_mb
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
