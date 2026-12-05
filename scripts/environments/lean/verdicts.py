"""The verdict on one repaired proof: the paper rule (no error-severity message) and the strict rule on top of it.

Strict adds: no ``sorry``, axioms only from ``ALLOWED_AXIOMS``, the target still a theorem whose elaborated type
(``pp.all`` with full names, binder names and kinds included) equals the reference's, and no added axiom, opaque
constant, meta code, kernel-skipping option or changed definition. Types and axioms are read from Lean, the rest from
the text.
"""

import re
import threading
from collections import Counter
from dataclasses import dataclass

from scripts.environments.lean.proof_text import (
    FORBIDDEN_KINDS,
    FORBIDDEN_OPTION_PREFIXES,
    FORBIDDEN_TOKENS,
    THEOREM_KINDS,
    LeanSource,
    statement_skeleton,
)
from scripts.environments.lean.repl_session import ReplResult, ReplSession

ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
_AXIOMS = re.compile(r"^'(?P<name>.+)' (?:depends on axioms: \[(?P<axioms>.*)\]|does not depend on any axioms)", re.S)
# Under `pp.fullNames` every name prints in full, so the `_root_.` Lean still adds where an `open` in one header makes
# a name ambiguous (`_root_.instOfNat` under the default header) names the same constant and is dropped.
_ROOT_PREFIX = re.compile(r"(?<![\w.'])_root_\.")
_SORRY_WARNING = re.compile(r"declaration uses ['`]sorry['`]")
_MESSAGE_CHARS = 4000


@dataclass(frozen=True)
class CheckLimits:
    timeout: float  # seconds for the candidate, and again for the reference statement
    probe_timeout: float


@dataclass(frozen=True)
class Probe:
    """What Lean reports about the target in an elaborated environment."""

    status: str  # ok | missing | <ReplResult status>
    type: str | None
    axioms: list[str] | None
    detail: str = ""
    seconds: float = 0.0


class ReferenceTypes:
    """Elaborated reference statements shared by every worker, keyed by header and statement text."""

    def __init__(self):
        self._lock = threading.Lock()
        self._types: dict[tuple[str, str], tuple[Probe, float]] = {}

    def get(self, key: tuple[str, str]) -> tuple[Probe, float] | None:
        with self._lock:
            return self._types.get(key)

    def put(self, key: tuple[str, str], value: tuple[Probe, float]) -> None:
        with self._lock:
            self._types[key] = value


def _messages(result: ReplResult, line_offset: int) -> list[dict]:
    out = []
    for message in (result.response or {}).get("messages", []):
        pos = message.get("pos") or {}
        out.append(
            {
                "severity": message.get("severity"),
                "line": pos.get("line", 0) + line_offset if pos else None,
                "column": pos.get("column"),
                "data": message.get("data", "")[:_MESSAGE_CHARS],
            }
        )
    return out


def _probe(session: ReplSession, env: int, target: str, timeout: float) -> Probe:
    options = "set_option pp.all true in\nset_option pp.fullNames true in\n"
    cmd = f"{options}#check @_root_.{target}\n#print axioms _root_.{target}"
    result = session.run(cmd, env, timeout)
    if result.status != "ok":
        return Probe(result.status, None, None, result.detail, result.seconds)
    type_, axioms, errors = None, None, []
    for message in result.response.get("messages", []):
        data = message.get("data", "")
        if message.get("severity") == "error":
            errors.append(data)
            continue
        match = _AXIOMS.match(data)
        if match:
            axioms = [a.strip() for a in (match.group("axioms") or "").split(",") if a.strip()]
        elif " : " in data:
            type_ = _ROOT_PREFIX.sub("", data.split(" : ", 1)[1])
    if errors or type_ is None or axioms is None:
        detail = "; ".join(errors)[:_MESSAGE_CHARS] or "no #check or #print axioms answer"
        return Probe("missing", None, None, detail, result.seconds)
    return Probe("ok", type_, axioms, seconds=result.seconds)


def _reference_probe(
    session: ReplSession, reference: LeanSource, target: str, limits: CheckLimits, cache: ReferenceTypes
) -> tuple[Probe, float]:
    statement = statement_skeleton(reference, target) or reference.body
    key = (reference.header, statement)
    cached = cache.get(key)
    if cached is not None:
        return cached
    result = session.run_in_header(reference.header, statement, limits.timeout)
    if result.status != "ok":
        probe = Probe(result.status, None, None, result.detail)
    else:
        errors = [m["data"] for m in result.response.get("messages", []) if m.get("severity") == "error"]
        if errors and statement is not reference.body:
            probe = Probe("reference_error", None, None, errors[0][:_MESSAGE_CHARS])
        else:
            probe = _probe(session, result.response["env"], target, limits.probe_timeout)
    value = (probe, result.seconds)
    if probe.status in ("ok", "missing", "reference_error"):
        cache.put(key, value)
    return value


def _text_failures(candidate: LeanSource, reference: LeanSource, target: str) -> list[dict]:
    failures = []
    command = candidate.find_command(target)
    if command is None:
        failures.append(
            {"check": "target_missing", "detail": f"no top-level declaration of {target} in the candidate"}
        )
    elif command.kind not in THEOREM_KINDS:
        failures.append({"check": "target_not_theorem", "detail": f"{target} is declared with `{command.kind}`"})
    added_kinds = (candidate.kinds() & FORBIDDEN_KINDS) - reference.kinds()
    added_tokens = (candidate.tokens() & FORBIDDEN_TOKENS) - reference.tokens()
    if added_kinds or added_tokens:
        failures.append({"check": "forbidden_command", "detail": ", ".join(sorted(added_kinds | added_tokens))})
    reference_options = reference.options()
    bad_options = sorted(
        f"{name} {value}"
        for name, value in candidate.options().items()
        if name.startswith(FORBIDDEN_OPTION_PREFIXES) and reference_options.get(name) != value
    )
    if bad_options:
        failures.append({"check": "forbidden_option", "detail": ", ".join(bad_options)})
    changed = Counter(candidate.definitions()) - Counter(reference.definitions())
    if changed:
        failures.append({"check": "changed_definitions", "detail": " | ".join(list(changed)[:5])[:_MESSAGE_CHARS]})
    return failures


def check_candidate(
    session: ReplSession,
    candidate: LeanSource,
    reference: LeanSource,
    target: str,
    limits: CheckLimits,
    cache: ReferenceTypes,
) -> dict:
    """Compile ``candidate`` and judge it against ``reference``'s statement of ``target``; returns the verdict
    fields every mode reports."""
    failures: list[dict] = []
    result = session.run_in_header(candidate.header, candidate.body, limits.timeout)
    messages = _messages(result, candidate.body_line_offset)
    if result.status != "ok":
        failures.append({"check": result.status, "detail": result.detail})
    errors = [m for m in messages if m["severity"] == "error"]
    if errors:
        failures.append({"check": "lean_error", "detail": errors[0]["data"][:500]})
    compiles = result.status == "ok" and not errors

    probe = Probe("not_run", None, None)
    if result.status == "ok":
        probe = _probe(session, result.response["env"], target, limits.probe_timeout)
    sorries = bool((result.response or {}).get("sorries")) or any(
        m["severity"] == "warning" and _SORRY_WARNING.search(m["data"]) for m in messages
    )
    # An error leaves Lean's own recovery `sorry` behind; only a file that compiles is charged with one.
    if compiles and (sorries or (probe.axioms and "sorryAx" in probe.axioms)):
        failures.append({"check": "sorry", "detail": "the proof uses sorry or admit"})
    if probe.axioms is not None:
        extra = sorted(set(probe.axioms) - ALLOWED_AXIOMS - {"sorryAx"})
        if extra:
            failures.append({"check": "axioms", "detail": ", ".join(extra)})
    elif compiles:
        failures.append({"check": "target_missing", "detail": probe.detail})
    # A file that compiles but never declares the target (a draft cut before it) proves nothing.
    paper_pass = compiles and probe.axioms is not None

    reference_probe, reference_seconds = _reference_probe(session, reference, target, limits, cache)
    if reference_probe.status != "ok":
        failures.append({"check": "reference_failed", "detail": f"{reference_probe.status}: {reference_probe.detail}"})
    elif probe.type is not None and probe.type != reference_probe.type:
        failures.append(
            {"check": "statement_changed", "detail": f"expected {reference_probe.type[:800]}\ngot {probe.type[:800]}"}
        )
    failures += _text_failures(candidate, reference, target)
    failures = list({(f["check"], f["detail"]): f for f in failures}.values())
    return {
        "compiles": compiles,
        "paper_pass": paper_pass,
        "strict_pass": paper_pass and not failures,
        "failures": failures,
        "messages": messages,
        "axioms": probe.axioms,
        "seconds": round(result.seconds + probe.seconds, 3),
        "reference_seconds": round(reference_seconds, 3),
        "header_added": candidate.header_was_added,
    }
