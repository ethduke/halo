"""APRIL-style proof mutations, reimplemented from the paper's description (arXiv 2602.02990, section 3).

Theorem substitution (`thme`) swaps one Mathlib lemma a tactic uses for a lexically close one: same namespace and
the same `_`-separated name with one token replaced, or two tokens exchanged (`lt_of_le` / `le_of_lt`). Tactic
substitution (`tme`) swaps a tactic for another of its equivalence class. Both edit only text inside a tactic the
REPL reported for the compiled correct proof, so a statement is never touched. Rename substitution (`rename`)
writes one lemma under the name it had before a Mathlib rename whose deprecated alias is gone at the pin
(`build_rename_map.py`), the error a proof written for an older Mathlib hits.
"""

import collections
import json
import random
import re

IDENT = re.compile(r"(?<![\w.'])[A-Za-z_][\w'.!?]*")
CLOSE_TOKENS = {
    frozenset(pair)
    for pair in (
        ("lt", "le"),
        ("left", "right"),
        ("pos", "nonneg"),
        ("neg", "nonpos"),
        ("mul", "add"),
        ("add", "sub"),
        ("zero", "one"),
        ("succ", "pred"),
        ("min", "max"),
        ("sup", "inf"),
        ("mono", "anti"),
        ("inj", "surj"),
        ("injective", "surjective"),
        ("union", "inter"),
        ("top", "bot"),
        ("ge", "gt"),
        ("iff", "imp"),
        ("div", "mul"),
        ("mem", "subset"),
        ("card", "ncard"),
        ("sum", "prod"),
        ("head", "tail"),
    )
}
# Each class holds tactics that do similar work; a swap stays inside one class.
TACTIC_CLASSES = (
    ("linarith", "nlinarith", "positivity", "omega"),
    ("simp", "simp_all", "dsimp", "norm_num", "simpa"),
    ("ring", "ring_nf", "field_simp", "nlinarith"),
    ("exact", "apply", "refine", "convert"),
    ("rw", "rwa", "simp only", "erw"),
    ("intro", "intros", "rintro"),
    ("induction", "cases"),
    ("rcases", "obtain"),
    ("left", "right"),
    ("constructor", "refine ⟨?_, ?_⟩", "use"),
    ("decide", "rfl", "norm_num", "simp"),
    ("norm_cast", "push_cast", "exact_mod_cast"),
    ("aesop", "tauto", "simp_all", "grind"),
    ("gcongr", "positivity", "bound"),
    ("exfalso", "by_contra", "push_neg"),
)
# Swaps whose mutant still compiled in at least 70% of 10 or more tries on 200 training proofs: they rarely break.
DROPPED_SWAPS = frozenset(
    {
        ("intro", "intros"), ("intro", "rintro"), ("rw", "erw"), ("rw", "simp only"), ("exact", "apply"),
        ("exact", "refine"), ("simp", "simp_all"), ("simp", "norm_num"), ("simp", "simpa"),
    }
)  # fmt: skip
TACTIC_HEAD = re.compile(r"^(simp only|[A-Za-z_][\w']*)")


class NameIndex:
    """Mathlib theorem names indexed for one-token and token-swap neighbours inside a namespace."""

    def __init__(self, names: list[str]):
        self.names = set(names)
        self._by_slot: dict[tuple, list[str]] = collections.defaultdict(list)
        self._by_bag: dict[tuple, list[str]] = collections.defaultdict(list)
        for name in names:
            namespace, tokens = self._split(name)
            if len(tokens) < 2:
                continue
            for i in range(len(tokens)):
                self._by_slot[(namespace, i, *tokens[:i], *tokens[i + 1 :])].append(name)
            self._by_bag[(namespace, *sorted(tokens))].append(name)

    @staticmethod
    def _split(name: str) -> tuple[str, list[str]]:
        namespace, _, last = name.rpartition(".")
        return namespace, last.split("_")

    def neighbours(self, name: str) -> list[tuple[str, bool]]:
        """Close names with a flag for a `CLOSE_TOKENS` change; empty for a name not in Mathlib."""
        if name not in self.names:
            return []
        namespace, tokens = self._split(name)
        found: dict[str, bool] = {}
        for i in range(len(tokens)):
            for other in self._by_slot.get((namespace, i, *tokens[:i], *tokens[i + 1 :]), ()):
                if other != name:
                    changed = frozenset((tokens[i], self._split(other)[1][i]))
                    found[other] = changed in CLOSE_TOKENS
        for other in self._by_bag.get((namespace, *sorted(tokens)), ()):
            if other != name:
                found.setdefault(other, True)
        return sorted(found.items())


def _offset(source: str, line: int, col: int) -> int:
    lines = source.splitlines(keepends=True)
    return sum(len(text) for text in lines[: line - 1]) + col


def _span_text(source: str, tactic: dict) -> tuple[int, int]:
    start = _offset(source, tactic["pos"]["line"], tactic["pos"]["column"])
    end = _offset(source, tactic["endPos"]["line"], tactic["endPos"]["column"])
    return start, end


def theorem_substitutions(
    source: str, tactics: list[dict], index: NameIndex, rng: random.Random, limit: int
) -> list[dict]:
    """Up to `limit` mutants, each replacing one lemma occurrence inside one tactic with a close Mathlib name."""
    sites = []
    seen = set()
    for tactic in tactics:
        if not tactic.get("endPos"):
            continue
        start, end = _span_text(source, tactic)
        used = set(tactic.get("usedConstants", ()))
        for match in IDENT.finditer(source, start, end):
            token = match.group()
            full = token if token in used else next((c for c in used if c.endswith("." + token)), None)
            key = (match.start(), token)
            if full is None or key in seen:
                continue
            options = index.neighbours(full)
            if options:
                seen.add(key)
                sites.append((match.start(), match.end(), token, full, options))
    rng.shuffle(sites)
    mutants = []
    for start, end, token, full, options in sites[:limit]:
        close = [name for name, is_close in options if is_close]
        choice = rng.choice(close or [name for name, _ in options])
        replacement = choice if token == full else choice[len(full) - len(token) :]
        mutants.append(
            {
                "error_type": "thme",
                "incorrect_proof": source[:start] + replacement + source[end:],
                "correct_name": full,
                "incorrect_name": choice,
            }
        )
    return mutants


def load_removed_renames(path) -> dict[str, list[str]]:
    """`new name -> old names` from `build_rename_map.py`, keeping only old names the pin no longer declares."""
    renames: dict[str, list[str]] = collections.defaultdict(list)
    for row in json.loads(path.read_text())["renames"]:
        if row["removed"]:
            renames[row["new"]].append(row["old"])
    return dict(renames)


def rename_substitutions(
    source: str, tactics: list[dict], renames: dict[str, list[str]], rng: random.Random, limit: int
) -> list[dict]:
    """Up to `limit` mutants, each writing one lemma occurrence under a name Mathlib removed after renaming it."""
    sites = {}
    for tactic in tactics:
        if not tactic.get("endPos"):
            continue
        start, end = _span_text(source, tactic)
        used = set(tactic.get("usedConstants", ()))
        for match in IDENT.finditer(source, start, end):
            token = match.group()
            full = token if token in used else next((c for c in used if c.endswith("." + token)), None)
            if full in renames:
                sites.setdefault(match.start(), (match.end(), token, full))
    picked = list(sites.items())
    rng.shuffle(picked)
    mutants = []
    for start, (end, token, full) in picked[:limit]:
        old = rng.choice(renames[full])
        # the token omits the namespaces `open` supplies; write the old name with the same prefix left off
        omitted = full[: len(full) - len(token)]
        replacement = old[len(omitted) :] if old.startswith(omitted) else old
        mutants.append(
            {
                "error_type": "rename",
                "incorrect_proof": source[:start] + replacement + source[end:],
                "correct_name": full,
                "incorrect_name": old,
            }
        )
    return mutants


def tactic_substitutions(source: str, tactics: list[dict], rng: random.Random, limit: int) -> list[dict]:
    """Up to `limit` mutants, each swapping one tactic's head for another member of its class."""
    sites = []
    for tactic in tactics:
        head = TACTIC_HEAD.match(tactic["tactic"])
        if not head or not tactic.get("endPos"):
            continue
        start, _ = _span_text(source, tactic)
        if not source.startswith(head.group(), start):
            continue
        for tactic_class in TACTIC_CLASSES:
            if head.group() in tactic_class:
                others = [t for t in tactic_class if t != head.group() and (head.group(), t) not in DROPPED_SWAPS]
                if others:
                    sites.append((start, head.group(), others))
                break
    unique = list({start: (start, head, others) for start, head, others in sites}.values())
    rng.shuffle(unique)
    mutants = []
    for start, head, others in unique[:limit]:
        replacement = rng.choice(others)
        mutants.append(
            {
                "error_type": "tme",
                "incorrect_proof": source[:start] + replacement + source[start + len(head) :],
                "correct_name": head,
                "incorrect_name": replacement,
            }
        )
    return mutants
