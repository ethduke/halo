"""The merged proofs, statements and reductions of an open-math-agents checkout, with the text measures the split uses."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

MAIN_THEOREM = re.compile(r"^\s*(?:theorem|lemma)\s+(OMA\.(?:solution|disproof))\b", re.M)
KINDS = ("proofs", "statements", "reductions")
COMMENT_TOKEN = re.compile(r"/-|-/|--")


def strip_comments(text: str) -> str:
    """Drop nested `/- -/` blocks, `--` line comments and blank lines; `--` inside a string literal is not handled."""
    out, depth, pos = [], 0, 0
    while (token := COMMENT_TOKEN.search(text, pos)) is not None:
        if depth == 0:
            out.append(text[pos : token.start()])
        if token.group() == "/-":
            depth, pos = depth + 1, token.end()
        elif token.group() == "-/":
            depth, pos = max(depth - 1, 0), token.end()
        elif depth:
            pos = token.end()
        else:
            newline = text.find("\n", token.end())
            pos = len(text) if newline < 0 else newline
    if depth == 0:
        out.append(text[pos:])
    return "\n".join(line.rstrip() for line in "".join(out).splitlines() if line.strip())


def code_body(text: str) -> str:
    """Comment-free text without import lines: what a near-duplicate check compares."""
    return "\n".join(line for line in strip_comments(text).splitlines() if not line.startswith("import "))


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class LeanFile:
    problem_id: str
    kind: str
    path: Path
    text: str

    @property
    def code(self) -> str:
        return code_body(self.text)

    @property
    def code_lines(self) -> int:
        return len(self.code.splitlines())

    @property
    def main_theorem(self) -> str | None:
        found = MAIN_THEOREM.findall(self.text)
        return found[-1] if found else None


def load(oma_dir: Path, kind: str) -> dict[str, LeanFile]:
    """Every `<kind>/<id>.lean` of the checkout, keyed by problem id."""
    files = {}
    for path in sorted((oma_dir / kind).glob("*.lean")):
        files[path.stem] = LeanFile(path.stem, kind, path, path.read_text(errors="replace"))
    return files
