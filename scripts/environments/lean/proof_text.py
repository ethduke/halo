"""Text-level reading of a Lean 4 file: its import header, its top-level commands and the declaration a check targets.

Works on a copy with comments and string literals blanked to spaces, so positions and line numbers match the source.
What the elaborated environment decides (types, axioms) is read from Lean itself, in ``verdicts.py``.
"""

import re
from dataclasses import dataclass

# Lean Workbook's header, what a file with no import line gets. APRIL's Workbook rows carry none and need its `open`s:
# under a bare `import Mathlib` 61 of its 1,835 gold test proofs fail, under this header none.
DEFAULT_HEADER = (
    "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 400000\n\nopen BigOperators Real Nat Topology Rat"
)

_HEADER_LINE = re.compile(r"^\s*(?:module|prelude|(?:public\s+)?(?:meta\s+)?import(?:\s+all)?\s+[^\s].*)\s*$")
_IMPORT_LINE = re.compile(r"^\s*(?:public\s+)?(?:meta\s+)?import\b")
_ATTRIBUTES = re.compile(r"^@\[[^\]]*\]\s*")
_MODIFIERS = frozenset({"private", "protected", "noncomputable", "partial", "unsafe", "nonrec", "public", "meta"})
_IDENT = re.compile(r"[^\s(){}\[\]:,⦃⦄]+")
_FENCE_OPEN = re.compile(r"```([^\s`]*)[ \t]*\n")
_LEAN_FENCE_LANGUAGES = frozenset({"", "lean", "lean4", "Lean", "Lean4"})

THEOREM_KINDS = frozenset({"theorem", "lemma"})
# Commands that change what a statement means or how it is checked. A candidate may not add one the reference
# lacks: its effect on the target's elaborated type is caught by the type comparison, but a definition's body or
# meta code that edits the environment is not.
DEFINITION_KINDS = frozenset(
    {
        "def", "abbrev", "instance", "structure", "class", "inductive", "coinductive", "irreducible_def",
        "notation", "infix", "infixl", "infixr", "prefix", "postfix", "macro", "macro_rules", "syntax",
        "attribute", "declare_syntax_cat", "local", "scoped",
    }
)  # fmt: skip
FORBIDDEN_KINDS = frozenset({"axiom", "opaque"})
# Tokens anywhere in the code that run meta code or skip the kernel.
FORBIDDEN_TOKENS = frozenset(
    {
        "#eval", "#exit", "run_cmd", "run_elab", "run_meta", "elab", "elab_rules", "initialize",
        "builtin_initialize", "unsafe", "implemented_by", "extern",
    }
)  # fmt: skip
_COMMAND_STARTS = (
    THEOREM_KINDS
    | DEFINITION_KINDS
    | FORBIDDEN_KINDS
    | FORBIDDEN_TOKENS
    | {"example", "namespace", "section", "end", "open", "variable", "universe", "set_option", "export", "mutual"}
    | {"include", "omit", "deriving", "noncomputable", "#check", "#print", "#reduce", "#guard_msgs", "#help"}
    | {""}  # an attribute-only line: ``@[simp]`` above its declaration
)
_TOKEN = re.compile(r"(?<![\w.'#])(#?[A-Za-z_][\w.']*)")
# Term binders inside a statement that carry their own `:=` (`let n := 2; P n`), which is not the proof's.
_LOCAL_BINDER = re.compile(r"(?<![\w.'])(?:let|letI|have|haveI)(?![\w'!?])")
_SET_OPTION = re.compile(r"\bset_option\s+([\w.]+)\s+(\S+)")
# Options that turn a check off rather than tune it.
FORBIDDEN_OPTION_PREFIXES = ("debug.", "trust")


def blank_comments(text: str) -> str:
    """``text`` with comments and string literals replaced by spaces, newlines kept. Block comments nest."""
    out = list(text)
    i, n, depth = 0, len(text), 0
    while i < n:
        if depth:
            if text.startswith("/-", i):
                depth += 1
                out[i] = out[i + 1] = " "
                i += 2
            elif text.startswith("-/", i):
                depth -= 1
                out[i] = out[i + 1] = " "
                i += 2
            else:
                if text[i] != "\n":
                    out[i] = " "
                i += 1
        elif text.startswith("/-", i):
            depth = 1
            out[i] = out[i + 1] = " "
            i += 2
        elif text.startswith("--", i):
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
        elif text[i] == '"' and (i == 0 or text[i - 1] != "'"):
            i += 1
            while i < n and text[i] != '"':
                if text[i] == "\\":
                    out[i] = " "
                    i += 1
                if i < n and text[i] != "\n":
                    out[i] = " "
                i += 1
            i += 1
        else:
            i += 1
    return "".join(out)


@dataclass(frozen=True)
class Command:
    kind: str  # first keyword after attributes and modifiers
    name: str | None  # declared name, qualified by the enclosing namespaces, for a named declaration
    text: str  # source text, comments blanked
    line: int  # 1-based line the command starts on


@dataclass(frozen=True)
class LeanSource:
    text: str
    header: str  # the import block sent to the REPL once per worker; DEFAULT_HEADER when the file has none
    header_was_added: bool
    body: str  # everything after the import block
    body_line_offset: int  # lines of ``text`` before ``body``
    commands: tuple[Command, ...]

    def theorem_names(self) -> list[str]:
        return [c.name for c in self.commands if c.kind in THEOREM_KINDS and c.name]

    def find_command(self, name: str) -> Command | None:
        matches = [c for c in self.commands if c.name == name]
        return matches[-1] if matches else None

    def kinds(self) -> set[str]:
        return {c.kind for c in self.commands}

    def tokens(self) -> set[str]:
        return {m.group(1) for c in self.commands for m in _TOKEN.finditer(c.text)}

    def options(self) -> dict[str, str]:
        return {m.group(1): m.group(2) for c in self.commands for m in _SET_OPTION.finditer(c.text)}

    def definitions(self) -> list[str]:
        """Each definition-like command's text with whitespace collapsed, in file order."""
        return [" ".join(c.text.split()) for c in self.commands if c.kind in DEFINITION_KINDS]


def _split_header(text: str, blanked: str) -> tuple[list[str], int]:
    """The import lines (comments dropped) and how many source lines the header spans."""
    lines = blanked.split("\n")
    imports: list[str] = []
    end = 0
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        if not _HEADER_LINE.match(line):
            break
        imports.append(line.strip())
        end = i + 1
    return imports, end


def _command_kind(chunk: str) -> tuple[str, list[str]]:
    rest = chunk
    while True:
        stripped = _ATTRIBUTES.sub("", rest.lstrip(), count=1)
        if stripped == rest.lstrip():
            break
        rest = stripped
    words = rest.split()
    while words and words[0] in _MODIFIERS:
        words.pop(0)
    return (words[0] if words else ""), words[1:]


def _chunk_commands(body: str, line_offset: int) -> list[tuple[str, int]]:
    """Top-level commands: a new one starts at each line whose column 0 holds a command keyword (after attributes
    and modifiers); any other line, ``by`` or ``|`` in column 0 among them, continues the command above."""
    chunks: list[tuple[list[str], int]] = []
    pending_attribute = False
    for i, line in enumerate(body.split("\n")):
        starts = bool(line.strip()) and not line[0].isspace() and _command_kind(line)[0] in _COMMAND_STARTS
        if not chunks or (starts and not pending_attribute):
            if line.strip() or chunks:
                chunks.append(([line], line_offset + i + 1))
        else:
            chunks[-1][0].append(line)
        if line.strip():
            stripped = line.strip()
            pending_attribute = stripped.startswith("@[") and _ATTRIBUTES.sub("", stripped) == ""
    return [("\n".join(lines).rstrip(), start) for lines, start in chunks if "".join(lines).strip()]


def _is_lean_file(text: str) -> bool:
    """Whether ``text`` is Lean source rather than a response: every fence sits in a comment or string, and its first
    line of code is an import or a command."""
    blanked = blank_comments(text)
    first = next((line for line in blanked.split("\n") if line.strip()), "")
    return "```" not in blanked and bool(
        _HEADER_LINE.match(first) or _command_kind(first)[0] in _COMMAND_STARTS - {""}
    )


def extract_lean_block(response: str) -> tuple[str | None, bool]:
    """The last fenced Lean block of a model response and whether its fence is left open. A response cut at the
    token limit inside a Lean block yields that unclosed block, its final draft. The text itself when it has no
    fence outside Lean comments and strings (a Lean file whose doc comments hold markdown); ``None`` when it has
    fences but no Lean block."""
    if "```" not in response or _is_lean_file(response):
        return response, False
    block, cut_off, pos = None, False, 0
    while (opening := _FENCE_OPEN.search(response, pos)) is not None:
        close = response.find("```", opening.end())
        is_lean = opening.group(1) in _LEAN_FENCE_LANGUAGES
        if close == -1:
            if is_lean:
                block, cut_off = response[opening.end() :], True
            break
        if is_lean:
            block = response[opening.end() : close]
        pos = close + 3
    return block, cut_off


def parse_source(text: str, default_header: str = DEFAULT_HEADER) -> LeanSource:
    blanked = blank_comments(text)
    imports, header_lines = _split_header(text, blanked)
    has_import = any(_IMPORT_LINE.match(line) for line in imports)
    header = "\n".join(imports) if has_import else default_header
    body_blanked = "\n".join(blanked.split("\n")[header_lines:])
    body = "\n".join(text.split("\n")[header_lines:])

    commands: list[Command] = []
    scopes: list[tuple[str, str]] = []  # (namespace | section, name)
    for chunk, line in _chunk_commands(body_blanked, header_lines):
        kind, words = _command_kind(chunk)
        name = None
        if kind == "namespace" and words:
            scopes.append(("namespace", words[0]))
        elif kind == "section":
            scopes.append(("section", words[0] if words else ""))
        elif kind == "end" and scopes:
            scopes.pop()
        elif kind in THEOREM_KINDS | DEFINITION_KINDS | FORBIDDEN_KINDS and words:
            match = _IDENT.match(words[0])
            if match and kind not in ("attribute", "local", "scoped", "macro_rules", "notation"):
                declared = match.group(0)
                if declared.startswith("_root_."):
                    name = declared.removeprefix("_root_.")
                else:
                    prefix = ".".join(n for k, n in scopes if k == "namespace")
                    name = f"{prefix}.{declared}" if prefix else declared
        commands.append(Command(kind=kind, name=name, text=chunk, line=line))
    return LeanSource(
        text=text,
        header=header,
        header_was_added=not has_import,
        body=body,
        body_line_offset=header_lines,
        commands=tuple(commands),
    )


def statement_skeleton(source: LeanSource, target: str) -> str | None:
    """``source``'s body up to the target's statement, with the proof replaced by ``sorry`` and every later command
    dropped, so the reference's statement elaborates without running its proof. ``None`` when no top-level ``:=``
    closes the statement (a pattern-matching theorem). A ``let`` or ``have`` in the statement owns the next ``:=``."""
    command = source.find_command(target)
    if command is None:
        return None
    body_lines = source.body.split("\n")
    start = command.line - source.body_line_offset - 1
    blanked_cmd = command.text
    depth, binders, cut = 0, 0, None
    for i, ch in enumerate(blanked_cmd):
        if ch in "([{⦃⟨":
            depth += 1
        elif ch in ")]}⦄⟩":
            depth -= 1
        elif depth == 0 and _LOCAL_BINDER.match(blanked_cmd, i):
            binders += 1
        elif depth == 0 and blanked_cmd.startswith(":=", i):
            if not binders:
                cut = i
                break
            binders -= 1
    if cut is None:
        return None
    original_cmd = "\n".join(body_lines[start : start + blanked_cmd.count("\n") + 1])
    prefix = "\n".join(body_lines[:start])
    return f"{prefix}\n{original_cmd[:cut]}:= by sorry\n"
