"""Mathlib renames between two pins, from the deprecated aliases of dated snapshots: old name -> the name it became.

Each snapshot commit (fetched shallow into `--repo`) is scanned for `@[deprecated ...]` declarations: an
`alias old := new`, or a declaration whose attribute names its replacement (`@[deprecated new (since := ...)]`).
Names are made absolute from the enclosing namespaces, a chain of renames is followed to the last name, and an old
name is marked `removed` when the newest snapshot no longer declares it as a deprecated alias and no Mathlib theorem
of that pin carries it (`--names`, the theorem names `build_synthetic_repairs.py` dumps): using it is an unknown
identifier there, not a warning.

    python scripts/before_training/lean_repair/build_rename_map.py --repo <git dir> \
        --snapshots snapshots.txt --names mathlib_theorem_names.txt --out rename_map.json
"""

import argparse
import collections
import json
import re
import subprocess
from pathlib import Path

DEPRECATED = re.compile(r"@\[([^\]]*\bdeprecated\b[^\]]*)\]")
EXPLICIT_TARGET = re.compile(r"\bdeprecated\s+([A-Za-z_][\w'.₀-₉]*)\s*(?:\(|,|$)")
MODIFIERS = r"(?:(?:protected|private|nonrec|noncomputable|meta|partial|unsafe)\s+)*"
DECLARATION = re.compile(
    rf"^\s*{MODIFIERS}(alias|theorem|lemma|def|abbrev|instance)\s+([^\s:⟨(]+)(?:\s*:=\s*([^\s]+))?"
)
SCOPE = re.compile(r"^\s*(?:noncomputable\s+)?(namespace|section|end)\b\s*([^\s-]*)")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout


def scan_file(text: str) -> list[tuple[str, str | None, bool]]:
    """(old name, new name as written or None, private) for every deprecated declaration, names made absolute."""
    found = []
    scopes: list[tuple[str, str]] = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        scope = SCOPE.match(line)
        if scope:
            kind, name = scope.groups()
            if kind in ("namespace", "section"):
                scopes.append((kind, name))
            elif scopes:
                scopes.pop()
            continue
        attribute = DEPRECATED.search(line)
        if not attribute:
            continue
        rest = line[attribute.end() :]
        j = i
        while not rest.strip() and j + 1 < len(lines):
            j += 1
            rest = lines[j]
        declaration = DECLARATION.match(rest)
        if not declaration:
            continue
        kind, old, written_new = declaration.groups()
        target = EXPLICIT_TARGET.search(attribute.group(1))
        new = written_new if kind == "alias" else (target.group(1) if target else None)
        namespace = ".".join(name for k, name in scopes if k == "namespace" and name)
        found.append((absolute(namespace, old), new and (namespace, new), "private" in rest.split(kind)[0]))
    return found


def absolute(namespace: str, name: str) -> str:
    if name.startswith("_root_."):
        return name.removeprefix("_root_.")
    return f"{namespace}.{name}" if namespace else name


def resolve(namespace: str, name: str, known: set[str]) -> str:
    """The absolute name `name` refers to inside `namespace`: the longest enclosing prefix that names a theorem."""
    if name.startswith("_root_."):
        return name.removeprefix("_root_.")
    parts = namespace.split(".") if namespace else []
    for n in range(len(parts), -1, -1):
        candidate = ".".join([*parts[:n], name])
        if candidate in known:
            return candidate
    return absolute(namespace, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True, help="lines of `<sha> <date>`, oldest first")
    parser.add_argument("--names", type=Path, required=True, help="theorem names at the newest snapshot")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    snapshots = [line.split() for line in args.snapshots.read_text().splitlines() if line.strip()]
    known = set(args.names.read_text().split("\n"))
    renames: dict[str, str] = {}
    first_seen: dict[str, str] = {}
    newest_aliases: set[str] = set()
    for index, (sha, date) in enumerate(snapshots):
        hits = git(args.repo, "grep", "-l", "@\\[deprecated", sha, "--", "Mathlib/*.lean")
        paths = [line.split(":", 1)[1] for line in hits.splitlines()]
        olds = set()
        for path in paths:
            for old, new, private in scan_file(git(args.repo, "show", f"{sha}:{path}")):
                olds.add(old)
                if private or new is None:
                    continue
                renames.setdefault(old, resolve(*new, known))
                first_seen.setdefault(old, date)
        if index == len(snapshots) - 1:
            newest_aliases = olds
        print(f"{date}: {len(paths)} files with deprecations, {len(olds)} deprecated names", flush=True)

    def final(name: str) -> str:
        seen = set()
        while name in renames and name not in seen and name not in known:
            seen.add(name)
            name = renames[name]
        return name

    rows = []
    for old in sorted(renames):
        new = final(renames[old])
        if new == old:
            continue
        removed = old not in newest_aliases and old not in known
        rows.append(
            {"old": old, "new": new, "new_is_theorem": new in known, "removed": removed, "since": first_seen[old]}
        )
    counts = collections.Counter((r["removed"], r["new_is_theorem"]) for r in rows)
    summary = {
        "builds_on": {"repository": "leanprover-community/mathlib4", "licence": "Apache-2.0"},
        "snapshots": snapshots,
        "pairs": len(rows),
        "removed_at_newest": sum(r["removed"] for r in rows),
        "removed_with_theorem_target": counts[(True, True)],
        "still_deprecated_alias": sum(not r["removed"] for r in rows),
    }
    args.out.write_text(json.dumps({"summary": summary, "renames": rows}, indent=1, ensure_ascii=False))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
