"""Problem ids of lefttosolve2/open-math-agents: root ids, reduction steps and the source-problem group of an id."""

import json
import re
from pathlib import Path

STEP_SUFFIX = re.compile(r"\.R\d+(\.H\d+)?(\..*)?$")
NATIVE_ID = re.compile(r"^([a-z]+)-(.+)$")
UPSTREAM_FILE_GROUPS = {
    "ErdosProblems": "erdos",
    "OEIS": "oeis",
    "Mathoverflow": "mo",
    "GreensOpenProblems": "green",
}


def root_id(problem_id: str) -> str:
    """The problem a reduction step or reduction belongs to: everything before the first `.R<n>` component."""
    match = STEP_SUFFIX.search(problem_id)
    return problem_id[: match.start()] if match else problem_id


def is_step(problem_id: str) -> bool:
    return root_id(problem_id) != problem_id


def _native_group(prefix: str, rest: str) -> str:
    if prefix == "oeis":
        return f"oeis:{int(rest.lstrip('aA'))}"
    if prefix in ("mo", "erdos", "mse") and rest.isdigit():
        return f"{prefix}:{int(rest)}"
    return f"{prefix}:{rest.lower()}"


class Catalog:
    """Upstream formal-conjectures problems from open-math-agents' `data/catalog.json`, keyed by declaration id."""

    def __init__(self, catalog_path: Path):
        data = json.loads(catalog_path.read_text())
        self.upstream_commit = data["meta"]["upstreamCommit"]
        self.problems = {p["id"]: p for p in data["problems"]}

    def find_entry(self, root: str) -> dict | None:
        """The catalog entry whose id is the longest dotted prefix of `root`, or None."""
        parts = root.split(".")
        for n in range(len(parts), 0, -1):
            entry = self.problems.get(".".join(parts[:n]))
            if entry is not None:
                return entry
        return None

    def group_key(self, problem_id: str) -> str:
        """One key per source problem, shared by an upstream statement, its OMA-native twin and every reduction step.

        OEIS, Erdős, MathOverflow and Green problems get a numbered key so that `OeisA181082.*` and `oeis-a181082`
        (or `Erdos102.*` and `erdos-102`) land in one group; other upstream problems are grouped by their
        formal-conjectures file, and an unmatched upstream id by its namespace.
        """
        root = root_id(problem_id)
        native = NATIVE_ID.match(root)
        if native:
            return _native_group(*native.groups())
        entry = self.find_entry(root)
        if entry is None:
            numbered = re.match(r"^(Erdos|OeisA|Green|Mathoverflow|MathOverflow)(\d+)\.", root)
            if numbered:
                prefix = {"Erdos": "erdos", "OeisA": "oeis", "Green": "green"}.get(numbered.group(1), "mo")
                return f"{prefix}:{int(numbered.group(2))}"
            return f"ns:{root.split('.')[0]}"
        path = Path(entry["file"])
        family = path.parts[1]
        if family in UPSTREAM_FILE_GROUPS and path.stem.isdigit():
            return f"{UPSTREAM_FILE_GROUPS[family]}:{int(path.stem)}"
        if family == "Arxiv":
            return f"arxiv:{path.parts[2]}"
        return f"fc:{path.with_suffix('')}"

    def kind(self, problem_id: str) -> str:
        """`open`, `known` or `warmup` from the catalog, or `uncatalogued`."""
        entry = self.find_entry(root_id(problem_id))
        return entry["kind"] if entry else "uncatalogued"


def family(problem_id: str) -> str:
    """Coarse source family of an id, for stratification: the native prefix or the upstream namespace's family."""
    root = root_id(problem_id)
    native = NATIVE_ID.match(root)
    if native:
        return native.group(1)
    for prefix, name in (("Erdos", "erdos"), ("OeisA", "oeis"), ("Green", "green")):
        if root.startswith(prefix) and root[len(prefix) : len(prefix) + 1].isdigit():
            return name
    return "upstream_other"
