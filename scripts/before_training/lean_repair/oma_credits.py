"""The GitHub account each open-math-agents proof is credited to, for the dataset's per-row `credit`.

Left to Solve asks that each proof stay credited to the account named in its `-- Credit: @handle` header. A proof
without one is credited to the account that added the file: the handle in a GitHub noreply author address, or the
handle the same author name used in such an address elsewhere; otherwise the credit is unknown.

    python scripts/before_training/lean_repair/oma_credits.py --oma <checkout> --out <oma_credits.jsonl>
"""

import argparse
import collections
import json
import re
import subprocess
from pathlib import Path

CREDIT_HEADER = re.compile(r"^--\s*Credit:\s*@([A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)", re.M)
NOREPLY = re.compile(r"^(?:\d+\+)?([A-Za-z0-9-]+)@users\.noreply\.github\.com$")
# The header sits above the proof; reading this much of a file is enough to find it.
HEADER_CHARS = 3000


def header_credit(text: str) -> str | None:
    """The handle of a `-- Credit: @handle` line near the top of a proof, or None."""
    match = CREDIT_HEADER.search(text[:HEADER_CHARS])
    return match.group(1) if match else None


def commit_adders(oma: Path) -> dict[str, tuple[str, str]]:
    """Each proof file's earliest adding commit's (author name, author email)."""
    log = subprocess.run(
        ["git", "log", "--reverse", "--diff-filter=A", "--format=@@%an%x09%ae", "--name-only", "--", "proofs/"],
        cwd=oma,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    adders, author = {}, ("", "")
    for line in log.splitlines():
        if line.startswith("@@"):
            name, _, email = line[2:].partition("\t")
            author = (name, email)
        elif line.startswith("proofs/") and line not in adders:
            adders[line] = author
    return adders


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--oma", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    adders = commit_adders(args.oma)
    name_handles = collections.defaultdict(collections.Counter)
    for name, email in adders.values():
        if match := NOREPLY.match(email):
            name_handles[name][match.group(1)] += 1
    rows, by_source = [], collections.Counter()
    for path in sorted((args.oma / "proofs").glob("*.lean")):
        credit, source = header_credit(path.read_text(errors="replace")), "header"
        if credit is None and (adder := adders.get(f"proofs/{path.name}")):
            name, email = adder
            if match := NOREPLY.match(email):
                credit, source = match.group(1), "commit_noreply"
            elif name_handles.get(name):
                credit, source = name_handles[name].most_common(1)[0][0], "commit_name"
        if credit is None:
            source = None
        by_source[source] += 1
        rows.append({"problem_id": path.stem, "credit": credit, "credit_source": source})
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(json.dumps({"proofs": len(rows), "by_source": {str(k): n for k, n in by_source.most_common()}}))


if __name__ == "__main__":
    main()
