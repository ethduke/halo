#!/usr/bin/env python
"""Set up one pinned Lean profile for ``check_proofs.py``: toolchain, project with Mathlib's prebuilt cache, REPL.

Never builds Mathlib: after ``lake exe cache get`` it refuses to go on unless ``lake build --no-build Mathlib``
holds. The toolchain goes into ``--elan_home`` (default ``<root>/elan``), so the default toolchain of ``~/.elan``
stays as it is. Imports no ``halo`` module and runs on the bare host.

    python scripts/environments/lean/setup_toolchain.py --root /scratch/lean --profile v4.22.0-rc4
    python scripts/environments/lean/setup_toolchain.py --root /scratch/lean --profile v4.33.1 \\
        --elan_home ~/.elan --project ~/formal-conjectures       # adopt a checkout already at the pin
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from scripts.environments.lean.toolchains import PROFILES, REPL_REPOSITORY, Install, Profile, require_profile


def _run(cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    print(f"$ (cd {cwd} && {' '.join(cmd)})", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _output(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> str:
    return subprocess.run(cmd, cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()


def _toolchain_dir_name(spec: str) -> str:
    # elan's on-disk name for `leanprover/lean4:v4.33.1` is `leanprover--lean4---v4.33.1`.
    owner_repo, _, version = spec.partition(":")
    return f"{owner_repo.replace('/', '--')}---{version}"


def _install_toolchain(profile: Profile, elan_home: Path) -> Path:
    elan = shutil.which("elan") or str(Path.home() / ".elan/bin/elan")
    if not Path(elan).is_file():
        raise SystemExit(
            "no elan binary on PATH or in ~/.elan/bin: install elan first (https://github.com/leanprover/elan)"
        )
    bin_dir = elan_home / "toolchains" / _toolchain_dir_name(profile.toolchain) / "bin"
    if not (bin_dir / "lake").is_file():
        elan_home.mkdir(parents=True, exist_ok=True)
        _run(
            [elan, "toolchain", "install", profile.toolchain], Path.cwd(), {**os.environ, "ELAN_HOME": str(elan_home)}
        )
    if not (bin_dir / "lake").is_file():
        raise SystemExit(f"elan installed {profile.toolchain} but {bin_dir / 'lake'} is missing")
    return bin_dir


def _checkout(repository: str, rev: str, dest: Path, env: dict[str, str]) -> None:
    """A shallow checkout of one commit or tag at ``dest`` with ``repository`` as ``origin`` (Mathlib's ``cache``
    picks its download source from that remote), reused when it already sits at ``rev``."""
    if (dest / ".git").is_dir():
        if _output(["git", "rev-parse", "HEAD"], dest) != _output(["git", "rev-parse", "FETCH_HEAD"], dest):
            raise SystemExit(f"{dest} exists at another commit; remove it or pass a fresh --root")
        if "origin" not in _output(["git", "remote"], dest).split():
            _run(["git", "remote", "add", "origin", repository], dest, env)
        return
    dest.mkdir(parents=True, exist_ok=True)
    _run(["git", "init", "-q"], dest, env)
    _run(["git", "remote", "add", "origin", repository], dest, env)
    _run(["git", "fetch", "-q", "--depth", "1", "origin", rev], dest, env)
    _run(["git", "checkout", "-q", "FETCH_HEAD"], dest, env)


def _verify_project_pins(profile: Profile, project: Path) -> None:
    toolchain = (project / "lean-toolchain").read_text(encoding="utf-8").strip()
    if toolchain != profile.toolchain:
        raise SystemExit(
            f"{project}/lean-toolchain is {toolchain!r}, profile {profile.name} needs {profile.toolchain!r}"
        )
    head = _output(["git", "rev-parse", "HEAD"], project)
    if head != profile.project_rev:
        raise SystemExit(f"{project} is at {head}, profile {profile.name} pins {profile.project_rev}")
    if profile.mathlib_rev != profile.project_rev:
        packages = json.loads((project / "lake-manifest.json").read_text(encoding="utf-8"))["packages"]
        mathlib = next((p.get("rev") for p in packages if p["name"] == "mathlib"), None)
        if mathlib != profile.mathlib_rev:
            raise SystemExit(
                f"{project}/lake-manifest.json pins Mathlib {mathlib}, the profile needs {profile.mathlib_rev}"
            )


def _prepare_project(profile: Profile, project: Path, env: dict[str, str]) -> None:
    _verify_project_pins(profile, project)
    _run(["lake", "exe", "cache", "get"], project, env)
    try:
        _run(["lake", "build", "--no-build", "Mathlib"], project, env)
    except subprocess.CalledProcessError:
        raise SystemExit(
            "Mathlib is not fully built from the cache after `lake exe cache get`; building it would take hours. "
            "Rerun the setup to retry the download, and build Mathlib by hand only on purpose."
        ) from None
    for target in profile.build_targets:
        _run(["lake", "build", target], project, env)


def _build_repl(profile: Profile, repl_dir: Path, env: dict[str, str]) -> Path:
    _checkout(REPL_REPOSITORY, profile.repl_tag, repl_dir, env)
    (repl_dir / "lean-toolchain").write_text(profile.toolchain + "\n", encoding="utf-8")
    _run(["lake", "build", "repl"], repl_dir, env)
    binary = repl_dir / ".lake/build/bin/repl"
    if not binary.is_file():
        raise SystemExit(f"lake build repl finished but {binary} is missing")
    return binary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, required=True, help="directory that holds every profile's install")
    parser.add_argument("--profile", required=True, choices=sorted(PROFILES))
    parser.add_argument("--elan_home", type=Path, help="ELAN_HOME the toolchain goes into (default: <root>/elan)")
    parser.add_argument(
        "--project", type=Path, help="adopt this checkout, already at the profile's pin, as the project"
    )
    args = parser.parse_args(argv)

    profile = require_profile(args.profile)
    root = args.root.expanduser().resolve()
    elan_home = (args.elan_home or root / "elan").expanduser().resolve()
    bin_dir = _install_toolchain(profile, elan_home)
    env = {**os.environ, "ELAN_HOME": str(elan_home), "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}

    project = args.project.expanduser().resolve() if args.project else root / profile.name / "project"
    if not args.project:
        _checkout(profile.project_repository, profile.project_rev, project, env)
    _prepare_project(profile, project, env)
    repl = _build_repl(profile, root / profile.name / "repl", env)

    install = Install(
        profile=profile.name,
        elan_home=str(elan_home),
        toolchain_bin=str(bin_dir),
        project_dir=str(project),
        repl_binary=str(repl),
    )
    print(f"wrote {install.save(root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
