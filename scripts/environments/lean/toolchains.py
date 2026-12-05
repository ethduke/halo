"""The pinned Lean toolchains a proof check runs on, and where one profile's install lives under a root directory.

A profile names a Lean release, the Lake project whose Mathlib build it checks against, and the Lean REPL tag built
for it. ``setup_toolchain.py`` writes ``<root>/<profile>/install.json``; ``check_proofs.py`` reads it back.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

INSTALL_FILE = "install.json"
REPL_REPOSITORY = "https://github.com/leanprover-community/repl.git"


@dataclass(frozen=True)
class Profile:
    name: str
    toolchain: str  # elan toolchain spec, as a lean-toolchain file holds it
    project_repository: str
    project_rev: str  # full commit the project is checked out at
    mathlib_rev: str  # the Mathlib commit the project's manifest must pin
    repl_tag: str  # leanprover-community/repl tag, built with `toolchain` written over its own
    build_targets: tuple[str, ...] = ()  # project modules built after the Mathlib cache is unpacked


PROFILES = {
    profile.name: profile
    for profile in (
        Profile(
            name="v4.33.1",
            toolchain="leanprover/lean4:v4.33.1",
            project_repository="https://github.com/google-deepmind/formal-conjectures.git",
            project_rev="9097e2f90e66d2f6244209cb1c07f7120d17ec53",
            mathlib_rev="0df444a360eaa60ab8c11dca51a86af692955474",
            repl_tag="v4.33.0",
            build_targets=("FormalConjecturesUtil",),
        ),
        Profile(
            name="v4.22.0-rc4",
            toolchain="leanprover/lean4:v4.22.0-rc4",
            project_repository="https://github.com/leanprover-community/mathlib4.git",
            project_rev="928758ac3743dc7f171fc66f450506723896f1c5",
            mathlib_rev="928758ac3743dc7f171fc66f450506723896f1c5",
            repl_tag="v4.22.0-rc4",
        ),
    )
}


@dataclass(frozen=True)
class Install:
    """Where one profile's pieces sit on this host."""

    profile: str
    elan_home: str
    toolchain_bin: str  # the toolchain's own bin directory: lake and lean are called from it, not through elan
    project_dir: str
    repl_binary: str

    def save(self, root: Path) -> Path:
        path = root / self.profile / INSTALL_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        return path


def require_profile(name: str) -> Profile:
    if name not in PROFILES:
        raise SystemExit(f"unknown Lean profile {name!r}; known profiles: {', '.join(PROFILES)}")
    return PROFILES[name]


def load_install(root: Path, profile: str) -> Install:
    """The install ``setup_toolchain.py`` recorded for ``profile`` under ``root``; raises when there is none."""
    require_profile(profile)
    path = root / profile / INSTALL_FILE
    if not path.is_file():
        raise SystemExit(
            f"no {INSTALL_FILE} for profile {profile} under {root}: run setup_toolchain.py --root {root} "
            f"--profile {profile} first"
        )
    return Install(**json.loads(path.read_text(encoding="utf-8")))
