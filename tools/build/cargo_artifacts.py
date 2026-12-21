"""Resolve rustc dependency directories from the active Cargo build."""

import json
from pathlib import Path

LIBRARY_SUFFIXES = {".rlib", ".rmeta", ".dylib", ".so"}


def dependency_flags(messages: bytes | str) -> list[str]:
    """Include hashed dependency outputs even when Cargo also publishes an rlib."""
    directories = set()
    for line in messages.splitlines():
        artifact = json.loads(line)
        if artifact.get("reason") != "compiler-artifact":
            continue

        for filename in artifact["filenames"]:
            path = Path(filename)
            if path.suffix in LIBRARY_SUFFIXES:
                directories.add(path.parent)

    if not directories:
        raise ValueError("Cargo reported no Rust dependency directories")

    return [f"-Ldependency={directory}" for directory in sorted(directories)]


def library_dependency_flags(library: Path) -> list[str]:
    """Search the profile directory of a published rlib in either Cargo layout."""
    profile = library.parent
    directories = {profile}
    if (profile / "deps").is_dir():
        directories.add(profile / "deps")
    for path in profile.glob("build/*/*/out/*"):
        if path.suffix in LIBRARY_SUFFIXES:
            directories.add(path.parent)

    return [f"-Ldependency={directory}" for directory in sorted(directories)]
