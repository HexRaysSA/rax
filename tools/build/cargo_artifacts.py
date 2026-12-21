"""Resolve rustc dependency directories from the active Cargo build."""

import json
from pathlib import Path


def dependency_flags(messages: bytes | str) -> list[str]:
    """Include hashed dependency outputs even when Cargo also publishes an rlib."""
    directories = set()
    for line in messages.splitlines():
        artifact = json.loads(line)
        if artifact.get("reason") != "compiler-artifact":
            continue

        for filename in artifact["filenames"]:
            path = Path(filename)
            if path.suffix in {".rlib", ".rmeta", ".dylib", ".so"}:
                directories.add(path.parent)

    if not directories:
        raise ValueError("Cargo reported no Rust dependency directories")

    return [f"-Ldependency={directory}" for directory in sorted(directories)]
