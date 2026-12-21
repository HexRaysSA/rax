"""Check lockfiles of standalone packages that use the engine by path.

These packages keep their own workspace and lockfile. Adding or relinking an
engine crate changes their dependency graph without touching their files.
"""

from pathlib import Path
import runpy
import subprocess
import sys
import tomllib

from inventory import output


ROOT = Path(__file__).resolve().parents[3]
REFERENCE = "tools/verification/ebpf/reference/run.py"


def engine_dependencies(manifest):
    """Name the engine crates a manifest imports by path."""
    return sorted(
        name
        for table in ("dependencies", "dev-dependencies", "build-dependencies")
        for name, dependency in manifest.get(table, {}).items()
        if (name == "rax" or name.startswith("rax-"))
        and isinstance(dependency, dict)
        and "path" in dependency
    )


def package_manifests(tracked):
    """Pair each lockfile below the root with the manifest that owns it."""
    tracked = set(tracked)
    for path in sorted(tracked):
        lockfile = Path(path)
        manifest = lockfile.with_name("Cargo.toml").as_posix()
        if lockfile.name == "Cargo.lock" and lockfile.parent != Path() and manifest in tracked:
            yield manifest


def standalone_manifests():
    tracked = output("git", "ls-files", "-z", "*Cargo.toml", "*Cargo.lock").split("\0")
    for path in package_manifests(filter(None, tracked)):
        if engine_dependencies(tomllib.loads((ROOT / path).read_text())):
            yield path


def main():
    # Two manifests import the pinned Anza source from its extracted archive.
    runpy.run_path(str(ROOT / REFERENCE))["extract"](ROOT)

    manifests = list(standalone_manifests())
    if not manifests:
        print("No standalone engine packages found", file=sys.stderr)
        return 1

    failed = False
    for path in manifests:
        command = ["cargo", "update", "--workspace", "--locked", "--manifest-path", path]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        if result.returncode:
            failed = True
            print(f"{path}: stale lockfile\n{result.stderr}", file=sys.stderr)
        else:
            print(f"{path}: lockfile is current")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
