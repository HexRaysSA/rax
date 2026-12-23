"""Check source growth, workspace boundaries and repository layout.

`debt.toml` registers existing structural debt and generated sources.
`dependencies.toml` lists the engine crates each package may use.
`aliases.toml` lists the re-exports that engine crates may not import.
"""

import argparse
from itertools import chain
import json
import os
from pathlib import Path
import posixpath
import runpy
import sys
import tomllib

from aliases import alias_errors
from documents import REFERENCE_PAGES, link_errors
from inventory import (
    BYTE_LIMIT,
    GENERATED_TESTS,
    LINE_LIMIT,
    MEASURED_ROOTS,
    REVIEW_LINES,
    ROOT,
    debt,
    measure,
    output,
)
import modules
import repository
from workflows import steps, test_commands


HERE = Path(__file__).resolve().parent


def load(name):
    with open(HERE / name, "rb") as source:
        return tomllib.load(source)


# Generated tables have generator-owned sizes. Keep path and naming checks active.
GENERATED = {entry["path"] for entry in load("debt.toml")["generated"]}


def source_errors(before, after, renamed):
    for path, current in sorted(after.items()):
        previous = before.get(renamed.get(path, path), {})
        if current["fragment"] and not previous.get("fragment"):
            yield f"{path}: use a semantic module name instead of misc, extra or a piece number"

        if current["path_attributes"] > previous.get("path_attributes", 0):
            yield f"{path}: added #[path] overrides"

        if path in GENERATED:
            continue

        for metric, limit in (("lines", LINE_LIMIT), ("bytes", BYTE_LIMIT)):
            size = current[metric]
            if size >= limit and size > previous.get(metric, 0):
                yield f"{path}: {size} {metric} reaches or increases the {limit} limit"


def review_warnings(before, after, renamed):
    """Name handwritten sources that a change takes past the review ceiling."""
    for path, current in sorted(after.items()):
        previous = before.get(renamed.get(path, path), {}).get("lines", 0)
        crossed = previous < REVIEW_LINES <= current["lines"] < LINE_LIMIT
        if crossed and path not in GENERATED:
            yield (
                f"{path}: {current['lines']} lines, previously {previous}, "
                f"passes the {REVIEW_LINES} line review ceiling"
            )


def renames(base):
    fields = output(
        "git", "diff", "--name-status", "-z", "--find-renames", "--diff-filter=R",
        base, "HEAD", "--", *MEASURED_ROOTS,
    ).split("\0")
    # Each rename consists of a similarity score, old path and new path.
    return {new: old for old, new in zip(fields[1::3], fields[2::3], strict=True)}


def device_dependency_paths(packages):
    """Find a path to the full device library even through optional edges."""
    graph = {
        package["name"]: [dep["name"] for dep in package["dependencies"]]
        for package in packages
    }

    isolated = {
        "rax-checkpoint",
        "rax-config",
        "rax-contracts",
        "rax-smir",
        "rax-smir-interpreter",
        "rax-smir-x86_64",
    }
    for root in graph:
        if root not in isolated and not root.startswith(("rax-model-", "rax-isa-")):
            continue

        pending = [(root,)]
        visited = {root}
        while pending:
            path = pending.pop()
            if path[-1] == "rax-devices":
                yield " -> ".join(path)
                break

            for target in graph.get(path[-1], ()):
                if target not in visited:
                    visited.add(target)
                    pending.append((*path, target))


def workspace_errors(metadata):
    names = {package["id"]: package["name"] for package in metadata["packages"]}
    defaults = {names[key] for key in metadata["workspace_default_members"]}
    expected = {names[key] for key in metadata["workspace_members"]} - {"rax-capi"}
    for name in sorted(defaults ^ expected):
        yield f"{name}: incorrect default workspace membership"

    for path in device_dependency_paths(metadata["packages"]):
        yield f"Unexpected dependency on the general device library: {path}"

    for package in metadata["packages"]:
        name = package["name"]
        if name in {"rax", "rax-capi"}:
            continue

        for dependency in package["dependencies"]:
            target = dependency["name"]
            if target in {"rax", "rax-capi"}:
                yield f"{name}: engine crates cannot depend on {target}"
            if target == "rax-vm":
                yield f"{name}: only the public package may assemble virtual machines"
            if name.startswith("rax-user-") and target.startswith("rax-user-"):
                personality = name in {"rax-user-darwin", "rax-user-linux", "rax-user-windows"}
                if target == "rax-user-cpu" and personality:
                    continue
                if target != "rax-user-core":
                    yield f"{name}: invalid process dependency on {target}"

            if name.startswith("rax-isa-") and target.startswith("rax-isa-"):
                yield f"{name}: CPU crates cannot depend on {target}"

            if name == "rax-platform" and target.startswith("rax-") and target != "rax-core":
                yield f"{name}: firmware descriptions cannot depend on {target}"

            if name == "rax-oracle" or name.startswith(("rax-model-", "rax-smir")):
                if target.startswith("rax-isa-"):
                    yield f"{name}: depend on the guest model instead of {target}"


def dependency_errors(allowed, packages):
    """Compare direct engine dependencies with the table in both directions."""
    members = {package["name"] for package in packages}
    for name in sorted(allowed.keys() ^ members):
        yield f"{name}: dependency table and workspace members differ"

    for package in packages:
        name = package["name"]
        found = {"required": set(), "optional": set(), "dev": set(), "build": set()}
        for dependency in package["dependencies"]:
            target = dependency["name"]
            if target not in members:
                continue
            if dependency.get("target"):
                yield f"{name}: {target} must not depend on the host platform"
            kind = dependency.get("kind")
            if kind is None:
                kind = "optional" if dependency.get("optional") else "required"
            found[kind].add(target)

        for kind, targets in found.items():
            expected = set(allowed.get(name, {}).get(kind, ()))
            for target in sorted(targets - expected):
                yield f"{name}: unreviewed {kind} dependency on {target}"
            for target in sorted(expected - targets):
                yield f"{name}: remove the stale {kind} dependency on {target}"


def isolation_errors(packages):
    """Follow required and optional edges from CPUs, SMIR and process personalities.

    Development edges are not transitive. `workspace_errors` rejects a direct one
    between CPUs, and the dependency table lists every other.
    """
    graph = {
        package["name"]: [
            dependency["name"]
            for dependency in package["dependencies"]
            if dependency.get("kind") is None
        ]
        for package in packages
    }
    personalities = {"rax-user-darwin", "rax-user-linux", "rax-user-windows"}
    integration = {"rax", "rax-capi", "rax-vm", "rax-backend", "rax-backend-emulator"}
    for root in sorted(graph):
        if root.startswith(("rax-isa-", "rax-smir", "rax-model-")) or root == "rax-oracle":
            forbidden = integration | personalities
            forbidden |= {name for name in graph if name.startswith("rax-isa-")}
        elif root in personalities:
            forbidden = integration | personalities
        else:
            continue

        reached, pending = set(), [root]
        while pending:
            for target in graph.get(pending.pop(), ()):
                if target not in reached:
                    reached.add(target)
                    pending.append(target)
        for target in sorted(reached & (forbidden - {root})):
            yield f"{root}: reaches {target}"


def present(root, paths):
    """Drop tracked paths that the checkout has deleted, but keep every link."""
    return [path for path in paths if os.path.lexists(os.path.join(root, path))]


def repository_errors(metadata, register, measured):
    tracked = present(ROOT, output("git", "ls-files", "-z").split("\0")[:-1])
    files = [path for path in tracked if (ROOT / path).is_file()]
    read = repository.reader(ROOT)
    packages = metadata["packages"]
    names = {package["id"]: package["name"] for package in packages}

    scan = modules.Scan(read, files)
    test_roots, engine = set(), {}
    for package in packages:
        for target in package["targets"]:
            path = Path(target["src_path"]).relative_to(ROOT).as_posix()
            library = bool({"lib", "rlib"} & set(target["kind"]))
            test = target["name"] if target["kind"] == ["test"] else None
            if test:
                test_roots.add(path)
            if library and path.startswith("crates/"):
                engine[target["name"].replace("-", "_")] = posixpath.dirname(path)
            scan.target(package["name"], path, library=library, test=test)

    workflows = {
        path: read(path)
        for path in files
        if path.startswith(".github/workflows/") and path.endswith((".yml", ".yaml"))
    }
    commands = {path: list(test_commands(text)) for path, text in workflows.items()}
    if any(repository.runs_embedding(steps(text)) for text in workflows.values()):
        embedding = runpy.run_path(str(ROOT / repository.EMBEDDING))["TARGETS"]
        commands[repository.EMBEDDING] = repository.embedding_commands(embedding)

    defaults = [names[key] for key in metadata["workspace_default_members"]]
    manifests = {
        package["name"]: tomllib.loads(Path(package["manifest_path"]).read_text())["package"]
        for package in packages
    }
    root = next(package for package in packages if package["name"] == "rax")
    integration = {
        target["name"]: target.get("required-features", [])
        for target in root["targets"]
        if target["kind"] == ["test"]
    }
    selections = chain.from_iterable(commands.values())
    run = repository.run_targets(integration, root["features"], selections, defaults)
    corpora = tomllib.loads(read(f"{GENERATED_TESTS}manifest.toml"))

    yield from repository.root_errors(tracked)
    yield from repository.asset_errors(read, tracked)
    yield from repository.module_errors(files, test_roots)
    yield from alias_errors(load("aliases.toml"), read, files, engine)
    yield from repository.register_errors(register, measured)
    headers = repository.generated_headers(read, files)
    yield from repository.generated_errors(register, headers, set(files))
    yield from repository.manifest_errors(corpora, files)
    yield from repository.include_errors(register, scan.items)
    yield from repository.reachability_errors(register, files, scan.reached)
    yield from link_errors(read, files, REFERENCE_PAGES)
    yield from repository.script_errors(read, files)
    yield from repository.filter_errors(commands, scan.libraries, scan.integration, defaults)
    yield from repository.count_errors(workflows)
    yield from repository.target_errors(integration, run, repository.MANUAL_TARGETS)
    yield from repository.path_filter_errors(workflows, files)
    yield from repository.packaging_errors(packages, manifests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Git revision preceding the change")
    args = parser.parse_args()

    before, after = measure(args.base, "HEAD")
    renamed = renames(args.base)
    manifest = output("cargo", "metadata", "--locked", "--no-deps", "--format-version", "1")
    metadata = json.loads(manifest)
    errors = [
        *source_errors(before, after, renamed),
        *workspace_errors(metadata),
        *dependency_errors(load("dependencies.toml"), metadata["packages"]),
        *isolation_errors(metadata["packages"]),
        *repository_errors(metadata, load("debt.toml"), after),
    ]
    for error in errors:
        print(error, file=sys.stderr)

    for warning in review_warnings(before, after, renamed):
        print(f"Warning: {warning}")
    print(f"Source review candidates: {len(debt(before))} -> {len(debt(after))}")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
