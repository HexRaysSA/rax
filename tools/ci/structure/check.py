"""Check source growth, workspace boundaries and repository layout.

`debt.toml` registers existing structural debt and generated sources.
`dependencies.toml` lists the engine crates each package may use.
"""

import argparse
import json
from pathlib import Path
import runpy
import sys
import tomllib

from inventory import BYTE_LIMIT, LINE_LIMIT, ROOT, SOURCE_ROOTS, output, source_inventory
import modules
import repository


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
            yield f"{path}: use a semantic module name instead of misc, extra or part numbers"

        if current["path_attributes"] > previous.get("path_attributes", 0):
            yield f"{path}: added #[path] overrides"

        if path in GENERATED:
            continue

        for metric, limit in (("lines", LINE_LIMIT), ("bytes", BYTE_LIMIT)):
            size = current[metric]
            if size >= limit and size > previous.get(metric, 0):
                yield f"{path}: {size} {metric} reaches or increases the {limit} limit"


def renames(base):
    fields = output(
        "git", "diff", "--name-status", "-z", "--find-renames", "--diff-filter=R",
        base, "HEAD", "--", *SOURCE_ROOTS,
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

            if name == "rax-smir-interpreter" and target.startswith("rax-isa-"):
                if target != "rax-isa-hexagon" or not dependency.get("optional"):
                    yield f"{name}: only the optional Hexagon core may link a direct CPU"

            if name == "rax-platform" and target.startswith("rax-") and target != "rax-core":
                yield f"{name}: firmware descriptions cannot depend on {target}"

            stateless = {"rax-oracle", "rax-smir", "rax-smir-x86_64"}
            if name in stateless or name.startswith("rax-model-"):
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
    """Follow unconditional edges from CPUs, SMIR and process personalities.

    `selection.py` resolves features and covers the optional edges.
    """
    graph = {
        package["name"]: [
            dependency["name"]
            for dependency in package["dependencies"]
            if dependency.get("kind") is None and not dependency.get("optional")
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
            yield f"{root}: reaches {target} without a feature"


def measurements(debt):
    for stats in debt.values():
        stats["oversized"] = stats["lines"] >= LINE_LIMIT or stats["bytes"] >= BYTE_LIMIT
    return debt


def repository_errors(metadata, register, debt):
    files = [path for path in output("git", "ls-files").splitlines() if (ROOT / path).is_file()]
    read = repository.reader(ROOT)
    packages = metadata["packages"]
    names = {package["id"]: package["name"] for package in packages}

    scan = modules.Scan(read, files)
    for package in packages:
        targets = [
            (bool({"lib", "rlib"} & set(target["kind"])), target["src_path"])
            for target in package["targets"]
        ]
        # Visit libraries first so their tests are not attributed to a binary.
        for library, source in sorted(targets, reverse=True):
            path = Path(source).relative_to(ROOT).as_posix()
            scan.target(package["name"], path, library=library)

    workflows = {
        path: read(path)
        for path in files
        if path.startswith(".github/workflows/") and path.endswith((".yml", ".yaml"))
    }
    commands = {path: list(repository.test_commands(text)) for path, text in workflows.items()}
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
    run = repository.run_targets(integration, root["features"], workflows, commands, defaults)

    yield from repository.root_errors(files)
    yield from repository.module_errors(files)
    yield from repository.register_errors(register, measurements(debt))
    headers = repository.generated_headers(read, files)
    yield from repository.generated_errors(register, headers, set(files))
    yield from repository.reachability_errors(register, files, scan.reached)
    yield from repository.link_errors(read, files)
    yield from repository.script_errors(read, files)
    yield from repository.filter_errors(commands, scan.tests, defaults)
    yield from repository.target_errors(integration, run, repository.MANUAL_TARGETS)
    yield from repository.path_filter_errors(workflows, files)
    yield from repository.packaging_errors(packages, manifests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Git revision preceding the change")
    args = parser.parse_args()

    before = source_inventory(args.base)["debt"]
    after = source_inventory("HEAD")["debt"]
    manifest = output("cargo", "metadata", "--locked", "--no-deps", "--format-version", "1")
    metadata = json.loads(manifest)
    errors = [
        *source_errors(before, after, renames(args.base)),
        *workspace_errors(metadata),
        *dependency_errors(load("dependencies.toml"), metadata["packages"]),
        *isolation_errors(metadata["packages"]),
        *repository_errors(metadata, load("debt.toml"), after),
    ]
    for error in errors:
        print(error, file=sys.stderr)

    print(f"Source review candidates: {len(before)} -> {len(after)}")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
