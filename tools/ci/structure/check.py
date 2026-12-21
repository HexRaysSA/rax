"""Check source growth and Cargo boundaries during the workspace migration."""

import argparse
import json
import sys

from inventory import BYTE_LIMIT, LINE_LIMIT, output, source_inventory


# Generated tables have generator-owned sizes. Keep path and naming checks active.
GENERATED = {
    "crates/isa/hexagon/model/src/generated/opcodes.rs",
    "crates/isa/arm/src/aarch64/cpu/fp_profile/allocation_encodings.rs",
    "crates/isa/arm/src/aarch64/cpu/sve/profile_encodings.rs",
    "crates/user/darwin/src/abi/tables.rs",
    "crates/user/linux/src/abi/syscalls.rs",
}


def source_errors(before, after, renamed):
    for path, current in sorted(after.items()):
        previous = before.get(renamed.get(path, path), {})
        if current["fragment"] and not previous.get("fragment"):
            yield f"{path}: use a semantic module name instead of misc or part numbers"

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
        base, "HEAD", "--", "src", "crates", "capi/src",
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
    ]
    for error in errors:
        print(error, file=sys.stderr)

    print(f"Source review candidates: {len(before)} -> {len(after)}")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
