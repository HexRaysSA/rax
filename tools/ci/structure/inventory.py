"""Print reproducible migration inventories without modifying source files."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]
BASELINE = "2fb910cee326b180f34e2a981c46cd85bb6a9bd9"
LINE_LIMIT = 2_000
BYTE_LIMIT = 150_000
FRAGMENT = re.compile(r"(?:^|[/_])(?:(?:misc|extra)\d*|part_?\d+)(?:[._/]|$)")
# Rust sources whose size, module layout and names the checks cover.
SOURCE_ROOTS = ("src", "crates", "capi/src")


# Reviewed replacements for baseline tests whose function name no longer exists.
REPLACED_TESTS = {
    # Worker tracking moved to rax-user-core. The new test also overlaps pools
    # on separate threads.
    "parallel_fork_guard_tracks_active_workers": "overlapping_pools",
}

# Baseline integration binaries compiled these sources again through #[path].
# The crate that owns each source now runs its tests once.
CONSOLIDATED_TESTS = {
    # rax-backend: hvf::aarch64::context::output, previously also hvf_arm64_mmio
    "deferred_output_retires_to_an_absolute_wrapping_frontier",
    "failed_pc_publication_never_requests_a_second_device_dispatch",
    "legacy_output_acknowledgement_performs_no_additional_pc_write",
    # rax-devices-core: block_image, previously also virtio_indirect and virtio_ranges
    "failed_host_write_preserves_exact_accepted_prefix_in_cache",
    "immediate_host_failure_preserves_every_cached_byte",
    "interrupted_and_short_host_writes_resume_without_duplication",
    "zero_progress_after_prefix_is_an_error_without_false_remaining_bytes",
    # rax-memory: pc, previously also hvf_memory
    "capacity_is_conserved_across_the_device_window_and_at_the_configured_cap",
    "extent_admission_distinguishes_ram_holes_padding_and_wrapping_addresses",
    "page_rounding_and_unrepresentable_requests_use_the_memory_allocation_contract",
}


def output(*command, checkout=ROOT):
    return subprocess.check_output(command, cwd=checkout, text=True)


def source_inventory(revision):
    """Measure committed blobs, including files moved out of the root crate."""
    listing = output("git", "ls-tree", "-r", revision, "--", *SOURCE_ROOTS)
    sources = {}
    for entry in listing.splitlines():
        metadata, path = entry.split("\t", 1)
        if path.endswith(".rs"):
            sources[path] = metadata.split()[2]

    debt = {}
    with subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as reader:
        for path, digest in sources.items():
            reader.stdin.write(f"{digest}\n".encode())
            reader.stdin.flush()
            header = reader.stdout.readline().split()
            size = int(header[2])
            data = reader.stdout.read(size)
            if len(data) != size or reader.stdout.read(1) != b"\n":
                raise ValueError(f"Incomplete Git blob for {path}")

            lines = data.count(b"\n") + int(bool(data) and not data.endswith(b"\n"))
            overrides = len(re.findall(rb"(?m)^\s*#\[path\s*=", data))
            fragment = bool(FRAGMENT.search(path))
            if lines >= LINE_LIMIT or size >= BYTE_LIMIT or overrides or fragment:
                debt[path] = {
                    "bytes": size,
                    "lines": lines,
                    "path_attributes": overrides,
                    "fragment": fragment,
                }

    if reader.returncode:
        raise RuntimeError("git cat-file failed")
    return {"files": len(sources), "debt": debt}


def targets():
    manifest = output("cargo", "metadata", "--locked", "--format-version", "1", "--no-deps")
    metadata = json.loads(manifest)
    return {
        package["name"]: {
            "default_member": package["id"] in metadata["workspace_default_members"],
            "features": package["features"],
            "targets": sorted(
                (target["kind"], target["name"], target.get("required-features", []))
                for target in package["targets"]
            ),
        }
        for package in metadata["packages"]
    }


def interfaces(revision):
    """Keep declarations and Make prerequisites comparable across moves."""
    header = output("git", "show", f"{revision}:capi/include/rax.h")
    declarations = re.sub(r"/\*.*?\*/", "", header, flags=re.DOTALL)
    functions = re.findall(r"^[ \t]*RAX_API\s+([^;]+);", declarations, re.MULTILINE)
    makefile = output("git", "show", f"{revision}:Makefile")
    rules = re.findall(r"^([\w-]+):(?!=)(.*)$", makefile, re.MULTILINE)
    if not functions or not rules:
        raise ValueError(f"Missing interface declarations at {revision}")

    return {
        "c_api": sorted(" ".join(signature.split()) for signature in functions),
        "make": sorted((name, prerequisites.split()) for name, prerequisites in rules),
    }


def cases(executable, *flags):
    listing = output(executable, "--list", *flags)
    return sorted(row for row in listing.splitlines() if row.endswith(": test"))


def cli(directory):
    """Capture both streams and status, including unsupported option errors."""
    manifest = targets()["rax"]["targets"]
    binaries = [name for kinds, name, _ in manifest if "bin" in kinds]
    if not binaries:
        raise ValueError("No CLI targets discovered")

    probes = {}
    for binary in binaries:
        executable = directory / binary
        for flag in ("--help", "--version", "--invalid-rax-option"):
            result = subprocess.run(
                [executable, flag],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode < 0 or (flag == "--help" and not result.stdout):
                raise ValueError(f"{executable} {flag} failed: {result.stderr}")
            probes[f"{binary} {flag}"] = {
                "status": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
    return probes


def names(inventory, listing):
    """Count tests by function name across all binaries.

    Extraction changes packages and module paths, so neither can identify a test.
    """
    return Counter(
        case.removesuffix(": test").rpartition("::")[2]
        for binary in inventory.values()
        for case in binary[listing]
    )


def missing_tests(before, after, replaced, consolidated=frozenset()):
    """List baseline tests without a counterpart of the same function name.

    A test duplicated at the baseline needs as many copies now.
    """
    current = names(after, "all")
    for name, count in sorted((names(before, "all") - current).items()):
        if name in consolidated and current[name]:
            continue
        replacement = replaced.get(name)
        if not replacement or not any(replacement in candidate for candidate in current):
            yield name, count


def changed_ignores(before, after):
    """List baseline tests that gained or lost `#[ignore]`.

    Several tests can share a name. One changed state only if the name lost a
    copy in the old state and gained a copy in the new one.
    """

    def states(inventory):
        ignored = names(inventory, "ignored")
        return names(inventory, "all") - ignored, ignored

    active_before, ignored_before = states(before)
    active, ignored = states(after)
    for name in sorted(active_before.keys() | ignored_before.keys()):
        lost = active_before[name] - active[name]
        gained = ignored[name] - ignored_before[name]
        if min(lost, gained) > 0:
            yield name, min(lost, gained), "now ignored"
        elif max(lost, gained) < 0:
            yield name, min(-lost, -gained), "no longer ignored"


def tests(features, checkout=ROOT):
    command = [
        "cargo", "test", "--locked", "--no-run", "--message-format=json",
    ]
    if features is not None:
        command.extend(["--no-default-features", "--features", features])

    inventory = {}
    for line in output(*command, checkout=checkout).splitlines():
        artifact = json.loads(line)
        if artifact["reason"] != "compiler-artifact" or not artifact["profile"]["test"]:
            continue
        executable = artifact.get("executable")
        if not executable:
            continue

        target = artifact["target"]
        package = Path(artifact["manifest_path"]).parent.relative_to(checkout)
        key = f"{package.as_posix()}/{target['kind'][0]}/{target['name']}"
        if key in inventory:
            raise ValueError(f"Duplicate test binary {key}")

        inventory[key] = {
            "all": cases(executable),
            "ignored": cases(executable, "--ignored"),
        }

    if not any(binary["all"] for binary in inventory.values()):
        raise ValueError("No tests discovered")
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="inventory", required=True)
    commands.add_parser("targets")
    commands.add_parser("cli").add_argument("directory", type=Path)
    for name in ("sources", "interfaces"):
        commands.add_parser(name).add_argument("revision", nargs="?", default=BASELINE)
    listing = commands.add_parser("tests")
    listing.add_argument("--features")
    listing.add_argument("--checkout", type=Path, default=ROOT)
    comparison = commands.add_parser("compare-tests")
    comparison.add_argument("before", type=Path)
    comparison.add_argument("after", type=Path)
    args = parser.parse_args()

    if args.inventory == "compare-tests":
        before, after = (json.loads(path.read_text()) for path in (args.before, args.after))
        missing = list(missing_tests(before, after, REPLACED_TESTS, CONSOLIDATED_TESTS))
        for name, count in missing:
            print(f"{name}: {count} baseline test(s) without a counterpart", file=sys.stderr)
        changed = list(changed_ignores(before, after))
        for name, count, state in changed:
            print(f"{name}: {count} baseline test(s) {state}", file=sys.stderr)
        sys.exit(bool(missing or changed))

    if args.inventory == "cli":
        result = cli(args.directory)
    elif args.inventory == "sources":
        result = source_inventory(args.revision)
    elif args.inventory == "interfaces":
        result = interfaces(args.revision)
    elif args.inventory == "tests":
        result = tests(args.features, args.checkout.resolve())
    else:
        result = targets()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
