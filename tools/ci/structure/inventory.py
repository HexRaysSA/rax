"""Print reproducible migration inventories without modifying source files."""

import argparse
from collections import Counter
import json
from pathlib import Path
import posixpath
import re
import subprocess
import sys

import modules


ROOT = Path(__file__).resolve().parents[3]
BASELINE = "2fb910cee326b180f34e2a981c46cd85bb6a9bd9"
LINE_LIMIT = 2_000
BYTE_LIMIT = 150_000
# Handwritten sources that pass this length get a warning, not an error.
REVIEW_LINES = 1_500
# Generic collections, and pieces that a number tells apart.
FRAGMENT = re.compile(
    r"(?:^|[/_])(?:(?:misc(?:ellaneous)?|extras?)\d*"
    r"|(?:parts?|chunks?|splits?|sections?)_?\d+)(?:[._/]|$)"
)
# A sibling number below 100. Larger ones name vector widths or Windows builds.
SIBLING_NUMBER = re.compile(r"_?(?<!\d)(\d{1,2})$")
REGISTER_WIDTHS = {8, 16, 32, 64}
# Reviewed names of ISA extensions, opcode maps and groups, coprocessors and versions.
# Add a name only if its number comes from a specification or a recorded format.
NUMBERED_NAMES = re.compile(
    r"(?:^|[/_])(?:avx(?:2|10)|bmi[12]|cp1[45]|fma[34]|fprem1|group(?:5|11|15)|map_?0f38"
    r"|mmu_v[56]|sha(?:1|256)msg[12]|sm[34]|sse4|startup_diagnostics_v[12]|x86)$"
)
# Engine sources, whose module layout the checks also cover.
SOURCE_ROOTS = ("src", "crates", "capi/src")
# Directories of handwritten Rust. `docs/` and `vendor/` hold imported sources.
MEASURED_ROOTS = ("src", "crates", "capi", "examples", "guests", "tests", "tools")
# Generated corpora are described by tests/generated/manifest.toml.
GENERATED_TESTS = "tests/generated/"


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


def is_measured(path):
    """Accept Rust sources that the size and naming limits cover."""
    roots = tuple(f"{root}/" for root in MEASURED_ROOTS)
    return path.endswith(".rs") and path.startswith(roots) and not path.startswith(GENERATED_TESTS)


def listing(revision):
    """Map each tracked file of a revision to its blob."""
    blobs = {}
    for entry in output("git", "ls-tree", "-r", "-z", revision).split("\0"):
        if entry:
            metadata, path = entry.split("\t", 1)
            blobs[path] = metadata.split()[2]
    return blobs


def scan_blob(data):
    """Count the lines and #[path] overrides of a source, and list what it includes."""
    lines = data.count(b"\n") + int(bool(data) and not data.endswith(b"\n"))
    overrides, includes = 0, []
    # Few sources need the slower scan, which ignores comments and strings.
    if re.search(rb"path\s*=", data) and re.search(rb"#\[\s*(?:path|cfg_attr)\b", data):
        overrides = len(modules.OVERRIDE.findall(modules.strip(data.decode(errors="replace"))))
    if b"include!" in data:
        found = modules.items(data.decode(errors="replace"))
        includes = [name for kind, _, name, _ in found if kind == "include" and name]
    return {
        "bytes": len(data), "lines": lines, "path_attributes": overrides, "includes": includes,
    }


def scan_blobs(digests):
    found = {}
    with subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as reader:
        for digest in digests:
            reader.stdin.write(f"{digest}\n".encode())
            reader.stdin.flush()
            size = int(reader.stdout.readline().split()[2])
            data = reader.stdout.read(size)
            if len(data) != size or reader.stdout.read(1) != b"\n":
                raise ValueError(f"Incomplete Git blob {digest}")
            found[digest] = scan_blob(data)

    if reader.returncode:
        raise RuntimeError("git cat-file failed")
    return found


def module_names(path):
    """Yield the module path of a source and of each directory above it."""
    name = posixpath.splitext(path)[0]
    while name:
        yield name
        name = posixpath.dirname(name)


def numbered_siblings(paths):
    """Find modules that differ from a sibling only in a trailing number.

    `ops1` and `ops2` are pieces of one module, and so are `ops` and `ops_2`.
    `load_32` and `load_64` name the width of a register instead. Reviewed
    names pass, but still count as siblings of a number without a review.
    """
    modules_found = {name for path in paths for name in module_names(path)}
    numbers = {}
    for name in modules_found:
        number = SIBLING_NUMBER.search(name)
        if number:
            numbers.setdefault(name[:number.start()], {})[name] = int(number[1])

    found = set()
    for stem, siblings in numbers.items():
        several = len(siblings) > 1 or stem in modules_found
        unreviewed = {
            name: number for name, number in siblings.items() if not NUMBERED_NAMES.search(name)
        }
        if several and not REGISTER_WIDTHS.issuperset(unreviewed.values()):
            found.update(unreviewed)
    return found


def included_sources(tree, path, blob):
    """List the tracked files that a source includes, whatever their suffix."""
    here = posixpath.dirname(path)
    included = {posixpath.normpath(posixpath.join(here, name)) for name in blob["includes"]}
    return {name for name in included & tree.keys() if not name.startswith(GENERATED_TESTS)}


def classify(path, blob, numbered=frozenset()):
    """Apply the limits to one source.

    Integration suites and tool guests share fixtures through #[path] by design,
    so overrides count only in the engine.
    """
    engine = path.startswith(tuple(f"{root}/" for root in SOURCE_ROOTS))
    return {
        "bytes": blob["bytes"],
        "lines": blob["lines"],
        "path_attributes": blob["path_attributes"] if engine else 0,
        "fragment": bool(FRAGMENT.search(path)) or not numbered.isdisjoint(module_names(path)),
        "oversized": blob["lines"] >= LINE_LIMIT or blob["bytes"] >= BYTE_LIMIT,
    }


def measure(*revisions):
    """Measure the committed sources of each revision and the files they include.

    Neighbouring revisions share most blobs, which are read once.
    """
    trees = [listing(revision) for revision in revisions]
    sources = [set(filter(is_measured, tree)) for tree in trees]
    blobs = {}
    while True:
        wanted = {tree[path] for tree, paths in zip(trees, sources) for path in paths}
        if wanted <= blobs.keys():
            break
        blobs |= scan_blobs(sorted(wanted - blobs.keys()))
        for tree, paths in zip(trees, sources):
            for path in sorted(paths):
                paths |= included_sources(tree, path, blobs[tree[path]])

    measured = []
    for tree, paths in zip(trees, sources):
        numbered = numbered_siblings(paths)
        measured.append(
            {path: classify(path, blobs[tree[path]], numbered) for path in sorted(paths)}
        )
    return measured


def debt(sources):
    """Select the sources that break a limit."""
    return {
        path: stats
        for path, stats in sources.items()
        if stats["oversized"] or stats["path_attributes"] or stats["fragment"]
    }


def source_inventory(revision):
    [sources] = measure(revision)
    return {"files": len(sources), "debt": debt(sources)}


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
