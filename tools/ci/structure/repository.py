"""Check repository layout, registered debt, documentation and CI selections.

Every check yields messages and changes nothing. Inputs are plain values so the
tests can supply invalid repositories without creating files.
"""

from itertools import chain
import os
import posixpath
import re
import shlex

from inventory import SOURCE_ROOTS


# Tracked entries at the repository root. Each one has a project-wide purpose.
ROOT_DIRECTORIES = {
    ".cargo",
    ".github",
    "LICENSES",
    "capi",
    "crates",
    "docs",
    "examples",
    "guests",
    "src",
    "tests",
    "tools",
    "vendor",
}
ROOT_FILES = {
    ".gitattributes",
    ".gitignore",
    "AGENTS.md",
    "CONTRIBUTING.md",
    "Cargo.lock",
    "Cargo.toml",
    "LICENSE",
    "Makefile",
    "README.md",
    "SECURITY.md",
    "THIRD_PARTY_NOTICES.md",
    "run.sh",
}

# Imported references, dated reports and evidence bundles keep their own links.
REFERENCE_DOCUMENTS = re.compile(
    r"^(?:vendor/|docs/(?:specifications|research|hardware)/"
    r"|docs/architecture/(?:arm|hexagon|riscv)/|docs/development/[^/]+/)"
    r"|-\d{4}-\d{2}(?:-\d{2})?[^/]*\.md$|/audit-\d{4}"
)
FENCE = re.compile(r"```.*?```", re.DOTALL)
LINK = re.compile(r"\]\(([^)\s]+)\)")
# Paths from the repository root. `src/` and `tests/` are ambiguous in a crate README.
CODE_PATH = re.compile(r"`((?:crates|tools)/[\w./-]+)`")
# A complete source path in a script, without a format field or wildcard.
SCRIPT_SOURCE = re.compile(r"(?<![\w./{}-])((?:crates|capi)/[\w./-]+\.(?:c|h|hpp|rs|toml))\b")
# Lists former paths beside their replacements.
MIGRATION_RECORD = "docs/development/repository-migration.md"
# Entries that left the repository root. A match starts at the root, so
# `guests/initrd/initrd.cpio.gz` and other current locations do not match.
FORMER_ROOT_PATH = re.compile(
    r"(?<![\w./-])(?:\.{1,2}/)*("
    r"(?:initrd_root|linux-(?:aarch64|armv6|x86_64)|microkernel)/[\w./-]*"
    r"|(?:assets/ida\.png|initrd\.cpio\.gz|rax\.entitlements|scripts/pgo-build\.sh)(?![\w-]))"
)
# Validation records tied to a commit describe the paths of that revision.
DATED_RECORDS = re.compile(r"^docs/architecture/user-mode/windows-crt-")
GENERATED_HEADER = re.compile(r"[Gg]enerated by (tools/[\w./-]+\.\w+)")
RUST_SOURCES = ("src/", "crates/", "capi/", "tests/", "examples/")
# This many files named `x_*.rs` beside `x/` belong in that directory.
PREFIX_LIMIT = 3

# A `paths` list in a workflow trigger, and its entries.
PATH_FILTER = re.compile(r"^ +paths(?:-ignore)?:\n((?: +- .*\n?| *(?:#.*)?\n)+)", re.MULTILINE)
PATH_PATTERN = re.compile(r"^ +- (['\"]?)([^'\"\s]+)\1", re.MULTILINE)

# Runs the process regressions in ci.yml from its own list of targets.
EMBEDDING = "tools/ci/process_embedding.py"
NAMED_TARGET = re.compile(r"--test[ =]([\w-]+)")
MATRIX_TARGET = re.compile(r"--test[ =]\$\{\{ *matrix\.(\w+) *\}\}")
COMPILE_ONLY = re.compile(r"\bcargo(?:\s+\+\S+)?\s+(?:build|check|clippy)\b|--no-run\b")
# Integration targets that CI does not run, with the reason.
MANUAL_TARGETS = {
    "arm926_boards": "Needs arm-none-eabi-gcc and qemu-system-arm, which no runner installs.",
    "pgo_build_script": "Reads tools/build/pgo-build.sh. Run it when that script changes.",
    "pgo_script_safe": "Reads tools/build/pgo-build.sh. Run it when that script changes.",
}
# Options that select other targets than all integration tests of the root package.
OTHER_TARGETS = {
    "--lib", "--bin", "--bins", "--test", "--example", "--examples", "--bench",
    "--benches", "--doc", "--manifest-path",
}


def root_errors(files):
    for path in sorted({path.partition("/")[0] + "/" * ("/" in path) for path in files}):
        allowed = ROOT_DIRECTORIES if path.endswith("/") else ROOT_FILES
        if path.rstrip("/") not in allowed:
            yield f"{path}: unexpected entry at the repository root"


def directories(files):
    """Name every directory above the given files, except the root."""
    found = set()
    for path in files:
        parent = posixpath.dirname(path)
        while parent and parent not in found:
            found.add(parent)
            parent = posixpath.dirname(parent)
    return found


def module_errors(files):
    """Require `mod.rs` for modules with children, and no simulated directories."""
    roots = tuple(f"{root}/" for root in SOURCE_ROOTS)
    sources = sorted(path for path in files if path.endswith(".rs") and path.startswith(roots))
    parents = directories(sources)
    prefixed = {}
    for path in sources:
        module = path.removesuffix(".rs")
        if module in parents:
            yield f"{path}: a module with children belongs in {module}/mod.rs"

        name = posixpath.basename(module)
        for separator in re.finditer("_", name):
            directory = module[:len(module) - len(name) + separator.start()]
            if directory in parents:
                prefixed.setdefault(directory, []).append(path)

    for directory, paths in sorted(prefixed.items()):
        if len(paths) >= PREFIX_LIMIT:
            yield f"{directory}/: {len(paths)} files beside it repeat its name, first {paths[0]}"


def register_errors(register, measured):
    """Compare the debt register with measurements from the same revision."""
    generated = {entry["path"] for entry in register.get("generated", ())}
    expected = {
        "oversized": {
            path: [stats["lines"], stats["bytes"]]
            for path, stats in measured.items()
            if stats["oversized"] and path not in generated
        },
        "path_overrides": {
            path: [stats["path_attributes"]]
            for path, stats in measured.items()
            if stats["path_attributes"]
        },
        "fragments": {path: [] for path, stats in measured.items() if stats["fragment"]},
    }
    for category, current in expected.items():
        recorded = {}
        for group in register.get(category, ()):
            if not group.get("owner") or not group.get("reason"):
                yield f"{category}: every entry needs an owner and a reason"
            for entry in group["files"]:
                path, *values = [entry] if isinstance(entry, str) else entry
                if path in recorded:
                    yield f"{path}: listed twice under {category}"
                recorded[path] = values

        for path in sorted(current.keys() | recorded.keys()):
            if path not in current:
                yield f"{path}: remove the stale {category} entry"
            elif path not in recorded:
                yield f"{path}: new {category} source {current[path]}"
            elif recorded[path] != current[path]:
                yield f"{path}: {category} records {recorded[path]}, found {current[path]}"


def generated_errors(register, headers, files):
    """`headers` maps each source to the generator named in its first lines."""
    recorded = {entry["path"]: entry["generator"] for entry in register.get("generated", ())}
    for path in sorted(recorded.keys() | headers.keys()):
        if path not in recorded:
            yield f"{path}: generated source has no registered generator"
        elif headers.get(path) != recorded[path]:
            yield f"{path}: header names {headers.get(path)} instead of {recorded[path]}"
        elif recorded[path] not in files:
            yield f"{path}: generator {recorded[path]} does not exist"


def generated_headers(read, files):
    headers = {}
    for path in files:
        if path.endswith(".rs") and path.startswith(("src/", "crates/", "capi/")):
            match = GENERATED_HEADER.search("\n".join(read(path).split("\n", 3)[:3]))
            if match:
                headers[path] = match[1]
    return headers


def reachability_errors(register, files, reached):
    """Require every Rust source to belong to a target or a registered group."""
    groups = register.get("unreachable", ())
    counts = dict.fromkeys((group["prefix"] for group in groups), 0)
    for path in sorted(files):
        if not path.endswith(".rs") or not path.startswith(RUST_SOURCES) or path in reached:
            continue
        prefix = next((prefix for prefix in counts if path.startswith(prefix)), None)
        if prefix is None:
            yield f"{path}: no Cargo target compiles this source"
        else:
            counts[prefix] += 1

    for group in groups:
        if counts[group["prefix"]] != group["files"]:
            found = counts[group["prefix"]]
            yield f"{group['prefix']}: records {group['files']} unreachable files, found {found}"


def link_errors(read, files):
    """Resolve local links and named paths in maintained Markdown.

    Commands in fenced blocks also use former root paths, so those are searched
    in the whole document.
    """
    known = set(files) | directories(files)
    for path in sorted(files):
        if not path.endswith(".md") or REFERENCE_DOCUMENTS.search(path):
            continue
        document = read(path)
        if path != MIGRATION_RECORD and not DATED_RECORDS.search(path):
            for named in sorted(set(FORMER_ROOT_PATH.findall(document))):
                # A README may name an entry relative to its own directory.
                relative = posixpath.join(posixpath.dirname(path), named.rstrip("./"))
                if relative not in known:
                    yield f"{path}: obsolete path {named}"

        prose = FENCE.sub("", document)
        for named in sorted(set(CODE_PATH.findall(prose))):
            if named.rstrip("/") not in known and path != MIGRATION_RECORD:
                yield f"{path}: obsolete path {named}"
        for link in LINK.findall(prose):
            if link.startswith("#") or re.match(r"[a-z]+:", link):
                continue
            target = link.partition("#")[0]
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
            if resolved not in known and resolved != ".":
                yield f"{path}: broken link to {link}"


def script_errors(read, files):
    """Require engine sources named by a developer tool to exist.

    Oracles hash the sources they exercise. Tests of the tools name invented files.
    """
    known = set(files)
    for path in sorted(files):
        name = posixpath.basename(path)
        if not path.startswith("tools/") or not path.endswith((".py", ".rb", ".sh")):
            continue
        if name.startswith("test_"):
            continue
        for named in sorted(set(SCRIPT_SOURCE.findall(read(path)))):
            if named not in known:
                yield f"{path}: missing source {named}"


def path_filter_errors(workflows, files):
    """Require every path filter to match a tracked file and follow the engine."""
    for path, workflow in sorted(workflows.items()):
        filters = [
            [pattern for _, pattern in PATH_PATTERN.findall(block)]
            for block in PATH_FILTER.findall(workflow)
        ]
        for pattern in sorted({pattern for patterns in filters for pattern in patterns}):
            matches = path_pattern(pattern.removeprefix("!")).fullmatch
            if not any(map(matches, files)):
                yield f"{path}: path filter `{pattern}` matches no tracked file"

        if any("src/**" in patterns and "crates/**" not in patterns for patterns in filters):
            yield f"{path}: a path filter on `src/**` must also name `crates/**`"


def path_pattern(pattern):
    """Translate the `*` and `**` wildcards of a workflow path filter."""
    wildcards = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*"}
    parts = re.split(r"(\*\*/|\*\*|\*)", pattern)
    return re.compile("".join(wildcards.get(part, re.escape(part)) for part in parts))


def shell_lines(workflow):
    """Join continued shell lines and drop comments and step titles."""
    joined = re.sub(r"[\\`]\n\s*", " ", workflow)
    return [line for line in joined.splitlines() if not re.match(r"\s*(?:#|(?:- )?name:)", line)]


def test_commands(workflow):
    """Split each `cargo test` invocation, with or without a toolchain.

    A shell array such as `asan=(cargo test ...)` holds only part of a command.
    """
    for line in shell_lines(workflow):
        match = re.search(r"(?<!=\()\bcargo(?:\s+\+\S+)?\s+test\s+(-.*)", line)
        if match and "matrix." not in line:
            command = re.split(r"\s*;|\s(?:\||\d?>|&&)", match[1])[0]
            try:
                yield shlex.split(command)
            except ValueError:
                yield command.split()


def embedding_commands(targets):
    """Repeat the package that process_embedding.py adds to its targets."""
    return [list(target) if "-p" in target else ["-p", "rax", *target] for target in targets]


def library_filter(arguments):
    """Return packages, exclusions and filters unless other targets are named."""
    valued = {
        "-p", "--package", "--features", "--test", "--target", "--exclude",
        "--manifest-path", "--profile", "--message-format", "-Z",
    }
    packages, excluded, filters = [], [], []
    remaining = iter(arguments)
    for argument in remaining:
        if argument == "--":
            break
        if argument in {"--test", "--doc", "--no-run"}:
            return [], [], []
        if argument in valued:
            value = next(remaining, "")
            if argument in {"-p", "--package"}:
                packages.append(value)
            elif argument == "--exclude":
                excluded.append(value)
            elif argument == "--manifest-path" and value == "capi/Cargo.toml":
                packages.append("rax-capi")
        elif not argument.startswith("-"):
            filters.append(argument)

    # The test harness takes further filters after the separator.
    for argument in remaining:
        if argument in {"--skip", "--test-threads", "--format", "--color", "--logfile", "-Z"}:
            next(remaining, "")
        elif not argument.startswith("-"):
            filters.append(argument)
    return packages, excluded, filters


def filter_errors(commands, tests, defaults):
    """Require literal library filters to select at least one declared test.

    `commands` maps each workflow or script to its `cargo test` arguments.
    """
    for path, invocations in sorted(commands.items()):
        for arguments in invocations:
            packages, excluded, filters = library_filter(arguments)
            selected = set(packages or defaults) - set(excluded)
            names = [name for package in selected for name in tests.get(package, ())]
            for name in filters:
                # The step that defines a shell variable also counts its tests.
                if "$" in name:
                    continue
                if not any(name in candidate for candidate in names):
                    where = ", ".join(sorted(packages)) or "the default members"
                    yield f"{path}: `{name}` selects no library test in {where}"


def named_targets(workflow):
    """Collect `--test` names from commands, variables and matrix values."""
    found = set()
    for line in shell_lines(workflow):
        if COMPILE_ONLY.search(line):
            continue
        found.update(NAMED_TARGET.findall(line))
        for key in MATRIX_TARGET.findall(line):
            for values in re.findall(rf"^ +{key}: *\[(.*)\]", workflow, re.MULTILINE):
                found.update(value.strip(" '\"") for value in values.split(","))
    return found


def enabled_features(features, arguments):
    """Resolve the features of the root package that a command turns on."""
    pending = [] if "--no-default-features" in arguments else ["default"]
    for option, value in zip(arguments, arguments[1:]):
        if option == "--features":
            pending.extend(value.split(","))

    enabled = set()
    while pending:
        feature = pending.pop()
        if feature not in enabled:
            enabled.add(feature)
            pending.extend(features.get(feature, ()))
    return enabled


def run_targets(targets, features, workflows, commands, defaults):
    """Name the root integration targets that CI runs.

    `targets` maps each name to its required features. A command that selects no
    particular target or test runs every target whose features it enables.
    """
    found = set()
    for workflow in workflows.values():
        found |= named_targets(workflow)

    for arguments in chain.from_iterable(commands.values()):
        if "--no-run" in arguments:
            continue
        found.update(NAMED_TARGET.findall(" ".join(arguments)))
        packages, excluded, filters = library_filter(arguments)
        root = "rax" in set(packages or defaults) - set(excluded)
        if root and not filters and not OTHER_TARGETS.intersection(arguments):
            enabled = enabled_features(features, arguments)
            found.update(name for name, required in targets.items() if enabled.issuperset(required))
    return found


def target_errors(targets, run, manual):
    """Require each integration target to run in CI or to have a recorded reason."""
    for name in sorted(targets.keys() - run - manual.keys()):
        yield f"{name}: no workflow or CI script runs this test target"
    for name in sorted(manual.keys() & run):
        yield f"{name}: CI runs this target, remove it from MANUAL_TARGETS"
    for name in sorted(manual.keys() - targets.keys()):
        yield f"{name}: MANUAL_TARGETS names an unknown test target"


def packaging_errors(packages, manifests):
    """Check notices and private publication for every engine manifest."""
    for package in packages:
        name = package["name"]
        for field in ("license", "repository", "description"):
            if not package.get(field):
                yield f"{name}: manifest has no {field}"
        if name in {"rax", "rax-capi"}:
            required = {"/LICENSE", "/THIRD_PARTY_NOTICES.md", "/README.md"}
        else:
            required = set()
            if package.get("publish") != []:
                yield f"{name}: engine crates are private workspace members"
        included = set(manifests[name].get("include", ()))
        for pattern in sorted((required | {"/src/**/*.rs", "/Cargo.toml"}) - included):
            yield f"{name}: package omits {pattern}"


def reader(root):
    def read(path):
        with open(os.path.join(root, path), encoding="utf-8", errors="replace") as source:
            return source.read()

    return read
