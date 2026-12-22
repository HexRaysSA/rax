"""Check repository layout, registered debt, documentation and CI selections.

Every check yields messages and changes nothing. Inputs are plain values so the
tests can supply invalid repositories without creating files.
"""

import hashlib
import os
import posixpath
import re

from inventory import GENERATED_TESTS, SOURCE_ROOTS, is_measured
from workflows import line_tests, selection, simple_commands, steps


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

# Imported references and dated reports keep their own links.
REFERENCE_DOCUMENTS = re.compile(
    r"^(?:vendor/|docs/(?:specifications|research|hardware)/)"
    r"|-\d{4}-\d{2}(?:-\d{2})?[^/]*\.md$|/audit-\d{4}"
)
# Pages beside the guides whose paths belong to another source tree, with the reason.
REFERENCE_PAGES = {
    "docs/development/capi-releases/references/github-workflow-syntax.md":
        "Copy of the GitHub manual.",
    "docs/development/emulation/qemu-x86-emulation-reference.md":
        "Names QEMU sources.",
    "docs/development/kvm-native-private-state/fixed-bank-wire/README.md":
        "Names a source of the older revision whose digest it records.",
    "docs/development/kvm-public-state/counterexamples/README.md":
        "Names a directory of the older revision that it rebuilds.",
    "docs/development/licensing/cargo-package-list.md":
        "Names Cargo sources.",
    "docs/development/macos-capi-linkedit/cargo-profiles.md":
        "Copy of the Cargo manual.",
}
FENCE = re.compile(r"```.*?```", re.DOTALL)
LINK = re.compile(r"\]\(([^)\s]+)\)")
# Paths from the repository root, which may list alternatives as `{a,b}`.
CODE_PATH = re.compile(
    r"`((?:crates|src|tests|tools)/(?:[\w./-]|\{(?:[^{}`]|\{[^{}`]*\})*\})+)`"
)
ALTERNATIVES = re.compile(r"\{([^{}]*,[^{}]*)\}")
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
# Validation records tied to a commit describe the root paths of that revision.
DATED_RECORDS = re.compile(r"^docs/architecture/user-mode/windows-crt-")
# Names a script directly or as the command `python3 tools/...`.
GENERATED_HEADER = re.compile(r"[Gg]enerated by (?:`python3 )?(tools/[\w./-]+\.\w+)")
LEADING_COMMENT = re.compile(r"(?:[ \t]*//.*\n|[ \t]*\n)*")
RUST_SOURCES = ("src/", "crates/", "capi/", "tests/", "examples/")
# This many files named `x_*.rs` beside `x/` belong in that directory.
PREFIX_LIMIT = 3
# This many belong in a directory `x/` that does not exist yet. The largest
# group has 17 files: `apx_*.rs` in the EVEX decoder, one per instruction family.
GROUP_LIMIT = 18

# A `paths` list in a workflow trigger, and its entries.
PATH_FILTER = re.compile(r"^ +paths(?:-ignore)?:\n((?: +- .*\n?| *(?:#.*)?\n)+)", re.MULTILINE)
PATH_PATTERN = re.compile(r"^ +- (['\"]?)([^'\"\s]+)\1", re.MULTILINE)

# Runs the process regressions in ci.yml from its own list of targets.
EMBEDDING = "tools/ci/process_embedding.py"
# Patterns that match only the output of at least one test: a nonzero summary
# such as `test result: ok. [1-9][0-9]* passed`, or the line of a named test.
PASSED = r"\^?test result: ok\\?\. (?:[1-9]\d*|\[1-9\]\[0-9\]\*) passed(?:;[\w ;]*)?"
NAMED = r"\^?test \S+ \.\.\. ok\$?"
EMPTY_RUN = re.compile(r"\s*if grep -q (['\"])\^running 0 tests\1 \S+; then exit [1-9]; fi\s*")
FAILURE = r"[^{]*\{\s*(?:exit [1-9]|throw )"
SELECTED = rf"Select-String\b[^\n]*'{PASSED}'"
DIRECT_COUNT = re.compile(rf"!\({SELECTED}[^\n]*\){FAILURE}")
RECORDED_COUNT = re.compile(rf"\.?(\w+) = {SELECTED}")
# Integration targets that CI does not run, with the reason.
MANUAL_TARGETS = {
    "arm926_boards": "Needs arm-none-eabi-gcc and qemu-system-arm, which no runner installs.",
    "pgo_build_script": "Reads tools/build/pgo-build.sh. Run it when that script changes.",
    "pgo_script_safe": "Reads tools/build/pgo-build.sh. Run it when that script changes.",
}
# Options that build or list the selected tests without running them.
NOT_RUN = {"--list", "--no-run"}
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


def module_errors(files, test_roots=()):
    """Require `mod.rs` for modules with children, and no simulated directories.

    `test_roots` lists the root sources of the integration tests. The manifest
    names them by path, so they may sit beside the directory of their modules.

    An existing directory `x/` shows where files named `x_*.rs` belong, so
    `PREFIX_LIMIT` is low. Without one, siblings may share the first word of an
    instruction family, and only a group of `GROUP_LIMIT` files is reported.
    Test suites may group files by prefix, because their targets need flat names.
    """
    engine = tuple(f"{root}/" for root in SOURCE_ROOTS)
    sources = sorted(
        path for path in files if path.endswith(".rs") and path.startswith((*engine, "tests/"))
    )
    parents = directories(sources)
    prefixed = {}
    grouped = {}
    for path in sources:
        module = path.removesuffix(".rs")
        if module in parents and path not in test_roots:
            yield f"{path}: a module with children belongs in {module}/mod.rs"
        if not path.startswith(engine):
            continue

        name = posixpath.basename(module)
        for separator in re.finditer("_", name):
            directory = module[:len(module) - len(name) + separator.start()]
            groups = prefixed if directory in parents else grouped
            groups.setdefault(directory, []).append(path)

    for directory, paths in sorted(prefixed.items()):
        if len(paths) >= PREFIX_LIMIT:
            yield f"{directory}/: {len(paths)} files beside it repeat its name, first {paths[0]}"

    # `cpu_jit_*.rs` also match `cpu_*.rs`. Report them under the longer prefix.
    reported = set()
    for directory in sorted(grouped, key=lambda name: (-len(name), name)):
        paths = [path for path in grouped[directory] if path not in reported]
        if len(paths) >= GROUP_LIMIT:
            reported.update(paths)
            yield (
                f"{directory}_*.rs: {len(paths)} files belong in {directory}/, "
                f"first {paths[0]}"
            )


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
    """`headers` maps each source to the generator named in its leading comment."""
    recorded = {entry["path"]: entry["generator"] for entry in register.get("generated", ())}
    for path in sorted(recorded.keys() | headers.keys()):
        if path not in recorded:
            yield f"{path}: generated source has no registered generator"
        elif headers.get(path) != recorded[path]:
            yield f"{path}: header names {headers.get(path)} instead of {recorded[path]}"
        elif recorded[path] not in files:
            yield f"{path}: generator {recorded[path]} does not exist"


def generated_headers(read, files):
    """Find the generator that the leading comment of a source names."""
    headers = {}
    for path in files:
        if is_measured(path):
            match = GENERATED_HEADER.search(LEADING_COMMENT.match(read(path))[0])
            if match:
                headers[path] = match[1]
    return headers


def manifest_errors(manifest, files):
    """Require a provenance entry for every generated corpus file, and no stale entry.

    The size and name limits skip these files. An output may be a directory.
    """
    path = f"{GENERATED_TESTS}manifest.toml"
    described = {path, f"{GENERATED_TESTS}README.md"}
    corpora = {name for name in files if name.startswith(GENERATED_TESTS)} - described
    listed = set()
    for corpus in manifest["corpora"].values():
        for output in alternatives(corpus.get("output") or corpus["outputs"]):
            matches = {name for name in corpora if f"{name}/".startswith(f"{output.rstrip('/')}/")}
            if not matches:
                yield f"{path}: {output} matches no file"
            listed |= matches
    for name in sorted(corpora - listed):
        yield f"{name}: {path} has no entry for it"


def include_errors(register, items):
    """Reject handwritten sources that an engine source includes instead of declaring.

    `items` maps each source to the declarations that `modules.items` found.
    """
    generated = {entry["path"] for entry in register.get("generated", ())}
    engine = tuple(f"{root}/" for root in SOURCE_ROOTS)
    for path, declarations in sorted(items.items()):
        for kind, _, name, _ in declarations:
            if kind != "include" or not path.startswith(engine):
                continue
            included = posixpath.normpath(posixpath.join(posixpath.dirname(path), name))
            if not name:
                yield f"{path}: include! names no literal file"
            elif included not in generated and not included.startswith(GENERATED_TESTS):
                yield (
                    f"{path}: make {included} a module, "
                    "only registered generated sources may be included"
                )


def path_digest(paths):
    """Identify a list of paths, so the register need not repeat each one."""
    return hashlib.sha256("\n".join(sorted(paths)).encode()).hexdigest()[:16]


def reachability_errors(register, files, reached):
    """Require every Rust source to belong to a target or a registered group."""
    groups = register.get("unreachable", ())
    found = {group["prefix"]: [] for group in groups}
    for path in sorted(files):
        if not path.endswith(".rs") or not path.startswith(RUST_SOURCES) or path in reached:
            continue
        prefix = next((prefix for prefix in found if path.startswith(prefix)), None)
        if prefix is None:
            yield f"{path}: no Cargo target compiles this source"
        else:
            found[prefix].append(path)

    for group in groups:
        if not group.get("owner") or not group.get("reason"):
            yield "unreachable: every entry needs an owner and a reason"
        paths = found[group["prefix"]]
        digest = path_digest(paths)
        if (group["files"], group.get("digest")) != (len(paths), digest):
            yield (
                f"{group['prefix']}: the unreachable sources changed, "
                f'they are files = {len(paths)}, digest = "{digest}"'
            )


def alternatives(path):
    """Expand the `{a,b}` lists of a path, the innermost one first."""
    choice = ALTERNATIVES.search(path)
    if not choice:
        return [path]
    before, after = path[:choice.start()], path[choice.end():]
    return [
        expanded
        for part in choice[1].split(",")
        for expanded in alternatives(f"{before}{part.strip()}{after}")
    ]


def named_paths(document, prose, known):
    """List the repository paths that the code spans of a document name.

    Below a directory with its own `src/` or `tests/`, such a path is ambiguous,
    and in a dated record it belongs to the commit of that record.
    `crates/{name}/` holds a placeholder instead of a list.
    """
    skipped = {
        top
        for top in ("src", "tests")
        if DATED_RECORDS.search(document)
        or any(f"{parent}/{top}" in known for parent in directories([document]))
    }
    for named in {path for span in CODE_PATH.findall(prose) for path in alternatives(span)}:
        if "{" not in named and named.partition("/")[0] not in skipped:
            yield named


def link_errors(read, files, pages=()):
    """Resolve local links and named paths in maintained Markdown.

    `pages` lists single documents that name another source tree. Each of them
    has to need its exemption.
    """
    known = set(files) | directories(files)
    for path in sorted(files):
        if path.endswith(".md") and path not in pages and not REFERENCE_DOCUMENTS.search(path):
            yield from document_errors(path, read(path), known)

    for path in sorted(pages):
        if path not in known or not any(document_errors(path, read(path), known)):
            yield f"{path}: remove the stale REFERENCE_PAGES entry"


def document_errors(path, document, known):
    """Check one document.

    Commands in fenced blocks also use former root paths, so those are searched
    in the whole text.
    """
    if path != MIGRATION_RECORD and not DATED_RECORDS.search(path):
        for named in sorted(set(FORMER_ROOT_PATH.findall(document))):
            # A README may name an entry relative to its own directory.
            relative = posixpath.join(posixpath.dirname(path), named.rstrip("./"))
            if relative not in known:
                yield f"{path}: obsolete path {named}"

    prose = FENCE.sub("", document)
    for named in sorted(named_paths(path, prose, known)):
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


def runs_embedding(steps):
    """Tell whether a step runs process_embedding.py, not only names it in a filter."""
    return any(
        any(word.endswith(EMBEDDING) for word in command) and "python" in command[0]
        for step in steps
        for line in step.lines
        for command in simple_commands(line)
    )


def embedding_commands(targets):
    """Repeat the package that process_embedding.py adds to its targets."""
    return [
        selection(target if "-p" in target else ["-p", "rax", *target]) for target in targets
    ]


def selected_packages(chosen, members, defaults):
    every = members if chosen.options & {"--all", "--workspace"} else defaults
    return set(chosen.packages or every) - set(chosen.excluded)


def filter_errors(commands, libraries, integration, defaults):
    """Require known test names to select a test declared by the chosen targets.

    `commands` maps each workflow or script to its test selections. The scan
    covers no standalone package below `tools/` or `guests/`.
    """
    unlisted = {"--bin", "--bins", "--example", "--examples", "--bench", "--benches", "--doc"}
    for path, selections in sorted(commands.items()):
        for chosen in selections:
            packages = selected_packages(chosen, libraries, defaults)
            unknown = any("$" in name for name in (*chosen.targets, *packages))
            standalone = any(name.startswith(("tools/", "guests/")) for name in packages)
            if unknown or standalone or chosen.options & (unlisted | NOT_RUN):
                continue

            every = not chosen.targets and "--lib" not in chosen.options
            tests = set()
            if every or "--lib" in chosen.options:
                tests.update(*(libraries.get(package, ()) for package in packages))
            for (package, target), names in integration.items():
                if package in packages and (every or target in chosen.targets):
                    tests |= names

            places = [", ".join(sorted(chosen.packages)) or "the default members"]
            if chosen.targets:
                places = [f"--test {target}" for target in chosen.targets]
            exact = "--exact" in chosen.options
            for name in chosen.names:
                if "$" in name or name in tests:
                    continue
                if exact or not any(name in candidate for candidate in tests):
                    yield f"{path}: `{name}` selects no test in {', '.join(places)}"


def is_count(line):
    """Tell whether a shell line fails unless its log shows at least one test."""
    if EMPTY_RUN.fullmatch(line):
        return True
    commands = simple_commands(line)
    if len(commands) != 1 or re.search(r"[|&;]\s*$", line) or commands[0][0] != "grep":
        return False
    options = [word for word in commands[0][1:] if word.startswith("-")]
    pattern, *logs = [word for word in commands[0][1:] if word not in options] or [""]
    accepted = all(re.fullmatch(r"-[EFqx]+", option) for option in options)
    return bool(logs) and accepted and bool(re.fullmatch(rf"{PASSED}|{NAMED}", pattern))


def counts_tests(lines):
    """Look for a count in Bash or PowerShell lines that follow a test command.

    PowerShell steps test `Select-String` in a condition that exits, either
    directly or through a property that holds its result.
    """
    if any(map(is_count, lines)):
        return True
    script = "\n".join(lines)
    recorded = RECORDED_COUNT.finditer(script)
    return bool(DIRECT_COUNT.search(script)) or any(
        re.search(rf"!\$[\w.]*\.{found[1]}\b{FAILURE}", script[found.end():])
        for found in recorded
    )


def count_errors(workflows):
    """Require a count after each command that takes test names from a variable."""
    for path, workflow in sorted(workflows.items()):
        for step in steps(workflow):
            commands = [
                (index, chosen)
                for index, line in enumerate(step.lines)
                for chosen in line_tests(step, line)
            ]
            starts = [index for index, _ in commands] + [len(step.lines)]
            for (index, chosen), end in zip(commands, starts[1:], strict=True):
                if chosen.options & NOT_RUN or counts_tests(step.lines[index + 1:end]):
                    continue
                for name in chosen.indirect:
                    yield f"{path}: count the tests that `{name}` selects"


def enabled_features(features, chosen):
    """Resolve the features of the root package that a command turns on."""
    pending = [] if "--no-default-features" in chosen.options else ["default"]
    for value in chosen.features:
        pending.extend(re.split(r"[ ,]+", value))

    enabled = set()
    while pending:
        feature = pending.pop()
        if feature not in enabled:
            enabled.add(feature)
            pending.extend(features.get(feature, ()))
    return enabled


def run_targets(targets, features, commands, defaults):
    """Name the root integration targets that some test commands run.

    `targets` maps each name to its required features. A command that selects no
    particular target or test runs every target whose features it enables.
    """
    found = set()
    for chosen in commands:
        root = "rax" in selected_packages(chosen, defaults, defaults)
        if not root or chosen.options & NOT_RUN:
            continue
        found.update(target for target in chosen.targets if "$" not in target)
        if not (chosen.names or chosen.variables or chosen.options & OTHER_TARGETS):
            enabled = enabled_features(features, chosen)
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
