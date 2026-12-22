"""Check repository layout, registered debt, documentation and CI test filters.

Every check yields messages and changes nothing. Inputs are plain values so the
tests can supply invalid repositories without creating files.
"""

import os
import posixpath
import re
import shlex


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
# Lists former paths beside their replacements.
MIGRATION_RECORD = "docs/development/repository-migration.md"
GENERATED_HEADER = re.compile(r"[Gg]enerated by (tools/[\w./-]+\.\w+)")
RUST_SOURCES = ("src/", "crates/", "capi/", "tests/", "examples/")


def root_errors(files):
    for path in sorted({path.partition("/")[0] + "/" * ("/" in path) for path in files}):
        allowed = ROOT_DIRECTORIES if path.endswith("/") else ROOT_FILES
        if path.rstrip("/") not in allowed:
            yield f"{path}: unexpected entry at the repository root"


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
    """Resolve local links and named engine or tool paths in maintained Markdown."""
    known = set(files)
    for path in files:
        parent = posixpath.dirname(path)
        while parent and parent not in known:
            known.add(parent)
            parent = posixpath.dirname(parent)

    for path in sorted(files):
        if not path.endswith(".md") or REFERENCE_DOCUMENTS.search(path):
            continue
        prose = FENCE.sub("", read(path))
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


def test_commands(workflow):
    """Join continued shell lines, then split each `cargo test` invocation."""
    joined = re.sub(r"[\\`]\n\s*", " ", workflow)
    for line in joined.splitlines():
        match = re.search(r"\bcargo test\s+(-.*)", line)
        if match and "matrix." not in line:
            command = re.split(r"\s(?:\||2>&1|&&|;)", match[1])[0]
            try:
                yield shlex.split(command)
            except ValueError:
                yield command.split()


def library_filter(arguments):
    """Return packages, exclusions and filters unless other targets are named."""
    valued = {
        "-p", "--package", "--features", "--test", "--target", "--exclude",
        "--manifest-path", "--profile", "--message-format",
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
    return packages, excluded, filters


def filter_errors(workflows, tests, defaults):
    """Require literal library filters to select at least one declared test."""
    for path, workflow in sorted(workflows.items()):
        for arguments in test_commands(workflow):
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
