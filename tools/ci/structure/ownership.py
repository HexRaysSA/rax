"""Compare what tests need and which CI jobs run them with a baseline checkout.

`inventory.py compare-tests` compares the tests inside compiled binaries. This
command reads manifests, sources and workflows, so it needs no build. It fails
when a root integration target is gone, or when a job that ran all tests of a
target or package library no longer does. Test names, `--skip` and `--ignored`
make a run partial. Changed requirements and skips are listed for review.

A target's host requirement is the crate-level `#![cfg(...)]` of its root file.
Gates on single modules and tests are not listed: `compare-tests` covers them on
the host that built its inventories. Workflow triggers are not compared.
"""

import argparse
import json
from pathlib import Path
import re
import runpy
import sys

from inventory import ROOT, output
import repository
from workflows import line_tests, steps


HOST_GATE = re.compile(r"^#!\[cfg\((.+)\)\]$", re.MULTILINE)
# Marks a job that runs only some tests of a target or library.
FILTERED = " (filtered)"


def job_commands(workflows, embedding):
    """Map each CI job to the selections of its test commands.

    A command selects what any value of its variables does, so a job that runs a
    target only for some hosts of its matrix counts as an owner.
    """
    found = {}
    for path, workflow in sorted(workflows.items()):
        for step in steps(workflow):
            commands = found.setdefault(f"{Path(path).stem}/{step.job}", [])
            for line in step.lines:
                commands += line_tests(step, line)
            if repository.runs_embedding([step]):
                commands += embedding
    return found


def is_partial(chosen):
    """Tell whether names, skips or `--ignored` leave out tests of a target."""
    return bool(chosen.names or chosen.skips or "--ignored" in chosen.options)


def run_libraries(libraries, chosen, defaults):
    """Name the package libraries that a command runs."""
    # A variable without `--lib` may name integration targets.
    other = chosen.targets or chosen.variables or chosen.options & repository.OTHER_TARGETS
    if chosen.options & repository.NOT_RUN or (other and "--lib" not in chosen.options):
        return set()
    return repository.selected_packages(chosen, libraries, defaults) & set(libraries)


def owners(root, libraries, commands, defaults):
    """Map each root integration target and package library to its CI jobs."""
    targets = {name: needs["features"] for name, needs in root["targets"].items()}
    found = {}
    for job, selections in commands.items():
        for chosen in selections:
            label = job + FILTERED if is_partial(chosen) else job
            run = repository.run_targets(targets, root["features"], [chosen], defaults)
            names = {f"--test {target}" for target in run & targets.keys()}
            names |= {f"{name} library" for name in run_libraries(libraries, chosen, defaults)}
            for name in names:
                found.setdefault(name, set()).add(label)
    return found


def skipped(commands):
    """Map each CI job to the test names that its commands skip."""
    found = {
        job: {name for chosen in selections for name in chosen.skips}
        for job, selections in commands.items()
    }
    return {job: names for job, names in found.items() if names}


def survey(checkout):
    """Read the requirements and CI jobs of the test targets in a checkout."""
    read = repository.reader(checkout)
    manifest = output(
        "cargo", "metadata", "--locked", "--no-deps", "--format-version", "1", checkout=checkout
    )
    metadata = json.loads(manifest)
    names = {package["id"]: package["name"] for package in metadata["packages"]}
    package = next(package for package in metadata["packages"] if package["name"] == "rax")
    targets = {
        target["name"]: {
            "features": sorted(target.get("required-features", [])),
            "host": HOST_GATE.findall(read(target["src_path"])),
        }
        for target in package["targets"]
        if target["kind"] == ["test"]
    }

    embedding = runpy.run_path(str(checkout / repository.EMBEDDING))["TARGETS"]
    commands = job_commands(
        {path.name: read(path) for path in (checkout / ".github/workflows").glob("*.y*ml")},
        repository.embedding_commands(embedding),
    )
    found = owners(
        {"features": package["features"], "targets": targets},
        names.values(),
        commands,
        [names[key] for key in metadata["workspace_default_members"]],
    )
    # Libraries that no job runs still have to appear in the comparison.
    return {
        "targets": targets,
        "owners": {f"{name} library": set() for name in names.values()} | found,
        "skips": skipped(commands),
    }


def previous_owners(before, name):
    """Name the baseline jobs. Engine crates took their tests from the root library."""
    origin = "rax library" if name.endswith(" library") else name
    return before["owners"].get(name, before["owners"].get(origin, set()))


def losses(before, after):
    removed = before["targets"].keys() - after["targets"].keys()
    for target in sorted(removed):
        yield f"{target}: test target no longer exists"

    names = before["owners"].keys() | after["owners"].keys()
    for name in sorted(names - {f"--test {target}" for target in removed}):
        current = after["owners"].get(name, set())
        for job in sorted(previous_owners(before, name) - current):
            if job + FILTERED in current:
                yield f"{name}: {job} runs only selected tests"
            elif not job.endswith(FILTERED):
                yield f"{name}: {job} no longer runs it"


def reviews(before, after):
    """Group changed requirements, and list changed skips and filtered runs that ended.

    A filter may have followed its tests to the crate that owns them now.
    """
    shared = sorted(before["targets"].keys() & after["targets"].keys())
    for metric, unset in (("features", "none"), ("host", "any")):
        changes = {}
        for target in shared:
            old, new = (
                ", ".join(checkout["targets"][target][metric]) or unset
                for checkout in (before, after)
            )
            if old != new:
                changes.setdefault((old, new), []).append(target)
        for (old, new), targets in sorted(changes.items()):
            yield f"{metric.capitalize()} {old} -> {new}: {', '.join(targets)}"

    for name, previous in sorted(before["owners"].items()):
        current = {job.removesuffix(FILTERED) for job in after["owners"].get(name, ())}
        for job in sorted(previous):
            if job.endswith(FILTERED) and job.removesuffix(FILTERED) not in current:
                yield f"{name}: {job.removesuffix(FILTERED)} no longer runs selected tests"

    for job in sorted(before["skips"].keys() | after["skips"].keys()):
        old, new = (checkout["skips"].get(job, set()) for checkout in (before, after))
        if new - old:
            yield f"{job}: now skips {', '.join(sorted(new - old))}"
        if old - new:
            yield f"{job}: no longer skips {', '.join(sorted(old - new))}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Checkout to compare with this one")
    args = parser.parse_args()

    before, after = survey(args.baseline.resolve()), survey(ROOT)
    for change in reviews(before, after):
        print(change)

    lost = list(losses(before, after))
    for error in lost:
        print(error, file=sys.stderr)
    print(f"Compared {len(before['targets'])} -> {len(after['targets'])} integration targets")
    return int(bool(lost))


if __name__ == "__main__":
    sys.exit(main())
