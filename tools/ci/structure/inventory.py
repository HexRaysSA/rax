"""Print reproducible migration inventories without modifying source files."""

import argparse
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[3]
BASELINE = "2fb910cee326b180f34e2a981c46cd85bb6a9bd9"
LINE_LIMIT = 2_000
BYTE_LIMIT = 150_000
FRAGMENT = re.compile(r"(?:^|[/_])(?:misc|part_?\d+)(?:[._/]|$)")


def output(*command):
    return subprocess.check_output(command, cwd=ROOT, text=True)


def source_inventory(revision):
    """Measure committed blobs, including files moved out of the root crate."""
    listing = output("git", "ls-tree", "-r", revision, "--", "src", "crates", "capi/src")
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


def tests(features):
    command = [
        "cargo", "test", "--locked", "--no-run", "--message-format=json",
    ]
    if features is not None:
        command.extend(["--no-default-features", "--features", features])

    inventory = {}
    for line in output(*command).splitlines():
        artifact = json.loads(line)
        if artifact["reason"] != "compiler-artifact" or not artifact["profile"]["test"]:
            continue
        executable = artifact.get("executable")
        if not executable:
            continue

        target = artifact["target"]
        package = Path(artifact["manifest_path"]).parent.relative_to(ROOT)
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
    commands.add_parser("tests").add_argument("--features")
    args = parser.parse_args()

    if args.inventory == "cli":
        result = cli(args.directory)
    elif args.inventory == "sources":
        result = source_inventory(args.revision)
    elif args.inventory == "interfaces":
        result = interfaces(args.revision)
    elif args.inventory == "tests":
        result = tests(args.features)
    else:
        result = targets()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
