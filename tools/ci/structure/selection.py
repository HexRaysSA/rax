"""Check the execution engines linked by isolated builds of the public library."""

from inventory import output


GUESTS = {"arm", "ebpf", "hexagon", "riscv", "x86_64"}
PERSONALITIES = {
    "darwin": {"arm", "x86_64"},
    "linux": {"arm", "riscv", "x86_64"},
    "windows": {"arm", "x86_64"},
}


def dependencies(package, features):
    command = [
        "cargo", "tree", "--locked", "-p", package,
        "--edges", "normal", "--prefix", "none", "--no-default-features",
    ]
    if features:
        command.extend(["--features", features])

    return {line.split()[0] for line in output(*command).splitlines() if line}


def decoders(package, features):
    """Return the guests whose model crates compile their instruction decoder."""
    command = [
        "cargo", "tree", "--locked", "-p", package, "--edges", "normal",
        "--prefix", "none", "--format", "{p}|{f}", "--no-default-features",
    ]
    if features:
        command.extend(["--features", features])

    selected = set()
    for line in output(*command).splitlines():
        crate, _, enabled = line.removesuffix(" (*)").partition("|")
        if crate.startswith("rax-model-") and "decoder" in enabled.split(","):
            selected.add(crate.split()[0].removeprefix("rax-model-"))
    return selected


def check_decoders(package, features, guests):
    # The x86-64 decoder lives in its CPU crate, so its model has no selector.
    expected = set(guests) - {"x86_64"}
    selected = decoders(package, features)
    if selected != expected:
        raise SystemExit(
            f"{package} {features or 'minimal'}: expected decoders "
            f"{sorted(expected)}, found {sorted(selected)}"
        )


def check(features, guests, personalities=()):
    packages = dependencies("rax", features)
    selected = {
        name for name in packages
        if name.startswith(("rax-isa-", "rax-user-"))
        and name not in {"rax-user-core", "rax-user-cpu"}
    }
    expected = {f"rax-isa-{guest}" for guest in guests}
    expected.update(f"rax-user-{name}" for name in personalities)

    if selected != expected:
        raise SystemExit(
            f"{features or 'minimal'}: missing {sorted(expected - selected)}, "
            f"unexpected {sorted(selected - expected)}"
        )
    check_decoders("rax", features, guests)


def check_sdk(features, personalities):
    packages = dependencies("rax-capi", features)
    selected = {name for name in PERSONALITIES if f"rax-user-{name}" in packages}
    if selected != set(personalities):
        raise SystemExit(
            f"SDK {features or 'minimal'}: expected {sorted(personalities)}, "
            f"found {sorted(selected)}"
        )


def main():
    for package in ("rax-smir", "rax-oracle"):
        check_decoders(package, "", set())
        for guest in sorted(GUESTS):
            check_decoders(package, f"guest-{guest}", {guest})

    check_sdk("", [])
    check_sdk("all-personalities", PERSONALITIES)
    check("", set())
    check("smir-jit,trace,debug,profiling", set())
    for guest in sorted(GUESTS):
        check(f"guest-{guest}", {guest})

    for name, guests in PERSONALITIES.items():
        check(f"user-{name}", guests, [name])
        check_sdk(f"user-{name}", [name])

    check("guest-ebpf,user-darwin", {"ebpf", "arm", "x86_64"}, ["darwin"])
    check("all-guests", GUESTS)
    check("all-personalities", {"arm", "riscv", "x86_64"}, PERSONALITIES)
    check("all-guests,all-personalities", GUESTS, PERSONALITIES)


if __name__ == "__main__":
    main()
