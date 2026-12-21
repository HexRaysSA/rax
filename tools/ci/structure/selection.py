"""Check the execution engines linked by isolated builds of the public library."""

from inventory import output


GUESTS = {"arm", "ebpf", "hexagon", "riscv", "x86_64"}
PERSONALITIES = {
    "darwin": {"arm", "x86_64"},
    "linux": {"arm", "riscv", "x86_64"},
    "windows": {"arm", "x86_64"},
}


def check(features, guests, personalities=()):
    command = [
        "cargo", "tree", "--locked", "-p", "rax",
        "--edges", "normal", "--prefix", "none", "--no-default-features",
    ]
    if features:
        command.extend(["--features", features])

    packages = {line.split()[0] for line in output(*command).splitlines() if line}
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


def main():
    check("", set())
    check("smir-jit,trace,debug,profiling", set())
    for guest in sorted(GUESTS):
        check(f"guest-{guest}", {guest})

    for name, guests in PERSONALITIES.items():
        check(f"user-{name}", guests, [name])

    check("guest-ebpf,user-darwin", {"ebpf", "arm", "x86_64"}, ["darwin"])
    check("all-guests", GUESTS)
    check("all-personalities", {"arm", "riscv", "x86_64"}, PERSONALITIES)
    check("all-guests,all-personalities", GUESTS, PERSONALITIES)


if __name__ == "__main__":
    main()
