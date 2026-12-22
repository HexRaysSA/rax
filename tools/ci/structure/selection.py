"""Check which guests and personalities isolated builds link."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import os

from inventory import output


GUESTS = {"arm", "ebpf", "hexagon", "riscv", "x86_64"}
PERSONALITIES = {
    "darwin": {"arm", "x86_64"},
    "linux": {"arm", "riscv", "x86_64"},
    "windows": {"arm", "x86_64"},
}
# Shared process services, present without any personality.
USER_SERVICES = {"rax-user-core", "rax-user-cpu"}
# Virtual machines have no eBPF board or backend.
MACHINE_GUESTS = GUESTS - {"ebpf"}


def closure(package, features):
    """Return each normal dependency of an isolated build with its features."""
    command = [
        "cargo", "tree", "--locked", "-p", package, "--edges", "normal",
        "--prefix", "none", "--format", "{p}|{f}", "--no-default-features",
    ]
    if features:
        command.extend(["--features", ",".join(features)])

    packages = {}
    for line in output(*command).splitlines():
        crate, _, enabled = line.removesuffix(" (*)").partition("|")
        if crate:
            packages.setdefault(crate.split()[0], set()).update(filter(None, enabled.split(",")))
    return packages


def problems(packages, guests, personalities, engines=True):
    """Describe how a dependency closure differs from the requested selection."""
    found = []

    def compare(kind, expected, selected):
        if expected != selected:
            found.append(
                f"{kind}: missing {sorted(expected - selected)}, "
                f"unexpected {sorted(selected - expected)}"
            )

    # The x86-64 decoder lives in its CPU crate, so its model has no selector.
    compare(
        "decoders",
        set(guests) - {"x86_64"},
        {
            name.removeprefix("rax-model-")
            for name, enabled in packages.items()
            if name.startswith("rax-model-") and "decoder" in enabled
        },
    )
    if engines:
        compare(
            "CPUs",
            set(guests),
            {name.removeprefix("rax-isa-") for name in packages if name.startswith("rax-isa-")},
        )
    compare(
        "personalities",
        set(personalities),
        {
            name.removeprefix("rax-user-")
            for name in packages
            if name.startswith("rax-user-") and name not in USER_SERVICES
        },
    )

    # A selector must reach every crate that compiles code for the guest.
    for package, supported in {
        "rax-backend": MACHINE_GUESTS,
        "rax-oracle": GUESTS,
        "rax-smir": GUESTS,
        "rax-vm": MACHINE_GUESTS,
    }.items():
        if package in packages:
            compare(
                f"{package} guests",
                set(guests) & supported,
                {
                    feature.removeprefix("guest-")
                    for feature in packages[package]
                    if feature.startswith("guest-")
                } & supported,
            )
    return found


def selections():
    """Yield every combination of the selectors with the guests it implies."""
    selectors = [f"guest-{name}" for name in sorted(GUESTS)]
    selectors += [f"user-{name}" for name in sorted(PERSONALITIES)]
    for count in range(len(selectors) + 1):
        for features in combinations(selectors, count):
            personalities = {
                name.removeprefix("user-") for name in features if name.startswith("user-")
            }
            guests = {
                name.removeprefix("guest-") for name in features if name.startswith("guest-")
            }
            for name in personalities:
                guests |= PERSONALITIES[name]
            yield features, guests, personalities


def cases():
    for package in ("rax", "rax-capi"):
        for features, guests, personalities in selections():
            yield package, features, guests, personalities, True
        yield package, ("all-guests",), GUESTS, set(), True
        yield package, ("all-personalities",), {"arm", "riscv", "x86_64"}, PERSONALITIES, True
        yield package, ("all-guests", "all-personalities"), GUESTS, PERSONALITIES, True

    for guest in sorted(GUESTS):
        yield "rax", (f"guest-{guest}", "smir-jit"), {guest}, set(), True

    # Optional tools must not bring in a guest. KVM only runs x86-64.
    yield "rax", ("vm", "smir-jit", "trace", "debug", "profiling", "hvf"), set(), set(), True
    yield "rax-capi", ("jit", "trace", "hvf"), set(), set(), True
    yield "rax", ("kvm",), {"x86_64"}, set(), True
    yield "rax-capi", ("kvm",), {"x86_64"}, set(), True

    # These crates decode and lift without linking a CPU.
    for package in ("rax-smir", "rax-oracle"):
        yield package, (), set(), set(), False
        for guest in sorted(GUESTS):
            yield package, (f"guest-{guest}",), {guest}, set(), False


def check(case):
    package, features, guests, personalities, engines = case
    packages = closure(package, features)
    found = problems(packages, guests, personalities, engines)
    if not engines:
        linked = sorted(name for name in packages if name.startswith("rax-isa-"))
        if linked:
            found.append(f"links CPU crates {linked}")
    return [f"{package} [{','.join(features) or 'minimal'}] {problem}" for problem in found]


def main():
    selected = list(cases())
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        found = [problem for result in pool.map(check, selected) for problem in result]
    if found:
        raise SystemExit("\n".join(found))
    print(f"{len(selected)} isolated selections link only the requested engines")


if __name__ == "__main__":
    main()
