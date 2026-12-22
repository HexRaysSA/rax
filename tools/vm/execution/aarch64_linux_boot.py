#!/usr/bin/env python3
"""Boot the bundled AArch64 Linux guest and time its serial milestones.

Each sample starts one VM, stamps the milestones as they reach the serial port,
asks the VMM to quit and requires a clean exit. With several --rax binaries the
samples are interleaved, so that a change in host load reaches all of them.

The time to the last milestone is the boot time. Guest code differs slightly
between samples because the guest clock follows the host clock.

The CPU time of the VM process is reported next to the elapsed time. The two
are close on an idle host. On a busy one the VM waits for a CPU, and only the
CPU time is comparable between runs.
"""

import argparse
import json
import os
from pathlib import Path
import selectors
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
GUEST = ROOT / "guests/linux/aarch64"
MILESTONES = {
    "kernel": b"Booting Linux on physical CPU",
    "hugetlb": b"HugeTLB: registered 64.0 KiB",
    "init": b"Run /init as init process",
    "userspace": b"booted to userspace ***",
}
FAILURES = (b"Kernel panic", b"soft lockup", b"Internal error", b"rcu: INFO")
QUIT = b"\x01x"
NATIVE = "jit-stats: native instructions "


def command_line(rax, args):
    command = [
        str(rax), "--arch", "aarch64", "--backend", "emulator", "--memory", "512M",
        "--vcpus", str(args.vcpus),
        "--kernel", str(GUEST / "Image"), "--initrd", str(GUEST / "initramfs.cpio"),
    ]
    if args.vcpus > 1:
        command += ["--threading-mode", "parallel"]
    if args.pin is not None:
        command = ["taskset", "-c", args.pin, *command]
    return command


def cpu_seconds(pid):
    """Return the user and system time that the process has used."""
    fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def boot(rax, args, environment):
    """Run one VM to the last milestone and return its record."""
    start = time.monotonic()
    deadline = start + args.timeout
    stamps = {}
    cpu = {}
    output = bytearray()
    with subprocess.Popen(
        command_line(rax, args), env=environment, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    ) as vm, selectors.DefaultSelector() as selector:
        try:
            selector.register(vm.stdout, selectors.EVENT_READ)
            while len(stamps) < len(MILESTONES):
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise SystemExit(f"{rax}: boot stalled, reached {list(stamps)}\n{tail(output)}")
                data = os.read(vm.stdout.fileno(), 65536)
                now = time.monotonic() - start
                if not data:
                    raise SystemExit(f"{rax}: exited, reached {list(stamps)}\n{tail(output)}")
                output += data
                for name, marker in MILESTONES.items():
                    if name not in stamps and marker in output:
                        stamps[name] = now
                        cpu[name] = cpu_seconds(vm.pid)
                if any(failure in output for failure in FAILURES):
                    raise SystemExit(f"{rax}: guest kernel failure\n{tail(output)}")
            rest, _ = vm.communicate(input=QUIT, timeout=30)
            output += rest
            if vm.returncode != 0:
                raise SystemExit(f"{rax}: exit status {vm.returncode}\n{tail(output)}")
        finally:
            if vm.poll() is None:
                vm.kill()
                vm.wait()
    return {"seconds": stamps, "cpu_seconds": cpu}, output.decode(errors="replace")


def tail(output, lines=40):
    return "\n".join(output.decode(errors="replace").splitlines()[-lines:])


def native_instructions(output):
    """Return the native instruction count that each CPU's RAX_JIT_STATS report names."""
    return [
        int(line.split(NATIVE, 1)[1].split()[0])
        for line in output.splitlines() if NATIVE in line
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rax", type=Path, nargs="+", default=[ROOT / "target/release/rax"])
    parser.add_argument("--vcpus", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--pin", help="host CPU list passed to taskset")
    parser.add_argument("--no-jit", action="store_true", help="set RAX_NO_JIT")
    parser.add_argument("--require-native", action="store_true",
                        help="fail unless every CPU ran guest instructions as native code")
    parser.add_argument("--show-output", action="store_true", help="copy each serial log to stderr")
    args = parser.parse_args()
    if min(args.repeat, args.vcpus) < 1 or args.timeout <= 0:
        parser.error("require positive --repeat, --vcpus and --timeout")

    environment = dict(os.environ)
    if args.no_jit:
        environment["RAX_NO_JIT"] = "1"
    if args.require_native:
        environment["RAX_JIT_STATS"] = "1"

    samples = {str(rax): [] for rax in args.rax}
    for _ in range(args.repeat):
        for rax in args.rax:
            sample, output = boot(rax, args, environment)
            if args.show_output:
                sys.stderr.write(output)
            if args.require_native:
                counts = native_instructions(output)
                if len(counts) != args.vcpus or 0 in counts:
                    raise SystemExit(f"{rax}: native instructions per CPU: {counts}")
            samples[str(rax)].append(sample)
            print(json.dumps({"rax": str(rax), **sample}), flush=True)

    for rax, records in samples.items():
        report = {"rax": rax, "vcpus": args.vcpus, "jit": "RAX_NO_JIT" not in environment}
        for name in MILESTONES:
            seconds = [record["seconds"][name] for record in records]
            cpu = [record["cpu_seconds"][name] for record in records]
            report[name] = {
                "median_s": round(statistics.median(seconds), 3),
                "min_s": round(min(seconds), 3),
                "max_s": round(max(seconds), 3),
                "median_cpu_s": round(statistics.median(cpu), 2),
            }
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
