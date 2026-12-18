#!/usr/bin/env python3
"""Check the AArch64 SMP image against a serial model and time whole VM runs."""

import argparse
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
THREADS = 1024
ROUNDS = 16
MASK = (1 << 64) - 1


def reference():
    state = list(range(1, THREADS + 1))
    incoming = [0] * THREADS
    for _ in range(ROUNDS):
        for i, peer in enumerate(incoming):
            x = state[i] ^ peer
            for _ in range(32):
                rotated = (x << 13) | (x >> 51)
                x = (rotated * 0x9E3779B97F4A7C15 + 1) & MASK
            state[i] = x
        incoming = state[-1:] + state[:-1]

    checksum = 0
    for x in state:
        checksum = ((checksum << 7) & MASK) ^ (checksum >> 57) ^ x
    return f"{checksum:016x}"


def cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def boot(args, cpus, mode, checksum):
    command = [
        args.rax, "--arch", "aarch64", "--backend", "emulator",
        "--memory", "128M", "--vcpus", str(cpus), "--clock-mode", "wall",
        "--threading-mode", mode, "--kernel", HERE / "microkernel-smp.bin",
    ]
    env = dict(os.environ, RAX_NO_JIT="1")
    if args.allow_jit:
        env.pop("RAX_NO_JIT")
    before = cpu_seconds()
    start = time.monotonic()
    try:
        result = subprocess.run(
            command, env=env, stdin=subprocess.DEVNULL, capture_output=True,
            timeout=args.timeout,
        )
    except subprocess.TimeoutExpired as error:
        raise SystemExit(f"timeout after {args.timeout}s: {error.stdout!r} {error.stderr!r}")
    elapsed = time.monotonic() - start
    cpu = cpu_seconds() - before
    output = (result.stdout + result.stderr).decode(errors="replace")
    markers = [line for line in output.splitlines() if line.startswith("SMP ")]
    expected = [
        f"SMP START cpus={cpus} threads={THREADS} rounds={ROUNDS}",
        f"SMP DONE updates={THREADS * ROUNDS} checksum={checksum}",
    ]
    if result.returncode or markers != expected or "FAIL" in output or "PANIC" in output:
        raise SystemExit(f"exit={result.returncode} expected={expected}\n{output}")
    return elapsed, cpu / elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_rax = HERE.parents[1] / "target/release/rax"
    parser.add_argument("--rax", default=os.environ.get("RAX_BIN", default_rax))
    parser.add_argument("--cpus", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--modes", nargs="+", choices=["parallel", "deterministic"],
                        default=["deterministic", "parallel"])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--allow-jit", action="store_true")
    args = parser.parse_args()
    if min(args.repeat, args.timeout) < 1 or any(n < 1 or n > 255 for n in args.cpus):
        parser.error("require positive repeat and timeout, CPU counts in 1..255")
    checksum = reference()
    for cpus in args.cpus:
        for mode in args.modes:
            print(f"checking {mode} cpus={cpus} checksum={checksum}", file=sys.stderr)
            boot(args, cpus, mode, checksum)
            samples = [boot(args, cpus, mode, checksum) for _ in range(args.repeat)]
            seconds, utilization = zip(*samples)
            median = statistics.median(seconds)
            report = {
                "requested_mode": mode,
                "cpus": cpus,
                "jit_allowed": args.allow_jit,
                "threads": THREADS,
                "rounds": ROUNDS,
                "updates": THREADS * ROUNDS,
                "checksum": checksum,
                "seconds": seconds,
                "median_s": median,
                "median_host_cpus": statistics.median(utilization),
                "updates_per_s": THREADS * ROUNDS / median,
            }
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
