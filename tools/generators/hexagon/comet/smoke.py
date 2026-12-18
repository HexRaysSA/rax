#!/usr/bin/env python3
"""Prove a Comet boot, interactive shell and live restore via the regular CLI."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import pty
import re
import subprocess
import tempfile
import time

from build import CMDLINE, DEFAULT_OUT, VERSIONS, digest
from toolchain import check_elf

SHELL = r"^BusyBox v1\.37\.0 .*built-in shell \(ash\)\n\n# "
PANIC = re.compile(r"Kernel panic|^Oops:|^BUG:|job control turned off|can't access tty", re.M)
KNOWN_WARNING = "kernel/time/clockevents.c:457 clockevents_register_device"
CLOCK_RECOVERY = "clockevent cpumask == cpu_all_mask, using cpu_possible_mask instead"


def verify_artifacts(directory, version):
    record = json.loads((directory / "manifest.json").read_text())
    if record.get("isa") != f"v{version}":
        raise ValueError(f"{directory} has the wrong ISA")
    for name in ("boot.bin", "busybox", "vmlinux"):
        if record["artifacts"].get(name) != digest(directory / name):
            raise ValueError(f"{directory / name} differs from its manifest")
    check_elf(directory / "busybox", version)
    check_elf(directory / "vmlinux", version)


def response(value):
    # A serial echo contains the command itself. Insist on a separate
    # output line followed by another interactive prompt.
    return "^" + re.escape(value) + r"\n# "


def audit_console(text):
    failure = PANIC.search(text)
    if failure:
        raise RuntimeError(f"guest failure: {failure.group()}")
    warnings = [line for line in text.splitlines() if line.startswith("WARNING:")]
    for line in warnings:
        if KNOWN_WARNING not in line or CLOCK_RECOVERY not in text:
            raise RuntimeError(f"unexpected guest warning: {line}")
    return warnings


class Terminal:
    def __init__(self, process, master, directory, name, timeout):
        self.process = process
        self.master = master
        self.stdout = directory / f"{name}.uart"
        self.stderr = directory / f"{name}.log"
        self.offset = 0
        self.timeout = timeout

    def send(self, data):
        if os.write(self.master, data) != len(data):
            raise RuntimeError("short serial input write")

    def uart(self):
        return self.stdout.read_bytes().replace(b"\r", b"").decode(errors="replace")

    def expect(self, pattern, *, host=False):
        deadline = time.monotonic() + self.timeout
        while True:
            text = self.stderr.read_text(errors="replace") if host else self.uart()
            tail = text if host else text[self.offset:]
            if not host and PANIC.search(tail):
                raise RuntimeError(f"guest error in {self.stdout}\n{tail[-500:]}")
            match = re.search(pattern, tail, re.M)
            if match:
                if not host:
                    self.offset += match.end()
                return
            if (self.process.poll() is not None or time.monotonic() >= deadline
                    or (host and re.search("checkpoint (save|capture) failed", text))):
                raise RuntimeError(
                    f"missing {pattern!r} in {self.stdout} or {self.stderr}\n"
                    f"{tail[-400:]}\n{self.stderr.read_text(errors='replace')[-400:]}"
                )
            time.sleep(0.05)

    def command(self, command, expected):
        self.send((command + "\n").encode())
        self.expect(response(expected))


@contextmanager
def terminal(exe, directory, name, args, timeout):
    master, slave = pty.openpty()
    process = None
    try:
        with (directory / f"{name}.uart").open("wb") as out, (directory / f"{name}.log").open("wb") as err:
            process = subprocess.Popen([exe, *args], stdin=slave, stdout=out, stderr=err,
                                       env=os.environ | {"RUST_LOG": "info"})
        console = Terminal(process, master, directory, name, timeout)
        console.expect('selected guest machine machine="hexagon-comet"', host=True)
        yield console
        console.send(b"\x01x")
        if process.wait(timeout=timeout) != 0:
            raise RuntimeError(f"unclean VM exit, see {console.stderr}")
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        os.close(slave)
        os.close(master)


def smoke(exe, directory, version, timeout):
    verify_artifacts(directory, version)
    command = CMDLINE + " loglevel=7"
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        checkpoint = Path(temporary) / "shell.rxc"
        args = ["--hexagon-board", "comet", "--hexagon-isa", f"v{version}",
                "--kernel", directory / "boot.bin", "--cmdline", command,
                "--snapshot-out", checkpoint]
        with terminal(exe, directory, "boot", args, timeout) as guest:
            guest.expect(SHELL)
            guest.command("echo $$", "1")
            guest.command("test -t 0 && echo tty-attached", "tty-attached")
            guest.command("uname -m", "hexagon")
            guest.command("uname -r", "6.12.0")
            guest.command("cat /proc/cmdline", command)
            guest.command("echo $((7 * 9))", "63")
            guest.command("echo $((5 * 17)) >/tmp/probe; cat /tmp/probe", "85")
            guest.send(b"\x01s")
            guest.expect(r"\[rax\] checkpoint written:", host=True)
            guest.command("echo 99 >/tmp/probe; cat /tmp/probe", "99")
        warnings = audit_console(guest.uart())
        for warning in warnings:
            print(f"V{version} recovered Linux warning: {warning}", flush=True)

        # No kernel, ISA or board override. The saved private CPU envelope,
        # UART state and RAM must suffice, including the pre-change file.
        with terminal(exe, directory, "resume", ["--checkpoint", checkpoint], timeout) as restored:
            restored.command("cat /tmp/probe", "85")
            restored.command("uname -m", "hexagon")
            restored.command("echo $((13 * 17))", "221")
        audit_console(restored.uart())
    print(f"PASS V{version} Linux 6.12.0, BusyBox tty, file I/O and live checkpoint restore", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rax", type=Path, default=DEFAULT_OUT.parent / "release/rax")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--timeout", type=int, default=300, help="seconds per console response")
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--isa", choices=[f"v{v}" for v in VERSIONS], nargs="+", default=["v68"])
    targets.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    versions = VERSIONS if args.all else [int(isa[1:]) for isa in args.isa]
    for version in versions:
        smoke(args.rax.resolve(), args.out.resolve() / f"v{version}", version, args.timeout)


if __name__ == "__main__":
    main()
