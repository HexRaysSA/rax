#!/usr/bin/env python3
"""Boot the bundled Linux guest on the parallel AArch64 interpreter.

Run after cargo build --locked --release --bin rax, using
python3 tools/user/linux/test_aarch64_smp_boot.py on a Unix host.
"""

import os
from pathlib import Path
import selectors
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
COMMAND = [
    "./target/release/rax",
    "--arch", "aarch64",
    "--backend", "emulator",
    "--memory", "512M",
    "--vcpus", "4",
    "--threading-mode", "parallel",
    "--kernel", "guests/linux/aarch64/Image",
    "--initrd", "guests/linux/aarch64/initramfs.cpio",
]


def test_parallel_boot():
    # A quiet serial port must still time out. Check the initramfs banner
    # because successful PSCI startup alone misses later scheduler deadlocks.
    deadline = time.monotonic() + 600
    with subprocess.Popen(
        COMMAND, cwd=ROOT, env=dict(os.environ, RAX_NO_JIT="1"),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    ) as vm, selectors.DefaultSelector() as selector:
        try:
            selector.register(vm.stdout, selectors.EVENT_READ)
            output = bytearray()
            for marker in (b"SMP: Total of 4 processors activated.", b"booted to userspace ***"):
                while marker not in output:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise TimeoutError(f"boot stalled before {marker!r}")
                    data = os.read(vm.stdout.fileno(), 4096)
                    if not data:
                        raise AssertionError(f"VM exited before {marker!r}")
                    sys.stdout.buffer.write(data)
                    sys.stdout.buffer.flush()
                    output.extend(data)
                    if b"Kernel panic" in output or b"soft lockup" in output:
                        raise AssertionError("guest kernel failure")
                del output[:output.index(marker) + len(marker)]
            # The bundled init stays in an echo loop. Request a clean VMM exit.
            vm.communicate(input=b"\x01x", timeout=10)
            if vm.returncode != 0:
                raise AssertionError(f"VM exited with status {vm.returncode}")
        finally:
            if vm.poll() is None:
                vm.kill()
                vm.wait()


if __name__ == "__main__":
    test_parallel_boot()
