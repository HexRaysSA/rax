"""Run the pinned OSBL's XSR volume formatter on an erased 2 Gbit SLC part."""
import ctypes as c
import hashlib
import struct

from osbl import Arm, OSBL

BASE = 0x38000000
COMMAND = BASE + 2 * 0xf220
WRITE = c.CFUNCTYPE(None, c.c_void_p, c.c_int, c.c_uint64, c.c_int, c.c_int64, c.c_void_p)


class Volume:
    """Only keep pages written by the formatter. No access to host media."""

    def __init__(self, arm):
        self.arm = arm
        self.pages = {}
        self.error = None
        for reg, value in [(0xf000, 0xec), (0xf001, 0x40), (0xf003, 0x400),
                           (0xf004, 0x100), (0xf005, 0x201), (0xf24e, 4), (0xf241, 0x8010)]:
            self.put(reg, value)

    def put(self, reg, value):
        self.arm.write(BASE + reg * 2, struct.pack("<H", value))

    def get(self, reg):
        return int.from_bytes(self.arm.read(BASE + reg * 2, 2), "little")

    def command(self, vm, access, addr, size, cmd, user):
        # Exceptions cannot propagate through a ctypes callback.
        try:
            if size != 2 or addr != COMMAND:
                raise ValueError("unexpected OSBL command width")
            self.execute(cmd)
        except Exception as error:
            self.error = error
            self.arm.lib.uc_emu_stop(self.arm.vm)

    def execute(self, cmd):
        block = self.get(0xf100) & 0x7fff
        page = self.get(0xf107)
        buffer = self.get(0xf200)
        if block >= 2048:
            raise ValueError("invalid OSBL block")
        if cmd == 0x94:
            for index in range(block * 64, (block + 1) * 64):
                self.pages.pop(index, None)
        elif cmd in (0x00, 0x13, 0x80, 0x1a):
            index = block * 64 + (page >> 2)
            start = page & 3
            slot = (buffer >> 8) & 7
            count = buffer & 3 or 4
            if page > 255 or start + count > 4 or (slot & 3) + count > 4:
                raise ValueError("invalid OSBL sector extent")
            program = cmd in (0x80, 0x1a)

            def transfer(data, address, unit):
                pos = unit * start
                ptr = address + unit * slot
                length = unit * count
                old = data[pos:pos + length]
                if not program:
                    self.arm.write(ptr, old)
                    return data
                new = self.arm.read(ptr, length)
                return data[:pos] + bytes(x & y for x, y in zip(old, new)) + data[pos + length:]

            data, spare = self.pages.get(index, (b"\xff" * 2048, b"\xff" * 64))
            if cmd in (0, 0x80):
                data = transfer(data, BASE + 0x400, 512)
            spare = transfer(spare, BASE + 0x10020, 16)
            if program:
                self.pages[index] = data, spare
        elif cmd != 0x23:  # unlock on an already unlocked part
            raise ValueError(f"unexpected OSBL OneNAND command {cmd:#x}")
        self.put(0xf241, 0x8000 | {0: 128, 0x13: 128, 0x80: 64, 0x1a: 64, 0x94: 32}.get(cmd, 0))


def format_volume(root):
    osbl = (root / "BOOTFILES/osbl.mbn").read_bytes()
    if hashlib.sha256(osbl).hexdigest() != OSBL:
        raise ValueError("unrecognized OSBL revision")
    arm = Arm()
    try:
        for base, size in [(0, 128 << 20), (BASE, 0x20000), (0x80000000, 0x40000)]:
            arm.check(arm.lib.uc_mem_map(arm.vm, c.c_uint64(base), c.c_size_t(size), 7))
        arm.write(0x03480000, osbl[40:-1024])
        volume = Volume(arm)
        hook = c.c_size_t()
        callback = WRITE(volume.command)
        arm.check(arm.lib.uc_hook_add(arm.vm, c.byref(hook), 1 << 11, callback, None,
                                      c.c_uint64(COMMAND), c.c_uint64(COMMAND + 1)))
        # XSRPARTI initialization, BML format at 0x0348cec4 and reopen at 0x0348cef0.
        try:
            status = arm.call(0x0348cd40, [1], 5_000_000)
        except RuntimeError as error:
            if volume.error:
                raise volume.error from error
            raise
        headers = {data[:8] for data, _ in volume.pages.values()}
        if status or not {b"LOCKPCHD", b"ULOCKPCH"} <= headers:
            raise ValueError("OSBL did not format both XSR control blocks")
        return volume.pages
    finally:
        arm.check(arm.lib.uc_close(arm.vm))
