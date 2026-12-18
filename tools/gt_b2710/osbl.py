"""Run the supplied B2710 OSBL's stock download routine in an isolated ARM VM."""
import ctypes as c
from ctypes.util import find_library
import hashlib
from pathlib import Path
import struct

OSBL = "1e49b026bfaaef85482850470d7f58f84d72e07de3d096361a6dbb8bb01e61b1"
# Unicorn ARM register IDs from unicorn/arm.h
LR, PC, SP, R0 = 10, 11, 12, 66


class Arm:
    def __init__(self):
        library = find_library("unicorn")
        if not library:
            raise RuntimeError("offline OSBL preparation requires libunicorn")
        self.lib = c.CDLL(library)
        self.vm = c.c_void_p()
        self.check(self.lib.uc_open(1, 0, c.byref(self.vm)))

    def check(self, code):
        if code:
            self.lib.uc_strerror.restype = c.c_char_p
            raise RuntimeError(self.lib.uc_strerror(code).decode())

    def reg(self, register):
        value = c.c_uint32()
        self.check(self.lib.uc_reg_read(self.vm, register, c.byref(value)))
        return value.value

    def write(self, address, data):
        self.check(self.lib.uc_mem_write(self.vm, c.c_uint64(address), data, c.c_size_t(len(data))))

    def read(self, address, size):
        data = c.create_string_buffer(size)
        self.check(self.lib.uc_mem_read(self.vm, c.c_uint64(address), data, c.c_size_t(size)))
        return data.raw

    def call(self, pc, args, count):
        stop = 0x07fff000
        for reg, value in [(SP, 0x03780000), (LR, stop), *enumerate(args, R0)]:
            self.check(self.lib.uc_reg_write(self.vm, reg, c.byref(c.c_uint32(value))))
        code = self.lib.uc_emu_start(self.vm, c.c_uint64(pc), c.c_uint64(stop),
                                     c.c_uint64(0), c.c_size_t(count))
        if code or self.reg(PC) != stop:
            raise RuntimeError(f"OSBL stopped at PC={self.reg(PC):#010x}, Unicorn status {code}")
        return self.reg(R0)


def download(root: Path, limit=None):
    osbl = (root / "BOOTFILES/osbl.mbn").read_bytes()
    if hashlib.sha256(osbl).hexdigest() != OSBL:
        raise ValueError("unrecognized OSBL revision")
    image = (root / "amss_compressed.bin").read_bytes()
    tail = image[-1024:]
    size = len(image) - 1024
    if (size != 0x2c20000 or struct.unpack_from("<II", tail, 0x190) != (0x79461379, size)
            or tail[0x48:0x4c] != tail[0x190:0x194]):
        raise ValueError("unsupported download format")
    arm = Arm()
    try:
        arm.check(arm.lib.uc_mem_map(arm.vm, c.c_uint64(0), c.c_size_t(128 << 20), 7))
        arm.write(0x03480000, osbl[40:-1024])
        arm.write(0x04000000, tail[0x48:0x248])
        output = bytearray()
        # OSBL 0x0348b904 calls the handler with the download descriptor,
        # byte offset, transfer length and a writable chunk.
        for offset in range(0, min(size, limit or size), 0x20000):
            n = min(size, limit or size, offset + 0x20000) - offset
            arm.write(0x04100000, image[offset:offset+n])
            result = arm.call(0x034961a4, [0x04000000, offset, n, 0x04100000], 100_000_000)
            if result != 0:
                raise RuntimeError(f"OSBL rejected chunk {offset:#x} with status {result}")
            output.extend(arm.read(0x04100000, n))
        return bytes(output)
    finally:
        arm.check(arm.lib.uc_close(arm.vm))


def load_image(root, image):
    """Apply the OSBL PT_LOAD filter and its nonpaged QMD block decoder."""
    osbl = (root / "BOOTFILES/osbl.mbn").read_bytes()
    if hashlib.sha256(osbl).hexdigest() != OSBL:
        raise ValueError("unrecognized OSBL revision")
    if image[:7] != b"\x7fELF\x01\x01\x01" or struct.unpack_from("<HH", image, 16) != (2, 40):
        raise ValueError("expected an ARM ELF32 executable")
    ventry, phoff = struct.unpack_from("<II", image, 24)
    phsize, count = struct.unpack_from("<HH", image, 42)
    if phsize != 32 or not 1 <= count <= 128 or phoff + count * phsize > 0xa0000:
        raise ValueError("invalid AMSS program headers")
    table = 0xa0000
    block = 0x20000
    if image[table:table+4] != b"QMD\0" or image[table:table+block] != image[table+block:table+2*block]:
        raise ValueError("inconsistent QMD copies")
    segments = []
    entry = None
    for i in range(count):
        kind, off, va, pa, size, mem, flags, _ = struct.unpack_from("<8I", image, phoff + i * phsize)
        # 0x034b5614 excludes paged, hash, unused and shared segments.
        if (kind != 1 or flags & 0x100000 or flags & 0x7000000 == 0x2000000
                or flags & 0xe00000 in (0x600000, 0x800000)):
            continue
        if size > mem or pa + mem > 128 << 20 or any(
                pa < s["pa"] + s["mem"] and s["pa"] < pa + mem for s in segments):
            raise ValueError(f"invalid segment {i}")
        if va <= ventry < va + size and flags & 1:
            if entry is not None:
                raise ValueError("ambiguous entry")
            entry = pa + ventry - va
        segments.append(dict(index=i, offset=off, pa=pa, size=size, mem=mem))
    if entry != 0x100000:
        raise ValueError("unexpected physical entry")
    start = min(s["pa"] for s in segments)
    end = max(s["pa"] + s["size"] for s in segments if s["size"])
    ram = bytearray(end - start)
    arm = Arm()
    try:
        arm.check(arm.lib.uc_mem_map(arm.vm, c.c_uint64(0), c.c_size_t(128 << 20), 7))
        arm.write(0x03480000, osbl[40:-1024])
        for segment in segments:
            pos = segment["pa"] - start
            for delta in range(0, segment["size"], block):
                offset = segment["offset"] + delta
                n = min(block, segment["size"] - delta)
                if offset < table:
                    if offset + n > table:
                        raise ValueError("segment crosses QMD boundary")
                    data = image[offset:offset+n]
                else:
                    if offset % block or n != block or offset // block >= (block - 256) // 12:
                        raise ValueError("invalid QMD extent")
                    kind, length, source = struct.unpack_from("<III", image, table + 256 + offset // block * 12)
                    if not 0 < length <= block or source + length > len(image):
                        raise ValueError("invalid QMD block")
                    data = image[source:source+length]
                    if kind == 1 and data[0] == 0:
                        # Same in/out ABI as the call at OSBL 0x03481368.
                        arm.write(0x04000000, data.ljust(block, b"\0"))
                        actual = arm.call(0x03481d70, [0x04000000, 0x04200000], 20_000_000)
                        if actual != block:
                            raise ValueError(f"QMD block {offset:#x} returned {actual:#x}")
                        data = arm.read(0x04200000, block)
                    elif kind not in (0, 3, 10, 15) or length != block:
                        raise ValueError(f"unexpected QMD block type {kind}")
                ram[pos+delta:pos+delta+n] = data
        # The next OSBL initialization callback after loading the ELF is
        # 0x034c0d0c. It records kernel exception vectors, installs the
        # AMSS undefined handler and copies the shared dispatch table.
        arm.write(start, bytes(ram))
        arm.call(0x034c0d0c, [], 50000)
        ram = arm.read(start, end - start)
    finally:
        arm.check(arm.lib.uc_close(arm.vm))
    return bytes(ram), dict(load=start, entry=entry, sha256=hashlib.sha256(ram).hexdigest(),
                            image="amss.img"), segments
