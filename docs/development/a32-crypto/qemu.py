"""Generate the ARM/Thumb crypto regression data using a QEMU guest."""

import argparse
from pathlib import Path
import subprocess
import tempfile


# LLVM assembly encodings with the register fields left at zero.
OPERATIONS = [
    ("aese", 0xF3B00300, False),
    ("aesd", 0xF3B00340, False),
    ("aesmc", 0xF3B00380, False),
    ("aesimc", 0xF3B003C0, False),
    ("sha1c", 0xF2000C40, True),
    ("sha1p", 0xF2100C40, True),
    ("sha1m", 0xF2200C40, True),
    ("sha1h", 0xF3B902C0, False),
    ("sha1su0", 0xF2300C40, True),
    ("sha1su1", 0xF3BA0380, False),
    ("sha256h", 0xF3000C40, True),
    ("sha256h2", 0xF3100C40, True),
    ("sha256su0", 0xF3BA03C0, False),
    ("sha256su1", 0xF3200C40, True),
    ("vmull.p64", 0xF2A00E00, True),
    ("vmull.p8", 0xF2800E00, True),
]
MASK = (1 << 64) - 1
FPSCR = 0x08000011


def initial_registers(seed):
    return [
        ((0x9E3779B97F4A7C15 * (index + 1)) ^ (0xD1B54A32D192ED03 * seed)) & MASK
        for index in range(32)
    ]


def word(raw, d, n, m, thumb):
    raw |= (d & 16) << 18 | (d & 15) << 12
    raw |= (m & 16) << 1 | (m & 15)
    if n is not None:
        raw |= (n & 16) << 3 | (n & 15) << 16
    return (raw & 0xFFFFFF) | 0xEF000000 | (raw & 0x1000000) << 4 if thumb else raw


def cases():
    for thumb in [False, True]:
        for name, raw, three in OPERATIONS:
            operands = [(0, 2, 4), (30, 30, 26), (14, 18, 14), (0, 28, 28)]
            if name.startswith("vmull"):
                operands += [(18, 19, 21), (30, 31, 31)]
            for d, n, m in operands:
                yield name, word(raw, d, n if three else None, m, thumb), thumb, d, False
            invalid = [(1, 2, 4)]
            if not name.startswith("vmull"):
                invalid.append((0, 2, 5))
                if three:
                    invalid.append((0, 3, 4))
            for d, n, m in invalid:
                yield name, word(raw, d, n if three else None, m, thumb), thumb, d, True
            if three and not name.startswith("vmull"):
                yield name, word(raw & ~(1 << 6), 0, 2, 4, thumb), thumb, 0, True
            if not three:
                size = (raw >> 18) & 3
                for reserved in range(4):
                    if reserved != size:
                        changed = (raw & ~(3 << 18)) | (reserved << 18)
                        yield name, word(changed, 0, None, 4, thumb), thumb, 0, True
            if name == "vmull.p64":
                yield name, word(raw | (1 << 24), 0, 2, 4, thumb), thumb, 0, True


def guest(rows):
    source = [""".syntax unified
.arch armv7-a
.fpu neon
.arm
.text
.global _start
_start:
 b start
 b undefined
 b .
 b .
 b .
 b .
 b .
 b .
start:
 ldr r0, =_start
 mcr p15, 0, r0, c12, c0, 0
 mrc p15, 0, r0, c1, c0, 2
 orr r0, r0, #0x00f00000
 mcr p15, 0, r0, c1, c0, 2
 isb
 mov r0, #0x40000000
 vmsr fpexc, r0
 mov r4, #0x09000000
 ldr r10, =frame
 b case_0
 .ltorg
undefined:
 mov r8, #'U'
 mrs r0, spsr
 bic r0, r0, #0x20
 msr spsr_cxsf, r0
 movs pc, r9
record:
 mov r6, lr
 str r8, [r4]
 mov r1, r10
 vstmia r1!, {d0-d15}
 vstmia r1!, {d16-d31}
 mov r5, r10
1:
 ldr r0, [r5], #4
 bl puthex
 cmp r5, r1
 bne 1b
 vmrs r0, fpscr
 bl puthex
 mov r0, #10
 str r0, [r4]
 bx r6
puthex:
 mov r2, #8
1:
 mov r3, r0, lsr #28
 cmp r3, #10
 addlo r3, r3, #'0'
 addhs r3, r3, #('a'-10)
 str r3, [r4]
 lsl r0, r0, #4
 subs r2, r2, #1
 bne 1b
 bx lr
"""]
    for index, (_, raw, thumb, _, _) in enumerate(rows):
        source.append(f"""case_{index}:
 ldr r0, =input_{index}
 vldmia r0!, {{d0-d15}}
 vldmia r0!, {{d16-d31}}
 movw r0, #{FPSCR & 65535}
 movt r0, #{FPSCR >> 16}
 vmsr fpscr, r0
 mov r8, #'L'
 adr r9, after_{index}
""")
        if thumb:
            source.append(f""" ldr r0, =instruction_{index}
 bx r0
 .thumb
 .thumb_func
instruction_{index}:
 .inst.w {raw:#x}
 bx r9
 .arm
 .balign 4
""")
        else:
            source.append(f" .inst {raw:#x}\n")
        source.append(f"""after_{index}:
 bl record
 b case_{index + 1}
 .ltorg
 .balign 8
input_{index}:
""")
        source.extend(f" .quad {value:#x}\n" for value in initial_registers(index + 1))
    source.append(f"""case_{len(rows)}:
 mov r0, #0x18
 ldr r1, =0x20026
 svc 0x123456
 b .
 .ltorg
 .data
 .balign 8
frame:
 .space 256
""")
    return "".join(source)


def read_record(record):
    assert len(record) == 1 + 32 * 16 + 8, record
    registers = []
    for i in range(1, 1 + 32 * 16, 16):
        low, high = int(record[i : i + 8], 16), int(record[i + 8 : i + 16], 16)
        registers.append(low | high << 32)
    return record[0], registers, int(record[-8:], 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(cases())
    fixtures = ["# A32/T32 word, Thumb, seed, Dd, outcome, Dd result, Dd+1 result\n"]
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="qemu-") as folder:
        build = Path(folder)
        (build / "guest.s").write_text(guest(rows))
        (build / "guest.ld").write_text("ENTRY(_start)\nSECTIONS { . = 0x40010000; .text : { *(.text*) } .data : { *(.data*) } }\n")
        subprocess.run(
            ["llvm-mc", "-triple=armv7a-none-eabi", "-filetype=obj", "guest.s", "-o", "guest.o"],
            cwd=build, check=True,
        )
        subprocess.run(["ld.lld", "-T", "guest.ld", "guest.o", "-o", "guest.elf"], cwd=build, check=True)
        for model in ["max", "cortex-a15"]:
            result = subprocess.run(
                ["qemu-system-arm", "-machine", "virt", "-cpu", model, "-m", "128M",
                 "-nographic", "-monitor", "none", "-serial", "stdio", "-semihosting",
                 "-kernel", "guest.elf"],
                cwd=build, check=True, capture_output=True, text=True, timeout=45,
            )
            for seed, (case, record) in enumerate(zip(rows, result.stdout.splitlines(), strict=True), 1):
                name, raw, thumb, d, invalid = case
                outcome, after, fpscr = read_record(record)
                expected = "U" if invalid or (model == "cortex-a15" and name != "vmull.p8") else "L"
                detail = (model, name, hex(raw), seed, d, invalid, outcome)
                assert outcome == expected, detail
                assert fpscr == FPSCR, detail
                before = initial_registers(seed)
                if expected == "L":
                    before[d : d + 2] = after[d : d + 2]
                assert before == after, detail
                if model == "max":
                    low, high = after[d : d + 2]
                    fixtures.append(f"{raw:08x}\t{int(thumb)}\t{seed}\t{d}\t{outcome}\t{low:016x}\t{high:016x}\n")
            print(f"{model}: {len(rows)} cases")
    args.out.write_text("".join(fixtures))


if __name__ == "__main__":
    main()
