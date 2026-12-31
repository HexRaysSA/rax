# ADDG and SUBG with a nonzero op3

Bits [15:14] of `ADDG` and `SUBG` (`op3`) should be zero. For other values the
architecture permits an Undefined exception, a NOP, execution as if the bits
were zero, or UNKNOWN destination registers (DDI 0487B.a, C2.2.1, "Fixed values
in AArch64 instruction and System register descriptions"). RAX raises an
Undefined exception, as QEMU does. The decoder reports `UNDEFINED`, so the
interpreter, the SMIR lifter and native code agree.

The historical generated tests expected these encodings to execute.
`legacy-tags-correction.json` lists the eight corrected expectations. Check
them with:

```sh
python3 -B tools/generators/testgen/a64_tag_offset_expectations.py
```

## Tag stores to misaligned addresses

The record and the tool also cover nine tests of the same file for `STG` and
`ST2G`. They store the tag of the address `0xDEADBEEFCAFEBABE`, which is not a
multiple of 16, and expected that the instruction executes. The assignment form
of `MemTag[]` in [`arm_defs.asl`](../../architecture/arm/asl/arm_defs.asl) raises
an alignment fault for such an address, before it looks at whether tags are
enabled. The tests expect this fault now.

## QEMU results

`qemu-op3.S` prints one character for each instruction word of its table. The
first four are controls.

```sh
clang --target=aarch64-none-elf -c qemu-op3.S -o qemu-op3.o
ld.lld -Ttext=0x40200000 -e _start qemu-op3.o -o qemu-op3.elf
qemu-system-aarch64 -M virt -cpu max -nographic -monitor none -serial stdio -kernel qemu-op3.elf
```

QEMU 11.1.2 printed:

| Machine and CPU | Result |
|---|---|
| `virt`, `max` | `EEEUUUUUUU` |
| `virt,mte=on`, `max` | `EEEUUUUUUU` |
| `virt`, `neoverse-n2` | `EEEUUUUUUU` |
| `virt`, `cortex-a53` (no FEAT_MTE) | `UUEUUUUUUU` |
