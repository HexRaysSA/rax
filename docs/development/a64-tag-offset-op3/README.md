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
