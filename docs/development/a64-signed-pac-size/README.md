# LDRAA and LDRAB with a size other than 0b11

`LDRAA` and `LDRAB` have only a 64-bit form. Bits [31:30] (`size`) are `0b11`, and
the encodings with any other value are UNDEFINED
([`aarch64_memory_single_general_immediate_signed_pac`](../../architecture/arm/asl/arm_instrs.asl):
`if !HavePACExt() || size != '11' then UNDEFINED;`). The interpreter and native
code raise an Undefined exception for them.

The historical generated tests expected that these encodings are allocated.
`legacy-memory-correction.json` lists the 85 corrected expectations by instruction
word. Check them with:

```sh
python3 -B tools/generators/testgen/a64_signed_pac_expectations.py
```

## QEMU results

`qemu-size.S` prints one character for each instruction word of its table: `E`
if it executed, `U` for an Undefined exception. The first five are controls:
`LDRAA` and `LDRAB` without and with writeback, and `UDF`.

```sh
clang --target=aarch64-none-elf -c qemu-size.S -o qemu-size.o
ld.lld -Ttext=0x40200000 -e _start qemu-size.o -o qemu-size.elf
qemu-system-aarch64 -M virt -cpu max -nographic -monitor none -serial stdio -kernel qemu-size.elf
```

QEMU 11.1.2 printed:

| CPU | Result |
|---|---|
| `max` | `EEEEUUUUUUUUUUUUU` |
| `neoverse-n2` | `EEEEUUUUUUUUUUUUU` |
| `cortex-a53` (no pointer authentication) | `UUUUUUUUUUUUUUUUU` |
