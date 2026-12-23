[← Documentation home](../../../README.md)

# RISC-V architecture

The [instruction model](../../../crates/isa/riscv/model/src/lib.rs) supplies
decoding, disassembly, scalar arithmetic, CSR definitions and the memory
interface. The [CPU](../../../crates/isa/riscv/src/cpu/mod.rs) owns hart state,
with fetch and retirement in `cpu/stepping.rs`.
[Instruction dispatch](../../../crates/isa/riscv/src/execute/mod.rs) and the
handlers live in `execute/`, including the hart's
[vector adapter](../../../crates/isa/riscv/src/execute/vector/mod.rs). Both this adapter
and the [SMIR interpreter](../../../crates/smir/interpreter/src/interpret/riscv_vector.rs)
borrow register files and memory for the [shared vector unit](../../../crates/isa/riscv/model/src/vector/mod.rs).
Sv39 translation and precise memory faults are in `memory/sv39.rs` and
`memory/access.rs`. [Trap entry](../../../crates/isa/riscv/src/exception/mod.rs),
interrupt selection and the privileged instructions share `exception/`.
Run `cargo test --locked -p rax-model-riscv` for the standalone model.
Run `cargo test --locked -p rax-isa-riscv` for direct execution and add
`--features smir-jit` to exercise the native path on supported hosts.

The `rax --arch riscv64` machine path connects RV64 software harts to a
bare-metal board. It loads an ELF and exposes a 16550-compatible UART
over MMIO. The default profile turns environment calls into host exits,
except an `ECALL` from S-mode while `mtvec` is zero. RAX answers that call
with its own [SBI v2.0 services](../../../crates/backend/emulator/src/riscv/sbi.rs)
for timers, IPIs, remote fences, hart state and shutdown.
Set `RAX_MACHINE=riscv-virt` to deliver synchronous traps to firmware
running in the guest. This profile supports Sv39 and has booted Debian Linux
through OpenSBI on two and four harts.

The separate `rax-user` path runs RV64 Linux ELF programs in U-mode without
a kernel or board. It implements the Linux personality's processes, threads,
signals, files, networking, IPC, and tracing. In builds with `smir-jit` it
runs eligible code through the SMIR JIT by default. `--riscv-jit` has no
further effect; set `RAX_NO_JIT=1` to use the interpreter. See
[Linux programs](../../getting-started/linux-programs.md)
and [User-mode emulation](../user-mode.md) for syscall and tracing limits.

## Launching a bare-metal program

```sh
cargo build --release --no-default-features --features all-guests,all-personalities

./target/release/rax \
    --arch riscv64 \
    --backend emulator \
    --kernel program.elf
```

The ordinary ELF loader should define segment placement and entry state. Use a workload built for the machine’s memory map and UART rather than a generic Linux userspace binary.

## Scalar ISA surface

The current high-level inventory describes an RV64GC/RVA23-oriented scalar core with:

- RV64I integer and control-flow instructions;
- M multiply/divide;
- A atomics, including newer compare-and-swap work represented in source/tests;
- F and D floating point;
- Zfh half precision;
- compressed instructions;
- Zicsr and Zifencei;
- Zba, Zbb, Zbc, and Zbs bit-manipulation groups;
- Zicond;
- Zfa;
- Zbkb, Zbkx, and Zcb;
- scalar cryptography including SHA, SM3, SM4, and AES families represented by the implementation;
- selected newer compressed/macro and table-jump work represented in the JIT path.

The finite authority is the decoder/source inventory and differential corpus, not the umbrella name “RVA23.” The public project should avoid claiming a profile certification unless every mandatory profile item, privilege assumption, and behavioral obligation has been audited.

## Floating-point behavior

The implementation uses explicit residual/error analysis for rounding-sensitive operations and carries IEEE exception state through the architectural FCSR representation. Differential fuzzing compares the exported register and control state with QEMU.

Correct-rounding language should remain scoped to:

- the operations implemented by the relevant helper;
- the five rounding modes represented in the test inputs;
- the flags exported and compared by the harness;
- the finite randomized and edge-case corpus that ran.

It is stronger than merely using host floating point, but it is not an unrestricted formal proof of every floating-point sequence.

## RVV 1.0

The vector state includes V0–V31, `vl`, `vtype`, vector control/status state, scalar integer/floating registers used by vector instructions, and the configured VLEN. The current high-level inventory describes VLEN=128 and broad RVV 1.0 coverage:

- integer arithmetic and logical operations;
- fixed-point and saturating behavior;
- floating-point vector operations;
- mask operations;
- reductions;
- permutations and slides;
- widening/narrowing and conversions;
- vector configuration;
- unit-stride, strided, indexed, segmented, fault-sensitive, and masked load/store forms represented in the interpreter.

The dedicated differential suite compares the full serialized vector register file and vector configuration for each executed case. Memory exceptions, page crossing, and machine-level privilege interactions remain separate obligations.

## Bare-metal machine

The runnable machine provides enough platform state to execute purpose-built programs:

- ELF segment loading;
- RAM at the machine-defined address range;
- 16550-compatible serial output/input path;
- a halt convention using the ELF `tohost` symbol;
- scheduling for all configured harts, a shared CLINT, and a PLIC wired to the UART;
- M/S/U transitions, machine and supervisor trap frames, and Bare-mode `satp`.

The virt firmware profile has executed one, two, and four harts across
source-free checkpoint restores. See [CLINT and coordinated checkpoints](../../development/riscv-clint/README.md).

The Cargo target `riscv_boot` is the end-to-end machine regression for the implemented bare-metal contract.

## Linux through OpenSBI

The [Debian SMP boot test](../../development/riscv-clint/README.md#debian-smp-boot-and-power-off)
used a combined ELF containing a reset stub, OpenSBI, the device tree,
Linux and an initramfs. PID 1 verified CPU affinity on each hart and
requested power-off. The four-hart default-clock run completed despite
RCU stalls. The test used a purpose-built initramfs.

To run a combined ELF prepared for the same four-hart memory map:

```sh
RAX_MACHINE=riscv-virt ./target/release/rax \
    --arch riscv64 --backend emulator \
    --memory 128M --vcpus 4 \
    --kernel /path/to/combined.elf
```

The reset stub passes the device tree and firmware information to OpenSBI.
The loader does not construct these inputs from a standalone Linux `Image`.

## Differential verification

| Cargo target | Scope | Reference |
|---|---|---|
| `riscv_diff` | scalar instruction differential corpus | `qemu-riscv64` user mode |
| `riscv_vector` | RVV register/configuration and relevant memory cases | `qemu-riscv64` user mode |
| `riscv_smir_lift` | RISC-V decode/semantics versus lifted SMIR interpretation | internal RISC-V interpreter already covered by differential tests |
| `riscv_smir_x86_jit` | state-backed RISC-V regions lowered for x86-64 host | RISC-V interpreter |
| `riscv_smir_aarch64_jit` | state-backed RISC-V regions lowered for AArch64 host | RISC-V interpreter |
| `riscv_boot` | bare-metal machine launch and UART/halt integration | expected machine behavior |

QEMU user mode provides the reference for user-visible instruction
semantics. The firmware comparisons use QEMU system mode.

## SMIR and native execution

The RISC-V lifter covers scalar, floating-point, vector, bit-manipulation/crypto, and CSR-related operations represented in the user-mode core. The machine and `rax-user` build native regions differently:

- On the `rax --arch riscv64` machine, the state-backed JIT groups [cache-keyed straight-line regions](../../../crates/isa/riscv/src/jit/mod.rs) of at most 16 instructions. Region construction stops at boundaries where replay or state commit becomes difficult, including control flow, fences, selected memory operations, and helper-sensitive behavior. While Sv39 translation is active, the machine uses the interpreter.
- `rax-user` compiles [control-flow graphs](../../../crates/isa/riscv/src/jit/cfg.rs) of up to 64 blocks and 256 instructions, and chains up to 128 regions.

Supported scalar, atomic, crypto, floating-point, and vector operations can execute natively on x86-64 or AArch64 hosts. Vector loads and stores also run from native regions, through a helper that uses the hart's memory and reports the exact fault. Unsupported operations stay in the interpreter.

A faulting final operation must not commit effects from an instruction that did not retire. Region cache identity includes the instruction encodings used to construct the region so changed code cannot incorrectly reuse old native code.

## Known limitations and non-claims

- “RVV 1.0 coverage” refers to implemented and tested instruction behavior, not every OS/privilege/memory-system interaction.
- State-backed native execution is selective. A JIT-enabled build does not mean every RISC-V instruction executes natively.
- Profile names should not be treated as certification labels without a generated mandatory-extension audit.
