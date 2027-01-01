[← Documentation home](../../../README.md)

# Arm architecture

The [Arm state modules](../../../crates/state/src/arm/) hold register files,
system register encodings and shared feature identification. The
[AArch64 snapshot](../../../crates/state/src/arm/aarch64/mod.rs) includes
pointer authentication configuration and the register bank that stores the
keys. The [CPU](../../../crates/isa/arm/src/aarch64/cpu/) holds processor state,
and [instruction execution](../../../crates/isa/arm/src/aarch64/execute/) applies
the execution controls.

The AArch64 CPU uses the [stage-1 MMU](../../../crates/isa/arm/src/aarch64/memory/mmu.rs)
for address translation and [exception helpers](../../../crates/isa/arm/src/aarch64/system/exceptions.rs)
to construct syndromes and select exception vectors. The Arm model names the
[control register bits and vector offsets](../../../crates/isa/arm/model/src/aarch64/control.rs).
[System execution](../../../crates/isa/arm/src/aarch64/system/) covers registers,
exception entry and return, interrupts and stepping, and
[native execution](../../../crates/isa/arm/src/aarch64/jit/) needs `smir-jit`. The
[AArch64 software backend](../../../crates/backend/emulator/src/arm/aarch64/)
handles guest memory, PSCI, shared interrupts and instruction stepping.

The [AArch32 CPU](../../../crates/isa/arm/src/aarch32/cpu/mod.rs) executes
[Arm and Thumb instructions](../../../crates/isa/arm/src/aarch32/execute/instructions/).
The [vCPU adapter](../../../crates/isa/arm/src/aarch32/adapter/) handles
instruction stepping, memory access and checkpoint restoration. The
[exclusive transfer helpers](../../../crates/isa/arm/src/aarch32/adapter/exclusive.rs)
accept widths of 1, 2, 4 and 8 bytes. They reject other widths before
accessing RAM or changing a reservation.

The [shared SIMD helpers](../../../crates/isa/arm/src/simd/) implement BF16
conversion, BF16 dot products and cryptographic instructions for AArch32 and
AArch64. AArch64 floating-point operations and trap status are grouped by
operation under [math/fp](../../../crates/isa/arm/src/aarch64/execute/math/fp/).

RAX supports the following Arm execution profiles.

- AArch64 application and system execution;
- AArch32 and Thumb execution;
- Cortex-M profiles;
- an AArch64 Linux virtual machine;
- AArch64 Linux ELF process execution through `rax-user` at EL0;
- selected 32-bit machine and SoC paths;
- SMIR lifting and AArch64 native lowering.

Cortex-R has selectors but no CPU, so a virtual machine that selects it does not start.

The existence of instruction semantics for a profile does not imply that every operating system or board for that profile boots.

`rax-user` reuses the AArch64 core with a process address space and Linux
syscall personality, including guest threads, signals, IPC, and ptrace.
Its software execution and guest single-step do not require HVF or a Linux
machine. For 32-bit Arm and Thumb ELF programs, `rax-user` uses the AArch32
core with [partial Arm EABI support](../../getting-started/linux-programs.md#arm-eabi-compatibility-tasks).

## Public selectors

The TOML field `arch` accepts these Arm names:

```text
aarch64
armv5tej
armv7a
armv8a32
cortex_m
cortex_r
```

`--arch` uses the same names, except for `cortex-m` and `cortex-r`. No CPU implements `armv8a32` and `cortex_r`. Both are accepted, but a virtual machine that selects one ends with an error: without a device tree because `--dtb` is missing, otherwise with `Unsupported architecture`.

TOML additionally exposes profile selectors. Only `aarch32_isa` changes the emulated CPU, and only it has a command-line option, [`--aarch32-isa`](../../reference/command-line.md#32-bit-arm-controls). `aarch64_isa`, `cortexm_isa` and `cortexr_isa` are accepted and saved in checkpoints, but currently have no effect. On the software backend, AArch64 virtual machines always use the ARMv8.0-A feature set, and Cortex-M virtual machines always use a Cortex-M4 (ARMv7E-M).

### AArch64 profiles

```text
v8_0, v8_1, v8_2, v8_3, v8_4, v8_5, v8_6, v8_7, v8_8,
v9_0, v9_1, v9_2, v9_3, v9_4
```

Default: `v8_0`.

### AArch32 profiles

```text
v4, v4_t, v5_t, v5_t_e, v5_t_e_j, xscale, iwmmxt, iwmmxt2,
v6, v6_t2, v6_k, v7_a, v7_a_virt, v7_a_lpae, v8_a32
```

The default is `v7_a`. With `--arch armv5tej`, the ARM926EJ-S profile is `v5_t_e_j` in TOML and `v5tej` on the CLI.

See [ARMv4–ARMv5TEJ and ARM926EJ-S provenance](../../specifications/arm/armv5/PROVENANCE.md) and [Hardware Jazelle DBX](jazelle/README.md) for pre-ARMv6 instruction-set gating, VMSAv4/v5 MMU, DTCM/ITCM, `VFP9-S`, Intel XScale `acc0` / `iwMMXt` / `iwMMXt2`, and RealView Versatile/PB (`--arm-board versatile-pb`) & ARM Integrator/CP (`--arm-board integrator-cp`) board details.

### Cortex-M profiles

```text
v6_m, v7_m, v7_e_m, v8_m_baseline, v8_m_mainline, v8_1_m
```

Default: `v7_m`.

### Cortex-R profiles

```text
v7_r, v8_r, v8_r64
```

Default: `v7_r`.

A profile name is not a promise that every optional extension associated with that revision is reachable.

## AArch64 scalar and system execution

The AArch64 core covers ordinary integer arithmetic, logical operations, shifts, bit manipulation, branches, calls and returns, loads and stores, atomics, system-register interactions, exceptions, and floating-point/SIMD families represented in the source and test corpora.

The Linux software-machine path includes:

- EL0/EL1 execution;
- stage-1 address translation;
- exception delivery;
- GICv3 distributor, redistributor, and ICC system-register behavior with a shared [virt address map](../../../crates/platform/src/arm_virt.rs);
- the Arm generic timer;
- PL011 serial console;
- PSCI boot/control interface;
- generated device tree describing RAM and platform devices.

A guest has the exception levels up to the one that it starts at. `HVC` and `SMC` to
one of these take an exception and follow `HCR_EL2.{HCD, TSC}` and `SCR_EL3.{HCE, SMD}`.
The embedder [answers the calls](../../../crates/isa/arm/src/aarch64/system/calls.rs) to a
level above them, which are those of PSCI if the guest starts at EL1. An exception sets
`PSTATE.PAN` from `SCTLR_ELx.SPAN`, `PSTATE.SSBS` from `SCTLR_ELx.DSSBS` and `PSTATE.TCO`
to 1, each only on a CPU that has the feature. No configuration has FEAT_PAN, and the
translation does not use `PSTATE.PAN`. `HLT` and `DCPS1` to `DCPS3` are UNDEFINED at EL0
and stop the CPU at the other levels. `DRPS` is UNDEFINED, because the CPU has no debug
state.

The same AArch64 Linux image can use the software backend on supported hosts. On Apple Silicon it can use Hypervisor.framework after building the `hvf` feature and signing the binary with the project entitlement.

The software stage-1 walker supports 4 KiB, 16 KiB, and 64 KiB granules
within its non-LPA physical-address profile. Output width follows TCR.IPS
(or the EL2/EL3 PS field), capped at 48 bits. Hierarchical APTable restrictions
remove permissions, and EL1 instruction fetches reject pages that remain
writable by EL0. Stage-2 descriptor helpers do not establish complete
two-stage translation support.

Scalar data accesses translate each block/page range separately, including
noncontiguous mappings and permission checks after a boundary crossing.
SCTLR.A checks precede translation; Device mappings require natural alignment.
Loads and stores of vector registers have the same checks, for the size of the
register or element. An ordinary unaligned store may complete an earlier range
before a later range faults.

Atomic operations and accesses with acquire or release semantics fault for any
misaligned address on a CPU without FEAT_LSE2. With it, they fault only if they
cross a 16-byte boundary, and SCTLR.nAA permits that for `LDAR`, `STLR`, `LDAPR`,
`LDAPUR` and `STLUR`. An atomic operation reads first, so a fault that the read
would have as well sets ESR.WnR to 0.

Stack-base alignment checks follow SCTLR.SA at EL1 and above
and SCTLR.SA0 at EL0, and deliver the dedicated SP-alignment exception
without changing FAR. With the stack-base checks enabled, a native region that
accesses memory through SP starts only with an aligned SP and ends before an
instruction that could misalign it. The direct execution path raises the
fault. SCTLR.A keeps memory instructions out of the inline TLB, and native
code then calls a checked helper for each of them.

Native lift windows use instruction-fetch permissions and instruction byte
order. Cached regions revalidate both execute permissions and their physical
source frames before entry; a denial or remap returns to direct execution at
the current PC. Missing physical backing after a successful translation is
reported as an external abort, preserving the virtual fault address and
read/write/fetch intent.

## Generated A64 corpus configuration

The generated allocated-encoding smoke tests enable `ArmFeatures::PACA`, as do
both Rust-output templates and the generator's emulator characterization CPU.
The primary ASL `aarch64_memory_single_general_immediate_signed_pac` decode in
`asl/arm_instrs.asl` requires `HavePACExt()` and `size == 0b11`. The production
CPU default remains ARMv8.0-A. The library test
`test_ldraa_requires_pauth_and_observes_sp_alignment_control` checks rejection
without the feature. These corpus checks characterize RAX behavior and do not establish independent architectural correctness.

Assumption PA1: the corpus configuration and generation-time characterization
must expose the same features. The previous default-only helper violated this
for the three generated `LDRAA` cases `0xf8200400` and `0xf8201400` after the
production feature gate was added. Probe: run `cargo test --no-default-features --features all-guests,all-personalities
--test arm` and the ASL parser's `pointer_authenticated_load_allocation_survives_oracle_reset`
test. A generated allocation mismatch falsifies this assumption. Status: confirmed
by the full 46,850-test ARM corpus and repeated oracle-reset test on macOS. The helper is
portable Rust with identical Windows, macOS, and Linux configuration; native CI
results are tracked separately.

Medium-impact existing limitation: this generated corpus uses emulator-derived
expectations; the independent architectural checks remain in the direct-ISA and
differential suites. No assertion is skipped or relaxed by enabling the required
feature.

## Advanced SIMD, VFP, and floating point

The checked-in generated corpus and differential harnesses cover broad NEON/Advanced SIMD and scalar floating-point behavior, including FP16 and crypto families. The relevant state projection includes general registers, SP, NZCV, vector registers, and—where the harness supports it—predicate and control state.

“Bit-exact against QEMU” must always be read as:

- for the generated encodings that assembled;
- over the initial states produced by the harness;
- for the architectural state that the harness exports;
- on the reference version that ran;
- excluding memory/system interactions not represented by a register-only case.

The `FPCR` controls `FIZ`, `AH` and `NEP` belong to `FEAT_AFP`. No feature set of `rax` or `rax-user` has it, so these bits read as zero and writes to them have no effect. Code that builds an `AArch64Cpu` itself can add the feature with `enable_alternate_fp`. The interpreter and native code on both hosts then follow the three controls. The tests in `tests/suites/smir/lower/aarch64_native.rs` do so to compare these modes with the host CPU, on Linux and macOS hosts that have the feature.

## SVE, SVE2, and SVE2.1

SVE instructions execute only on a CPU that code configures with an SVE or SME feature, as the tests do. No option or configuration key adds these features. In `rax`, the software CPU has the ARMv8.0-A feature set. `rax-user` uses ARMv8.2-A for Linux and Windows programs and an Apple ARMv8.5-A set for Darwin programs. None of these sets includes SVE, so SVE instructions are undefined there.

On a CPU with SME, `PSTATE.SM` selects the controls that permit an SVE instruction: those of SME in streaming mode, and those of SVE otherwise. An SVE instruction whose description calls `CheckNonStreamingSVEEnabled` traps in streaming mode. [Tables of masks](../../../crates/isa/arm/src/aarch64/execute/sve/streaming.rs) list these instructions. So do [most Advanced SIMD instructions and a few floating-point ones](../../specifications/arm/a64-neon/README.md#instructions-that-are-illegal-in-streaming-mode), whose description calls `AArch64_CheckFPAdvSIMDEnabled`. An instruction that uses ZA traps, and is not undefined, outside of the mode that it needs. A CPU with SME and without SVE has only the SVE instructions that are legal in streaming mode, and only in that mode.

Two controls of `FPCR` have no effect in streaming mode, as `IsMerging` and `FPProcessException` of the [pseudocode](../../specifications/arm/pauth/shared_pseudocode-2025-12.xml) say for a CPU without `FEAT_SME_FA64`: `NEP`, so scalar results clear the other elements, and the trap enable bits, so exceptions only accumulate in `FPSR`. In both modes, the SVE conversions between half precision and other formats have the IEEE format whatever `AHP` is (`FPConvertSVE`).

The current high-level implementation inventory claims broad SVE, SVE2, and SVE2.1 register execution at vector length 128, including:

- predicate generation and predicate logical operations;
- predicated integer and floating-point arithmetic;
- comparisons and reductions;
- permutes and table-like data movement;
- shifts, widening, narrowing, long, saturating, and pairwise families;
- BF16 conversions, dot products, matrix products and arithmetic, of which the arithmetic (`FEAT_SVE_B16B16`) follows `FPCR` and accumulates exceptions in `FPSR` as single precision does;
- contiguous and gather/scatter memory forms represented in the software core;
- first-fault and FFR-related behavior;
- multi-register load/store families represented in the source.

The generated LLVM/ASL-derived sweep is the proper authority for finite encoding coverage. Register-only oracle sweeps cannot by themselves validate every multi-vector memory interaction, exception path, streaming mode, or SME surface. Documentation should preserve those exclusions whenever using “complete.”

## AArch32 FP feature registers

The interpreter's default FP implementation exposes these feature registers:

| Register | Value | Implemented feature declaration |
| --- | --- | --- |
| MVFR0 | `0x10110222` | Single/double precision and 32 D registers; no FP traps or short vectors |
| MVFR1 | `0x13211111` | Scalar and Advanced SIMD half-precision conversion/data processing, plus fused multiply-accumulate |
| MVFR2 | `0x43` | Scalar selection, directed conversion, round-to-integral and number min/max; corresponding Advanced SIMD operations |
| ID_ISAR6 | `0x100` | FHM half-to-single fused multiply-add/subtract only |

`Armv7Cpu::new()` creates an FP-enabled software context with both FPEXC.EN
and CPACR permissions enabled. A standalone `Cp15State::new()` retains reset
CPACR permissions 0. Guest CPACR.cp10 changes are enforced before FP instruction
effects: 0 denies access, 1 permits privileged access, 3 permits full access, and
the reserved value 2 takes the selected Undefined policy. Failed predicates skip the access
check. The selected modern FP profile does not use cp11 as a second permission.

These declarations describe the implemented FP feature set and do not identify
all architectural state as a Cortex-A55 or certify every optional extension of
a selected architecture revision. [FP system oracles](../../../tools/differential/isa/arm/README_FP_SYSTEM.md)
document exact independent/native coverage and the register-profile limits.

## Modern A-profile extensions

Source and tests include work for newer architectural facilities such as:

- MTE-style tagging behavior;
- pointer authentication;
- FlagM-related operations;
- release-consistency atomic families;
- FP8 arithmetic work;
- newer crypto and matrix-adjacent instruction families represented in generated cases.

A program can use only the extensions in the [feature set of its CPU](#sve-sve2-and-sve21). For example, `rax` machines on the software backend have no pointer authentication, while Darwin programs in `rax-user` do.

[Loads and stores of allocation tags](../../../crates/isa/arm/src/aarch64/execute/tags.rs) have the faults of loads and stores of data. `STG`, `STZG`, `ST2G`, `STZ2G` and `STGP` need an address that is a multiple of 16 bytes and store their data before the tags. `LDGM` and `STGM` access the tags of the 256 bytes that `GMID_EL1` stands for, and `STZGM`, `DC GVA` and `DC GZVA` store those of one block of `DC ZVA`. `LDGM`, `STGM` and `STZGM` leave their base register unchanged and are undefined at EL0. Without `FEAT_MTE2`, the encodings still execute. The memory of `rax` and `rax-user` has no tags. It loads zero and ignores the tags that are stored.

A memory that has tags keeps them by physical address and can compare them in [`check_tags`](../../../crates/isa/arm/model/src/common/memory/mod.rs), which is the last check of each access, also of an atomic, exclusive or ordered one. It gets the address of the program with its tag and the physical address of the same bytes, and decides whether tags matter. The instructions above that store tags compare none, and neither do cache maintenance by address and accesses with a constant offset from `SP` or the PC, unless they write `SP` back. A fault of an atomic access is that of its read.

Native code calls these functions of the memory for each access unless the memory also returns the [tags of a page](../../../crates/isa/arm/model/src/common/memory/tags.rs) from `jit_tag_page`. It then [loads, stores and compares the tags itself](../smir.md#tagged-memory).

These facilities have different levels of machine integration. An instruction encoding being implemented does not imply a full system-level model of the surrounding security, memory-tagging, or privilege environment.

## Alignment and atomicity

`SCTLR_ELx.A` and Device memory require the natural alignment of each element, which is 16 bytes for `LDR` and `STR` of a `Z` register and 2 bytes for those of a `P` register. [Atomic, exclusive and ordered accesses](../../../crates/isa/arm/src/aarch64/memory/atomic.rs) are always aligned on a CPU without `FEAT_LSE2`. With it, they may be misaligned within a block of 16 bytes, and loads with acquire and stores with release semantics may also leave the block while `SCTLR_ELx.nAA` is set. Each register of `LDIAPP` and `STILP` counts for itself. Store-exclusives follow the pseudocode of 2025-12, in which they have the same rules as the other atomic accesses.

`FEAT_LSE2` also makes [loads and stores of two general-purpose or two `S` registers](../../../crates/isa/arm/src/aarch64/memory/pair.rs) one access if all their bytes are in one aligned block of 16 bytes: `LDP`, `STP`, `LDPSW`, `LDNP`, `STNP`, `LDTP`, `STTP`, `LDIAPP` and `STILP`. Other CPUs and threads then see both registers of a store or neither. Two `D` or `Q` registers and an `LDXP` of two doublewords stay two or more accesses, as the architecture has them. An access of 16 bytes needs an AArch64 host with `FEAT_LSE2` or an x86-64 host with AVX. On other hosts and for big-endian data, it is two accesses of 8 bytes. Native code of an AArch64 host without `FEAT_LSE2` also loads and stores two words one after the other.

## AArch32 and Thumb

The 32-bit core includes A32 plus T16/T32 decode and execution, VFP/NEON surfaces, and hardware-exception routing. Generated differential cases compare selected 32-bit execution against `qemu-arm`. In user mode, `rax-user` runs static ARM EABI programs, built as A32 and as Thumb-2 code, against results recorded on Linux 6.19 for arm64 (`tests/fixtures/user/linux/`).

`CPSR.E`, which `SETEND`, `MSR` and exception entry write, selects the byte order of data in the interpreter, in native code and on all 32-bit Arm boards. On cores before ARMv7, `SCTLR.B` also selects big-endian data. Instructions and translation tables are always little-endian. In user mode data is little-endian, `SETEND` is undefined and `CPSR.E` stays clear.

Every exception sets `CPSR.I`. An abort, a breakpoint and an IRQ also set `CPSR.A`, and an FIQ sets `CPSR.A` and `CPSR.F`. Cores before ARMv6 have no `CPSR.A`. In Non-secure state without the Virtualization Extensions, `SCR.AW` and `SCR.FW` decide whether these two masks change. An exception in Monitor mode that another mode than Hyp takes clears `SCR.NS`.

`SCTLR.A` requires the natural alignment of each access, and that of each element or of the alignment that the instruction names for `VLD1` to `VLD4` and `VST1` to `VST4`. A T32 `BLX` to an address whose bit 1 is set by its `H` bit is UNDEFINED.

An AArch64 CPU [executes 32-bit code](../../../crates/isa/arm/src/aarch64/execute/aarch32/mod.rs) at EL0 below a kernel in AArch64 state. The exceptions go to the AArch64 level that `HCR_EL2` and `SCR_EL3` select, with the syndrome of that level: the class of the 32-bit instruction, its length in `IL`, and the condition and the IT state where the syndrome has them. These rules differ from those of a 32-bit core:

- `SCTLR_EL1.SED`, `CP15BEN` and `ITD` decide whether `SETEND`, the barriers in CP15 and IT blocks with more than one instruction exist.
- `CNTKCTL_EL1` and `MDSCR_EL1.TDCC` trap accesses to the timers and to the debug channel. `HSTR_EL2` and `HCR_EL2` trap CP15 by register.
- An access compares no allocation tag, whatever `SCTLR_EL1.TCF0` selects.
- A breakpoint that the kernel sets in `DBGBVR` selects one halfword of a T32 instruction through `DBGBCR.BAS`.
- Levels above EL0 execute AArch32 state only without address translation.

Machine-level status is more limited than instruction status:

- the `armv7a` DT path exists;
- selected Armv6 and SoC paths exist;
- Cortex-M platform work exists;
- the bundled ARMv6 Linux image reaches a BusyBox shell on the S3C64xx board with `--aarch32-isa v6k` and its bundled device tree. [32-bit Arm paths](../machines.md#32-bit-arm-paths) has the command;
- no shell boot is recorded for other 32-bit Linux images and boards.

This is the central qualification for AArch32: a well-tested instruction core does not show that another Linux image or board boots.

### Native execution of A32 and Thumb code

With `smir-jit`, `rax-user` programs and the S3C64xx, ARM926 and S5L8900 boards run hot A32 and Thumb code natively on AArch64 and x86-64 hosts. [AArch32 and Thumb regions](../smir.md#aarch32-and-thumb-regions) describes the code and the instructions that call the interpreter. The boards follow these rules:

- A board moves its device clocks by one instruction and samples its interrupt lines before each instruction. It therefore enters [native code](../../../crates/backend/emulator/src/arm/boards/native.rs) only for as many instructions as can complete before the next timer or display event, and then moves the clocks by the number that completed. Interrupts are taken at the same instruction as in the interpreter.
- An access to a device and an instruction that changes the memory map are a step of the board, at the time of the instruction. For a single load or store, the board only performs [the access](../../../crates/isa/arm/src/aarch32/jit/run.rs) that native code has decoded, or takes its abort. The other instructions that reach a device or fault, such as `LDM`, run [from their decoding](../../../crates/isa/arm/src/aarch32/jit/system.rs), with the order of the accesses, the state after an abort and the exclusive monitor of the interpreter. An undefined instruction and a supervisor call enter their exception without the interpreter, too. The number of instructions to the next event is computed again after each of these steps, and also after an instruction that unmasks a pending interrupt. A critical section runs natively, also while an interrupt waits for its end, because native code knows which interrupts the board asserts and compares them with the masks that the guest writes.
- A program that drives an ARM926 board from outside sees each word of the [debug channel](../../../crates/isa/arm/src/aarch32/system/dcc.rs) before the next instruction, and can answer with a word or an interrupt. The native run goes on behind the transfer. A read of the channel's status does not call the program.
- Console input can arrive one budget later than in the interpreter, because a run samples it when it starts.
- Regions fetch from and access RAM at host addresses, with the access permissions and domains of the current mode. `LDRT`, `STRT` and the other unprivileged loads and stores have those of User mode, as in the interpreter. The tightly coupled memories and the boot ROM of the ARM926 boards and the NOR flash of the S5L8900 are at host addresses too. Native code only reads the ROM and the flash. A write to a tightly coupled memory by the interpreter, a new image in the ROM, and a command that ends the read-array mode of the flash [end the compiled code of that memory or its use](../../../crates/isa/arm/src/aarch32/jit/physical.rs). An access that crosses a page has the translation and the permissions of each page.
- `--trace`, `--profile`, a debugger, the PC and address watches and the instruction-level diagnostics of the S5L8900 board keep the CPU in the interpreter. So does a system timer on the host clock (`RAX_S5L_DET_TIMER=0`).
- Single steps use the interpreter.

The S3C64xx and the S5L8900 report each data abort in `DFSR` and `DFAR`. An address that the instruction requires to be aligned gives the status `0b0001`, and one with a translation at which nothing answers `0b1000`, also for an exclusive access to a device.

The AArch32 engines of the [C API](../../../capi/README.md) and the vCPUs of its `rax_vm` have the same native code when the library is built with the feature `jit`. [AArch32 and Thumb regions](../smir.md#aarch32-and-thumb-regions) describes how several vCPUs share memory and code. The [32-bit programs of an AArch64 machine](../smir.md#32-bit-programs-on-an-aarch64-cpu) run in the same code, too.

## Cortex-M and Cortex-R

The [Cortex-M CPU model](../../../crates/isa/arm/src/cortex_m/mod.rs) has variants from the Cortex-M0 (ARMv6-M) to the Cortex-M85 (ARMv8.1-M). `rax` always starts a Cortex-M4 (ARMv7E-M). The model includes the NVIC, SysTick, and SCB. It executes integer and DSP instructions up to ARMv7E-M. No variant has the Floating-point Extension, the ARMv8-M additions, or MPU enforcement.

Cortex-R has selectors and a machine definition, but no CPU. `rax --arch cortex-r` asks for `--dtb`, and with a device tree it ends with `Unsupported architecture: CortexR`.

Board support must be documented independently. A generic Cortex-M profile does not create peripherals, firmware layout, flash, or board-specific reset state by itself.

### Native execution of Cortex-M code

With `smir-jit`, Cortex-M code runs natively on AArch64 and x86-64 hosts. [Regions](../smir.md#cortex-m-regions) start at jump targets that were reached 16 times. An address whose code keeps changing needs more arrivals.

- Loads and stores of RAM use an inline TLB of 4 KiB pages. An access first compares its page with [the last one of its base register](../../specifications/smir/09-optimization.md#27-the-last-page-of-each-base-register), unless it [changes its page often](../../../crates/isa/arm/src/cortex_m/jit/scattered.rs). The registers of a list have one lookup. The memory object executes all other accesses, and stores to pages with compiled code or a reservation. [Helpers](../../../crates/isa/arm/src/cortex_m/jit/helpers.rs) call it for accesses to devices, in the order of the instruction, and native code goes on after them. This includes sign-extending and paired loads and register lists. An access that faults ends the region before its instruction, and the fault is reported without the interpreter.
- The runtime [executes](../../../crates/isa/arm/src/cortex_m/jit/call.rs) an `LDREX` of a device, a load of the PC from a device in handler mode, which can be a return from an exception, and stores that change compiled code. It uses what the compiler decoded and does not fetch the instruction again.
- An `LDREX` and its `STREX` become a load and a [compare-and-swap](../../../crates/isa/arm/src/cortex_m/jit/exclusive.rs) if only register instructions and branches of the same region execute between them. In other sequences, and close to the end of the instruction budget, a helper uses the exclusive monitor.
- After a store that changes compiled code, or a change by the host between two runs, a region is compared with memory before it runs again. Stores to variables beside the code and stores of the same bytes stay in native code.
- Several vCPUs that share the memory store directly too, under the rules for [direct stores of parallel processors](../../../crates/memory/src/reservations/processors.rs). Before a vCPU reserves a word or compiles code, it takes the entries for stores to that page from the others and waits until none of them can use one. From then on their stores clear the reservation and reach the compiled code. A page without code can be stored to directly again after 254 reported stores without a new reservation.
- Native code notices that another vCPU changed code at the next loop, the next region or an `ISB`. When several vCPUs share the memory, the interpreter executes code in 4 KiB pages that a memory region covers only partly.
- When the CPU takes interrupts by itself, a run ends at the next SysTick event and after an instruction that can lower the execution priority. Exceptions are taken at the same instruction as in the interpreter. When the owner of the CPU handles interrupts, as the vCPU does, native code runs again right after an `SVC` that took its exception and after a return from an exception. The runtime executes the `SVC`, and the `BX` or the load that returns, as the compiler decoded it. The entry and the return [access the frame and the vector](../../../crates/isa/arm/src/cortex_m/jit/frame.rs) through the host addresses that native code uses, unless the frame crosses a page or its page holds compiled code or a reservation.
- The counters of instructions and cycles, retirement budgets and private checkpoints are the same as with the interpreter.
- Single steps, and all execution while the CPU has breakpoints, use the interpreter.

## S3C64xx and S5L8900 work

The source includes selected Armv6 machine paths. The high-level project documentation identifies S3C64xx and Apple S5L8900 work. The S5L8900 path is [selected](../machines.md#s5l8900-machine-selection) through `--arm-board s5l8900` or `RAX_MACHINE=s5l8900` and includes models for platform components such as interrupt controllers, GPIO/system control, timers, I²C-attached devices, UART, AES, NAND/ECC, DMA/data mover, SPI-attached display/touch devices, LCD, USB OTG, and NOR flash.

The named milestone is booting real firmware components into early iOS/XNU/IOKit bring-up. That is not the same as a supported iPhone emulator or a complete reproduction of the SoC.

## AArch64 image detection and boot

A Linux AArch64 `Image` can be recognized from its header. ELF inputs can be recognized from `e_machine`. The maintained bundled example is:

```sh
cargo build --release --no-default-features --features all-guests,all-personalities

./target/release/rax \
    --arch aarch64 \
    --backend emulator \
    --kernel guests/linux/aarch64/Image \
    --initrd guests/linux/aarch64/initramfs.cpio
```

The architecture can be omitted when detection succeeds, but explicit `--arch aarch64 --backend emulator` is better for reproducible documentation.

## Hardware-assisted AArch64

On Apple Silicon:

```sh
cargo build --release --no-default-features --features all-guests,all-personalities,hvf
codesign -s - -f --entitlements tools/build/macos/rax.entitlements target/release/rax

./target/release/rax \
    --arch aarch64 \
    --backend hvf \
    --kernel guests/linux/aarch64/Image \
    --initrd guests/linux/aarch64/initramfs.cpio
```

The entitlement must be applied to the binary that is actually executed, after rebuilding.

`--trace` and `--profile` record x86-64 guests only, so neither HVF nor the software backend traces or profiles an AArch64 machine. The software backend can [record its instructions](../../operations/observability.md#execution-recordings) with `--record`, and HVF cannot. HVF also cannot take snapshots at instruction counts. The [backend capability matrix](../../operations/observability.md#backend-capability-matrix) lists what each backend provides.

## Differential verification

Named Arm targets include:

| Target | Scope | Reference |
|---|---|---|
| `arm_diff` | AArch64 generated and handwritten differential cases | native EL0 on AArch64 hosts where available, otherwise `qemu-aarch64` |
| `arm_diff32` | AArch32 generated cases | `qemu-arm` |
| `arm` | direct Arm ISA suites reachable through the explicit test target | internal expected semantics and generated material |
| `arm_vfp_a32` | dedicated AArch32 VFP work | target-specific expected/reference path |
| `aarch64_smir_native` | AArch64 lift and native AArch64 lowerer | AArch64 interpreter/state comparison on an AArch64 host with Linux or macOS and `smir-jit` |
| `aarch64_x86_jit` | AArch64 guest regions on x86-64 hosts | AArch64 interpreter/state comparison on an x86-64 host |

`arm_diff` and `arm_diff32` run only on Linux hosts. On macOS and Windows they contain no tests and pass, as `aarch64_smir_native` does on Windows and on hosts other than AArch64. `aarch64_smir_native` skips instructions that the host CPU lacks. Apple CPUs lack SVE outside of streaming mode, and many Linux hosts lack FEAT_AFP, so that one host rarely runs every test. [Native coverage](../../development/repository-migration.md#native-coverage) records which comparisons ran and which failed.

The native EL0 harness cannot exercise privileged system state as though it were an EL1 machine. QEMU user mode likewise validates user-visible instruction semantics rather than the complete Linux VM platform.

## SMIR status

AArch64 has lifters for scalar integer, control-flow, scalar floating-point, and a growing NEON surface. AArch64 native lowering is also a host backend for SMIR. Live paths currently include:

- x86 guest regions lowered to AArch64, with every instruction except `HLT`;
- AArch64 guest regions executed natively on AArch64 and x86-64 hosts, promoted automatically by the software vCPU and by `rax-user`;
- [A32 and Thumb regions](#native-execution-of-a32-and-thumb-code) of 32-bit programs in `rax-user` and below an AArch64 kernel, and of the 32-bit Arm boards in `rax`, on x86-64 and AArch64 hosts;
- [Cortex-M regions](#native-execution-of-cortex-m-code) on x86-64 and AArch64 hosts;
- RISC-V state-backed regions lowered to AArch64;
- dedicated lift/lower tests for selected AArch64 scalar, FP, NEON, and memory cases.

AArch64 regions contain every instruction that the interpreter implements, except `WFI`, `HLT` and `DCPS1` to `DCPS3`. In a VM, a region ends with an instruction that takes or returns from an exception, and native code goes on in the region at the target. In `rax-user`, it stops in front of the instruction, because the process handles it. Instructions without native code, such as `IC IVAU` and a `WFE` that has to wait, call the interpreter's implementation from the region. Loads and stores use an inline TLB. [AArch64 guest execution](../smir.md#aarch64-guest-execution) describes the regions. The lifter does not cover all instructions that run natively; see [AArch64 lifting](../../specifications/smir/07-lifting.md#6-aarch64-lifting).

## Known limitations and non-claims

- An AArch32 Linux kernel has reached an interactive shell only with the bundled ARMv6 image on the S3C64xx board.
- A profile selector does not imply every optional architectural extension is implemented.
- Register-only generated sweeps do not validate every memory, exception, privilege, or machine interaction.
- SME and other streaming/matrix facilities should not be inferred from SVE/SVE2 coverage.
- SoC milestones are image- and machine-specific, not general product support.
- HVF and the software interpreter have different observation, interruption, and checkpoint behavior.
- `RAX_JIT_VERIFY=1` checks 32-bit Arm programs with one thread, the 32-bit Arm boards and the AArch32 engines of the C API, but not the vCPUs and threads that share memory. For them, compare a run with `RAX_NO_JIT=1`. It does not compare the instructions that the interpreter runs for a region, or system registers other than CPSR and FPSCR.
- [`RAX_JIT_VERIFY=1`](../../reference/environment-variables.md#rax_jit_verify) checks AArch64 guests with one vCPU or thread on x86-64 and AArch64 hosts, but it leaves out the inline TLB and every run of a region that called the interpreter or wrote a system register.
