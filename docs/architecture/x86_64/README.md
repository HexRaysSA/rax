[← Documentation home](../../../README.md)

# x86-64 architecture

x86-64 is the broadest machine target in `rax`. It has a software interpreter, hardware-assisted backends, Linux boot paths, legacy real-mode/ISO boot, the most complete PC device model, differential tests against KVM and QEMU, and native SMIR execution on x86-64 and AArch64 hosts.

That breadth does not make every x86 instruction, machine configuration, or backend equally mature. Treat source and executable inventories as the authority for individual opcodes; treat this page as a map of the implemented surfaces and their validation boundaries.

## Public execution paths

| Path | Host requirement | Guest use | Observability |
|---|---|---|---|
| `--arch x86-64 --backend emulator` | supported 64-bit Unix host | direct Linux boot, bare machine work, legacy ISO path | interpreter trace, GDB, profiling, instruction-count snapshots, optional JIT |
| `--arch x86-64 --backend kvm` | Linux/x86-64 with usable `/dev/kvm` | Linux and KVM-backed machine execution | hardware exits and device events; not per-instruction interpreter observation |
| `--arch x86-64 --backend hvf` | supported macOS/x86 host and HVF build | hardware-assisted x86 guest path | backend-dependent; not the software step loop |
| x86 guest through SMIR on x86-64 host | `smir-jit`, supported Unix host | eligible hot regions | `RAX_JIT_LOG=1` prints each promotion and its result; `RAX_JIT_VERIFY=1` verifies regions; no promotion or fallback counters |
| x86 guest through SMIR on AArch64 host | `smir-jit`, AArch64 host | eligible scalar integer hot regions with selected loads and stores | static admission plus dedicated cross-host tests |
| `rax-user PROGRAM` | Linux or macOS | Linux x86-64 ELF; partial ELF32 i386 compatibility | syscall logging and guest `ptrace` |

The machine runtime schedules online vCPUs according to the
[threading and clock settings](../../reference/command-line.md#scheduling-and-time).
`rax-user` uses software emulation and can run guest threads on separate
host threads. See [Linux thread scheduling](../user-mode/processes.md#threads-and-scheduling).

## Decoder surface

The decoder is structured to recognize the principal x86-64 encoding families:

- legacy prefixes, including address-size override;
- REX and REX2;
- opcode maps and escape bytes;
- ModR/M and SIB addressing;
- RIP-relative addressing;
- VEX2 and VEX3;
- EVEX, including extended maps used by newer vector and APX encodings;
- immediates, displacements, opmask controls, vector lengths, broadcast, rounding, and masking fields where the instruction family consumes them.

A decoder accepting an encoding is only the first layer. Reachable execution, exception behavior, memory effects, feature gating, and differential coverage are separate claims.

## Integer, control, and system execution

The current implementation inventory includes the ordinary integer ALU, carry and overflow chains, shifts and rotates, double shifts, bit test and bit scan/count families, moves and extensions, multiply and divide forms, stack operations, branches, calls, returns, condition-code operations, string operations, and selected BCD instructions.

Important semantic surfaces include:

- arithmetic flag production and lazy materialization;
- `#DE` behavior for divide-by-zero and quotient overflow;
- canonical-address checks;
- privilege checks for control, debug, descriptor-table, and model-specific register operations;
- injection of architectural faults such as `#UD` and `#GP`;
- control-register, debug-register, CPUID, MSR, descriptor-table, XSAVE/XRSTOR, and XCR0 state;
- segment and FS/GS-relative addressing;
- lock and read-modify-write boundaries;
- repeat-prefix string behavior, including bulk paths where applicable.

The interpreter uses lazy flags: arithmetic can retain the operation and operands until a later instruction consumes the relevant RFLAGS bits. Any optimization or native lowerer must preserve not merely the final numeric result but the flags actually observable at every exit and exception boundary.

## Floating point and vector execution

The checked-in high-level inventory covers:

| Family | Current documented surface |
|---|---|
| x87 | D8–DF escapes execute on raw 80-bit extended-precision registers through the data implementation shared by the direct engine and SMIR; precision/rounding control, exception flags, masked responses, and stack faults are modeled |
| SSE–SSE4 | scalar and packed moves, arithmetic, comparisons, shuffles, permutations, conversions, and integer SIMD families |
| AVX / AVX2 | VEX-encoded XMM/YMM forms, integer and floating-point arithmetic, data movement, shuffles, conversions, FMA, BMI-related scalar operations |
| AVX-512 | F, VL, BW, DQ, CD and additional families including FP16, VBMI/VBMI2, IFMA, VNNI, BITALG, VPOPCNTDQ, BF16, VP2INTERSECT, masked operations, opmask state, gather/scatter, and EVEX crypto forms |
| AVX10.1 / 10.2 | selected documented VNNI, IFMA, population-count, byte-manipulation, BF16, min/max, VMPSADBW, and saturating-conversion forms |
| Crypto | AES, SHA, GFNI, carry-less multiplication and newer vector crypto families where reachable |
| APX | REX2, extended GPRs, NDD/NF forms, conditional compare/test, SETZUcc, PUSH2, JMPABS, MOVBE, multiply/divide, and Map 4 work represented in source/tests |

Do not infer “all AVX-512” or “all APX” from a family label. The generated instruction corpus, unimplemented manifests, source inventory tests, and differential target results define the current finite claim. The [APX manifest](../../../tests/generated/x86_64/inventories/apx.txt) is an unfilled placeholder, so its empty list is not evidence of complete APX support. Use the APX tests and differential targets for APX.

In the software CPU, some extensions are off by default and not advertised by CPUID. `rax` and `rax-user` have no option for them, so their encodings raise `#UD`:

- all APX forms;
- the AVX10.2 media dot-product, VMINMAX and saturating-conversion forms;
- AVX-512 VP2INTERSECT;
- the AVX-512 subsets that only Xeon Phi has (ER, PF, 4FMAPS and 4VNNIW);
- the AMD extensions SSE4A, TBM and XOP.

Tests enable them through the CPU API, for example with `X86_64Vcpu::set_apx_enabled`.

The x87 direct wrapper owns availability checks, guest-memory faults,
environment/state images, and RFLAGS updates. Shared data semantics live in
`crates/smir/interpreter/src/interpret/x87/data.rs`; transcendental approximations live in
`crates/smir/interpreter/src/interpret/x87/transcendental.rs`. Raw 80-bit storage does not make
every transcendental result identical to every hardware implementation,
and direct-vs-SMIR agreement is not an independent oracle for their shared code.

Legacy SSE ADD, SUB, MUL, DIV, SQRT, MIN and MAX use the guest MXCSR for binary32/binary64 scalar and packed arithmetic. Rounding, DAZ/FTZ and sticky status are evaluated without changing the host floating-point environment. Source faults precede FP state updates; an unmasked FP exception preserves the destination and faulting RIP. Scalar forms retain the other XMM bits.

The active two-byte decoder and helper entry points share `crates/isa/x86_64/src/execute/simd/fp_arithmetic.rs`, which uses the integer-based FP evaluators shared with SMIR. The fixed-value and fault-order contracts are in `tests/suites/isa/x86_64/simd/sse_fp_contract.rs`.

## Linux user mode and compatibility tasks

The default-off user-mode engine path runs at CPL 3 and translates through
the process address space. `SYSCALL` reports a syscall exit; exceptions and
software interrupts are exported to the Linux personality for signal handling.
The engine supplies Linux-style user GDT entries, including TLS entries 12–14
and the CPU/node entry used by `LSL`.

ELF32 i386 programs run with `CS=0x23` in IA-32e compatibility mode. Their
`INT 0x80` calls reach a separate 32-bit conversion table; `INT 0x80` from
a 64-bit process is still refused with `ENOSYS` after seccomp inspection.
Compatibility code runs in the interpreter and, when hot, in native regions
lifted in 32-bit mode. The 32-bit syscall table remains partial. Outside
64-bit mode, linear address formation wraps to 32 bits after adding the
segment base; this differs from merely truncating an effective offset before
segment-base addition. See
[Linux ABI and loading](../user-mode/linux-abi.md#i386-compatibility-tasks)
for the supported compatibility boundary;
[validation evidence](../../development/testing/user-mode.md#abi-and-loading)
lists its tests.

## Software MMU and interpreter loop

The direct software loop is conceptually:

```text
fetch → decode or decode-cache hit → execute → commit/fault → device/timer polling
```

The current design includes:

- a 4096-entry RIP-indexed decode cache with a mode-sensitive key;
- coherence handling for guest writes to executable code;
- a 4096-entry direct-mapped translation cache over four-level page walks;
- support for 4 KiB, 2 MiB, and 1 GiB mappings in the documented x86 path;
- hierarchical read/write, user/supervisor and NX permissions, rechecked on cached translations;
- atomic accessed/dirty updates and reserved-bit validation, including NX when NXE is clear;
- direct host-pointer access for ordinary RAM where safe;
- fast paths for common ModR/M memory forms;
- page-oriented string-operation acceleration;
- periodic LAPIC/device polling and host yielding;
- a dirty-page journal used to invalidate native regions after self-modifying code.

A decode-cache hit avoids the decode, not the fetch. Every hit fetches the instruction bytes again and compares them with the cached bytes, so fetch faults and remapped pages are seen. Self-modifying code must invalidate both decode and native-region assumptions.

The four-level walker follows guest page tables for every virtual address,
including Linux direct-map addresses. CR0.WP controls supervisor writes to
read-only mappings. The physical-address profile is 48 bits. SMAP, protection
keys and 32-bit paging without PAE are implemented. PAE paging outside long
mode is not: the run ends with `only 64-bit long mode paging is supported`.

## Linux direct boot

The direct x86-64 Linux path loads an uncompressed ELF `vmlinux` or a `bzImage`, with the same code for the software and hardware backends. A `bzImage` boots more slowly on the software backend, because it decompresses itself in the guest. The documented direct-load layout uses:

- kernel physical load near `0x01000000`;
- initrd placed below the top of guest RAM and constrained by image metadata where applicable;
- initial identity mappings for early execution;
- a higher-half kernel mapping near `0xffffffff80000000`;
- a direct-map base near `0xffff888000000000`;
- a minimal 64-bit GDT;
- `CR0.PG`, `CR4.PAE`, and `EFER.LME` configured before transfer to the 64-bit entry point.

The maintained software-boot path is narrower than arbitrary distro kernels. Use the repository’s `make linux` and `make run-linux` flow before diagnosing a custom kernel. CFI/FineIBT configurations and unusual early-boot assumptions may expose unimplemented behavior. The [boot record](linux-boot-busybox.md) names kernels that reached a shell.

See [Linux guests](../../getting-started/linux-guests.md) and [Machines and boot](../machines.md).

## Legacy real-mode and ISO boot

The legacy path contains a small real-mode firmware environment with handlers for selected BIOS services, El Torito catalog processing, and an ATAPI CD-ROM path. It starts a boot image at `0x7c00` and allows the guest to transition through real, protected, and long mode.

TempleOS V5.03 was the integration workload for this path in June 2026. In the current version the software backend stops with a triple fault right after `Loading TempleOS...`. See [Machines and boot](../machines.md#x86-legacy-firmware-and-iso-path). The path does not claim complete PC BIOS compatibility.

## PC device environment

The x86 machine wires the baseline serial/interrupt/timer/storage platform and can attach an optional PCI set. The detailed distinction among “model exists,” “machine wires model,” and “guest driver exercised model” is documented in [Devices](../devices.md).

The current headline boundaries are:

- serial console is the primary display and input surface;
- VGA is not wired into the maintained machine path;
- [VM SMP](../../reference/status-and-limitations.md#vm-smp) includes guest-driven INIT/SIPI and interrupt delivery on the tested PC and hardware-backed paths;
- of the optional PCI devices only NVMe and AHCI [deliver interrupts](../devices.md#interrupts), and none sends MSI;
- a device enumerating is weaker evidence than sustained guest I/O correctness.

## Differential verification

Named x86 comparison targets include:

| Cargo target | Reference | Principal compared state |
|---|---|---|
| `differential` | KVM hardware | GPRs, RIP, selected RFLAGS, XMM state, scratch memory according to the case |
| `x86_64_avx512_kvm_diff` | KVM hardware with required features | ZMM/opmask state, flags, scratch memory |
| `x86_64_evex_qemu_diff` | `qemu-x86_64` | generated EVEX state projection; no case is compared at present |
| `x86_64_apx_map4_qemu_diff` | QEMU when it implements the required APX surface | generated APX Map 4 projection; no case is compared at present |
| `x86_64_unimplemented_qemu_diff` | `qemu-x86_64` | rejection of generated unimplemented cases, and results of implemented VEX opmask, AVX load/broadcast and FP16 COMI instructions; each comparison can skip itself and still pass |
| `diff_fuzz` | KVM plus interpreter/SMIR paths | randomized encodings and selected architectural state |

The three QEMU targets need the `x86_64-suite` feature. Without it they run no tests and pass. The EVEX comparison skips and passes because the CI assembler lacks some of the forms, and because GCC and Clang reject the option `-mvp2intersect` in its oracle build. A pass of the EVEX or APX target is therefore not evidence of a comparison with QEMU. [Native coverage](../../development/repository-migration.md#native-coverage) lists which oracles run in CI.

Additional direct-semantic, crypto known-answer, inventory, boot, and SMIR tests cover different layers. No one target establishes complete architecture equivalence. See [Verification model](../../development/verification.md) and [Test target map](../../development/testing/README.md).

## SMIR and native execution

On x86-64 hosts, the JIT admission surface includes a broad scalar integer core, control flow, eligible memory operations through runtime helpers, and a whitelist of vector/crypto operations gated by host features and guest MXCSR requirements. Calls can be handled through interpreter call-outs so a native region may resume after the callee; runtime environment variables can restore more conservative boundaries.

On AArch64 hosts, the production x86 path is intentionally narrower: scalar integer regions over the ordinary x86 GPR set, with an explicit RFLAGS/PSTATE bridge. They can contain zero-extended 4- and 8-byte loads and 1- to 8-byte stores. Other memory forms, FP/SIMD, APX extended registers, unrepresentable flag contracts, and virtual-temporary requirements cause fallback.

Locked read-modify-write operations and `DIV`/`IDIV` run natively on x86-64 hosts. They return to the interpreter for MMIO, for pages with compiled code, and for a divide by zero or a quotient overflow. On AArch64 hosts the interpreter runs both. Native admission is a per-region decision, not an ISA-wide switch.

See [SMIR and native execution](../smir.md).

## Known limitations and non-claims

- The public project is not a complete PC hypervisor or hardware conformance suite.
- Software Linux boot is validated against a deliberately controlled configuration, not every modern distro kernel.
- A successful KVM test command can still mean the test self-skipped because `/dev/kvm` or a host feature was absent.
- QEMU comparison covers only the projected state and cases that executed.
- APX has no shipping-hardware oracle in this setup; encoding provenance, documentation-derived semantics, and staged QEMU cases must be described separately.
- JIT equality is tested over named cases and can be live-audited on the x86-64 host path; it is not a formal proof over every input state.
- Hardware backends do not expose the same instruction-by-instruction observation model as the software interpreter.
