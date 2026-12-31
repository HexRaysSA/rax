[← Documentation home](../../../README.md)

# x86-64 architecture

x86-64 is the broadest machine target in `rax`. It has a software interpreter, hardware-assisted backends, Linux boot paths, legacy real-mode/ISO boot, the most complete PC device model, differential tests against KVM and QEMU, and native SMIR execution on x86-64 and AArch64 hosts.

That breadth does not make every x86 instruction, machine configuration, or backend equally mature. Treat source and executable inventories as the authority for individual opcodes; treat this page as a map of the implemented surfaces and their validation boundaries.

## Public execution paths

| Path | Host requirement | Guest use | Observability |
|---|---|---|---|
| `--arch x86-64 --backend emulator` | supported 64-bit Unix host | direct Linux boot, bare machine work, legacy ISO path, real-firmware PC (`--bios`, e.g. SeaBIOS) | interpreter trace, [execution recordings](../../operations/observability.md#execution-recordings), GDB, profiling, instruction-count snapshots, optional JIT |
| `--arch x86-64 --backend kvm` | Linux/x86-64 with usable `/dev/kvm` | Linux and KVM-backed machine execution | hardware exits and device events; not per-instruction interpreter observation |
| `--arch x86-64 --backend hvf` | supported macOS/x86 host and HVF build | hardware-assisted x86 guest path | backend-dependent; not the software step loop |
| x86 guest through SMIR on x86-64 host | `smir-jit`, Unix or Windows host | eligible hot regions | `RAX_JIT_LOG=1` prints each promotion and its result; `RAX_JIT_VERIFY=1` verifies regions; `RAX_JIT_STATS=1` counts native, handed-over and interpreted instructions |
| x86 guest through SMIR on AArch64 host | `smir-jit`, AArch64 host | hot regions of any instructions except `HLT` | `RAX_JIT_LOG=1` prints each promotion and its result; `RAX_JIT_VERIFY=1` verifies regions; `RAX_JIT_STATS=1` counts native, handed-over and interpreted instructions |
| `rax-user PROGRAM` | Linux or macOS; also Windows for PE programs | Linux x86-64 ELF; partial ELF32 i386 compatibility; x64 and x86 Windows PE; x86-64 Mach-O on macOS | syscall logging, `--trace`, `--mem-trace`, `--record`, `--gdb` and guest `ptrace` |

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

The interpreter and the SMIR lifter follow the same rules for the register fields of VEX and EVEX ([`register_fields.rs`](../../../crates/isa/x86_64/model/src/simd/register_fields.rs), Intel SDM Vol. 2, Table 2-41). A `vvvv` field without an operand has to hold 1111b, and `EVEX.R` and `EVEX.R'` cannot extend an opmask register. With APX in 64-bit mode, `EVEX.R'`, `EVEX.B4` and `EVEX.X4` select R16 to R31 as general register, base and index of vector instructions. Other values raise `#UD`.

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
- repeat-prefix string behavior, including bulk paths where applicable;
- far transfers, call gates, interrupt gates and task switches of 16-bit and 32-bit protected mode;
- virtual-8086 mode.

A selector in real mode and in virtual-8086 mode is a paragraph number. [`privilege.rs`](../../../crates/isa/x86_64/src/privilege.rs) derives the privilege level from the hidden part of CS, which is 0 in real mode and 3 in virtual-8086 mode. In virtual-8086 mode, `CLI`, `STI`, `PUSHF`, `POPF`, `INT n` and `IRET` depend on IOPL and the virtual-mode extensions (CR4.VME), and port I/O always depends on the permission bitmap of the task. `INT n` goes through the redirection bitmap of the task, if CR4.VME is set. A guest cannot set CR4.VME, because `CPUID` does not report the extensions, but a host that loads the register state can. The `#GP(0)` for an instruction that starts with VIF and VIP set is not implemented. All other interrupts and exceptions enter protected mode at CPL 0 with the data segment registers on the new stack, and an `IRET` at CPL 0 returns ([Intel SDM Vol. 3B, chapter 22](../../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)). Native code translates both modes as 16-bit code.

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

CPUID does not report AVX10 (leaf 7, subleaf 1, EDX bit 19 is clear). The BF16 arithmetic of AVX10.2, such as `VADDBF16`, is not implemented and always raises `#UD`, as on a processor without AVX10.2.

The x87 direct wrapper owns availability checks, guest-memory faults,
environment/state images, and RFLAGS updates. Shared data semantics live in
`crates/smir/interpreter/src/interpret/x87/data.rs`; transcendental approximations live in
`crates/smir/interpreter/src/interpret/x87/transcendental.rs`. Raw 80-bit storage does not make
every transcendental result identical to every hardware implementation,
and direct-vs-SMIR agreement is not an independent oracle for their shared code.
`cpu/jit/tests/x87_data.rs` compares the other operations with the FPU of an
x86-64 host. ES and B follow the exception flags and their masks after every
instruction that loads or changes FCW or FSW, as an [Intel processor does](../../development/hvf-mmio-x87-control.md).

Legacy, VEX and EVEX instructions that read or change MXCSR follow its rounding, DAZ and FTZ modes and the static rounding of EVEX, record every exception flag, and raise `#XM` before they change a register. A fault of the memory operand comes first. The direct CPU has three ways to execute them, and none changes the floating-point environment of the host:

- [Host arithmetic](../../../crates/isa/x86_64/src/execute/simd/ordinary/mod.rs) executes most of them. It needs operands and results that are zero or normal, rounding to nearest, and no change of MXCSR. If one of these conditions does not hold, it changes nothing and one of the other two executes the instruction. FP16 arithmetic, complex products, comparisons and `VRNDSCALE` [compute in binary32](../../../crates/isa/x86_64/model/src/simd/ordinary/format.rs) and then round to binary16.
- [`fp_arithmetic.rs`](../../../crates/isa/x86_64/src/execute/simd/fp_arithmetic.rs) contains legacy SSE ADD, SUB, MUL, DIV, SQRT, MIN and MAX with the integer-based evaluators of SMIR. `tests/suites/isa/x86_64/simd/sse_fp_contract.rs` tests fixed values and the order of faults.
- [The SMIR operations of the instruction](../../../crates/isa/x86_64/src/execute/simd/lifted/mod.rs) execute all others except `VCVTPS2PH`, whose handlers use the [conversion](../../../crates/isa/x86_64/model/src/simd/f16c.rs) that they share with HVF.

An EVEX instruction with a masked memory operand accesses only the elements that the mask selects. The others neither fault nor reach a device. If the operand is completely in RAM, the instruction runs in its handler, and otherwise through its SMIR operations. Instructions of the exception classes without fault suppression (E4NF, E5NF and E6NF in the Intel SDM, Vol. 2A, table 2-45), such as shuffles, `VPCONFLICT` and `VEXTRACTF32X4`, need the complete operand to be accessible. A masked extraction to memory checks that it could write the complete operand and then writes only the selected elements, in the interpreter and in native code. No other access of the instruction touches the operand.

Vector moves to memory [write everything or nothing](../../../crates/isa/x86_64/src/execute/simd/vector_memory.rs) when one page of the operand faults. Masked moves check only the pages of selected elements. `MASKMOVDQU` and `MASKMOVQ` write the selected bytes in front of the one that faults. The Intel SDM permits both (Vol. 3A, section 10.1.1). On an x86-64 host, native code of every code size writes the bytes of these two instructions [with ordinary stores](../../../crates/smir/x86_64/src/lower/jit/masked_bytes.rs) if the operand is in one page of RAM. It does not use the non-temporal stores of the host instruction, which would evict the cache line.

Gathers and scatters access their elements from the lowest to the highest. A fault keeps what the elements in front of it did and clears their mask, so that the instruction continues there when it restarts. A [VEX gather](../../../crates/isa/x86_64/src/decode/dispatch/vex/gather.rs) raises `#UD` if its destination, index and mask are not three different registers.

CR0.EM, CR0.TS, CR4.OSFXSR, CR4.OSXSAVE and XCR0 [decide which registers a vector instruction may use](../../../crates/isa/x86_64/src/decode/forms/vector_state/mod.rs). An instruction that they stop raises `#UD` or `#NM`. In the CPUs of a VM, they always apply. A CPU that a program creates through the library ignores CR4.OSFXSR, CR4.OSXSAVE and XCR0 until `X86_64Vcpu::set_vector_enable_checks` turns them on.

Legacy SSE instructions with a 16-byte memory operand raise `#GP(0)` if the operand is misaligned. The [table of alignment requirements](../../../crates/isa/x86_64/model/src/simd/alignment.rs) lists them. The VEX and EVEX forms of the aligned and non-temporal moves, such as `VMOVAPS` and `VMOVNTDQ`, need an operand that is aligned to its own size. Unaligned moves such as `MOVUPS`, `MOVDQU` and `LDDQU`, the string comparisons of SSE4.2 and the VEX and EVEX forms of the other instructions accept any address. Native code makes the same check.

Data accesses at CPL 3 raise `#AC(0)` if CR0.AM and EFLAGS.AC are set and an operand of 2, 4 or 8 bytes is misaligned (Intel SDM Vol. 3A, Interrupt 17). This includes the stack, both operands of string instructions, bit strings, far pointers (their offset), descriptor table images, x87 operands and the element of a broadcast. Vector operands, operands of 16 or more bytes and the elements of gathers and scatters have no such check: "This instruction does not perform AC checks" (Vol. 2C, `VPGATHERDD` and the other gathers and scatters). Accesses to descriptors and task states are not data accesses of the program and have none either. If both `#AC` and `#PF` are possible, `#AC` is raised, because the SDM leaves their order open. Native code that was compiled for these controls does the check itself, or leaves the unaligned access to the interpreter.

An operand can start below the end of the address space and continue at its start: at 4 GiB outside 64-bit mode, and at 2^64 in 64-bit mode. Both parts are translated on their own, for every instruction with a memory operand.

`FXSAVE`, `FXRSTOR` and the `XSAVE` family check all pages of their area before they change memory or registers. An area that is not aligned to 16 or 64 bytes raises `#GP(0)`. Outside 64-bit mode they transfer only the first eight XMM, YMM and ZMM registers, and leave the others and their locations in memory unchanged (Intel SDM Vol. 1, sections 10.5.1.2 and 13.13). R16 to R31 have no such rule. In plain RAM, each of these groups of registers is [one block](../../../crates/isa/x86_64/src/cpu/memory_access.rs), so its pages are looked up once and the other CPUs learn of one store.

`XGETBV` with `ECX = 1` returns the components that XCR0 enables and whose state is not the [initial one](../../../crates/isa/x86_64/src/decode/dispatch/twobyte/xsave.rs) (Intel SDM Vol. 1, section 13.6). The contents of empty x87 registers count as well. If only MXCSR differs from its reset value, `XGETBV` reports the SSE component, but `XSAVE` and `XSAVEOPT` do not. MMX registers are separate from the x87 registers in RAX: no instruction above saves them, and they do not count as in use.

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
- a 4096-entry direct-mapped translation cache over four-level page walks, whose global pages (CR4.PGE) stay valid when CR3 is loaded, and from which `INVLPG` removes one page;
- support for 4 KiB, 2 MiB, and 1 GiB mappings in the documented x86 path;
- hierarchical read/write, user/supervisor and NX permissions, rechecked on cached translations (permission denials evict the cached TLB entry and re-walk guest page tables so in-place permission relaxations without `INVLPG` follow Intel SDM Vol. 3A §4.10.4.3);
- atomic accessed/dirty updates and reserved-bit validation, including NX when NXE is clear;
- direct host-pointer access for ordinary RAM where safe;
- fast paths for common ModR/M memory forms;
- page-oriented string-operation acceleration;
- periodic LAPIC/device polling and host yielding;
- a dirty-page journal used to invalidate native regions after self-modifying code.

A decode-cache hit avoids the decode, not the fetch. Every hit fetches the instruction bytes again and compares them with the cached bytes, so fetch faults and remapped pages are seen. Self-modifying code must invalidate both decode and native-region assumptions. Native regions are dropped after a write to their page by any vCPU and through any of its mappings, and when a changed page table gives their address another frame. For stores that no CPU or device has made, see [regions on an AArch64 host](../smir.md#x86-guest-on-aarch64-host).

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

## Legacy real-mode, ISO, and real-firmware PC boot

The legacy ISO path contains a small real-mode firmware environment with handlers for selected BIOS services, El Torito catalog processing, and an ATAPI CD-ROM path. It starts a boot image at `0x7c00` and allows the guest to transition through real, protected, and long mode.

TempleOS V5.03 was the integration workload for this path in June 2026. In the current version the software backend stops with a triple fault right after `Loading TempleOS...`. See [Machines and boot](../machines.md#x86-legacy-firmware-and-iso-path). The path does not claim complete PC BIOS compatibility.

For unmodified legacy PC firmware, `--arch x86-64 --backend emulator --bios <ROM>` boots from the architectural reset vector (`0xFFFF_FFF0`) on an i440FX + PIIX3/PIIX4 + StdVGA platform with PAM shadowing, A20 masking, `fw_cfg` DMA ACPI tables, IDE BMDMA, PIIX4 ACPI PM, deterministic CPUID cache topology (Leaf 4, Leaf 2 `0xFF`, Leaf `0x80000006`), and fixed/variable MTRR MSRs. See [x86 real-firmware PC machine](../machines.md#x86-real-firmware-pc-machine---bios).

## PC device environment

The x86 machine wires the baseline serial/interrupt/timer/storage platform and can attach an optional PCI set. In `--bios` mode it wires the canonical QEMU `pc` chipset (`00:00.0` i440FX, `00:01.0/.1/.3` PIIX3/PIIX4, `00:02.0` StdVGA). The detailed distinction among “model exists,” “machine wires model,” and “guest driver exercised model” is documented in [Devices](../devices.md).

The current headline boundaries are:

- serial console is the primary display and input surface;
- VGA is wired only in `--bios` mode as a headless `00:02.0` StdVGA device (registers, VBE DISPI, legacy aperture, and 16 MiB LFB without a host window); legacy direct-kernel and El Torito launches do not wire VGA;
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

The Intel SDM leaves some results to the processor, such as which of several NaNs `DPPS` returns. The interpreter then follows Intel processors, and the KVM comparison accepts the results of AMD processors as well. Native code on x86-64 hosts contains the instruction itself and returns the result of the host.

Additional direct-semantic, crypto known-answer, inventory, boot, and SMIR tests cover different layers. No one target establishes complete architecture equivalence. See [Verification model](../../development/verification.md) and [Test target map](../../development/testing/README.md).

## SMIR and native execution

On x86-64 hosts, [regions](../smir.md#x86-guest-on-x86-64-host) contain every instruction that hot code reaches in 64-bit, 32-bit, 16-bit and virtual-8086 mode, except `HLT` and those that a function of the runtime executes between two regions: `INS`, `OUTS`, `SYSCALL`, `SYSRET`, `SYSENTER`, `SYSEXIT`, `IRET`, software interrupts, and far transfers outside of 64-bit code. Native code goes on after them. Integer, memory, `LOCK`, string, control-flow, vector and most x87 instructions are host code. So are `CLI`, `STI`, `CLAC`, `STAC`, `SWAPGS`, `PUSHFQ` and `POPFQ` in 64-bit code, and `LDMXCSR` and `STMXCSR`. Most other system instructions and the x87 instructions with an unmasked exception call helpers. Loads of segment and descriptor table registers outside of 64-bit code call their functions of the interpreter within the region. On a processor with AVX2, EVEX instructions run as VEX instructions or call a helper; a processor with AVX-512 executes them itself where that is faster. Calls, returns and branches continue in the next region [without a return to the run loop](../smir.md#x86-guest-on-x86-64-host).

On AArch64 hosts, [regions](../smir.md#x86-guest-on-aarch64-host) contain every instruction except `HLT` that hot code reaches in 64-bit, 32-bit, 16-bit and virtual-8086 mode. Integer, memory, `LOCK`, `DIV`/`IDIV`, string and control-flow instructions, also with APX registers, are AArch64 code. So are the system instructions that kernels use most, such as `SYSCALL`, `SYSRETQ`, `IRETQ`, `CLI`, `STI`, `STAC`, `CLAC`, `SWAPGS` and reads of control registers. Page faults and long copies run in functions of the runtime, and native code goes on after them. The other system instructions call their functions of the interpreter within the region.

They also contain [vector, floating-point, MMX and x87 instructions](../smir.md#vector-floating-point-mmx-and-x87-instructions) with all their memory forms. Most of them have inline AArch64 code. The others, and operands for which AArch64 gives a different result, call a helper that executes the instruction in the SMIR interpreter without leaving the region.

Locked read-modify-write operations and `DIV`/`IDIV` run natively on both hosts. They return to the interpreter for MMIO, for pages with compiled code, and for a divide by zero or a quotient overflow. On AArch64 hosts, the interpreter also executes 64-bit divisions whose dividend needs more than 64 bits.
See [SMIR and native execution](../smir.md).

## Known limitations and non-claims

- The public project is not a complete PC hypervisor or hardware conformance suite.
- Software Linux boot is validated against a deliberately controlled configuration, not every modern distro kernel.
- A successful KVM test command can still mean the test self-skipped because `/dev/kvm` or a host feature was absent.
- QEMU comparison covers only the projected state and cases that executed.
- APX has no shipping-hardware oracle in this setup; encoding provenance, documentation-derived semantics, and staged QEMU cases must be described separately.
- JIT equality is tested over named cases and can be live-audited with `RAX_JIT_VERIFY`; it is not a formal proof over every input state.
- Hardware backends do not expose the same instruction-by-instruction observation model as the software interpreter.
