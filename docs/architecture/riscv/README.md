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

Overflow and tininess are both decided on the result rounded with an unbounded exponent: a result that rounds to the largest number raises no overflow, and a tiny one that becomes the smallest normal number raises an underflow. [Unit tests](../../../crates/isa/riscv/model/src/float/tests.rs) compare sums, products, quotients and narrowing conversions next to these limits with the definitions of IEEE 754.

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

On an x86-64 or AArch64 host,
`cargo test -p rax-isa-riscv --features smir-jit --test native_lowering`
compares single instructions, short sequences and random loops in native regions
with direct execution. The operands are boundary values and seeded random numbers.
`RAX_RISCV_NATIVE_CASES=n` runs `n` times as many cases, and
`RAX_RISCV_NATIVE_SEED=n` chooses other random operands and loops. The ignored test
`measure_kernels` times a scalar, an FP and a vector loop, and
`measure_instructions` single instructions. `RAX_RISCV_WORDS` replaces those by its own sequences, which are
separated by spaces and consist of hexadecimal instruction words separated by
commas. `RAX_RISCV_CENSUS=1` with `--lib -- census --nocapture` prints every
instruction that is not entirely generated code. The `native_lowering` tests also
run with `RAX_JIT_VERIFY=1`. The unit tests of the census and those that count
regions and calls need the variable unset, because verification divides regions
and turns the inline TLB off.

## SMIR and native execution

The RISC-V lifter covers scalar, floating-point, vector, bit-manipulation/crypto, and CSR-related operations represented in the user-mode core. The `riscv64` machine, the GSC board and `rax-user` use one [region compiler and runtime](../../../crates/isa/riscv/src/jit/mod.rs), for RV32 and RV64, on x86-64 and AArch64 hosts.

A region is the code reachable from an entry PC through direct jumps and branches, up to 512 instructions in blocks of at most 32. It is compiled at the 16th arrival at that PC, or at the first one while the hart has no regions. An arrival counts only an eighth when a native burst ended at its budget and the guest has not reached another region since. After 65536 instructions a burst therefore ends at the next jump to another region, where native execution continues without an interpreted instruction. To compile little code that is not needed, a region leaves out two things:

- The side of a branch that the hart [has not executed](../../../crates/isa/riscv/src/jit/executed.rs), if it has executed the other one. When the hart gets there often, that code becomes a region of its own.
- Called procedures of more than 32 instructions. They have regions that all their callers share, and the call and the return go through the table of regions without leaving native code. The hart notes about every 8192 instructions which region it is in. After 32 such samples, a region is compiled again with all its procedures. If the hart usually left it for another region within 512 instructions, the new one has up to 1024 instructions instead of 512.

A few hundred long vector instructions can need more code than an AArch64 conditional branch reaches (1 MiB), or a larger frame than native code has. The hart then compiles the region with half as many instructions, and again until the code fits.

A region also contains the usual targets of a call through a pointer and of a jump through a table. The hart counts where the interpreter goes from each such jump. Up to six targets that each have at least a sixteenth of the count, and at least half of it together, become part of the region, and generated code compares the target of the jump with them. When native code returns because such a jump left its region, the hart counts that target too, and the second compilation of the region uses both counts.

Each instruction runs in one of these ways:

| Class | Instructions |
|---|---|
| Generated code | integer, multiply and divide, bit manipulation, scalar cryptography, FP operations, `cbo.zero` and scalar loads, stores and AMOs through an inline TLB, `LR` with its `SC`, FP and vector CSR accesses, the counters and the privileged CSRs listed below, `FENCE`, cache-block management on harts without Sv39, which has no effect there, jumps and branches, `ECALL` and trap returns under the conditions below, `FENCE.I` and the instruction-cache instructions of T-Head while no code has changed, `SFENCE.W.INVAL`, `SFENCE.INVAL.IR` and the fences of the hypervisor extension, `PAUSE`, `WRS.NTO` and `WRS.STO`, vendor extension instructions, vector instructions whose `vtype` is known |
| Helper | accesses that miss the TLB, `SFENCE.VMA`, `SINVAL.VMA` and `th.sfence.vmas`, an `LR` without its `SC` in the region, an `SC` without its `LR` while the hart has a reservation, and vector loads and stores that fault, with an exact `vstart` |
| Runtime | other CSR accesses, `FENCE.I` after a change of code, other trap returns and calls that the guest handles, every 64th `PAUSE`, `WRS.NTO` or `WRS.STO` of a long wait loop, cache-block management and Zcmt table jumps on harts with Sv39, and encodings that raise an illegal-instruction exception, such as quad precision |
| Exit | an `ECALL` that the embedder handles, `EBREAK`, `WFI` and Hazard3 `h3.block` |

Vector instructions use the 128-bit registers of the host. The common length `VLMAX` has the shortest code. With a mask, the bits of `v0` select the lanes of the results. Shorter lengths use other code that computes the same registers and merges the active elements. Integer division, `vcompress`, and the loads and stores without a form for whole registers run as a [loop over the elements](../../../crates/smir/src/lower/cross/riscv/engine/vector_loop.rs) in generated code, among them masked strided accesses and segments with a stride or indices. An unmasked access to consecutive elements that crosses a page looks up the pages of its active elements and copies the bytes, also if an element lies in both. Other accesses that cross a page run as such a loop, which looks up each field of a segment that lies in two pages. An element that itself lies in two pages moves in single bytes after both have been looked up. While `frm` is `rmm`, FP arithmetic is [another such loop](../../../crates/smir/src/lower/cross/riscv/engine/vector_elements.rs) with the scalar operations described below. `vfncvt.rod.f.f.w` to binary16 converts the elements of a register with integer operations if one of them is a NaN, an infinity, too large for binary16 or below its normal numbers.

An x86-64 host without AVX2, FMA or F16C executes vector instructions with [legacy instructions up to SSE4.2](../smir.md#x86-64-hosts-without-avx2-fma-or-f16c), and one without AES-NI or PCLMULQDQ the AES and `clmul` instructions. One without SSE4.2 uses the helper for most vector instructions, and for `clmul`, `xperm` and AES instructions. One without CMPXCHG16B uses it for `amocas.q`. Scalar FP instructions need no extension of either host: integers compute the results for which the host has no instruction, as described below.

Accesses of a block at constant distances from one register [share a lookup](../../../crates/smir/src/lower/cross/riscv/engine/runs.rs) in the inline TLB. An innermost loop whose addresses change by at most 256 bytes in each iteration has a [second copy](../../../crates/smir/src/lower/cross/riscv/engine/page_loops/mod.rs) whose accesses need no lookup. A guard in front of it looks up the pages and computes in how many iterations every access stays in its page. The first copy performs the accesses that cross a page or miss the TLB.

An `SC` that follows its `LR` without another memory access in between is a [compare-and-swap of the host](../../../crates/smir/src/lower/cross/riscv/engine/reservations.rs) with the value that `LR` loaded. If another access, the guard of a loop with a second copy or an exit comes first, the runtime makes the reservation at that point, provided that memory still has the value. An `SC` without its `LR`, with which kernels end the reservation of the code that a trap interrupted, fails in generated code if the hart has no reservation and the page has a translation for stores.

The status register of the host [collects the exception flags of the guest](../../../crates/smir/src/lower/cross/riscv/engine/environment.rs) from the first FP operation until native code returns to the runtime. A read of `fcsr` or `fflags`, an instruction that the runtime executes and that return add them to `fcsr`. Inactive elements of vector instructions are replaced by numbers that raise no flag. The two hosts differ from RISC-V in one point each:

- AArch64 detects an underflow before rounding. If a result is the smallest normal number and the host reports an underflow, generated code repeats the operation with an operand of twice the size. The size of that result shows whether RISC-V has an underflow. For vectors it [does so in all lanes](../../../crates/smir/src/lower/cross/riscv/engine/vector_underflow.rs) with such a result.
- x86-64 returns another NaN and other results for conversions out of range. Generated code [replaces them](../../../crates/smir/src/lower/cross/riscv/x86_64/host/special.rs) outside of the usual path.

A write to `frm` changes only `fcsr`. The host changes its rounding mode before the next operation that depends on it, and conversions to integers and rounding to integral values name the mode in the host instruction. The hosts have no mode for `rmm`. A region keeps running in this mode and in a reserved one, while the host rounds to nearest. In a reserved mode, only the operations that depend on the mode use the helper, which raises the exception.

An arithmetic instruction that names the mode `rtz`, `rdn`, `rup` or `rmm`, and one that takes `rmm` from `frm`, runs [without a change of the host's mode](../../../crates/smir/src/lower/cross/riscv/engine/directed.rs). Generated code rounds to nearest, computes the error of the result exactly, and takes the neighbor of the result if the mode requires it. Exact results, zeros, infinities and NaNs need no correction. Results of binary16 and binary32 outside of the normal range are rounded from the binary64 result.

[Integers compute](../../../crates/smir/src/lower/cross/riscv/engine/significand.rs) the results for which this does not work. Generated code takes the operands apart, computes a significand of 63 bits whose lowest one records dropped digits, rounds it once and adds the flags to `fcsr`. The host can round in any mode. This serves:

- instructions that name a mode, also `rne`, while `frm` is `rtz`, `rdn` or `rup`, unless the host instruction can name the mode;
- results of binary16 and binary32 in the last unit below the smallest normal number, and in the last unit below the first power of two that the format cannot represent, where the mode decides about the underflow or the overflow;
- products, quotients and roots of binary64 numbers below 2^-400 or from 2^501, and sums from 2^1022, in a mode that the host does not use;
- fused operations on binary64 numbers and conversions of 64-bit integers to them in such a mode;
- all fused operations on a host without FMA, and arithmetic with binary16 results on one without F16C or FEAT_FP16.

[Similar sequences](../../../crates/smir/src/lower/cross/riscv/engine/integral.rs) round to integral values and convert to integers on an x86-64 host without SSE4.1. A result takes 2 to 7 ns on an Apple M4 Max, also translated by Rosetta. The helper takes 8 to 95 ns, and changing the rounding mode of the host twice took 20 to 50 ns.

Generated code [accesses these CSRs in the hart](../../../crates/isa/riscv/src/jit/csr.rs): `mscratch`, `mepc`, `mcause`, `mtval`, `mtvec`, `mcounteren`, `mstatus`, `mie`, `mip` and their supervisor counterparts, `medeleg`, `mideleg` and `satp`. It reads `mhartid`, `mvendorid`, `marchid`, `mimpid`, `misa`, `mtinst` and `mtval2`. The runtime executes the access when the privilege is missing, when `TVM` protects `satp`, when a write to `mstatus` or `sstatus` changes `MPRV`, `MXR` or a field without a function in the hart, and when a write that can enable an interrupt finds one pending. It also executes a write that changes `MPP` to its reserved value or while `MPRV` is set. A write that changes `SUM` switches to the inline TLB for the other value.

`ECALL`, `SRET` and `MRET` [change the mode](../../../crates/smir/src/lower/cross/riscv/engine/modes.rs) in generated code. The change switches to the inline TLB, the address space of instructions and the readable counters of the entered mode. The runtime executes the instruction if a trap return finds an enabled interrupt pending, if `MPRV` is set in machine mode, or if the embedder handles the calls.

A write to `satp` switches between address spaces in the same way. The hart has [a table](../../../crates/smir/src/abi/riscv/address_space.rs) of the last 64 values of `satp`, by the address space identifier or, without one, by the page of the root table. An entry has the inline TLBs of user and supervisor mode and the number under which exits find the regions of the address space. A value that is not in the table goes through the runtime. Regions in global pages have one number for all address spaces, so a kernel finds its own code after every switch. User code of different programs at the same address does not displace each other from the table of regions, because `satp` is part of its position there. The example `instruction_time` [measures](../../operations/performance.md) an environment call to a kernel that returns to another task in its own address space: 12 ns with 2 tasks and 17 ns with 32 on an AArch64 host, and 8 ns without the switch.

A read of `cycle` or `instret` adds the retirement count of the native code to the value at its entry. `time` is a load from the hart in a process, whose time advances between slices, and a call of the platform's clock in a machine. If `mcounteren` or `scounteren` forbids the read, the runtime raises the exception.

For an instruction in the row "Runtime", native code calls [one function](../../../crates/isa/riscv/src/jit/helpers.rs). It executes the instruction, which the compiler has decoded, as the interpreter does after its fetch. The region passes on only the registers that the instruction can use. It then continues with the next instruction. If the instruction changed the control flow, the privilege or the translation, or if it is illegal and the hart delivers its traps itself, native code continues in the region at the new PC. It returns to the runtime when an interrupt has become pending or the code has changed. The [census tests](../../../crates/isa/riscv/src/jit/tests/census.rs) classify every mnemonic of the decoder and require that no region refuses one and that the interpreter fetches none.

Regions run in machine, supervisor and user mode, with and without Sv39:

- The inline TLB holds separate entries for loads and stores, and for each combination of effective privilege, `SUM`, `MXR` and `satp`. It keeps those of 64 address spaces.
- `SFENCE.VMA` and `SINVAL.VMA` drop the entries of the address or, without one, of the address space identifier that they name. With an identifier, the entries of global pages stay, as the privileged specification allows. With neither operand they drop everything that comes from page tables. They are one short function of the runtime, and native code goes on in the same region unless the fence covers its page. `HFENCE.GVMA` and `HINVAL.GVMA` drop nothing, because the hart has no second translation stage.
- `FENCE.I` compares a counter of the memory with its value at the last check. The memory counts the writes to pages with compiled code by anybody but the hart itself, whose stores already take effect at once. Only after such a write, or for code in pages whose writes the memory does not report, do the regions compare their bytes again.
- Regions are found by the virtual and the physical address of their entry. The compiler reads ahead only in pages that the guest has accessed, so it sets no accessed bit and gives no page of a process its memory. A translation fence that covers the page of a region makes it check its mappings again. A store that changes compiled instructions takes effect before the next instruction, as in the interpreter.
- An SBI remote fence returns after every target hart has left the native or interpreted step that can have used an older translation or instruction.
- A region that contains a procedure and its callers returns inside native code. It compares the return address with the addresses after those calls. All other jumps out of a region search [a table](../../../crates/isa/riscv/src/jit/chains.rs) of 4096 positions, which bits 12:1 of the PC select. If two regions have the same position, one of them is in the next entry. Native code asks the runtime for a region that is not in the table and enters it, if the hart has one. The host registers of the caller are saved once for all these regions.
- Fences continue in the region at the next PC. Trap returns, environment calls and illegal instructions that the guest handles itself continue in the region at the new PC. Other traps leave native code. When the caller asks for whole time slices, the hart enters the region of the handler without returning to the machine.
- A scalar load or store of a device and a store to `tohost` call [the platform](../../../crates/backend/emulator/src/riscv/platform/access.rs) from the region. The device sees the exact retirement count and PC, and the interrupt lines of the hart are up to date before the next instruction. Native code [goes on behind the access](../../../crates/isa/riscv/src/jit/devices.rs), unless the access raised an interrupt that the hart takes, needs the machine, or changed compiled code. Before the other instructions that reach a device, such as AMOs, `LR`, `SC`, vector accesses, `cm.push` and accesses that cross a page, and before a store that changes compiled code, native code leaves. A function of the runtime executes the instruction as the compiler has decoded it, without a fetch, and native code goes on in the same slice. An access that the machine has to see before the next instruction, such as a character for the UART, ends the slice. This also holds if the instruction then faults, for example a vector store that reaches the UART with its first element, so the slice ends before the handler. A slice of `run`, `step_insns` or `continue_insns` keeps the time of the retired-instruction clock at which it started, because their caller publishes the retirement. A read of `time` stays in the region and gets the value for the exact retirement count.
- A native slice ends before the instruction at which the retired-instruction clock raises the timer interrupt. With the wall clock it ends after at most 32768 instructions. Interrupts of other harts, checkpoint requests and stops end it at the next loop iteration or region, and in the second copy of a loop after at most 1024 iterations. The interpreter executes the last instructions of a [turn](../../development/execution-coordinator.md) if they are fewer than those of the next block, and the single steps of a debugger.
- Vector instructions without a `vsetvli` in the same region are compiled for the `vtype` at the entry of the region. A region that is entered with another value four times is compiled again, and after four such compilations for any value.

Several harts of a machine, or threads of a process, share memory and code:

- Their stores and AMOs go directly to RAM, as with one hart, except on pages with a recent reservation. A pair that runs as a compare-and-swap reserves nothing. The first other `LR` to a page [takes the page from the other harts](../../../crates/memory/src/reservations/processors.rs) and waits until none of them uses its pointer any more. Every store to the page then goes through a helper that cancels the reservations it hits. After many stores without a new reservation, the page can be stored to directly again.
- Pages with compiled instructions also report their stores. No other page does, so ordinary data next to code pages costs nothing.
- [Compiled code](../../../crates/isa/riscv/src/jit/shared.rs) depends on the PC, the instruction bytes and the configuration of the hart. A hart that reaches a region the second time takes the code that another hart, thread or process of the same RAX process compiled for the same bytes.
- Generated code counts `PAUSE`, `WRS.NTO` and `WRS.STO`. After 64 of them that are at most 64 instructions apart, the hart gives its host thread away, so that the hart that holds the lock can run when there are fewer host CPUs than harts.
- The harts sample `time` and their interrupt lines without a lock.

On the GSC board, native code also ends at the PCs at which the board's hooks act.

An instruction that raises an exception leaves the registers and memory as the interpreter does. `RAX_JIT_VERIFY=1` compares every region with the interpreter while it runs; see [environment variables](../../reference/environment-variables.md#rax_jit_verify).

## Known limitations and non-claims

- “RVV 1.0 coverage” refers to implemented and tested instruction behavior, not every OS/privilege/memory-system interaction.
- A JIT-enabled build does not mean that every RISC-V instruction has generated code. The table above lists those that use a helper or the runtime.
- Profile names should not be treated as certification labels without a generated mandatory-extension audit.
