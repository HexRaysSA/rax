[← Documentation home](../../../README.md)

# eBPF and Solana SBPF architecture

The eBPF path in `rax` implements instruction decoding, canonical disassembly, direct software interpretation (`EbpfCpu`), segmented virtual-memory mapping (`SbpfMemoryMapping`), `VCpu` emulation (`EbpfVcpu`), SMIR lifting (`EbpfLifter`), [native execution](#native-execution) (`EbpfJit`), and stateless oracle analysis across both **IETF RFC 9669 / Linux kernel eBPF (v1–v4)** and **Solana Bytecode Format (`SBPF` V0–V4)**.

## Supported dialects and byte order

The [direct interpreter](../../../crates/isa/ebpf/src/) and [SMIR lifter](../../../crates/smir/src/lift/ebpf/)
share the [instruction model](../../../crates/isa/ebpf/model/src/). The model defines
two dialect families:

- **`EbpfDialect::Rfc9669`** — IETF RFC 9669 / Linux kernel v1–v4 (`Endian::Little` and `Endian::Big`), including:
  - 64-bit (`ALU64`) and 32-bit (`ALU32`) arithmetic/logic, `MOVSX` (8/16/32-bit sign-extending moves), `SDIV`/`SMOD` (`offset == 1`), and `BPF_END` (`TO_LE`, `TO_BE`, `BSWAP16/32/64`);
  - 64-bit (`JMP`) and 32-bit (`JMP32`) conditional branches, `JA` (`0x05`), `JA32` (`0x06`), static helper calls (`src_reg == 0`), BPF-to-BPF pseudo calls (`src_reg == 1`), and helper calls by BTF ID (`src_reg == 2`), which run a handler registered with `EbpfCpu::register_btf_helper` or exit to the host (`EbpfExit::BtfHelper`; in SMIR an `ExitReason::Syscall` whose key `EbpfHelperKey::from_smir` decodes as `Btf`) in a namespace separate from static IDs;
  - `LDDW` (`0x18`) 128-bit wide loads with every RFC 9669 Table 12 subtype: the constant (0x0), `code_addr` (0x4, the instruction `imm + 1` slots after the LDDW, as the Linux verifier resolves it), and the platform objects bound in `EbpfConfig::platform` / `EbpfLifter::platform` (`EbpfPlatform`: `map_by_fd` 0x1, `map_val` + signed `next_imm` 0x2, `var_addr` 0x3, `map_by_idx` 0x5, 0x6); an unbound object traps with `UnsupportedPseudoLoad` before any state change;
  - unsigned (`LDX_MEM`) and sign-extending (`LDX_MEMSX`) loads, `ST_MEM`, `STX_MEM`, and `BPF_ATOMIC` (`ADD`, `OR`, `AND`, `XOR` with/without `FETCH`, `XCHG`, and `CMPXCHG`).
- **`EbpfDialect::Solana(SbpfVersion::V0..=V4)`** — Solana Bytecode Format across `V0`, `V1`, `V2`, `V3`, and `V4`:
  - **`V0` / `V1`**: `ADD32`, `SUB32`, and `MUL32` sign-extend their 32-bit result to 64 bits; every other 32-bit result (`MOV32`, bitwise, shift, `NEG32`, `DIV32`, `MOD32`) is zero-extended. `R10` is read-only in V0, which supports 4 KiB stack gaps. V1 uses manual frame adjustment via `ADD64_IMM r10, imm`.
  - **`V2`**: Enables `PQR` multiply/divide/remainder instructions (`LMUL32/64`, `UHMUL64`, `SHMUL64`, `UDIV32/64`, `UREM32/64`, `SDIV32/64`, `SREM32/64`) in place of `MUL`/`DIV`/`MOD`, swaps `SUB32_IMM`/`SUB64_IMM` operand order to `dst = imm - dst`, zero-extends `ADD32`/`SUB32`, sign-extends `MOV32_REG`, removes `NEG` and `LE`, replaces `LDDW` with `HOR64_IMM` (`0xF7`), relocates memory loads to `0xXC`, immediate stores to `0xX7`, and register stores to `0xXF`, and permits dynamic stack-frame adjustments via `ADD64_IMM r10, imm`.
  - **`V3` / `V4`**: Restore the V0 arithmetic, `LDDW`, `NEG`, `LE`, and memory classes; enable `JMP32` (`0xX6`), static syscalls (`CALL_IMM` `src` 0 vs PC-relative `src` 1), `CALLX` through `dst`, and segment-zero rodata.

## Architectural state and memory model

The exported state (`EbpfRegisters` / `EbpfCpuState`) consists of:

- `R0`–`R9` general-purpose 64-bit registers (`R0` return value, `R1`–`R5` call arguments, `R6`–`R9` callee-saved);
- `R10` frame/stack pointer (read-only in RFC 9669 and `SBPF` `V0`/`V3`/`V4`; adjustable by `ADD64_IMM` only in `SBPF` `V1`/`V2`);
- `PC` byte address (8 bytes per slot; `LDDW` occupies 2 slots).

The exported state holds nothing else, and `EbpfVcpu::get_state` returns only
these registers. The bounded internal call stack for BPF-to-BPF / SBPF internal
calls is `EbpfCpu::call_frames`. The instruction meter counts in
`EbpfCpu::insn_count`, and its limit is `EbpfConfig::max_instructions`.

For Solana workloads, [`SbpfMemoryMapping`](../../../crates/isa/ebpf/src/memory/smir/mod.rs) models the 4 GiB segmented virtual address layout:

| Segment | Base address | Access |
|---|---|---|
| Program text | `0x1_0000_0000` | Executable fetch; ordinary data reads require a data-region mapping |
| RODATA | Executable address in segment 1 (V0-V2), segment 0 (V3/V4) | Read-only |
| Stack | `0x2_0000_0000` | Read-write (`V0` optional 4 KiB frame gaps; `V1`-`V4` contiguous) |
| Heap | `0x3_0000_0000` | Read-write |
| Input / Accounts | `0x4_0000_0000` | Read-write or read-only per region |

## Native execution

With the `smir-jit` feature, x86-64 and AArch64 hosts run every dialect and byte order as native code. The feature is a default of the root package, and `rax-isa-ebpf` has one of the same name. [`EbpfJit`](../../../crates/isa/ebpf/src/jit/mod.rs) wraps an `EbpfCpu`:

- `run` returns the same `EbpfExit` as `EbpfCpu::run`, with the same registers, frames and instruction count;
- `run_bounded` executes at most the given number of instructions. It returns `None` when all of them ran, and another call continues there;
- `stats` counts native and interpreted instructions, accesses through callbacks, compilations and invalidations.

`EbpfVcpu::run` uses it. `EbpfVcpu::step_insn`, `EbpfCpu::run` and `EbpfCpu::step`
always interpret.

A program runs in the interpreter for its first 1000 instructions. `EbpfLifter` then lifts the function at the program counter together with its callees, and the [lowerer](../../../crates/smir/src/lower/cross/ebpf/) of the host compiles them. R0–R10 stay in host registers. A guest call pushes an `EbpfCallFrame` and is a host call. After 4096 nested calls, native code returns to the runtime and enters again, so deep recursion needs little host stack. A register call (`CALLX`) finds its target in a table of 1024 entries. The [state layout](../../../crates/smir/src/abi/ebpf/mod.rs) lists what the code shares with the runtime.

| Aspect | Contract |
|---|---|
| Instruction meter | A basic block charges its instructions when it is entered. A trap, a fault or a host exit undoes the charge of those that did not run. The interpreter runs a block that the remaining budget does not cover, so exhaustion has the exact PC and count. |
| Memory | Native code checks the bounds and accesses host memory for [flat SMIR memory](../../../crates/isa/ebpf/src/memory/smir/), shared RAM and the SBPF segments, with the V0 frame gaps. The check inside a block covers the largest region of the memory or of the segment. An access outside of it searches a table of up to 12 regions. One that is in none of them calls the `EbpfMemory` method, which completes it or reports the fault. An `EbpfMemory` implementation without `native_view` runs in the interpreter. |
| Accesses in loops | Each access to a segment in a loop keeps the bounds of the region that it used last, and compares with them first. Another region in the same segment replaces them after a miss, for example the next account of an input. A loop has up to 16 such [rows](../../../crates/smir/src/lower/cross/ebpf/plan/recent.rs); all accesses at fixed distances from one register value share one. When the memory changes between two runs, the rows start again with the regions of the new layout. |
| Several fields of an object | Loads and stores of a block at fixed distances from the same register value share one bounds check when they span at most 4096 bytes. When the whole span is not in one region, each access is checked alone, so a fault has the exact address and program counter. AArch64 does this for the SBPF segments, x86-64 for all memories. |
| Division | A division by a constant is a [multiplication](../../../crates/smir/src/lower/cross/ebpf/plan/reciprocal.rs) by its reciprocal, a shift or a mask. A division by a register tests for zero and, if it is signed, for the overflow. SBPF then traps, and RFC 9669 has a defined result. |
| Stores to shared RAM | Native code stores directly while it holds a permission from the [reservation domain](../../../crates/memory/src/reservations/direct.rs) of the RAM. A thread that registers an exclusive monitor, a write watch or compiled code on that RAM waits until native code gives the permission back, at the latest after 2^16 instructions and before each helper call. While such an observer exists, native code gets no permission and its stores call the runtime. On Windows every access to shared RAM calls the runtime. |
| Atomics | Host atomics on shared RAM and ordinary loads and stores on private memory, with the byte order of the program. |
| Helper calls | Registered handlers are Rust functions of the program that embeds the CPU. They run through a callback, and native code continues after it. These calls are the only instructions that need one: `CALL` with a static helper or syscall in every dialect, and with a BTF identifier in RFC 9669. An unregistered helper leaves with `EbpfExit::Syscall` or `EbpfExit::BtfHelper`. |
| Start of a run | Each `run_bounded` compares the memory layout, the helpers and the configuration with those of the run before, and keeps the state of native code if nothing has changed. |
| Changed code | Each `run_bounded` compares the program bytes with those that were compiled. A store to compiled instructions repeats the comparison. Each change discards the code and doubles the number of instructions that the interpreter runs before the next compilation, up to 2^20. On shared RAM it is also repeated after helper calls and after at most 2^16 native instructions, because other handles and threads can write to the RAM. For a program with 4,107 instructions, it costs about 0.09 ns per instruction on an Apple Silicon host, also there with x86-64 code under Rosetta. |
| Instructions that cannot execute | An unreadable slot, a malformed encoding or an unbound pseudo-load leaves native code before it runs, and the interpreter raises the trap. |
| Failed compilations | When a function does not compile, for example because the host provides no more executable memory, the interpreter runs the next 2^20 instructions before native code runs or compiles again. |

`RAX_NO_JIT` turns native code off. `RAX_JIT_VERIFY` compares every activation with the interpreter and panics when registers, frames, stored bytes or the exit differ. An activation then has at most 1024 instructions and runs in three steps:

1. The interpreter runs ahead and records the addresses that the program stores to. Its stores are undone.
2. The native code runs with its inline accesses. It stops at helper calls, which the interpreter executes. Its stores are undone.
3. The interpreter executes the same number of instructions, and the results are compared.

The comparison covers all bytes that the program stores to. It does not find a native store to another address. Do not set the variable while other threads use the same shared RAM: they lose stores, and the comparison can fail. The process reads both variables once. `EbpfJit::new` takes the same switches as `EbpfJitOptions`.

## Stateless oracle (`rax-isa-oracle`)

The static oracle binary takes the ISA (`ebpf` or `sbpf`) and the instruction bytes in hexadecimal as arguments. Two options select the encoding:

- `--ebpf-endian`: `little` (default) or `big`
- `--ebpf-dialect`: `rfc9669` (default for `ebpf`), `sbpf-v0`, `sbpf-v1`, `sbpf-v2`, `sbpf-v3` (default for `sbpf`) or `sbpf-v4`

```sh
cargo run --bin rax-isa-oracle -- sbpf 36120000000000009500000000000000 \
    --ebpf-dialect sbpf-v2 --ebpf-endian little --pretty
```

To include side effects, pass a JSON file with initial registers and memory: `--seed-json seed.json`. The library (`crates/oracle/src/`) takes the same choices in `OracleOptions` and `OracleSeed`.

## Verification targets

| Cargo target | Scope |
|---|---|
| `ebpf_smir_lift` | Direct `EbpfCpu` vs `EbpfLifter` + `SmirInterpreter` at O0/O1/O2 across RFC 9669 (LE/BE) and Solana `SBPF` `V0`–`V4`, including precise trap and meter parity. Builds with `smir-jit` also run native code |
| `ebpf_diff` | Replays of the checked-in oracle corpora on every plane, with `smir-jit` also as native code: the eBPF Foundation `bpf_conformance` suite (312 tests, 45 negatives), the Linux kernel (147,698 cases each on the arm64 JIT and the big-endian s390x interpreter), and the pinned Anza `solana-sbpf` interpreter (V0–V4); plus a specification-derived evaluator and `llvm-mc` encodings |
| `isa_oracle` | Public JSON decode, SMIR lift, and seeded concrete execution side effects |

The library tests of `rax-isa-ebpf` with `--features smir-jit` compare native code with
`EbpfCpu` on random programs with fixed seeds, for every dialect, byte order and memory
layout. They also run every form with every register pair and boundary operands,
accesses at every address near the ends of memory and of its regions, and objects whose
fields share a check at the same addresses. A census runs every opcode and checks
how many of them native code executes; with `--nocapture` each dialect prints one
`[census]` line. An ignored test, `programs_of_other_seeds`, runs other random programs:
`RAX_EBPF_SEED=5000,200` gives it the seeds 5000 to 5199, and the default is `1000,20`.
Four ignored tests measure time or instructions and need an optimized build:

| File in [`jit/tests/`](../../../crates/isa/ebpf/src/jit/tests/) | Measurement |
|---|---|
| [`speed.rs`](../../../crates/isa/ebpf/src/jit/tests/speed.rs) | A loop, a memory, a record and a call-heavy program, compared with the interpreter |
| [`overhead.rs`](../../../crates/isa/ebpf/src/jit/tests/overhead.rs) | Short runs and helper calls |
| [`lengths.rs`](../../../crates/isa/ebpf/src/jit/tests/lengths.rs) | Host instructions and cycles of each `bpf_conformance` program on macOS. `RAX_EBPF_PROGRAMS` can name another file in the same format, and `RAX_EBPF_REPETITIONS` sets the number of measurements. With `RAX_JIT_DUMP`, the test also prints how often each guest instruction runs, so the length of the executed code can be counted without a processor of the host |

For 16 programs in C, such as checksums, a sort, SHA-256 and a decimal conversion, each compiled
by LLVM for `-mcpu=v2` and `-mcpu=v3`, the executed native code has these host instructions per
guest instruction. The runtime around the native code and slow paths are not counted:

| Host | RFC 9669, one memory | SBPF V0 | SBPF V3 |
|---|---|---|---|
| AArch64 | 1.44 | 1.53 | 1.64 |
| x86-64 | 1.66 | 1.64 | 1.76 |

The live oracles run outside the engine workspace and do not cover native code:
`python3 tools/verification/ebpf/conformance/run.py` (conformance suite and both kernels; see
its [README](../../../tools/verification/ebpf/conformance/README.md)) and
`python3 tools/verification/ebpf/reference/run.py` (Anza interpreter and verifier). With
`--export` / `RAX_SBPF_CORPUS_OUT=1` they regenerate `tests/generated/ebpf/`.
`python3 tools/verification/ebpf/formal/run.py` runs the Kani proofs, over all field,
register, and memory values: RFC 9669 admission and direct execution of every
opcode against an independent specification, and SBPF admission of every
opcode against the pinned Anza verifier. The SMIR and SBPF-execution harnesses
are defined but not discharged (see its
[README](../../../tools/verification/ebpf/formal/README.md)).

## Conformance claims

RFC 9669 conformance groups `base32`, `base64`, `atomic32`, `atomic64`,
`divmul32`, and `divmul64` are implemented in both byte orders. The deprecated
legacy `packet` group (`BPF_ABS`/`BPF_IND`) and the non-RFC uBPF `callx` group
are rejected (RFC 9669 section 2.4 makes every group but `base32` optional;
section 5.5 defines no semantics for `packet`). The RFC's platform objects
are bound by the embedder: maps and platform variables for LDDW subtypes
(`EbpfPlatform`), and helper functions, by static ID or BTF ID, as handlers
or host exits; an unbound object traps precisely. `r10` is the read-only
frame pointer, a platform contract (RFC 9669 section 6 puts verification out
of scope). Solana admission is `verify_sbpf`, equal to the pinned
`RequisiteVerifier`; syscalls charge compute units through the host exit
(`insn_count`), as the `metered-syscall` corpus checks against Anza. ELF
loading and relocation are not part of the engine.
See [the conformance record](verification-2026-10-16.md).

Primary specifications and reference sources are stored under [`docs/specifications/ebpf/`](../../specifications/ebpf/PROVENANCE.md).

RFC decoding rejects nonzero unused fields. SBPF decoding preserves the reference
interpreter's ignored-field behavior. Calls preserve r6-r9 and r10. In RFC 9669
programs a call moves r10 down by one frame; V0 advances r10
by one frame plus an optional gap, V1/V2 leave adjustment to the program, and V3/V4
advance by one contiguous frame. Manual-frame initial r10 defaults to the top of
`stack_frame_size * max_call_depth` backing bytes and may be set explicitly when
the embedding supplies a different stack size.

See [the semantic verification record](verification-2026-10-15.md) and
[the conformance record](verification-2026-10-16.md) for measured coverage and
limitations.

`SbpfMemoryMapping::new_solana_with_config` accepts an explicit rodata address
and an `EbpfConfig`, constructs V0 gaps when enabled, and rejects inconsistent
text/rodata overlap. `new_solana_default` is the V3/V4 convenience layout with
rodata at address zero. `with_regions` remains the raw embedding-controlled map.
For a V0 gapped stack with 4096-byte frames, backing frame i starts at
`MM_STACK_START + i * 8192`; accesses starting in the following 4096 virtual bytes fault. The reference
translation permits an access starting in a mapped frame to extend into the
next contiguous backing bytes, even across its virtual gap.

SMIR execution carries an observable `EbpfInstruction` boundary for every guest
instruction, including branches and EXIT. The boundary also tells whether the
instruction is an unconditional jump. The interpreter checks the target of a taken
jump at the jump, as the direct CPU does, even when the target is the next slot. A
branch that is not taken checks nothing. Optimization retains these boundaries;
instruction limits, fault PCs, and resumed execution use guest instructions rather
than IR operation counts. `SmirContext::new_ebpf_with_config` selects nondefault
stack/depth/text policies. `SmirInterpreter::add_function` installs its blocks.
`EbpfLifter::register_function` supplies legacy SBPF keys and possible CALLX
entries; unknown indirect targets remain explicit BlockNotFound frontiers until
the embedding registers/lifts their code (reusing the same `LiftContext`, so block
identifiers stay unique). `EbpfLifter::lift_program` discovers the reachable program as distinct functions.
A reachable instruction that cannot be lifted (unreadable slot, malformed encoding,
unbound pseudo-load) becomes a guest marker and a `TrapKind::Ebpf` terminator that
raises the direct CPU's exact trap only if execution reaches it.
`lift_function` follows intraprocedural successors; each `guest_range` describes
that function's minimum-to-maximum decoded byte extent and excludes its callees.
It does not assert that every byte inside a sparse range is an instruction.

`EbpfMemory::atomic` is the indivisible transaction contract; byte-only custom
backends reject it by default. Private FlatMemory and segmented mappings execute
under exclusive mutable ownership. Shared GuestMemoryMmap transactions use checked
32- and 64-bit host atomics without a lock. RAX does not serialize overlapping
accesses of different widths, so programs and other host atomic users must use a
consistent width for an object. SMIR guest boundary metadata selects atomic byte
order; big-endian arithmetic RMW uses a CAS loop, and compare-exchange converts both operands and the returned previous value.
Failed comparisons still require writable memory. Shared host atomics require
natural host alignment and reject unsupported/misaligned accesses before updates.

For legacy keys present in both loader and internal registries, call
`EbpfLifter::register_syscall` as well as `register_function`. Execution exits for
the host syscall, then resumes the deferred internal call without charging a
second guest instruction. The direct CPU uses the same external-then-internal
resolution order. Single stepping and breakpoints stop at guest boundaries;
SBPF division exits retain DivideByZero/DivideOverflow and the precise fault PC.

SBPF executable text is separate from guest data permissions. In V3/V4 it is
fetched at `MM_BYTECODE_START` without exposing a readable data alias there;
rodata remains in segment zero. `MemoryReader` on an executable mapping reads
code, while `EbpfMemory`/`SmirMemory` loads read the data map. Raw `with_regions`
mappings retain an embedding-controlled unified address space.

For independent execution against the pinned Anza interpreter, run
`python3 tools/verification/ebpf/reference/run.py`; see its [README](../../../tools/verification/ebpf/reference/README.md).
