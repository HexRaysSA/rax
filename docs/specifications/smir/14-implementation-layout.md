# 14. Implementation Layout

## 1. Core module

`src/smir/mod.rs` exposes the SMIR public surface and re-exports the commonly used types.

## 2. Core semantic files

| File | Responsibility |
|---|---|
| `crates/smir/src/ir/types.rs` | IDs, source architecture, `VReg`, `ArchReg`, registers, widths, addressing, operands, memory orders, FP/vector/condition types. |
| `crates/smir/src/ir/function.rs` | Modules, functions and builder. |
| `crates/smir/src/ir/block.rs` | Blocks, phis and terminators. |
| `crates/smir/src/ir/x86_native_replay/` | Instruction bytes, encoding classifiers and replay spans. |
| `crates/smir/src/ir/{call,trap}.rs` | Call targets, runtime functions and traps. |
| `crates/smir/src/ir/ops/` | `SmirOp`, `OpKind`, x86 hints, opcode metadata, JIT whitelist, source/destination analysis helpers. |
| `crates/smir/src/ir/flags.rs` | Lazy flags, materialized flags, RFLAGS/NZCV conversion, condition materialization. |
| `crates/smir/src/ir/validate.rs` | Structural checks of functions and of their transformed forms. |
| `crates/smir/interpreter/src/context/` | `SmirContext`, architecture dispatch and Hexagon thread state. |
| `crates/smir/src/ir/context/` | Register files, virtual values, exit and debug state. |
| `crates/smir/src/ir/memory/` | `SmirMemory`, `MemoryReader`, flat memory, atomics, exclusive monitor, helper functions. |

## 3. Lifters

| File | Responsibility |
|---|---|
| `crates/smir/src/lift/mod.rs` | Common trait, lift result, control-flow type, lift context. |
| `crates/smir/src/lift/x86_64/` | x86-64/APX/VEX/EVEX-aware lifting. |
| `crates/smir/src/lift/arm/` | AArch64, AArch32 and Thumb lifting. |
| `crates/smir/src/lift/ebpf/` | eBPF and Solana SBPF lifting. |
| `crates/smir/src/lift/hexagon/` | Hexagon packet/HVX/scalar lifting. |
| `crates/smir/src/lift/riscv/` | RISC-V RV32/RV64 extension-gated lifting. |
| `crates/smir/src/lift/x86_64/avx10/` | AVX10-visible operation lifting support. |

## 4. Execution and optimization

| File | Responsibility |
|---|---|
| `crates/smir/interpreter/src/interpret/` | Direct interpreter over cached SMIR blocks. |
| `crates/smir/src/optimize/pipeline.rs`, `optimize/registry.rs` | Pass order, rounds, region contract, and the list of local passes. |
| `crates/smir/src/optimize/analysis/`, `optimize/liveness.rs` | Register tables, operation effects, control-flow graph with dominators and loops, and live sets. |
| `crates/smir/src/optimize/` | Passes: `dead_code.rs`, `cfg.rs`, `global/` for value numbering, `local/` for scalar simplification, and `memory/` for addresses. Analyses for lowerers: `page_loops/`, `shared_pages.rs`, `deciding_loads.rs`, `entry_loop.rs`, `moving_objects.rs` and `constant_objects.rs`. |

## 5. Lowering

| File | Responsibility |
|---|---|
| `crates/smir/src/lower/common.rs` | Lowerer trait, result, relocations, runtime-helper enum, code buffer, lower errors. |
| `crates/smir/src/abi/` | Guest register layouts, helper arguments and fast TLB entries shared by lowerers and native entry points. `recent_pages.rs` has the last page of each base register for x86-64 and RISC-V guests. |
| `crates/smir/src/runtime/{page_changes,arrivals,distances}.rs` | What a runtime learns from running code about accesses: those that change their page often, registers with another page at each arrival, and wrong guesses of host addresses. |
| `crates/smir/src/abi/hexagon/` | Fixed cells of the packet frame and transfer of general, predicate, control and vector registers. |
| `crates/smir/src/abi/aarch32/mod.rs`, `abi/aarch64/slice.rs` | State of bounded Arm slices on x86-64. |
| `crates/smir/src/abi/aarch32/region.rs` | State that A32 and Thumb regions share with their runtime: registers, flags, floating-point control, instruction budget, translation and jump tables. |
| `crates/smir/src/lower/regalloc.rs` | x86-oriented physical register model and allocator. |
| `crates/smir/src/lower/runs.rs` | Accesses of a block that share one address translation. |
| `crates/smir/src/lower/x86_64/` | x86-64 instruction emitter. `older_hosts/` has instructions up to SSE4.2 in place of the VEX instructions, AES-NI and PCLMULQDQ that the code for guests of other architectures uses. |
| `crates/smir/x86_64/src/lower/` | x86-64 lowerer. |
| `src/smir/lower/x86_64.rs` | x86-64 lowerer and emitter re-exports. |
| `crates/smir/src/lower/aarch64/` | native AArch64 lowerer. `linked.rs` has regions that branch to each other, `fast_tlb.rs`, `shared_probes.rs` and `fast_atomic.rs` the inline TLB, and `host.rs` and `runtime.rs` the operations of AArch64 guests that keep their encoding or use the CPU. `exclusive.rs` has exclusive accesses of one CPU, `sequence.rs` single instructions as several A64 instructions, and `operand_table.rs` the register uses of a function. |
| `crates/core/src/extensions/` | Extensions of the host that native code may use. `RAX_JIT_HOST_BASELINE` or a test can hide them from every lowerer, and `aarch64.rs` names those that an A64 instruction needs. |
| `crates/smir/src/lower/aarch64/older_hosts/`, `exclusive_loops.rs` | Armv8.0 instructions in place of newer ones, for all guests on AArch64. |
| `crates/smir/src/abi/aarch64/{jump_table,pauth_results,exclusive_monitor,level_tables}.rs` | Tables of the regions that a linked AArch64 region can branch to and of results of pointer authentication, the exclusive monitor of native code, and what native code uses at one exception level. |
| `crates/smir/src/lower/aarch64/x86/` | Regions of x86 guests on AArch64: integer, memory, atomic, string and control-flow instructions, flags, and calls of the interpreter. The runtime is in `crates/isa/x86_64/src/cpu/jit/aarch64/`. |
| `crates/smir/src/lower/aarch64/x86_simd/` | Vector, floating-point, MMX and x87 instructions of x86 guests on AArch64. `build/` turns the operations of an instruction into a graph, `select.rs` and `emit/` produce the host instructions, `zero.rs` and `kept.rs` describe what an instruction knows from the ones before it, `helper.rs` has the helper calls, and `x87/` the integer routines for x87 arithmetic. |
| `crates/smir/src/abi/aarch64/x86_guest.rs` | `X86A64ExtState` with the vector, opmask, MXCSR, MMX, x87 and segment base state of x86 guests on AArch64, and the arguments of the helper. |
| `crates/smir/interpreter/src/runtime/x86_guest/` | Helper that executes the SMIR operations of one x86 instruction for native code on AArch64. |
| `crates/smir/interpreter/src/runtime/x86_estimates.rs` | Quadratic functions of the approximations with 23 and 28 bits, for native code on both hosts. |
| `crates/smir/src/lower/cross/riscv/` | RISC-V guest lowering for AArch64 and x86-64. `engine/` compiles a region with register assignment, scalar FP, vectors, atomics and exits; `aarch64/host/` and `x86_64/host/` emit the host instructions. |
| `crates/smir/src/lower/cross/hexagon/` | Hexagon packet lowering for AArch64 and x86-64, and transfers between its native leaves. `region/` compiles several packets with their branches and loops, and its `emit/elements.rs` the accesses of gathers and scatters. `simd/` emits HVX operations in host vector registers, and `scalar/vector/blocks/` selects them. |
| `crates/smir/src/abi/ebpf/` | State that native eBPF code shares with its runtime: registers, frames, instruction budget, memory ranges, callbacks and exit record. |
| `crates/smir/src/lower/cross/ebpf/` | Whole-program eBPF and Solana SBPF lowering: a plan shared by both hosts and one emitter for AArch64 and one for x86-64. |
| `crates/smir/src/lower/cross/arm/` | State-backed AArch32, Thumb and AArch64 guest lowering for x86-64. In `aarch64/x86_64/`, `region.rs` and `homes.rs` have the analysis of a function and its register assignment, `flag_plan.rs` finds where NZCV has to be in memory, `encoded_*.rs` the instructions that keep their A64 encoding, and `linked.rs` regions that branch to each other. |
| `crates/smir/src/lower/cross/arm/aarch32/region/` | Compiler of A32 and Thumb regions for AArch64 and x86-64: `decode/` turns decoded instructions into operations of the region form, `emit.rs` follows blocks, conditions and flags, and `aarch64/` and `x86_64/` emit host code. The runtime is in `crates/isa/arm/src/aarch32/jit/`. |
| `crates/smir/x86_64/src/lower/avx10/` | EVEX/AVX10 lowering component. |
| `crates/smir/x86_64/src/lower/staged/` | Instructions that use a stack frame for their temporary values and commit registers and flags at the end. |
| `crates/smir/x86_64/src/lower/split/` | EVEX instructions as VEX instructions for processors with AVX2 and without AVX-512. Sequences for legacy SHA and GFNI instructions on processors without these extensions, also without AVX2. In `sse/`, SSE instructions for each VEX instruction on processors that lack AVX2, FMA or F16C. |
| `crates/smir/x86_64/src/host.rs` | Extensions of the host processor, which a test or `RAX_JIT_HOST_BASELINE` can limit to those of another one. AVX, AVX2, FMA and F16C count as absent if one of them is. |
| `crates/smir/src/runtime/executable_memory/` | Executable mappings and slab allocation. |
| `crates/smir/src/runtime/` | Native entry points, trampolines and code caches. |
| `crates/smir/src/runtime/admission/` | Safety gates for Arm guests on both hosts and x86-64 guests on AArch64. |
| `crates/smir/x86_64/src/admission/` | Safety gates for x86-64 guests on x86-64. |

## 6. Integration outside `src/smir`

The x86-64 VM run loop, MMU, SMC dirty-page journal, and hot-region cache live outside `src/smir`. They are integration-layer responsibilities that call into SMIR lifters, optimizer, lowerers, and runtime.

## 7. Ownership boundaries

- Lifters own source-ISA decode-to-SMIR translation.
- `crates/smir/src/ir/ops/` owns opcode metadata and semantic names.
- Interpreter owns canonical execution when no native proof exists.
- Optimizer owns semantics-preserving transforms.
- `crates/smir/src/abi/` owns the memory layouts that native code shares with its callers.
- Lowerers own host-specific instruction selection and allocate temporaries.
- Runtime owns executable memory and entry/exit marshalling.
- Machine backends own hotness, cache invalidation, MMU helper implementations, and fallback dispatch.
