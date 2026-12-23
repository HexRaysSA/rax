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
| `crates/smir/src/optimize/` | Optimization levels and passes. |

## 5. Lowering

| File | Responsibility |
|---|---|
| `crates/smir/src/lower/common.rs` | Lowerer trait, result, relocations, runtime-helper enum, code buffer, lower errors. |
| `crates/smir/src/abi/` | Guest register layouts, helper arguments and fast TLB entries shared by lowerers and native entry points. |
| `crates/smir/src/abi/hexagon/` | Fixed cells of the packet frame and transfer of general, predicate, control and vector registers. |
| `crates/smir/src/abi/aarch32.rs`, `abi/aarch64/slice.rs` | State of bounded Arm slices on x86-64. |
| `crates/smir/src/lower/regalloc.rs` | x86-oriented physical register model and allocator. |
| `crates/smir/src/lower/x86_64/` | x86-64 instruction emitter. |
| `crates/smir/x86_64/src/lower/` | x86-64 lowerer. |
| `src/smir/lower/x86_64.rs` | x86-64 lowerer and emitter re-exports. |
| `crates/smir/src/lower/aarch64/` | native AArch64 lowerer. |
| `crates/smir/src/lower/cross/riscv/` | RISC-V guest lowering for AArch64 and x86-64. |
| `crates/smir/src/lower/cross/hexagon/` | Hexagon packet lowering for AArch64 and x86-64, and transfers between its native leaves. |
| `crates/smir/src/lower/cross/arm/` | State-backed AArch32, Thumb and AArch64 guest lowering for x86-64. |
| `crates/smir/x86_64/src/lower/avx10/` | EVEX/AVX10 lowering component. |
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
