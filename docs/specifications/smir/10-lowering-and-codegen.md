# 10. Lowering and Code Generation

## 1. Lowerer trait

```rust
trait SmirLowerer: Send {
    fn target_arch(&self) -> &'static str;
    fn lower_function(&mut self, func: &SmirFunction) -> Result<LowerResult, LowerError>;
    fn code_buffer(&self) -> &CodeBuffer;
    fn finalize(&mut self) -> Result<Vec<u8>, LowerError>;
}
```

`target_arch` describes emitted host machine code, not guest ISA.

## 2. LowerResult

```rust
struct LowerResult {
    code_size: usize,
    entry_offset: usize,
    block_offsets: HashMap<BlockId, usize>,
    relocations: Vec<Relocation>,
    stack_size: usize,
}
```

## 3. CodeBuffer

`CodeBuffer` stores raw emitted bytes or words, current position, labels, fixups, and patch helpers. It can emit little-endian integers, raw bytes, align, clear, define labels, and patch PC-relative/absolute slots.

## 4. Relocations

Relocations support PC-relative 8-bit and 32-bit branches, absolute 32/64-bit slots, block targets, guest-address targets, external symbols, and runtime helpers.

## 5. Lowering errors

A lowerer MUST return an error rather than approximate semantics when it cannot lower an operation. Important errors include unsupported operation, register-allocation failure, undefined label, relocation range failure, invalid operand/register, stack overflow, and internal error.

## 6. x86-64 backend

The x86-64 backend has:

- `X86Emitter`: raw x86 instruction encoding, REX, ModR/M, SIB, SSE, VEX, EVEX, jumps, ALU, memory, and bit operations.
- `X86_64Lowerer`: block/function lowering, register allocation, x86 hints, native exits, helper modes, and jump fixups.
- `X86Cond`: mapping from SMIR `Condition` to x86 condition-code encodings.

The backend uses a mixture of direct instruction selection, peephole fusions, x86 encoding hints, and safety-gated helper calls.

## 7. x86 register allocation

`RegAlloc` is x86-oriented. It maps virtuals and some architecture registers to `PhysReg`, spills to stack when needed, tracks caller/callee-saved use, and computes 16-byte-aligned frame size. It excludes RSP/RBP from general allocation.

The identity-mapped JIT path is more restrictive than the general allocator: because guest GPRs occupy same-named host GPRs, virtual temporary writes can be unsafe and are gate-rejected unless specially folded.

## 8. AArch64 native backend

The AArch64 backend emits native AArch64 instruction words. Runtime support exists for identity-mapped AArch64 execution on AArch64 hosts, including scalar and FP/SIMD trampolines. Coverage is source-defined by `crates/smir/src/lower/aarch64/` and tests.

`constant.rs` loads an integer constant with as few instructions as possible. It counts the halfwords for a sequence that starts with `MOVZ` or `MOVN`, also in the 32-bit form if the upper half is zero. If each sequence needs more than one instruction and the constant is a bitmask immediate, one `ORR` from the zero register loads it.

`fusion/` emits one instruction for a sequence of operations over virtual registers. For example, two extensions from 32 bits and the 64-bit product that reads them become `SMADDL`, `SMSUBL`, `UMADDL` or `UMSUBL` (`fusion/long_multiply.rs`). A sequence is not fused if a later operation still reads one of its virtual registers.

An `Add` or `Sub` of a constant without an immediate encoding builds the constant in the destination register and uses the shifted-register form. Constant propagation produces such operands. When the destination is also the base, or is the zero register, the constant goes to a scratch register that is saved on the host stack.

A one-lane `VBroadcast` of an integer element writes that element and clears the rest of the V register. It becomes `FMOV Sd, Wn` or `FMOV Dd, Xn` for 32- and 64-bit elements. For 8- and 16-bit elements it becomes `MOVI Vd.2D, #0` and `INS`, so that a host without `FEAT_FP16` can run it. A `VExtractLane` whose only use is a one-lane `VBroadcast` becomes one scalar `DUP` (element).

## 9. AArch64-to-x86-64 state-backed backend

`Aarch64X86_64Lowerer` lowers AArch64-lifted SMIR to x86-64 functions with the System V calling convention, also on Windows. The host function receives `RDI = *mut Aarch64GuestRegs`. Each guest register has a slot in that struct, and the busiest ones also have a host register while the function runs. [Cross-target lowering](12-cross-target-lowering.md#5-aarch64-guest-to-x86-64-host) describes the register assignment, the flags, floating-point results and inline memory accesses.

A vector load or store of 16 bytes is one host access if the host has AVX, whose processors do such an aligned access at once. Other hosts access the two halves separately, each of them at once.

## 10. AVX10 lowering component

`Avx10Lowerer` emits EVEX-encoded x86 instructions for AVX10 operation variants. It is a specialized component rather than an entire function ABI. It is selected by host backends that can legally emit AVX10 code.

## 11. Memory helper mode

A lowerer may operate in memory-helper mode. In that mode, `Load` and `Store` become calls through runtime helper function pointers rather than direct host memory operations. Helper failure must bail to a precise native exit.

Both lowerers for AArch64 guests extend this mode with `set_fast_tlb(true)`. Scalar and vector loads and stores, and register pairs, then probe the inline TLB of `Aarch64GuestRegs` and call the helper only on a miss. This includes a `PcRel` address that names its base PC, whose target is a constant. The native AArch64 lowerer does the same for `Cas` on a host with FEAT_LSE. The helper calls are emitted out of line, after the function's blocks. Pairs need `set_atomic_pair_helpers(true)` for the inline form, and a V-register pair is rejected without it, because two separate callbacks could store one half before the other faults.

The x86-64 lowerer does the same for x86 guests with the inline TLB of `GuestRegs`. A vector access that hits it transfers only its own register. The helper needs the complete vector state in `GuestRegs` before and after a miss. Native code reads the tables at `jit_read_tlb` and `jit_write_tlb` without a test for zero. A runtime that does not want inline accesses stores `x86_disabled_tlb()` there, the address of a table in which every lookup misses.

Only the helper of a miss stores the registers of the guest to `GuestRegs`. Behind a hit, a register that lives in the host has an old value there. An instruction that needs more registers after its access therefore borrows them with [`scratch.rs`](../../../crates/smir/x86_64/src/lower/jit/scratch.rs), which keeps their values on the stack of the host. It MUST NOT reload them from the state.

A lookup changes RFLAGS of the host. [`status_flags.rs`](../../../crates/smir/x86_64/src/lower/jit/status_flags.rs) decides for each block whether the last access can leave the guest flags in a stack slot of the region. The next access takes them from there, or an instruction replaces all of them. Everything else restores them first, also each entry from another block. [`access_run.rs`](../../../crates/smir/x86_64/src/lower/jit/access_run.rs) finds adjacent `PUSH`, `POP` and `MOV` instructions with one base register whose operands lie within 64 bytes. Their code has one lookup for all bytes, and RSP changes once. A copy of the run at the end of the function executes the instructions one by one after a miss.

With `set_vector_frame`, a function starts and ends with the vector registers in `GuestRegs`. [`X86VectorFrame::of`](../../../crates/smir/x86_64/src/lower/vector/frame.rs) collects the vector registers and opmasks that the function reads and changes, and whether it depends on MXCSR. The lowerer loads them at each entry and stores the changed ones in front of each exit. Every operation has to name all registers of its instruction for that; `cpu/jit/tests/vector_frames.rs` compares this with the interpreter. There is no frame for a region with split blocks, for one that calls the helper of an AVX10 instruction, and on Windows hosts.

[`kernel_control.rs`](../../../crates/smir/x86_64/src/lower/jit/kernel_control.rs) contains `CLI`, `STI`, `CLAC`, `STAC`, `PUSHFQ` and `POPFQ` as changes to words of `GuestRegs`. An `STI` that sets IF stores the value of `retired_count` behind it in `interrupt_shadow`. `CLAC` and `STAC` select one of the two pairs of tables in `tlbs_by_ac`. `fixed_rflags` has the flags that these instructions do not change. The helper of each instruction follows the inline code and handles the other cases.

A legacy SSE or VEX instruction with a memory source or destination keeps its encoding, except for the memory operand. [`try_emit_operand_instruction`](../../../crates/smir/x86_64/src/lower/jit/vector_operand.rs) replaces the operand by `[RSI]`, which holds the host address after a hit. After a miss, RSI holds the address of `GuestRegs.vector_scratch` instead, which the helper has filled or stores to guest memory afterwards. A family of instructions uses this form only if the instruction changes nothing before a store that the helper may refuse. The exceptions that MXCSR records belong to such changes. Otherwise, and in a region with ZMM state, the lowerer moves the operand through `vector_scratch` and a borrowed vector register.

`X86String` runs as the same host instruction with host addresses in RSI and RDI. [`emit_x86_string`](../../../crates/smir/x86_64/src/lower/jit/string_operand.rs) looks up the first and the last byte of each operand and adds the distance that the host instruction has moved an index to the guest register. A repeated instruction needs DF = 0, the kind `Movs` or `Stos`, and a count whose bytes end in the page of the first element. The other forms call `string_op_fn`, as does each lookup that misses.

`X86X87Data` runs on the FPU of the host. [`emit_x87_data`](../../../crates/smir/x86_64/src/lower/jit/x87_data.rs) calls one shared sequence per operation and register, which checks CR0, the pending exception, the tags and the inline TLB, loads the operands as binary80 values, executes the host instruction and writes the result with its tag. The host stack is empty between two instructions, and the control word of the host is restored. If a check fails, the sequence returns to a call of `x87_op_fn` instead, which is emitted behind the blocks. `LoadBcd`, `StoreBcd`, `Extract`, `Scale`, `Remainder` and `Transcendental` always call it, as does every operation of a function with `preserve_mmx_helpers`. `emit_x87_control` does the same for the words that `FLDCW`, `FNSTCW` and `FNSTSW` move.

An x86 instruction with virtual registers that have no host register runs as a staged block on x86-64 hosts. Every virtual register and every guest register that the block writes has a slot in a stack frame, and the block commits them after its last access. `check_staged_block` and `check_split_block` emit a block once to find out whether it has such a form, so the planner and the lowerer always agree.

## 12. Call helper mode

A lowerer may lower guest calls as runtime call-outs. The helper receives current guest state, target PC, and return PC, runs the callee in the interpreter, then either resumes native execution at the continuation or bails to the interpreter.

With `set_chained_calls`, the x86-64 lowerer of x86 guests has no such helper. The call pushes the return address and ends the region with `exit_pc` set to the callee. The code behind the call belongs to a region of its own that starts at the return address. With `set_native_chaining`, a direct call and a return in 64-bit or flat 32-bit code, and an exit at a constant address, call a routine of the runtime that completes the transfer, with [`X86ChainedCall` or `X86ChainedReturn`](../../../crates/smir/src/abi/x86_64/chain_site.rs) behind the call instruction as operands. [Section 5 of the runtime](11-runtime-and-jit.md#5-x86-64-trampoline) describes how native code gets from one region to the next.

## 13. Prologue/epilogue constraints

Native prologues and epilogues must preserve guest-observable flags when flags are live. The x86 lowerer uses flag-preserving stack adjustment patterns in paths where guest flags must survive.
