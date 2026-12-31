# 08. Interpretation

## 1. Interpreter state

`SmirInterpreter` owns a block cache, a map from context-local function IDs to entry-block guest PCs, a per-run instruction limit, and a block-ID to guest-address map.

## 2. Run loop

The run loop:

1. checks instruction limit;
2. consumes pending `ctx.exit_reason`;
3. checks breakpoints;
4. fetches the block at `ctx.pc` from cache;
5. executes the block;
6. updates `ctx.pc` on continuation;
7. returns on exit;
8. returns `SingleStep` when debug single-step is enabled.

If a block is not present, the interpreter returns `ExitReason::BlockNotFound` so the caller can lift or dispatch another path.

## 3. Block execution

A block executes its operations sequentially. Memory errors are converted to `ExitReason::MemoryFault` with a best-effort fault address and write flag. The same conversion applies to indirect branch and call target reads. A failing read exits at the instruction PC without transferring control. A successful read of zero is a valid target. An unresolved direct call or tail call exits as unsupported.

For an x86 register target, indirect jumps, calls and tail calls use the full register in 64-bit mode and the low 32 bits otherwise. A memory target in those terminators reads eight or four bytes respectively. The lifter explicitly stages 16-bit near targets before transfer, so a word at the end of a mapping requires only two readable bytes. The interpreter does not infer operand size from the address or segment base.

For x86 near returns (Intel SDM Vol. 2, RET, C3 and C2 iw), the lifted load reads the old stack top before the pointer adjustment. The terminator reads its single explicit target without touching memory again. An empty x86 return retains the legacy stack lookup. Other architectures retain their own return conventions.

## 4. Register access

`read_vreg` dispatches:

```text
Virtual(id) → VRegFile
Imm(value)  → value
Arch(reg)   → read_arch_reg(reg)
```

`write_vreg` ignores writes to `Imm`, writes virtuals to `VRegFile`, and writes architectural registers through `write_arch_reg`.

## 5. Architecture state

The interpreter must preserve architecture-specific register semantics:

- x86 GPR indices include APX EGPRs; RFLAGS and FS/GS bases are explicit registers.
- x86 8/16-bit writes merge, 32-bit writes zero-extend, 64-bit writes replace.
- AArch64 X31-as-zero and SP must remain distinct at lift time.
- Hexagon scalar, predicate, vector, Q, modifier, circular, loop, and USR registers are separate state.
- RISC-V x0 reads zero and ignores writes; vector CSRs and FCSR aliases are modeled explicitly.

## 6. Vectors

`VRegFile::VecValue` is large enough to hold current x86 ZMM and Hexagon HVX values in the implementation. Architecture-specific vector register banks are accessed through architecture state helpers or exact op handlers.

## 7. Exact helper ops

The interpreter is the normative execution path for exact operations such as `RvVector`, `RvFp`, `RvIntCrypto`, and Hexagon FP/HVX helper variants unless a backend provides a tested native implementation.

The generic floating-point operations have the semantics of the guest. For an AArch64 guest (`interpret/arm/fp.rs`) they follow `FPCR` (rounding mode, `FZ`, `FZ16`, `DN` and `AHP`), accumulate exceptions in `FPSR`, and clear the bits of a V register above a scalar result. On an AArch64 host, the tests in `interpret/tests/scalar/fp/arm_hardware.rs` compare 178 encodings with the processor. For other guests the same operations compute in the host format and record no status. Their lifters use exact operations where that matters.

## 8. Termination

Terminators produce either a next PC (`Continue`) or an `ExitReason`. Native lowering must match this behavior by branching internally, recording a native exit PC, or returning to the interpreter.
