# 07. Lifting

## 1. Trait

```rust
trait SmirLifter: Send {
    fn source_arch(&self) -> SourceArch;
    fn lift_insn(addr, bytes, ctx) -> Result<LiftResult, LiftError>;
    fn lift_block(addr, mem, ctx) -> Result<SmirBlock, LiftError>;
    fn lift_function(entry, mem, ctx) -> Result<SmirFunction, LiftError>;
}
```

## 2. LiftResult

```rust
struct LiftResult {
    ops: Vec<SmirOp>,
    bytes_consumed: usize,
    control_flow: ControlFlow,
    branch_targets: Vec<GuestAddr>,
}
```

## 3. ControlFlow

`ControlFlow` models fallthrough, direct branch, conditional branch, register/memory indirect branch, call, return, trap, and syscall. It is an instruction-level result used by block/function lifting to create terminators and discover successor blocks.

## 4. LiftContext

`LiftContext` carries:

```text
arch
vreg_alloc
block_alloc
guest_pc
endian
known_functions
symbols
block_cache
extended_imm
```

Hexagon uses `extended_imm` for constant extenders. Other architectures use it as inert state.

## 5. x86-64 lifting

The x86 lifter interleaves decoding and lifting due to variable-length instruction encoding. It handles legacy prefixes, REX, REX2/APX, VEX/EVEX/APX-EVEX forms, segment overrides, operand/address-size overrides, LOCK/REP prefixes, APX no-flags behavior, and x86-specific flag update masks.

The lifter can run in strict mode and supports lift-through-calls with a block cap. Lift-through-calls is used by JIT call-helper mode: the call is represented in SMIR, while the continuation is also lifted.

## 6. AArch64 lifting

The AArch64 lifter consumes the existing ARM decoder. It maps `SP` versus `XZR/WZR`, AArch64 conditions to SMIR `Condition`, shifts to `ShiftOp`, extends to `ExtendOp`, and supported system registers such as NZCV/FPCR/FPSR to `ArmReg` storage.

`ADDG` and `SUBG` are represented by arithmetic plus masking, which clears the tag, or with `Aarch64Lifter::set_memory_tagging(true)` by arithmetic plus an insertion of the new tag. Memory operands are translated to `Address` plus pre-ops when an index calculation must be materialized. `LDP`, `STP`, `LDNP`, and `STNP` lift to `LoadPair` or `StorePair` for W, X, S, D, and Q registers. `LDPSW` lifts to two sign-extending word loads.

The lifter rejects the following forms. Apart from the last three, their results are CONSTRAINED UNPREDICTABLE, and only the interpreter implements the choice that RAX makes. The [region compiler](../../architecture/smir.md#aarch64-guest-execution) of the software CPU does not depend on the lifter for them: it keeps their encoding on hosts that support it, or calls the interpreter from native code.

- A load pair with equal destinations, of general-purpose or vector registers.
- A general-purpose load or load pair that writes back to a register it loads.
- A pre-indexed general-purpose store or store pair of its own base register. The interpreter stores the value from before the writeback.
- `LDPSW` whose first destination is its base register, because the second load would use the new base.
- Scalar `FMAX` and `FMIN`, which return the NaN where `FMax` and `FMin` return the number, and `FRINTX`, which reports Inexact.
- The scalar pairwise forms of `FADD`, `FMAX`, `FMIN`, `FMAXNM`, and `FMINNM`.

`LDR` (literal) lifts to one `Load` for W and X registers and one `VLoad` for D and Q registers. The address is `PcRel` with the instruction's own PC as `base`, because the SMIR interpreter resolves a `PcRel` without a base against the PC at which the block was entered. Single loads and stores of B, H, and S registers are rejected in every addressing form.

`FMOV` between registers and `FCSEL` copy bits, so they lift to lane operations rather than to `Mov` or `CMove` on a V register, which do not describe the upper half of the destination. A read of an FP register is a zero-extending `VExtractLane`, and a write is a one-lane `VBroadcast`, which clears the rest of the register. `FMOV Vd.D[1], Xn` is a `VInsertLane` that keeps bits [63:0]. `FCSEL` reads both sources into temporaries before it writes, so the destination may name either source; `AL` and `NV` read only the first one. The lifter does not check `FEAT_FP16` for the half-precision forms: the region compiler does so for each instruction word.

With `LiftContext.aarch64_features` configured, all 46 pointer-authentication forms (signing, authentication, stripping, `PACGA`, authenticated branches and returns, and `LDRAA`/`LDRAB`) lift to a single typed `ArmPauth` operation framed by `ArmInstructionBegin`/`ArmInstructionCommit`; keys, algorithm, controls, `BTYPE`, and precise faults are read from guest state at execution time. Without a configured feature set the same forms are rejected explicitly in both lifter modes rather than approximated. The adjacent MTE forms (`SUBP`, `SUBPS`, `IRG`, `GMI`) retain explicit lift rejection. See `16-aarch64-pointer-authentication.md` for the support contract, frontiers, and validation obligations.

## 7. Hexagon lifting

The Hexagon lifter is packet-aware. It tracks packet-local producers for `.new` values, packet start PC for packet-relative branches, constant extenders, pending histogram ops awaiting same-packet `.tmp` vector loads, HVX vector and Q registers, control-register value transfers, GP-relative addressing, and post-increment/circular/bit-reversed addressing forms.

Unknown decoded scalar words may be re-decoded at opcode level and lifted when a regular scalar operation can be represented.

## 8. RISC-V lifting

The RISC-V lifter supports RV32/RV64 selection and extension configuration. It handles RV64I, M, A, F, D, C, and selected bitmanip/crypto/vector/CSR behavior. Some FP, crypto, and RVV instructions lift to architecture-exact SMIR operations rather than generic arithmetic.

## 9. Error handling

A lifter may fail with invalid encoding, unsupported instruction, memory error, incomplete instruction, or internal error. Strict mode must fail on unsupported instructions instead of silently emitting approximate semantics.

## 10. Lifter obligations

A lifter MUST:

1. set `guest_pc` accurately on emitted ops;
2. report `bytes_consumed` accurately;
3. emit correct `ControlFlow`;
4. include direct branch targets when known;
5. preserve architectural side effects, including flags, predicates, post-increment, system registers, and implicit operands;
6. reject instead of approximating when semantics cannot be represented.

### Source extents and x86 returns

For x86 near indirect transfers (`FF /2` and `FF /4`, Intel SDM Vol. 2, CALL and JMP), select the target width from operand size. Both default Mode16 and Mode32 with `66h` use a 16-bit target. Emit a zero-extending two-byte load for memory or a zero extension from `W16` for a register. The indirect branch consumes the resulting temporary. A call computes its target before the stack write. The `67h` override changes effective address calculation independently.

Record consumed guest bytes independently of the number of operations emitted. Branch-only instructions contribute their full encoding. An x86 near return produces `ControlFlow::ReturnTo` with the zero-extended target loaded before adjusting the stack pointer. Propagate it to the single value of `Terminator::Return`. Both native near-return selectors check that the target matches the load destination.
