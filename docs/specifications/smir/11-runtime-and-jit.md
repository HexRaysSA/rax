# 11. Runtime and JIT

## 1. Cargo feature

`smir-jit` is enabled by default in `Cargo.toml`. Runtime dispatch may still disable promotion by environment or safety gate.

## 2. Runtime module

`crates/smir/src/runtime/` provides the executable-code bridge. It is gated by the `rax-smir` feature `jit`, which `smir-jit` enables, and includes host-specific support for x86-64 and AArch64.

## 3. x86 GuestRegs

`GuestRegs` layout:

```text
gpr[32]
rflags
exit_pc
ctx
load_fn
store_fn
fs_base
gs_base
call_fn
```

GPR indices are x86 register encodings. APX R16-R31 are present in the state even when the host has no corresponding physical GPR path.

## 4. AArch64GuestRegs

`Aarch64GuestRegs` layout:

```text
x[31]
sp
pc
nzcv
fpcr
fpsr
v[64]
ctx
load_fn
store_fn
exclusive_addr
exclusive_size
exclusive_valid
vec_load_fn
vec_store_fn
exit_flags
x86_apx_enabled
x86_tbm_enabled
x86_tbm_mode_valid
pauth_context
pauth_fn
x86_retired_count
host_fpcr
atomic_rmw_fn
cas_fn
cas_pair_fn
fp_op_fn
simd_op_fn
loop_budget
retired_count
retirement_budget
read_tlb_ptr
write_tlb_ptr
insn_fallback_fn
pair_load_fn
pair_store_fn
load_excl_fn
store_excl_fn
clear_excl_fn
x86_flags_shadow
x86_fs_base
x86_gs_base
x86_call_fn
exit_reason
exit_request_ptr
vec_pair_load_fn
vec_pair_store_fn
x86_ext_ptr
access_callout_fn
instruction_helper_fn
user_read_tlb_ptr
user_write_tlb_ptr
jump_table_ptr
typed_link
pauth_results_ptr
pauth_environment
vectors_live
exclusive_monitor_ptr
exclusive_pair_fn
page_changes_left
page_change_pc
page_loop
retirement_limit
distances
pass_on_monitor_fn
```

The vector array stores V0-V31 as two `u64` words each. New fields are appended
so that the existing trampoline and helper offsets remain stable. Bit 0 of
`exit_flags` distinguishes a recorded native exit from an ordinary return;
bits 1 and 2 encode an AArch32 CPSR.T value and its validity, respectively.

`vec_load_fn` and `vec_store_fn` take `(state, addr, register, size)`.
`vec_pair_load_fn` and `vec_pair_store_fn` take
`(state, addr, first, second, size)`, where `size` is the 4, 8, or 16 bytes of
one register. All four access the V slots in `state` and return 1, or return 0
to refuse the access. A refused pair access has changed neither registers nor
memory. `read_tlb_ptr` and `write_tlb_ptr` point to the 1024-entry inline TLB
of the current exception level, and a null pointer sends every access of that
kind to its helper. Linked AArch64 regions do not test for null pointers, so
their runtime passes a table without valid entries instead. Regions of x86
guests do not test for them either. They compare an address with the tag before
they remove its page offset, so that an entry without a page MUST be
`A64FastTlbEntry::empty` for its index. Linked AArch64 regions also use the
host address from an entry [for several accesses](09-optimization.md#13-accesses-with-one-address-translation),
until the next callback at the latest. `user_read_tlb_ptr`
and `user_write_tlb_ptr` are the TLBs of `LDTR` and `STTR`.

`access_callout_fn` executes one load or store, and `instruction_helper_fn` one
other instruction, in the middle of a block of AArch64 guest code with the
semantics of the interpreter. Both take the guest PC and the number of
instructions of the block before it, work on the complete register file in
`state`, and return 0 if native code has to leave at `pc` and 1 if it continues
behind the instruction. `access_callout_fn` takes
`(state, guest_pc, completed, addr, bytes, access)`, where `access` has the
`ACCESS_*` flags. With `ACCESS_RETRIES` or `ACCESS_REPEATABLE`, it can also return
`ACCESS_REPEATS`. It has then only [provided the page](12-cross-target-lowering.md#5-aarch64-guest-to-x86-64-host)
or the monitor of the host, and native code executes the instruction again.
`jump_table_ptr` points to the entries of other regions that a linked region
branches to, and `typed_link` records the last such branch that set PSTATE.BTYPE;
see [linked regions](12-cross-target-lowering.md#61-linked-regions).

The runtime of AArch64 guests uses the fields from `pauth_results_ptr` to
`exclusive_monitor_ptr`, and a null pointer turns
the feature off. `pauth_results_ptr` points to recorded results of pointer
authentication. Native code uses those that were recorded with the number in
`pauth_environment`, which stands for the keys, controls and features.
`exclusive_monitor_ptr` points to the `A64ExclusiveMonitor` of the CPU, with the
address and the size of the last inline load-exclusive. It has its value too in a
CPU without peers. Code for other CPUs uses the monitor of an AArch64 host and
counts the store-exclusives that failed in a row. Code for an x86-64 host has an
`A64FrameMonitor` in its frame instead. `pass_on_monitor_fn` takes `(ctx, monitor)`, arms the
monitor of the memory system in its place, and returns 0 if the location has changed since
the load-exclusive. A runtime without this function gets a call of `load_excl_fn`.
`vectors_live` is not 0 while the host registers hold the V
registers, FPCR and FPSR of the guest, so that callbacks transfer them too.

`page_loop` has the translations of a [loop with two copies](09-optimization.md#14-loops-with-translations-from-in-front-of-them)
that no register holds. `retirement_limit` is the count up to which linked regions
retire instructions before they look at `retirement_budget` and at
`exit_request_ptr` ([section 19 of the optimizations](09-optimization.md#19-one-check-for-the-budget-and-the-requests-of-the-runtime)).
The runtime MUST call `Aarch64GuestRegs::allow_retirement` before it enters one.
Regions of x86 guests use the same field with a longer distance. Their runtime MUST
call `allow_x86_retirement` instead, `charge_x86_retirement` when an exception takes the
place of an instruction, which uses up a part of the budget without a retired
instruction, and `end_x86_slice` behind a function that has made a request to leave
native code.

`distances` has the last distance between guest and host addresses for each base
register of an x86-64 guest. Two base registers of an AArch64 guest share one. Some loads
[expect it again](09-optimization.md#22-loads-that-expect-their-host-address). For an
x86-64 guest, they count down `page_changes_left` if they find another one, and the
runtime sets the counter to 0 again after it has looked at it.

### 4.1. AArch32GuestRegs

This state serves blocks that come from the AArch32 and Thumb lifters, which the root JIT tests run. The software CPUs and `rax-user` do not use it: their [region compiler](12-cross-target-lowering.md#12-a32-and-thumb-guests-on-both-hosts) has the state `A32NativeState` and covers more instructions than the gates described below.

`Aarch32GuestRegs` is the AArch32 scalar identity-bridge state:

```text
r[16]
cpsr
```

On an AArch64 host, the bridge zero-extends AArch32 R0-R15 into W0-W15 of a temporary `Aarch64GuestRegs` state, imports CPSR.NZCV into PSTATE.NZCV, executes the lowered block through the existing AArch64 identity trampoline, and narrows W0-W15 back to 32 bits. CPSR bits N, Z, C, and V are replaced on return. Every other CPSR field is preserved from the entry snapshot except when a validated interworking exit explicitly exports a new CPSR.T value.

Native admission is fail-closed. The current AArch32-to-AArch64 scalar gate accepts W32 regions over R0-R14 from either A32 or T16/T32 without hidden instruction predication, with exact integer operations covered by the lowerer: moves, add/subtract with carry or borrow, integer comparisons and flag-setting arithmetic, logical operations with no flag update or the exact T16 N/Z update, immediate shifts with no flag update or the exact T16 N/Z/C update, T16/T32 register-controlled shifts and rotates with their exact low-byte count and optional N/Z/C update, unflagged rotates, multiply with no flag update or the exact T16 N/Z update, multiply-add/subtract, signed/unsigned division, count-leading-zero, bit reverse, byte reverse, signed/unsigned byte and halfword extension, and bitfield operations. It also admits closed direct control-flow graphs, including backward edges. Condition-code terminators must be preceded immediately by a `TestCondition` whose virtual destination is consumed by that terminator; the lowerer folds the pair into AArch64 `B.cond` without materializing a host register. Thumb `CBZ`/`CBNZ` instead retain their R0-R7 operand as the terminator condition and lower to register `CBZ`/`CBNZ`, leaving NZCV unchanged. A32 and Thumb condition codes EQ, NE, CS/HS, CC/LO, MI, PL, VS, VC, HI, LS, GE, LT, GT, and LE map directly to the corresponding NZCV predicate. Every successor must name a present block; phi nodes, locals, parity predicates, indirect memory control flow, speculative indirect target lists, and value-returning terminators fail closed. A direct A32/Thumb `BL` call is admitted only when the block's final W32 operation writes the exact continuation address (with Thumb bit 0 set where applicable) to R14, the direct target and continuation are valid 32-bit aligned guest addresses, and no SMIR arguments are present. With `Aarch64Lowerer::set_guest_call_exits(true)`, the R14 write executes before a native-exit stub records the callee PC and returns to the dispatcher. A32/T16 `BX Rm` over R0-R14 lifts to a register-indirect terminator; after the same gate admits it, `Aarch64Lowerer::set_guest_indirect_exits(true)` records the zero-extended W32 value `(Rm & 0xfffffffe)` as the dispatcher PC and exports Rm bit 0 as CPSR.T. A32-immediate and T32-immediate `BLX` carry the destination execution state separately from the architectural PC: A32 enters Thumb at a halfword-aligned target and T32 enters ARM at a word-aligned target. A32/T16 `BLX Rm` over R0-R14 derives CPSR.T from target bit 0 and records `(Rm & 0xfffffffe)` as PC after writing the source-state return address to R14. `BLX LR` first snapshots old R14 into the sole admitted materialized W32 virtual call target, preserving the architectural read-before-link-write order through optimization. These forms require `Aarch64Lowerer::set_guest_interworking_call_exits(true)`. Every interworking exit uses non-flag-setting AArch64 operations and returns to the dispatcher without emitting native `BR`/`BLR` through guest data. Generic direct-function, ordinary indirect-call, runtime, argument-bearing, and PC-register forms remain disabled. Frontier blocks remain present but are excluded from admission and lowered as native-exit stubs. `run_aarch32_identity_until_exit` returns the recorded PC for compatibility; `run_aarch32_identity_exit` additionally distinguishes a valid exit to address zero from an ordinary return. `run_aarch32_identity` discards the exit result. R15 is excluded from data operations because AArch32 reads of the program counter have pipeline and alignment semantics rather than ordinary W15 identity semantics.

The complete A32 data-processing register-shifted-register opcode space—`AND`, `EOR`, `SUB`, `RSB`, `ADD`, `ADC`, `SBC`, `RSC`, `TST`, `TEQ`, `CMP`, `CMN`, `ORR`, `MOV`, `BIC`, and `MVN`—lifts through `ArmDpRegShift`. The shifter consumes `Rs[7:0]`: zero preserves shifter C, LSL/LSR distinguish counts equal to and greater than 32, ASR sign-fills at and above 32, and nonzero ROR is modulo 32 with C equal to result bit 31. Logical S forms update N/Z/C and preserve V; arithmetic S forms update N/Z/C/V; flagless forms preserve NZCV, except that ADC/SBC/RSC still consume incoming C as data. Test/compare forms have no destination. MOV/MVN have no first operand. The decoder retains `Rs` explicitly rather than conflating bits 11:7 with an immediate count. The lifter validates the fixed Rn/Rd fields and excludes R15 in every relevant operand. The interpreter, optimizer metadata, fail-closed runtime gate, and AArch64 lowerer preserve every Rd/Rn/Rm/Rs equality partition by snapshotting the shifter operands before the destination write. Dead-flag elimination may remove the output update; carry remains a live input only for ADC/SBC/RSC or for a logical form whose C output remains requested.

The memory-aware form of the gate additionally admits A32 `LDR`, `LDRB`, `LDRH`, `LDRSB`, `LDRSH`, `STR`, `STRB`, and `STRH` over R0-R14. Immediate offset, pre-index, and post-index forms are supported; positive register offset/pre-index forms are admitted when the address is representable as base plus an unshifted index or `LSL #0..3`, and post-index register writeback admits the validated W32 add/subtract shifter forms. A32 immediate literal forms of all five load widths/sign variants freeze `(instruction_address + 8) ± immediate` modulo 2^32 into a bounded SMIR absolute address. Literal destinations may be R0-R14 and have no writeback; predicated, load-to-PC, store-from-PC-base, writeback-PC-base, and register-offset-PC-base shapes fail closed. Other unsupported register-address forms and load/writeback destination-base aliases also fail closed. Pre- and post-index writeback operations are emitted after the helper access, so a helper fault leaves both the destination and base uncommitted. The AArch64 memory-helper lowerer has an explicit W32 address mode for this bridge: effective-address additions wrap modulo 2^32 before the AAPCS64 helper receives the zero-extended address, bounded literal addresses are materialized directly into W1, and successful load results are canonicalized through W0 before state storage so a sign-extended byte or halfword can be reused as a 32-bit address. `Aarch32MemHelpers` supplies the opaque context and load/store callback addresses; `run_aarch32_identity_with_mem` returns the recorded fault or frontier PC.

A32 and T32 `LDRD`/`STRD` decode through the SMIR `LoadPair`/`StorePair` operations for validated adjacent even register pairs. In helper mode, `LoadPair` performs both scalar reads while the original guest state remains frozen and publishes both destinations only after the second read succeeds. A first- or second-word load fault therefore leaves both registers unchanged. `StorePair` performs ordered scalar writes, so a successful first store remains committed if the second faults. Pair writeback occurs only after the complete pair succeeds, and the second effective address wraps modulo 2^32 independently. PC-bearing pairs and writeback aliases between the base and either pair register remain fail-closed.

A32 `LDM`, `LDMIA`, `LDMIB`, `LDMDA`, `LDMDB`, `STM`, `STMIA`, `STMIB`, `STMDA`, `STMDB`, `PUSH`, and `POP` are expanded into ordered B4 helper operations when the register list is nonempty and contains only R0-R14. The lowest-numbered listed register is transferred at the lowest effective address for all four IA/IB/DA/DB modes. Each successful transfer commits before the next helper call; if a later transfer faults, earlier loads or stores remain committed and the final base writeback is not executed. Address generation and writeback wrap modulo 2^32. R15-bearing lists or bases, A32 S-bit user-bank/exception-return forms, load/base aliases, and store/writeback base aliases remain fail-closed.

The Thumb lifter retains the decoded 2-byte or 4-byte width, normalizes architectural R13 to the identity-mapped X13/W13 register rather than AArch64 SP, and uses the Thumb `PC + 4` branch base. Direct BL writes `(PC + 4) | 1` to R14. T16 `CBZ`/`CBNZ` and T16/T32 condition-code branches become explicit two-edge SMIR terminators with an exact 2-byte or 4-byte fallthrough PC; T16 `BX` and `BLX` become the interworking dispatcher exits described above. T32-immediate `BLX` aligns the `PC + 4` base to 4 bytes before adding its signed offset. A32 and Thumb instruction addresses, fallthrough addresses, branch targets, call targets, link values, and literal addresses are restricted to the 32-bit guest address domain and wrap modulo 2^32 at its boundary. The native subset admits T16 arithmetic forms whose architectural contract updates all NZCV bits, unflagged high-register moves/adds and REV, T16 `MOVS`, `ANDS`, `EORS`, `ORRS`, `BICS`, `MVNS`, `TST`, and `MULS` with an exact N/Z-only `FlagUpdate::Specific` contract, and T16 immediate `LSLS #1..31`, `LSRS #1..32`, and `ASRS #1..32` with an exact N/Z/C contract. T16/T32 register `LSL`, `LSR`, `ASR`, and `ROR` forms lower through `ArmRegShift`: the effective count is the low byte of the count register; zero preserves incoming C when flags are requested while still recomputing N/Z; LSL/LSR distinguish counts 32 and greater than 32; ASR sign-fills for every count at or above 32; and nonzero ROR counts use modulo 32 while setting C from result bit 31. T32 independently encodes destination, value, and count registers and admits every R0-R14 equality partition. Its S bit selects either an exact N/Z/C update with V preserved or no architectural flag access. Constant propagation may replace a known count register with an immediate without changing this low-byte contract, and dead-flag elimination may erase the N/Z/C update while retaining the result semantics and removing the incoming-C dataflow dependency. The AArch64 lowerer snapshots both inputs before any destination write, produces the requested flags, and merges only their native bit positions; C/V or V therefore remain bit-for-bit unchanged as required. The SMIR interpreter performs the same selective merge after committing any preceding lazy producer. Generic shifts retain their existing six-bit SMIR count and remain separate, so LSR/ASR by 32 saturates rather than being incorrectly reduced modulo 32. Native regressions exhaust all 16 prior NZCV states across zero, sign, carry, every destination/value/count alias partition, low-byte wrap, and boundary-shift inputs while checking non-destination registers, scratch registers, and stack restoration. The subset also admits unflagged T32 arithmetic/logical/shift, multiply/divide, bit-manipulation, MOVW/MOVT, extend, and bitfield forms. It admits T16/T32 scalar single-transfer `LDR`/`STR` byte, halfword, word, and signed-load variants, including T16 register/immediate/SP-relative addresses and T32 positive immediate, scaled-register, and immediate pre/post-index forms. T16 `LDR` literal and T32 `LDR`/`LDRB`/`LDRH`/`LDRSB`/`LDRSH` literal forms freeze `Align(instruction_address + 4, 4) ± immediate` into bounded absolute-address IR; the T32 decoder retains the full positive or negative imm12 independently of `imm12[11]`. Literal destinations R0-R14 and precise helper faults are admitted, while load-to-PC and PC-relative stores remain fail-closed. T16/T32 `LDM`/`STM` and `PUSH`/`POP` without R15 use the same ordered expansion, partial-commit-on-fault, deferred-writeback, and modulo-2^32 contracts as A32; T32 `LDRD`/`STRD` uses the pair contract described above. T16 list transfers always write back; T32 forms follow their encoded W bit. Predicated data operations, nonzero IT state, rotated extend operands, RRX, other R15 data operands, R15-bearing list transfers, VFP/NEON, system state, other indirect control flow, and materialized virtual-register results other than flag-only destinations and the exact BLX-LR snapshot retain interpreter fallback until their complete architectural contracts are represented and lowered. The bridge preserves both split IT fields and all CPSR fields outside NZCV unless an admitted interworking exit explicitly updates CPSR.T.

## 5. x86-64 trampoline

`rax_smir_enter_native`:

1. preserves host callee-saved registers;
2. stores entry/state pointers on the host stack;
3. loads guest RFLAGS and GPRs into host registers;
4. calls the lowered block;
5. stores host registers and flags back to `GuestRegs`;
6. sanitizes host EFLAGS bits before returning to Rust;
7. restores host state.

Guest RSP is not loaded into host RSP. The block runs on the host stack.

A region that ends at a branch, a call or a return can leave through `rax_smir_chain` (`crates/smir/src/runtime/x86_64/chain.rs`) instead of returning. That routine looks for `exit_pc` in the table at `GuestRegs::chain_table`. If the table has an entry, it jumps to the host code of the region that starts there, and the guest registers and flags stay in their host registers. It returns to the trampoline if there is no entry, if `retired_count` has reached `chain_limit`, or if the word at `chain_stop` is not zero.

- An entry (`X86ChainEntry`, 64 bytes) holds the guest PC, the host address, the address of the region for the registers that belong to it, and two addresses for a region that keeps the frame of the trampoline: `linked_address`, and `mxcsr_address` for one that also leaves the guest MXCSR in the host. A guest PC has two slots, `x86_chain_slot(pc)` and the next one. The table of an x86 CPU has 4097 entries.
- An exit that resumes at an instruction the native code has refused returns to the trampoline. The region at that address would refuse it again.
- A region with a [vector frame](10-lowering-and-codegen.md#11-memory-helper-mode) loads and stores its vector registers itself and has an ordinary entry. The entry of another region with vector registers points to the routine for its registers: `rax_smir_chain_xmm16`, `rax_smir_chain_ymm16`, or `rax_smir_chain_zmm_k16` and `rax_smir_chain_zmm_k64` for ZMM0 to ZMM31 and 16 or 64 bits of each opmask. They load the registers and MXCSR, call the region and store them. x87 code works on `GuestRegs`, so its regions have ordinary entries, and the owner of the table loads the x87 state before a chain that can reach one.
- The owner of the table has to clear it when a translation, the mode or the code of a page changes. The x86 CPU keeps eight tables for different address spaces, modes and privilege levels, with the source pages of all entries. It translates the pages again after a flush of the TLB, and compares the code after a serializing instruction. A store to a page with compiled code sets the word at `chain_stop`.

A region that counts its instructions, and whose vector registers are in `GuestRegs` at its exits, looks for the next region itself. The lowerer calls this a link ([`jit/chain.rs`](../../../crates/smir/x86_64/src/lower/jit/chain.rs)). The region contains one sequence for each kind of link that it uses, and all of its exits, near `JMP`, `CALL` and `RET` instructions of that kind jump to it. A `CALL` and a `RET` need 64-bit or flat 32-bit operands for this. The target of a `CALL` can be a constant, a register or a word in memory. The sequence accesses the guest stack through the inline TLB or the memory helper, changes the guest RSP, counts the completed instructions and jumps to the `linked_address` of the entry. In a region that lends four registers, a `CALL`, a `RET` and a `JMP` through memory access their word themselves if its page is in the inline TLB, and the sequence only does the rest. A refused access and a target that raises #GP leave the region at the instruction, with the state in front of it.

A loop goes on while `retired_count` is below `loop_limit`. [`GuestRegs::permit_loops`](../../../crates/smir/src/abi/x86_64/registers.rs) sets the end of all loops of a run, `loop_end`, and a first limit that is at most `X86_LOOP_SLICE` = 4096 instructions ahead of the count. An edge that reaches the limit looks at the word at `exit_request_ptr` and moves the limit on, up to `loop_end`, or leaves the region ([section 20 of the optimizations](09-optimization.md#20-one-subtraction-for-a-loop-edge-of-x86-64-regions-on-x86-64-hosts)). The runtime MUST call `permit_loops` before it enters a region with loops. The x86 CPU permits 65536 instructions up to the last transfer of a chain and 262144 up to the last iteration of a loop, or the exact number that the caller has asked for.

- The frame pointer and the words of the trampoline above it stay as they are. The next region only sets RSP for its own frame. [`chain_link.rs`](../../../crates/smir/src/abi/x86_64/chain_link.rs) describes the words.
- The status flags of the guest are in the word at `[RBP+48]` instead of the host flags. A probe of the inline TLB in the next region uses this copy, and most regions replace the flags before they read them, so many transfers need neither LAHF nor SAHF. A region restores the flags at its start only if an instruction reads them there, or if a loop leads back to its first instruction and the code there needs them.
- The word can have a recipe instead: the kind and the width of the instruction that has set the flags, with its operands at `[RBP+104]` and `[RBP+112]`. The bit that is always set in the result of LAHF is clear in a recipe. Code that reads the word calls `rax_smir_chain_settle` first, whose address is at `[RBP+120]` ([`settle.rs`](../../../crates/smir/src/runtime/x86_64/settle.rs)). The routine replaces a recipe with the flags and changes no register.
- Each entry of such a region has a second one 20 bytes behind it, which `linked_address` points to. The bytes in between create the frame and store the flags for the trampoline.
- The `linked_address` of all other entries is `rax_smir_chain_unlink`. It restores the flags, removes the frame and jumps to `host_address`.
- The host has its own MXCSR at `linked_address`. A region that has loaded the guest MXCSR for its vector instructions leaves it in the host and jumps to `mxcsr_address` instead. If the next region uses MXCSR as well, this is an entry that does not load it. Otherwise it is `rax_smir_chain_release_mxcsr`, which stores the guest value in `GuestRegs`, restores that of the host and continues at `linked_address`. The runtime, a helper and a return to the trampoline therefore always find the MXCSR of the host.
- A region can [keep some of R8 to R15 in `GuestRegs`](10-lowering-and-codegen.md#11-memory-helper-mode). Its entries store them there, and its exits and links load them, so this is no part of the convention.
- A `CALL` of the first instruction of its own region stays in the region if the page of the stack has an entry in the inline TLB ([`jit/local_call.rs`](../../../crates/smir/x86_64/src/lower/jit/local_call.rs)). It stores the return address, counts and checks `chain_limit` and `chain_stop` like a link, and jumps to the block. A `RET` of this region compares its target with up to four addresses behind such calls first. Everything else goes to the link behind this code. The region needs four host registers that it does not use for the guest.

The word at `source_checks` is not zero if the CPU has to compare the code of its regions with the memory behind the next serializing instruction. A region that contains such an instruction ends there then.

`SYSCALL`, `SYSRETQ` and `IRETQ` are not part of a region. [`jit_transfer_privilege`](../../../crates/isa/x86_64/src/cpu/jit/privilege_transfer.rs) executes them between two regions with the registers in `GuestRegs`, and selects the inline TLBs and the chain table of the new privilege level. It also adds the instruction to the chain table, unless the instruction crosses a page. Its [entry](../../../crates/smir/src/runtime/x86_64/level_change.rs) has the address of `rax_smir_level_syscall`, `rax_smir_level_sysret` or `rax_smir_level_iretq` and, in place of the address of a region, the guest PC. The routine stores the registers that a function of the System V ABI can change and the flags in `GuestRegs`, calls `GuestRegs::level_change_fn` and restores them. If the function returns 1, the routine continues in the entry for `exit_pc` in the table that the function has selected. If it returns 0, the instruction has had no effect or the run loop has to see the new state, and the routine returns to the trampoline. The function returns 0 for an instruction that faults, for a pending kick, an interrupt window, a write to a page with code, a stop address and single steps, and for a table whose regions need vector, x87 or system registers that are not in `GuestRegs` yet. [`jit_run_region_end`](../../../crates/isa/x86_64/src/cpu/jit/region_end.rs) does the same for all other instructions that a region cannot contain, except `HLT`. It copies the general registers, the flags and the bases of FS and GS into the CPU, runs the function of the instruction's [`Operation`](../../../crates/isa/x86_64/src/cpu/operation/mod.rs) and copies them back with the bases, the limit and the attributes of the new segments. It also executes an instruction that native code has refused, or with which no region can start, and delivers its fault. The chain goes on in the handler and in the region for the new state. It ends behind an instruction that has an exit for the owner of the CPU, that has changed code, or whose fault the guest cannot receive.

A region that changes a register on which the selection of regions depends (CR0, CR3, CR4, EFER, XCR0, PKRU or the masks of MXCSR) returns to the loop of the chain behind that instruction without looking for the next region itself. The loop compares the registers with those at the entry, stores the general registers with the old XCR0, takes over the new state and selects another table.

## 6. AArch64 trampolines

`rax_a64_enter_native` marshals GPRs and NZCV for identity-mapped AArch64 native blocks. `rax_a64_enter_native_fp` additionally marshals V0-V31 plus FPCR/FPSR for scalar FP/SIMD regions and restores host FPCR/FPSR afterward.

FPSR bits 31:28 are the condition flags of FPSCR for AArch32 software. An AArch64 host without AArch32 does not implement them, so they stay in the `fpsr` field of the CPU while native code runs: native code for `MSR FPSR` also stores them there, code for `MRS` from FPSR merges them, and publishing the register file leaves them unchanged.

The x86 vCPU enters its [regions](12-cross-target-lowering.md#7-x86-guest-on-aarch64-host) through both trampolines. They need no admission gate.

### 6.1. Standalone x86-lifted functions

`is_x86_aarch64_native_clobber_safe_excluding` admits x86-lifted functions that a caller lowers with `Aarch64Lowerer` and runs without a vCPU. The rest of this section describes that gate. Legacy x86 GPR encodings RAX-R15 map to X0-X15. The bridge maps x86 CF/ZF/SF/OF to PSTATE.C/Z/N/V and merges only those four flags back into RFLAGS; PF, AF, control flags, and reserved bits remain from the pre-region snapshot. Eligibility rejects live PF/AF definitions or consumers, unsupported registers/virtual temporaries, memory, and flag contracts whose AArch64 carry convention is not normalized. The x86-register SBB lowering normalizes canonical x86 borrow-CF to AArch64 no-borrow-C around SBC; live CF outputs from SUB/CMP/NEG and generic CF-based unsigned conditions remain excluded. Flag-setting SBB remains eligible only when its unavailable PF/AF definitions are dead. The strict x86 lifter continues to reject the architecturally invalid APX NF ADC/SBB encodings; no-flag SBB coverage exercises the SMIR lowering contract directly.

The architecture-specific scalar whitelist admits exact register-only BMI1 BLS, ADX, BT/BTS/BTR/BTC, CLC/STC/CMC, MOV, NOT, low-byte SETcc, 16-bit register CMOVcc, 16-bit XCHG, 16-bit MOVSX/MOVZX and CBW, and APX NDD SHLD/SHRD lowering in addition to the shared scalar set. ADD, SUB, ADC, SBB, NEG, INC, DEC, AND, OR, XOR, SHL, SHR, SAR, ROL, ROR, RCL, and RCR admit legacy x86 GPR destinations at 8/16/32/64 bits; BT, its update forms, destructive SHLD/SHRD, APX NDD SHLD/SHRD, single-result signed multiply, BSF/BSR, primitive CLZ/CTZ/POPCNT, and architectural x86 POPCNT/TZCNT/LZCNT operations admit 16/32/64 bits. Exact no-flag implicit W16 MUL/IMUL pairs are also admitted, and W32 MULX/full-product forms use widening multiply rather than an unavailable W32 high-half instruction. Every admitted 8/16-bit destination path explicitly merges its result into the original x86 register after computing the narrow result and flags. W16 extension results are formed in a saved scratch register before the low word is merged, preserving the original source in destructive CBW and source/destination aliases; optimizer-folded immediate sources use the same merge path. BSF/BSR merge only their `Specific(ZF)` output into NZCV, preserving live CF/SF/OF across both full-width and W16 paths. `X86Count` preserves all NZCV bits under APX NF, implements POPCNT's represented all-zero/ZF contract, and merges only requested CF/ZF for TZCNT/LZCNT; live POPCNT PF/AF outputs still force interpreter fallback because NZCV cannot represent them. W16 multiply computes the complete product before merging either architectural half, preserving both destination upper parts and all source aliases; single-result signed multiply likewise computes into a saved scratch destination, including destructive and APX NDD source aliases. MULX with identical output registers retains the architecturally final high half at both W32 and W64. The strict APX lifter consumes opcode-69's width-dependent imm16 payload without absorbing the following instruction. Destructive W16 double shifts snapshot the original destination before computing and merging the low word. APX NDD double shifts compute through a saved scratch destination so independent-destination aliases with the base, fill, or CL count retain the original inputs; flag-setting W16 register-count forms and immediate effective counts above 16 remain excluded. Other destination-producing operations remain limited to 32/64-bit forms unless their lowerer has a separately validated x86 partial-register merge: AArch64 W-register writes zero-extend, while x86 8/16-bit writes preserve the destination's upper bits. Unsupported subregister shapes fail before native execution.

Register-only x86 CRC32C is admitted for byte, halfword, word, and doubleword data when the AArch64 host exposes FEAT_CRC32. Native CRC32C{B,H,W,X} writes Wd, exactly zero-extending the architectural x86 result while preserving NZCV; unsupported hosts retain interpreter fallback.

Guest SP/X18/X28/X30 restrictions are part of the identity-map contract and must be enforced by clobber gates or lowerer rejection.

## 7. Executable memory

`ExecMem` creates a page-aligned executable mapping. Host-specific behavior:

- non-AArch64 Unix: RW `mmap`, copy, `mprotect` RX;
- Linux/AArch64: RW `mmap`, copy, `mprotect` RX, `__clear_cache`;
- macOS/AArch64: `MAP_JIT`, `pthread_jit_write_protect_np`, copy, write-protect, `sys_icache_invalidate`. A thread MUST give up its processor once between the first `MAP_JIT` mapping of a process and the first change of the write protection ([`map_jit.rs`](../../../crates/smir/src/runtime/executable_memory/map_jit.rs)).

This is the W^X / MAP_JIT boundary.

## 8. Run methods

`ExecMem` supports:

```text
run                  x86 identity mapped block through GuestRegs
run_aarch64          state-backed AArch64-on-x86 ABI fn(*mut Aarch64GuestRegs)
run_aarch64_identity AArch64 identity mapped block through AArch64 trampoline
run_aarch64_identity_fp AArch64 identity mapped FP/SIMD block through FP trampoline
run_aarch32_identity AArch32 scalar state through the AArch64 identity trampoline
run_aarch32_identity_until_exit AArch32 scalar state plus exact frontier-exit PC
run_aarch32_identity_exit AArch32 scalar state plus unambiguous exit-valid and PC result
run_aarch32_identity_with_mem AArch32 scalar state plus MMU helper callbacks
```

## 9. Hot-block policy

The x86 VCPU hot-block JIT is on by default on supported x86-64 and AArch64 hosts: hot loops are promoted, lifted to SMIR, lowered through the selected host backend, cached, and run through W^X executable memory. The x86-64 backend lowers the SMIR of the lifter, and [optimizes it at O2](09-optimization.md#12-complexity-and-measurements) only if it cannot admit or lower it as it is. The AArch64 backend keeps one block per guest instruction and drops dead flags and copies itself. On both hosts, `RAX_JIT_VERIFY` re-runs native regions in the interpreter and compares the state.

## 10. Native exits

A native exit records a resume PC plus an explicit valid bit in runtime state and returns to the host dispatcher. The valid bit distinguishes guest PC zero from an ordinary return. Exits can replace a complete frontier block or a specific `(source block, target block)` edge. Edge exits let auto-promoted regions yield on backward edges without globally replacing the target block. Native exits are also used for helper faults, call-helper bails, interworking branches, and unsupported frontiers.

EVEX gather/scatter can return within an instruction after earlier lanes have
committed. Their append-only lane and dynamic-instruction-ordinal metadata
allow verification to reconstruct the same partial frontier, including native
loops. See [native EVEX VSIB boundaries](../../development/emulation/x86-native-vsib.md)
for the lowering, state, source-validation, and trace contracts.

## 11. Cache invalidation

Self-modifying code must invalidate decode/lift/JIT caches. Store helpers must detect writes to code pages and bail if needed.

## Generic translation cache

The standalone shared cache and per-vCPU L1 are independent of guest-specific production caches. Compilation callbacks mark each source page before reading its bytes. Marks survive publication and are released on failure, unwind, replacement, eviction, clearing or destruction. A shared lookup issues an opaque handle bound to the key, cache and publication. L1 checks publication lifetime and the SMC epoch on both fill and access. Retirement invalidates the handle before releasing marks, even when no write changes the epoch.
