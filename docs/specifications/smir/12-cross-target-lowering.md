# 12. Cross-Target Lowering

## 1. Definition

Cross-target lowering means the source guest ISA and emitted host ISA may differ. SMIR enables this by preserving guest semantics in architecture-tagged IR and delaying host mapping to the lowerer.

## 2. Mechanism

```text
source instruction
    → architecture-specific lifter
    → architecture-neutral / architecture-tagged SMIR
    → optimizer preserving region frontiers
    → host-specific lowerer
    → runtime ABI for guest state
```

The key is that `ArchReg::Arm(X0)` does not become a host x86 register until an x86 lowerer decides how to represent it.

## 3. Identity mapping

Identity mapping is used when guest and host have compatible register files and the backend chooses speed over generality. Example: x86 guest on x86 host, AArch64 guest on AArch64 host.

Pros:

- low per-op marshalling cost;
- native instructions can operate directly on guest values;
- hot loops can be extremely fast.

Cons:

- no free scratch registers unless reserved;
- guest stack pointer may conflict with host stack;
- virtual temporaries can clobber guest registers;
- lowerer must reject many otherwise-valid SMIR functions.

## 4. State-backed mapping

State-backed lowering stores guest architecture state in a memory struct. Example: `Aarch64X86_64Lowerer` with `Aarch64GuestRegs` and `RDI` state pointer.

Pros:

- guest/host ISA mismatch is straightforward;
- virtual temporaries can live in host stack slots;
- reserved-host-register hazards are explicit;
- easier to support guest state not present in host register file.

Cons:

- more memory traffic;
- more ABI code;
- every architecture register access must be loaded/stored or cached safely.

## 5. AArch64 guest to x86-64 host

[`Aarch64X86_64Lowerer`](../../../crates/smir/src/lower/cross/arm/aarch64/x86_64/mod.rs) compiles a function to host code that receives a pointer to `Aarch64GuestRegs` in `RDI`. It analyzes the whole function before it emits code:

- The most used guest X and V registers get host registers for the whole function. Each has a slot in the guest state, which the code updates before it calls a callback or exits. Temporaries get the registers that remain, or a stack slot.
- NZCV stays in RFLAGS until an instruction changes RFLAGS, and is written to the guest state only where it is still needed. In a linked region, [flag_plan.rs](../../../crates/smir/src/lower/cross/arm/aarch64/x86_64/flag_plan.rs) finds where that is: an access, a loop edge or a condition does without if the code can [repeat the comparison](../../../crates/smir/src/lower/cross/arm/aarch64/x86_64/flag_sources.rs) ([section 36 of the optimization page](09-optimization.md#36-nzcv-of-aarch64-guests-on-x86-64-hosts)). Address calculations, conditions and constants become part of the instruction that uses them.
- Slow paths, exits and the code around callbacks follow the blocks of the function and share the parts that move registers.

`HostFeatures` detects the extensions of the processor when a region is compiled. Only SSE2 is required. Without SSE4.2 or AVX2, [sequences of SSE2 instructions](../../../crates/smir/src/lower/cross/arm/aarch64/x86_64/sse2.rs) replace the integer vector, rounding and variable shift instructions that the processor lacks. Without the SHA extensions, the rounds of SHA-1 and SHA-256 [use general-purpose registers](../../../crates/smir/src/lower/cross/arm/aarch64/x86_64/hash_rounds.rs). [Instructions up to SSE4.2](../../../crates/smir/src/lower/x86_64/older_hosts/mod.rs) replace FMA, F16C, AES and PCLMULQDQ. On a processor without SSE4.2, an operation that needs one of these four calls its callback.

Host floating-point instructions run with one value of FPCR, whose rounding mode and flushing of subnormal numbers are in MXCSR. The runtime states that value with `set_fpcr`, and a function ends before an instruction that changes FPCR. Without `set_fpcr` it is the reset value, and the code tests FPCR before it computes. The exceptions that MXCSR records become the cumulative bits of FPSR before an operation or a callback uses FPSR, and at exits. The callback computes the results that differ:

- NaN results, also with FPCR.DN set. The two architectures propagate other payloads and have default NaNs of opposite sign.
- Results equal to the smallest normal number, because AArch64 detects underflow before rounding and x86-64 after it.
- With FPCR.FZ, FIZ or AH, the operations for which MXCSR newly records a denormal operand, an underflow or a division by zero. The [module](../../../crates/smir/src/lower/cross/arm/aarch64/x86_64/float_environment.rs) explains the differences.
- With FPCR.AH, the minimum and maximum of two zeros with different signs, the absolute value and the negation of a NaN, and the reciprocal steps.
- All results while FPCR has a trap enable set.

With FPCR.FIZ, AH or NEP, the instructions that [depend on them](../../../crates/isa/arm/model/src/aarch64/alternate_controls.rs) have to reach the lowerer as `OpKind::ArmHost`, which keeps their encoding. Other floating-point operations of the IR do not say which register FPCR.NEP keeps the upper elements of.

An access that finds its page in the inline TLB uses host memory directly:

- Atomic operations are locked host instructions.
- A load-exclusive records the address and the value in the frame. The store-exclusive compares the memory with this value and replaces it in one locked instruction. This does not notice a store of the same value by another CPU. Without another access of memory in between, the comparison is exact all the same: the load-exclusive may have taken place immediately before the store-exclusive, and would have read the same value there. For memory that other CPUs or threads can store to, `set_shared_memory` makes the lowerer [distinguish both cases](../../../crates/smir/src/lower/cross/arm/aarch64/x86_64/armed_monitor.rs).
- A load-exclusive of up to 8 bytes with a path to a store-exclusive that has another access on it uses an [open granule](../../../crates/smir/src/lower/cross/arm/aarch64/x86_64/open_granule.rs), if there are recent pages. It finds the page in the [`A64OpenPages`](../../../crates/smir/src/abi/aarch64/open_pages.rs) of the TLB for stores and records the host address and the version of the granule in the [`A64FrameMonitor`](../../../crates/smir/src/abi/aarch64/exclusive_monitor.rs). The store-exclusive makes the version odd with `LOCK CMPXCHG`, stores, and adds one to it. If the page or the granule is not there, `load_excl_fn` and `store_excl_fn` execute the accesses. The size that `store_excl_fn` gets has `OPEN_GRANULE` set in such a function, which asks the runtime to open the granule after it has stored.
- Other load-exclusives compare values. Before another access, native code passes their monitor on to the runtime. It does the same with every armed monitor at exits and before the CPU executes an instruction. `pass_on_monitor_fn` compares the version or loads the location again, without looking at the tag of the address. If something has been stored, the monitor is lost, which `EXIT_MONITOR_LOST` in the exit flags tells the runtime, because it is an event for `WFE`.
- `ArmHostAccess` operations load or store all registers of an instruction after one lookup.
- An `ArmHostAccess` or a sequence whose access misses calls `access_callout_fn`. If the access has a lookup of its own, `ACCESS_RETRIES` in the flags of the call permits the runtime to put the page into the TLB and return `ACCESS_REPEATS` instead of executing the instruction. Native code then starts the instruction again, of which nothing has changed the guest before the call. The runtime MUST NOT return `ACCESS_REPEATS` if the TLB had the page before the call, because native code can also have left for a reason that a translation does not change. An AArch64 host does the same, also for exclusive accesses that compare values.
- Accesses close to each other [share one lookup](09-optimization.md#13-accesses-with-one-address-translation).
- With `set_recent_pages`, a lookup starts with `A64RecentPages`, which holds the last page for each base register. A comparison with it needs no index, so a processor that predicts the comparison can start the access before it knows the entry. The lookup in the whole table is out of line and replaces the recent page.
- With `set_tagged_memory`, which replaces the recent pages, an access that misses the table looks at [`A64TaggedPages`](../../../crates/smir/src/abi/aarch64/tagged_pages.rs) out of line. It ignores the bits that the entry ignores and, if the page asks for it, compares the tag of the address with that of each granule. `ArmSequenceAccess::tags` selects the accesses of a sequence that load and store the tags instead of data. Both hosts have this lookup, and any difference leads to the runtime. See [Tagged memory](../../architecture/smir.md#tagged-memory).

Pointer authentication looks for the operands in `pauth_results_ptr` and calls the runtime if it does not find them. `ArmRuntimeOp::Sequence` lowers each A64 instruction of the sequence like one of the guest. Its temporaries are temporaries of the lowerer. If a later step can still need the runtime, the changed guest registers are temporaries until then, because the runtime executes the whole instruction from the start.

`set_linked_region` works as [section 6.1](#61-linked-regions) describes for the AArch64 host. Between two regions, all guest registers are in the guest state, and the regions share one stack frame. Three parts of the state have a form of their own inside linked regions:

- NZCV has the form that `LAHF` and `SETO` give it after a comparison, if the processor has `LAHF` in 64-bit mode. The code converts it where the runtime enters, where it returns, and around callbacks that use the guest state, so the runtime never sees this form. The form leaves bits free, so the word can also hold a marker for a comparison that an exit repeats. A marker never leaves the region either.
- A region that computes with the host leaves its MXCSR there, with exceptions that are not in FPSR yet, and enters the next region at an address in front of the ordinary entry ([linked.rs](../../../crates/smir/src/lower/cross/arm/aarch64/x86_64/linked.rs)). Regions of one jump table have the same FPCR, so the next one goes on with this MXCSR if it computes as well. Otherwise it adds the exceptions to FPSR there and restores the MXCSR of the host.
- A block that only one edge leads to does not count its predecessor's instructions separately. It adds both numbers to `retired_count` at once. An exit or callback in the block adds what is missing first.

In a region with a loop, `retired_count` and the pointers to the inline TLB can [live in host registers](../../../crates/smir/src/lower/cross/arm/aarch64/x86_64/homes.rs) that no guest register needs more often. The count goes back to the state before everything that reads it there.

The [admission gate](../../../crates/smir/src/runtime/admission/aarch64_to_x86_64.rs) refuses traps, operations of other guests and system registers that `Aarch64GuestRegs` does not have. A region contains such an instruction, and one without SMIR, as a call of the interpreter. The census test of the lowerer fails if it cannot compile an encoding that the gate accepts, and the [one of the region compiler](../../development/testing/README.md#aarch64-encoding-sweep) if a region cannot contain an instruction.

## 6. AArch64 host identity lowering

The AArch64 host path uses AArch64 native instruction emission and a trampoline that maps guest X registers and NZCV into host registers. The FP/SIMD trampoline additionally marshals V registers and FPCR/FPSR. With the inline TLB enabled, a load, store, or register pair that hits becomes the host's own instruction of the same width.

Some operations exist for this pair of guest and host only, or go through the runtime on both hosts. The SMIR interpreter does not execute them, and the optimizer treats them by their declared registers and effects:

- `ArmHost` is a guest instruction on registers that the host executes in its original encoding, after the runtime has established that it has the extension.
- `ArmHostAccess` is a load or store whose transfer keeps its encoding, at the address that the inline TLB gives. After a miss, the runtime [provides the page](#5-aarch64-guest-to-x86-64-host) or the interpreter executes the instruction, including its writeback. A load-exclusive records its address and value in the `A64ExclusiveMonitor` of the CPU, and the store-exclusive compares the memory with this value and replaces it. With `set_host_monitor`, for memory that others store to, both are exclusive accesses of the host. The runtime marks the record when it executes in between, and the store then fails.
- `ArmRuntime` reads or writes a field of the guest CPU, or has the CPU execute one instruction word. `ArmRuntimeOp::Sequence` is one guest instruction as several A64 instructions, for example an SVE instruction on a host without SVE. Its temporaries are three general-purpose registers and vector registers that the instruction does not name. A sequence can use guest memory at the address that the inline TLB gives. If the TLB does not have the address and the runtime cannot provide it, or if the checks that a sequence can start with fail, the interpreter executes the instruction. The elements of a gather or scatter each have an address of their own, which `ArmStep::Locate` replaces by the host address. After `ArmStep::RequireZero`, the interpreter executes the instruction unless a temporary is zero. `ArmStep::SelectBits` moves the bits that a mask selects in each doubleword, with `PEXT` or `PDEP`, and is a step for x86-64 hosts only. No step changes the guest before the last one of these two kinds. `ArmRuntimeOp::SelectLevel` replaces the TLBs, the jump table and the environment of pointer authentication in the guest state by those of another exception level, which the runtime has put into an `A64LevelTables` of the CPU. No access of guest memory may follow it in the region.

`Aarch64X86_64Lowerer` accepts the first two for the encodings that it translates, which `lowers_encoded_instruction` and `lowers_encoded_access` report, and the sequences whose steps it can all translate, which `lowers_sequence` reports.

### 6.1. Linked regions

With `Aarch64Lowerer::set_linked_region`, a region works with the host registers whose guest registers it never names, or [names less often](09-optimization.md#24-guest-registers-that-a-crowded-aarch64-region-leaves-in-memory) than it can use them otherwise. It saves their guest values in the register file when it starts and restores them when it ends. They serve as scratch registers, as homes of often used slots such as guest SP and X30, as homes of temporary values, and for host addresses that [several accesses share](09-optimization.md#13-accesses-with-one-address-translation). Without this mode, every such use saves a host register on the stack.

A linked region has a second entry for other regions. Where it ends, it looks up the guest PC in `A64JumpTables` and branches to the region found there, with the guest registers live in host registers. The runtime decides which regions a table contains. Before a region runs, it checks its limit, which stands for the [instruction budget and the exit request](09-optimization.md#19-one-check-for-the-budget-and-the-requests-of-the-runtime), and the alignment of SP if it needs it. It then clears PSTATE.BTYPE. A branch that sets BTYPE therefore records it in `typed_link` together with the retired count. If native code returns with the same count, the first instruction of the target has not executed, for example because it faults, and the runtime restores BTYPE.

Before a call of the runtime, native code stores V0 to V31, FPCR and FPSR of the guest if the host registers hold them, and gives the callback the FPCR of the host. A callback MUST NOT expect a clear FPSR, which keeps the flags of the guest. Native code writes these two registers only if their value changes, because a write takes longer than the comparison.

The [Cortex-M region compiler](../../../crates/isa/arm/src/cortex_m/jit/emit.rs) uses this lowerer and the one in the previous section. It keeps the registers, the condition flags and the special registers of the M profile in `Aarch64GuestRegs`.

## 7. x86 guest on AArch64 host

[`lower_x86_region`](../../../crates/smir/src/lower/aarch64/x86/mod.rs) compiles a function whose blocks hold one guest instruction each. It never fails because of one instruction. An instruction for which it has no code becomes a call of `insn_fallback_fn`, which runs the interpreter of the vCPU, and the function continues behind it. The call names `SYSCALL`, `SYSRETQ`, `IRETQ`, `REP MOVS`, `REP STOS`, `RDTSC` and `RDTSCP` in its argument `info`, so that the runtime can run them without the decoder. The function MAY always use the interpreter instead. `SYSCALL`, `SYSRETQ` and `IRETQ` of 64-bit code make this call only if [`X86A64ExtState::level_changes`](../../../crates/smir/src/abi/aarch64/x86_guest.rs) does not permit them or if an operand is unusual. Otherwise native code selects one of the two elements of `levels` and stores in `entered` which change it was. The runtime has to take that over before it uses CS, SS or the state of a level. If an instruction calls the interpreter because its operand missed the inline TLB, `info` says whether the instruction writes the operand, and the runtime fills the entry afterwards. An instruction that certainly accesses its only memory operand calls `host_address_fn` of `X86A64ExtState` first. This function fills the entry and returns the host address, or 0 if the interpreter has to run the instruction. It can set the accessed and dirty bits of the page, so nothing else in the instruction may fault behind the call.

- RAX to R15 are X0 to X15, PSTATE holds SF, ZF, CF and OF, and X23 and X24 hold AF and PF. `Aarch64GuestRegs` holds R16 to R31, and `X86A64ExtState` holds the control state.
- PSTATE.C equals CF. Subtractions invert the host's carry, unless a condition that directly follows consumes the flags in the form of the host.
- Backward liveness of registers and flags decides which results an instruction computes.
- A store or helper call that can end an instruction comes before the first change of a guest register or flag, so that the interpreter can repeat the instruction. Only repeated string instructions commit the state of each element, or of each block of elements in one page.
- `X86A64RegionOptions` selects the memory ordering, and with `no_memory` and `no_control_transfer` sends those instructions to the interpreter.
- `X86A64ExtState` holds the system registers that native code reads or changes, and `rights`, with which the runtime allows `CLI`, `STI`, `CLAC`, `STAC`, `SWAPGS`, `RDFSBASE` and its relatives, reads of control registers, and `MONITOR` and `MWAIT`. An instruction without its right calls the interpreter. `STI` records in `interrupt_shadow` up to which retired count interrupts are inhibited.

A region ends at a guest address that it does not contain. It looks up the address in the jump cache of the runtime and branches to the region found there with all registers live. The cache consists of two tables of `X86A64JumpEntry`, one for regions that keep XMM0 to XMM15 in host registers and one for the others. Each table holds every region with the entry that expects control from its kind. The [crossing entry](../../../crates/smir/src/lower/aarch64/x86/entry.rs) of a region loads or stores the vector registers first. An address belongs to a group of four entries. The code compares them in the order of their index XOR 0, 1, 2 and 3, starting with the entry that the low bits of the address select. The tables MUST have the alignment of a group, and an unused entry MUST have a tag that belongs to another group. If a table does not have the address, `find_region_fn` searches the regions of the runtime and returns a host address, or 0 to leave native code. The result `REGION_UNREADABLE` says that the guest cannot fetch the instruction. The region then calls `insn_fallback_fn` for this address, which delivers the page fault. Backward edges and entries test whether [`retirement_limit`](09-optimization.md#19-one-check-for-the-budget-and-the-requests-of-the-runtime) covers another pass. If it does not, a routine of the region looks for requests of other threads, compares the budget and raises the limit.

An access compares its address with the [last page of its base register](09-optimization.md#27-the-last-page-of-each-base-register), or belongs to a [window](09-optimization.md#13-accesses-with-one-address-translation) or a [loop](09-optimization.md#14-loops-with-translations-from-in-front-of-them) with a translation of its own. X19 to X22 and X29 are for temporary values, X30 is a scratch register that can still have the translation of the access before. The fast copy of a loop can keep two translations in X29 and X22. Code behind a `BL` that such a loop calls MUST keep both, unless the pass that looks for writes of them knows the routine.

Vector, floating-point, MMX and x87 instructions are lowered as whole instructions by [`x86_simd/`](../../../crates/smir/src/lower/aarch64/x86_simd/mod.rs):

1. The operations of one instruction are executed symbolically into a graph of 128-bit lanes, scalars, loads and stores. The architectural state changes only at the end of the graph.
2. Selection replaces nodes with AArch64 instructions, and scratch registers are assigned within the instruction. V0 to V15 hold bits 127:0 of XMM0 to XMM15. `X86A64ExtState` holds the remaining vector bits, opmasks, MXCSR, MMX and x87 state. It lies `X86A64ExtState::DISTANCE` bytes behind the start of `Aarch64GuestRegs`, so that native code addresses both with X28. A runtime MUST place them in this way.
3. Checks for operands with a different result on AArch64 come before the first change of guest state. They branch to a call of `x86_aarch64_op_helper`, which executes the same SMIR operations in the SMIR interpreter.
4. An operation without a graph, or an instruction that needs more scratch registers than there are, becomes the same helper call unconditionally.
5. The set of upper register parts that are known to be zero passes from one instruction to the next, so that a VEX or EVEX instruction stores zeros only where they are missing.
6. V16 to V31 keep loaded and stored 16-byte values for later instructions. A kept value always equals its copy in memory. A path around an instruction, for example through the helper, MUST load the values that the code behind it expects.
7. The head of a loop has a fixed set of kept values and zero parts, which every edge to it establishes. The first emission of a region finds them, and a second one uses them. `peel_loops` copies the first iteration of a loop that clears parts in every iteration. If an edge to the head does not establish the set, the code of the first emission is the result.

If the helper finds an exception, the region ends before the instruction with unchanged guest registers and memory. The direct CPU then executes the instruction and raises the exception. The [architecture page](../../architecture/smir.md#vector-floating-point-mmx-and-x87-instructions) lists the instructions that always use the helper.

## 8. RISC-V guest on both hosts

`RiscVX86_64Lowerer` and `RiscVAarch64Lowerer` compile RV32 and RV64 regions with one [region compiler](../../../crates/smir/src/lower/cross/riscv/engine/mod.rs) and a host assembler each. The host function receives a pointer to `RiscVGuestRegs`. The compiler:

- assigns the most used integer, FP and vector registers and the temporaries of a region to host registers, and writes changed ones to the state only at exits and before helpers that read them;
- tracks the vector type and, where it is constant, the vector length through the region, starting with the `vtype` that the runtime expects at the entry;
- computes FP and vector results with host instructions and lets the host collect the exception flags. Paths outside the main path replace NaNs with the canonical NaN. AArch64 detects underflow before rounding, so the path for a result at the smallest normal number repeats the operation with a result of twice the size;
- lowers a comparison and its reader as one group and refuses a condition without a comparison in the same block, because these guests have no status flags;
- uses the shifted operands that the [optimizer](09-optimization.md#64-definitions-in-front-of-their-reader) forms, and leaves out the mask of a shift count that the host masks itself;
- defers a change of the rounding mode until an operation depends on it, and names the mode in host conversions that can encode it. Arithmetic that names another mode than `rne`, or takes `rmm` from `frm`, rounds to nearest and corrects the result by its exact error;
- places vector constants behind the code and loads them relative to the PC;
- accesses guest RAM through the inline TLB, on an AArch64 host [behind the last page of each base register](09-optimization.md#27-the-last-page-of-each-base-register), and performs AMOs with the atomic instructions of the host when the runtime allows it. If the runtime asks for it, loads that decide a branch [expect their host address](09-optimization.md#22-loads-that-expect-their-host-address) from `RiscVGuestRegs::distances` and count their mistakes in `distance_mistakes`;
- turns an `LR` and the `SC` that follows it into a compare-and-swap if no other memory access lies between them;
- reads and writes the trap, status and scratch CSRs in the hart, whose layout the runtime passes in `RiscVHartLayout`;
- places the paths for misses, special values and exits after the main path.

## 9. Memory cross-targeting

Memory is the most important cross-target boundary. A lowerer must not assume host virtual address equals guest virtual address unless that is proven by the machine backend. Helper calls are the general solution for MMU, MMIO, permissions, page faults, and self-modifying code.

## 10. Flags cross-targeting

Flags may be:

- held in native host flags;
- recomputed into guest state;
- materialized from lazy descriptors;
- stored in architecture-specific fields (`rflags`, `nzcv`);
- elided when dead.

Cross-target lowerers must handle guest flag conventions even when the host has different flags.

## 11. Failure model

Cross-target lowering is partial by design. Failure to lower a region is not an emulator failure; it is a request to run the interpreter. This is a correctness-preserving boundary.

## 12. A32 and Thumb guests on both hosts

The [region compiler](../../../crates/smir/src/lower/cross/arm/aarch32/region/mod.rs) for A32 and Thumb code does not go through SMIR operations. It has its own region form, because most instructions of these guests can be conditional, and because R15, the shifter carry and writeback belong to single instructions:

- [`decode`](../../../crates/smir/src/lower/cross/arm/aarch32/region/decode/mod.rs) turns a `DecodedInsn` of the shared decoder into an [`Op`](../../../crates/smir/src/lower/cross/arm/aarch32/region/op.rs). It uses the `RegionConfig` of the CPU, for example its architecture version, `FPSCR` modes and data endianness. An instruction without an operation becomes a call of the runtime, or a step of the interpreter if a device has to see it at its time or if it can stop the CPU. Decoding refuses nothing.
- A [driver](../../../crates/smir/src/lower/cross/arm/aarch32/region/emit.rs) shared by both hosts lays out the blocks, puts consecutive instructions with the same condition behind one branch or has the host [select](../../../crates/smir/src/lower/cross/arm/aarch32/region/selects.rs) their results, places the code at a return address [behind the call](../../../crates/smir/src/lower/cross/arm/aarch32/region/calls.rs), and tells the host which of the N, Z, C and V flags a later instruction or an exit can observe.
- The [AArch64](../../../crates/smir/src/lower/cross/arm/aarch32/region/aarch64/mod.rs) and [x86-64](../../../crates/smir/src/lower/cross/arm/aarch32/region/x86_64/mod.rs) emitters produce the code of one operation. They work with [`A32NativeState`](../../../crates/smir/src/abi/aarch32/region.rs).

The code subtracts its instructions from the budget before they run and leaves the region if they do not fit. [One subtraction](../../../crates/smir/src/lower/cross/arm/aarch32/region/budget.rs) covers several blocks that follow each other, and at least each loop, each return address and each entry from another region has one. An instruction that needs the runtime has a numbered site. The runtime fills the inline TLB and has the access repeated, executes the decoded instruction itself, for example a floating-point instruction with an unusual operand, a system instruction or an access to two pages, or has the interpreter run it. Native code then continues behind the instruction, or leaves with the state that the CPU already has.

Processes of `rax-user`, the boards, the C API and an [AArch64 CPU in AArch32 state](../../architecture/smir.md#32-bit-programs-on-an-aarch64-cpu) use this compiler. Each of them implements [`RegionEnv`](../../../crates/isa/arm/src/aarch32/jit/mod.rs) for its translation, its memory and its exceptions. A region and the state in `A32NativeState` do not depend on it. The table has the time of an instruction of a 32-bit program at EL0 of an AArch64 CPU in ns, on an Apple M4 Max and with stage 1 translation. The interpreter used to build an `Armv7Cpu` for each instruction.

| Loop | Interpreter | Native code |
|---|---:|---:|
| Checksum, A32 | 450 | 0.36 |
| Checksum, T32 | 425 | 0.32 |
| Copy, A32 | 550 | 0.29 |

A 32-bit BusyBox below the bundled AArch64 kernel hashes 1 MB with `sha256sum` in 0.2 s. A `read` or `write` of one byte takes 1.3 µs instead of 70 µs.

The [architecture page](../../architecture/smir.md#aarch32-and-thumb-regions) lists which instructions run in which way. Sections [14.1](09-optimization.md#141-loops-of-a32-and-t32-regions) and [26](09-optimization.md#26-regions-of-32-bit-arm-guests) of the optimizations describe how the compiler shortens the code.

## 13. What the interpreter still executes for AArch64 guests

An AArch64 CPU interprets an instruction either because no region runs at its PC, or because native code calls the interpreter in the middle of a region. [`RAX_JIT_STATS=1`](../../reference/environment-variables.md#rax_jit_stats) counts both by [cause](../../../crates/isa/arm/src/aarch64/jit/interpreted.rs). The table has the counts of 1 January 2027 for the bundled Linux kernel, from its start to `poweroff -f` in a root file system with a 32-bit BusyBox, and for 62 AArch64 programs of `tests/fixtures/user/linux` in `rax-user`. The numbers for two CPUs are sums. They vary from boot to boot because the timer follows the host clock and an idle CPU runs a loop. Most native instructions of the programs belong to `rseq`, which loops until a signal or another thread interrupts it, so this number varies too.

| Instructions | AArch64 host, 1 CPU | AArch64 host, 2 CPUs | x86-64 host, 1 CPU | x86-64 host, 2 CPUs | AArch64 host, programs | x86-64 host, programs |
|---|---:|---:|---:|---:|---:|---:|
| Native | 151,277,852 | 176,583,042 | 154,442,942 | 249,903,998 | 243,411,338 | 221,293,271 |
| No region: cold code | 5,055,983 | 8,254,583 | 5,115,334 | 8,844,378 | 1,585,839 | 1,613,960 |
| No region: budget | 155 | 147 | 161 | 253 | 0 | 0 |
| No region: given up | 116 | 666 | 159 | 1,224 | 0 | 0 |
| No region: uncompiled | 0 | 265 | 0 | 561 | 0 | 0 |
| No region: stack alignment, state of the CPU, native code off | 0 | 0 | 0 | 0 | 0 | 0 |
| Called: device | 34,989 | 35,384 | 34,999 | 35,810 | 0 | 0 |
| Called: observed page | 0 | 3,372 | 0 | 22,044 | 0 | 0 |
| Called: code page | 70 | 34 | 66 | 58 | 0 | 0 |
| Called: missed page | 0 | 2 | 0 | 9 | 34 | 0 |
| Called: other access | 1 | 72 | 0 | 702 | 90 | 0 |
| Called: exception or operation | 1 | 0 | 6 | 1 | 0 | 0 |

Each cause that is left has a reason:

- Cold code has not been the target of 64 jumps. No address was interpreted more than 1,000 times.
- The budget is what remains of a turn or slice. A CPU ends one early in front of a loop or block that needs more than the rest, [if it has used half of it](../../architecture/smir.md#the-end-of-a-turn).
- Native code gives up at a `MSR DAIFClr` that unmasks a pending interrupt, and at an access of a device that raises one. The CPU then takes the interrupt.
- `WFI` has no native form, because it ends the turn.
- An access of a device can raise an interrupt, stop the VM or read the time, so the interpreter executes the instruction with the exact state and count. In this boot, these are accesses of the PCI configuration space, the interrupt controller and the UART. The CPU [remembers the translation](../../../crates/isa/arm/src/aarch64/jit/device_pages.rs) of such a page.
- A page is observed while another CPU may have a reservation in it that only the memory system knows. In this boot, the interpreter makes these reservations in cold code. `STLR` and `DC ZVA` then have to clear them there.
- A store to a page with compiled code discards the code that it changes.
- Other accesses are exclusive ones whose monitor the memory system has. The missed pages belong to store-exclusives of programs with threads, which cannot be tried again with the monitor of the host.

The counts of cold code depend on the threshold. All other causes together are less than 0.03 % of the instructions.

Four causes have become rare or have gone. The numbers are from the same boots and programs before the change:

- The rest of a turn was interpreted if the next loop did not fit, which was 33,175 instructions with one CPU on an AArch64 host and 32,807 on an x86-64 host.
- The first access of a page after the TLB had lost it was interpreted if it was an atomic, exclusive or ordered one, or a `DC ZVA`. This was 22,234 and 3,936 instructions. The runtime now only provides the page, and [native code tries again](#5-aarch64-guest-to-x86-64-host).
- In `rax-user`, each `SVC` was interpreted, and so was the code behind it, which was never the target of a jump. The programs had 60,991 and 32,206 of these calls. On an AArch64 host, 167,236 instructions were at addresses that had been interpreted more than 1,000 times, and 91,468 on an x86-64 host.
- An instruction whose vector registers the guest may not use kept the whole region around it from being compiled. Now it ends the region.
