# 09. Optimization

## 1. Levels

```text
O0: no optimization / debugging
O1: dead-code elimination, constant propagation and copy propagation
O2: every pass of the pipeline, including the ones that change the control-flow graph
```

`optimize_region(function, level, contract)` runs the pipeline for a region and returns its `OptStats`. `optimize_function` and `optimize_function_with_stats` are the same call with the default contract of section 3. The bare block passes that `rax_smir::optimize` also exports take live-out sets from the caller; do not run them on architectural regions.

## 2. Pipeline

O2 first folds branches and merges blocks, because longer blocks give every block pass more to work with. It then repeats rounds. A round

1. computes the live sets of all blocks (sections 4 and 5),
2. takes each block in turn through dead-code elimination (section 7), constant and copy propagation and the registered passes, again and again until none of them changes the block,
3. folds branches and merges blocks (section 9).

The live sets of the other blocks stay valid while a block changes: a pass reads only registers whose value the block has read or defined before, so no block needs more from its predecessors than at the start of the round.

A round without a change means that the blocks are as simple as their own operations allow. For Arm guests the pipeline then numbers the values of the whole function once (section 8) and continues with another round if that changed something. It ends after a round without a change or after `MAX_ROUNDS` (8) rounds. The passes of the last stage follow, once. O1 has the same rounds without the graph passes and value numbering.

A round skips a block whose operations and live-out sets are the ones with which its passes last changed nothing, so the closing rounds are cheap.

`registry.rs` lists the local and memory passes with their stage (`Round` or `Final`), their lowest level and the counter in `OptStats` that receives their changes. A pass with the level `None` is not part of any level; the tests run it all the same. `pass_names` returns the names of all passes, and `run_passes` runs a list of them, for every guest.

`OptStats` counts dead flag updates, propagated constants, dead operations, merged blocks, propagated copies, folded branches, redundant operations, and the rewrites of the local and memory passes.

## 3. Region contract

SMIR optimization works on regions, not on whole programs. The interpreter can take over at every exit of a region and then observes every architectural register and status flag. Two structures tell the optimizer where that happens.

`FunctionAttrs` belongs to the function:

| Attribute | Meaning for the optimizer |
|---|---|
| `precise_memory_exits` | A memory access that faults or is refused leaves native code at its own address. |
| `yield_backward_edges` | Native code may stop on an edge to a lower guest address. |
| `preserve_interpreter_frontiers` | Empty blocks that return stay blocks of their own. |
| `x86_instruction_retirement` | Every block is one x86 instruction that native code counts. No blocks are merged. |

`RegionContract` describes how the caller will run the native code of the function:

| Field | Meaning | Default |
|---|---|---|
| `single_entry` | Control enters at the entry block only. | Every block may be entered from outside, so no fact about a register crosses a block boundary. |
| `callouts` | Empty blocks in whose place the interpreter runs guest code. It reads and writes the complete state and continues at a successor or leaves the function. | None |
| `stops_after` | Blocks after which native code can stop, for example when the budget of a loop is used up. | None |
| `keep_blocks` | The list of blocks stays as it is, because native code counts retired instructions by block. A conditional branch may still become unconditional. | Blocks may be merged and removed. |

The default promises nothing, so it is correct for every caller that does not have callouts or stops of its own. A caller that has them must name them: a stop that the optimizer does not know about loses the register writes and flags that a later block replaces. A callout block that contains operations breaks the contract, and `optimize_region` then leaves the function as it is.

The x86-64 VM compiler uses `single_entry`. The AArch64 region compiler sets all four fields; its `stops_after` holds the blocks that close a loop. The RISC-V region compiler sets the first three; its regions can stop after every block.

## 4. Register liveness

The optimizer collects ordered register accesses, output width, conditional definitions, flag dependencies and exit behavior in one inspection of the operation contract. It interns each read and retains the destinations in reusable storage. This lets liveness use the same implicit operands as validation. The separate mutable visitor handles only operands that copy propagation can rewrite.

The liveness transfer function walks the operations of a block backward. For each operation it applies these steps in order.

1. add every architectural register at an operation where the interpreter can take over;
2. remove fully defined destinations from the live set;
3. add source registers;
4. keep a destination live when the write leaves a part of it, or when it is conditional. Only 8-bit and 16-bit writes to x86 registers leave the upper bits; the other guests define the whole register. A predicated load whose result nothing reads does not need the earlier value.

The live-out set of a block holds the registers that its terminator reads and the live-in sets of its successors. It holds every architectural register when control can leave the function after the block, which includes blocks without a successor in the function, callouts, blocks in `stops_after` and, with `yield_backward_edges`, blocks with a backward edge.

These operations count as places where the interpreter can take over:

- atomic, exclusive and guard operations, syscalls, breakpoints and undefined instructions;
- divisions that can raise an exception: those of x86 and SBPF, but not those of Arm and RISC-V, which define a result for every operand;
- RISC-V floating-point operations with a reserved or dynamic rounding mode;
- every other operation with side effects that does not access memory, except those known to complete, such as writes of flags and of floating-point status;
- the x86 state saves and restores `FXSAVE`, `FXRSTOR`, `XSAVE` and `XRSTOR`, which transfer registers that their metadata does not name;
- x86 system and x87 operations, also in their memory forms, `ENTER` and `LEAVE`: a privilege, descriptor or stack check, a disabled unit or the end of the native region can stop them without a refused access;
- ordinary memory accesses when `precise_memory_exits` is set.

Some registers have readers that do not name them: control and status registers of floating-point arithmetic, system registers, segment registers and the program counter (`has_implicit_readers` in `analysis/registers.rs`). A write to one of them is never dead, even when a later write replaces it. An operation that rounds in the mode of `FPCR` may stand between the two.

A backward edge is found from the guest addresses of the original function, before any pass runs, because a merged block has the address of its first part and the terminator of its last one.

## 5. Flag liveness

Flag liveness mirrors register liveness and ends up in the same exits. The `flags_must_write` and `flags_read` metadata must be correct for every opcode. A read of the flags through a register name, such as `NZCV`, counts as a read of all flags, and a write through that name counts as an observable write. A transform may set `FlagUpdate::None` only when none of the written flags is live.

`flags_written` and `flags_must_write` include the writers that are no integer arithmetic: floating-point comparisons (`FCmp`), `WriteFlags` and a move to `NZCV`. An omission lets value numbering take the flags from before such an operation for those behind it.

Flags can be live across an operation with `FlagUpdate::None`. This happens when value numbering removes the second of two equal comparisons after dead-code elimination has cleared the update of an operation between them. A lowerer must therefore either preserve the host flags for such an operation or prove that nothing observes them. `flags_observed_after` and `flags_observed_before` give the lowerers and their admission gates the answer of the optimizer, with the same exits, yielding edges and metadata. A gate must not use a definition of its own.

## 6. Constant propagation, copy propagation and simplification

Constant and copy propagation work within a block. Between the blocks of an Arm region, value numbering (section 8) takes over. O2 leaves constant propagation out for RISC-V, because scalar simplification finds the same constants there.

- A fact holds only for a register with plain storage. `XZR`, `x0`, `NZCV`, the program counter and registers with a view of their own never take part, because reading them back does not return the value that was written. One exception serves native replay: a temporary that holds an x86 opmask is replaced by the opmask.
- x86 8-bit and 16-bit writes invalidate a constant, because the upper bits stay. 32-bit and 64-bit writes define the whole register.
- An operation that can change state that its metadata does not list, such as a syscall or an exception, ends every fact.
- No fact reaches from one operation of a Hexagon packet to the next. The operations of a packet read the registers from before the packet.
- An operation that becomes another one loses its x86 encoding hint.
- A temporary does not take the place of an architectural register that holds a copy of it, except for RISC-V. The write of the register stays in any case, while the temporary could end there: `mov x29, sp` behind `stp x29, x30, [sp, #-32]!` reads SP and not the temporary with the written-back address.
- A copy also replaces its register in shifted and extended operands, multiply-accumulate operands, bit-field sources, addresses and stored values. There it leaves x86 registers and SP alone, because the lowerers match the operands of x86 accesses against the instruction and an access through SP has an alignment check of its own.

### 6.1 Scalar simplification

The pass `scalar-simplification` (`local/`) walks a block front to back and rewrites an operation from the definitions and the known bits of its operands. The rewritten operation computes the same result with less work or from older registers, so that dead-code elimination can remove the operations in between. It covers:

- identities, absorbing elements, equal operands and double negation;
- constants that meet in a chain of additions, logical operations, shifts or rotates;
- De Morgan's laws, AND with a complemented operand, and masks that the known bits make redundant;
- shifts and masks that extract, insert or extend a field, and chains of extensions;
- a sign extension of a 32-bit sum, difference, logical operation, negation or left shift, which becomes the 64-bit operation if the known bits exclude a signed overflow;
- rotates and byte swaps that are written as shifts and ORs;
- products with constants, and divisions and remainders by powers of two;
- selections with a known condition or equal arms, and conditions that are themselves selections or comparisons of a bit.

Known bits follow the register rules of the guest: a 32-bit x86, A64 or RISC-V zero-extending result has a zero upper half, and an 8-bit or 16-bit x86 result keeps the bits above it.

Every operation keeps its place, its guest address and its destinations, so each exit sees the same registers. A definition that the current operation overwrites is merged into it if nothing else reads it and no exit lies between the two. Operations that update flags keep their form.

A lowerer accepts fewer shapes than the IR has. `local/guest.rs` therefore lists for each guest what a rewrite may produce: x86 results keep the two-address form and name only registers without a fixed role, Arm results may use bit fields and shifted operands, and Hexagon operations stay as they are.

### 6.2 Temporaries of Arm instructions

The Arm lifters pass extended operands, long products and written-back bases in virtual registers. The lowerers match some of these sequences as a whole, so only a few rules apply to an operation that names a virtual register (`local/temporaries.rs`):

- a known result becomes a constant, which turns a `MOVZ`/`MOVK` sequence into one move;
- a 64-bit extension of a 64-bit register becomes a copy;
- a sum takes a shifted index, or a 32-bit extended one with a shift of at most 4, as its second operand;
- a sum with a long product becomes a multiply-accumulate operation;
- a written-back sum is computed in its destination register.

Two kinds of operands keep their form even if their value is known, because the AArch64 lowerer emits one instruction for them and their reader, while a constant would need instructions of its own (`is_part_of_instruction`):

- the increment, complement or negation that `CSINC`, `CSINV` and `CSNEG` select, as in `CSET`;
- the extensions of the factors of `SMULL`, `SMADDL`, `SMSUBL` and their unsigned forms.

The rule asks for the reader. The complement in `EON` with a shifted zero register has the same form but no selection behind it, and becomes a constant.

The pass `folded-addresses` (`memory/`) then moves a sum that the instruction computed in virtual registers into the address of its access. Loads and stores accept `base + (index << n) + displacement` with `n` up to 3, register pairs only `base + displacement`. The access keeps its place, width and registers. A sum in an architectural register stays an operand of its own, because every exit observes the register and folding would compute the sum twice.

### 6.3 Comparisons

No block pass changes comparisons. Compilers for x86 and Arm already use the flags of the operation that computed a value, and every exit observes all flags, so a comparison of that value with zero is not redundant in their code. RISC-V has compare-and-branch instructions, so a branch seldom tests the truth value of an earlier `SLT`.

A `FlagUpdate` is never narrowed to the live flags. Each lowerer accepts an operation with exact flag sets, mostly none or all, so a smaller set would keep the region out of native code.

### 6.4 Definitions in front of their reader

RISC-V instructions have no shifted operand and build a constant of more than 12 bits in two steps. The pass `absorbed-definitions` (`local/absorb.rs`) merges these pairs in the final stage:

- A shift by a constant becomes the `Shifted` operand of the addition, subtraction or logical operation that reads its result. `slli` and `add` form one AArch64 instruction this way. On an x86-64 host a 64-bit sum with a shift of at most 3 is one `LEA`; for the others the lowerer computes the operand in the destination or a scratch register.
- A constant and the operation on it become one constant if an AArch64 host needs no more moves for it.

The result of the definition must have no other reader, and another write must replace it before an exit or the end of the block, unless it is not live there. The operands of the definition must be unchanged at the reader, which is at most 16 operations away. The operand of a `Shifted` source is shifted at the width of the operation, so a 32-bit shift and a 64-bit reader stay separate, apart from the low half of a left shift.

The pass runs last because the other rules look for separate shifts, and because a copy of a large constant would take the place of a register.

## 7. Dead-code elimination

One backward walk over a block removes dead flag updates and dead operations with exact live sets. It therefore also removes a write to an architectural register that a later write in the block replaces, as long as no read and no exit lies between the two.

Native replay recognizes an x86 instruction by the exact sequence of its operations, and such a sequence may define a temporary twice. In a function with x86 instruction bytes, only a later write to a general-purpose register therefore makes an earlier one dead. A temporary, vector register or opmask keeps all its definitions as long as something reads one of them.

Replayed bytes read and write the registers that they encode, not those that a pass has put into the operations. An instruction with AH, CH, DH or BH is therefore replayed only if its operations still use the same registers (`x86_legacy_high_byte_registers_match`): they read every register whose old value the encoding needs, or write a part of it, before one of them replaces it, and they write every register that the encoding writes. Otherwise its operations are lowered on their own.

The other replayed instructions need no such comparison. Either the recognizer of a family compares the complete operations with the encoding, or no pass changes the operands of these operations. `replayed_registers.rs` in `optimize/tests/x86_64/` checks this: it optimizes every register-only encoding between known copies or constants of its registers and equal writes of them, and compares the registers and flags of the operations before and after.

Dead-code elimination preserves:

- memory effects;
- flag effects when live;
- architectural register writes live at exits;
- traps and exceptions;
- system effects;
- helper calls;
- floating-point status: an operation that can set a cumulative exception bit stays even if its result is dead (`has_fp_status_side_effects`), for example a comparison or a conversion to an integer;
- exact semantic escape operations.

## 8. Value numbering

The pipeline numbers values for Arm guests only, once per function. Section 12 has the measurements behind this. The pass accepts every guest, and the tests run it for all of them.

Value numbering walks the blocks in reverse post-order without rewriting the function into SSA form. Before each block it knows a number for the value of every architectural register with plain storage and for the status flags. Equal numbers mean equal values.

- A block with one predecessor starts with the state after that predecessor. A join keeps the numbers on which all predecessors agree and gives every other register a new one.
- At the head of a natural loop, every register that a block of the loop writes gets a new number. A number therefore stands for one value of the current iteration.
- RISC-V and eBPF have no status flags, and their lowerers keep a comparison for its readers in the same block only. For them the flags get a new number at the start of every block, and no comparison is removed. The lowerers fuse a comparison with the reader behind it, while a reader further down makes them store the operands and compare again.
- The entry block, the head of an irreducible loop and every block of a function without `single_entry` start with new numbers only. Nothing is known after a callout either.
- A conditional branch adds a fact to the code that only one of its edges reaches: the condition is known there, and a value that was found equal to a constant is that constant. A block inherits the facts of its immediate dominator.

With these numbers the pass removes an operation that writes the value its register already holds, removes a comparison that sets the flags to what they are if the guest has status flags, replaces an operation with a known result by a move of the constant when one host instruction can load it, and makes a conditional branch with a known condition unconditional. None of these rewrites changes a register or flag at a place where the interpreter can take over. Operations with side effects and operations with x86 encoding constraints stay.

Conditional branches of a function with x86 instruction bytes stay too, because native replay and instruction retirement refer to them. Functions of Hexagon are skipped, because their packets have register rules of their own. For eBPF every block counts as an entry.

## 9. Branch folding and block merging

Branch folding makes a conditional branch with two equal targets unconditional and removes blocks that no path from the entry reaches. An eBPF branch with equal targets stays conditional, and value numbering leaves it alone as well: a jump with the offset 0 checks its target only when it is taken, so a taken one at the end of the text traps and one that is not taken does not. The continuation of an eBPF syscall counts as reachable, although a trap has no successor in the graph.

Block merging joins a block that ends with an unconditional branch to a block without another predecessor. It keeps an edge when

- the target is the entry block, which has an implicit external predecessor;
- native code may stop on the edge;
- either block is a callout, or the target is a preserved interpreter frontier;
- blocks stand for retired x86 instructions, or the contract asks to keep them.

The bytes of x86 instructions move along with their operations. Two different instructions with the same address in one block leave neither of them for native replay.

### 9.1 Order of the blocks

`arrange_blocks` orders the blocks of a function after the pipeline, so that a lowerer that omits a branch to the next block has few branches to emit. It is no pass: a caller uses it when its lowerer accepts blocks in every order. The AArch64 and the RISC-V region compiler do. The entry comes first, and the order of guest addresses is the starting point, because compilers lay out code for fall-through.

- The target of an unconditional branch comes next, unless the block in front of it by address is still to come and continues there.
- Behind a conditional branch, the closest successor with a higher address comes next.
- A block that only leaves the region goes to the end, or behind a block that has no other successor left.

## 10. Repeated loads

Ordinary guest-memory reads are observable: they can fault, access MMIO, or return a changing device value even when their effective address is unchanged. The optimizer therefore preserves every load. There is no pass that forwards the value of an earlier access, and section 12 shows that one would hardly ever apply. One lowerer forwards a stored vector to the load behind it (section 10.1). A pass would also need a runtime that establishes the following:

- The accesses reach plain memory only. The user-mode runtimes can promise this. A machine cannot, because a page of a region can become a device page.
- The second load cannot fault when the first one did not. Page permissions must therefore change only where a region ends, at a system call or at a signal that is delivered between regions.
- Other threads do not matter for the order of the memory model alone: every supported guest architecture allows both loads to return the value of one read when no fence and no acquire operation lies between them. A runtime with shared memory still has to end regions often enough for a loop that waits for another thread, and must exclude forwarding across blocks of such a loop.

### 10.1 A stored vector that the next access loads

Compilers for x86-64 keep values on the stack when their loop needs more than 16 vector registers, and often load one right behind its store. The lowerer for x86-64 guests on AArch64 hosts turns such a load into a copy of the register (`lower/aarch64/x86/forwarding.rs`) if all of these conditions hold:

- Both instructions are in the fast copy of a loop with translations from in front of it (section 14), and their stream has one base register. They then have the same address if they have the same displacement. The page is plain memory, and the load cannot fault.
- The store writes 16 bytes of an XMM register, and the load is a legacy SSE move of 16 bytes, such as `MOVAPS`.
- No other memory access and no fence lies between them, and no instruction changes the register.

The third condition makes the change invisible to other processors under x86-TSO, which lets a processor read its own store before others see it (Intel SDM Vol. 3A, section 10.2.3.5). With a second load between the two, the change could be visible. If that load returns what another processor wrote after it had replaced the stored vector, the program must see the replacement too.

Cycles relative to the same build without the change: the matrix product 0.98, the others within the noise of 0.7%. The lowerers for the other guests do not forward stores.

## 11. Validation

`crates/smir/src/ir/validate.rs` checks the structure of a function. In builds with debug assertions the pipeline runs `FunctionShape::check` after every group of passes that changed something and panics with the name of the pass. A transformed function must

- keep its entry and introduce no block and no guest address;
- repeat no store and no operation with other side effects;
- read no virtual register before its definition, unless the original function did;
- drop the encoding hint of an operation that became another one, and neither change nor add a hint;
- keep the bytes of the x86 instructions that it still names;
- keep Hexagon packet boundaries in pairs.

These checks find broken structure, not wrong values. For values, `rax-smir-interpreter` generates random functions with several blocks, loops, partial writes, flags, memory accesses and divisions for all five guests. A quarter of their instructions are bit fields, rotations, products with a high half, bit tests, register pairs and other operations that few instructions lift to (`random/program/rare.rs`). It compares the unoptimized interpretation with that after each pass alone, after a random sequence of passes, after O1 and O2, and after O2 for a region in which some blocks are callouts and native code may stop after others. Without a contract control can enter at every block, so O2 also runs from each block that it leaves. The comparison covers the exit, registers, status flags and memory at the end, the address, size and order of all memory accesses (`random/accesses.rs`), the state at memory faults when the function has `precise_memory_exits`, and the state on every edge where native code may stop.

```bash
cargo test -p rax-smir --features jit --lib -- optimize:: ir::validate
cargo test -p rax-smir-interpreter --lib -- tests::random::
RAX_OPT_PROGRAMS=30000 RAX_OPT_SEED=100000 cargo test -p rax-smir-interpreter --lib -- tests::random::
```

`RAX_OPT_PROGRAMS` is the number of programs per guest (1,500 by default) and `RAX_OPT_SEED` the first seed. A failure prints the seed and both functions. A new pass gets a registry entry with the level `None` first; it moves to a level after it passes these programs and the JIT tests of the guests.

Random functions seldom contain what a rule of section 6 needs. The tests in `interpret/tests/optimize_local/` therefore run every rule on sequences that it matches, over boundary operands at every width, and compare all registers and flags. Three of them generate straight-line code, and together they apply every scalar rule:

- `dense.rs` runs plain arithmetic over four registers through the scalar rules.
- `mixed.rs` adds flags, temporaries, bit fields, products, divisions and comparisons, and runs each pass alone, O1, O2, and O2 twice (1,500 programs per guest by default).
- `near_misses.rs` starts from the sequences and changes registers, constants or widths in them, or removes and inserts operations (8,000 variations per guest by default).

`RAX_OPT_PROGRAMS` and `RAX_OPT_SEED` also apply to the last two:

```bash
RAX_OPT_PROGRAMS=100000 RAX_OPT_SEED=100000 cargo test -p rax-smir-interpreter --lib -- optimize_local::
```

The random functions consist of generated scalar operations. Two tests in the same directory as theirs start from guest instructions instead, which also covers floating-point, vector and system operations:

- `lifted.rs` lifts random x86-64, AArch64, RV32, RV64 and Hexagon instructions into programs with a branch, half of them with a loop, and compares the unoptimized interpretation with every pass, O1, O2 and O2 for a region. Hexagon programs consist of whole packets. A failure prints the instructions that it needs. `RAX_LIFT_PROGRAMS` is the number of programs per guest (400 by default) and `RAX_LIFT_SEED` the first seed.
- `metadata.rs` executes lifted instructions operation by operation and checks that the metadata names every register and flag that an operation reads or changes. The same settings give the number of instructions (3,000 by default) and the first seed.

`optimized_programs.rs` of `rax-isa-x86_64` compares the native code of optimized x86-64 regions with the interpreter on an x86-64 host, at every loop budget and refused access:

- Two tests run random loops (`RAX_PROGRAM_COUNT` each, 1,500 by default, from `RAX_PROGRAM_SEED`). The second one uses few registers and boundary immediates, so that shifts, address sums, extensions, products and quotients form the chains of section 6.1. A failure prints the instructions that it needs and the optimized region.
- One test puts every kind of instruction that writes flags between two equal comparisons, with and without a reader of the first one.
- One test runs instructions with high bytes whose operands the optimizer replaces.

`integer_programs_match_the_interpreter` of `rax-isa-arm` and `integer_chains_match_direct_execution` of `rax-isa-riscv` run such chains of A64 and RISC-V instructions on both hosts. `shifted.rs` in `crates/isa/riscv/src/jit/tests/` combines every shift with every reader of section 6.4, for RV32 and RV64. The [validation guide](../../development/testing/README.md#aarch64-encoding-sweep) lists their settings.

A rewrite that is correct can still make native code worse, or keep a region out of it. `optimize/tests/admission.rs` lowers the regions of five Linux fixture programs for AArch64 and RISC-V guests with the lowerers of both hosts, on any host:

- `optimized_regions_stay_native` requires that a region that compiles without the optimizer also compiles with it. With `--nocapture` it prints the size of all code and of the code in front of the last block, which excludes the slow paths.
- `optimized_instructions_are_not_longer` lowers every different instruction of these regions alone and requires that the optimizer does not lengthen its code.
- `optimized_encodings_stay_native` does the first check for instructions that compilers rarely emit. It lifts 60,000 random words per guest, half of them with a zero register as an operand.
- `print_code_of_a_region` (ignored) prints one region and its code before and after optimization.
- `measure_native_code_of_instructions` (ignored) lists the shapes of instructions that take the most native code in all regions, without slow paths.

```bash
RAX_LIFT_PROGRAMS=6000 RAX_LIFT_SEED=100000 cargo test -p rax-smir-interpreter --lib -- tests::random::
cargo test -p rax-isa-x86_64 --features smir-jit --lib -- optimized_programs
cargo test -p rax-isa-arm --features smir-jit --lib -- integer_programs
cargo test -p rax-isa-riscv --features smir-jit --lib -- integer_chains
```

## 12. Complexity and measurements

Let `B` be blocks, `E` edges, `N` operations, `R` registers, and `W = R / 64` the words of a register set. A block has one summary of its effects on the live sets, so a liveness sweep costs `O((B + E)·W)`. Two sweeps are enough for most graphs without loops, and no graph needs more than `O(B)`. Collecting the effects costs `O(N)` and is repeated for changed blocks only. Value numbering costs `O(N + (B + E)·R)` for a function without loops, plus the size of every loop for its head.

The ignored tests whose names start with `measure_` lift regions from the x86-64, AArch64 and RISC-V programs in `tests/fixtures/user/linux/bin/` and print sizes, counts and times. `print_region` prints the optimized region number `RAX_OPT_INDEX` of the guest `RAX_OPT_GUEST`, or the one of the A64 instruction words in `RAX_OPT_WORDS`:

```bash
cargo test --release -p rax-smir --features jit --lib -- measure --ignored --nocapture
```

`measure_pipeline_on_real_regions` prints the time of the pipeline and the operations it leaves, `measure_each_pass_on_real_regions` the same without each pass. `RAX_OPT_GUEST` selects a guest, `RAX_OPT_LEVEL` one of `O1`, `O2` and `region`, and `RAX_OPT_ROUNDS` the number of runs of which the fastest counts (5 by default). With the contract of the region compilers, a release build on an Apple M4 Max gives:

| | x86-64 | AArch64 | RV64 |
|---|---|---|---|
| Regions | 711 | 938 | 941 |
| Operations before | 60,478 | 46,297 | 79,793 |
| Operations after | 59,833 | 43,519 | 72,874 |
| Time of the pipeline | 31.7 ms | 22.5 ms | 26.8 ms |

`optimized_regions_stay_native` (section 11) prints the native code of the same regions without their slow paths:

| Guest | Host | Before | After | |
|---|---|---|---|---|
| AArch64 | AArch64 | 693 kB | 683 kB | -1.4% |
| AArch64 | x86-64 | 1,361 kB | 1,338 kB | -1.7% |
| RV64 | AArch64 | 919 kB | 872 kB | -5.2% |
| RV64 | x86-64 | 1,341 kB | 1,295 kB | -3.4% |

The sizes change with the lowerers; the test prints the current ones. On an x86-64 host about 40 AArch64 and 50 RV64 regions become longer, by at most 45 bytes, because the lowerers assign other registers or load a 64-bit mask twice.

Without a pass, this many more operations remain and this much time is saved:

| Pass | x86-64 | AArch64 | RV64 |
|---|---|---|---|
| `dead-code` | 645, 6.6 ms | 2,777, 1.6 ms | 2,219, 2.1 ms |
| `constant-propagation` | 0, 1.5 ms | 65, 1.2 ms | does not run |
| `copy-propagation` | 628, 2.7 ms | 150, 1.0 ms | 64, 1.5 ms |
| `value-numbering` | does not run | 213, 7.9 ms | does not run |
| `scalar-simplification` | 354, 9.2 ms | 959, 7.0 ms | 1,664, 15.9 ms |
| `folded-addresses` | 0 | 434, 0.1 ms | 0 |
| `absorbed-definitions` | 0 | 0 | 4,650, 2.2 ms |

Merging joins 37,588 of the 49,974 blocks of the x86-64 regions, and branch folding makes 85 branches of the AArch64 regions unconditional. Neither makes the other passes remove more operations. The contracts for AArch64 and RISC-V keep all blocks.

What a pass gains at run time decides whether it stays. The static benchmark programs that this was measured with spend their time in a CRC, floating-point functions, sorting, string functions, a binary tree and an n-body simulation. `rax-user` runs them on the same host. The table shows how many more host instructions a unit of work takes without the optimizer (`RAX_JIT_NO_OPT`):

| Guest | CRC | Floating point | Sorting | Strings | Tree | n-body |
|---|---|---|---|---|---|---|
| AArch64 | 9.1% | 5.8% | 1.6% | 1.4% | 0.0% | -0.5% |
| RV64 | 9.3% | 3.9% | -0.4% | 0.5% | 4.7% | 0.1% |

- Without value numbering, the floating-point functions take 7.9% more host instructions for AArch64. For x86-64 and RISC-V it would remove 120 and 479 more operations of the fixtures and take 9 and 10 ms, but no benchmark became faster. A second walk changes no region.
- Constant propagation removes nothing for RISC-V that scalar simplification leaves, and takes 2 ms.
- Rules that drop a comparison of a result with zero, or that branch on the operands of an earlier comparison, changed at most 50 operations of the RISC-V fixtures, none of the other guests, and no benchmark.
- Marking accesses as aligned when their address proves it changed no native code. The x86 instructions with vector accesses are replayed from their bytes, and the other guests have no such hint.

A short program can lose more time to the optimizer than its code gains. The time per operation is between 0.3 and 0.5 µs.

The measurements are also the reason for transformations that the pipeline does not have. In regions with exact exits, every register that a loop writes is observable on its closing edge, so most of the usual loop optimizations have nothing left to do:

- 0.4% of the operations in the loops of AArch64 regions compute a temporary that does not change in the loop, and none in RISC-V regions. In x86-64 regions it is 4.3%, but those temporaries form operand shapes that the lowerers must find next to their use. Loop-invariant code motion and hoisting of addresses are therefore absent. The translation of an address is another matter: only a lowerer adds it, and section 14 moves it out of loops.
- Induction variables are architectural registers whose value every exit observes. Strength reduction could only add operations.
- Blocks that only test flags and then branch on the result are the candidates for jump threading. 5% of the AArch64 blocks with a conditional branch are of this kind, and none of the x86-64 and RISC-V ones. Threading would also skip blocks that native code counts.
- Branches that only skip up to four operations without side effects are the candidates for if-conversion. They are 7.5% of the conditional branches of RV64 regions, 1.5% of the AArch64 and 1.0% of the x86-64 ones. In traces of the benchmarks for RV64 they are at most 0.03% of the executed instructions, and a simulated branch predictor misses at most 0.1 of them per 1,000 instructions. The conversion would also need a count of retired instructions that depends on the condition.
- Partial redundancy elimination saves work only if the repeated operation is more expensive than the move that keeps its register up to date. Products and quotients are 1.0% to 1.4% of the operations.

The regions that the Linux fixtures compile in `rax-user` on an AArch64 host show the same for local transformations:

- 5 of 16,923 AArch64 and AArch32 accesses load from an address that the block already loaded from, and 11 of 7,189 x86-64 accesses load from one that it stored to. Load forwarding would hardly ever apply.
- 32% of the 7,658 RISC-V accesses have a neighbour with the same base and the adjacent offset, but under 1% of the AArch64 and 3% of the x86-64 accesses. A pair of accesses is no IR operation of these guests, because each half can fault at its own address. Section 13 describes what the lowerer does instead.
- No pass changes vector operations. The x86 lifter emits exact sequences that the lowerers match, on an AArch64 host most Arm vector instructions are opaque host operations, and an exit observes every vector register, so that no intermediate value can be dropped.
- A division by a constant other than a power of two stays a division. The multiplication with a reciprocal needs temporaries that the Arm lowerers do not accept, and compilers emit it themselves.
- Scalar minimum, maximum and absolute value have no operation in the IR. The lowerers fuse the condition with the selection instead.
- Compilers for RISC-V without `Zbb` count bits with masks that they load from memory. The optimizer does not know these values, so it cannot recognize the sequence.

Not every compiler for native code uses this optimizer:

- The one for x86 guests on x86-64 hosts first lowers every region without optimization, in all processor modes, and optimizes only what the lowerer refused. This lowerer turns the load, the operation and the store of one unoptimized instruction into [one host instruction](../../../crates/smir/x86_64/src/lower/jit/host_operand/mod.rs). For the 711 regions of the fixtures, O2 increases the compile time from 9.5 s to 12.1 s in an unoptimized build under Rosetta and the code from 44.9 to 45.4 bytes for each guest instruction. The shell loop of BusyBox executes 6.6% more host instructions with it, and no loop with gathers, vector shifts or other vector instructions becomes faster.

  The passes have little to offer here, because guest and host have the same instructions. Dead flags cost nothing, while an instruction without its flags is longer or has to save them. The result of a deleted `MOV` goes to an instruction with two operands, for which the host needs the same `MOV`: that is true for all but 5 of the 1,115 deleted ones. A block with one predecessor needs no joining, because the lowerer already [continues in it](../../../crates/smir/x86_64/src/lower/retirement.rs) with the counted instructions, flags and address translations of the block in front of it. What the optimizer saves in the other instructions is 0.05% of the code. `measure_regions_of_the_fixtures` in `crates/isa/x86_64/src/cpu/jit/tests/optimized_programs/fixtures.rs` (ignored) repeats this measurement; with `RAX_FIXTURE_HOT` it lowers the regions in the order of the run loop, and `RAX_JIT_NO_OPT` turns the optimizer off.

  For the [benchmark programs](#15-what-the-hot-native-code-consists-of), the difference is larger. With the optimizer in front of the lowerer, the 64-bit programs take between 1.02 (pixels) and 5.2 times (string, hash) the cycles, and eight of them, compiled for i386, between 1.2 (tree) and almost 7 times (hash). `optimized_programs`, `random_programs` and `page_loops` in `crates/isa/x86_64/src/cpu/jit/tests/` also test the code that the optimizer makes.
- The one for x86 on AArch64 hosts has a block for every instruction. With `keep_blocks`, O2 removes 0.3% of the operations.
- The one for eBPF selects instructions for a whole program with rules of its own (`lower/cross/ebpf/plan/select.rs`). The markers of the instructions are exits for the SMIR optimizer.
- The one for Cortex-M builds operations in architectural registers, which are observable at every exit. On an AArch64 host, O2 removes 7.3% of the operations from the 637 regions of the Thumb-2 fixtures, but only 0.14% of the native code.
- The one for A32 and Thumb in A-profile processors translates instructions without SMIR.

## 13. Accesses with one address translation

Compiled code accesses a stack frame or an object through one base register with small displacements. `access_runs` (`analysis/accesses.rs`) finds these accesses for a lowerer. It follows the registers of a block as a root value plus a constant, so a moved stack pointer or a copied base keeps its root. Status and system registers can change without a write to their name, so every read of one starts a new root. It collects the accesses with the same root as long as their range stays below a limit. The caller names the operations that end every run.

In the regions of the fixtures, an earlier access of the same block has the same root within 4 KiB for 40% of the RISC-V, 25% of the AArch64 and 24% of the x86-64 accesses. A limit of 64 bytes keeps between 71% and 91% of them.

The operations can also be those of a chain of blocks that follow each other without another way in. The lowerer for x86 guests on AArch64 hosts needs that, because its blocks have one instruction each. A lowerer can exclude accesses that have a translation already, such as those of [a page loop](#14-loops-with-translations-from-in-front-of-them). A load among them still replaces its destination, so an access through the new address joins no run of the old one.

Four lowerers translate the range of a run once, of at most 256 bytes, and keep the result in a register or a stack slot: the one for RISC-V (`crates/smir/src/lower/cross/riscv/engine/runs.rs`), the one for AArch64 guests on AArch64 hosts, in linked regions (`crates/smir/src/lower/aarch64/shared_probes.rs`), the one for AArch64 guests on x86-64 hosts (`crates/smir/src/lower/cross/arm/aarch64/x86_64/translation.rs`), and the one for x86 guests on AArch64 hosts (`crates/smir/src/lower/aarch64/x86/windows.rs`). The first three keep the host address and share the bookkeeping in `crates/smir/src/lower/runs.rs`. The last one keeps the distance between guest and host addresses, for up to two runs at a time. The other accesses of the run then need a test of this register instead of a TLB probe. The probe takes 7 instructions for RISC-V on AArch64, 9 for RISC-V on x86-64, 8 for AArch64, and 7 for x86 on AArch64. If the range crosses a page, a page has no entry, or a callback ran in between, each access translates its own address. An access still faults at its own instruction, after everything before it has taken effect.

A run that contains a store uses the entries for writes for its loads as well, so a runtime must not add such an entry for a page that cannot be read. The runtime must also wait for native code to end before it gives the memory of an invalidated entry another use.

`near_accesses_match_direct_execution` of `rax-isa-riscv` and `programs_with_neighbouring_accesses_match_the_interpreter` of `rax-isa-arm` compare programs full of such accesses with the interpreter. Many of their ranges cross into a page with other permissions. The tests in `crates/isa/x86_64/src/cpu/jit/tests/aarch64/shared_lookups.rs` do this for x86 and count the probes of a program.

## 14. Loops with translations from in front of them

Most loops over memory change their addresses by a small constant in every iteration, or look values up in a small table. `optimize/page_loops/` gives such a loop a second copy. The slow copy translates every access. The fast copy uses translations that a guard in front of it has looked up:

```text
outside -> guard -> fast copy -> step -> fast copy ...
             ^ |                   |
             | +-> slow copy       |
             |        |            |
             +------ wait          |
             +---------------------+
```

- **Streams.** `forms.rs` describes each address at the start of an iteration as a sum of registers, each shifted by at most 3, plus a constant. It uses the known bits of a register (section 6.1) for an index that a mask or a narrow load bounds, so a table lookup has the range of the whole table. Accesses with the same registers form a stream. Its translation permits stores if one of the accesses that every iteration performs is a store. An instruction that loads and stores at one address, such as `ADD [mem], reg` of an x86-64 guest, needs this right for its load as well: its code uses a single translation. Without the right, the instruction looks its address up itself. The registers change by a constant in every iteration, or by one of a few constants when the paths of the loop differ, and never in both directions.
- **Guard.** The guard looks up one translation for the range of each stream and computes the number of iterations in which all ranges stay in their pages. It goes to the slow copy when a translation is missing. That copy fills the TLB, performs the accesses that cross a page and takes their faults, and tries the guard again after a few iterations.
- **Step.** `step` and `wait` count an iteration of their copy. The number of iterations also bounds the time for which the fast copy does not look at requests of others, and the instructions between two checks of the budget.

An access of the fast copy cannot fault, but it can still call the runtime for another reason, such as a page with code, which has no entry for writes. The analysis knows nothing about the memory of the guest. The lowerer decides which operations keep a translation valid, how many streams, blocks and operations a loop may have, and which accesses take part (`PageLoopRules`). The analysis only accepts innermost loops with one entry, and only opens a stream for an access that every iteration performs: the page of another access might never get a translation.

`PageLoops::func` is the function with both copies. `copy_values` and `map_edges` extend the block counts, loop edges and other maps of a region to it. The lowerer supplies the code of the four blocks without instructions (`role`).

These lowerers use the analysis:

| Guest | Host | Source | Translations per loop |
|---|---|---|---|
| RV64 | AArch64 and x86-64 | `lower/cross/riscv/engine/page_loops/` | 4 |
| AArch64 | AArch64 | `lower/aarch64/page_loops/` | 5 |
| AArch64 | x86-64 | `lower/cross/arm/aarch64/x86_64/page_loops.rs`, with the selection of `lower/aarch64/page_loops/selection.rs` | 5 |
| x86-64 | AArch64 | `lower/aarch64/x86/page_loops.rs`, with the guard of `lower/aarch64/page_loops/stream_guard.rs` | 5 |
| x86-64 | x86-64 | `crates/smir/x86_64/src/lower/page_loops.rs` | 5 |

The lowerer for AArch64 guests keeps one copy of a loop with a callback that can drop translations: an exclusive access or an instruction that the interpreter executes. It also keeps one copy of a loop whose way back is a jump to an address in a register, as in the dispatch of a bytecode interpreter. Such a loop rarely has enough iterations to pay for a guard. With `a` instructions in an iteration, a guard admits `(budget - retired - pass) >> ceil(log2(a))` iterations, so the region stops at the same instruction as without the second copy.

On an x86-64 host, the retirement count of an AArch64 region also counts the iterations. The guard stores the limit `min(retired + n * a, budget - pass + 1)` for `n` iterations of at least `a` instructions. An iteration of the fast copy ends with a comparison of the count and the limit, and only at the limit with those of the budget and the requests. Each translation competes with the guest registers for a host register, and is otherwise in the state.

The lowerer for x86-64 guests has no free registers, so its translations are in `Aarch64GuestRegs::page_loop`, and an access of the fast copy loads one of them. If all accesses of a stream have the same base register and the loop does not change it, the translation contains that register. It also contains the displacement that most accesses of the stream have, because a host address is a register plus either a register or a displacement. An instruction whose operand needs an alignment, such as `MOVAPS`, takes part if the step of its stream keeps the alignment, and the guard checks it once. Together, an access of the fast copy is a load of the translation and a load or store. An access that completes cannot let the guest see its flags, so the fast copy does not record PF, AF and the other flags that only an exit would read. The register that counts the instructions left also counts the iterations: the guard stores the value below which it falls at the end of a page, or `slice` if that is higher, where `slice` is the largest number of instructions between two checks of the budget. If the shortest iteration has at most 32 instructions, the guard also takes this value out of the register, so that the end of an iteration only tests the sign. Every edge out of the fast copy and every call of the interpreter puts it back. A longer iteration compares with the value in memory instead, because the two instructions at each exit would cost more than they save. Only an instruction that the interpreter executes and a change of EFLAGS.AC can drop a translation. A loop has one copy if it always does one of both, for example with INVLPG, a write of CR3 or POPF. If a single execution of an instruction needs the interpreter, such as a load that crosses into another page, the slow copy continues behind it. Code outside 64-bit mode has one copy because its addresses wrap at 32 bits.

On an x86-64 host, the translations of an x86-64 region are in its native frame. An access of the fast copy adds one of them to its address with `LEA`, which changes no flag, and executes the guest instruction with that operand. The retirement count also counts the iterations, as in an AArch64 region: the guard sets the limit of the loop edges (section 20) to the instructions of the shortest way through the loop, multiplied by the iterations that stay in their pages. An iteration on a longer way ends the fast copy earlier. For the slow copy, the guard sets it to a few iterations of the longest way. An SSE instruction whose operand needs an alignment of 16 bytes takes part if the step of its stream is a multiple of 16. The guard then checks the alignment once (`Stream::alignment`). If the code of a vector instruction turns out not to use its translation, the lowerer starts again without it.

Cycles per guest instruction on an Apple M-series processor, relative to the same build without the second copies (section 15 describes the programs):

| Guest | Host | CRC | Sorting | Strings | Tree | n-body | `libm` | Hash table | Bytecode | Copies | Matrix | Pixels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AArch64 | AArch64 | 0.68 | 0.98 | 0.71 | 1.00 | 1.00 | 1.01 | 0.99 | 0.99 | 0.83 | 0.89 | 0.76 |
| AArch64 | x86-64, Rosetta | 0.98 | 0.93 | 0.75 | 0.93 | 0.97 | 1.00 | 1.00 | 1.01 | 0.97 | 0.98 | 0.88 |
| x86-64 | AArch64 | 0.88 | 0.96 | 0.60 | 1.00 | 0.71 | 1.01 | 1.00 | 1.00 | 0.95 | 0.77 | 0.79 |
| x86-64 | x86-64, Rosetta | 0.61 | 0.94 | 0.30 | 0.98 | 0.08 | 0.69 | 0.92 | 1.01 | 0.46 | 0.04 | 0.10 |

The last row contains two more changes. Vector instructions now use the registers that a region does not need for the guest ([memory operands](10-lowering-and-codegen.md#11-memory-helper-mode)), and blocks with floating-point instructions add their number to the retirement count together instead of one after the other. The matrix product executes 3.2 host instructions for a guest instruction instead of 22.8. Its cycles fall further. The likely reason is the retirement count: each instruction added 1 to a word of memory, so it waited for the store of the one in front of it.

The host instructions of the CRC of an AArch64 guest on an x86-64 host fall to 0.53. Its cycles do not, because each step waits for the table value of the one before it.

## 15. What the hot native code consists of

The choice of optimizations rests on a measurement of eleven programs, which are built from one C source with Clang 21 at `-O2` as static executables for four guests: a bitwise and table CRC, sorting, string functions, a binary tree, an n-body simulation, functions of `libm`, a hash table, a bytecode interpreter with an indirect branch, a mix of `memcpy` and `memset`, the product of two matrices, and an image filter whose loops Clang vectorizes. The table shows the host instructions and the cycles for one guest instruction before the sixth series of changes, without start and compile time. They are the difference of two runs with different amounts of work. `rax-user` ran them on an Apple M4 Max.

| AArch64 host | x86-64 guest | AArch64 guest | RV64 guest | 32-bit Arm guest |
|---|---|---|---|---|
| CRC | 5.45 / 1.73 | 3.20 / 1.38 | 2.25 / 0.96 | 2.92 / 1.22 |
| Sorting | 5.95 / 0.88 | 4.73 / 0.68 | 4.29 / 0.64 | 4.10 / 0.90 |
| Strings | 6.98 / 0.80 | 4.20 / 0.49 | 2.58 / 0.41 | 3.57 / 0.50 |
| Tree | 5.76 / 1.36 | 4.80 / 1.71 | 3.28 / 1.22 | 4.49 / 2.16 |
| n-body | 3.41 / 0.50 | 2.42 / 0.35 | 4.60 / 0.62 | 3.88 / 0.80 |
| `libm` | 4.19 / 0.65 | 3.06 / 0.48 | 2.81 / 0.40 | 3.68 / 0.72 |
| Hash table | 2.41 / 1.28 | 3.19 / 1.86 | 2.60 / 1.49 | 2.07 / 0.91 |
| Bytecode | 7.28 / 0.95 | 6.81 / 0.76 | 4.14 / 0.49 | 5.54 / 0.94 |
| Copies | 5.89 / 1.06 | 6.91 / 1.23 | 2.00 / 0.34 | 5.65 / 1.01 |
| Matrix | 3.70 / 0.42 | 4.49 / 0.65 | 3.38 / 0.34 | 4.03 / 0.46 |
| Pixels | 2.86 / 0.32 | 3.23 / 0.45 | 3.11 / 0.37 | 5.88 / 0.90 |

The x86-64 programs ran under Rosetta, so these are instructions of the translated code. They compare two versions of the emulator, but do not tell how fast an x86-64 processor is.

| x86-64 host, Rosetta | x86-64 guest | AArch64 guest | RV64 guest | 32-bit Arm guest |
|---|---|---|---|---|
| CRC | 15.17 / 3.27 | 8.28 / 1.32 | 3.03 / 0.96 | 7.83 / 2.01 |
| Sorting | 27.95 / 6.90 | 10.33 / 1.50 | 6.81 / 1.10 | 10.82 / 1.64 |
| Strings | 18.93 / 5.44 | 9.04 / 1.14 | 3.12 / 0.63 | 9.26 / 1.01 |
| Tree | 32.38 / 7.19 | 8.03 / 1.94 | 4.75 / 1.35 | 10.24 / 2.33 |
| n-body | 17.68 / 6.57 | 13.49 / 1.53 | 12.23 / 2.75 | 13.91 / 1.77 |
| `libm` | 32.91 / 10.94 | 12.39 / 4.50 | 6.69 / 0.88 | 11.32 / 1.64 |
| Hash table | 6.03 / 1.95 | 7.54 / 2.21 | 3.70 / 1.52 | 5.97 / 1.49 |
| Bytecode | 55.65 / 10.97 | 11.47 / 1.39 | 5.91 / 0.75 | 12.79 / 1.78 |
| Copies | 24.32 / 6.56 | 12.40 / 2.21 | 3.45 / 0.65 | 12.90 / 2.28 |
| Matrix | 22.84 / 9.28 | 26.79 / 3.47 | 6.85 / 0.73 | 10.14 / 1.05 |
| Pixels | 12.69 / 3.90 | 11.50 / 1.31 | 4.50 / 0.46 | 14.43 / 3.05 |

`RAX_JIT_DUMP` writes the native code of a run with the guest address of every part ([reference](../../reference/environment-variables.md#rax_jit_dump)). A sampling profiler and a trace of the guest addresses then tell how often each host instruction runs. The next table divides the instructions of the hot regions by their purpose and shows the mean of the eleven programs, again for one guest instruction. An instruction whose value goes to another one has the purpose of that one, so the sums carry an error of about 15%. On the AArch64 host the RV64 row is too large, because both copies of a loop of section 14 count.

| Host | Guest | Work | Translation | Flags | State in memory | Moves | Budget | Indirect branches | Jumps | Sum |
|---|---|---|---|---|---|---|---|---|---|---|
| AArch64 | x86-64 | 1.54 | 2.07 | 0.34 | 0.01 | 0.14 | 0.45 | 0.06 | 0.06 | 4.68 |
| AArch64 | AArch64 | 1.35 | 1.58 | 0.00 | 0.06 | 0.06 | 0.76 | 0.00 | 0.04 | 3.84 |
| AArch64 | RV64 | 3.11 | 0.80 | 0.00 | 0.17 | 0.18 | 0.88 | 0.00 | 0.21 | 5.35 |
| AArch64 | 32-bit Arm | 1.66 | 1.46 | 0.00 | 0.20 | 0.26 | 0.30 | 0.00 | 0.01 | 3.90 |
| x86-64 | x86-64 | 3.61 | 4.18 | 0.92 | 0.52 | 0.21 | 2.24 | 0.00 | 0.01 | 11.69 |
| x86-64 | AArch64 | 2.82 | 1.35 | 0.37 | 0.39 | 0.20 | 1.25 | 0.00 | 0.17 | 6.55 |
| x86-64 | RV64 | 2.25 | 1.66 | 0.00 | 0.58 | 0.32 | 0.55 | 0.00 | 0.16 | 5.51 |
| x86-64 | 32-bit Arm | 2.68 | 2.62 | 0.51 | 0.39 | 1.03 | 0.36 | 0.00 | 0.01 | 7.60 |

The classes are:

- **Work**: the instruction itself, with the computation of its address and its branch.
- **Translation**: the lookup of a guest address, the comparison with the entry, and the host address.
- **Flags**: condition flags that the host does not leave behind by itself.
- **State in memory**: loads and stores of the register file and of the native frame.
- **Moves**: copies between host registers.
- **Budget**: the instruction budget, requests of others, and the count of iterations.
- **Indirect branches**: the lookup of the code behind one.
- **Jumps**: unconditional branches between parts of the hot code.

Address translation is the largest part that can be avoided, for every guest on both hosts. It takes between 0.4 instructions for each guest instruction (image filter, AArch64 guest on an x86-64 host) and 9 (bytecode, x86-64 guest on an x86-64 host). Budget checks follow. They are frequent where loops are short: the string functions and the CRC. Flags matter only for x86 guests and on x86-64 hosts, and moves only for 32-bit Arm guests on x86-64 hosts.

### 15.1 After the changes of sections 14 and 16 to 25

The same measurement after the sixth series of changes (Apple M4 Max with other work on it, five rounds on the AArch64 host and two under Rosetta). The cycles vary by about 2% between two such measurements. The builds also contain other work of that time on the region compilers.

| AArch64 host | x86-64 guest | AArch64 guest | RV64 guest | 32-bit Arm guest |
|---|---|---|---|---|
| CRC | 1.97 / 1.51 | 1.41 / 0.95 | 1.42 / 0.95 | 2.93 / 1.23 |
| Sorting | 5.31 / 0.82 | 3.72 / 0.60 | 4.38 / 0.67 | 4.10 / 0.90 |
| Strings | 2.75 / 0.36 | 2.46 / 0.35 | 2.58 / 0.41 | 3.58 / 0.50 |
| Tree | 5.67 / 1.22 | 4.64 / 1.11 | 4.28 / 0.81 | 4.50 / 2.18 |
| n-body | 2.39 / 0.34 | 2.26 / 0.35 | 4.51 / 0.60 | 3.89 / 0.80 |
| `libm` | 4.08 / 0.64 | 2.93 / 0.46 | 2.77 / 0.39 | 3.68 / 0.73 |
| Hash table | 2.33 / 1.18 | 2.78 / 1.51 | 2.83 / 1.27 | 2.07 / 0.94 |
| Bytecode | 6.78 / 0.88 | 6.44 / 0.74 | 4.11 / 0.47 | 5.54 / 0.96 |
| Copies | 4.94 / 0.98 | 4.88 / 0.99 | 1.98 / 0.33 | 5.71 / 1.03 |
| Matrix | 2.08 / 0.26 | 3.71 / 0.60 | 2.94 / 0.32 | 4.03 / 0.46 |
| Pixels | 1.37 / 0.20 | 2.35 / 0.34 | 1.57 / 0.19 | 5.99 / 0.92 |

| x86-64 host, Rosetta | x86-64 guest | AArch64 guest | RV64 guest | 32-bit Arm guest |
|---|---|---|---|---|
| CRC | 3.46 / 1.93 | 4.43 / 1.31 | 1.85 / 0.96 | 7.85 / 2.01 |
| Sorting | 16.64 / 2.99 | 8.28 / 1.33 | 6.98 / 1.18 | 10.66 / 1.60 |
| Strings | 4.41 / 0.49 | 4.53 / 0.78 | 3.10 / 0.63 | 9.32 / 1.02 |
| Tree | 8.45 / 2.16 | 6.83 / 1.55 | 4.75 / 1.35 | 10.18 / 2.33 |
| n-body | 3.04 / 0.39 | 13.14 / 1.53 | 11.95 / 2.60 | 13.94 / 1.79 |
| `libm` | 11.68 / 5.64 | 12.30 / 4.55 | 6.58 / 0.85 | 11.37 / 1.64 |
| Hash table | 4.20 / 1.55 | 7.02 / 2.24 | 3.70 / 1.51 | 5.99 / 1.50 |
| Bytecode | 18.92 / 3.03 | 10.83 / 1.32 | 5.80 / 0.73 | 13.09 / 1.80 |
| Copies | 10.75 / 1.75 | 9.98 / 1.96 | 3.41 / 0.63 | 13.21 / 2.30 |
| Matrix | 3.14 / 0.33 | 26.55 / 3.45 | 6.12 / 0.71 | 10.16 / 1.05 |
| Pixels | 2.23 / 0.26 | 10.18 / 1.12 | 1.96 / 0.22 | 14.88 / 3.08 |

Sorting for RV64 guests is 4% to 5% slower than before on both hosts. The region compiler for 32-bit Arm guests does not use SMIR, so these changes do not reach it.

## 16. Transfers between x86-64 regions on x86-64 hosts

Regions of x86-64 guests end at every `CALL`, `RET` and indirect `JMP`. Two changes make these transfers cheaper ([section 5 of the runtime](11-runtime-and-jit.md#5-x86-64-trampoline)). A linked transfer keeps the frame of the entry trampoline and leaves the guest flags in memory for the next region. A local call stays in its region if the function calls itself. Cycles per guest instruction under Rosetta on an Apple M4 Max, relative to the same build without the change (two rounds, five for `libm`):

| Change | CRC | Sorting | Strings | Tree | n-body | `libm` | Hash table | Bytecode | Copies | Matrix | Pixels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Linked transfers | 1.00 | 0.70 | 1.00 | 0.81 | 1.00 | 1.01 | 1.00 | 0.48 | 0.84 | 0.96 | 0.99 |
| Local calls | 0.99 | 1.00 | 1.01 | 0.71 | 0.96 | 1.00 | 1.01 | 1.01 | 0.99 | 1.01 | 1.00 |

Most programs did not execute a local call, so the second row also shows the noise of about 1%, and 4% for the n-body simulation. The host instructions of `libm` fall to 0.88 of those without links, but its cycles do not.

## 17. Lookups and stack operations of x86-64 regions on x86-64 hosts

Three changes to the code around the inline TLB ([memory helper mode](10-lowering-and-codegen.md#11-memory-helper-mode)), with the cycles relative to the row above each, and in the last row relative to the build without all three (two rounds under Rosetta on an Apple M4 Max):

| Change | CRC | Sorting | Strings | Tree | n-body | `libm` | Hash table | Bytecode | Copies | Matrix | Pixels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Code outside a loop has its own lookups | 0.99 | 1.00 | 0.99 | 0.96 | 0.99 | 0.81 | 1.01 | 0.76 | 0.83 | 0.99 | 1.00 |
| Stack operations use lent registers | 1.00 | 0.82 | 0.89 | 0.79 | 1.00 | 0.94 | 1.00 | 0.99 | 0.93 | 1.05 | 1.01 |
| A copy of RSP in regions with local calls | 1.01 | 1.00 | 1.00 | 0.93 | 1.01 | 0.99 | 0.99 | 0.97 | 0.99 | 0.97 | 0.98 |
| All | 1.01 | 0.81 | 0.88 | 0.71 | 1.00 | 0.76 | 1.00 | 0.74 | 0.76 | 1.01 | 0.99 |

- **Own lookups.** Code outside a loop used to call a lookup that the region contained once. Many regions are small functions, so this code is hot as well. Native code grows by 7% for the shell of BusyBox, to 73 bytes for a guest instruction.
- **Lent registers.** `PUSH`, `POP`, runs of them and integer operations on RSP, RBP and R16 to R31 take their temporary values and the state pointer from the registers that the region [lends](10-lowering-and-codegen.md#11-memory-helper-mode), and save no guest register. The shell runs a loop with 5.5% fewer cycles.
- **Copy of RSP.** RSP is a word of the region state, so each stack operation waits for the store of the one in front of it. A region with a local call has a copy in a fifth register, which it loads at each entry. In other regions, the string functions and the copies became 3% slower with it, so they have none.

The matrix product and the image filter execute the same number of host instructions with and without these changes.

## 18. Flags of x86-64 guests on x86-64 hosts

A lookup in the inline TLB changes the flags of the host. The code around it saved those of the guest with LAHF and SETO in between 1% (matrix product) and 23% (tree) of the executed guest instructions, although the instruction behind it often replaces them. The [placement](10-lowering-and-codegen.md#11-memory-helper-mode) now follows what the code behind each lookup needs:

- **No use.** If each way behind a lookup replaces the flags before an instruction reads them, before the next memory access and before the region can leave, nothing is saved or restored.
- **A known instruction.** If the operands or the result of the instruction that has set the flags are still in their registers, the code sets the flags again where it needs them, with an instruction that changes no guest register. This applies to `CMP`, `TEST`, `AND`, `OR`, `XOR`, `ADD` and `SUB`, also if later instructions have added constants to a register. A word of the frame keeps the operand that a `CMP`, `TEST`, `ADD` or `SUB` has loaded from memory.
- **A recipe.** In front of a transfer to another region, two operands and the kind of the instruction take the place of the flags. The routine that computes the flags from them runs only if the next region reads them.
- **`JMP` through memory.** The lookup of the target uses the registers that the region lends, as the stack operations of section 17 do, and the target stays in a register up to the search for the next region.

Host instructions and cycles relative to the build without these changes (five rounds under Rosetta on an Apple M4 Max, nine for the CRC, `libm` and the image filter):

| | CRC | Sorting | Strings | Tree | n-body | `libm` | Hash table | Bytecode | Copies | Matrix | Pixels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Instructions | 1.00 | 0.98 | 1.00 | 0.73 | 0.94 | 0.96 | 0.96 | 0.79 | 0.94 | 1.00 | 1.00 |
| Cycles | 1.00 | 0.97 | 1.00 | 0.82 | 0.94 | 1.01 | 0.98 | 0.78 | 0.95 | 0.95 | 1.00 |

The matrix product executes the same instructions in both builds, so its 5% are noise. A loop of the shell of BusyBox takes the same time.

## 19. One check for the budget and the requests of the runtime

[Linked regions](12-cross-target-lowering.md#61-linked-regions) of AArch64 and Cortex-M guests used to load the pending requests of the runtime and the instruction budget at each loop edge and at each entry. They now compare the retirement count with one number, `Aarch64GuestRegs::retirement_limit`. It is never above the budget, and at most `RETIREMENT_SLICE` = 4096 instructions ahead of the count when it is set. Only where the limit does not cover another pass, code out of line looks for a request, compares the budget and raises the limit.

- The budget ends at the same instruction as before, because the limit is a lower bound of it and the last comparison is the one with the budget itself.
- A request of another thread takes effect after at most 4096 instructions more. If a request exists when a callback returns, or behind a block that the region compiler names (`A64LinkedRegion::request_checks`, the `ISB` of Cortex-M), the limit falls to 0, so that the next edge looks for it.
- On an AArch64 host, an edge is `ADD`, `SUB`, `TBNZ` and the branch of the loop if the count and the limit have a register. On an x86-64 host, it is `LEA`, `CMP` with the limit in memory, and the branch.

Host instructions and cycles relative to the build before, for the AArch64 guest (Apple M4 Max; three rounds on the AArch64 host, five under Rosetta on the x86-64 host):

| Host | | CRC | Sorting | Strings | Tree | n-body | `libm` | Hash table | Bytecode | Copies | Matrix | Pixels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AArch64 | Instructions | 1.00 | 0.95 | 1.00 | 0.95 | 0.97 | 0.95 | 0.89 | 0.95 | 0.98 | 1.00 | 1.00 |
| AArch64 | Cycles | 1.00 | 0.97 | 1.00 | 1.00 | 0.99 | 0.97 | 0.99 | 0.95 | 1.00 | 0.99 | 0.99 |
| x86-64 | Instructions | 1.00 | 0.97 | 1.00 | 0.97 | 0.99 | 0.98 | 0.96 | 0.96 | 0.98 | 1.00 | 1.00 |
| x86-64 | Cycles | 1.00 | 0.98 | 1.01 | 0.98 | 0.99 | 0.99 | 1.00 | 0.99 | 0.98 | 1.00 | 1.01 |

The loops of the CRC, the string functions, the matrix product and the image filter have translations from in front of them (section 14), and the fast copy did not check the budget before either. Their numbers show the noise.

Regions of x86-64 guests on AArch64 hosts work the same way (`lower/aarch64/x86/budget.rs`). They used to load both the budget and the word with the requests at each edge that can close a loop and at each entry, which took seven instructions.

- **Register.** `X27` is what the limit has left. A region takes the longest path between two of its checks out of it where it begins, and gives it back where it ends. An edge therefore only tests the sign: `SUB` for the instructions of the iteration, and `TBZ` back to the start of the loop.
- **Distance.** The limit is at most `X86_SLICE` = 16384 instructions ahead. The routine that raises it is code that the region contains once. It leaves the region if there is a request or if the budget does not cover another pass.
- **Requests.** If the instruction that the interpreter or a device has executed has made a request, the limit falls below the count, and the next edge ends the region. An IRETQ in native code looks for a request itself: it is a serializing instruction, and the request can be the news that somebody has stored to the code behind it.
- **Flags.** An edge brings the flags of the guest into the form that the start of the loop expects. The code for the end of the region records the others, and only if the region ends there.

The next table contains this change, the shorter fast copies of section 14 and the copies of stored vectors of section 10.1 for x86-64 guests on an AArch64 host, relative to the build before the three (Apple M4 Max, 25 rounds):

| | CRC | Sorting | Strings | Tree | n-body | `libm` | Hash table | Bytecode | Copies | Matrix | Pixels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Instructions | 0.56 | 0.95 | 0.65 | 0.96 | 0.94 | 0.97 | 0.88 | 0.93 | 0.90 | 0.69 | 0.59 |
| Cycles | 1.00 | 0.98 | 0.75 | 0.99 | 1.00 | 0.98 | 0.98 | 0.93 | 0.98 | 0.80 | 0.83 |

A step of the CRC waits for the table value of the one before it, so its cycles stay the same. Of the change for the string functions, 0.85 comes from the guard that takes the limit out of the register. That step alone costs sorting and the bytecode interpreter about 1% in the same measurement. The hot regions of the bytecode interpreter consist of the same host instructions with and without it, so its difference comes from their place in memory.

A guard that lowers the limit in memory would also leave the fast copy without a count of its iterations. The string functions gain as much. Loops with few iterations lose more than they save, because the edge behind each of them has to raise the limit again: copies cost 7% more cycles, n-body 3% and sorting 2%.

## 20. One subtraction for a loop edge of x86-64 regions on x86-64 hosts

A guarded backward edge of an x86-64 region used to add to the retirement count, load the request word of the runtime and count an iteration of `GuestRegs::loop_budget`, each in memory, with the guest flags saved around it. It now compares the retirement count with one limit, as in section 19.

- **Limit.** `GuestRegs::loop_limit` is at most 4096 instructions ahead of the count and never above `loop_end`, where all loops of the run end. An edge that reaches it calls code that the region contains once. That code looks for a request and moves the limit on. Behind a helper that has made a request, the next edge leaves the region.
- **Distance.** Most regions count through their exits, edges and links only ([retirement count](10-lowering-and-codegen.md#11-memory-helper-mode)). They keep the distance from the count to the limit in their frame, so an edge is `SUB` with an immediate and `JG`.
- **Flags.** The instruction that has set the guest flags executes again behind the comparison. If the loop starts without a use for them, the edge does not even do that.
- **End of a slice.** The budget was 4096 iterations. It is 262144 instructions now, because requests end a loop earlier, and a chain of regions returns to the run loop after 65536 instead of 16384. Such a return costs about 5000 host instructions.

Host instructions and cycles relative to the build before (five rounds under Rosetta on an Apple M4 Max):

| | CRC | Sorting | Strings | Tree | n-body | `libm` | Hash table | Bytecode | Copies | Matrix | Pixels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Instructions | 0.92 | 0.97 | 0.85 | 0.98 | 0.91 | 0.98 | 0.81 | 0.99 | 1.01 | 0.99 | 0.87 |
| Cycles | 1.00 | 0.88 | 0.49 | 0.98 | 0.92 | 0.98 | 0.90 | 0.99 | 0.99 | 1.02 | 0.67 |

The string functions and the image filter have the shortest loops. Each of their edges waited for the stores of the one in front of it. The instructions of the sorting program vary by 3% between two runs of one build, because the order of the compilations changes, and the cycles of the matrix product by the same amount.

## 21. One lookup for the accesses of a straight path on x86-64 hosts

`optimize/shared_pages.rs` applies the idea of section 13 to paths of 64-bit code that have side exits. A path is a sequence of blocks in which each block is the only way into the next one. The first access through a base register checks the bytes of all later ones at a constant distance, at most 256 bytes, and leaves the distance between guest and host addresses in the frame. The [others](../../../crates/smir/x86_64/src/lower/jit/shared_pages.rs) add it to their address. They cannot miss, change no flag and need no copy of the guest flags.

- **What ends the use of a translation.** The same operations as for the loops of section 14: those that can change the inline TLB or give its memory another use. No helper runs between the first access and the last one.
- **Rights.** The first access asks for the right to store only if a later access stores before the path can end. Otherwise the first store of the path has a lookup of its own for the accesses behind it.
- **Constant addresses.** Addresses of constants and of data relative to RIP share the lookup of their page at any distance, and never one across two pages. A constant pool in two pages would otherwise fail at each execution.
- **Two pages.** If the bytes lie in two pages, code at the end of the region looks for both. The hot code continues if both have the same distance to the host, as the pages of one mapping have. Otherwise the rest of the path executes in a second copy, in which every access has its own lookup.
- **Transfers.** `RET`, a direct `CALL` and `JMP` through memory can use a translation of the path. Without one, they look for the page with the registers that the region lends, in front of the search for the next region.

Host instructions and cycles relative to the build before (three rounds under Rosetta on an Apple M4 Max):

| | CRC | Sorting | Strings | Tree | n-body | `libm` | Hash table | Bytecode | Copies | Matrix | Pixels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Instructions | 1.00 | 0.94 | 0.85 | 0.86 | 0.85 | 0.91 | 0.99 | 0.93 | 0.99 | 0.98 | 1.00 |
| Cycles | 1.00 | 0.93 | 0.68 | 0.97 | 0.85 | 0.93 | 1.00 | 0.99 | 1.00 | 0.99 | 0.99 |

The code of both copies costs compile time and memory. The shell of BusyBox has 87 bytes of native code for each guest instruction instead of 78. A run of 0.4 seconds, which mostly compiles, takes 3% more cycles, and one of twice that length the same as before.

## 22. Loads that expect their host address

An access with an inline lookup waits for the entry of the TLB, because the entry has the distance between guest and host addresses. On an Apple M4 Max, a chain of loads from the first-level cache takes 5.5 cycles per load without a lookup and 12.8 with one. Other instructions fill this time unless a branch depends on the value. If the host guesses the direction of that branch wrong, the program loses the additional cycles at each mistake.

`optimize/deciding_loads.rs` finds these loads. It follows the condition of a branch backwards for up to 16 operations, through the blocks that lead to its block and through the addresses of other loads. The lowerers on AArch64 hosts (`lower/aarch64/x86/distances.rs`, `lower/aarch64/distances.rs` for AArch64 guests, and `lower/cross/riscv/engine/distances.rs`) give them the last distance of their base register, which the guest state has in `distances`. The host starts the access with it and compares it with the entry at the same time. In the micro-benchmark, this takes 5.4 cycles per load.

- **Precision.** The comparison precedes the load in the program. If the distances differ, code out of line replaces the expected one and continues in front of the load. An operand without an entry takes the same way as before.
- **Which loads.** Three more instructions in every load of an x86-64 guest slow down the copies by 5% and sorting by 4%. The rule above leaves few loads. The search follows a computed jump backwards only if it has one possible target, such as a far call on RISC-V. A function that compares two values and returns does not decide the branches of its callers, and with its loads sorting took 3% more cycles on RISC-V. A constant address is known early, so its load does not count either, nor does a load through the stack pointer, or through RBP.
- **Calls and joins.** A recursive function mostly loads the pointer to the next object in front of the call and tests it behind. After a wrong guess, that load limits the speed. The search in a tree gains 6% on RISC-V from the loads that decide a branch behind the only way to it, and 23% from those of all ways.
- **Pages without order.** `rax-user` allocates frames in the order of the first access, so neighbouring pages mostly have the same distance. The pages of other programs, and of a guest with an operating system, can have any frame. For x86-64 and RISC-V guests, the code out of line counts its executions. If fewer instructions than a limit retire for each, the vCPU or hart compiles its regions again without expected distances (`runtime/distances.rs`). The limit is 128 for x86-64 guests. With it, a hash table and a tree of 50 pages without order take the same time as without expected distances, and otherwise the hash table takes 7% more cycles. It is 32 for RISC-V guests, whose tree without order takes 5% fewer cycles.

An AArch64 guest has another lookup, which does not wait for the address: it compares the page with the last one of the same base register. So only the accesses that go to another page most of the time look for their entry in the TLB (`crates/isa/arm/src/aarch64/jit/scattered.rs`), and of these, the loads that decide a branch expect their distance. Native code reports the changes of a page. If fewer than 64 instructions retire for each on an AArch64 host, or 28 on an x86-64 host, every access with a noticeable share of them (1 of 32) counts as scattered. Such an access does not record its page for others, so the other fields of the same object change the page more often afterwards and follow in one of the next reports. Expected distances were better than none for pages without order as well: 0.90 of the cycles for the tree and 0.96 for the hash table.

Host instructions and cycles relative to the build before (three to five rounds on an Apple M4 Max; the programs of section 15):

| | CRC | Sorting | Strings | Tree | n-body | `libm` | Hash table | Bytecode | Copies | Matrix | Pixels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| x86-64, instructions | 1.00 | 1.00 | 1.00 | 1.03 | 1.00 | 1.00 | 1.11 | 1.01 | 1.00 | 1.00 | 1.00 |
| x86-64, cycles | 1.00 | 0.99 | 1.00 | 0.89 | 0.99 | 1.00 | 0.93 | 1.00 | 0.99 | 0.98 | 0.98 |
| AArch64, instructions | 1.00 | 1.00 | 1.00 | 1.02 | 1.00 | 1.00 | 1.02 | 1.00 | 0.96 | 1.00 | 1.00 |
| AArch64, cycles | 1.00 | 1.00 | 1.00 | 0.79 | 1.00 | 1.00 | 0.84 | 1.00 | 0.95 | 0.99 | 0.99 |
| RV64, instructions | 1.00 | 1.00 | 1.00 | 1.07 | 1.00 | 1.00 | 1.09 | 1.01 | 1.00 | 1.00 | 1.00 |
| RV64, cycles | 1.00 | 1.00 | 1.00 | 0.77 | 1.00 | 0.98 | 0.86 | 1.00 | 1.00 | 1.00 | 1.00 |

The programs with an unchanged number of instructions show the noise. On x86-64 hosts, native code does not expect distances: below Rosetta, the tree and the hash table took 2% more cycles with them for a RISC-V guest. The rule for scattered accesses applies there too, and the tree takes 0.85 of the cycles for an AArch64 guest. A processor for x86-64 was not measured.

## 23. Single-precision values of RISC-V guests

A single-precision result has 32 ones in the upper half of its register. The region compiler for RISC-V guests keeps the results of a block without them and adds them where a block ends or code reads all 64 bits (`box_singles` in `lower/cross/riscv/engine/values.rs`). With vector registers, one register of ones serves all values of this place, and an `INS` or `PINSRD` for each value copies them into its upper half. Before, each value went through a general register and back.

The matrix product, which is the one program of section 15 with much of this arithmetic, takes 0.87 of the instructions and 0.93 of the cycles on AArch64, and 0.90 and 0.98 below Rosetta.

## 24. Guest registers that a crowded AArch64 region leaves in memory

An AArch64 guest on an AArch64 host has each general register in the host register of the same number. The native code needs registers for itself: for the budget, the host addresses that several accesses share, temporary values, and guest SP, X18, X28 and X30. It takes those that the region does not name. A compiled function saves the registers that it uses, so a region with its first and last instructions often names all of them, and most only there. Such a region had no register left for its loops.

`Uses::registers_in_file` in `lower/aarch64/linked.rs` counts the uses of each register, where a block in a loop counts 8 times for each loop around it, and what each further register would save in the native code. It pairs the most wanted use with the least named register, then the next two, and so on, as long as the use saves more than the instructions that access the register in memory. An instruction that names a register in memory loads it into a scratch register, as it does with X18. If one of these instructions has operands that cannot be replaced, the region is lowered again with all its registers in the host.

The sorting program takes 0.88 of the instructions and 0.94 of the cycles. The other programs of section 15 have the same number of instructions within 0.3%, except for the hash table with 0.99, and cycles within the noise (three rounds on an Apple M4 Max).

A scratch register keeps its value after an instruction that only computes (`lower/aarch64/kept_values.rs`). The next instructions use it there instead of loading the register from memory again. An instruction that needs a scratch register takes the one whose value the block reads last, and its result can replace one of its own sources. Every result is stored as well, so that exits and calls of the runtime find all registers in memory. Accesses to memory and all instructions that can call the runtime begin and end without such values. The lower half of a product that only `UMULH` or `SMULH` needs has no register and no multiplication.

The inner loop of a multiplication of large numbers names all 31 registers in 39 instructions. It takes 15.7 cycles instead of 20.5, and 104 host instructions instead of 117, 50 of which are for the counters of the test program and its return to the runtime after every 4,096 guest instructions. The host needs 8.3 cycles for the same loop without an emulator.

The choice of the registers in memory is the same for the whole region. If a region has several loops that together name too many registers, each loop can have registers in memory that would have a place in it alone. Two loops of 16 instructions with separate registers take between 0 and 4 cycles more for each round than two loops with the same registers.

## 25. Calls and returns of recursive functions inside a region

A return in a region compares its target with the places behind the calls of its function, one after the other. The host guesses each of these branches from the branches in front of it. That works for a small function: the comparison function of a sort returns to a different place in every other call, and the host still finds it. A recursive function has gone through whole subtrees since the call. In a search tree with an AArch64 guest on an AArch64 host, a quarter of all samples were behind the comparisons of returns.

On an AArch64 host, the calls of a function that calls itself, directly or through others, are therefore `BL` instructions, and its returns are `RET` instructions, whose targets the host has remembered. AArch64 guests (`lower/aarch64/calls.rs`, chosen in `crates/isa/arm/src/aarch64/jit/graph.rs`) and RISC-V guests (`lower/cross/riscv/engine/host_calls.rs`, chosen in `crates/isa/riscv/src/jit/calls.rs`) use this.

- **Target.** A table behind the code (`lower/return_table.rs`) has one entry for each place to return to: its guest address, and the distance to the code behind the `BL`. Some bits of the return address select the entry, and no two places share one. If the entry has another address, for example because the function was called from outside the region, the return goes on with the comparisons. The program can change its return address in any way.
- **Budget.** A return can close a loop. The return of an AArch64 guest then checks the limit of section 19 once for all places, and that of a RISC-V guest looks for a request to leave native code. If the region has to stop, the comparisons lead to the edge that raises the limit or leaves the region. Every block of a RISC-V region checks its own budget.
- **Second copies of loops.** A recursion is a loop in the graph of the region, and its accesses to the stack have a constant step. A copy for it (section 14) costs more than it saves, so a loop that such a call closes has none.
- **Order.** The code to return to follows its call.

| Guest on an AArch64 host | Tree: instructions | Tree: cycles | Cycles if its pages have no order |
|---|---|---|---|
| AArch64 | 1.08 | 0.84 | 0.83 |
| RV64 | 1.22 | 0.85 | 0.80 |

The other programs of section 15 have no hot recursion and keep their time, with cycles within the noise. With `BL` and `RET` for every function of an AArch64 guest that returns to several places, sorting took 4% more cycles, because the lookup is longer than the first comparisons.
