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

Ordinary guest-memory reads are observable: they can fault, access MMIO, or return a changing device value even when their effective address is unchanged. The optimizer therefore preserves every load. There is no pass that forwards the value of an earlier access, and section 12 shows that one would hardly ever apply. It would also need a runtime that establishes the following:

- The accesses reach plain memory only. The user-mode runtimes can promise this. A machine cannot, because a page of a region can become a device page.
- The second load cannot fault when the first one did not. Page permissions must therefore change only where a region ends, at a system call or at a signal that is delivered between regions.
- Other threads do not matter for the order of the memory model alone: every supported guest architecture allows both loads to return the value of one read when no fence and no acquire operation lies between them. A runtime with shared memory still has to end regions often enough for a loop that waits for another thread, and must exclude forwarding across blocks of such a loop.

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

- 0.4% of the operations in the loops of AArch64 regions compute a temporary that does not change in the loop, and none in RISC-V regions. In x86-64 regions it is 4.3%, but those temporaries form operand shapes that the lowerers must find next to their use. Loop-invariant code motion and hoisting of addresses are therefore absent.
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

- The one for x86-64 on x86-64 hosts first lowers the regions of hot plain RAM without optimization, and optimizes only what the lowerer refused. This lowerer turns the load, the operation and the store of one unoptimized instruction into [one host instruction](../../../crates/smir/x86_64/src/lower/jit/host_operand/mod.rs). For the 711 regions of the fixtures, O2 increases the compile time from 9.5 s to 12.1 s in an unoptimized build under Rosetta and the code from 44.9 to 45.4 bytes for each guest instruction. The shell loop of BusyBox executes 6.6% more host instructions with it, and no loop with gathers, vector shifts or other vector instructions becomes faster.

  The passes have little to offer here, because guest and host have the same instructions. Dead flags cost nothing, while an instruction without its flags is longer or has to save them. The result of a deleted `MOV` goes to an instruction with two operands, for which the host needs the same `MOV`: that is true for all but 5 of the 1,115 deleted ones. A block with one predecessor needs no joining, because the lowerer already [continues in it](../../../crates/smir/x86_64/src/lower/retirement.rs) with the counted instructions, flags and address translations of the block in front of it. What the optimizer saves in the other instructions is 0.05% of the code. `measure_regions_of_the_fixtures` in `crates/isa/x86_64/src/cpu/jit/tests/optimized_programs/fixtures.rs` (ignored) repeats this measurement; `RAX_FIXTURE_HOT` selects the hot regions and `RAX_JIT_NO_OPT` turns the optimizer off.
- The one for x86 on AArch64 hosts has a block for every instruction. With `keep_blocks`, O2 removes 0.3% of the operations.
- The one for eBPF selects instructions for a whole program with rules of its own (`lower/cross/ebpf/plan/select.rs`). The markers of the instructions are exits for the SMIR optimizer.
- The one for Cortex-M builds operations in architectural registers, which are observable at every exit. On an AArch64 host, O2 removes 7.3% of the operations from the 637 regions of the Thumb-2 fixtures, but only 0.14% of the native code.
- The one for A32 and Thumb in A-profile processors translates instructions without SMIR.

## 13. Accesses with one address translation

Compiled code accesses a stack frame or an object through one base register with small displacements. `access_runs` (`analysis/accesses.rs`) finds these accesses for a lowerer. It follows the registers of a block as a root value plus a constant, so a moved stack pointer or a copied base keeps its root. Status and system registers can change without a write to their name, so every read of one starts a new root. It collects the accesses with the same root as long as their range stays below a limit. The caller names the operations that end every run.

In the regions of the fixtures, an earlier access of the same block has the same root within 4 KiB for 40% of the RISC-V, 25% of the AArch64 and 24% of the x86-64 accesses. A limit of 64 bytes keeps between 71% and 91% of them.

`access_runs_of` does the same for a chain of blocks that follow each other without another way in. The lowerer for x86 guests on AArch64 hosts needs it, because its blocks have one instruction each.

Four lowerers translate the range of a run once, of at most 256 bytes, and keep the result in a register or a stack slot: the one for RISC-V (`crates/smir/src/lower/cross/riscv/engine/runs.rs`), the one for AArch64 guests on AArch64 hosts, in linked regions (`crates/smir/src/lower/aarch64/shared_probes.rs`), the one for AArch64 guests on x86-64 hosts (`crates/smir/src/lower/cross/arm/aarch64/x86_64/translation.rs`), and the one for x86 guests on AArch64 hosts (`crates/smir/src/lower/aarch64/x86/windows.rs`). The first three keep the host address and share the bookkeeping in `crates/smir/src/lower/runs.rs`. The last one keeps the distance between guest and host addresses, for up to two runs at a time. The other accesses of the run then need a test of this register instead of a TLB probe. The probe takes 7 instructions for RISC-V on AArch64, 9 for RISC-V on x86-64, 8 for AArch64, and 7 for x86 on AArch64. If the range crosses a page, a page has no entry, or a callback ran in between, each access translates its own address. An access still faults at its own instruction, after everything before it has taken effect.

A run that contains a store uses the entries for writes for its loads as well, so a runtime must not add such an entry for a page that cannot be read. The runtime must also wait for native code to end before it gives the memory of an invalidated entry another use.

`near_accesses_match_direct_execution` of `rax-isa-riscv` and `programs_with_neighbouring_accesses_match_the_interpreter` of `rax-isa-arm` compare programs full of such accesses with the interpreter. Many of their ranges cross into a page with other permissions. The tests in `crates/isa/x86_64/src/cpu/jit/tests/aarch64/shared_lookups.rs` do this for x86 and count the probes of a program.
