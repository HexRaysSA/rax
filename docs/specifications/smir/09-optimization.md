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

### 10.2 What more forwarding could gain

A load behind a store of the same register, or behind a load of it, is another candidate. The memory models limit it. `S` is the store, `L` the load that would take its value, and both access the same bytes:

- **x86-TSO** keeps loads in order. If another load `K` lies between `S` and `L`, it can return a value that another processor has stored after it had replaced `S`. `L` must then return the replacement as well. Forwarding is only correct without any load between the two.
- **RVWMO** (load value axiom, and rules 2, 4, 5 and 9 of the preserved program order) and **Arm** (Arm ARM B2.3) let a hart or PE read its own store early, and `K` may lie between the two. It must not access the same bytes, which the lowerer has to prove, and neither a fence nor an acquire operation nor a dependency may order `K` before `L`.
- For every guest, the page must be plain memory. MMIO, a watchpoint, a recorder and tagged memory have to see the access. A machine cannot promise that at compile time (see above), so only the fast copy of a loop (section 14) or a region with a lookup for the same page can.

A data-flow analysis over the executed code of the programs of section 15 gives upper bounds, in percent of all guest instructions. The first number of a cell counts the loads of a value that the program has stored, if no store in between can have replaced it. The second number is the part of them whose value is still in a register. All other programs have at most 0.5%, also if every pointer in between is assumed to point elsewhere:

| Guest | Sorting | `libm` | Matrix |
|---|---|---|---|
| x86-64 | 2.4 / 0 | 1.1 / 0.3 | 4.6 / 1.2 |
| AArch64 | 0 / 0 | 1.3 / 0.6 | 0.8 / 0.8 |
| RV64 | 4.8 / 2.4 | 2.8 / 0.8 | 0 / 0 |

No program loads a value again that it has just loaded, also not across blocks: Clang has removed those loads. The most promising cases, written by hand, do not pay:

- The comparison function of the RV64 sorting program loads two saved registers in its epilogue. Without these loads, a call takes 1.44 ns instead of 1.53 ns, which is at most 1.7% of the program. Two loads through other pointers lie between the stores and the loads, so this requires a single hart or a proof about the pointers.
- The product of matrices for x86-64 guests takes the same time or up to 4% more with a register in place of each remaining load. The host forwards the store itself and has other work in the meantime.

So there is no pass for scalar values, and only x86-64 guests on AArch64 hosts have the copy of section 10.1.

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

Compiled code accesses a stack frame or an object through one base register with small displacements. `access_runs` (`analysis/accesses.rs`) finds these accesses for a lowerer. It follows the registers of a block as a root value plus a constant, so a moved stack pointer or a copied base keeps its root. Status and system registers can change without a write to their name, so every read of one starts a new root. It collects the accesses with the same root as long as their range stays below a limit. An access that is too far away starts another run of the same root, and the latest four runs of a root stay open, so that a function that alternates between two parts of its frame or of an object has one run for each. A base plus a scaled index is a root of its own, and the accesses to constant addresses in one page have a common root. A lowerer that has no use for these two excludes them. The caller names the operations that end every run.

In the regions of the fixtures, an earlier access of the same block has the same root within 4 KiB for 40% of the RISC-V, 25% of the AArch64 and 24% of the x86-64 accesses. A limit of 64 bytes keeps between 71% and 91% of them.

The operations can also be those of a chain of blocks that follow each other without another way in. The lowerer for x86 guests on AArch64 hosts needs that, because its blocks have one instruction each. A lowerer can exclude accesses that have a translation already, such as those of [a page loop](#14-loops-with-translations-from-in-front-of-them). A load among them still replaces its destination, so an access through the new address joins no run of the old one.

Four lowerers translate the range of a run once, of at most 256 bytes, and keep the result in a register or a stack slot: the one for RISC-V (`crates/smir/src/lower/cross/riscv/engine/runs.rs`), the one for AArch64 guests on AArch64 hosts, in linked regions (`crates/smir/src/lower/aarch64/shared_probes.rs`), the one for AArch64 guests on x86-64 hosts (`crates/smir/src/lower/cross/arm/aarch64/x86_64/translation.rs`), and the one for x86 guests on AArch64 hosts (`crates/smir/src/lower/aarch64/x86/windows.rs`). All of them keep the host address. The first three share the bookkeeping in `crates/smir/src/lower/runs.rs`. The last one also takes runs with an index and with constant addresses, and has up to two runs at a time. A third one would gain nothing. An instruction of a Cortex-M guest that transfers a list of registers has one access for each of them. They are one run in the two lowerers for AArch64 guests, which the Cortex-M compiler uses ([section 27](#27-the-last-page-of-each-base-register) has its measurements). The other accesses of the run then need a test of this register instead of a TLB probe. The probe takes 7 instructions for RISC-V on AArch64, 9 for RISC-V on x86-64, 8 for AArch64, and 7 for x86 on AArch64. If the range crosses a page, a page has no entry, or a callback ran in between, each access translates its own address. An access still faults at its own instruction, after everything before it has taken effect.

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

The guard of an RV64 loop admits `slice >> ceil(log2(a))` iterations, where `slice` is the number of instructions left until the next look at the budget and the requests. So the blocks of the fast copy count their instructions without a comparison, unless an access in the loop has no translation from the guard: its callback could make the slice shorter. Without the additional branch in each block, strings take 0.89 of the instructions and 0.80 of the cycles on an AArch64 host (0.91 and 0.62 under Rosetta), pixels 0.95 and 0.93, and the matrix product 0.96 and 0.97.

On an x86-64 host, the retirement count of an AArch64 region also counts the iterations. The guard stores the limit `min(retired + n * a, budget - pass + 1)` for `n` iterations of at least `a` instructions. An iteration of the fast copy ends with a comparison of the count and the limit, and only at the limit with those of the budget and the requests. Each translation competes with the guest registers for a host register, and is otherwise in the state.

The lowerer for x86-64 guests has few free registers, so its translations are in `Aarch64GuestRegs::page_loop`, and an access of the fast copy loads one of them unless a register has it already (section 14.2). If all accesses of a stream have the same base register and the loop does not change it, the translation contains that register. It also contains the displacement that most accesses of the stream have, because a host address is a register plus either a register or a displacement. An instruction whose operand needs an alignment, such as `MOVAPS`, takes part if the step of its stream keeps the alignment, and the guard checks it once. Together, an access of the fast copy is a load or store, and at most one load of the translation. An access that completes cannot let the guest see its flags, so the fast copy does not record PF, AF and the other flags that only an exit would read. The register that counts the instructions left also counts the iterations: the guard stores the value below which it falls at the end of a page, or `slice` if that is higher, where `slice` is the largest number of instructions between two checks of the budget. If the shortest iteration has at most 32 instructions, the guard also takes this value out of the register, so that the end of an iteration only tests the sign. Every edge out of the fast copy and every call of the interpreter puts it back. A longer iteration compares with the value in memory instead, because the two instructions at each exit would cost more than they save. Only an instruction that the interpreter executes and a change of EFLAGS.AC can drop a translation. A loop has one copy if it always does one of both, for example with INVLPG, a write of CR3 or POPF. If a single execution of an instruction needs the interpreter, such as a load that crosses into another page, the slow copy continues behind it. Code outside 64-bit mode has one copy because its addresses wrap at 32 bits.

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

### 14.1 Loops of A32 and T32 regions

The region compiler for 32-bit Arm guests has no SMIR, so it has [an analysis of its own](../../../crates/smir/src/lower/cross/arm/aarch32/region/page_loops/mod.rs) over its decoded operations. It follows R0 to R14 through an iteration as sums of their values at the start, and knows the range of a loaded byte, a bit field and a masked value. `LDM`, `STM`, `LDRD`, `STRD`, `VLDM`, `VLD1` and their counterparts take part like a single load. A loop can have three streams, which take the host locations of the [shared probes](../../architecture/smir.md#aarch32-and-thumb-regions) of its blocks.

- **Place.** The [layout](../../../crates/smir/src/lower/cross/arm/aarch32/region/layout.rs) puts the guard and the fast copy in front of the blocks of the loop, which stay in the order of their addresses. The end of an iteration of the slow copy counts down and tries the guard again. The count depends on the reason for which the guard has refused: 1 for a missing translation, 32 if only the last page of a table has none, and 1024 for a misaligned address or a table that lies in two pages with a gap between their host addresses.
- **Counting.** An iteration charges its instructions to the budget. The guard takes everything out of the budget that the iterations of the fast copy do not need at least, and each way out of the copy puts the rest back. So one subtraction and one test of its sign serve as the check of the budget and of the page ends. With `a` instructions in the shortest iteration, `b` in the longest one and `h` in the first block, the guard leaves `n * a + h` for `n + 1` iterations, if the budget has `n * a + b`. If not, `n` becomes `(budget - b) >> ceil(log2(a))`. If all iterations have the same length, the first block charges all of it (`h = a`) and the other blocks charge nothing. Otherwise each block charges its own instructions.
- **Rounds.** If all iterations have the same length, the fast copy has up to four of them one after another, as long as they have at most 48 instructions together. The first of these rounds charges the budget for all. Between two rounds, the branch of the guest is inverted and leaves the loop, so that the code runs on without a jump. A way out of the loop returns what the rest of the rounds would have used. If the guard allows fewer iterations than there are rounds, code out of line returns the length of one iteration after the other until the budget is not negative, and goes on in the round from which the rest runs. So the fast copy runs all iterations that the guard allows, and the next guard is not needed earlier than with one round.
- **Host addresses.** The location of a stream holds the difference between the host and the guest addresses, which an access adds to its address. If the step of the stream is constant and more than one access has an offset, it holds the host address of the stream instead, which each iteration moves on. On x86-64 hosts the locations are in memory, so only a stream that does not move has a host address there.
- **Ways to the slow copy.** An instruction of the fast copy that needs the runtime goes to the same instruction of the slow copy before it has any effect. This includes operands that the host cannot process, so the fast copy never calls the runtime and its translations stay valid. A call, an exclusive access or another end of a block that needs more than a branch exists only in the slow copy.

Cycles per guest instruction relative to the build without the second copies, with the smallest value of five and four rounds in turns on an Apple M4 Max with other work on it:

| Guest | Host | CRC | Sorting | Strings | Tree | n-body | `libm` | Hash table | Bytecode | Copies | Matrix | Pixels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A32 | AArch64 | 0.97 | 0.88 | 0.65 | 1.00 | 0.99 | 0.95 | 0.98 | 1.01 | 0.91 | 0.69 | 1.07 |
| T32 | AArch64 | 0.98 | 0.90 | 0.65 | 0.99 | 1.03 | 0.94 | 0.99 | 0.97 | 0.95 | 0.68 | 1.04 |
| A32 | x86-64, Rosetta | 0.97 | 1.06 | 0.93 | 1.00 | 0.94 | 1.01 | 0.98 | 0.98 | 0.99 | 0.81 | 0.98 |
| T32 | x86-64, Rosetta | 0.97 | 1.07 | 0.84 | 0.98 | 0.90 | 0.99 | 0.98 | 1.03 | 0.99 | 0.63 | 0.88 |

The host instructions fall to 0.80 on the AArch64 host and to 0.85 on the x86-64 host on average. Rosetta places the translated code differently for each build, which alone changes the cycles of a loop by up to 8%.

`random_a32_loops_match_the_interpreter` and `random_t32_loops_match_the_interpreter` of `rax-isa-arm` compare 24,000 random loops with the interpreter. Their addresses lie next to page boundaries, protected pages and the code, and each loop runs in slices of random length. `a_loop_ends_in_every_round` leaves the rounds at each place, and starts in each of them. The table is from the time before the rounds; section 26 has their gain.

### 14.2 Translations in registers for x86-64 guests on AArch64 hosts

The 16 guest registers, the operands of a vector instruction and the state leave no host register for a whole loop in general. Two rules avoid most of the loads anyway (`lower/aarch64/x86_simd/held_pin.rs`):

- **Resident translations.** The two translations with the most accesses stay in `X29` and `X22` during the fast copy. The guard loads them, and nothing stores them, because the state has them too. The code generators take these registers last for temporary values. Whether they have is not a promise of theirs: `emit_region` looks at every instruction word of the finished loop, and lowers the region again without the resident translations of a loop that writes one of their registers. The routines of x87 instructions count as writes of both.
- **Held translations.** `X30` holds the translation that an access has loaded last. If the next access of straight code needs the same one and no word in between can have written `X30`, it does not load it again. A branch ends this, because code out of line can return into the middle of an instruction after a call that has used `X30`.

Host instructions and cycles relative to the build before each rule (nine and seven rounds on an Apple M4 Max; the programs that are missing have no such loops):

| | CRC | Sorting | Strings | n-body | Copies | Matrix | Pixels |
|---|---|---|---|---|---|---|---|
| Held, instructions | 1.00 | 1.00 | 1.00 | 0.96 | 1.00 | 0.91 | 1.00 |
| Held, cycles | 1.00 | 1.00 | 1.00 | 0.97 | 1.00 | 0.84 | 1.00 |
| Resident, instructions | 0.81 | 0.97 | 0.88 | 0.97 | 0.96 | 0.97 | 0.93 |
| Resident, cycles | 1.00 | 0.96 | 1.00 | 0.99 | 1.01 | 0.97 | 1.00 |

Kernels with little work for each access gain more from the resident translations: a copy of 1 KiB with SSE takes 14.9 ns instead of 23.2 ns, base64 386 ns instead of 562 ns, and a histogram of bytes 258 ns instead of 419 ns.

### 14.3 Pages that follow each other in the host

A translation covers one page, or several whose frames follow each other in the host. A table that crosses a page boundary therefore keeps its loop in the slow copy, or lets each window (section 13) over the boundary fail, if a program has touched the two pages at different times. `rax-user` now reserves the frames of 64 KiB of guest addresses together when the first page of them is touched (`crates/user/core/src/mm/arena/neighbours.rs`), so that the pages of an allocation, of the stack and of the data of a program follow each other. A reserved frame takes no memory of the host before the guest touches a page whose frame lies in the same host page. A host with pages of 16 KiB therefore takes up to four times the memory for a program that touches only every fourth page. The frames come from the lower half of the arena, so that large extents keep their room. While more than 16 frames are free again, pages get those, one by one as before.

| Cycles, AArch64 host | Tree | Hash table | Copies | Matrix | Pixels |
|---|---|---|---|---|---|
| x86-64 | 0.95 | 0.92 | 1.00 | 1.00 | 1.00 |
| AArch64 | 1.00 | 1.00 | 0.97 | 0.94 | 0.98 |

For x86-64 guests on an x86-64 host, the tree takes 0.85 of the cycles and the hash table 0.87 below Rosetta. A table CRC whose table lies in two pages takes 0.57. RV64 guests do not change. In a virtual machine, the page tables of the guest choose the frames, and a loop over such a table still takes up to 1.8 times as long as one within a page.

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

Sorting for RV64 guests was 4% to 5% slower than before on both hosts; section 32 has the reason and the repair, and section 35 the numbers after sections 27 to 33. The region compiler for 32-bit Arm guests does not use SMIR, so these changes do not reach it. Sections 14.1 and 26 describe its own and have its numbers.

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

An AArch64 guest has another lookup, which does not wait for the address: it compares the page with the last one of the same base register. So only the accesses that go to another page most of the time look for their entry in the TLB (`crates/isa/arm/src/aarch64/jit/scattered.rs`), and of these, the loads that decide a branch expect their distance. Native code reports the changes of a page. If fewer than 64 instructions retire for each on an AArch64 host, or 28 on an x86-64 host, every access with a noticeable share of them (1 of 32) counts as scattered. Such an access does not record its page for others, so the other fields of the same object change the page more often afterwards. Their changes alone can be rarer than the limit. As soon as a CPU has a scattered access, the limit is therefore 512 instructions, or 256 on an x86-64 host. With the low limit alone, one access in the search of a tree changes its page each time, and the tree takes 15% more cycles on the x86-64 host. With the high limit from the start, the small copies take 7% more. (The compiler for A32 and T32 has [limits of its own](#26-regions-of-32-bit-arm-guests).) Expected distances were better than none for pages without order as well: 0.90 of the cycles for the tree and 0.96 for the hash table.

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

The choice of the registers in memory is the same for the whole region. If a region has several loops that together name too many registers, each loop can have registers in memory that would have a place in it alone. Two loops of 16 instructions with separate registers take between 0 and 4 cycles more for each round than two loops with the same registers. In the programs of section 15, a choice for each loop could gain little. All accesses to guest registers in memory, with those to X30 that calls need in any case, are 5.7% of the host instructions in sorting, 1.3% in `libm`, 1.2% in the copies and less than 0.1% in the other eight. The weight of section 32 saves 2% of the instructions in sorting, but no cycles.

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

RISC-V regions have such calls on x86-64 hosts as well, as `CALL` and `RET` with a table of the same form (`lower/cross/riscv/engine/return_tables.rs`). The tree takes 1.45 of the instructions and 0.88 of the cycles under Rosetta (seven rounds). The other programs do not change. For AArch64 guests on x86-64 hosts, the same change costs 1.29 of the instructions of the tree and saves no cycles, so these regions keep the comparisons.

## 26. Regions of 32-bit Arm guests

The [compiler for A32 and T32 regions](12-cross-target-lowering.md#12-a32-and-thumb-guests-on-both-hosts) does not use SMIR, so the passes of this document do not reach it. Section 14.1 describes its page loops. This section has its other optimizations, in the order in which they were added. All paths are in `crates/smir/src/lower/cross/arm/aarch32/region/`.

- **Delayed stores of extension registers** (`copy_state.rs`, `copies.rs`). A result of VFP or Advanced SIMD stays in a host register and is stored when something needs it in memory ([architecture page](../../architecture/smir.md#aarch32-and-thumb-regions)). Before, each result was stored at once, and an instruction that read a D register after two writes of its halves waited for both stores.
- **Shorter code on x86-64 hosts** (`x86_64/`). A result is computed in the host register of its destination instead of in EAX. LEA adds registers and constants without a copy and leaves EFLAGS alone. A lookup shifts the address once and masks the offset of the entry. The pointer to the extension registers is loaded where the code first needs it.
- **Conditional instructions without a branch** (`selects.rs`). A row of data-processing instructions with one condition has no branch around it if the selects take at most one host instruction more. `CSEL`, `CSINC`, `CSINV` and `CSNEG` select on AArch64, and `CMOV` on x86-64. On x86-64, only moves and sums have this form, because other instructions change EFLAGS. If the next instruction has the opposite condition and the same destination, the first one runs under any condition. That requires that the second one cannot fault, since a fault has to leave the old value.
- **Calls and returns** (`calls.rs`). On AArch64 hosts, `BL` and `BLX` of the guest are `BL` or `BLR`, and `BX LR`, `MOV PC, LR` and loads of the PC from the stack are `RET`. The target still comes from the [jump cache](../../architecture/smir.md#aarch32-and-thumb-regions); only the prediction of the host changes. The prediction is right if the block at the return address starts directly behind the call, so the driver places it, or a jump to it, there. A target that is only in the second part of the jump cache takes the same number of calls and returns. On x86-64 hosts, `CALL` and `RET` need the stack. The first instruction behind a `CALL` drops the return address again, and a return pushes the address from the jump cache in front of its `RET`. So the stack of the host never grows, whatever the guest does with its return address. These instructions cost more than two jumps that are predicted well: with a `CALL` for every function, `libm` took 1% to 5% more cycles. So only functions of a region that can call themselves, directly or through others, have them there.
- **Expected host addresses** (`deciding_loads.rs`, AArch64 hosts). A load whose value decides a branch takes the distance between guest and host addresses from the last load that used the same base register, as [section 22](#22-loads-that-expect-their-host-address) describes for A64 guests, and compares it with the entry of the translation table. The distances are in `A32NativeState::distances`. Register offsets into tables at constant addresses share one of them. In contrast to A64 guests, the runtime does not compile loads again whose expectation is often wrong: with the pages of a hash table in arbitrary order in the host, the table took 1% more cycles than without expectations, and the tree still 15% fewer. A load that compares its address with the last page of its base register needs no expectation, so only the scattered loads (see below) have one.
- **Accesses to two pages** (`crossings.rs`). A lookup misses if an access crosses into another page. A routine of the region then looks for both pages. If they have the same distance to the host, the access runs natively. In a loop over an array that is not aligned to the size of its vectors, one access in each page is of this kind.
- **Last page of each base register** (`recent_pages.rs`). Each translation table starts with 31 more entries, one for each of 15 base registers and 16 for constant addresses. An access compares its address with the entry of its base register. That needs fewer instructions than a lookup, and the place of the entry does not depend on the address. In another page, code out of line looks into the table and replaces the entry. It also counts, and reports every 8191st change to the runtime. If the program changes pages more often than once in 1024 instructions (256 on x86-64 hosts), the reported accesses are *scattered*. The runtime [compiles their regions again](../../../crates/isa/arm/src/aarch32/jit/scattered.rs) once the changes have cost as much time as that takes, and they look into the table at once from then on. The C library copies memory with dozens of instructions that change their page equally often, so an access does not need a noticeable share of all changes for that.
- **Copies for pages apart from each other** (`crossings.rs`). An access to two pages with different distances goes through a buffer of 64 bytes in the state. A load goes on with the bytes of both pages there. For a store, the code out of line repeats the instructions of the access with the buffer as their destination. The routines copy words, halfwords or bytes, depending on the alignment, so that an aligned word stays in one piece. Longer accesses are left to the runtime, which takes about 400 cycles for each.
- **One look at the budget for several blocks** (`budget.rs`). Each block used to take its instructions out of the budget and to look at the sign. Now only some blocks do, the *heads*. A head takes the longest way to the next heads at once, at most 32 instructions unless its block is longer. If a shorter way leads to the same block, to a head or out of the region, the code returns the difference there. A conditional branch does this on a way of its own, out of line. The other blocks inherit what is taken from the way that most likely runs most often, so that this way changes nothing. Every loop has a head, and so do the code behind a loop, a return address and the code behind an instruction that can leave the region through a register or an exception. There the budget is exact. Each service site knows how many instructions the budget is ahead, so the time that a device sees and the instruction at which the budget ends stay the same. From outside, a block without a check is entered through code that takes what the block finds taken otherwise.
- **Rounds of page loops** ([section 14.1](#141-loops-of-a32-and-t32-regions)). They save the check of the budget and the jump back for three of four iterations. Longer code gains no more: with up to eight rounds, no program was faster by more than the noise.
- **Condition flags without a store** (`flag_plan.rs`, x86-64 hosts). N, Z, C and V are bytes of the state there, and an instruction took up to four `SETcc` to set them. Most of them have no reader but an exit, because the next comparison replaces them. Such a flag is not stored. The plan remembers its origin instead: the registers and constants of a comparison, the result of a sum or of a logical instruction, a bit of a shifted register, or a constant. The exits, the calls of the runtime and the other ways on which something reads the flag in memory compute it from there, out of line. A flag is stored at once if a register of its origin changes first. A condition uses EFLAGS if nothing has changed them, or repeats the comparison in front of the branch, which the processor fuses with it. `ADC` and `SBC` take the carry from EFLAGS, inverted with `CMC` where the two architectures differ, or from the shifted bit. At the start of a loop, the flags of the last iteration can be missing in memory while those of the code in front of the loop are not. The loop then has a second check of the budget for its first iteration, or a second copy of its first block if that reads the flags. AArch64 hosts hold NZCV in their own flags and need none of this.
- **Registers of a loop** (`placement.rs`, x86-64 hosts). The host has no registers for R8 to R11, which most code names least often. A loop that names one of them more often than a register that has one exchanges their places: one store and one load on each way into the loop, and the same on each way out. Calls of the runtime, exits and other regions find all registers in their usual places, so the ways there and back have these two instructions as well, mostly out of line. An instruction of a loop counts eight times as often as one in front of it, and an exchange has to save more than its ways cost. A loop in a loop can have its own exchanges. Regions that change the mode have none, and neither have loops with only one half of an exclusive pair. AArch64 hosts have registers for R0 to R14.

Cycles per guest instruction relative to the build before (three rounds in turns on an Apple M4 Max with other work on it; one value for both instruction sets if they differ by less than 0.02):

| | CRC | Sorting | Strings | Tree | n-body | `libm` | Hash table | Bytecode | Copies | Matrix | Pixels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Delayed stores, AArch64 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 | 0.60 | 1.00 | 1.00 | 0.95 | 0.48, T32 0.50 | 0.62, T32 0.64 |
| Delayed stores, x86-64 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.97, T32 0.99 | 1.00 | 1.00 | 0.99 | 0.83 | 0.68 |
| Shorter code, x86-64 | 0.75 | 0.98, T32 1.00 | 0.99, T32 0.97 | 0.93 | 0.99, T32 0.97 | 0.96 | 0.86, T32 0.84 | 0.95 | 1.00, T32 0.98 | 0.88 | 1.00 |
| Selects, AArch64 | 1.00 | 0.74 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Selects, x86-64 | 1.00 | 0.93, T32 0.86 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Calls and returns, AArch64 | 1.00 | 1.00 | 1.00 | 0.76 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Expected host addresses, AArch64 | 1.00 | 1.00 | 1.00 | 0.70 | 1.00 | 1.00 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 |
| Accesses to two pages, AArch64 | 1.00 | 1.00 | 0.95 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.88 | 1.00 | 0.34, T32 0.32 |
| Accesses to two pages, x86-64 | 1.00 | 1.00 | 0.94, T32 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.87, T32 0.84 | 1.00 | 0.44, T32 0.42 |
| Last page of each base register, AArch64 | 1.00 | 0.83 | 1.00 | 0.94 | 1.00 | 0.90 | 1.00 | 0.61 | 0.99 | 1.00 | 1.00 |
| Last page of each base register, x86-64 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 0.98 | 1.00 | 0.84, T32 0.75 | 1.02 | 1.00 | 1.00 |
| Pages apart from each other, AArch64 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.79 | 1.00 | 0.88 |
| Pages apart from each other, x86-64 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.71 | 1.00 | 0.93 |
| Budget and rounds, AArch64 | 1.00 | 0.99 | 0.83 | 0.99, T32 0.97 | 1.00 | 1.00 | 0.99 | 1.00 | 0.95 | 0.89 | 0.95 |
| Budget and rounds, x86-64 | 0.99 | 0.99, T32 0.97 | 0.77 | 1.00 | 1.00 | 0.99 | 0.99 | 1.00 | 1.00, T32 0.97 | 0.91 | 1.00 |
| Condition flags, x86-64 | 1.00 | 0.93, T32 0.98 | 0.49 | 1.00 | 1.00 | 0.94, T32 0.97 | 0.91 | 1.00 | 0.80 | 0.81 | 1.02 |
| Registers of loops, x86-64 | 1.00 | 0.91 | 1.00 | 1.00 | 0.99, T32 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Calls and returns, x86-64 | 1.00 | 1.00 | 1.00 | 0.71, T32 0.67 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

1.00 stands for programs whose hot code is the same; their measured cycles differ by up to 2% on AArch64 and 8% under Rosetta. The image filter executes 0.90 of the instructions without the stores of its flags. Its time depends on the place of its loop in memory: 0 to 7 bytes in front of the loop move it between 0.995 and 1.033.

Host instructions and cycles for one guest instruction after all of these, and the cycles relative to the build without them (five rounds on an Apple M4 Max with other work on it):

| | A32 on AArch64 | T32 on AArch64 | A32 on x86-64, Rosetta | T32 on x86-64, Rosetta |
|---|---|---|---|---|
| CRC | 1.34 / 1.19, 0.99 | 1.34 / 1.20, 1.00 | 2.33 / 1.45, 0.72 | 2.34 / 1.46, 0.73 |
| Sorting | 3.14 / 0.48, 0.53 | 2.97 / 0.46, 0.55 | 7.62 / 1.27, 0.82 | 7.10 / 1.08, 0.74 |
| Strings | 1.54 / 0.25, 0.50 | 1.55 / 0.25, 0.50 | 2.65 / 0.33, 0.32 | 2.68 / 0.32, 0.29 |
| Tree | 4.26 / 1.05, 0.48 | 4.47 / 1.13, 0.49 | 9.02 / 1.54, 0.67 | 9.69 / 1.54, 0.61 |
| n-body | 2.23 / 0.40, 0.50 | 2.20 / 0.40, 0.51 | 12.91 / 1.53, 0.86 | 12.51 / 1.49, 0.89 |
| `libm` | 2.76 / 0.42, 0.59 | 2.73 / 0.42, 0.58 | 9.66 / 1.41, 0.88 | 9.46 / 1.37, 0.87 |
| Hash table | 2.09 / 0.79, 0.86 | 2.58 / 0.83, 0.87 | 4.47 / 1.11, 0.75 | 4.92 / 1.18, 0.77 |
| Bytecode | 4.62 / 0.54, 0.59 | 4.57 / 0.56, 0.62 | 9.92 / 1.16, 0.67 | 10.59 / 1.21, 0.69 |
| Copies | 2.68 / 0.61, 0.61 | 2.95 / 0.65, 0.57 | 6.19 / 1.06, 0.47 | 6.46 / 1.03, 0.42 |
| Matrix | 1.29 / 0.14, 0.31 | 1.30 / 0.14, 0.32 | 4.48 / 0.46, 0.45 | 4.49 / 0.47, 0.34 |
| Pixels | 1.47 / 0.18, 0.21 | 1.47 / 0.18, 0.19 | 5.99 / 0.84, 0.27 | 5.99 / 0.85, 0.24 |

The tree and the bytecode interpreter have up to 8% more or fewer instructions from run to run on an x86-64 host, because the runtime selects their scattered accesses while they run.

The tests in `crates/isa/arm/src/aarch32/jit/tests/` compare random programs with the interpreter: `copies.rs` for the copies in loops, `selects.rs` for rows of conditional instructions, `calls.rs` for functions that call each other and return in every way and for a function that calls itself in loops, and `deciding_loads.rs` for searches through objects. `crossings.rs` has accesses to two pages that are contiguous in the host, apart from each other or not both accessible. `scattered.rs` checks which accesses the runtime has compiled again. `flags.rs` mixes instructions that set flags with conditional branches, carries, `MRS` and accesses that fault, and `flag_neighbors.rs` also with all other kinds of instructions. `changing_memory.rs` exchanges pages, changes code and requests stops between the slices of a loop. `placement.rs` does so in loops inside of loops, with calls, exclusive pairs and accesses to a device. The unit tests of `budget.rs` follow 80,000 ways through random graphs with the number of instructions that the code has taken. The random programs end at every budget, and they run with some accesses that look into the table at once and others that compare their page, and with pages in arbitrary order in the host.

## 27. The last page of each base register

An access of an AArch64 guest compares its page with the last one that it found through the same base register (section 22). x86-64 and RV64 guests on AArch64 hosts now do so as well. The runtime keeps 32 entries in front of each inline TLB (`crates/smir/src/abi/recent_pages.rs`), each with a page and the distance to its host address. The place of an entry does not depend on the address, so an access needs neither the index of a TLB entry nor a wait for that entry. If the address is in another page, code out of line looks into the TLB, replaces the entry and counts the change. A page that is not in the TLB leads to the runtime as before, so every fault and every write to code is seen at the same access.

- **Scattered accesses** change their page most of the time, and the detour costs more than it saves. The rule of section 22 finds them (`runtime/page_changes.rs`). For these two guests an access is scattered if fewer than 512 instructions retire for each change and it has at least one of 32 changes.
- **Objects that change at every arrival.** A function such as `memcpy` gets other pointers from each call. The CPU notes the pages in the registers when it arrives at an address that is about to get a region (`runtime/arrivals.rs`). If a register has another page in one of eight arrivals, the accesses through it look into the TLB at once (`optimize/moving_objects.rs`), except in a loop behind the entry, which mostly stays in one page.
- **Constant objects.** A register that a function loads with the address of a constant points at something else in the next function. For RV64 guests, these accesses share the entries of registers that seldom hold an address (`optimize/constant_objects.rs`).
- **Invalidation.** Whoever removes a translation from the TLB removes it here, also if the TLB entry has another page by now.

Host instructions and cycles relative to the build before (five rounds on an Apple M4 Max). The rows for RV64 also contain the weights of section 32 and a common check for the budget and the requests, as in section 19: a loop edge compares the retirement count with one limit, which is at most 16,384 instructions ahead.

| | CRC | Sorting | Strings | Tree | n-body | `libm` | Hash table | Bytecode | Copies | Matrix | Pixels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| x86-64, instructions | 1.00 | 0.97 | 1.00 | 0.92 | 0.94 | 0.92 | 1.00 | 0.89 | 0.98 | 0.97 | 1.00 |
| x86-64, cycles | 1.00 | 0.93 | 1.01 | 1.00 | 0.92 | 0.88 | 1.01 | 0.77 | 0.94 | 0.97 | 0.98 |
| RV64, instructions | 1.00 | 0.88 | 1.00 | 0.91 | 0.81 | 0.95 | 0.95 | 0.86 | 0.99 | 1.00 | 1.00 |
| RV64, cycles | 1.00 | 0.92 | 1.02 | 0.97 | 0.75 | 0.98 | 1.00 | 0.84 | 0.97 | 1.01 | 1.01 |

The fast loop of the RV64 string program has the same host code in both builds. Its time changes from run to run between two values, 0.30 ns and 0.39 ns for an iteration, for every alignment of the code, so its 2% are a property of the host. On x86-64 hosts, the comparison with a recent page gains nothing for RV64 guests, and is off.

Cortex-M regions use the lowerers for AArch64 guests and compare with a recent page on both hosts. For a scattered access, fewer than 64 instructions retire for each change on an AArch64 host and fewer than 28 on an x86-64 host (`crates/isa/arm/src/cortex_m/jit/scattered.rs`). Regions with such an access are compiled again when they are reached the next time. Native code gives its report when it returns, which it does after 1,048,576 instructions at the latest. A histogram with 65,536 counters takes 0.76 of the instructions and 0.53 of the cycles with this rule on the AArch64 host, and 0.75 and 0.46 of them under Rosetta. The table has the instructions and cycles relative to the build before, of the programs in `crates/isa/arm/src/cortex_m/adapter/program_tests.rs` (seven rounds on the AArch64 host, nine under Rosetta). The second row also has one lookup for all registers of `PUSH`, `POP`, `LDM` and `STM` (section 13). The lowerer for x86-64 hosts had that before.

| | Kernels | Recursive function | Exclusive accesses | Supervisor calls |
|---|---|---|---|---|
| Recent pages, AArch64 | 0.79 / 0.90 | 1.00 / 0.97 | 0.94 / 0.90 | 1.00 / 1.00 |
| Recent pages and register lists, AArch64 | 0.79 / 0.89 | 0.77 / 0.76 | 0.94 / 0.90 | the same code |
| Recent pages, x86-64 | 0.93 / 0.97 | 1.00 / 0.99 | 1.01 / 0.99 | 1.00 / 1.01 |

## 28. Accesses that cross a page

A lookup covers one page, so an access to two of them misses even if the TLB has both. A loop over vectors without alignment has one such access in each page that it walks. The callback saves all registers, and to read the floating-point status, the host waits for every operation in front of it. Together this costs as much as hundreds of hits. The code of a miss therefore looks for both pages before it calls the runtime, for AArch64 and x86-64 guests on both hosts:

- **Pages with the same distance** to the host are in one piece there as well. The instruction of the fast path performs the access.
- **Pages apart from each other.** A load takes the end of the first page and the start of the second one and puts them together. A store writes the largest aligned blocks up to the end of the first page and from the start of the second one. No byte outside of the access is written, and none twice, because another processor may store there in between. Each element that has to be a single access of the guest is aligned, and in one block.
- **Rights.** Both entries are those that a hit would use, so a page with code, with a watchpoint or without the right leads to the runtime. The access has had no effect then.
- **The end of the addresses.** Outside 64-bit mode, an x86 access behind 4 GiB - 1 continues at address 0. The runtime performs it, because 64-bit code of the same program can have given the TLB the page at 4 GiB.

The code is in `page_crossings.rs` of the four lowerers, `lower/aarch64/split_vectors.rs` and `lower/x86_64/page_crossings.rs`. Relative to the build before, only these programs change (three to five rounds, the x86-64 host under Rosetta):

| Guest | Host | Copies: instructions, cycles | Matrix | Pixels |
|---|---|---|---|---|
| AArch64 | AArch64 | 0.99, 0.97 | 0.65, 0.61 | 0.68, 0.62 |
| x86-64 | AArch64 | 0.80, 0.85 | 1.00, 1.00 | 1.00, 1.00 |
| AArch64 | x86-64 | 0.95, 1.00 | 0.90, 0.88 | 0.87, 0.80 |
| x86-64 | x86-64 | 0.85, 0.79 | 1.00, 1.00 | 1.00, 1.00 |

## 29. Narrow results and vector parts of x86-64 guests on AArch64 hosts

- **Extension behind a narrow result.** An instruction with an 8-bit or 16-bit result keeps the other bits of its register, so the host inserts the result. Compilers often put a `MOVZX` or `MOVSX` of the same register behind it, which replaces those bits. The first instruction then writes 32 bits, and the extension is all that remains (`lower/aarch64/x86/narrow.rs`). The conditions: nothing observes the register between the two, and nobody reads a flag that depends on the width. The low bits of sums, differences and logical operations depend on the low bits of the operands only, and so do PF and AF. The loop of the bitwise CRC takes 0.92 of the instructions and 0.89 of the cycles.
- **Comparison with zero.** `CMP r8, 0` leaves the value as its result, and neither CF nor OF can be set. So it has the flags of `TEST r8, r8` and takes one instruction instead of three. The strings take 0.87 of the instructions and 0.95 of the cycles, `strlen` 0.94.
- **Replaced vector parts.** An instruction on an XMM or YMM register writes the upper parts of the register to the state. Code that computes in one register replaces them right away. A pass over the finished words of a region removes a store if straight code stores to the same word again and nothing in between can read it, branch or fault (`lower/aarch64/x86_simd/dead_stores.rs`). The programs of section 15 do not change. Kernels with AVX2 take 3% to 16% fewer cycles, for example `tolower` over a buffer 45.8 ns instead of 54.4 ns for 1 KiB.

These patterns also occur in the ten hottest regions of each program, but an upper bound for the gain is below 1% of the host instructions, or the instructions are not on the way that limits the speed: AF of a result that is a constant (at most 0.5%), the sources of flags of a comparison that no one reads (1.3%) and the address of a table in front of the dispatch of the bytecode interpreter (2.8% of the instructions, no cycles). A constant that needs two instructions takes 1% to 6% of the host instructions. It has no input, so it delays nothing, and a register for it is not free.

## 30. Guest registers that an x86-64 region keeps in memory on x86-64 hosts

A region lends the host registers of guest registers that it does not name to its lookups ([memory helper mode](10-lowering-and-codegen.md#11-memory-helper-mode)). A region that names all of R8 to R15 has none to lend, and each access then keeps guest registers on the host stack, about nine instructions more. If the region names more than four of them, it now keeps those that it uses least in the state (`crates/smir/x86_64/src/lower/jit/host_operand/spared.rs`). `block_weights` (section 32) tells how often a block runs. A register stays in the host if an instruction with a fixed encoding names it.

The lowerer has code for operands in the state, because RSP, RBP and R16 to R31 have no host register. The region is therefore lowered with register `n + 16` in place of register `n`, and its entries and exits move the values. This needs a guest without APX: then no program sees the words of R16 to R31. The regions change when a guest gets APX, and the state never leaves native code with a guest value there.

Together with the links of section 31 for indirect calls, sorting takes 0.84 of the instructions and 0.76 of the cycles under Rosetta (seven rounds; 0.93 and 0.87 without those links). The other programs are within the noise.

## 31. What stays in the host between two linked regions on x86-64 hosts

Two regions with a [link](11-runtime-and-jit.md#5-x86-64-trampoline) exchange the guest registers in their host registers. Two more things stay now:

- **MXCSR.** A region that computes with SSE or AVX loads the MXCSR of the guest and restores that of the host at its end. `LDMXCSR` and `STMXCSR` cost more than the rest of the transfer. A region that has loaded the guest value now jumps to an entry of the next one that expects it there (`X86ChainEntry::mxcsr_address`). If the next region does not use it, that address leads to a routine that restores the host value first. Every way out of native code, and every call of the runtime, still finds the MXCSR of the host. Linked regions of AArch64 guests do the same: the exceptions that are not in FPSR yet stay in MXCSR, and the next region adds them. Both regions have the same FPCR, because the jump table belongs to one.
- **Frame of an indirect call.** `CALL` through a register or memory ends a region with a link, like a direct call. Before, it left through `rax_smir_chain`, which removes the frame and creates the next one.

| x86-64 host, Rosetta | `libm`: instructions, cycles | Sorting |
|---|---|---|
| x86-64 guest | 0.77, 0.30 | see section 30 |
| AArch64 guest | 0.91, 0.64 | 1.00, 1.00 |

`libm` consists of small functions with a few floating-point instructions each. The other programs do not change.

## 32. The loop through the entry of a region

A lowerer gives host registers to the values that the program uses most often, and takes the number of loops around a block as its measure. If a region begins in the middle of a loop, this says little: the hottest regions of the RV64 sorting program start behind a call inside a loop of a merge sort. They contain other loops with the same depth, which seldom run at that time, and these took the registers. This is why sorting was slower for RV64 guests after the sixth series of changes.

A region begins where the CPU has arrived often. So the loop through its entry is the one that runs now, and `optimize/entry_loop.rs` counts its blocks 64 times. With a factor of 8, inner loops that seldom run still took registers away, and more than 64 changed nothing. The lowerer for RV64 guests uses this weight on both hosts, and the choice of the spared registers of x86-64 guests (section 30).

The sorting program takes 0.92 of the cycles for RV64 guests on an AArch64 host, together with section 27. The two lowerers for AArch64 guests do not use the weight. On an AArch64 host, sorting takes 0.98 of the instructions with it, but 1.01 of the cycles (13 rounds, quartiles 0.98 and 1.03), and on an x86-64 host 0.98 and 1.01 (seven rounds). No other program gained more than the variation between two runs.

Three other ideas for the RV64 sorting program did not help:

- Regions of at most 128, 256 or 1024 instructions: 1.49, 1.43 and 1.34 of the instructions and 1.41, 1.40 and 1.22 of the cycles.
- A region that ends where another one starts, so that no code is compiled twice: 1.56 of the instructions and 1.39 of the cycles, because every transfer moves the registers.
- Loops that enter their fast copy only after a few iterations: 1.14 of the instructions and 1.09 of the cycles.

## 33. Idioms of C libraries

The programs of section 15 have few loops of the kind that C libraries, codecs and hash functions consist of. A second set of about 60 kernels, built for each guest and for the host, shows how far native code is from the code that a compiler makes for the host. The table has the time relative to the native build for 1 KiB of data on an AArch64 host, where a range covers the guests:

| Group | Ratio | Rest |
|---|---|---|
| CRC and hashes: table CRC, Adler-32, SHA-256, ChaCha, xxHash | 1.04 to 1.8 | the ratio of SHA-256 is that of guests without its instructions |
| `memset`, `memcpy`, xor of two buffers | 1.3 to 2.7 | 15.8 for `memcpy` of RV64 without vectors |
| `memcmp`, `strlen`, `memchr`, `strchr` | 15 to 26 | musl compares bytes, the host has vector code |
| Base64, translation through a table, histogram, `tolower` | 0.9 to 1.7 | 4.2 for base64 with AVX2 |
| Byte swap, population count, bit scan, bit tests | 1.1 to 6.5 | 8.4 for a byte swap of RV64 without Zbb |
| Sums, sums of differences, dot products, maximum | 1.1 to 8 | the guest code has vectors of 16 bytes and more steps |
| Multiplication, addition and division of large numbers | 1.0 to 2.3 | |
| Words, variable-length integers, decimal numbers | 1.8 to 2.4 | indirect branches and wrong guesses of the host |

The large ratios come from the code of the guest, which has no vectors where the host build has them. Its translation has the same steps. A recognizer for such loops would have to prove that the bytes behind the end of a string can be read, or that no fault lies within a loop, and would find only one version of each library. These things were searched in the hottest regions of all kernels:

- **Found and changed**: the pins of small loops (section 14.2), several open runs and indexed addresses (section 13), the parts of vector registers (section 29) and the frames of tables (section 14.3).
- **Found without a gain**: `SETcc` with an addition of the carry in the addition of large numbers, pairs of AES instructions that AArch64 could fuse, and constants of two halves. They take instructions, but the host has other work in that time.
- **Not found**: horizontal sums, byte shuffles and multiply-add pairs that take more than the direct host form. `PSHUFB`, `PMADDUBSW`, `PMADDWD`, `PSADBW`, `PCLMULQDQ`, `CRC32` and the AES instructions run without a call of the runtime.

## 34. What was measured and is not used

| Idea | Result |
|---|---|
| Copies of small functions in their callers | Calls take 1% to 5% of the guest instructions, in the tree, sorting, `libm` and the copies only. Regions of AArch64 and RV64 guests already contain their callees, so the copy would save a call and a return, which the host predicts. The tree and sorting call themselves or a comparison through a pointer. `BL` to the start of the own region of an x86-64 guest takes 6% to 8% fewer instructions in the tree and the same cycles. |
| Calls and returns through the host for AArch64 guests on x86-64 hosts (section 25) | The tree takes 1.29 of the instructions and 1.00 of the cycles, sorting 1.00 and 1.00, bytecode 1.01 and 1.02 |
| Calls and returns through the host for Cortex-M guests on AArch64 hosts (section 25) | Kernels 1.01 of the cycles, a recursive function 0.99, supervisor calls 1.05. The recursive function returns to one place only, so its return was a predictable jump before. |
| Unrolled loops of SMIR regions | The fast copy of a loop has no check to remove except the count of iterations, one `SUB` and one branch. The host executes them beside the work. The A32 and T32 compiler gains from [rounds](#141-loops-of-a32-and-t32-regions), because its iterations also charge a budget. |
| A lower bound for requests of other threads (section 19) | `rax-user` on a busy AArch64 host, medians of seven runs for each guest: a signal to a computing thread takes 27 to 95 us, and 38 to 131 us without native code. `munmap` beside a computing thread takes 9 to 39 us (five runs). 16,384 instructions take about 3 us, so almost all of this time passes outside of native code. |
| Expected host addresses for RV64 guests on x86-64 hosts (section 22) | 2% more cycles in the tree, so they stay off |

## 35. The programs after sections 27 to 33

The measurement of section 15 again: host instructions and cycles for one guest instruction (Apple M4 Max with other work on it, five to seven rounds on the AArch64 host and three to five under Rosetta). The cycles vary by about 2% between two such measurements, and by up to 5% for sorting and the bytecode interpreter. The builds also contain other work of that time.

| AArch64 host | x86-64 guest | AArch64 guest | RV64 guest |
|---|---|---|---|
| CRC | 1.47 / 1.33 | 1.39 / 0.94 | 1.34 / 0.95 |
| Sorting | 4.99 / 0.79 | 3.68 / 0.60 | 3.86 / 0.62 |
| Strings | 2.08 / 0.35 | 2.45 / 0.35 | 2.29 / 0.34 |
| Tree | 5.17 / 1.16 | 4.53 / 1.09 | 3.89 / 0.78 |
| n-body | 2.08 / 0.30 | 2.09 / 0.34 | 3.64 / 0.47 |
| `libm` | 3.73 / 0.59 | 2.74 / 0.40 | 2.65 / 0.38 |
| Hash table | 2.30 / 1.09 | 2.61 / 1.46 | 2.67 / 1.27 |
| Bytecode | 6.05 / 0.71 | 6.42 / 0.75 | 3.54 / 0.39 |
| Copies | 3.70 / 0.71 | 4.63 / 0.90 | 1.91 / 0.31 |
| Matrix | 1.79 / 0.21 | 1.83 / 0.25 | 2.80 / 0.31 |
| Pixels | 1.24 / 0.21 | 1.40 / 0.18 | 1.50 / 0.18 |

| x86-64 host, Rosetta | x86-64 guest | AArch64 guest | RV64 guest |
|---|---|---|---|
| CRC | 3.46 / 1.91 | 4.41 / 1.30 | 1.68 / 0.97 |
| Sorting | 14.14 / 2.43 | 8.20 / 1.34 | 6.49 / 1.05 |
| Strings | 4.41 / 0.50 | 4.52 / 0.78 | 2.68 / 0.38 |
| Tree | 8.49 / 1.75 | 6.74 / 1.54 | 6.22 / 1.02 |
| n-body | 3.03 / 0.39 | 13.01 / 1.45 | 9.14 / 1.15 |
| `libm` | 8.88 / 1.66 | 10.63 / 2.81 | 6.70 / 0.88 |
| Hash table | 4.20 / 1.35 | 6.54 / 2.14 | 3.35 / 1.48 |
| Bytecode | 18.33 / 2.95 | 10.75 / 1.31 | 5.62 / 0.65 |
| Copies | 8.99 / 1.38 | 9.36 / 1.90 | 3.25 / 0.60 |
| Matrix | 3.13 / 0.33 | 23.62 / 2.85 | 5.85 / 0.65 |
| Pixels | 2.23 / 0.26 | 8.68 / 0.89 | 1.80 / 0.21 |

Cycles relative to the build in front of these changes, which ran in the same rounds:

| Guest | Host | CRC | Sorting | Strings | Tree | n-body | `libm` | Hash table | Bytecode | Copies | Matrix | Pixels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| x86-64 | AArch64 | 0.89 | 0.88 | 0.97 | 0.93 | 0.87 | 0.91 | 0.92 | 0.76 | 0.72 | 0.79 | 0.99 |
| AArch64 | AArch64 | 1.00 | 0.99 | 1.00 | 0.97 | 0.95 | 0.92 | 0.98 | 1.02 | 0.93 | 0.53 | 0.60 |
| RV64 | AArch64 | 1.00 | 0.91 | 0.81 | 0.95 | 0.79 | 0.98 | 1.00 | 0.83 | 0.93 | 0.97 | 0.95 |
| x86-64 | x86-64 | 1.00 | 0.77 | 1.00 | 0.83 | 0.99 | 0.30 | 0.85 | 0.99 | 0.77 | 0.97 | 1.00 |
| AArch64 | x86-64 | 0.99 | 0.98 | 0.98 | 0.98 | 0.95 | 0.62 | 0.96 | 0.99 | 0.92 | 0.83 | 0.78 |
| RV64 | x86-64 | 1.00 | 0.93 | 0.60 | 0.76 | 0.44 | 1.00 | 0.98 | 0.90 | 0.93 | 0.94 | 0.95 |

Section 26 has the numbers for 32-bit Arm guests, and section 36 those for AArch64 guests on the x86-64 host after a later change. The rows for AArch64 guests, and the CRC and `libm` for RV64 guests on the x86-64 host (nine rounds), have the medians of the ratios of each round. `libm` for RV64 guests executes 1.02 of the instructions there. The bytecode interpreter for AArch64 guests was between 0.99 and 1.02 in four measurements, and executes 0.997 of the instructions.

## 36. NZCV of AArch64 guests on x86-64 hosts

An instruction that sets NZCV leaves it in RFLAGS, where conditions read it, with the inverted carry of a subtraction as part of the condition. The next lookup or sum changes RFLAGS. Whatever leaves the region afterwards publishes NZCV, so each access that may fault and each loop edge with a budget needed it in memory: `LAHF`, `SETO` and a store for almost every comparison, although hardly any of these exits is ever taken. `lower/cross/arm/aarch64/x86_64/flag_plan.rs` leaves these stores out of linked regions in four steps:

- **Repeated comparisons** (`flag_sources.rs`). As long as the registers that an instruction compared have their values, the code of an exit compares them again, out of line. A register that a constant has been added to counts as well: the exit compares it with the distance taken back. A condition behind a lookup compares again in front of its branch. The analysis follows the comparison through the blocks. Where the operands are lost before an exit, the flags are stored right behind the comparison, as before. So they are if the CPU executes an instruction, because that reads and writes the state.
- **Markers.** The flags at the head of a loop come from the comparison in front of it in the first iteration, and from the one at its end in the others. Each edge then stores a number for its comparison, one `MOV`, in the word of NZCV. An exit finds the number and repeats the comparison that belongs to it, or finds NZCV. A head has up to three numbers, and none if its code tests NZCV.
- **Conditional comparisons** (`conditional_compare.rs`). `CCMP` and `CCMN` are comparisons behind a condition on the earlier NZCV, and an exit repeats both, up to three in a row. In front of a conditional branch, the jump around the comparison leads to the target that its constant NZCV selects.
- **Copies of loops.** The guard of a page loop (section 14) has no code for NZCV. Edges to it store what the slow copy needs, and only on the way to the next page.

Host instructions and cycles for one guest instruction under Rosetta, before and after (five rounds on an Apple M4 Max with other work on it):

| | Before | After | Instructions | Cycles |
|---|---|---|---|---|
| CRC | 4.41 / 1.30 | 2.29 / 1.32 | 0.52 | 1.01 |
| Sorting | 8.20 / 1.34 | 7.29 / 1.22 | 0.89 | 0.91 |
| Strings | 4.52 / 0.78 | 3.17 / 0.41 | 0.70 | 0.53 |
| Tree | 6.74 / 1.51 | 6.74 / 1.51 | 1.00 | 1.00 |
| n-body | 13.01 / 1.46 | 12.42 / 1.33 | 0.95 | 0.91 |
| `libm` | 10.66 / 2.82 | 10.58 / 2.76 | 0.99 | 0.98 |
| Hash table | 6.55 / 2.16 | 4.84 / 1.67 | 0.74 | 0.78 |
| Bytecode | 10.74 / 1.32 | 10.84 / 1.31 | 1.01 | 0.99 |
| Copies | 9.29 / 1.87 | 7.17 / 1.12 | 0.77 | 0.60 |
| Matrix | 23.62 / 2.84 | 23.20 / 2.73 | 0.98 | 0.96 |
| Pixels | 8.67 / 0.89 | 7.85 / 0.89 | 0.91 | 1.00 |

The loop of the CRC waits for a chain of loads from its table, so fewer instructions do not make it faster. Its cycles were between 1.010 and 1.013 in three measurements. Up to 13 bytes of padding in front of the loop gave between 1.013 and 1.024, and `NOP`s in it changed nothing. The gain of the hash table comes from the markers and the conditional comparisons; it takes 0.96 of the cycles without them. Three further steps together gained less than 1% and are not in the code: a comparison that waits until the end of its block, accesses of a fast copy that leave RFLAGS alone, and a test for equality that adds the distance to the constant.

`condition_flags.rs` in `crates/isa/arm/src/aarch64/jit/tests/regions/` compares random programs with the interpreter, whose registers change between comparison and exit, and loops that fault in each of their iterations. The unit tests of `flag_plan.rs` check where the analysis keeps NZCV.
