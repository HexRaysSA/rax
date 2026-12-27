[← Documentation home](../../README.md)

# SMIR and native execution

SMIR—Sigma Machine IR—is the shared intermediate representation between guest instruction semantics and several execution/analysis paths. It is not a replacement for the architecture-specific interpreter. It is an additional representation that can be interpreted, optimized, compared, and lowered to native host code where the admission rules allow it.

```text
x86-64          ─┐
AArch64          ┤
AArch32 / Thumb  ├──► architecture lifter ─► SMIR module/block/op
Hexagon          ┤                              │
RISC-V           ┤                              ├──► SMIR interpreter
eBPF            ─┘                              ├──► optimizer
                                                └──► native lowering
                                                       ├── x86-64 host
                                                       └── AArch64 host
```

The detailed language specification lives under `docs/specifications/smir/`. Source is authoritative when the specification lags an implementation change.

## Representation

The [execution context](../../crates/smir/interpreter/src/context/) holds
architectural and virtual registers, flags, instruction counts and exit state.
The root exports these types through `rax::smir::ir::context`. The underlying
[register files](../../crates/smir/src/ir/context/) and memory interfaces remain
available to lifters and lowerers without linking a CPU.

The implementation organizes IR into functions, blocks, typed operations, values, control-flow frontiers, architectural state accesses, memory operations, helper calls, and explicit exits. The exact types and opcodes are defined by the source and specification; documentation should not invent a stable external ABI for internal IR structures unless the project commits to one.

Important semantic obligations include:

- preserving guest-width integer wrapping and extension behavior;
- representing flags or deferred flag calculations precisely enough for all exits;
- carrying floating-point environment and rounding requirements;
- preserving vector lane widths, mask behavior, and inactive-lane semantics;
- distinguishing guest memory from host memory;
- representing faults and replay-sensitive helper calls;
- making control-flow and state-commit boundaries explicit;
- not committing architectural state past a faulting instruction.

## Lifters

Each architecture-specific lifter translates a decoded guest instruction or region into SMIR. Coverage is architecture-dependent:

- x86-64 covers scalar and vector code and newer APX forms. Hot regions run natively, as they do for AArch64, RISC-V and AArch32/Thumb guests;
- AArch64 supplies scalar, control-flow, floating-point, and expanding NEON lifting, with selected native AArch64 validation;
- [AArch32](../../crates/smir/src/lift/arm/aarch32/) and [Thumb](../../crates/smir/src/lift/arm/thumb/) have separate lifters for SMIR analysis, the oracle and block-level native tests. [Hot regions](#aarch32-and-thumb-regions) do not use them;
- Hexagon has broad scalar/HVX lift coverage tested against its interpreter;
- RISC-V has broad scalar, FP, vector, CSR, bit-manipulation, and crypto lift coverage tested against its interpreter;
- eBPF (`crates/smir/src/lift/ebpf/`) lifts IETF RFC 9669 (little- and big-endian) and Solana `SBPF` (`V0`–`V4`) instructions and functions into SMIR, tested against `EbpfCpu`, the Linux kernel, `bpf_conformance`, and the pinned Anza interpreter at `O0`, `O1`, and `O2`.

“Lift complete” is only defensible when an executable source/manifest inventory defines the finite instruction set and the lift target rejects no reachable implemented instruction in that set.

## SMIR interpreter

The IR interpreter provides a second execution of lifted semantics. It is useful for:

- validating lifters independently of native machine code;
- comparing optimized and unoptimized modules;
- isolating lowerer bugs;
- running operations that have no admitted native form;
- testing architectural state adapters.

Agreement between the architecture interpreter and SMIR interpreter is evidence for the lifter/SMIR semantics. Shared helper code can create correlated failures, so external differential testing remains useful.

The x86 direct engine and SMIR explicitly share x87 data semantics in
`crates/smir/interpreter/src/interpret/x87/data.rs`, operating on raw 80-bit register values.
The direct wrapper supplies its own fault delivery and state-image accesses.
Their agreement tests check integration and lifting, while hardware/QEMU
comparisons are needed to test the shared implementation independently.
The same applies to x86 vector instructions that use MXCSR, which the direct
engine [executes through their SMIR operations](x86_64/README.md#floating-point-and-vector-execution)
when their operands are not ordinary numbers.

## Optimizer

The [optimizer](../../crates/smir/src/optimize/) has the levels O0, O1 and O2. O1 removes dead operations and flag updates and propagates constants and copies within blocks. O2 adds

- the block passes of the [registry](../../crates/smir/src/optimize/registry.rs), which simplify scalar operations from known bits and older definitions, move computed AArch64 addresses into the loads and stores that use them, and merge RISC-V shifts and constants into the operation that reads them;
- value numbering over all blocks of an Arm region, which removes repeated writes and comparisons and decides conditional branches;
- branch folding and block merging.

The passes repeat in rounds until none of them changes the function. Region compilers call `optimize_region` with a `RegionContract`. It states whether control can enter blocks other than the first, where the interpreter runs guest code in the middle of the region, where native code can stop, and whether the list of blocks has to stay as it is. The [specification](../specifications/smir/09-optimization.md) describes the passes, the contract and the liveness rules.

Builds with debug assertions [validate](../../crates/smir/src/ir/validate.rs) the function after the passes. Random programs in `rax-smir-interpreter` compare the interpretation of unoptimized functions with that after each pass and after each level.

An optimizer may remove an operation only when no architectural exit, exception, callback, memory effect, or helper can observe it. Lazy flags require special care: an apparently dead flag calculation can become live at a later condition, push-flags, exception, or region exit.

## Native lowerers

The source contains native host lowering for x86-64 and AArch64, plus host/guest-specific adapters. Lowering includes instruction selection, register allocation, runtime helpers, executable-memory management, entry/exit trampolines, and state synchronization.

The [ABI modules](../../crates/smir/src/abi/) define the guest state layouts that native code reads. Lowerers and the [entry points](../../crates/smir/src/runtime/) take field offsets and records from there, so both sides use one definition. For a Hexagon packet the ABI fixes the cells for registers and requests, and the lowerer allocates the rest.

[Executable memory](../../crates/smir/src/runtime/executable_memory/) follows a W^X discipline: no address is writable and executable for a thread at the same time. The scheme depends on the host:

- On Linux, the same pages have two permanent mappings at different addresses, one read-write and one read-execute.
- On Apple Silicon, the pages come from `MAP_JIT` memory, and the compiling thread switches its own write protection off and on around the copy.
- Windows and x86-64 macOS write the code to a read-write mapping and then change it to read-execute. Linux does the same for blocks above 64 KiB.

A lowerer supporting an operation does not automatically make that operation eligible in a production vCPU region. Admission also depends on:

- guest/host pair;
- runtime feature detection;
- representable flags and vector state;
- memory helper availability;
- fault/replay semantics;
- region frontiers;
- register-pressure and temporary requirements;
- machine integration;
- test coverage and explicit whitelist policy.

## Hot-region promotion

The integrated vCPU path counts back edges or region heads and promotes a region after it becomes hot. For x86 guests, a branch to itself is a back edge, too. Native code leaves each loop after a bounded number of instructions, so that an interrupt can end it. The process is:

```text
interpreter observes hot region
    → construct candidate region
    → lift to SMIR
    → optimize
    → apply guest/host admission gate
    → lower and allocate executable code
    → cache by code/state identity
    → execute native block
    → synchronize state or exit/fallback
```

A failed candidate must fall back to the interpreter without speculative guest-state corruption. Persistently ineligible region heads can be memoized to avoid repeated compilation attempts.

### Guests and hosts

Native code needs a build with `smir-jit`, which is a default feature of the root package. It then runs by default for these guests:

| Guest | x86-64 host | AArch64 host |
|---|---|---|
| x86-64 and i386 | [scalar, memory, vector, floating-point, MMX and x87 code](#x86-guest-on-x86-64-host) | [scalar, memory, vector, floating-point, MMX and x87 code](#x86-guest-on-aarch64-host) |
| AArch64 | yes | yes |
| RISC-V | yes | yes |
| Hexagon | yes, regions of whole packets | yes, regions of whole packets |
| 32-bit Arm programs in `rax-user` | [yes](#aarch32-and-thumb-regions) | yes |
| 32-bit Arm machines in `rax`: S3C64xx, ARM926 and S5L8900 boards | yes, without `--trace`, `--profile` and an attached debugger | yes, under the same conditions |
| eBPF and Solana SBPF | [yes, whole programs](#ebpf-and-solana-sbpf-native-code) | yes, whole programs |
| Cortex-M | [yes](#cortex-m-regions) | yes |

With its `jit` feature the [C API](../../capi/README.md) has the native code of all its guests on both hosts, in the engines of system and user mode and in the vCPUs of a `rax_vm`. Its README lists the runs that use only the interpreter.

## x86 guest on x86-64 host

The region runtime translates 64-bit, 32-bit and 16-bit code of machines and of `rax-user` processes, also in virtual-8086 mode. A region is the code that its entry reaches through fallthrough, direct branches and calls within 4096 bytes. The [planner](../../crates/isa/x86_64/src/cpu/jit/planner.rs) chooses how each instruction runs, so an instruction without native code does not keep its neighbors out of a region:

- Host code. It can call a helper, for example for `FSIN` or a system register. The lowerer checks the processor for every extension that it uses.
- Host code [through a stack frame](../../crates/smir/x86_64/src/lower/staged/mod.rs), if the usual lowerer refuses the instruction. Guest registers and flags change only after the last memory access.
- [VEX instructions for an EVEX instruction](../../crates/smir/x86_64/src/lower/split/mod.rs), on a processor with AVX2, FMA and F16C. Two 256-bit operations replace a 512-bit one, and vectors of zeros and ones replace the opmasks. This covers arithmetic, comparisons, conversions, permutations, compression, 16-bit floating-point numbers, complex products and the 14-bit approximations, with their embedded rounding. A [masked store](../../crates/smir/x86_64/src/lower/jit/masked_store.rs) writes only the selected elements. Gathers and scatters, also those of AVX2, are a [loop over the elements](../../crates/smir/x86_64/src/lower/jit/vsib_loop.rs) with the inline TLB. Only `VEXP2`, `VRCP28` and `VRSQRT28` of the Xeon Phi processors have no such sequence and call a helper that evaluates their SMIR operations. VEX and SSE instructions that the usual lowerer refuses use the same code. A processor with AVX-512 [executes the EVEX instructions themselves](../../crates/smir/x86_64/src/host.rs) in a region whose EVEX instructions have only register operands, if it has all of their extensions. In other regions it also runs VEX instructions: with ZMM0 to ZMM31 in host registers, each access to guest memory is a call that saves all of them, and split blocks access the memory directly.
- A call of the function that implements the instruction in the interpreter, with the [operands that the compiler has decoded](../../crates/isa/x86_64/src/cpu/jit/decoded.rs). Loads of segment and descriptor table registers outside 64-bit mode run this way, and `MASKMOVQ` and `UMONITOR` in 16-bit code. The region then [reads the state again](../../crates/isa/x86_64/src/cpu/jit/fallback.rs) that its code uses, for example the segment bases and limits. It continues behind the instruction unless that one changes the mode, the address space, whether all segments start at address 0, or something else that the code was compiled for.
- An end of the region in front of the instruction. `INS`, `OUTS`, `SYSCALL`, `SYSRET`, `SYSENTER`, `SYSEXIT`, `IRET`, software interrupts and far transfers need one, except far transfers of 64-bit code, which have helpers. A function of the runtime executes the instruction: [one of its own](../../crates/isa/x86_64/src/cpu/jit/privilege_transfer.rs) for `SYSCALL`, `SYSRETQ` and `IRETQ` of 64-bit machines, and the [function of the interpreter](../../crates/isa/x86_64/src/cpu/jit/region_end.rs) for the others. Native code goes on in the region behind the instruction, also if that one is in another code segment, at another privilege level or of another default size. The run loop gets such an instruction if it faults. In front of `HLT` the region ends as well, because it stops the CPU.

The interpreter also executes every encoding that raises `#UD` or `#NM` on the guest CPU, for example because an extension or the vector registers are turned off. The enabled extensions and registers are part of the key of a region. Outside 64-bit mode, the compiler compares the code and the targets of direct branches with the limit of CS. A region contains no code beyond the limit, leaves a branch that raises the `#GP` to the interpreter, and runs only while CS has the same limit.

`cargo test -p rax-isa-x86_64 --features smir-jit --lib -- census::mode --nocapture` counts the encodings of each kind. It fails if an instruction cannot be part of a region.

RAX, RCX, RDX, RBX, RSI, RDI and R8 to R15 live in the host registers of the same name, and RSP, RBP and R16 to R31 in memory. RFLAGS holds the guest's status flags and DF. XMM, YMM and, with AVX-512, ZMM and opmask registers live in the host registers only while a region uses them. MXCSR of the host holds the guest's value meanwhile. If it unmasks an exception, the instructions that can raise it call the interpreter. Under Rosetta, which reads the exception masks of MXCSR as ones, every vector instruction does so then. In a region with vector registers, the interpreter runs an `FXRSTOR` or `XRSTOR` that unmasks an exception. It also runs every instruction that leaves an unmasked x87 exception pending, and a region with MMX instructions does not start while one is pending, because native MMX instructions do not raise the `#MF`.

In 64-bit code, [`CLI`, `STI`, `CLAC`, `STAC`, `PUSHFQ`, `POPFQ`](../../crates/smir/x86_64/src/lower/jit/kernel_control.rs) and `SWAPGS` run without a helper, and the region continues behind them. This holds at CPL 0, and for `PUSHFQ` and `POPFQ` at each level. `PUSHFD` and `POPFD` in 32-bit code whose segments start at address 0 do the same. A helper runs a `POPF` that changes a system flag other than IF, or that finds RFLAGS.AC set. The region ends in front of an instruction that faults.

An interrupt that waits for RFLAGS.IF does not stop native code. While there is a request for the [interrupt window](../../crates/isa/x86_64/src/cpu/run_loop.rs), only an `STI`, `POPF` or `IRET` that sets the flag ends the region, and the CPU reports the window in front of the next instruction that can be interrupted.

Loads and stores, also those of vector registers, probe a 1024-entry inline TLB. User code, supervisor code and supervisor code between `STAC` and `CLAC` have one each, so that a system call leaves the entries of the program in place. After a miss, a helper performs the access and fills the entry. An access that faults, that reaches a device, that writes to a page with compiled code through any of its mappings or that touches memory watched by an embedder goes to the interpreter before the instruction has changed any state. The same holds for `LOCK` instructions, `CMPXCHG` and `DIV`/`IDIV`, and for a divide by zero or a quotient overflow. The comparison with the tag of the page also finds a vector operand that has to be aligned and is not. The interpreter then raises the `#GP`. At CPL 3 with CR0.AM and RFLAGS.AC set, native code uses an empty inline TLB, so that the helper sees each access and leaves one without natural alignment to the interpreter, which raises the `#AC`. The AArch64 host does the same. Outside 64-bit mode, addresses add the segment bases and wrap at 16 or 32 bits.

An integer instruction with a memory operand [runs with the address in host memory](../../crates/smir/x86_64/src/lower/jit/host_operand/mod.rs) as well. A load, a comparison and a read-modify-write such as `ADD [RBX], RCX` take one lookup and one instruction, whose flags are those of the guest. After a miss, the instruction works on a copy of its element, which helpers load and store. A region that leaves some of R8 to R15 unused [borrows them](../../crates/smir/x86_64/src/lower/jit/host_operand/borrowed.rs) for the lookups in its loops, so that these save no guest register.

`ENTER` without nested frames and `LEAVE` [use the inline TLB](../../crates/smir/x86_64/src/lower/jit/frame.rs) if the frame lies in one page. `PUSH2` and `POP2` of APX [transfer both registers](../../crates/smir/x86_64/src/lower/jit/register_pair.rs) behind one lookup. `LDMXCSR` and `STMXCSR` [copy a word of the state](../../crates/smir/x86_64/src/lower/jit/mxcsr.rs). An `LDMXCSR` that changes whether all exceptions are masked ends the region behind it, because the code depends on that.

An SSE or VEX instruction with a memory operand [runs with the address in host memory](../../crates/smir/x86_64/src/lower/jit/vector_operand.rs) if its page is in the inline TLB, so no vector register is copied. This holds for operands that the instruction accesses as a whole, in regions without ZMM and opmask registers. All others load the operand into a slot of the region state first.

A string instruction [does the same](../../crates/smir/x86_64/src/lower/jit/string_operand.rs) if its pages are in the inline TLB. This holds for one element in either direction, and for `REP MOVS` and `REP STOS` with DF = 0 if each operand lies in one page. A helper runs the other repeated instructions and those of 16-bit code, and enters its pages in the inline TLB. Its loops for `REP CMPS` and `REP SCAS` compare the elements [in the memory of the host](../../crates/isa/x86_64/src/memory/elements.rs), one page at a time.

The x87 registers and the environment stay in the region state. An x87 instruction [loads its operands onto the FPU of the host](../../crates/smir/x86_64/src/lower/jit/x87_data.rs), runs there with the control word of the guest and stores the result, the flags and the tags. `FLDCW`, `FNSTCW` and `FNSTSW` with a memory operand copy a word of the state. A helper with the shared software implementation runs an instruction with an empty operand, a full stack, an unmasked or pending exception, or an operand that is not in the inline TLB. It also runs `FBLD`, `FBSTP`, `FXTRACT`, `FSCALE`, `FPREM`, `FPREM1` and the transcendental instructions, and every x87 instruction in a region with MMX instructions, whose registers occupy the FPU of the host.

`FXSAVE`, `FXRSTOR` and the `XSAVE` family call a [helper](../../crates/isa/x86_64/src/cpu/jit/memory/save_area.rs) that copies the state components between the region state and the area, whose one or two pages it [translates once](../../crates/isa/x86_64/src/memory/area.rs). The interpreter executes the instruction if it faults, if the area is not plain RAM or holds code, or if the new `MXCSR` or x87 status word has an exception that native code cannot raise.

A `LOCK` instruction, `XCHG`, `CMPXCHG8B` or `CMPXCHG16B` that finds its page in the inline TLB runs as a [`LOCK` instruction of the host](../../crates/smir/x86_64/src/lower/staged/atomic.rs) on the guest RAM. [`CMPccXADD`](../../crates/smir/x86_64/src/lower/jit/cmpccxadd.rs), `ADC`, `SBB`, `AND` and the others without a host instruction that returns the old value repeat `LOCK CMPXCHG` until no other processor has changed the operand in between. The first access to a page calls a helper, which enters the page in the inline TLB. An operand that is not aligned to its size always takes the helper. The helper and the interpreter access such an operand under a lock of the emulator, which an instruction of the host does not observe. `BT`, `BTS`, `BTR` and `BTC` with a bit offset in a register compute the address of the element first and then use the inline TLB as well.

Regions are compact, because the code that they rarely run exists once. [Shared sequences](../../crates/smir/x86_64/src/lower/jit/shared.rs) at the end of a region save and restore the registers, call the helper for an access that missed the inline TLB, call other regions and leave the region. Only code in a loop has the lookup in the inline TLB at each access. [Code outside a loop](../../crates/smir/x86_64/src/lower/jit/compact.rs) calls a shared one. Integer operations on RSP, RBP and R16 to R31 [change the register in memory](../../crates/smir/x86_64/src/lower/state_backed/in_place.rs), and one addition counts all [instructions that completed](../../crates/smir/x86_64/src/lower/retirement.rs) since the last place where native code can stop. A [branch](../../crates/smir/x86_64/src/lower/pending_count.rs) leaves the count to its target if every way to the target has the same one. On average a region needs 45 bytes for each guest instruction, measured over the 711 regions of the [optimizer fixtures](../../crates/isa/x86_64/src/cpu/jit/tests/optimized_programs/fixtures.rs).

Adjacent `PUSH`, `POP` and `MOV` instructions with one base register [share a lookup](../../crates/smir/x86_64/src/lower/jit/access_run.rs) in the inline TLB if their operands lie within 64 bytes. If the page is not there, or if the operands are in two pages, the instructions run one by one, so that each fault belongs to its own instruction. A lookup changes the flags of the host. The [flags of the guest](../../crates/smir/x86_64/src/lower/jit/status_flags.rs) stay in a stack slot between two lookups with no instruction in between that uses them.

A region that accesses plain RAM is compiled without the SMIR optimizer. Its lowerer is built for the operations as the lifter emits them. With the optimizer, these 711 regions need 45.4 instead of 44.9 bytes for each instruction, compilation takes 27% longer, the shell loop below needs 7% more host instructions, and [no vector loop becomes faster](../specifications/smir/09-optimization.md#12-complexity-and-measurements). A region that cannot be compiled this way uses optimization level 2.

A region ends at a call, at a return and at a branch that leaves it. If the region behind that place has [run before](../../crates/isa/x86_64/src/cpu/jit/chain.rs), native code [continues there directly](../../crates/smir/src/runtime/x86_64/chain.rs), with the guest registers still in the host registers. The caller has a second entry behind each call for the return. This holds for regions that only compute with registers, also those of the x87 FPU, and guest memory, and for those with the kernel instructions above. It also holds for regions that [read system registers or load segment registers](../../crates/isa/x86_64/src/cpu/jit/state/operations.rs), such as `RDTSC`, `SGDT` and `MOV DS, AX`, and for calls of the interpreter that change nothing the code depends on. A region [loads the vector registers and opmasks that it uses](../../crates/smir/x86_64/src/lower/vector/frame.rs) at its start and stores those that it changes at its end. With APX, R16 to R31 stay in the region state between the regions, so that code with and without them can follow each other. Regions with MMX registers or other state go on through the run loop. The run loop also takes over after 16384 instructions, and after a store to a page with compiled code. A run with an [exact number of instructions or a stop address](../../crates/isa/x86_64/src/cpu/jit/chain.rs), as the C API requests it, continues from region to region as well. Each region counts its loops against what is left, and the interpreter executes the last instructions if they are fewer than a region needs.

The regions that can follow each other are in a table for each address space and privilege level, and the last eight tables are kept. A system call and a switch between two processes therefore find their regions again. The first use of a region in a new address space, for example after `fork`, compares the physical pages of its code and needs no compilation.

The shell of BusyBox runs a loop with 200000 passes in 6.2 s of processor time and 95 billion host instructions this way. It needs 28.8 s and 416 billion if native code calls the callee [through the runtime](../../crates/isa/x86_64/src/cpu/jit/control_transfer/call.rs) and each region returns to it (Rosetta on an Apple M-series host, `opt-level = 2`).

Invalidations and changes of code from outside of the CPU work as on [AArch64 hosts](#x86-guest-on-aarch64-host): `INVLPG`, `INVPCID` and a load of CR3 do not discard regions, and the regions compare their code with the memory behind the next serializing instruction. If that instruction is a `CPUID`, a `SERIALIZE` or a write to a debug register, native code [leaves the region behind it](../../crates/smir/x86_64/src/lower/system/serialize.rs) when a comparison or a request of another CPU is pending.

`RAX_JIT_NO_CHAIN=1` selects that older way. A region then contains the code behind a call as well, as a region does whose blocks exchange values outside of the guest registers. `RAX_JIT_NO_CALL=1` ends a region in front of a call, and `RAX_JIT_NO_MEM=1` in front of every access to memory. Each variable works alone.

## x86 guest on AArch64 host

The [region runtime](../../crates/isa/x86_64/src/cpu/jit/aarch64/mod.rs) translates 64-bit, 32-bit and 16-bit code of machines and of `rax-user` processes, also in virtual-8086 mode. A region is the code that its entry reaches through fallthrough and direct branches within 4096 bytes, with the code after its calls, at most 512 instructions. One instruction never prevents a region, because each instruction runs in one of these ways:

- Host code from [`lower/aarch64/x86`](../../crates/smir/src/lower/aarch64/x86/mod.rs) or, for [vector and floating-point instructions](#vector-floating-point-mmx-and-x87-instructions), from `lower/aarch64/x86_simd`.
- A helper call for the operations of a vector or x87 instruction.
- A call of a [function of the runtime](../../crates/isa/x86_64/src/cpu/jit/aarch64/transfer.rs) in the middle of the region. `SYSCALL`, `SYSRETQ` and `IRETQ` of 64-bit kernels run this way, and `REP MOVS` and `REP STOS` that move at least 64 elements upwards in flat 64-bit memory. The interpreter gets a transfer that faults and every `SYSCALL` in `rax-user`. If the function cannot copy an element, for example because of a page fault or because this CPU has compiled code in the destination page, the interpreter continues with that element.
- A call of the function that implements the instruction in the interpreter, with the [operands that the compiler has decoded](../../crates/isa/x86_64/src/cpu/jit/decoded.rs). Most system instructions, port I/O, far transfers, `BOUND`, `INTO`, `ARPL` and `ENTER` with nested frames run this way. A function that only uses general registers and flags, such as those of `CPUID`, `RDTSC` and `INVLPG`, gets only these.
- An exit in front of the instruction. Only `HLT` needs one, unless it is the first instruction, because it stops the CPU.

The region continues behind such a call unless the instruction changes the mode, a segment, the address space or something else that the code was compiled for. In that case, for example after a far transfer or a load of CR3, native code goes on in the region that the runtime has for the new address. A call with decoded operands requires that the code has not changed. Otherwise, and for an operand that native code cannot handle, the interpreter fetches and decodes the instruction.

`cargo test -p rax-isa-x86_64 --features smir-jit --lib -- census::mode --nocapture` counts the encodings of each kind.

RAX to R15 live in X0 to X15, and R16 to R31 in memory. PSTATE holds SF, ZF, CF and OF, and CF equals the host's carry flag. Two more host registers hold AF and PF. An operation computes only the flags that a later instruction or an exit can observe. It also reproduces the values that the interpreter gives to architecturally undefined flags, so that both tiers continue a program identically.

Frequent system instructions have [host code](../../crates/smir/src/lower/aarch64/x86/privileged.rs) as well: `CLI`, `STI`, `CLAC`, `STAC`, `SWAPGS`, `PUSHF`, `POPF` unless it changes a flag other than IF that matters to the runtime, `RDFSBASE` and its relatives, reads of CR0, CR2, CR3 and CR4, and stores of segment selectors. The [runtime](../../crates/isa/x86_64/src/cpu/jit/aarch64/system.rs) decides from the mode, the privilege level, IOPL and CR4 which of them can complete. The interpreter runs the others and raises the exception.

Loads and stores probe the 1024-entry inline TLB of the software MMU. A naturally aligned operand, or one of a single byte, needs only one comparison with the tag of its page. The code for the others is at the end of the region and tests the page of the last byte. Where software has to order the accesses, every operand of several bytes has this longer test. After a miss, a helper performs the access and fills the entry. User code, supervisor code and supervisor code between `STAC` and `CLAC` have an inline TLB each, so that a system call leaves the entries of the program in place. The runtime prepares the TLBs for both values of RFLAGS.AC when native code starts, and `STAC` and `CLAC` select one of them. On both hosts, a load of CR3 removes only the pages that are [not global](../../crates/isa/x86_64/src/memory/fast_tlb.rs). An access that faults, that reaches a device or that writes to a page with compiled code goes to the interpreter before the instruction has changed any state. The runtime delivers a page fault of a machine at once, and native code continues in the handler of the guest. `LOCK` instructions, `XCHG`, `CMPXCHG8B`, `CMPXCHG16B` and `CMPccXADD` use FEAT_LSE. Without that feature, or if the operand is not naturally aligned, the interpreter executes them. The interpreter also executes a 64-bit `DIV` or `IDIV` whose dividend needs more than 64 bits, and every division that faults. [`PUSHA` and `POPA`](../../crates/smir/src/lower/aarch64/x86/legacy.rs) look up their eight operands together, and the interpreter executes them if the operands are not in one page. Repeated string instructions commit their registers after each element. A region ends in front of a repeated `MOVS` or `STOS` that needs the interpreter and may overwrite itself, so that a later fault still belongs to the original instruction.

In 64-bit mode, integer loads and stores through one base register, a copy of it or a value at a constant distance [share a lookup](../../crates/smir/src/lower/aarch64/x86/windows.rs) in the inline TLB. The first of them tests whether all bytes that they access, at most 256, are in one page of the TLB, and keeps their host address in a register for the others. If the bytes are not in one page, each access looks up its own address, so that it faults at its own instruction. A shared lookup ends at every instruction that can call the interpreter or change the access rights, and where control can come from two places.

Calls, returns and indirect branches [continue in other regions](../../crates/isa/x86_64/src/cpu/jit/aarch64/jump_cache.rs) through a jump cache of 16384 guest addresses. An address can be in one of four entries. After a miss, native code calls the runtime, which searches the table of all regions and adds the result to the cache. If the guest cannot fetch the instruction there, the runtime delivers the page fault, and native code continues in the handler. Code without a region goes to the interpreter, which counts its visits until it is hot enough to compile. Each mode and privilege level has its own cache. The kernel has one for all address spaces, because its pages are global, and the last programs have one each. When an address space returns, the runtime translates the pages of the code in its cache again and keeps the regions if they are at the same places. The regions of an older address space come back page by page, also for another process that has the same code at the same place, such as a child after `fork`. In `rax-user`, a system call ends the run of the CPU. The inline TLB and the jump cache stay valid for the next run until the [address space changes](user-mode/core.md), and the first instruction of each run counts as a visit, because no branch leads to it. Backward edges check the instruction budget and requests of other threads.

A near call is a host call, and a near return is a host return if it goes behind the call that the stack pointer belongs to. The processor then predicts it. The call leaves its return address and the host code behind it in a [table of 1024 entries](../../crates/isa/x86_64/src/cpu/jit/aarch64/returns.rs), and the return compares its target with the entry. A return without a matching entry, for example after a recursion that is deeper than the table or to a changed address, uses the jump cache.

The [vector registers of the guest stay in host registers](../../crates/smir/src/lower/aarch64/x86/entry.rs) while code without vector instructions runs, and go to memory if this code calls the runtime or ends. A vector instruction [loads them](../../crates/smir/src/lower/aarch64/x86/vector_checks.rs) if they are not in host registers, so a function that does not reach its vector instructions never loads them. A loop with vector instructions checks this once, in front of its first iteration.

A region [stays compiled](../../crates/isa/x86_64/src/cpu/jit/translations.rs) after its address space or its translation is gone. It runs again, also under another CR3, when the page tables map its address to the same bytes. If they map it to the same physical pages and nobody has written to them, the runtime finds that out without a new translation. `INVLPG` and a load of CR3 therefore do not discard regions. The next use of a region compares the physical pages of its code and [the bytes there](../../crates/isa/x86_64/src/cpu/jit/source.rs).

Stores of all CPUs, stores of devices and stores through `rax_memory::reservations` drop the regions of the page. The owner of a CPU can also store to the guest memory directly while the CPU does not run. The guest executes the new code behind its next serializing instruction (Intel SDM Vol. 3A, "Serializing Instructions"): a write to a control or debug register, `INVLPG`, `INVPCID`, `INVD`, `WBINVD`, `LGDT`, `LIDT`, `LLDT`, `LTR`, `WRMSR`, `CPUID`, `IRET` or `SERIALIZE`. The first of them after each call of `run` requires the comparison for every region, and the regions with the same code stay. An owner that reports all its stores says so with `VCpu::set_owner_reports_stores`, as the VMM does, and saves these comparisons. Native code of another CPU can hold a host pointer to a page from before the page had code, and it stores through that pointer without a report until it takes `kick_bits::TLB`. Therefore each serializing instruction also requires the comparison from the time at which a CPU registers a new page with code until `CodePageDirectory::peers_report_stores` confirms that no such pointer is in use. Another host thread that stores to code while the CPU runs has to use `rax_memory::reservations`.

While several threads run the CPUs of a guest, host code has to keep the order of x86 memory accesses. [`rax_memory::ordering`](../../crates/memory/src/ordering.rs) chooses between the hardware mode of Apple Silicon, `LDAPR` and `STLR`, and barriers. Accesses of one vCPU need none of them. [`--tso-policy`](../reference/command-line.md#scheduling-and-time) overrides the choice.

### Vector, floating-point, MMX and x87 instructions

[`lower/aarch64/x86_simd`](../../crates/smir/src/lower/aarch64/x86_simd/mod.rs) lowers a guest instruction as a whole, not one SMIR operation at a time. It covers SSE to SSE4.2, SSE4a, AVX, AVX2, FMA, F16C, AES, SHA, PCLMULQDQ, GFNI, XOP, AVX-512 with opmasks and embedded rounding, the AVX10.2 forms that SMIR has, MMX and x87. Bits 127:0 of XMM0 to XMM15 live in V0 to V15 while a region with such instructions runs. The other vector bits, opmask registers, MXCSR, MMX and x87 state are in [`X86A64ExtState`](../../crates/smir/src/abi/aarch64/x86_guest.rs).

An instruction runs in one of three ways:

- Inline code. It checks for operands for which the two architectures give different results, for example a NaN operand or a conversion out of range, before it changes guest state, and passes them to the helper.
- One call of a [helper](../../crates/smir/interpreter/src/runtime/x86_guest/mod.rs) that executes the SMIR operations of the instruction in the SMIR interpreter. The region continues after it. Only the x87 transcendental instructions have no inline form.
- The interpreter of the vCPU, if the instruction raises an exception. The region leaves the instruction in its initial state and has stored none of its operands, because it checks all of them before the first store.

CR0.EM, CR0.TS, CR4.OSFXSR, CR4.OSXSAVE and XCR0 decide which vector registers a program may use. They are part of the key of a region, so its code does not check them. An instruction that they stop runs in the interpreter, which raises `#UD` or `#NM`.

`FPCR` holds the rounding control, DAZ and FTZ of MXCSR. With FEAT_AFP it also lets scalar instructions keep the upper elements of their destination. `FPSR` collects the exception flags, and MXCSR receives them when native code moves the vector registers to memory. If MXCSR unmasks an exception, the region is compiled without inline arithmetic, because only the helper finds the exception before it writes a result. x87 arithmetic, square roots and remainders use integer routines for normal numbers and zeros with 53-bit and 64-bit precision and rounding to nearest. Conversions to integers and decimal numbers support every rounding mode. Other operands and modes use the helper.

Outside 64-bit mode, addresses add the segment bases and wrap at 16 or 32 bits. A legacy SSE instruction whose 16-byte memory operand has to be aligned checks this together with the inline TLB: the comparison with the tag of the page includes the low bits of the address. An inline load with an opmask reads its complete operand. The helper executes the instruction only if a part of the operand is not in accessible RAM, because an element that is masked off must not fault.

The emitter carries two kinds of knowledge from one instruction to the next and through branches. Nothing is known behind an instruction that the interpreter of the vCPU has executed.

- A VEX or EVEX instruction clears the register above its result. The emitter follows [which upper parts are already zero](../../crates/smir/src/lower/aarch64/x86_simd/zero.rs) and omits the stores that would clear them again.
- V16 to V31 [keep parts of vector registers and constants](../../crates/smir/src/lower/aarch64/x86_simd/kept.rs) that an instruction has loaded or stored, so that later ones do not load them. Every change also goes to memory, and code can leave the region at any point.

A region with a loop is emitted twice. The first result shows which values the loop loads and what is zero at its end. The second one loads these values in front of the loop. If the loop clears parts that are not zero at its start, its first iteration gets [its own code](../../crates/smir/src/lower/aarch64/x86/peel.rs), and the later iterations contain no such stores.

The tests in `crates/smir/interpreter/src/runtime/x86_guest/tests/` run each lifted encoding of their templates natively and in the SMIR interpreter from the same random states and compare the registers, status flags and memory. `cargo test -p rax-smir-interpreter --features jit --lib -- x86_guest --nocapture` also prints how many instructions run inline and through the helper. The region tests in `crates/isa/x86_64/src/cpu/jit/tests/` compare with the direct x86-64 CPU: `census/` all encodings with ordinary operands, `aarch64/vectors.rs` vector instructions with random state, `aarch64/vector_zero.rs` branches and loops over instructions that use the same few vector registers, `aarch64/vector_programs.rs` longer programs, operands at the end of a mapping and stores to the running code, `aarch64/vector_loops.rs` loops of any encodings that fault, change their own code or load other control registers, and `aarch64/stress.rs` loops with calls in slices of one or more instructions, with segment bases, alignment checks and stores to the running code. `aarch64/census.rs` also checks that the encodings that the census counts as native run without the interpreter.

## AArch64 guest execution

The software AArch64 vCPU and the `rax-user` CPU adapter compile hot code to native regions on AArch64 and x86-64 hosts. Both hosts share one [region compiler and runtime](../../crates/isa/arm/src/aarch64/jit/mod.rs). A region is the code reachable from an entry by fallthrough, direct branches and calls, with the code after the calls, up to 512 instructions, 128 blocks and 4 pages. It leaves out code that the CPU [has not executed yet](../../crates/isa/arm/src/aarch64/jit/executed.rs), which is mostly error handling. A return compares its target with the calls inside the region, at most four of them, before it leaves. Any other branch to a register does the same with the targets that it has led to at least every fourth time, and their code belongs to the region.

The [planner](../../crates/isa/arm/src/aarch64/jit/plan.rs) chooses how native code executes each instruction:

- An AArch64 host that has the extension executes Advanced SIMD and floating-point instructions, atomic operations, ordered accesses, and loads and stores of vector registers in their original encoding. An x86-64 host translates their SMIR or their encoding.
- All other instructions with SMIR use the lowerer of the host.
- `MRS` of identification, control and exception registers, and `MSR` of registers that only `MRS` and exceptions use, access a field of the CPU.
- SVE instructions that have the effect of an Advanced SIMD instruction or a constant at the usual vector length, 128 bits, run as such. Predicates are fields of the CPU, so instructions that generate, combine, count or test them are [integer operations](../../crates/isa/arm/src/aarch64/jit/sve_predicates.rs) on both hosts. Other SVE instructions on vectors run as [sequences of Advanced SIMD instructions](../../crates/isa/arm/src/aarch64/jit/sve_vectors/mod.rs). They expand the governing predicate to a mask, use zeros as the operands of inactive elements so that these raise no floating-point exception, and insert the active results. A gather or scatter looks up the [host address of each active element](../../crates/isa/arm/src/aarch64/jit/sve_vectors/elements.rs) in the TLB before it changes anything. After a failed lookup, the runtime executes the whole instruction and adds the pages of all elements to the TLB. The [steps of exponential and trigonometric functions](../../crates/isa/arm/src/aarch64/jit/sve_vectors/functions.rs) and the [searches](../../crates/isa/arm/src/aarch64/jit/sve_vectors/search.rs) `MATCH`, `NMATCH`, `HISTCNT` and `HISTSEG` are sequences as well. BF16 arithmetic has none. An x86-64 host [translates each step](../../crates/smir/src/lower/cross/arm/aarch64/x86_64/sequence.rs) of a sequence, and uses only those of which it has all steps.
- A CPU can have SVE vectors of 256 bits for the [few instructions](../../crates/isa/arm/src/aarch64/execute/sve/wide.rs) that the interpreter has for them. Their upper halves are fields of the CPU. Native code for these vectors [executes an instruction once for each half](../../crates/isa/arm/src/aarch64/jit/sve_vectors/wide.rs), and calls the interpreter for `LD1`, `ST1`, and `LDR` and `STR` of vectors.
- The loads and stores of FEAT_LRCPC3 are [one or two ordered accesses](../../crates/isa/arm/src/aarch64/jit/ordered.rs) of a general-purpose register, which hold the value of a vector register if the instruction has one. Both find their page in the TLB before the first one loads or stores.
- `SMSTART`, `SMSTOP`, writes of `SVCR`, `ZERO` and the outer products of bytes are [functions](../../crates/isa/arm/src/aarch64/jit/streaming.rs) that native code calls without decoding the instruction. The code of a region depends on whether the CPU may execute instructions of SME.
- `IRG`, `GMI`, `ADDG`, `SUBG`, `SUBP` and `SUBPS` are [integer operations on the tag bits](../../crates/isa/arm/src/aarch64/jit/tags.rs). In memory without allocation tags, which the machines and programs of RAX have, a loaded tag is zero and a stored one is lost, so `LDG` clears the tag bits of its register and `STG` and `ST2G` only write their base register back. `LDGM` and `STGM` still look up the page of their block in the TLB, because they fault like accesses to data. `STZGM` has the effect of `DC ZVA`. The interpreter executes `LDGM`, `STGM` and `STZGM` at EL0, where they are undefined. An [`ArmMemory`](../../crates/isa/arm/model/src/common/memory/mod.rs) that stores tags gets each tag load and store from the interpreter.
- SM3, SM4, the SVE bit permutations, `BFDOT`, `BFMMLA`, `URECPE` and `URSQRTE` of Advanced SIMD, and the rounds of SHA-1 and SHA-256 are [functions of vectors](../../crates/isa/arm/src/aarch64/jit/vector_functions.rs) that native code calls without decoding the instruction, unless the host has such an instruction. The BF16 arithmetic of SVE runs the same way on both hosts. So do, on an x86-64 host, the conversions to BF16 and those that round to odd, `FRECPX` with half precision, and `URECPE` and `URSQRTE` of SVE. These [functions of elements](../../crates/isa/arm/src/aarch64/jit/float_functions.rs) follow the governing predicate and accumulate exceptions in `FPSR`.
- `LDTP`, `STTP` and stores that write back to their own source are [accesses with other operands](../../crates/isa/arm/src/aarch64/jit/host.rs) than the original encoding. `CASP` with a register that the host uses otherwise, or on an x86-64 host, is a [compare-and-swap of one or two doublewords](../../crates/isa/arm/src/aarch64/jit/pairs.rs).
- Writes of system registers that native code does not store itself, and the maintenance of instruction caches and TLBs, call the [function of the interpreter for system instructions](../../crates/isa/arm/src/aarch64/jit/helper.rs) without the decoder and without storing the vector registers. `SEV`, `SEVL` and a `WFE` that finds an event only [use the event register](../../crates/isa/arm/src/aarch64/jit/system.rs).
- For everything else, native code calls the interpreter, which decodes the instruction, and continues after it. This includes a `WFE` that has to wait, the `DSB` of a CPU in a cluster, tag accesses in memory that stores tags, and vector instructions on an x86-64 host while `FPCR` sets `FIZ`, `AH` or `NEP`.

If an instruction of the last two kinds faults, produces an exit, or changes the exception level, the translation, or another condition that the region was compiled for, the region ends after it with the precise state.

Two kinds of instructions only need the runtime at times:

- Both hosts execute the load-exclusives and store-exclusives of a CPU without peers themselves, also those of pairs, if the page is in the inline TLB. Native code [records the address and the value](../../crates/isa/arm/src/aarch64/jit/exclusive.rs) that it loaded, and the store-exclusive compares the memory with them. The interpreter has the monitor of the memory system instead, and only one of the two is armed at a time. A comparison misses a store of the same value by another CPU or another thread of `rax-user`. If there are any, code for an AArch64 host [uses the exclusive monitor of the host](../../crates/smir/src/lower/aarch64/exclusive.rs), which every store clears. The runtime can clear it as well, so after 256 failures in a row the memory system decides until a store-exclusive has succeeded. On an x86-64 host, the exclusive accesses of these CPUs always call the memory system. A process of `rax-user` counts as a CPU without peers until its second thread starts. A pair of doublewords needs `CMPXCHG16B` on an x86-64 host.
- Native code first looks for an instruction for pointer authentication among [earlier results](../../crates/isa/arm/src/aarch64/jit/pauth_results.rs) for the same operands, keys and controls. Without one, the runtime computes and records the result. `LDRAA` and `LDRAB` load from the address that they find in this way.

A region ends at instructions that take or return from an exception, at `WFI`, and at indirect branches that it does not predict. After `SVC` and `ERET` within AArch64 state, the runtime [changes the exception level](../../crates/isa/arm/src/aarch64/jit/exceptions.rs) and continues with the region at the target. In a VM, it does the same after an instruction that faults, and after an access of a device, which the interpreter executes. Native code sets and clears the interrupt masks of `MSR DAIF`, `DAIFSet` and `DAIFClr` itself. It only calls the CPU if the write unmasks an interrupt that is pending. `cargo test -p rax-isa-arm --features smir-jit --lib -- census --nocapture` counts the encodings of each kind on the host.

Loads and stores first probe a 1024-entry inline TLB of plain-RAM pages. One probe covers all registers of an instruction, and instructions that access memory close to each other [share one probe](../specifications/smir/09-optimization.md#13-accesses-with-one-address-translation). Native code first compares the address with the [page that was accessed last](../../crates/smir/src/abi/aarch64/recent_pages.rs) through the same base register, whose entry the host finds without waiting for the address. This costs time if nearly every access goes to another page, as in a hash table. Native code therefore [counts the changes of a page](../../crates/isa/arm/src/aarch64/jit/scattered.rs). If an access causes so many that they slow down the program, the runtime compiles its regions again, and the new code probes the whole TLB at once. After a miss, a helper or the interpreter executes the access with the CPU's MMU and fills the TLB. An access that crosses a page always calls the helper, which [uses the entries of both pages](../../crates/isa/arm/src/aarch64/jit/page_crossing.rs) if they are in the TLB. A load or store with SMIR that the helper refuses, for example of a device, exits at its own guest PC with registers, flags, and memory unchanged; the region compiler sets `FunctionAttrs::precise_memory_exits` so that the optimizer keeps every register and flag write that such an exit can observe. The TLB stays empty for MMIO, pages with a Device memory type, tagged addresses, big-endian data, alignment checking, and watchpoints. It also refuses a page whose host memory is not aligned to 4 KiB, because `DC ZVA` clears the aligned block around the address that the host uses. All machines and programs of RAX have aligned pages. The write half of the TLB also excludes pages with compiled code. Each exception level has its own TLB, so an exception and its return keep the entries, and `LDTR` and `STTR` at EL1 use the one of EL0. In a VM, the interpreter uses the same entries for the instructions between two regions, and has a third TLB for its fetches. Up to 16 of these instructions [share one reading of the host clock](../../crates/isa/arm/src/aarch64/jit/clock.rs), unless they access a counter or a timer, so a timer interrupt can arrive a few instructions later. `rax-user` changes mappings outside the CPU, so its interpreted instructions translate every access.

A switch between processes writes another table address or ASID to `TTBR0`. The CPU then [sets aside](../../crates/isa/arm/src/aarch64/jit/address_spaces.rs) the TLB of EL0, the links between its regions and the knowledge that these regions match their pages. It keeps them for the last 8 address spaces and uses them again when the same table address and ASID return. The entries for the upper half remain unless the ASID changes and one of their pages is not global. A `TLBI` removes [the pages, the ASID or everything that it names](../../crates/isa/arm/src/aarch64/system/tlbi.rs) from the current and the other address spaces. Regions are compared with their pages again only if it names a page with compiled code.

The CPUs of a cluster use their TLBs and regions only [while they execute native code or an accelerated step](../../crates/isa/arm/src/aarch64/jit/peers.rs). `TLBI` and `IC` broadcasts raise an epoch and ask the other CPUs to leave native code. A CPU that missed no more than 64 `TLBI` broadcasts applies each of them, and otherwise removes all entries. The `DSB` that completes them waits until every other CPU has stopped using its caches or has applied the broadcast. A CPU does not count as using its caches while it compiles or waits, so the others do not wait for that.

A store has to clear the reservations that other CPUs have in the memory system. A page with such a reservation is therefore in no write TLB. Each CPU keeps the [physical addresses of these pages](../../crates/isa/arm/src/aarch64/jit/tlb.rs) instead, so that its stores to them reach the shared memory without another translation. On an AArch64 host, native code makes few of these reservations. When it next loads exclusively from such a page and no reservation is left there, the page returns to the write TLBs.

The CPUs of a cluster, the threads of a `rax-user` process that `clone` creates, and the address spaces of one CPU [share native code](../../crates/isa/arm/src/aarch64/jit/translations.rs). A CPU looks for the code of another one before it compiles, and uses it if the same instructions are in the same physical pages and the code was compiled for the same conditions.

`SCTLR_ELx` stack-alignment checking, which Linux enables, applies to accesses through SP only. The compiler [follows SP through the region](../../crates/isa/arm/src/aarch64/jit/stack.rs). A region starts only with a 16-byte aligned SP if one of its accesses uses the SP of the entry. Native code checks SP again before the first access after an instruction that may have misaligned it, and leaves the access to the interpreter, which raises the fault, if SP is misaligned.

On an AArch64 host, guest registers live in the host registers of the same number. Guest SP, X18, X28 and X30, whose host registers have other uses, and temporary values live in host registers whose guest registers the region does not name. On an x86-64 host, the most used general and vector registers of a region live in host registers until it ends, and the guest state in memory has the others. On both hosts, regions [branch to each other](../../crates/isa/arm/src/aarch64/jit/link.rs) through a table of guest PCs without returning to Rust, until the instruction budget ends or another thread requests an exit. The table has 16384 entries for each value of PSTATE.BTYPE. A branch back in a loop checks both conditions, on an AArch64 host [with a single branch](../../crates/smir/src/lower/aarch64/loop_edges.rs) that a loop never takes while it goes on. The runtime provides the vector registers and the floating-point state to native code once a region needs them. They then stay in the host registers in all regions until native code returns, also in those that do not use them.

An x86-64 host computes floating-point results with its own instructions and adds the exceptions that `MXCSR` reports to `FPSR`. The code of a region is for the value of `FPCR` that it was compiled with, and `MXCSR` has its rounding mode and its flushing of subnormal numbers. For results that the two architectures define differently, such as NaNs, and for all results while `FPCR` enables traps or sets `FIZ`, `AH` or `NEP`, native code calls the implementation of the interpreter. It uses SSE4.2, AVX, AVX2, BMI, FMA, F16C, AES, PCLMULQDQ and SHA instructions only if the processor has them. [Sequences of SSE2 instructions](../../crates/smir/src/lower/cross/arm/aarch64/x86_64/sse2.rs) replace those of SSE4.2 and AVX2. Without the other extensions, fused multiply-add, half-precision and cryptographic instructions call the interpreter.

A region starts at the target of a jump, where native code stopped, or right after an exception or system instruction. An address becomes a region after 64 arrivals, unless `RAX_A64_JIT_HOT_THRESHOLD` sets another number. A region does not copy code that has a region of more than 32 instructions already, but branches to that. `BTI`, `PACIASP`, `AUTIASP`, and the other pointer-authentication hints compile to nothing on a CPU without the feature. No region runs while an instruction breakpoint is set, whether the guest set it through the debug registers or the host through `ArmCpu::set_breakpoint`. Compiled code survives exceptions. It is discarded by stores to its physical pages, by instruction-cache maintenance of them through any mapping, by guest writes to `HCR_EL2` and `SCR_EL3`, and when the host changes the pointer-authentication or floating-point features of the CPU, resets it, or replaces its state. In a cluster, stores of another CPU to compiled code take effect with the instruction-cache maintenance that the architecture requires.

## Cortex-M regions

The [Cortex-M region compiler](../../crates/isa/arm/src/cortex_m/jit/mod.rs) has its own decoder for the M profile and does not use the Thumb lifter. It translates instructions into SMIR over an AArch64 register file, which the lowerers for AArch64 guests compile on both hosts. A region is the code reachable from an entry, up to 400 instructions, including called functions and the code after the calls. The compiled code depends on the IT state and on the processor mode, the selected stack and the trap settings in `CCR`.

`BKPT`, `WFI`, `SVC` and a `WFE` that has to wait end a region. So does a misaligned constant address that always faults. All other instructions that the interpreter implements have native code, and only exclusive accesses that need the exclusive monitor call a helper. Where a region ends, native code [continues in the next one](../../crates/isa/arm/src/cortex_m/jit/link.rs) without returning to Rust, also at `TBB`, `TBH` and function returns. It returns when a write to `CONTROL` changes the stack or the privilege. In a vCPU, the runtime [enters and leaves handlers](../../crates/isa/arm/src/cortex_m/jit/call.rs) for an `SVC`, a `BX` and a `POP` without fetching or decoding the instruction again, and native code goes on in the next region. The [Arm page](arm/README.md#native-execution-of-cortex-m-code) describes memory, exclusive accesses, interrupts and timers.

## AArch32 and Thumb regions

`rax-user`, the 32-bit Arm boards and the C API share one [region runtime](../../crates/isa/arm/src/aarch32/jit/mod.rs) for A32 and Thumb code. The [region compiler](../../crates/smir/src/lower/cross/arm/aarch32/region/mod.rs) turns each decoded instruction into an operation of its own region form, not into SMIR operations, and has one emitter for each host. A region is the code reachable from its entry through fallthrough and direct branches in the same instruction set, at most 256 instructions in 48 blocks. It does not include called functions, but the code after a call belongs to it.

An address becomes a region after 8 arrivals. Nothing refuses a region: each instruction runs in one of these ways:

- Host code. This covers conditional execution and IT blocks, the shifter operands with their carry, R15 as an operand and as a destination with interworking, single, double, multiple, exclusive, acquiring and releasing loads and stores, `SWP`, `CLREX`, saturating, parallel and long multiplications, and VFP and Advanced SIMD instructions. Of the system instructions, `MRS`, `MSR`, `CPS` and `SETEND`, the transfers of `SPSR`, `FPSCR` and the thread ID registers, the reads of `SCTLR` from ARMv6 on, the barriers and the cache maintenance operations have host code. So have `LDM` and `STM` of the User registers without writeback, in little-endian data and in IRQ, Supervisor, Monitor, Abort and Undefined mode, where only R13 and R14 differ from the User registers.
- A helper call that executes a VFP or Advanced SIMD instruction in the interpreter and changes only the vector registers and `FPSCR`. `VJCVT`, short vectors of VFP (`FPSCR.Len` above 0), scalar VFP instructions with exception traps enabled in `FPSCR`, and instructions that the host has no equivalent for run this way.
- A call of the [runtime](../../crates/isa/arm/src/aarch32/jit/system.rs) for a system instruction. Native code stores the state, and the runtime executes the instruction as it was decoded when the region was compiled. The board does not see it as a step of its own. `SVC`, `HVC`, `BKPT`, `SRS`, `SEV`, `SEVL`, all exception returns, the other forms of `LDM` and `STM` of the User registers, the transfers of other coprocessor registers (`MRC`, `MCR`, `MRRC`, `MCRR`), `VMRS` and `VMSR` of registers other than `FPSCR`, data processing with `RRX` of the PC, and most instructions with UNPREDICTABLE operands run this way. So do [accesses to RAM](../../crates/isa/arm/src/aarch32/jit/transfer.rs) that the inline TLB does not allow and, in memory shared by several CPUs, exclusive accesses that are not one operation of the host. Native code checks the condition first, and does not call the runtime if it fails. It continues at the next instruction, or in another region if the instruction took an exception, returned from one, or changed the mode, the translation or a control. In `rax-user`, `SVC`, `HVC` and `BKPT` leave native code, because the process handles them.
- A callout. The owner of the CPU, for example the board, runs the instruction as one of its steps. `SMC`, `WFE`, `WFI` and the CP15 operation that waits for an interrupt, the transfers of the debug channel of the ARM926, `LDC`, `STC`, the XScale coprocessor and undefined instructions are callouts. Accesses to devices and accesses that fault also run in the interpreter. Native code continues after a callout unless the instruction halted the CPU or raised an exception.

`BXJ` is a branch in host code while Jazelle execution is disabled. On a core with Jazelle, `JMCR.JE` enables it.

The host code of `MSR` and `CPS` changes the condition flags and the interrupt masks. It calls the runtime if the instruction would change the mode or the data endianness, or unmask an interrupt that is pending. So does the host code of `SETEND` if the endianness changes, and that of `VMSR FPSCR` if it changes the rounding mode or another control that the code was compiled for. The runtime then continues with code for the new state. An interrupt that an instruction unmasks is taken before the next one.

`RAX_A32_CENSUS=1 cargo test -p rax-isa-arm --features smir-jit,vcpu --lib -- aarch32::jit::tests::census --nocapture` counts the instructions of each kind on the host and names those without host code. On a host with all optional extensions, it fails if an instruction runs in another way than listed in the [test](../../crates/isa/arm/src/aarch32/jit/tests/census.rs).

On an AArch64 host R0 to R14 live in W0 to W14, NZCV holds the condition flags, and `FPCR` has the guest's floating-point controls. Almost every VFP and Advanced SIMD instruction is one host instruction, and those of optional extensions need the extension on the host. Advanced SIMD arithmetic ignores the rounding mode and the other controls of `FPSCR`. If `FPSCR` selects different ones, native code switches `FPCR` between the two kinds of arithmetic. A block starts with the controls that its first arithmetic instruction needs, and jumps to it switch them if necessary, so that a loop with arithmetic of one kind does not switch them in each round.

The extension registers are in memory, and each result is stored there at once. V16 to V31 on an AArch64 host and XMM8 to XMM15 on an x86-64 host also hold [copies](../../crates/smir/src/lower/cross/arm/aarch32/region/copies.rs) of the registers that a region uses, so that the next instruction does not have to wait for the store. The compiler emits a region with VFP or Advanced SIMD instructions twice: the first pass finds the registers that each loop reads before it writes them, and in the second one every jump to the loop provides their copies. On x86-64, a few instructions need XMM8 to XMM15 for their own results and end all copies: the shifts by a register, the SHA rounds, `VQRDMLAH`, `VQRDMLSH`, the matrix products of bytes, the sums of BF16 products, quadword arithmetic on half-precision numbers, and roundings with ties away from zero.

On an x86-64 host eleven registers live in host registers and MXCSR has the guest's rounding mode. VFP and Advanced SIMD use SSE4.1. Some instructions also need a processor extension, and call the helper without it:

| Instructions | Extension |
|---|---|
| Shifts by a register: `VSHL`, `VRSHL`, `VQSHL`, `VQRSHL` | AVX2 |
| `VFMA`, `VFMS`, `VCMLA`, `VFMAL`, `VFMSL`, `VFMAB`, `VFMAT` | FMA |
| Arithmetic, comparisons and conversions of half precision, `VFMAL`, `VFMSL` | F16C |
| `AESE`, `AESD`, `AESMC`, `AESIMC` | AES |
| `VMULL.P64` | PCLMULQDQ |

On an x86-64 host, half-precision operands are widened to single precision, and the single-precision result is rounded again. The SHA instructions are sequences of SSE instructions, and `VDOT` and `VMMLA` of BF16 numbers derive their rounding to odd from the exact error of each sum. These forms call the helper there whatever extensions the host has:

- Advanced SIMD floating point and conversions to BF16 while `FPSCR` selects a directed rounding mode.
- Arithmetic in half precision while `FPSCR.FZ16` is set.
- Conversions of half precision while `FPSCR.AHP` selects the alternative format.

Inline code checks for operands and results that the two architectures treat differently, and passes them to the helper before it changes guest state. Examples are NaNs, subnormal numbers that the guest flushes, and conversions out of range. AArch64 hosts need such checks for the VFP11 and the VFP9-S, which treat subnormal numbers in their own way, and for conversions to 16-bit fixed point.

Loads and stores probe a 1024-entry inline TLB. After a miss, the runtime translates the page once and fills the entry if it is plain RAM, a tightly coupled memory, a boot ROM or a NOR flash that returns its array. A load has no translation that lets it write to a ROM or a flash. The runtime executes accesses to RAM without such an entry: stores to pages with compiled code, accesses that cross a page, and misaligned accesses that rotate. The bytes of an access in the second page have the translation of that page, and nothing is transferred if one of the pages faults. The runtime finds the [memory of both pages](../../crates/isa/arm/src/aarch32/jit/transfer.rs) through the TLB if it can, also for UNPREDICTABLE transfers that have no native form. The interpreter runs accesses to devices and those that fault. For big-endian data, the code [reverses the bytes of each element](../../crates/smir/src/lower/cross/arm/aarch32/region/aarch64/byte_order.rs) between the memory and the register. A region is compiled for one byte order. A fault has the precise state, and an `LDM` or `STM` that faults leaves the same registers and memory as in the interpreter.

Accesses of a block at constant distances from one register, such as those to a stack frame, [share one probe](../../crates/smir/src/lower/cross/arm/aarch32/region/windows.rs) if they lie within 1024 bytes. The instructions from the probe to the last such access have two copies in the host code. The first one never calls the runtime. Where it would have to, for example because the range crosses a page, it goes on at the same instruction of the second copy, in which each access has its own probe.

The [inline translations](../../crates/isa/arm/src/aarch32/jit/views.rs) of the last 32 combinations of tables, ASID, domain access and mode are kept, so that a kernel finds them again after a switch to another process and back. A new combination takes over the global entries of the last one with the same registers for the kernel. A TLB invalidation by address or ASID ends only the entries that it names.

If only this CPU stores to the memory and the data is little-endian, a load relative to the PC from the page of the instruction becomes [the constant itself](../../crates/isa/arm/src/aarch32/jit/discover.rs), and an `LDR` of the PC from there a direct branch. A store to the constant discards the region, like a store to its instructions.

If the memory belongs to one CPU, an `LDREX` of a page that has an inline translation for stores opens a [reservation in native code](../../crates/smir/src/lower/cross/arm/aarch32/region/aarch64/sync.rs), and the matching `STREX` ends it. Only this CPU can change the reserved bytes. The first other store, the next call of the runtime that executes an instruction and the end of the run hand the reservation to the interpreter's monitor. From then on, stores to the reserved page and exclusive stores call the runtime until the reservation ends, and other stores stay native. An aligned `STREX` without any reservation fails in native code, also in shared memory. Linux executes one to clear the monitor when it returns from an exception.

If several threads of a `rax-user` program, or several vCPUs of a `rax_vm` of the C API, use the memory in parallel, these rules apply:

- An `LDREX` and its `STREX` become a load and a [compare-and-swap](../../crates/smir/src/lower/cross/arm/aarch32/region/pairs.rs) if no instruction between them accesses memory and at most two block boundaries separate them. The runtime executes all other exclusive accesses with the monitor that the CPUs share, and native code goes on after them.
- Other stores stay native. A CPU [announces its direct stores](../../crates/memory/src/reservations/processors.rs) and leaves native code after at most 4096 instructions, so that another one can turn them off for a page before it reserves bytes there. Stores to such a page call the runtime until about 250 of them have been made without a new reservation.
- An `ISB` calls the runtime. After it, the CPU executes the code that others have written before. A vCPU in system mode [takes a page from the others](../../crates/isa/arm/src/aarch32/jit/physical.rs) when it compiles code from it, and is told of later stores. In user mode the address space of `rax-user` reports changes of code, unless the program maps executable pages as shared. Without such reports, as in the C API, a CPU compares its compiled code with memory after each `ISB`.
- An inner shareable TLB invalidation (`TLBIALLIS`, `TLBIMVAIS`, `TLBIASIDIS`, `TLBIMVAAIS`) of a vCPU in system mode [ends the translations of all others](../../crates/memory/src/reservations/processors.rs). The vCPU waits until they have left native code, and they drop their inline TLBs and look up their code again before they enter it the next time.

A device on another thread can also replace code, even if there is only one CPU. An `ISB` therefore calls the runtime unless the machine states that [nothing else stores to the RAM](../../crates/isa/arm/src/aarch32/jit/mod.rs) while the CPU runs. The boards state this, because their devices transfer data on the thread of the CPU. Cores before ARMv6 have no `ISB`, so an invalidation of their instruction cache takes its place.

A jump out of a region searches a [table of guest addresses](../../crates/smir/src/abi/aarch32/region.rs) and enters the next region without returning to Rust, until the instruction budget ends. The first 2048 entries of the table are searched in the region itself. An address that is not there is searched in another 8192 entries before native code calls the runtime. The [Arm page](arm/README.md#native-execution-of-a32-and-thumb-code) describes budgets, interrupts and timers of the boards.

## RISC-V state-backed regions

RISC-V regions work on the architectural state object. Machines and `rax-user` share one [region compiler and runtime](../../crates/isa/riscv/src/jit/mod.rs) for RV32 and RV64 on x86-64 and AArch64 hosts. A region is the code reachable from an entry PC, up to 512 instructions in blocks of at most 32, without branch sides that the hart has not executed and, unless the region is hot, without larger procedures that it calls. A hot region that the hart leaves often has up to 1024 instructions. Every instruction can be part of one. For an instruction without generated code or another helper, such as `SFENCE.VMA` and an access to `satp`, native code stores the state and calls a function of the runtime. It executes the decoded instruction as the interpreter does, without a step of the interpreter, and native code continues. An illegal instruction continues in its handler if the caller leaves traps to the hart.

Native code ends only for another trap, an environment call that the guest does not handle, `EBREAK`, `WFI`, an exhausted budget, a request of the host, an access that the interpreter has to repeat, a pending interrupt, changed code, or a jump to a PC without a region. A return to a caller in the same region stays inside. On other jumps, and when an instruction in the runtime changed the PC, the privilege or the translation, it searches a table of 4096 entries, keyed by the PC and the fetch address space, and enters the next region. For a region that is not in the table it calls the runtime, which searches all regions of the hart. Loads and stores close to each other [share one probe](../specifications/smir/09-optimization.md#13-accesses-with-one-address-translation) of the inline TLB. The [architecture page](riscv/README.md#smir-and-native-execution) describes translation, devices and interrupts.

## Hexagon lifting

Hexagon scalar/HVX instructions are lifted and interpreted through SMIR in the dedicated lift suite. Packet semantics impose an additional obligation: the lifted representation must preserve packet-old reads, forwarding, and packet-end commit rather than treating the packet as an ordinary sequential list.

On x86-64 and AArch64 hosts, `HexagonVcpu` also compiles a region of up to 64 packets with its branches and hardware loops on the twelfth visit of its first packet, and a packet that runs outside of regions on its 48th visit. See [Native packet execution](hexagon/README.md#native-packet-execution) and [Native regions](hexagon/README.md#native-regions).

## eBPF and Solana SBPF lifting

eBPF and Solana `SBPF` instructions are lifted through `EbpfLifter` (`crates/smir/src/lift/ebpf/`) into
SMIR blocks and functions over `SourceArch::Ebpf` (`EbpfReg::R(0..=10)`, `EbpfReg::Pc`). The
lifter preserves dialect-specific division/modulo sanitization (RFC 9669 non-trapping
zero/overflow vs Solana `SBPF` trapping division/remainder), Solana `SBPF` `V0`–`V4` `ALU32`
sign/zero-extension rules, `V2` `SUB_IMM` operand order, `PQR` 64×64→128-bit high multiplication
(`UHMUL64`/`SHMUL64`), and `BPF_ATOMIC` read-modify-write operations. The selected matrices run
at O0/O1/O2 in `ebpf_smir_lift` and use the specification-derived evaluator in `ebpf_diff`.
`EbpfLifter::lift_program` discovers separate functions; observable guest boundaries preserve
instruction counting and precise exits. A guest boundary charges the instruction meter (whose
exhaustion is the fatal `EbpfTrap::ExceededMaxInstructions`, distinct from the interpreter's
resumable `InsnLimit` slice) and then validates the fetch exactly as `EbpfCpu` does. A jump out of
`EbpfConfig::text_range` traps at the jump, also after an optimization level has joined its target
block. Only a jump of distance 0 in the last slot of the text traps one instruction later than on
`EbpfCpu`, because the IR does not tell it from falling through. A reachable
instruction that cannot be lifted ends its block with `TrapKind::Ebpf(EbpfTrap)`, which raises
the direct CPU's trap only when executed; guest memory faults likewise surface as
`EbpfTrap::MemoryFault` with the effective address, width, and direction. `ebpf_diff` replays
the Linux kernel, `bpf_conformance`, and pinned Anza corpora on every plane;
`tools/verification/ebpf/conformance` and `tools/verification/ebpf/reference` run those oracles live.

Two optimizer contracts that every ISA relies on were made explicit by these campaigns: a
function's entry block has an implicit external predecessor and is never merged into another
block, and `DivU`/`DivS` are side-effecting because a zero divisor (or quotient overflow) traps
even when the quotient is dead.

### eBPF and Solana SBPF native code

`EbpfJit` (`crates/isa/ebpf/src/jit/`) runs an `EbpfCpu` with native code for every dialect and byte
order. It lifts a program with `EbpfLifter`, and the
[lowerers](../../crates/smir/src/lower/cross/ebpf/) compile a function together with the functions that
it calls. R0–R10 stay in host registers across loops and guest calls, and the
[state layout](../../crates/smir/src/abi/ebpf/) holds the frames, the meter and the exit record. The
[architecture page](ebpf/README.md#native-execution) describes its memory accesses, meter and exits.

## Self-modifying code and cache identity

Process address spaces (`user::mm`) also invalidate decoded instructions and
native regions when executable pages are written, unmapped, replaced, or lose
execute permission. CPU adapters apply the invalidation log before resuming.
A guest process fork discards inherited compiled regions and recompiles them
when hot. i386 compatibility code is lifted in 32-bit mode and compiled under
the same admission rules. These process contracts are covered by the
`rax-user-cpu` and `rax-user-linux` library tests and by `user_linux`. They are
separate from whole-machine invalidation tests.

Native code must be invalidated when guest code changes. The x86 software MMU records writes to executable pages and evicts affected compiled blocks. Cache keys differ by guest:

- The x86 and AArch64 process caches use the guest address and the CPU mode, and rely on page invalidation. In `rax-user`, AArch64 regions also compare their source bytes before their first use after each system call or time slice, because the mappings can have changed.
- A32 and Thumb regions are found by the address, the instruction set, the CPU configuration, and the physical page of the code. In user mode the guest address identifies the page. A write to a page with compiled code compares the regions of the page with memory and discards those that differ. After a change of the translation, a region looks up its physical pages again before it runs. In `rax-user`, the address space reports the code ranges that a store, a system call or `cacheflush` changed. An engine of the C API compares all compiled code with memory at the start of each run and after every 262,144 instructions at the latest, because the embedder can write guest memory between two runs.
- RISC-V regions of machines and processes use the virtual and the physical address of the entry. After `SFENCE.VMA`, a region checks the physical pages of its code before it runs again. After `FENCE.I`, a write to a page with compiled code or, in `rax-user`, a change of an executable mapping, it also compares its source bytes. The harts and threads of one RAX process share compiled code: a hart uses the region of another one after it compared the bytes with its own memory. A region whose vector instructions were compiled for the `vtype` at its entry is compiled again when it keeps being entered with another one.
- Single Hexagon packets are found by their address. Every visit compares the current instruction words with the cached ones, and a difference discards the old entry.
- Hexagon regions are found by the address of any of their packets and the host page of their code. They compare their instruction words after a write to one of them, after an `icinva` or `isync` packet, and once per call of `run`. While other CPUs use the memory, any write to one of their pages has this effect. Each address space of the guest keeps its own translations of code pages, so a switch between two processes discards no region.
- eBPF blocks are found by their address. The whole compiled program is compared with memory at each call of `run`, after a store to it and, on shared RAM, after helper calls and at intervals.

Devices and the host report stores to pages with compiled code as well. Device models write through [`DeviceMemory`](../../crates/memory/src/reservations/device.rs), and the VMM, the debugger and the C API through functions of the same crate. The new code runs after the synchronization that the guest architecture requires. The [tests](../../crates/vm/src/runtime/tests/device_code/mod.rs) replace functions during native execution on one and two CPUs, for x86 through the NVMe controller.

A region head that failed admission stays recorded until its bytes change. This avoids repeated compile attempts when data shares a page with code.

A frontier-less spin loop or region with no safe exit can be refused so native execution cannot indefinitely bypass VM polling and interruption.

## Runtime controls

| Variable | Effect |
|---|---|
| `RAX_NO_JIT=1` | Disable hot-region native promotion at runtime |
| `RAX_JIT_VERIFY=1` | Run compiled regions again in the interpreter and compare the results, for the guests listed below |
| `RAX_JIT_NO_CALL=1` | For x86 guests, make guest calls terminate candidate regions rather than using the call-out/resume path or, on AArch64 hosts, continuing in the region of the callee |
| `RAX_JIT_NO_CHAIN=1` | For x86 guests on x86-64 hosts, call the callee through the runtime instead of continuing in its region |
| `RAX_JIT_NO_MEM=1` | Exclude memory operations of AArch64 and x86 guests from native code |

`RAX_JIT_VERIFY` covers x86, AArch64, 32-bit Arm, Cortex-M, RISC-V and Hexagon guests and eBPF programs on both hosts. It does not cover the single native packets of Hexagon guests. It also does not cover AArch64, 32-bit Arm, Cortex-M, RISC-V and Hexagon guests, and x86 guests on AArch64 hosts while several processors, harts or threads share the memory. [Environment variables](../reference/environment-variables.md#rax_jit_verify) has the details of each control.

These are diagnostic controls, not stable API guarantees unless the project explicitly freezes them.

## Verification layers

The relevant test families include:

- architecture interpreter versus external oracle;
- architecture interpreter versus SMIR interpretation;
- optimized versus unoptimized SMIR behavior;
- architecture interpreter versus native lowerer result;
- vCPU hot promotion, cache, exit, and fallback behavior;
- cross-host x86-on-AArch64 state equality;
- RISC-V state-backed x86-64/AArch64 JIT equality;
- AVX10 round-trip and EVEX masking cases;
- runtime live verification with [`RAX_JIT_VERIFY`](#runtime-controls) for the guests that it covers.

No single layer proves the whole pipeline. The strongest bug report names the guest bytes, initial state, host, feature set, selected path, native/fallback counters, and the first state component that diverges.

## Known limitations

- Native coverage is partial and guest/host-specific.
- x86 on AArch64 calls the functions of the interpreter for most system instructions and for the other instructions that the [section above](#x86-guest-on-aarch64-host) names.
- RISC-V machines with several harts, x86 guests on AArch64 hosts with several running vCPUs or threads, and 32-bit Arm vCPUs and threads that share memory have no live verification.
- Hexagon vCPUs that run on the same memory at the same time have no live verification. The threads of one Monitor core take turns and have it.
- Block-to-block chaining is bounded. On x86-64 hosts, x86 guests chain regions until 16384 instructions have run, and at most 128 regions if native code cannot continue directly. AArch64, 32-bit Arm, RISC-V and Hexagon guests on both hosts, and x86 guests on AArch64 hosts, chain regions until their instruction budget ends.
- 32-bit Arm code outside the RAM of a board, such as the boot ROM, the NOR window and a TCM, runs in the interpreter, as do data accesses to a TCM. A board with a diagnostic of single instructions switched on interprets everything.
- A successful JIT test is evidence for its cases, not formal equivalence over all states.
