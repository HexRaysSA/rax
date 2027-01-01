[← Documentation home](../../../README.md)

# Qualcomm Hexagon architecture

The Hexagon software CPU runs bare-metal programs and HVM guests on the Comet board. It models scalar instructions, packet execution, control flow, memory, floating point, and HVX vector state, with several differential suites using `qemu-hexagon` as the external reference.

The [processor model](../../../crates/isa/hexagon/model/src/) owns decoding,
packet rules, floating-point helpers and system state. The [software CPU](../../../crates/isa/hexagon/src/cpu/)
and [SMIR lifter](../../../crates/smir/src/lift/hexagon/) consume the same model.
Run `cargo test --locked -p rax-model-hexagon` for the model tests alone.

## Public ISA selector

The current CLI/TOML selector accepts:

```text
v4, v5, v55, v60, v62, v65, v66, v67, v68, v69
```

Default: `v68`.

This is an important interface boundary. Broader prose in the old root README described “V73,” but the public selector currently stops at `v69`, and the checked-in architecture references prominently include V68/V69 material. Until the public enum, source reachability, generated manifest, and tests agree on a later revision, documentation must not present `--hexagon-isa v73` as valid.

## Launching a bare-metal ELF

```sh
cargo build --release --no-default-features --features all-guests,all-personalities

./target/release/rax \
    --arch hexagon \
    --backend emulator \
    --kernel program.elf \
    --hexagon-isa v68 \
    --hexagon-endian little
```

The ELF entry point and segment addresses should normally control loading. The optional overrides are:

```text
--hexagon-entry <ADDRESS>
--hexagon-load-addr <ADDRESS>
```

`--hexagon-entry` overrides the entry point of an ELF or raw image. `--hexagon-load-addr` applies only to raw images. For an ELF it is ignored without a message; relink the ELF to move it. Do not use these options as a default workaround for an incorrect ELF.

## Architectural state

The Hexagon state represented by the implementation and tests includes:

- scalar general registers;
- predicate registers;
- user/status state;
- program-counter and control-flow state;
- loop registers and loop execution state;
- vector registers V0–V31;
- vector predicates Q0–Q3;
- packet staging and commit state;
- memory and selected architectural helper state.

A differential harness can compare only what its serialization format exports. “Zero divergence” means no difference in that projection for the executed corpus, not proof over hidden state or every input.

## Booting Comet Linux

Select `--hexagon-board comet` or set `hexagon_board = "comet"` in TOML.
The selector implies a Hexagon guest. Defaults are the emulator backend,
V68, little-endian data, one processor and 128 MiB of RAM starting at zero.
Use a raw Comet boot image with a built-in initramfs. The
[Comet guest builder](../../../tools/generators/hexagon/comet/README.md) builds a
Linux 6.12 kernel and BusyBox shell for each public ISA. To run V68, use

```sh
python3 tools/generators/hexagon/comet/build.py --isa v68
cargo run --locked --release --no-default-features --features all-guests,all-personalities --bin rax -- \
    --hexagon-board comet --hexagon-isa v68 \
    --kernel target/hexagon-comet/v68/boot.bin
```

The board uses the Linux Comet timer and a polling 16550A at
`0xf000_0000` with byte-spaced registers and a 1.8432 MHz input clock.
Register this UART as `ttyS0` in the board setup and use
`mem=128M console=ttyS0,115200n8 rdinit=/init` with a shell in the initramfs.
Press Ctrl-A then `x` to leave the console. Ctrl-A then `s` writes a
full checkpoint to the path selected by `--snapshot-out`.

Linux v6.12's [Hexagon timer](https://github.com/torvalds/linux/blob/v6.12/arch/hexagon/kernel/time.c#L171)
supplies `cpu_all_mask`. The [clockevent core](https://github.com/torvalds/linux/blob/v6.12/kernel/time/clockevents.c#L456-L460)
warns and substitutes `cpu_possible_mask`. The single-processor guest
continues to boot with the corrected mask.

An empty command line preserves the guest's compiled default. For the
Linux v6.12 4 KiB page layout, `--cmdline` replaces that default with up to
511 bytes followed by a NUL in the blank buffer at image offset `0x1000`.
The loader checks the entire buffer, image extent and entry word before
copying bytes to RAM. See the [startup assembly](https://github.com/torvalds/linux/blob/v6.12/arch/hexagon/kernel/head.S#L216-L218)
and [command line selection](https://github.com/torvalds/linux/blob/v6.12/arch/hexagon/kernel/setup.c#L68-L73).
Use `CONFIG_INITRAMFS_SOURCE` for the root filesystem. Comet rejects a
separate `--initrd`.

Full checkpoints restore the board from the private CPU record before
creating the VM. An explicit conflicting board is rejected. Legacy
register-only files select the bare-metal board.

## HVM virtual memory

Rust callers can start a guest processor with `HexagonVcpu::new_hvm`. The
ordinary constructor and bare-metal CLI retain flat addressing. In SMIR,
initialize `HexagonRegState.hvm` with `Some(HexagonHvm::new(endian))` and
supply a memory backend that can read logical RAM descriptors without device
callbacks. `FlatMemory` implements this contract. The lifter takes canonical
little-endian instruction words. Guest scalar data and mapping descriptors
use the configured byte order. HVX transfers preserve byte order in memory.

The bootstrap identity map covers addresses below `0xff00_0000`. The
guest installs a map with the solo instruction `trap1(#11)` (`vmnewmap`).
R0 supplies the logical root address. R1 selects a linked translation list
(0) or a page table (1). The root must be word aligned. A malformed request
returns `-1` in R0 and retains the old root. Supported pages range from
4 KiB to 16 MiB in factors of four. Each access of a processor walks the
current descriptors. Native code of the other processors of the machine can
keep a translation until `trap1(#10)` (`vmclrmap`) or `trap1(#13)` (`vmcache`),
which return after all of them left the old one. The
[HVM specification](https://docs.qualcomm.com/doc/80-NB419-3/80-NB419-3_REV_A_Hexagon_Virtual_Machine_Specification___.pdf#page=32)
defines both formats in chapter 9 and the calls in Appendix A.

Translation checks fetch, read, write and user permissions before guest
effects. Cross-page vector transfers resolve each chunk separately. The
store log, MMIO exits and load-locked reservations use logical addresses,
so aliases refer to the same storage. A failed walk retains the packet PC.
Table 7-1 gives the access causes. An unusable descriptor raises machine
check `0x03` on use. A backend without descriptor reads exits as unsupported.

## HVM events

The direct CPU and SMIR share the event state and virtual instruction
semantics. A guest registers its word-aligned vector base with
`trap1(#2)` (`vmsetvec`). An unaligned request returns −1 and keeps the
previous base. Each vector is an instruction at the base plus four bytes
per index. Machine checks use index 1, general exceptions use 2,
`trap0(#imm)` uses 5, and interrupts use 7. These are the indices in HVM Table 5-3 and Linux
v6.12's linked `arch/hexagon/kernel/vm_vectors.S` table. Linux's
`hexagon_vm.h` also contains older vector numbers.

A precise exception rolls back the packet and saves its PC in GELR.
A software trap saves the following PC and the eight-bit immediate.
Event entry records the previous privilege and interrupt enable in GSR,
disables interrupts and switches to Guest mode. A transition from User
mode exchanges R29 and GOSP. The guest saves the single four-register
record with `vmgetregs` (#22) and reinstalls it with `vmsetregs` (#21)
before `vmrte` (#1). A nested event overwrites this record. The guest can
change or inspect interrupt enable with `vmsetie` (#3) and `vmgetie` (#4).
An event before vector registration terminates this virtual processor.
The initial fault remains visible to the monitor. Subsequent steps stop,
as they do after `vmstop` (#19).

### Supervisor register access

The [V69 register transfers](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=346)
and [SGP exchanges](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=312) use slot 3.
The four transfer encodings carry a seven-bit S register number. A single
SGP exchange selects S0 or S1. The pair exchange uses S1:0. Register pairs
start at an even index. Only single GPR results supply a new value.

The flat User and Comet Guest profiles have no monitor privilege.
After packet validation, a supervisor transfer raises precise exception
`0x1b` before any other slot can issue a memory request or claim a
destination. This includes reads whose result is unused. HVM delivers
the packet PC to the general exception handler. A malformed packet still
takes priority. Recognizing an encoded S index does not establish that
a particular processor implements that register.

Use `--hexagon-board monitor` or `HexagonVcpu::new_hardware` for a
single firmware thread. Add `--vcpus N` or use `HexagonCore::vcpu`
for [a shared Monitor core](monitor.md#thread-control). The raw and ELF loaders are the same as for
bare metal. For SMIR initialize `HexagonRegState.hardware` with
`Some(Box::new(HexagonHardware::new(isa)))` and leave `hvm` empty.
The hardware profile starts with SSR.EX set. EX overrides the saved
UM and GM bits. With EX clear, UM selects unprivileged execution and
GM distinguishes Guest from User. The CPU exposes the committed file
through `hardware()`. It reads both sides of an SGP exchange at packet
entry. A peer fault cancels both writes. A peer device request suspends
the transfer until the packet retires. The `RAXHS002` checkpoint retains
the register file, clock controls, admitted packet words, hardware locks
and 128 JTLB entries. Resume reconstructs the transfer from those words
and the original GPRs. The older `RAXHS001` format has an empty TLB and
cannot carry an acquired hardware lock.

The register map follows the pinned Qualcomm
[sim DSP](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/hex_regs.h)
where it extends the PRM diagram. This includes GEVB, VWCTRL, the
additional PMU registers and the separate high-numbered IPEND and IAD.
Unimplemented numbers read as zero and ignore writes. The BADVA view
selects BADVA0 or BADVA1 using SSR.BVS. REV has the simulator family
prefix `0x8d00` and the selected revision in packed decimal. Qualcomm's
sim machine reports `0x8d68` for all tested selectors, so only V68 has
an independent REV comparison. IMASK has 32 bits. Before V81 an
ordinary write to S10 changes bits 15–0 and preserves bits 31–16.
SETIMASK and IASSIGNW can change the high half. This distinction
agrees with [upstream system QEMU](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/op_helper.c#L1953-L2006)
and Qualcomm's pre-V81 [register test](https://github.com/qualcomm/qemu-hexagon-testing/blob/498c1e855439fcee8474f52cc4526e0fa2af48d9/hexagon-arch-tests/src/bin/test_sys_regs.rs#L49-L82).

The monitor register suite compares 249 observations with the Qualcomm
V68 system emulator. Its [pair exchange translator](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/gen_tcg_sys.h#L54-L60)
aborts before executing `crswap(Rxx,sgp1:0)`. The suite checks two
single exchanges on both engines, then substitutes a pair exchange and
a NOP on RAX and requires the same result. Separate packet tests check
both halves and rollback. The hardware profile also translates memory
and handles JTLB events as described below. The [thread controls](monitor.md#thread-control)
select hardware threads on the same core. The [data and L2 tag ports](monitor.md#indexed-data-and-l2-cache-operations)
support explicit maintenance. Automatic data fills and performance
monitoring remain separate.

### Monitor cache reset and physical reads

All Monitor threads use coherent RAM. Stores reach
RAM at packet retirement, so `dckill` and `l2kill` have no dirty lines to
discard. All three global invalidations serialize memory. `ickill` also
evicts translated packets after the native leaf returns. Each instruction
requires a solo packet and Monitor privilege, including on cache hits.

`Rd=memw_phys(Rs,Rt)` reads one word without virtual translation. The
address in bytes is `((Rt & 0x01ff_ffff) << 11) | (Rs & 0x7fc)` in 64-bit
arithmetic. The full 36-bit address reaches the memory interface. Unmapped
RAM stops the packet before updating Rd. The
[V69 PRM, p. 334](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf)
requires clearing bits 1 and 0. Qualcomm's pinned system emulator reads
unaligned bytes for offsets 1 through 3. The tests use the PRM for these
inputs and compare aligned loads against the system emulator.

The first 256 bytes at `CFGBASE << 16` (physical `0xde00_0000`) expose
the board geometry. Offsets `0x2c`, `0x40`, `0x44`, and `0x50` report
128 JTLB entries, the two L2 size fields of `0x400`, and 128-byte L2
lines. Offset `0x48` reports `(1 << N) - 1` for the configured thread count.
On V68 and V69, `0x68` reports DMA version 1. On V60 and later, `0x30`
reports coprocessor presence, `0x34` reports four [HVX contexts](monitor.md#hvx-contexts)
and `0x6c` reports log2 of the 128-byte vector length. The V66–V69 Monitor
board also returns `0xfc90` at `0x08` and `0xd81e` at `0x28`. Shift
each value left 16 bits for the [subsystem and fast interrupt ports](monitor.md#timer-and-interrupt-controller).
On the same boards `0x38`, `0x3c` and `0xb0` report the base, size and bank width
field of the [vector tightly coupled memory](monitor.md#vector-tightly-coupled-memory).
The bank width field is zero on V66 and V67. The remaining words in that window
read as zero, and so do these five on standalone or earlier hardware.
These are configuration reads for firmware startup.
See [indexed instruction cache operations](monitor.md#indexed-instruction-cache-operations)
for the Monitor array geometry. Configuration reads do not model timing.

### Monitor translation table and locks

The [TLB instructions](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=344)
occupy slot 3 alone. `tlbw` and `tlbr` transfer a complete 64-bit entry
through an even register pair. The index wraps modulo 128 on the Monitor
board. `tlbp` searches with a 20-bit virtual page number and 7-bit ASID,
returning `0x80000000` on a miss. `tlbinvasid` clears the valid bit of
matching non-global entries. Both operations preserve global mappings.

`tlboc` and `ctlbw` compare the aligned virtual ranges of the candidate
and each valid entry. Only the resident global bit bypasses the ASID
comparison. One overlap returns its index, multiple overlaps return
`0xffffffff`, and no overlap returns `0x80000000`. Only the last result
allows `ctlbw` to install the original entry, including its original
valid and global bits. The PRM leaves the overlap checks undefined
when the low six physical page descriptor bits are zero.

RAX uses [upstream page sizing](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/hw/hexagon/hexagon_tlb.c#L74-L96)
for probes, overlap checks and translation. The lowest set bit n in
PPD[9:0] selects a page of 2^(12 + 2n) bytes, from 4 KiB to 1 GiB.
An empty size field selects 4 KiB, as in the
[Qualcomm architecture test](https://github.com/qualcomm/qemu-hexagon-testing/blob/498c1e855439fcee8474f52cc4526e0fa2af48d9/hexagon-arch-tests/src/bin/test_tlb_mmu.rs#L884-L941).
PPD bit 10 contributes to physical address bit 21. The
[older simulator](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/hw/hexagon/hexagon_tlb.c#L110-L145)
can instead take that bit as a size marker and match every 32-bit
virtual address. The differential checks 15 descriptors on both models,
including both adjacent pages and the four divergent cases.

`tlblock` and `k0lock` set SYSCFG bits 11 and 12 respectively. A
repeated acquisition waits at the same PC and returns a halt exit with
no retirement. Writing SYSCFG directly preserves both bits. The owner's
`tlbunlock` or `k0unlock` releases the lock. RTE releases TLBLOCK only.
A release reserves the lock for the next waiter in cyclic HTID order,
starting after the releasing thread. A retry by an earlier scheduled
thread cannot steal the reservation. Ownership and the tie break follow
[upstream TLB arbitration](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/hex_mmu.c#L226-L301)
and the [V69 fairness requirement](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=318).
For a miss while another thread holds TLBLOCK, RAX retains the original
fault address, cause and packet PC until handoff. This choice needs a
hardware check when a peer also fills that translation before release.

### Hardware address translation and faults

When SYSCFG.MMUEN is set, the Monitor board translates every instruction
word and each ordinary data access with the packet-entry JTLB. SSR bits
14 through 8 select the ASID. The lowest matching index supplies the
mapping. Monitor bypasses permission checks. Guest requires X, R or W for
the requested access. User also requires U. The 36-bit physical address
uses PTE bit 61 for PA bit 35, PTE bits 23 through 0 shifted left 11 for
the rest of the page base, and the original virtual page offset. Masking
the base to the page size removes the descriptor's size bit. Physical
loads still bypass the JTLB.

A precise translation fault cancels the packet and saves its PC in ELR.
EVB entries 2, 4 and 6 handle permission faults, fetch misses and data
misses respectively. TLB misses acquire SYSCFG.TLBLOCK. A duplicate
match retires the packet first, then enters EVB entry 1 with cause
`0x44` and the resolved next PC. Data forwarding and LL/SC use complete
physical addresses, including when two virtual addresses alias. An
outstanding high-address reservation, buffered high-address write or
pending multiple-match event uses `RAXHS003`. Its prefix after the clock
and access fields holds the reservation's high nibble, a pending event
bit, the 16-bit little-endian write count and an upper nibble in one byte
per buffered write. Ordinary records retain their existing formats.

The system differential runs four alias and physical-bypass checks and
compares 143 values read by 13 V68 handlers, including the vector, SSR,
ELR, BADVA registers and destination. Three cases require separate
[PRM Table 8-15](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=128)
and [TLBLOCK](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=318)
tests. The pinned simulator checks U first when both U and the
operation-specific permission are clear, treats a page-aligned first
word as a second-page miss, and leaves the lock clear on a miss. RAX
uses the specified X/R/W priority, compares the faulting word's page
with the packet PC page and acquires the lock on a miss.

### Monitor exception entry and return

The Monitor and HVM profiles have separate event tables. Hardware
[direct Guest delivery](monitor.md) can route selected events to GEVB.
For Monitor delivery each entry is a 4-byte instruction at `EVB + 4 × index`. On entry the CPU
sets SSR.EX, writes SSR.CAUSE, saves ELR and clears any LL/SC reservation.
The previous UM and GM settings remain in SSR. The handler executes with
Monitor privilege.

| Event | Index | ELR |
| --- | ---: | --- |
| Multiple TLB matches | 1 | Next packet after commit |
| Precise exception | 2 | Faulting packet |
| Instruction or data TLB miss | 4 or 6 | Faulting packet |
| `trap0` or `trap1` | 8 or 9 | Following packet |
| Enabled floating-point exception | 11 | Last encoded word of the retired packet |
| Single-step debug | 12 | Resolved successor after commit |

The software trap immediate occupies all eight cause bits. For example,
`trap0(#191)` enters vector 8 even though an FP exception also uses cause
`0xbf`. The Monitor profile leaves semihosting to firmware. The flat
profile retains its shutdown exit. A second exception with EX already
set enters vector 2 with cause 3. DIAG holds the second cause, following
[Qualcomm's event logic](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/hexswi.c).
A precise second fault cancels the packet. Misaligned fetches retain
the exact faulting PC in ELR. Software writes clear ELR bits 1–0.

[Return from exception](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=337)
uses slot 2 and the ELR and SSR values at packet entry. It clears EX and
TLBLOCK at retirement. K0LOCK is unchanged. Co-issued stores and loads
must finish before the return becomes visible. A checkpoint validates
the saved target against the original ELR, including pending device I/O.
The PRM leaves an exception in a companion slot undefined. RAX applies
normal packet rollback in that case.

The V68 simulator agrees on 66 trap and fault observations and 66
observations after six different return packets. Two differences affect
firmware. Its [RTE translation](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/gen_tcg_sys.h#L109-L123)
also returns in User and Guest mode. RAX raises the specified `0x1b`.
The [Qualcomm test startup code](https://github.com/qualcomm/qemu-hexagon-testing/blob/498c1e855439fcee8474f52cc4526e0fa2af48d9/hexagon-arch-tests/asm/crt0.S#L723)
executes another `tlblock` inside the TLB miss handler. Since the miss
already acquired it, the same thread waits indefinitely for its own release.

### Monitor software interrupts

The Monitor implements `swi`, `cswi`, `siad`, `ciad`,
`iassignr`, `iassignw`, `getimask` and `setimask`. They occupy slot 3
and accept only ALU32 and non-floating-point XTYPE companions. Each
uses the packet-entry register values. IPEND holds pending lines, IAD
holds automatic disables and IMASK holds this thread's mask. The S20
alias presents the low 16 pending bits below the low 16 IAD bits.
Ordinary S-register writes cannot change IPEND or IAD.

At a packet boundary, SYSCFG.GIE and SSR.IE must both be set and SSR.EX
clear. Among pending lines with both masks clear, the lowest line number
wins. Acceptance clears its pending bit and sets the corresponding IAD
bit. For Monitor delivery ELR receives the interrupted PC, SSR.EX is set, SSR.CAUSE receives
`0xc0 + line`, and execution transfers to EVB entry `16 + line`. A
suspended MMIO request must finish before the next interrupt. Checkpoints
retain pending and disabled lines, including a request whose mask is
being changed in the suspended packet.

The system differential compares 67 register values and 66 fields
from six interrupt entries, including line 31. The
[Qualcomm simulator](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/op_helper.c#L1707-L1748)
selects four interrupt-number bits for `iassignw` and exposes only the
low half through its [thread mask helpers](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/op_helper.c#L1828-L1867).
RAX follows [V69 pp. 317, 320–322 and 338](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=317)
for all 32 lines. The upstream differential checks 131 more register
values across S10, GETIMASK, SETIMASK and both assignment instructions.
The tests also pin the three observations that distinguish upstream from
the older Qualcomm simulator. Selectors outside the implemented thread set
read as zero and ignore writes. See [thread priority](monitor.md#thread-priority)
for the cross-thread and scheduling tests.
[Direct interrupt delivery](monitor.md#interrupt-delivery) also accepts
software requests on lines 3–5. The [Monitor L2VIC](monitor.md#timer-and-interrupt-controller)
also supplies lines 2–5 on V66–V69.

### Guest event registers

[HVM Table 5-1](https://docs.qualcomm.com/doc/80-NB419-3/80-NB419-3_REV_A_Hexagon_Virtual_Machine_Specification___.pdf#page=21)
names G0 through G3 as GELR, GSR, GOSP and GBADVA. The original interface
uses virtual instructions. The V4+ path in
[Linux v6.12 event entry](https://github.com/torvalds/linux/blob/v6.12/arch/hexagon/kernel/vm_entry.S#L225-L251)
uses direct G4 transfers to read the same record. Its return sequence
writes G1:0 and G3:2 before `vmrte`. RAX supports the four single and
double register transfer forms in the HVM profile. Each occupies slot 3.
Only a scalar G-to-R move supplies a new-value GPR. Packet faults cancel
writes. Device suspension retains the packet-entry GPR values.

The Comet ABI reports `0x1b` for User access to G registers, following
its virtual privilege exception table. It assigns only G0 through G3
and reports `0x15` on other indices. The flat User CPU and the hardware
User mode follow [PRM Table 8-15](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=128)
and raise `0x1a` before issuing any companion slot.

Monitor and hardware Guest modes share the [G register file](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=309).
The four event words G0–G3 preserve all 32 bits. G16 and G17 expose the
input and output ISDB mailboxes S40 and S41. A guest can write the
output mailbox. G24–G25 read PCYCLE when SSR.CE is set. G26–G29 read
PMUCNT0–3 when SSR.PE is set. The counter aliases ignore writes and
return zero when disabled. Reserved registers read as zero and ignore
writes. The mailbox assignments are documented for V62 through V69.
Earlier selectors use the same board mapping.

The V68 system differential compares 91 observations. The vendor
[register map](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/hex_regs.h#L91-L116)
maps G16–G19 to additional performance counters. The differential uses
the reset values of G16 and G17. A separate PRM test checks the mailbox
aliases. The simulator also [combines the old PCYCLE high word with a
write to the low word](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/cpu_helper.c#L363-L369).
The differential seeds PCYCLE once. A register test then verifies that
subsequent low writes preserve the entire high word on RAX.

The packet lowerer admits the G4 moves on both hosts after the vCPU
has checked the execution profile. It loads the current G values at
issue and stores staged outputs in the slot 3 frame cells. Their
indices and direction must match the admitted instruction. The generic
JIT gate continues to exclude individual G4 operations.

`RAXHS004` records a nonzero hardware G file or an outstanding G4
packet. The byte after the clock and access fields is 1 if an HS003
physical extension follows, otherwise 0. Four little-endian 32-bit
guest words follow the S banks and JTLB. The saved packet-entry GPRs
supply any pending write. HS001–HS003 restore G0–G3 as zero.

`RAXHS005` preserves the [instruction cache array](monitor.md#indexed-instruction-cache-operations)
after the G file. `RAXHS006` also stores [demand-fill origins](monitor.md#instruction-fetch).
An empty array normally keeps the previous version. A waiting or stopped
thread uses [`RAXHS007`](monitor.md#thread-control), including when its
array is empty. Nonempty data or unified tags select
[`RAXHS008`](monitor.md#indexed-data-and-l2-cache-operations).
`RAXHS009` retains a pending global cache operation. Multiple Monitor
threads use [`RAXHS010`](monitor.md#thread-control), including for a
stopped worker or suspended packet. `RAXHS011` adds the shared V and Q
files when the core has live vector state. Pre-HS011 formats seed the selected
context from the saved CPU registers and leave the other files zero.
`RAXHS012` adds [Monitor peripherals](monitor.md#timer-and-interrupt-controller)
on V66–V69, even for one thread. It preserves live and packet-entry
device state during a suspended write. The writer uses the highest of these
formats that applies, so a V66–V69 Monitor board always writes `RAXHS012`.

### Comet interrupts

A virtual machine has 32 first-level lines. On reset each line
is globally enabled and locally masked, matching the first unmask and
end-of-interrupt operations in Linux v6.12 `arch/hexagon/kernel/irq_cpu.c`.
The virtual processor starts with IE clear. `vmintop` (#5) controls masks,
affinity, posting, clearing, status, peek and claim.
The lowest numbered unmasked pending line wins. Claiming a line clears
pending and disables that line globally until the guest re-enables it.

Rust callers can put several virtual processors into one machine with
`HexagonVcpu::attach_hvm_cluster`. The CLI admits one processor for Comet.
The processors of a cluster share the pending bits and global enables, and
each of them has its own local enables. Exactly one processor takes a posted
line. An affinity request moves the local enable to the target and clears it
in the other processors. It fails for a processor that does not exist. Each
processor has its own timer, which posts line 3 to the shared controller.

Use `HexagonVcpu::post_hvm_interrupt` or `HexagonHvm::post_interrupt` to
latch an edge independently of the delivery masks. Delivery waits for a
packet boundary, including the completion of outstanding device accesses.
The generic `VCpu::inject_interrupt` path accepts only eligible requests.

`vmwait` (#16) retires once and idles at the following PC until an eligible
line wakes the processor. Both wake paths put its number in R0. With IE
clear the interrupt remains pending. With IE set the processor enters
vector 7 with the following PC in GELR. See [HVM sections 5 and 6](https://docs.qualcomm.com/doc/80-NB419-3/80-NB419-3_REV_A_Hexagon_Virtual_Machine_Specification___.pdf#page=24).

### Comet processor and cache services

A processor reports HVM version `0x0000_0700` and its VP identifier, which is
0 without a cluster. `vmyield` returns with its input registers intact and
gives up the time slice of the host thread. `vmstart` gives an offline
processor of the cluster its first PC, its stack pointer and the map of the
caller, and returns its identifier. Without an offline processor it returns
−1. `vmstop` makes the caller available to the next `vmstart`. Without a
cluster it terminates the machine. These choices follow
[HVM sections 10.3 and 10.4](https://docs.qualcomm.com/doc/80-NB419-3/80-NB419-3_REV_A_Hexagon_Virtual_Machine_Specification___.pdf#page=40).

The direct CPU and SMIR interpreter have coherent data and instruction
memory. A solo `vmcache` ends the current block. Operations 0 through 2
cover the entire cache and ignore the range arguments. Operations 3
through 5 walk the virtual byte range in R1 and R2, checking store
permission on every translation without reading or writing target data.
The first denied byte raises a precise store protection exception.
The empty range touches no page. Reserved operations have no cache
effect and return −1. In a cluster, the other processors also leave native
code with old translations before the operation returns. See [HVM A.2.1](https://docs.qualcomm.com/doc/80-NB419-3/80-NB419-3_REV_A_Hexagon_Virtual_Machine_Specification___.pdf#page=47)
and [Qualcomm minivm cache status handling](https://github.com/qualcomm/hexagonMVM/blob/e48ac0505d2d6f086d58c7b2d2050198d003ba1a/src/cache.rs#L178).
The latter targets version `0x800` and performs whole-cache operations
even for address ranges. Its tests also expect a VM index in the VP ID.
Those expectations differ from the Comet profile above.

### Comet time and timer interrupts

The UP model uses the [Linux v6.12 Comet frequencies](https://github.com/torvalds/linux/blob/v6.12/arch/hexagon/kernel/setup.c#L47-L49).
Each retired packet advances one 100 MHz thread cycle, or six 600 MHz
processor cycles. This is a deterministic scheduling policy under
[HVM section 10.2](https://docs.qualcomm.com/doc/80-NB419-3/80-NB419-3_REV_A_Hexagon_Virtual_Machine_Specification___.pdf#page=39).
It makes no prediction of physical instruction latency. In Guest mode
`vmgettime` reads the packet-entry timestamp into R1:0. `vmsettime`
rebases the timestamp before retirement. Both use arithmetic modulo
2^64. Neither changes the sleep clock.

The [Linux clockevent driver](https://github.com/torvalds/linux/blob/v6.12/arch/hexagon/kernel/time.c)
uses IRQ 3 and the logical page at `0xab00_0000`. The timer accepts
aligned little-endian 32-bit scalar transfers. All registers reset to
zero. Access to other offsets, instruction fetches, vector transfers and
locked accesses fault. Bare CPUs have no timer aperture.

| Byte offset | Register | Behavior |
|---|---|---|
| 0 | Match | Stores the 32-bit comparison value |
| 4 | Count | Read-only counter, wraps modulo 2^32 |
| 8 | Enable | Bit 0 counts, bit 1 clears on match, other bits read zero |
| 12 | Clear | Writing bit 0 clears the counter once, reads return zero |

The 32 kHz source runs continuously. One tick takes 18,750 processor
cycles, or 3,125 retired packets. A match on increment latches a pending
edge. A zero match from zero requires a full counter revolution. A
waiting VP with no eligible pending line advances to the next enabled,
unmasked timer deadline when polled. This retires no extra packet.
MMIO completion and checkpoint restore preserve the original clock phase.

HVM checkpoints use `RAXHM005` to append the timestamp and timer state.
Earlier images start with both clocks reset. `RAXHM004` added a pending
guest-register write alongside the `RAXHM003` mapping profile, event
record, interrupt masks, pending lines, wait state and packet continuation.
Earlier images start with no pending G4 write.
An older `RAXHM002` image retains its event state and takes the controller
reset defaults. `RAXHM001` also starts with no vector table and IE clear.
Flat snapshots use `RAXHX006`. When a guest has reprogrammed floating-point
traps and the effective mask still differs from USR, `RAXHX007` (flat) or
`RAXHM006` (HVM) also saves the effective mask. A suspended DIAG packet
uses `RAXHX008` or `RAXHM007` to retain its instruction and FP mask. An
explicit User packet-count grant or a pending PKTCOUNT write selects
`RAXHX009` or `RAXHM008` and preserves those fields as well. A clock
permission override or a Qtimer phase correction selects `RAXHX010`
or `RAXHM009`. See
[Hexagon checkpoints](../../development/hexagon-checkpoints/README.md).
Restoring a different profile or omitting the HVM envelope fails before any
state is published.

## Packet semantics

The [direct instruction handlers](../../../crates/isa/hexagon/src/execute/semantics/)
read packet inputs and buffer writes. The [HVX dispatcher](../../../crates/isa/hexagon/src/execute/semantics/hvx/mod.rs)
selects the vector operation. The vCPU commits the packet.

Hexagon is packetized. Instructions grouped into a packet conceptually observe the packet’s old architectural state and commit their effects at packet completion. Correct implementation therefore requires more than executing encodings one after another.

The packet model includes work for:

- parallel reads and packet-end commit;
- scalar `.new` forwarding;
- HVX/vector `.new` forwarding;
- duplex encodings;
- packet predicates;
- multiple stores and their ordering/commit rules;
- hardware loops using loop start/count state;
- circular and bit-reversed addressing;
- control-flow effects at packet boundaries;
- exception/fault behavior without leaking partial architectural commits.

PC-relative branch, call, and loop targets use the packet-start address in both direct execution and SMIR, including ordinary and constant-extended encodings. Target arithmetic wraps in the 32-bit address space. Decoded instruction execution lives in `crates/isa/hexagon/src/execute/mod.rs`.

An enabled write claims each destination GPR, including both halves of a pair, an address update, or the link register of a taken call. Two slots writing the same GPR cause precise exception `0x1d` even if they compute the same bits (V68 §§3.3.5 and 6.1.5). The packet retires no instructions and publishes no stores or register changes. The CPU and SMIR check unconditional and packet-entry predicate claims before data accesses. Forwarded predicates and competing jumps determine the remaining claims during execution. Canceled writes claim nothing.

Ordinary compares and predicate-to-predicate transfers that write the
same predicate byte combine their results with bitwise AND. A normal
read observes the entry value. A `.new` read, including the branch of
a compound compare-jump, observes the final aggregate even if a compare
appears later in memory. An instruction can supply its own predicate
only when it actually includes that comparison.

[V69 §§6.1.3–4](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=100)
distinguish forwarding from auto-AND. For example, `P0=R5` and
`P0=sfcmp.eq(R3,R4)` can each supply `P0.new` but must be the only
writer of P0. A packed write to P3:0 or C5:4 reserves all four bytes
and supplies no forwarded predicate. A late result, such as a carry,
store-conditional result, or software-pipeline setup, cannot forward
or share its predicate. An endloop marker also forbids auto-AND on P3.
LLVM 22 accepts some of these prohibited combinations, including
`{ P0=R5; P0=cmp.eq(R1,R7) }`. RAX rejects them and missing producers
before data accesses, including during validation of suspended packets.

The scalar lifting audit builds packets with the required sources and
prefixes. Among the full-width V69 forms, 158 require a separate
predicate producer and 122 require a forwarded GPR. Of the 24 that
need both, six also require an extender. This inventory measures
recognition and lifting. The differential tests separately exercise
the 88 early predicate assignments in both word orders and compare
the CPU and optimized and unoptimized SMIR with QEMU.

The `hexagon_bare_metal` target contains fixed-encoding packet-PC and wraparound contracts. The `hexagon_smir_lift` consistency target runs on hosts with `llvm-mc`; it compares local CPU and lifted execution and does not establish an independent hardware-oracle result. The QEMU differential targets retain their Linux requirement.

Tests must cover packet combinations, not only isolated instructions, because forwarding and commit behavior are relational properties.

## Scalar execution

The scalar implementation spans ordinary integer arithmetic, logic, compare/predicate operations, shifts, bit manipulation, multiply/accumulate, control flow, loads/stores, addressing modes, loop control, and floating-point/helper families represented by the source and generated corpus.

Specialized operations documented by the former README include CABAC bin decode and reciprocal/square-root seed behavior. Such operations require table and corner-case validation; a mnemonic being decoded is not enough.

### Decoding generated operations

The public Rust decoder uses `DecodedInsn::Generated(DecodedOp)` for scalar
and HVX instructions handled directly by opcode. The descriptor retains
the original word, encoding class, opcode and operand bit positions.
`DecodedOp::field` reads the encoded value and its bit width. Packet
dependencies, the CPU and the SMIR lifter use the same admitted descriptor.
Consumers matching every `DecodedInsn` variant must account for
`Generated`. `Unknown` covers unrecognized or rejected words.

In the static oracle, `decoded_ops[].op` for a generated operation uses its
opcode name. The `fields` array describes the operands. These operations
fall through to the end of the packet, including when SMIR is disabled.
An arithmetic companion therefore adds no control edge to a jump or
hardware loop. Rejected words have no opcode and retain unknown flow.
The `complete` flag describes packet framing. Check the warnings and
lift result separately for legality.

### Constant extenders

The generated operand table identifies 419 ordinary and two duplex
operands that can use an extender. Of these, 96 absolute addressing
forms require one, even when a predicate cancels the instruction. The
14 GP-relative forms use an absolute address when extended. The extender
must immediately precede the consumer in the same packet. In a duplex
it can reach only the high subinstruction, `SA1_addi` or `SA1_seti`.
A second immediate in the same instruction retains its own width.

[V69 §10.9](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=148)
assigns bits 31:6 to the prefix and bits 5:0 to the operand. Assemblers
should clear any overlapping upper bits in the base word. Linked code
can retain them, as in the Linux 6.12 packet `0x0c004083 0x3c5de0ec`.
RAX uses the upper bits from the prefix and reports
`overlapping_constant_extender_bits` in static analysis. Both this packet
and the canonical `0x0c004083 0x3c5dc0ac` store `0xc00020ec` at `r29 + 4`.

The scalar differential tests compare all 48 extended arithmetic forms
handled through opcode dispatch. For `add(pc, ##imm)`, RAX and QEMU run
the packet at the same linked address, including the prefix.

### Memory arithmetic and bit operations

For the 24 byte, halfword and word MEMOP forms, the base register and
offset select one address for both the read and the write. An ordinary
unsigned 6-bit displacement scales by 1, 2 or 4 bytes respectively. An
extender supplies bits 31:6 of a byte displacement. The base addition
wraps modulo 2³². For example, an encoded field of `0x10` in a word
operation means 64 bytes when unextended. With an extender of
`0x03ff_ffff` it means `0xffff_ffd0`, or −48 bytes. The 5-bit data or
bit-position operand remains independent.

The immediate subtract pseudocode in [V69 §11.6](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=264)
also shows a sign choice on the address. RAX always adds the displacement
and subtracts the data operand, consistent with the instruction syntax,
[§5.8.6](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=82)
and the QEMU memory comparison.

### Scalar revision checks

The [scalar inventory](../../../tools/generators/hexagon/scalar_versions.txt) records
the earliest public profile for each normal word and duplex subinstruction.
It combines the V4 and V5 distinctions retained by
[LLVM 7.1.0](https://github.com/llvm/llvm-project/blob/llvmorg-7.1.0/llvm/lib/Target/Hexagon/HexagonDepInstrInfo.td)
with the later instruction predicates in
[LLVM 22.1.8](https://github.com/llvm/llvm-project/blob/llvmorg-22.1.8/llvm/lib/Target/Hexagon/HexagonDepInstrInfo.td).
RAX includes compound and CABAC instructions and the audio operations
available from V67. The public CPU selectors have no individual switches
for these extensions.

Preflight rejects an unavailable instruction before the packet performs
any data access. The decoder, SMIR lifter and static oracle use the same
revision check. For instance, V4 excludes floating-point instructions and
V5 excludes `vacsh`, in accordance with
[V5x §1.5](https://docs.qualcomm.com/doc/80-N2040-8/80-N2040-8_REV_H_Hexagon_V5X_Programmers_Reference_Manual.pdf#page=27).
The imported V73 `jumprh` and `callrh` encodings are unavailable on every
public selector. The separate `hintjr` instruction occupies JR slot 2 and
provides a prediction for a later indirect jump. It leaves the packet's
successor and link register unchanged.

Before V60, a conditional jump using an old predicate ignores bit 12.
The decoder preserves the original word and reports the plain jump opcode.
See the [V5x register jump encoding](https://docs.qualcomm.com/doc/80-N2040-8/80-N2040-8_REV_H_Hexagon_V5X_Programmers_Reference_Manual.pdf#page=239)
and [immediate jump encoding](https://docs.qualcomm.com/doc/80-N2040-8/80-N2040-8_REV_H_Hexagon_V5X_Programmers_Reference_Manual.pdf#page=248).
The `.new` forms carry their own prediction hints on all public profiles.

To check both inventories, supply the two pinned `HexagonDepInstrInfo.td`
files in release order. The generator verifies their SHA-256 digests.

```sh
python3 tools/generators/hexagon/gen_iset.py \
    --verify-scalar-tablegen /path/to/llvm7/HexagonDepInstrInfo.td /path/to/llvm22/HexagonDepInstrInfo.td \
    --verify-hvx-tablegen /path/to/llvm22/HexagonDepInstrInfo.td \
    --out target/checked-hexagon-opcodes.rs
cmp crates/isa/hexagon/model/src/generated/opcodes.rs target/checked-hexagon-opcodes.rs
```

### Packet issue slots

RAX checks issue slots in binary order before any data access. Each
instruction uses the highest permitted slot below the previous one.
An extender occupies a word without using a slot. A duplex requires
slots 1 and 0, in that order. A lone load or store goes in slot 0.
A load in slot 1 can supply a new-value compare-jump in slot 0.
See [V69 §§3.3.4–3.3.6](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=50).
RAX rejects impossible placements. The manual leaves behavior on
illegal scalar groups undefined.

From [V65 onward](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=79),
a scalar store in slot 1 can forward overlapping bytes to a load in
slot 0. The assembler preserves this order with `:mem_noshuf`. On earlier
profiles RAX rejects that pairing before evaluating predicates. A load in
slot 1 still reads the old bytes before a slot 0 store on all profiles.

A scalar store in slot 1 cannot accompany a new-value store, new-value
compare-jump, MEMOP, `dcfetch` or `dealloc_return` in slot 0. This
restriction also applies when a predicate would cancel either operation.
An ordinary store using a forwarded predicate still belongs to the ST
class, and `deallocframe` remains eligible for `:mem_noshuf`. The issue
generator checks all 159 scalar encodings with this restriction against
`isRestrictNoSlot1Store` in both pinned LLVM releases.

[Device accesses](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=89)
retain their side effects. For a device write followed by a device read,
the CPU validates both slots before emitting the write. It then requests
input from the device, even when the addresses match. A checkpoint after
the write retains the pending input. The packet retires once the read
completes.

The 81 direct jump and compare-jump forms that gain slots 0 and 1
in V62 retain their older slot 2 or 3 restriction on V4 through V60.
A scalar counter read uses slot 3 and can coexist with a predicate
logical operation in slot 2. A second transfer requiring slot 3 fails.

One discrepancy concerns duplex word `0x9f40_2034`. LLVM 22 assembles
it and QEMU 11.0.3 executes both the return and the store on V66–V69.
The [duplex constraints](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=143)
retain the individual slot restrictions. RAX applies the
[`dealloc_return` slot 0 restriction](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=252)
and rejects that slot 1 return. The LLVM scheduling definition for
`SL2_return` also specifies slot 0.

### HVX write dependencies

RAX checks enabled V destinations before issuing a packet. Two writes to
the same register conflict even when their data match. Reversed pairs
claim both members, and the two independent outputs of `vdeal` and
`vshuff` must be distinct. Conditional moves read the low bit of the
packet-entry scalar predicate. Complementary guards may share a destination.
A temporary supplies data without claiming a register.

RAX uses cause `0x1d` for conflicting V writes. This is an inference from
the general destination rule in [V69 §3.3.5 and Table 8-15](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf).
The text explicitly guarantees the exception for general registers.
Duplicate Q writes are rejected as undefined, including carry outputs.
The scalar predicate auto-AND rule does not apply to Q.

A temporary VMEM load cannot supply either half of an accumulator.
[V69 HVX §4.2](https://docs.qualcomm.com/doc/80-N2040-49/80-N2040-49_REV_AA_Qualcomm_Hexagon_V69_HVX_ProgrammerS_Reference_Manual.pdf#page=24)
defines this restriction. RAX applies it to earlier HVX revisions too,
consistent with the revision-independent LLVM packet check. RAX checks
both members of pairs and both forms of conditional accumulation on
[p.81](https://docs.qualcomm.com/doc/80-N2040-49/80-N2040-49_REV_AA_Qualcomm_Hexagon_V69_HVX_ProgrammerS_Reference_Manual.pdf#page=81).
LLVM 22.1.8 accepts some violations, including a temporary load into V5
alongside a multiply accumulating into V5:4. The [3×3 multiply](https://docs.qualcomm.com/doc/80-N2040-49/80-N2040-49_REV_AA_Qualcomm_Hexagon_V69_HVX_ProgrammerS_Reference_Manual.pdf#page=115)
also excludes temporary register assignments as accumulator sources.

### HVX packet resources

After core placement, each vector operation must fit the load, store,
shift, permute and two multiply units. RAX keeps all feasible combinations
of occupied compute units. Two flexible ALUs can therefore leave shift
and permute available for subsequent words. A double ALU can take either
pair. A histogram needs all four compute units and one temporary input.
An unaligned load or store uses both memory slots and the permute unit,
so even a scalar ALU in slot 1 conflicts. A `vextract` must issue alone.
See [V69 HVX Tables 4-1 and 4-2](https://docs.qualcomm.com/doc/80-N2040-49/80-N2040-49_REV_AA_Qualcomm_Hexagon_V69_HVX_ProgrammerS_Reference_Manual.pdf#page=23).

[V69 HVX p.259](https://docs.qualcomm.com/doc/80-N2040-49/80-N2040-49_REV_AA_Qualcomm_Hexagon_V69_HVX_ProgrammerS_Reference_Manual.pdf#page=259) restricts the four
vector-controlled narrowing shifts. A packet with one of these shifts
can contain a unary HVX ALU operation. It cannot contain a permute or
a multi-input HVX ALU operation, even when separate compute units are
available. RAX counts V and Q input operands, including an accumulator.
A scalar guard does not change the input count. LLVM 22.1.8 accepts
some prohibited combinations, including a shift with a vector add.
Its scheduling flag `isHVXALU2SRC` also covers unary `vabs` and `vnot`.
The generator uses the instruction class and input list for this check.

The [V69 changes](https://docs.qualcomm.com/doc/80-N2040-49/80-N2040-49_REV_AA_Qualcomm_Hexagon_V69_HVX_ProgrammerS_Reference_Manual.pdf#page=12) include additional 16 × 16 multiply
capacity. The generic halfword multiply row of Table 4-1 still says both
multiply units. RAX uses LLVM 22.1.8's per-opcode schedules for the
eleven forms that gain single-unit placement on V69. LLVM accepts two
`vmpy(...):<<1:sat` instructions in one packet on V69 and rejects the
same pair on V68. Two pack instructions, `V6_vsathub` and `V6_vsatwh`,
move from shift-only to any compute unit at V62.

Memory pairings follow [V62 Table 4-3](https://docs.qualcomm.com/doc/80-N2040-37/80-N2040-37_REV_B_Hexagon_V62_HVX_ProgrammerS_Reference_Manual.pdf#page=22),
[V65 Table 4-5](https://docs.qualcomm.com/doc/80-N2040-41/80-N2040-41_REV_B_Qualcomm_Hexagon_V65_HVX_Programmers_Reference_Manual.pdf#page=26),
[V66 Table 4-5](https://docs.qualcomm.com/bundle/publicresource/80-N2040-44.pdf#page=28),
[V68 Table 5-5](https://docs.qualcomm.com/doc/80-N2040-47/80-N2040-47_REV_E_Qualcomm_Hexagon_V68_HVX_ProgrammerS_Reference_Manual.pdf#page=27) and
[V69 Table 4-5](https://docs.qualcomm.com/doc/80-N2040-49/80-N2040-49_REV_AA_Qualcomm_Hexagon_V69_HVX_ProgrammerS_Reference_Manual.pdf#page=26).
A scalar load in slot 1 can accompany a vector load in slot 0. The
opposite order first appears in the V68 table. RAX assumes V67 follows
V66 for this pairing pending an independent V67 reference. A gather
paired with a store must supply that store's `.new` value. An unpaired
gather is dropped as specified in the individual instruction description.

Invalid memory combinations cause an invalid-packet exception. For
other oversubscribed combinations the manual leaves execution undefined.
RAX rejects them before any data access. The HVM cause is `0x15`.

To reproduce both issue tables, point the generator at each release's
`llvm/lib/Target/Hexagon` directory. It verifies the pinned instruction
and scheduling file digests, including the V4 definitions from LLVM 7.1.0.

```sh
python3 tools/generators/hexagon/gen_issue.py --llvm7 /path/to/llvm7/Hexagon \
    --llvm22 /path/to/llvm22/Hexagon --out target/checked-hexagon-issue.rs
cmp crates/isa/hexagon/model/src/generated/issue.rs target/checked-hexagon-issue.rs
```

### User control pairs

The direct CPU and SMIR support single and aligned pair transfers of
the loop, predicate, modifier, status, PC, pointer and circular-start
registers. C10 (UGP) preserves all 32 bits. C11 (GP) keeps bits 31:6.
The [V68 register table](https://docs.qualcomm.com/doc/80-N2040-46/80-N2040-46_REV_B_Hexagon_V68_Programmers_Reference_Manual.pdf#page=43)
lists bits 31:7. The [addressing definition](https://docs.qualcomm.com/doc/80-N2040-46/80-N2040-46_REV_B_Hexagon_V68_Programmers_Reference_Manual.pdf#page=86)
specifies 26 data bits and 64-byte alignment. That definition agrees with
[V69 Table 2-8](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=42)
and QEMU 11 readback across V66 through V69.

C9:8 reads the packet PC and USR. A raw write ignores the read-only PC
half. The low word of C5:4 packs P0 through P3 from least to most
significant byte. The reserved high word is opaque storage shared with
scalar C5 transfers, matching [LLVM's register aliases](https://github.com/llvm/llvm-project/blob/llvmorg-22.1.8/llvm/lib/Target/Hexagon/HexagonRegisterInfo.td#L150-L176)
and QEMU 11. No architectural meaning is assigned to those bits. The oracle
accepts the names `ugp`, `c10`, `gp`, `c11` and `c5` for inspecting this state.

RAX rejects transfers to or from C20 through C29, nonzero bits 13:5
and odd pair bases before issuing the packet. The register inventory
follows [V69 Table 2-2](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=35).
The diagram on page 202 omits several registers described in chapter 2.
[QEMU's internal counters](https://github.com/qemu/qemu/blob/v11.0.3/target/hexagon/hex_regs.h#L77-L81)
occupy reserved C20 through C22 and have no guest-visible RAX equivalent.

Guest reads of USR return zero for reserved bits. Writes preserve PFA
(bit 31), which reports hardware prefetch activity. The writable mask is
`0x3ec1_ff3f` on V60 through V69 and `0x3ecd_e33f` on V5 and V55.
The latter have HFIL2 in bits 19:18 and lack the packet count enables.
RAX uses `0x000d_e301` on V4, assuming the V5x prefetch fields and
omitting the floating-point fields introduced in V5. The V4 prefetch
allocation still needs independent confirmation. See
[V5x §1.5 and Table 2-6](https://docs.qualcomm.com/doc/80-N2040-8/80-N2040-8_REV_H_Hexagon_V5X_Programmers_Reference_Manual.pdf#page=39)
and [V69 Table 2-3](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=38).
[QEMU 11.0.3](https://github.com/qemu/qemu/blob/v11.0.3/target/hexagon/genptr.c#L48-L56)
allows V68 writes to reserved bits 19:17. The transfer tests compare all
other bits with QEMU and check the full register against the manual.

A write to USR, including a C9:8 pair transfer, cannot issue with a
floating-point instruction or an instruction that can set OVF or write
LPCFG. The packet check applies even when the arithmetic would fit.
Multiple saturating instructions can set OVF in one packet.
USR readback, sticky flags and rounding mode
change on packet retirement. The exception enables in bits 29 through 25
take effect only when a subsequent `isync` retires. Repeated writes before
`isync` leave the old mask in force. A packet containing an FP operation
tests all five sticky flags against that effective mask after commit
([V69 §§2.2.3 and 4.3.4](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=37)).
The SMIR interpreter publishes the instruction fence through the memory
backend and carries the effective mask across blocks.

### Processor cycle count and Qtimer

The processor cycle count (UPCYCLE, C15:14) starts at V55. LLVM 7 accepts
the register spellings on V4 and V5, but the
[V5x register description](https://docs.qualcomm.com/doc/80-N2040-8/80-N2040-8_REV_H_Hexagon_V5X_Programmers_Reference_Manual.pdf#page=44)
specifies V55. The Qtimer reference (UTIMER, C31:30) starts at V61,
making V62 the first public selector with it. See
[V60/V61 Table 2-3](https://docs.qualcomm.com/doc/80-N2040-33/80-N2040-33_REV_E_Qualcomm_Hexagon_V60_V61_ProgrammerS_Reference_Manual.pdf#page=36).
Both counters read the packet-entry value. Guest instructions cannot
write them. The host can seed the halves through the register interface.

The Monitor core follows the simulator's
[three cycles per enabled packet](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/translate.c#L1234).
SYSCFG.PCYCLEEN is sampled at packet entry. SSR.CE controls reads of
UPCYCLE, an alias of PCYCLE. Standalone `HexagonVcpu::new_hardware`
has no ticking external Qtimer, so TIMER and UTIMER retain the initial host
value. The same holds for `HexagonCore` before V66. In a V66–V69 `HexagonCore`
and on the V66–V69 Monitor board, both counters read the
[shared 56-bit Qtimer](monitor.md#timer-and-interrupt-controller).
It runs independently of PCYCLEEN. At 600 MHz, 125 packets take 375 cycles
and advance that timer by 12 ticks.

Flat execution and Comet use six processor cycles per retired packet.
A Comet processor sleeping until a timer deadline also advances through
the elapsed idle cycles. `vmsettime` changes only the HVM timestamp.
The Qtimer uses the [Qualcomm reference frequency](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/hw/timer/qct-qtimer.c#L23)
of 19.2 MHz. At 600 MHz this is exactly 4/125 tick per processor
cycle. RAX carries the fraction between packets and across 64-bit wrap.
For example, 125 packets take 750 cycles and advance the Qtimer 24 ticks.
Neither clock depends on the host's elapsed wall time.

Flat User access defaults to granted. Comet Guest has access and Comet
User reads zero until granted. Set the two User grants independently with
`HexagonVcpu::set_user_clock_access` or `HexagonRegState::clocks`.
See [V69 §2.2.9](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=43)
and [§2.2.13](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=45).
The QEMU 11.0.3 user-mode tests cover ungranted reads and writes.
Enabled tests compare direct and lifted execution to a rational clock
calculation including rollover and idle deadlines.

### Packet count

On V62 and later selectors, C19:18 holds the per-thread 64-bit packet
count. The oracle accepts `pktcountlo` and `pktcounthi` as aliases for C18
and C19. A transfer uses slot 3. Reads see the packet-entry value.
RAX samples USR at entry and adds one modulo 2⁶⁴ before applying
explicit half-writes. A write of `0xffffffff` to C18 when the low word
already holds that value still allows a carry into C19. Packets raising
exceptions, including FP and single-step exceptions, suppress the
increment. An accelerated hardware service counts when it completes
without entering a handler. Device suspension defers retirement.

The mode at packet entry selects PCUME (USR bit 10) for User, PCGME
(bit 11) for Guest or PCMME (bit 12) for Monitor. SSR.EX overrides the
saved mode. Thus RTE counts in Monitor mode and VMRTE counts in Guest
mode. The following packet uses the restored mode. Monitor and Guest
access does not depend on the User grant.

User access defaults to granted on the flat CPU and denied on Comet
and Monitor boards. Use `HexagonVcpu::set_user_packet_count_access` or the
`HexagonRegState::user_packet_count_access` field to override the grant.
Denied reads return zero. RAX treats denied
writes as ineffective and continues counting independently of visibility.

See [V69 §2.2.12](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=44).
QEMU 11.0.3 user mode retains the halves without incrementing them even
with PCUME set. Pinned upstream V68 system emulation also retains C18
across enabled Monitor packets. The differential suite checks transfers with
counting disabled. The enabled cases use manual-derived expectations in
the direct and lifted packet tests.

### Software stack

RAX exposes `framelimit` (C16) and `framekey` (C17) individually and as
C17:16 on V62 and later selectors. The
[V60/V61 manual](https://docs.qualcomm.com/doc/80-N2040-33/80-N2040-33_REV_E_Qualcomm_Hexagon_V60_V61_ProgrammerS_Reference_Manual.pdf#page=136)
dates the bound check to V61. V62 is the first public RAX selector with
both controls. Earlier profiles ignore host-seeded C16/C17 when executing
frame instructions.

`allocframe(Rx,#size):raw` stages an 8-byte store at `Rx - 8`, with
FP in bits 31:0 and `LR ^ FRAMEKEY` in bits 63:32. The guest byte order
applies to the complete doubleword. FP takes the store address. Rx takes
the store address minus the unsigned size in bytes. Both subtractions
wrap at 32 bits. The ordinary form selects R29. If the unsigned result
is below the packet-entry limit, precise exception `0x27` cancels the
packet including the store. A misaligned or denied store faults first.
The deallocation instructions reverse the XOR before register writeback
and return-target selection. See [V69 §7.3](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=108)
and the [allocation operation](https://docs.qualcomm.com/doc/80-N2040-46/80-N2040-46_REV_B_Hexagon_V68_Programmers_Reference_Manual.pdf#page=329).

QEMU 11.0.3's [generated path](https://github.com/qemu/qemu/blob/v11.0.3/target/hexagon/idef-parser/parser-helpers.c#L1975-L1986)
repeats the key in both halves. Its [handwritten path](https://github.com/qemu/qemu/blob/v11.0.3/target/hexagon/genptr.c#L714-L732)
matches the manual. The memory differential test uses a zero-key
reference frame and an explicit XOR on the link so either build can
check every saved byte. Linux-user QEMU omits the limit check. Direct
and lifted fault tests use the manual's exception order.

## Debugger handoff

The solo `brkpt` instruction (`0x6c20c000`) retires as a no-op with the
in-system debugger (ISDB) disabled. Enable the handoff with
`HexagonVcpu::set_isdb_enabled(true)` or set the SMIR Hexagon register
state's `isdb_enabled` field. The CPU returns `VcpuExit::Debug`. SMIR
returns `ExitReason::Breakpoint` with the instruction address. Both leave
the PC at the following packet. See the [V69 instruction description](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=353).

With the `debug` feature, attaching a debugger also enables the handoff
and routes it to `GdbBreakpoint`. Host execute breakpoints stop before
the selected packet without patching guest code. A single step covers
the whole packet, including any device completions. A restored CPU keeps
the target session's debugger settings. The guest checkpoint never
contains the source debugger's attachment or breakpoints.

## Trace ports

Use `HexagonVcpu::set_trace_ports` or the SMIR Hexagon register state's
`trace_ports` to connect a `HexagonTracePorts` observer. A connected
ETM sender and `etm_permitted` enable `trace(Rs)` for that thread.
The separate DIAG sender observes `diag(Rs)`, `diag0(Rss,Rtt)` and
`diag1(Rss,Rtt)` from V67 onward. Earlier revisions ignore the selector
bits and execute `trace(Rs)`. Both ports start disconnected.

Each `HexagonTraceEvent` carries the packet PC and one 32-bit value or
two 64-bit values from packet entry. A fault that cancels the packet
sends nothing. An FP trap after commit leaves the event visible. A
checkpoint retains pending work and uses the receiving debugger's ports
and permission when execution resumes.

RAX follows the slot 3 rules on the V69
[TRACE](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=365)
and [DIAG](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=357)
instruction pages and LLVM's packet encodings. The general list in §3.3.4
puts TRACE in slot 0. Only ALU32 and non-FPU XTYPE instructions may
accompany TRACE. DIAG can share a packet with a load or store.

## Atomic memory

The direct CPU reserves exactly the addressed word (4 bytes) or doubleword
(8 bytes) with the shared physical-memory monitor. An overlapping tracked
write invalidates the reservation even if the value stays the same. A
store-conditional consumes its reservation on either outcome and writes
`0xff` for success or `0x00` for failure to the predicate. The address and
width must match. Locked accesses occupy slot 0 and may share a packet
only with ALU32 and non-FP XTYPE instructions (V68 §§3.3.4 and 5.12).

SMIR retains a reservation for each context on the originating memory
backend. `FlatMemory` tracks committed writes, including direct writes and
packet publication. An implementation of `SmirMemory` must opt into
`packet_reservations` and provide exclusive access through publication to
support this path. A backend without that contract rejects LL before it
reads RAM. [Checkpoint compatibility](../../development/hexagon-checkpoints/README.md)
describes the direct CPU's serialized state and mapping changes.

## HVX

The HVX surface uses 1024-bit vector registers and vector predicates. The current high-level inventory includes:

- vector ALU and logic;
- compares and min/max;
- multiply and accumulate families;
- widening/narrowing and saturating operations;
- shifts, rounds, and pack/unpack behavior;
- permutes and table operations;
- vector predicate operations;
- histogram/LUT-like instructions;
- vector memory loads and stores;
- `.cur`/`.tmp` and predicate-controlled memory forms represented in the implementation;
- scatter/gather work associated with later publicly selected profiles.

Memory and packet interactions are tested separately from pure register operations because faults, alignment, address generation, masking, and partial effects are different obligations.

### Vector access to devices

HVX accesses to the serial and debug ports raise precise VMEM address
error `0x26`. In HVM the same rule applies to Comet timer registers and
any translation marked Device Access (`C=4` in HVM Table 9-5). Uncached
memory (`C=6`) permits vector accesses. Each span must pass translation
and permission checks before the memory-type check. A fault rolls back
the entire packet, including earlier stores and post-increments.

The CPU, native memory service and SMIR check the full VMEM store line
even when all Q bits are zero. VMEMU checks only the lines actually
touched. See [V69 HVX §§3.4 and 3.6](hexagon_v69_hvx.txt) and V69
Table 8-15. HVM Rev. A predates HVX and lists cause `0x26` as reserved.
The Comet model delivers it through the general exception vector and
leaves GBADVA unchanged, as it does for an invalid scatter/gather region.

### Revision checks

Each imported HVX opcode has a minimum revision. The decoder, packet
preflight, semantic dispatch, SMIR lifter and static oracle check it before
execution. An unavailable word decodes as unknown. Static analysis reports
`unsupported_hexagon_revision` and omits the packet IR. The revision check
does not by itself establish packet legality, resource availability or
execution semantics.

The imported QEMU definitions omit HVX revision predicates.
[The revision inventory](../../../tools/generators/hexagon/hvx_versions.txt) records
the corresponding requirements from
[LLVM 22.1.8](https://github.com/llvm/llvm-project/blob/llvmorg-22.1.8/llvm/lib/Target/Hexagon/HexagonDepInstrInfo.td).
The generator rejects duplicate, missing and orphaned entries. To verify
every mapping against the pinned source without changing the tracked output,
run the following command at the repository root with the LLVM source file
in a local directory.

```sh
python3 tools/generators/hexagon/gen_iset.py --verify-hvx-tablegen /path/to/HexagonDepInstrInfo.td --out target/hvx-opcodes.rs
cmp crates/isa/hexagon/model/src/generated/opcodes.rs target/hvx-opcodes.rs
```

### HVX floating-point selection, conversion and arithmetic

V68 and V69 include the optional half- and single-precision comparison,
extremum and sign instructions, plus `vfmv`. The two min/max encodings
use different execution resources. Sign operations preserve the payload,
including signaling NaNs. Either NaN input to an extremum produces
`0x7fff` or `0x7fff_ffff`. Min prefers negative zero and max prefers positive
zero. An unordered comparison is false. Each lane contributes two or
four identical predicate bits before the optional AND, OR or XOR.

The [V69 HVX manual](hexagon_v69_hvx.txt) gives the comparison and
predicate rules but leaves the handling of half-precision subnormals
unclear. RAX follows Qualcomm’s
[`cmpgt_hf_wrap`](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/op_helper.c#L2456-L2485)
and treats those inputs as signed zeros for greater-than. Single-precision
comparisons and both widths of extrema preserve subnormals. This choice
has been checked against the vendor emulator and awaits hardware confirmation.

The ten IEEE `vcvt` forms convert between binary16 and binary32, or
between binary16 and signed or unsigned 8-bit and 16-bit integers. They
round to nearest with ties to even independently of USR. Integer outputs
saturate, and either sign of NaN converts to the maximum positive integer.
Floating-point NaNs have all bits set except the sign. See Qualcomm’s
[conversion routines](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/mmvec/kvx_ieee.c)
and [operand definitions](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/imported/mmvec/ext.idef#L3388-L3428).

Each 32-bit slice widens its lower 16 bits into the first output vector
and its upper 16 bits into the partner. Narrowing combines slices from
two independent source vectors in that order. Both inputs are read before
either result is written. The vendor emulator assumes an even base for
paired conversion outputs. Reversed V69 tests obtain both numerical
results in V1:0, then apply the architectural destination permutation.

The 13 IEEE arithmetic forms cover add, subtract, multiply, widening,
multiply-accumulate and two-product dot operations. All read the original
source and accumulator lanes before writing results. A widening result
places even halfwords in the first register and odd halfwords in its XOR
partner. The operations round once to nearest-even and leave USR unchanged.
Invalid products, opposing infinities and NaNs produce a positive NaN with
all fraction bits set.

For example, the dot product of two identical pairs (1, 2⁻²⁴) plus an
accumulator of −1 is 2⁻⁴⁸. Rounding the two products' sum to binary32
before adding the accumulator would give zero. Both JITs use integer
significands and retain the two leading terms through cancellation before
combining the third. The tests compare raw results with Qualcomm’s
[arithmetic](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/mmvec/kvx_ieee.c)
and [fused reductions](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/mmvec/kvx_mac_reduce.c.inc)
on V68 and V69.

The 20 QFloat arithmetic forms accept QF16 or QF32 fractions, half or
single IEEE inputs, and the specified mixed pairs. Addition and subtraction
align the larger-exponent operand only as far as the smaller exponent.
A zero result uses the tiniest positive magnitude before any required
sign restoration. Multiplication retains the full product, including
the three widening forms that write separate even and odd vectors.
Neither path changes scalar USR.

For the ordinary QFloat rounding case, measure the aligned signed fraction
in units of its implicit low bit. Within the interval from 4k to 4k+4,
the candidates are 4k+1 and 4k+3 with the current exponent, plus 4k+2
encoded as (2k+1) times two at the next exponent. Ties go to the
lower candidate. A carry or exponent limit can remove the middle
choice. RAX keeps 26 guard bits and an odd residual when aligning a
distant addend. Tests check both thresholds, signed cancellation,
saturation and mixed-input aliases against
[Qualcomm’s QFloat model](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/mmvec/mmvec_qfloat.c).

The three QFloat conversions decode the signed fraction above the low
5-bit or 8-bit exponent. For QF16, sign-extend bits 15–5, double that
integer, add one and scale it by 2^(exponent − 15 − 10). QF32 uses
bits 31–8 and a scale of 2^(exponent − 127 − 23). Converting a pair
of QF32 vectors to half precision interleaves the first input in even
lanes and its XOR partner in odd lanes.

These conversions round to nearest-even, with gradual underflow and
saturation at the largest magnitude bit pattern. The conversion treats
the all-ones exponent as numeric. For example, QF16 `0x401f` produces
half bits `0x7c01`. This follows [V69 HVX §4.6 and p. 261](hexagon_v69_hvx.txt)
and Qualcomm’s [conversion limits](https://github.com/qualcomm/qemu/blob/hexagon-sysemu-28-sept-2026/target/hexagon/mmvec/mmvec_qfloat.h).
The IEEE arithmetic instructions interpret the resulting bits according
to their own operand rules.

The supplementary [encoding table](../../../tools/generators/hexagon/hvx_float.txt)
fixes bit 18 in older integer patterns that left this selector unused.
The generator checks every new mask for collisions. To check the masks
and run the differential suite with the pinned Qualcomm oracle, install
the build dependencies listed in the [scheduled workflow](../../../.github/workflows/differential.yml)
and run these commands from the repository root with LLVM 22 on PATH.

```sh
tools/differential/isa/hexagon/build_qcom.sh target/hexagon-qcom
tools/differential/isa/hexagon/build_qcom.sh target/hexagon-upstream upstream
export RAX_HEXAGON_UPSTREAM_SYSTEM="$PWD/target/hexagon-upstream/build/qemu-system-hexagon"
export RAX_HEXAGON_QCOM_QEMU="$PWD/target/hexagon-qcom/build/qemu-hexagon"
export RAX_HEXAGON_QCOM_SYSTEM="$PWD/target/hexagon-qcom/build/qemu-system-hexagon"
RAX_HEXAGON_REQUIRE_ORACLE=1 cargo test --locked --no-default-features --features all-guests,all-personalities \
  --features smir-jit --test hexagon_cf_diff monitor:: -- --nocapture
python3 tools/generators/hexagon/gen_iset.py --verify-hvx-float \
  target/hexagon-qcom/source/target/hexagon/imported/mmvec/encode_ext.def \
  --out target/hvx-opcodes.rs
cmp crates/isa/hexagon/model/src/generated/opcodes.rs target/hvx-opcodes.rs
RAX_HEXAGON_REQUIRE_ORACLE=1 cargo test --locked --no-default-features --features all-guests,all-personalities \
  --features smir-jit --test hexagon_hvx_diff hvx_float:: -- --nocapture
```

### Register order and packet visibility

V69 accepts both orders of a vector pair. The register on the right is the low
half and its partner is obtained by toggling bit 0. For example, V30:31 uses
V31 followed by V30. Earlier selectors reject reversed operands, including
scatter and gather offset pairs. See the [V69 HVX manual](hexagon_v69_hvx.txt)
§2.1.1 and the [V73 HVX manual](https://docs.qualcomm.com/doc/80-N2040-54/80-N2040-54_REV_AB_Qualcomm_Hexagon_V73_HVX_Programmers_Reference_Manual.pdf#page=14)
§2.1.1 for the revision boundary. LLVM 22 also assembles these operands on
V67 and V68, so assembly success alone cannot establish legality.

An ordinary register read observes the packet's entry value. Both halves of
a pair read their inputs before either result becomes visible. HVX lane
saturation leaves the scalar USR overflow bit unchanged. The register suite
checks the full USR with both initial overflow states.

QEMU 11.0.3 writes the partner of an odd destination to the next register in
the vaddb double-vector probe. The differential suite therefore runs the
aligned instruction on QEMU and applies a register permutation to both its
input and output. LLVM assembles the corresponding reversed operands for
direct execution and SMIR. The bare-metal tests independently check crossed
operands, the register-file boundary and writes to unrelated registers.

## Differential suites

| Cargo target | Scope |
|---|---|
| `hexagon_diff` | scalar instruction comparison |
| `hexagon_cf_diff` | control-flow and packet-flow comparison |
| `hexagon_float_diff` | floating-point and related helper behavior |
| `hexagon_mem_diff` | scalar memory behavior |
| `hexagon_hvx_diff` | HVX register operation behavior |
| `hexagon_hvx_mem_diff` | HVX memory, scatter/gather, and memory-side behavior |
| `hexagon_bare_metal` | end-to-end bare-metal machine boot/execution |
| `hexagon_smir_lift` | Hexagon instruction lift to SMIR compared with the Hexagon interpreter |

The differential tools live under the repository’s Hexagon reference-tooling path and require the relevant compiler/QEMU support. A green command may mean the target skipped because the toolchain was unavailable; inspect the test count and skip output.

## SMIR

The project describes the Hexagon lifter as covering scalar and HVX operations. The lift test interprets the resulting SMIR and compares it with the Hexagon interpreter over the states represented by the suite.

That validates a chain of transformations only over the cases that ran:

```text
Hexagon bytes → Hexagon decode/semantics
             ↘ Hexagon lift → SMIR interpretation
```

## Native packet execution

The [packet lowerer](../../../crates/smir/src/lower/cross/hexagon/) compiles
and invokes native code. The vCPU handles address translation, rollback and
retirement. Direct execution, SMIR interpretation and both native emitters
share the [DECbin probability tables](../../../crates/isa/hexagon/model/src/cabac.rs).

With `smir-jit` on x86-64 or AArch64, `HexagonVcpu::run` compiles a
[region of several packets](#native-regions) on the twelfth visit of its
first packet. Packets that execute outside of regions are compiled alone on
their 48th visit. Both use O0, because the other levels multiply the time of a
compilation and barely change its code. `step_insn` always uses direct
execution. `step_jit(OptLevel)` requests compilation immediately for one
packet. The presence of `RAX_NO_JIT` at vCPU construction disables all
native code. `jit_stats()` reports compilations, native completions,
cache hits, fallbacks and replacements, and the regions with their entries,
links, packets and callouts, which include those without a packet transaction.
A failed write claim counts as a
native completion when the generated code detects it. A memory fault
before completion counts as neither a completion nor a fallback. A cold
visit before the threshold leaves the fallback count unchanged.

The rest of this section describes the native code of single packets. For
them, fetch, execute permissions and packet admission run on every visit. The
per-vCPU cache compares the PC, all packet words, revision and optimization
level. A mismatch replaces that entry, including cached rejections. Adding
a new PC to a full 2,048-entry cache evicts all entries. Neither executable
mappings nor counters appear in checkpoints.

The Hexagon lowerer accepts a complete packet with a matching
begin and commit. It emits integer arithmetic, bit operations, shifts,
rotates, comparisons, selects, widening products, predicate forwarding
and conditional GPR write checks from supported SMIR forms. An extender
or duplex can participate in the same packet. The host leaf receives a
private array of 64-bit cells and makes no calls. A conflicting pair of
enabled writes discards every result and raises exception `0x1d`.
The vCPU retains packet retirement, guest clocks and debugger exits.

Register shifts sign-extend the low seven bits of the count and reverse
for negative values, including −64. Scalar and packed integer clamping
accumulates `USR:OVF` across the packet. A coissued control transfer reads
the entry USR. Overflow becomes visible only after a successful packet.
The `native_shifts` differential tests cover all 128 counts and signed
and unsigned saturation limits.

Bit counts and reversals, packed reductions, carry-less products and
scaled complex products use baseline integer instructions on both hosts.
The complex product splits each signed term at bit 31 before addition,
so a positive sum of 2⁶³ retains its carry. `tlbmatch` compares its two
operands without consulting the MMU. For `decbin`, only packets that
need the CABAC table reserve its 64 private cells. The host masks the
state to six bits before loading the four ranges and two successor states
packed in one cell. The `native_integer` tests cover every combination of
state, range bucket, MPS bit and decoded symbol.

Single- and double-precision classification, comparison, min/max and
conversions use integer operations on raw bits. They handle NaNs,
signed zeros, subnormals, integer limits, all four USR rounding modes
and explicit chop. New flags accumulate privately alongside integer
overflow. On success the packet retires before an enabled FP trap.
Even a classification can trigger a trap for an earlier sticky flag.
A conflicting write discards every result and pending flag.

The register-only floating-point path also covers addition, subtraction,
single-precision multiplication, fused operations including library and
scaled forms, double-precision partial products, reciprocal and inverse
square root estimates and fixups. Signed scale bytes act on the exact
sum before rounding. Seed lookup uses packed constants and integer
selection. The `float_modes` differential tests require a native
invocation for every case when the JIT is enabled on a supported host.

Branches and calls keep the selected next PC live through optimization.
Indirect targets use packet-entry values. Ordered jumps, link writes and
nested hardware loops share the SMIR packet-end logic. The control-flow
suite checks each intermediate PC and register bank against direct
execution at all three optimization levels, then compares each complete
fragment with QEMU.

Each native invocation reads the current counter permissions. Explicit
PKTCOUNT writes reach retirement after the conditional increment.
An ISYNC packet makes pending floating-point trap enables effective
through the same retirement path as direct execution.

Native HVX register arithmetic operates on 128-byte V registers and
16-byte Q registers. Each iteration computes eight bytes in integer
registers. The loop bound comes from the checked SMIR shape. The host
counter is independent of guest data. Indexed reads mask the offset to
four bits inside a checked 16-cell input span.
Register moves rebind an immutable value, preserving packet-entry operands
and reversed pair aliases. Conditional combines capture both sources
before either destination is written. A false scalar predicate keeps
the previous enabled result or the original register, including when a
temporary vector supplies an input. Vector results publish after the
packet's scalar and vector write checks. Saturation leaves scalar USR unchanged.

The private frame expands each Q bit to a byte mask. A comparison
replicates its result across the element. A masked add or subtract
computes the full element before selecting individual bytes. Word carries
read the first bit of each Q nibble and write all four bits when the
instruction returns a carry. Inclusive prefix sums preserve the population
count across eight-byte chunks. The HVX differential suite checks mask
lengths across the 128-byte boundary and counts a native fragment only
when every packet in it ran natively.

Widening arithmetic places even and odd elements in separate results.
Unpack fills the first vector of a pair in order before filling the
second. Its indexed reads mask the cell number to four bits within the
16-cell source. Accumulators read both original halves, including
reversed and overlapping pairs. A doubled signed halfword product
uses 64-bit arithmetic through rounding and saturation, so the product
of two minimum values saturates correctly before high-half extraction.

Scalar-controlled vector shifts wrap the distance at the lane width.
Vector-controlled bidirectional shifts sign-extend a five-bit halfword
or six-bit word count. The paired `vasrinto` overlay instead uses seven
bits and clears both result words for a count of −64. Narrowing shifts
interleave the two inputs and round before saturation. Pack operations
fill the low half of the result from the second input first.

Grouped multiplies and sums of absolute differences select source
lanes at each operand's own width. Sliding products can span both
halves of a vector pair. Word products retain the low and high
accumulators until the final rounding and saturation step. For
`v6mpy`, the compiler selects the product terms for the encoded
phase and direction. The native leaf reconstructs each signed 10-bit
coefficient from its low byte and the two corresponding bits in byte
three. The SMIR interpreter shares the term lists with the compiler.
The direct CPU uses a separate implementation.

Alignment windows read two neighboring cells from the concatenated
vectors, including the seam between Vv and Vu. The left-aligned
zero offset selects Vu. The right-aligned zero offset selects Vv.
For `vdelta` and `vrdelta`, each of the seven stages reads the
complete result of the previous stage. Paired shuffles and deals
exchange bytes between vectors in opposite stage orders. See
[V69 HVX chapter 6](https://docs.qualcomm.com/doc/80-N2040-49/80-N2040-49_REV_AA_Qualcomm_Hexagon_V69_HVX_ProgrammerS_Reference_Manual.pdf#page=193).

The lookup instructions select interleaved byte or halfword banks
within one checked vector. Matching forms suppress entries whose
high index bits disagree with the selector. The tests cover all 256
indices, including OR accumulation when the destination overlaps the
index or table.

Register-fed histograms use a private copy of all 32 vectors. The
compiler reserves 512 contiguous 64-bit cells and masks every bin index
to nine bits on both hosts. Each contribution reads the counter left by
the previous update. The temporary input and Q mask stay unchanged
even when the source vector contains counters. Saturating halfword
updates leave scalar USR unchanged. The native audit exercises all 465
register-only HVX encodings at O0, O1 and O2, supplying a consumer for
temporary assignments and a temporary source for each histogram.

### Native regions

The [region compiler](../../../crates/smir/src/lower/cross/hexagon/region/)
translates up to 64 packets into one function. A region follows direct jumps,
calls, both sides of conditional jumps and the hardware loops of
SA0/LC0 and SA1/LC1. A jump inside of the region stays in native code. An
indirect jump compares its target with the return addresses and loop starts
that the region knows. At any other target the region looks for a link to
the region of that packet and continues there without a return to the vCPU.
The vCPU adds a link when it has found the next region itself, so 512 links
hold the calls, returns and jumps that a program currently uses.

Links outlive a system call and the end of a run. After each run, and after a
store to a page with compiled code, the vCPU compares the pages of all linked
regions with a copy. If one of them differs, all links of the address space
start again. They also do this after 64 comparisons, and when the regions have
more pages than the program needed links in a run. On a Monitor board, a new
or invalidated line of the instruction cache starts them again.

A packet commits after its last check. A region can therefore stop in front
of every packet with the exact architectural state. It does so for a memory
fault, a device access, a second write of the same register, a packet that
needs the vCPU, and an exhausted packet budget. The vCPU then executes the
packet as described in the other sections, and the region resumes behind it.
Each block takes its packets from the budget at once and returns those that
did not retire. If a budget ends inside of a block, the rest of it runs in the
tail of the block, another region with the same packets that can stop behind
each of them.
The budget ends before the packet at which the next guest timer interrupt or
the next step of the [DMA engine](monitor.md#user-dma) is
due, so PCYCLE, UPCYCLE, PKTCOUNT, interrupts and transfers have the values and
places that they have without native code. The budget also ends with the
[turn of the CPU](../../development/execution-coordinator.md).

An access can need more than native code has. Its address has no translation
or is misaligned, or its page is missing in the table of the frame and cannot
be entered. The vCPU then runs the packet alone. It takes the accesses in the
order of the interpreter, and checks the alignment and the translation of each.
The first refused one is the exception of the packet, which has no effect. If
all are permitted, native code executes the packet with the bytes that the vCPU
found for it, and the vCPU does the stores behind the packet. This covers
scalar and vector accesses, memory operations, `dczeroa`, and gathers and
scatters, for which the vCPU translates every element by itself. The
transaction still executes a packet with an access to a device or with an event
that is due.

Native code stores behind the last check of a packet. A scalar load behind a
scalar store of its packet (`:mem_noshuf`) therefore takes the bytes that both
accesses have in common from the value of the store. If both addresses have the
same base registers, the compiler knows these bytes, and a load without any
other ones does not read memory. Otherwise the code compares the two host
addresses, which also finds two pages of one page of memory. No other access
that reads memory can follow a store in its packet.

Scalar floating-point additions, multiplications, fused operations,
comparisons, minima, maxima and conversions use the floating-point registers
of the host. The code tests every operand and result. A NaN, an infinity, a
subnormal or a zero from underflow goes to a function with the integer
arithmetic of the interpreter. Operations with inexact results also go there
while USR selects another rounding mode than the nearest value, and while its
sticky flag for inexact results is clear, because the code does not find out
whether a result is exact. A program usually sets that flag with one of its
first operations. The other floating-point instructions, such as the
reciprocal estimates, are integer code.

With enabled floating-point traps in USR, a region looks at the sticky flags
behind each packet that can set them. A new exception with an enabled trap
makes it leave the packet to the vCPU, which raises the exception.

Loads and stores of plain RAM use a table of 256 pages behind the register
frame. The vCPU fills it after its own translation and permission checks. The
values of big-endian data are swapped in registers. A store goes to memory
directly while no write watch is active. Pages with a reservation and pages
without read permission stay out of the table for stores, so the vCPU does
such a store behind its packet, which runs alone. It does the same for a
vector that crosses a page, and for two accesses whose pages share an entry of
the table.

Accesses through the same base registers with offsets less than 1,024 bytes
apart form a [stream](../../../crates/smir/src/lower/cross/hexagon/region/streams.rs),
which keeps its last page and the distance to the host address of that page. The
first access searches the table. The others compare their address with the kept
page and search the table only when they are outside of it. In a loop, the
first access of a stream compares as well if the loop changes the base registers
only by constants and modifier registers. A region has up to eight streams for
loads and eight for stores. A changed or removed entry of the table ends the
streams of its kind of access. Load-locked packets and the elements of gathers and
scatters have no stream.

A hardware loop of packets that follow each other has a
[copy without these comparisons](../../../crates/smir/src/lower/cross/hexagon/region/loops.rs).
A check in front of it finds the pages of all streams whose base registers move by
at most 256 bytes in each iteration, and calculates how many iterations stay on
these pages. It also looks at the alignment of the addresses, at SA0 and at
USR.LPCFG, which the copy then takes as given. The loop itself runs instead of the
copy for the iteration that ends a page, for the last one, for less than four
iterations, and while a pipelined loop sets P3. The vCPU always enters the loop
itself, so all exits and entries of a packet are the same with and without a copy. A
loop has no copy if it contains branches, locked accesses or a write of SA0, or if
another packet than its last one writes LC0.

Pages with compiled code or page tables stay out of the table as well. Behind
a packet with a store to one of them, the vCPU compares the written words with
the instructions that it has compiled and with the descriptors that its
translations used. The regions continue at once if none of them is among the
words. Otherwise, and whenever other CPUs use the memory, the store counts as
a change of code or of a page table.

Several CPUs can run regions on the same memory at the same time. These are
the processors of an HVM cluster and all CPUs of a flat machine with
`--vcpus N`. The
[order of their accesses](https://docs.qualcomm.com/doc/80-N2040-49/80-N2040-49_REV_AA_Qualcomm_Hexagon_V69_HVX_ProgrammerS_Reference_Manual.pdf)
is sequentially consistent with whole packets as the unit (V69 HVX, §3.7).
AArch64 code uses LDAR, STLR and barriers for them. On x86-64, a store is an
exchange or has a fence behind it. A CPU owns its pointers for direct stores
only [during native code](../../../crates/memory/src/reservations/). Before a
CPU compiles a page, reserves it or walks a page table in it, it waits until
all other CPUs have given up their pointers to the page. Each CPU looks for
interrupts, new code, changed page tables and new CPUs after 16,384 packets at
the latest. A scatter that adds to memory uses atomic instructions of the host
for its elements (V69 HVX, §3.8).

A vCPU keeps up to eight address spaces, each with a page table, links and
code pages of its own. User and guest mode of a virtual processor are two of
them, and every page table root and ASID is another. A system call or a
process switch therefore selects a space and discards nothing. Regions belong
to the host page of their code, so processes with the same program share them.
A virtual machine walks its page tables on every access. Its spaces record the
descriptors of each translation, and a changed descriptor removes only the
pages that depend on it. The spaces of a Monitor board have a copy of the TLB
instead. A changed entry removes only the pages that the old or the new entry
translates in the address space.

A store into compiled code, `icinva` and `isync` make a region compare its
instruction words again before its next packet. Monitor boards compare with
the lines of the modelled instruction cache instead of memory, because old
lines stay visible until they are invalidated. The stores of a CPU with
another map of the same RAM are not counted for this one. While there is such
a CPU, regions therefore compare their code and page tables again behind every
packet that the vCPU executes, which includes `isync`.

Load-locked and store-conditional packets are native while no other CPU can
observe the reservation. The region keeps it in its frame, and a store of the
same region that touches its bytes ends it. The vCPU executes a store with byte
enables, a scatter and a store-conditional of another size in the meantime.
Without a reservation, a store-conditional fails in native code and accesses no
memory. When a region ends or continues in another one, the reservation
returns to the monitor of the vCPU.

The threads of one Monitor core take turns. A thread runs regions for up to
4,096 packets, or until the vCPU has executed 16 packets for it, while its
peers wait at packet boundaries. It then sees their stores, their TLB and
instruction cache operations and their reservations.

The most used registers and streams of a region stay in host registers across
its packets. A read counts only if the result of its packet depends on it. The
end of a packet stores the results for the other registers in the frame, and
their [host registers keep the values](../../../crates/smir/src/lower/cross/hexagon/region/emit/carry.rs)
for later packets of the block until another value needs them. Such a packet does
not wait for the store of an earlier one. If a run starts in the middle of a
block, an entry of its own loads the registers that this packet expects. The copy
of a loop also keeps them from one iteration to the next.

HVX operations run in the SIMD registers of the host: NEON on AArch64, and
AVX2 with F16C or SSE4.2 on x86-64. For the histograms, and on an x86-64 CPU
without SSE4.2, the code is the loop over 64-bit cells of the single
packets. An operation writes its result to the vector register itself if no
exit of the packet follows and nothing reads the old value afterwards.
Otherwise it uses a line of its own, which the end of the packet copies to the
register.

The code of an HVX packet works on
[blocks of its lines](../../../crates/smir/src/lower/cross/hexagon/simd/) that
fill one host register. On x86-64 the length of a block depends on the CPU:

| CPU | Bits | Instructions |
|---|---|---|
| With SSE4.2 and without AVX2 or F16C | 128 | [Legacy instructions](../smir.md#x86-64-hosts-without-avx2-fma-or-f16c) |
| Rosetta with AVX2 | 128 | AVX2 with the short registers. Rosetta keeps the upper halves of YMM registers in memory, so the long ones take up to 2.6 times as long |
| With AVX2 | 256 | AVX2 |
| With AVX-512 F, BW, CD, DQ and VL | 512 | AVX-512, with a mask for each comparison and selection |

Rosetta calls a function for each conversion to binary16, which takes as long for
eight numbers as for four. Operations that consist mostly of such conversions have
blocks of 256 bits there. The unpack operations extend their lanes while they load
them on x86-64.

An operation that moves data across the line, such as an alignment, a shuffle or a
pack, starts with 128-bit blocks. The compiler then looks for the
[longest blocks](../../../crates/smir/src/lower/cross/hexagon/simd/widen.rs) that
give the same result with fewer instructions. The operations of a packet become one
sequence of code. A later one takes the result of an earlier one from its register,
a load or store of an aligned or unaligned line without a mask is a part of this
code, and lines between two operations that nothing else reads are never
stored. An x86-64 instruction reads an operand that has no other use from memory.

A general register gives the distances of `vshuff` and `vdeal` and the offset of
`valign`, `vlalign` and `vror`. With a constant most of these operations
only move blocks or need one permutation for each of them. A
hardware loop and a block of packets with such an operation therefore have a
[copy for the current value](../../../crates/smir/src/lower/cross/hexagon/region/amounts.rs)
of the register, or for the constant that the region assigns to it. The check in
front of the copy compares the register, and any other value runs the packets
themselves. The copy of a loop also takes the counts of vector shifts as given if they
are constants or if the region never changes them.

Gathers and scatters compute all addresses in SIMD registers and
then access one element after the other through the page table. They need a
permitted address range that the vCPU found before. It covers one translation
of a virtual machine, or the local memory of a Monitor core. The mask of a
scatter can select single bytes of an element. If an element crosses a page or
has none in the table, the packet runs alone and the vCPU loads or stores the
elements, in the order of the interpreter.

The operations of a packet share host instructions:

- One host comparison sets a predicate and decides the branches and
  selections that use it, also those with the opposite condition.
- A test of one predicate bit needs no mask in a register.
- On AArch64, additions, subtractions and logical operations shift their
  second operand themselves.
- Values that no exit of the packet needs are computed behind its last exit.
  Nothing reads the old registers from there on, so the results are computed
  in the registers of the guest values.
- A load adds the distance between guest and host addresses in its own
  address operand. A predicated load that does not execute leaves its register
  alone.

The system instructions that only change registers of a thread are native as
well:

- transfers between general registers and G0 to G3
- reads of S0 to S127, their writes except for SYSCFG and the two halves of
  PCYCLE (S30 and S31), and the exchanges with SGP0 and SGP1
- `swi`, `cswi`, `ciad`, `siad`, and the reads and writes of the interrupt
  masks and priorities of all threads
- `tlblock`, `tlbunlock`, `k0lock` and `k0unlock` while no other thread owns
  the lock or waits for it
- `tlbp`, `tlbr` and `tlboc`, whose code calls a function that searches the
  translation buffer
- `trap0`, `trap1` and `rte` of a Monitor
- `trap0` of a virtual machine, `vmrte`, and the services `vmversion`,
  `vmsetie`, `vmgetie`, `vmgettime`, `vmvpid`, `vmsetregs` and `vmgetregs`

The frame of a region has a copy of the registers that these instructions use.
Registers of the interrupt controller go back to the vCPU behind each run, in
front of the clocks and timers, and the others together with the general
registers. No interrupt arrives inside of a region. If a packet would let a
pending one arrive, the region stops in front of it. The vCPU also executes a
packet without the privilege, a trap in a handler, a trap that the guest mode of
a Monitor receives, a return with SSR.SS, and a write of SSR that selects another
address space or vector context. A service of a virtual machine stays with the
vCPU while USR.PCGME counts the packets of guest mode, because PKTCOUNT excludes
it.

A trap or a return changes the mode and ends the region. The vCPU then selects
the address space of the new mode, copies the general registers from one frame to
the other, and continues with the region at the next packet. If a run would only
have the trap or the return, the vCPU executes it by itself, which takes less
time.

Writes of USR are native unless they change the trap or counter enables.

A read of UPCYCLE, PKTCOUNT, PCYCLE or the time of a virtual machine
calculates the value. The region adds the packets that it has retired, times
the step of the counter, to the value at its start. Without the permission a
counter reads as zero. The step of UTIMER is a fraction of a tick, which depends
on the frequency that the guest of a Monitor board selects. It has 43 bits behind
the point, enough for the exact ticks behind each packet of a run.

A write of PKTCOUNT changes the value at the start of the run, so that all later
packets calculate what the packet has written. The vCPU takes this value over
before it adds the packets of the run. A write without the permission changes
nothing, like every write of UPCYCLE and UTIMER.

Breakpoints and single steps of a debugger keep a vCPU on the path for single
packets.

`icinva`, `isync` and all other system instructions execute in the vCPU
between two parts of a region. The other services of a virtual machine, `stop`,
`wait` and `brkpt` leave the region.

The vCPU has a [function](../../../crates/isa/hexagon/src/cpu/services/) for
each of these instructions except `brkpt`, and for the locked accesses that are
not native. They are alone in their packets, so such a function buffers no
results and copies no registers. It returns an exception before the first
effect of the instruction. A missing privilege, a wait for a lock of the
translation buffer and a busy DMA engine need no packet transaction either. The
transaction executes these packets in front of an interrupt or of a step of the
DMA engine, and while a debugger stops at packets.

`RAX_JIT_VERIFY` runs every packet of a region alone, undoes its stores and
repeats it in the interpreter. A difference in registers, system registers
included, or in the stored pages ends the process with a report.

It also checks the functions of the vCPU for system instructions, for locked
accesses, and for packets whose access has an exception. The function works
first, and its registers, stores, reservation, DMA engine, and Monitor or
virtual machine are set back. The transaction then executes the packet, and
both have to agree in all of these, in the result of the step, and in the
events of trace instructions. Packets that native code can do as well are
compared in both ways. The results of the transaction stay in effect, and
trace ports get each event once. `HexagonJitStats::verified_callouts` counts
these packets.

It does not check CPUs that run on the same memory at the same time.

```sh
cargo test --locked -p rax-isa-hexagon --features smir-jit --lib jit:: -- --nocapture
```

This command compares regions with the interpreter for every encoding with
several operands, for random packets alone and in blocks of 16, for random
hardware loops whose accesses move over pages, for random programs with fixed
seeds, and for whole programs in user, HVM and Monitor mode. It also compares two
writes of the same register in one packet for every encoding with a destination.
With `RAX_JIT_VERIFY=1`, the CPUs of the tests that do not choose for themselves
verify their packets as well. The programs always have one CPU that does.

The random programs take page faults and timer interrupts and transfer system
registers, and from V68 on the DMA engine copies data and code while they run.
Some of them also jump through registers, use stack frames, gather and
scatter, change their own code, cross pages, and switch between address spaces
and vector contexts. Others mostly access memory near their last accesses. The
programs run at two optimization levels, in both byte orders, with the memory
order for several CPUs, and in three hardware threads of one core that take
turns. Most of them start each turn as a new run, which compares all code with
memory. Some continue the same run over many turns, so that a store to code
without a report makes a difference. A fourth thread of the core then changes
the code of the others and never executes it. Other programs run on several
processors of a cluster at the same time and check the order of their accesses,
locks, purged translations, interrupts and starts.

Five ignored tests repeat such comparisons with other random numbers.
`RAX_HEXAGON_SEED=12,40` gives them the seed 12 and the amount of work 40, and
the default is `1,20`:

| Test | Runs for an amount of 1 |
|---|---|
| `random_programs_of_another_seed_equal_the_interpreter` | One program, with a kind and a revision that the seed selects |
| `random_blocks_of_another_seed_equal_the_interpreter` | 70 blocks of 16 scalar packets and 30 that also have HVX packets |
| `random_loops_of_another_seed_equal_the_interpreter` | 100 hardware loops |
| `encodings_with_another_seed_equal_the_interpreter` | One variant of every encoding and 100 random packets |
| `system_instructions_with_another_seed_equal_the_interpreter` | 100 states of a user, a virtual machine, a Monitor and two cores with several threads, for each of seven revisions |

The census prints how many encodings of each revision have native code. The
others are helpers, for which the vCPU has functions of its own, except for the
exits `brkpt`, `stop` and `wait`. A callout is an encoding that would need the
packet transaction, and no revision has any. Another test varies the operands of
the encodings with native code, and a third one groups random instructions into
packets. Only invalid packets can then be without native code. Programs that mix
the counters which they read and write into their results check these values in
user, HVM and Monitor mode. Random
processor states compare the functions of the system instructions and of the
locked accesses with the packet transaction, also where the instruction raises
an exception or waits. Other random states compare the native system
instructions with the interpreter, with a packet behind them that shows an
interrupt which has become due. The threads of a core do the same while they
share registers, lines and locks. Another test puts a store in front of every
kind of load, at addresses that overlap in all possible ways. Programs that
write code beside their own check what a store to a page with regions changes.

Nine ignored tests measure time or processor cycles. Run them alone, with
`--ignored --nocapture --test-threads=1` and an optimized test profile:

| Test | Measures |
|---|---|
| `measure_kernels` | A scalar loop, a loop with calls, HVX filters and table accesses on all paths |
| `measure_an_image` | The flat program image in `RAX_HEXAGON_IMAGE`, at each optimization level and with several slice lengths |
| `measure_compilation` | The time to compile a region and a single packet |
| `measure_systems` | Programs with system calls, page faults, timer interrupts, reads of counters and a Monitor |
| `measure_locked_accesses` | Atomic additions in private memory and in memory shared with another CPU |
| `measure_special_conditions` | Big-endian data, memory shared with another CPU, scatters with masks of bytes, DMA transfers and floating-point traps |
| `measure_cycles_of_regions` | The cycles and instructions of a macOS host per packet, for most of these programs. Other work of the host changes them much less than the time. `RAX_HEXAGON_KERNEL` selects the programs with this text in their name, and `RAX_HEXAGON_SAMPLES` sets the number of measurements |
| `measure_cycles_of_an_image` | The same for the image in `RAX_HEXAGON_IMAGE` |
| `measure_vector_instructions` | The same for loops of one HVX instruction with several operands. `RAX_HEXAGON_KERNEL` selects the instructions |

The tests that count cycles use blocks of 128, 256 or 512 bits for vectors if
`RAX_HEXAGON_BLOCKS` has this number and the host has registers of that length.

### Vector memory

The native VMEM and VMEMU paths compute the 32-bit effective address,
scalar predicate and store mask in generated code. VMEM clears the low
seven address bits after adding the displacement. VMEMU preserves them
and may span two independently translated pages. Each transfer exposes
one 128-byte value to the vCPU in increasing address order for either
scalar byte order. A false scalar predicate suppresses translation and
base writeback. A Q mask controls the bytes written after the vCPU
checks write access to the whole line, even for an empty mask
([V69 HVX, §3.6](https://docs.qualcomm.com/doc/80-N2040-49/80-N2040-49_REV_AA_Qualcomm_Hexagon_V69_HVX_ProgrammerS_Reference_Manual.pdf#page=23)).

A forwarded line and the value committed to the vector file have
separate bindings. This lets a `.tmp` load supply a histogram or another
store without changing the source register. A `.cur` load also retires
the loaded value. The packet can combine a line access with a second
memory operation under the slot rules in Table 4-5. The native audit
checks all 114 VMEM and VMEMU transfer encodings and the three
scatter-release forms at all three optimization levels. The latter
perform no data access or post-increment. Another 369 packets exercise
paired transfers, including overlapping source and destination lines.

For the 15 indexed encodings, generated code checks the region,
interleaves wide halfword offsets, constructs 32-bit addresses and
intersects the byte enables with the lane bounds. The largest permitted
start offset for an element of `size` bytes is `M & ~(size - 1)`.
Scatter-add aligns the offset before this comparison. The vCPU reads
or stages only enabled runs. It applies accumulated increments to live
memory under the same reservation lock as direct execution. A later
fault discards all pending contributions, including repeated addresses.

A gather supplies its data and byte enables to the paired `.new` store.
A scalar predicate on the store can suppress its write and post-increment.
A lone gather is dropped before region validation
([V69 HVX, p. 94](https://docs.qualcomm.com/doc/80-N2040-49/80-N2040-49_REV_AA_Qualcomm_Hexagon_V69_HVX_ProgrammerS_Reference_Manual.pdf#page=94)).
The native flat RAM tests exercise all 15 indexed encodings in 66 packet
arrangements. HVM additionally checks the full region against the actual
guest translation size before visiting any lane. A word region beginning
at `0x4ffc` with M = 3 ends at `0x4fff`. With M = 4 it ends at `0x5003`,
crossing a 4 KiB page boundary. That raises precise exception `0x26` even
if the two pages alias or every Q bit is zero. The same region fits in a
16 KiB translation starting at `0x4000`. On Monitor boards, the
[physical VTCM checks](monitor.md#vector-tightly-coupled-memory) also
apply to the indexed region and the paired gather destination. The
model keeps all banks powered.

### Scalar memory

A packet with a single ordinary scalar transfer can run as two compiled
leaves. The first computes the effective address, write data and
predicate. Before issuing the access the vCPU checks the alignment
guard against the request, translates the 32-bit guest address and
applies the packet's memory permissions. A false predicate suppresses
translation and writeback. The second leaf consumes the reply, performs
sign extension and computes the remaining results. The two leaves share
a private frame. Neither receives a pointer into guest memory.

With two scalar accesses the compiler emits three leaves. The middle
one computes the second request. Before issuing slot 1, the vCPU runs
this leaf on a private copy to identify active device addresses. The
compiler checks that slot 0's address and predicate are independent
of the load reply. The actual reply can supply a `.new` store's data.
The vCPU retains both translations for this packet only and delivers
faults in [slot order](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=128).
If slot 1 is cancelled, the vCPU can process slot 0 directly.

A fault discards private results and the buffered store log. An external
MMIO address hands the packet back to direct execution before requesting
input or queuing output. The existing MMIO cursor then handles suspension
and checkpoint restore. Comet timer accesses stay inside the vCPU. A
store-release excludes the timer aperture, as required for device memory
by [V69 pages 286 and 303](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=303).
The emulator serializes both release scopes at publication.

A load with an address update claims its result and the updated base
separately. If the base overlaps either result half, an enabled load
raises `0x1d` before an alignment or mapping fault. An immediate store's
data extender leaves the address and reported fault address unchanged.
GP-relative addresses ignore bits 5:0 of C11 even on raw input images.

MEMBH and MEMUBH read one naturally aligned sequence of two or four bytes
([V69 PRM, p. 254](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=254)).
SMIR represents this access as `hexagon_load_bytes`. The lowest address
supplies halfword lane zero in either guest byte order. The native code
extracts each byte and sign-extends or zero-extends it into its lane.
The four-byte form cannot access the Comet timer.

All 24 scalar MEMOPs perform the ALU or bit operation in the final
native leaf. Before the read, the vCPU checks both permissions and retains
the translation for that packet. The store must use the same address
and width as the read. The packet log receives the truncated result after
the native leaf returns successfully. Other vCPUs can interleave between
the read and store. Inter-thread synchronization requires locked accesses
([V69 PRM, §§5.7 and 5.12](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=95)).

DCZEROA reads the packet-entry base register and requires 32-byte
alignment before address translation. A misaligned store faults at the
original address. An aligned store clears exactly 32 bytes without a
read, including on a cache miss
([V69 PRM, §5.10.5 and p. 351](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=351)).
SMIR reports one `hexagon_zero_line` write. The differential test uses
aligned addresses because QEMU 11.0.3 rounds misaligned inputs down.
Separate packet and HVM tests check the fault and original address.

The native path uses the same physical reservation monitor as direct
execution for word and doubleword locked accesses
([V69 PRM, §5.12 and pp. 349–350](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=349)).
A load checks alignment and mapping before replacing a live reservation.
A store with a mismatched width or page offset consumes the reservation
and returns a false predicate without an address probe. A possible
physical match goes through translation and an atomic reservation check.
The second native leaf converts the returned store status into a predicate
byte. The compiler rejects any potentially conflicting register claim
after the locked access.

For ALLOCFRAME the first native leaf computes the saved pair, including
the link XOR on V62 and later. The vCPU stages the doubleword store.
Only then does the second leaf compare the wrapped candidate stack
pointer against the packet-entry frame limit. A limit exception discards
the pending store and register results. V4 through V60 omit both the key
and the limit.

The native audit checks 471 scalar transfer encodings and 1,515 paired
packets using independent RAM images for both guest byte orders. The
`hexagon_mem_diff` tests compare registers and a 256-byte arena with
QEMU and assert native entry on every packet in the suite when enabled.
Unsupported operation shapes continue through direct execution. The
generic SMIR hot-block gate remains closed to Hexagon packet operations. The `jit` tests in
`hexagon_bare_metal` verify native invocation counts and exact fallback.
The `predicated_alu` tests in `hexagon_diff` compare register results with
QEMU and report native invocations separately at O0, O1 and O2.

### Revision and encoding audit

Run the CPU-level audit on an x86-64 or AArch64 host with native execution
enabled. It uses the checked-in LLVM revision inventories in
[`scalar_versions.txt`](../../../tools/generators/hexagon/scalar_versions.txt) and
[`hvx_versions.txt`](../../../tools/generators/hexagon/hvx_versions.txt).

```sh
cargo test --locked --no-default-features --features all-guests,all-personalities,smir-jit --test smir_components \
  admission_matches_every_public_revision -- --nocapture
```

For each of 1,596 ordinary encoding entries and 52 duplex subinstructions,
the test constructs a complete packet, supplies dependencies, and checks
the actual native entry count on each revision at O0, O1 and O2. It also
compares direct and native register state, 128 KiB of RAM, exits and
packet counts. Each duplex sample uses the low slot with an ALU companion.
The separate packet tests cover combinations and ordering.

| Guest revision | V4 | V5 | V55 | V60 | V62 | V65 | V66 | V67 | V68 | V69 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scalar and duplex per level | 1520 | 1587 | 1588 | 1600 | 1606 | 1607 | 1611 | 1637 | 1645 | 1645 |
| HVX per level | 0 | 0 | 0 | 380 | 471 | 513 | 519 | 519 | 590 | 597 |

The HVX audit checks 597 encodings against all ten revisions, including
the pre-HVX profiles. It supplies a temporary VMEM input to histograms
and uses ordinary even-first offset pairs, so the companion and operand
order work on earlier revisions. A gather always has a consuming store
in this sweep. Each available packet must complete on the direct CPU
and enter native code once at each optimization level when enabled.

On V68 and V69 the three remaining samples are the runtime exit
`J2_trap0` and the V73 encodings `J2_callrh` and `J2_jumprh`. On older
profiles the census also accounts for the four old-predicate branch
hints that execute as ordinary branches before V60. These numbers measure
one legal operand selection per available encoding. Differential and
fault tests exercise additional operands and compare independent results.

## Known limitations and non-claims

- The CLI runs Comet with a single HVM virtual processor. Clusters are available to Rust callers. Linux requires board glue for the UART and the contiguous memory map.
- The public ISA selector stops at `v69`; later-revision prose must be reconciled before it becomes a public claim.
- QEMU is an implementation reference, not a formal specification.
- The harness compares an explicit projection of state, not every microarchitectural or unexported detail.
- Packet and memory behavior require combination tests; isolated opcode reachability is insufficient.
- A complete generated opcode inventory, a successful differential corpus, and a supported public ISA revision are three distinct claims.
