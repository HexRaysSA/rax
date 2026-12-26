[← Documentation home](../../../README.md)

# Hardware Guest delivery and cache maintenance

The `monitor` board starts in Monitor mode. Firmware sets CCR, GEVB and
SSR before transferring control to Guest or User code. This path is
independent of the [Comet HVM services](README.md). GEVB and EVB are
aligned to 256 bytes. Each vector occupies one 4-byte instruction.

## Selecting a handler

For synchronous events only User and Guest execution can enter a
Guest handler directly. The exception class selects the enable bit. A trap immediate that
happens to equal a fault code retains the trap's routing.

| Event | Enable | Guest PC | Saved GELR |
| --- | --- | --- | --- |
| `trap0` | CCR.GTE, bit 25 | GEVB + 0x20 | Following packet |
| Precise fault with cause 0x10–0x2f, 0x72–0x75 or 0x79 | CCR.GEE, bit 26 | GEVB + 0x08 | Faulting packet |
| Enabled FP exception | CCR.GEE | GEVB + 0x2c | Final encoded word of the retired packet |
| Single-step debug | CCR.GEE | GEVB + 0x30 | Resolved next PC after retirement |

Instruction and data TLB misses with causes 0x60–0x62, 0x70 and 0x71
use the Monitor handler. Monitor entry also handles double exceptions
and imprecise multiple TLB matches. An actual `trap1` exception always
uses EVB. Firmware can enable four virtual services that complete before
exception entry.

On direct delivery the CPU preserves SSR.UM, sets SSR.GM, writes
SSR.CAUSE, clears SSR.SS and CCR.GIE and leaves SSR.EX clear. GSR
records the cause in bits 15–0 and the previous User, interrupt-enable
and single-step state in bits 31, 30 and 29. A data fault also saves
the selected bad address in GBADVA. The Monitor ELR and GOSP survive
the transition. The pending load-linked reservation ends on event entry.

## Interrupt delivery

Interrupts use the same arbitration for both destinations. With
SYSCFG.GIE and SSR.IE set and SSR.EX clear, the lowest pending line
outside IMASK and IAD wins. Delivery clears its pending bit and sets
its IAD bit before selecting a vector. It does not retire an instruction.

With CCR.GIE (bit 24) and the matching vector bit set, three lines
use the shared entry at GEVB + 0x40. Otherwise the CPU enters EVB at
index `16 + line`. Firmware can raise these lines with `swi`.

| Line | Vector bit | GSR.CAUSE | SSR.CAUSE |
| ---: | --- | --- | --- |
| 3 | CCR.VV1, bit 29 | S21 bits 25–16 | 0xc3 |
| 4 | CCR.VV2, bit 30 | S22 bits 9–0 | 0xc4 |
| 5 | CCR.VV3, bit 31 | S22 bits 25–16 | 0xc5 |

The [V68N interrupt path](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/hex_interrupts.c#L283-L388)
saves the interrupted PC in GELR and preserves ELR and GBADVA. CCR.GIE
and SSR.SS move to GSR and clear. The CPU sets SSR.GM while preserving
SSR.UM. Consequently firmware that enables the vector in Monitor mode
reaches GEVB with Monitor privilege. A second eligible interrupt can
enter the Monitor before the first Guest handler packet executes.

## Timer and interrupt controller

The Monitor board and `HexagonCore` use the V66G device map for V66
and V67, and the V68N map for V68 and V69. Standalone
`HexagonHardware::new` and `HexagonVcpu::new_hardware` retain the
simulator profile without these peripherals. The device map comes from
[QEMU's Hexagon subsystem](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/hw/hexagon/hex-subsys.c)
and its [V68N configuration](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/hw/hexagon/machine_cfg_v68n_1024.h.inc).

| Physical byte address | Size | Function |
| --- | ---: | --- |
| `0xfc90_0000` | 4 KiB | Timer frequency, frame discovery and access masks |
| `0xfc91_0000` | 4 KiB | L2VIC, 1024 interrupt sources |
| `0xfc92_1000` | 12 KiB | Three 4 KiB timer frames |
| `0xd81e_0000` | 64 KiB | Fast enable, disable and software post at offset zero |

The [timer](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/hw/timer/qct-qtimer.c)
starts at 19.2 MHz. Each retired packet accounts for 3 cycles of a
600 MHz processor, or 19,200,000 × 3 / 600,000,000 = 12/125 of a timer tick.
RAX accumulates the remainder, including across frequency changes, and
wraps the counter modulo 2⁵⁶. This is a deterministic board timing model.
QEMU uses virtual nanoseconds. S57:56, C31:30 and the three physical
counter views share the same count. TVAL adds a signed 32-bit delta.
The comparator uses a signed 56-bit difference. EN and IMASK gate each
output. If every running thread enters WAIT, a poll can advance time to
an eligible deadline without retiring another packet.

Frames 0, 1 and 2 drive [L2VIC](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/hw/intc/hex-l2vic.c)
sources 2, 3 and 4. The lowest enabled pending source wins. One active
source blocks further delivery until a matching clear or acknowledgement.
Edge-triggered sources automatically disable on delivery. A software post
only sets edge-triggered pending bits. Each source selects a VID group
from 0 through 3, which updates the corresponding ten-bit field in S21
or S22 and asserts processor input 2 through 5. CIAD acknowledges a group
only when it clears that input's previously set IAD bit.

Port selection uses the full translated 36-bit physical address. Registers
use little-endian 32-bit words. The board reports cause `0x01` for a
disallowed bus access and `0x26` for vector access. This choice of bus
cause is a RAX model decision. An ICINVA operand checks translation
without accessing the device. Port writes retire with the packet.
A later fault cancels them, and a `:mem_noshuf` load observes the
register's masked result.

Checkpoint `RAXHS012` retains timer phase, compare and access registers,
interrupt masks, routes, pending and active state. A suspended shared
packet also saves its issue-time view. Earlier formats restore the
integral count with reset peripherals and zero phase. Restore rejects a
legacy RAM store that would become a device write or a peripheral image
on a destination without those devices.

## Thread control

See [V68 PRM, System instructions](80-N2040-46_REV_B_Hexagon_V68_Programmers_Reference_Manual.txt#L81394-L83790)
and V69 PRM pp. 335–336, 339, 341–342 and 348.

Use `--hexagon-board monitor --vcpus N` to configure one processor.
Thread 0 starts at the firmware entry. The remaining threads start
stopped. The V68 and V69 board limit of six threads comes from the
[V68N configuration](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/hw/hexagon/machine_cfg_v68n_1024.h.inc#L29).
Earlier selectors use the four-thread
[V66G configuration](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/hw/hexagon/machine_cfg_v66g_1024.h.inc).
These limits select board profiles. They do not establish the topology
of every physical implementation of those ISA revisions.

Each thread has its own GPRs, scalar predicates, DMA engine, guest
registers and S0 through S15, including HTID in S8. S16 and above,
the JTLB, hardware locks, [vector files](#hvx-contexts), instruction cache
and tag arrays are shared.
See the [system register boundary](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/hex_regs.h#L152).
The VM rotates through the configured threads. Issue is serialized.
With native code a thread has the core for up to 4,096 packets in
[regions](README.md#native-regions), or until 16 of them needed the vCPU.
A device exit releases the core until the suspended packet resumes.
Shared clock and cache progress is deterministic, without a cycle-accurate
model of simultaneous issue. A thread can address another thread's
IMASK and STID.PRIO through the dedicated SYSTEM instructions.

For direct and JIT execution, create one `HexagonCore::new(isa, N)` and
call `vcpu(id, ram.clone(), endian)` once per ID with one RAM allocation.
`hardware()` returns the last local projection. `hardware_snapshot()`
also observes changes published by peers. For SMIR set each context's
`hardware` to `Some(core.hardware(id)?)` and `core` to
`Some(core.clone().into())`. The SMIR context stores the shared model type,
`rax_model_hexagon::HexagonCore`. A block reserves the core during
execution. Reentry from memory callbacks is rejected without holding a
mutex across the callback.

MODECTL bit `t` enables thread `t` and bit `16 + t` indicates Wait mode. `stop(Rs)` and `wait(Rs)` are solo
slot 3 Monitor operations. Their encoded Rs fields are unused. Both
retire once. Subsequent steps return `Hlt` without fetching, advancing
the PC or charging packets. The architectural state is available through
`HexagonHardware::thread_state()`. An ordinary VM batch yield does not
change it.

* WAIT saves the following PC. `VCpu::wake` resumes a waiting thread.
  A deliverable interrupt clears Wait before entering the handler.
  RTE therefore resumes ordinary execution. The V62 manual explicitly
  specifies WAIT. LLVM 22 requires V65 to assemble the mnemonic.
  RAX accepts the documented form from V62. Earlier public manuals
  mention Wait cycles without establishing this encoding.
* STOP powers off the thread. Ordinary wakeups and interrupts have no
  effect. RAX retains registers until reset, although the architecture
  permits the contents to be lost. `start_hardware_thread()` clears
  SSR, enables the thread and transfers control to EVB.
* `start`, `resume` and `nmi` select each thread whose bit is set in Rs.
  Unimplemented bits have no recipients. START latches EVB at retirement.
  A target finishes pending device I/O before taking a redirect. A stale
  SMIR block returns the new PC without retiring. START applies the reset
  even when selected by the issuing thread, following the [V69 START
  description](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=341).
  The [upstream simulator](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/cpu_helper.c#L402-L420)
  excludes the issuing thread. Self-reset still needs a hardware comparison.
* NMI enters EVB + 4 with cause 0x43, irrespective of interrupt masks.
  For an executing thread, the [upstream imprecise event handler](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/hexswi.c#L1067-L1094)
  saves the PC at delivery plus four bytes. A waiting thread retains
  its resume PC. EX set at entry produces a double exception at EVB + 8.
  The September simulator ignores self-NMI. These PC rules are checked
  on the upstream V68 model and remain unverified on silicon.

`post_hardware_interrupt` latches even a masked request.
`VCpu::inject_interrupt` accepts a line only when delivery is enabled.
`post_hardware_nmi` and reset act immediately at a packet boundary.
These host requests return false during suspended device I/O.
Complete that packet before retrying.

Without attached peripherals, live vector files, tag rows or a pending L2
completion, a single waiting or stopped CPU uses checkpoint version
`RAXHS007`. It carries the complete HS006 register and cache image,
including empty arrays. Restore requires Monitor privilege, a valid MODECTL, a supported Wait
revision and no suspended I/O. Running threads retain their previous
wire versions. With multiple threads each `RAXHS010` record carries
the complete shared file, topology, queued resets, NMIs, lock requests,
pending TLB misses, masks, priorities and interrupt eligibility. For an unfinished I/O packet, a separate copy of
the entry system registers, thread state and translations keeps the old
operands and clock values stable across peer updates. Restore validates
all thread identities, checks the private register views against the
shared file and requires identical shared state before publishing any CPU
or RAM.
A single-thread restore cannot overwrite a live peer's shared state.

The system differential runs the same two-thread firmware in upstream
QEMU and RAX. The supervisor reads MODECTL while the worker waits,
resumes the worker and reads its RAM result after STOP. Both engines
must produce `0x00020003`, `0x00000003` and `0x00000001` in order.

## Vector tightly coupled memory

The attached Monitor boards use the following physical byte ranges.
Configuration offsets are relative to `CFGBASE << 16`. Offset `0x38`
gives the base in 64 KiB units, `0x3c` the size in KiB and `0xb0` the
board's bank width field.

| Selectors | Board profile | Physical bytes, inclusive | Size | Bank width field |
|---|---|---|---:|---|
| V66, V67 | [V66G_1024](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/hw/hexagon/machine_cfg_v66g_1024.h.inc) | `0xd8200000..0xd823ffff` | 256 KiB | `0` |
| V68, V69 | [V68N_1024](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/hw/hexagon/machine_cfg_v68n_1024.h.inc) | `0xd8400000..0xd87fffff` | 4 MiB | `0x1f1f1f1f` |

VTCM size is implementation-defined ([V69 HVX §3.2](hexagon_v69_hvx.txt)).
V67 and V69 reuse the preceding board profile. Earlier selectors and
standalone hardware report zero for these fields.

The VM uses its physical RAM backing for this bank. A complete snapshot
bundle preserves it beyond the reported low RAM prefix. For embedded
cores, `HexagonCore::vcpu` allocates a missing bank once and shares it
among all threads. A complete mapping in the caller's RAM is reused.
Partial overlap fails before the thread ID is taken. Provide the full
mapping to inspect or snapshot it from outside the core. A custom SMIR
memory backend supplies the interval from `HexagonHardware::vtcm_range()`
alongside its other guest RAM.

### Access checks

The direct CPU, native memory callbacks and SMIR interpreter classify
the full physical address after translation and permission checks.
An aligned VMEM transfer can use ordinary RAM or VTCM. VMEMU may cross a
page boundary within either kind of memory. A transfer spanning both kinds
faults on the first byte in the second page and discards the packet's
earlier effects. A page mapping VTCM must fit within the bank size.

[HVX §§3.2–3.4](hexagon_v69_hvx.txt) also require an active MMU for HVX
memory instructions. Scatter and gather regions, including the destination
of the paired gather store, must be in VTCM. The region check precedes
the per-lane mask. A false scalar predicate suppresses the transfer.
Standalone Monitor hardware has no local bank. The flat and Comet
execution modes retain their existing logical memory models.

The boards deliver a precise VMEM address error (`0x26`) for invalid
vector accesses. They reject instruction fetches and locked transactions
to VTCM and reject `memw_phys` reads when more than one thread is active.
A store-conditional whose reservation check rules out a memory access
still fails without translating its address. Cache address probes do
not fetch instructions.

The following choices are board assumptions. Invalid physical scalar
and instruction accesses raise a bus error (`0x01`). The saved address is
the virtual byte that failed, or the physical byte for a bypass read.
Started threads count as active until stopped, including while waiting.
The HVX fuse is enabled and all VTCM banks stay powered. The public HVX
manual lists the invalid requests but does not specify those scalar
syndromes or model a board's power controller.

### Memory copy

`memcpy(Rs,Rt,Mu)` is a solo packet on V66–V69 cores with VTCM. It
copies `Mu + 1` bytes from Rt to Rs. Both addresses and the byte count
must be multiples of the 128-byte L2 line. Each buffer must fit in one
translation. Normal read and write permissions apply. RAX snapshots
the entire source in RAM before committing the destination, without
allocating cache lines or changing the byte order.

The [V67 manual, p. 256](https://docs.qualcomm.com/bundle/publicresource/80-N2040-45_REV_B_Qualcomm_Hexagon_V67_Programmers_Reference_Manual_.pdf#page=256)
requires both buffers in VTCM. The [V69 manual, p. 236](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=236)
requires an AXI source and a VTCM destination. The V66G profile uses
the V67 rule for V66 and V67. The V68N profile uses the V69 rule for
V68 and V69. The V66 and V68 source rules remain assumptions.

The board permits the instruction at every privilege level with the
MMU enabled. It checks the source first and uses cause `0x26` for
invalid buffer kinds, page crossings and misalignment. The manuals
leave misalignment undefined. A core without VTCM reports `0x15`.
LLVM provides independent encoding and packet checks. Neither pinned
QEMU system emulator implements this transfer.

## HVX contexts

The Monitor uses four 128-byte vector contexts on V60 through V69.
Each holds 32 V registers and four 128-bit Q registers. Context count
is implementation-defined. This profile follows the
[V68N configuration](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/hw/hexagon/machine_cfg_v68n_1024.h.inc#L23-L24).
It does not model the 64-byte mode of earlier HVX implementations.

SSR.XA (bits 29–27) selects the file for a hardware thread. The V69 HVX
manual §1.2.2 assigns encodings 4 through 7 to contexts 0 through 3.
The V68N and Qualcomm simulators also accept 0 through 3 as aliases.
RAX preserves all three bits on readback and implements the same
[selection rule](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/cpu_helper.c#L123-L219).
START clears SSR and selects context zero. An assignment change leaves
the previous file intact, so another thread can take it over.

SSR.XE (bit 31) enables HVX issue. With XE clear a valid HVX packet
raises cause `0x16` at its start PC, including a predicated-off VMEM
operation. Invalid packets take precedence (V69 PRM Table 8-15).
The gate precedes speculative vector loads and native entry. A packet
that writes SSR reads and commits its vector operands using the entry
assignment. The following packet uses the new assignment.

`get_state` projects the selected file. `set_state` and `update_state`
publish edits to that file. A suspended device access retains the entry
projection until retirement. The core preserves concurrent changes to
untouched registers, even when a packet writes its original value back
to a different register. Checkpoint version `RAXHS011` adds the shared
files to the Monitor image. Restore checks the selected projection when
there is no pending peer-visible device transaction.

## Thread priority

On V66 through V69, `setprio(Pt,Rs)` uses the selector and value from
packet entry. Bits 7–0 of Rs replace bits 23–16 of the selected thread's STID.
The software thread ID in bits 7–0 is unchanged. Results for selectors
outside the implemented thread set are undefined in the architecture.
RAX leaves STID unchanged in that case. GETIMASK and SETIMASK also
select a thread by ID. IASSIGNR gathers one IMASK bit from each thread,
and IASSIGNW changes that bit across the whole core. A set bit masks
delivery. The bank includes stopped threads. Absent IDs contribute zero.

With SCHEDCFG.EN (bit 8) clear, the first eligible thread to reach a
packet boundary can accept a pending line. When enabled, RAX follows
[upstream interrupt steering](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/hex_interrupts.c#L218-L251)
and gives the largest numeric STID.PRIO first choice for each line.
A masked, stopped, exception-active or interrupt-disabled peer cannot
win. A thread waiting to acquire a hardware lock is also excluded.
Equal priorities use issue order. The upstream differential checks
both priority orders, a disabled worker and a masked worker. The
physical tie breaker and SCHEDCFG.INTNO behavior remain unverified.

The V66 through V69 manuals permit memory companions for this slot 3
operation. The update remains private while the packet is waiting for
device I/O. Restoring a suspended packet recomputes the same priority
from its entry registers even when the load overwrites Rs. The
`monitor::thread_priority_and_software_id` differential test compares 28
defined cases against each pinned system simulator. Two-thread firmware
also sets priority while the target waits, checks assignment of line 31
and verifies that a local S10 write preserves that line on wakeup.

## Virtual services

[The V69 instruction description](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=366)
defines the four virtual forms of `trap1(Rx,#n)`. The
[system execution rules](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/sys_macros.h#L82-L110)
enable them in Guest mode with CCR.GRE (bit 27) set from V65 onward.
Through V62 the immediate-only form always enters the Monitor.

| n | Service | Effect |
| ---: | --- | --- |
| 1 | VMRTE | Restore mode, single-step and CCR.GIE from GSR. Resume at GELR with bits 1–0 clear. |
| 3 | VMSETIE | Exchange Rx bit 0 with CCR.GIE. Rx receives the prior enable as 0 or 1. |
| 4 | VMGETIE | Copy CCR.GIE to Rx as 0 or 1. |
| 6 | VMSPSWAP | Exchange Rx with GOSP if GSR.UM is set. |

VMRTE consumes GSR bit 28. The public targets end at V69. Upstream
[checks control-flow integrity starting at V83](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/translate.c#L535-L555).
It can still copy a firmware-supplied bit 28 into SSR bit 15 on the
next exception at V68. RAX keeps that reserved SSR bit clear.

## Floating-point event PC

The packet commits its results before raising cause `0xbf`. The
[hardware event frame](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/translate.c#L1358-L1373)
saves the address of the last encoded word, including for a taken branch.
For a packet of *n* words, that address is the packet PC plus
`4 × (n − 1)` bytes modulo 2³². A duplex counts as one word and an
extender adds one word. Advancing ELR or GELR by 4 bytes resumes at the
sequential successor. The flat exit and built-in HVM keep their own
successor-PC contracts.

## Hardware single-step

SSR.SS (bit 30) selects a debug exception after a User or Guest packet
retires. Cause `0x80` uses vector 12. The saved return address follows
the actual branch, including a taken predicate computed in that packet.
An outstanding device request delays the event until the same packet
finishes. A Monitor handler retains the interrupted SS bit. A Guest
handler saves it in GSR.SS (bit 29) and runs with SSR.SS clear. Both
RTE and VMRTE resume stepping with the next packet.

A precise fault cancels the packet. A trap that enters a handler and
an already pending floating-point trap also take precedence over the
post-retirement step. The [system emulator checks pending exceptions](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/translate.c#L1493)
before [issuing the debug event](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/translate.c#L187-L222).
VMSETIE, VMGETIE and VMSPSWAP complete as ordinary stepped packets.
The host debugger retains its own independent stepping control.

## DMA configuration

The four Monitor instructions `dmcfgrd`, `dmcfgwr`, `dmsyncht` and
`dmtlbsynch` issue alone in slot 0 from V68. The instruction table in
[upstream QEMU](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/tag_rev_info.c.inc#L579-L588)
provides the revision boundary. The [V68 synchronization entry](80-N2040-46_REV_B_Hexagon_V68_Programmers_Reference_Manual.txt#L86209)
specifies DM0 as the result. The control file is private to the executing
thread. A software write publishes at retirement, so a failed packet
cannot alter the engine.

| Selector | Read | Write |
| --- | --- | --- |
| DM0 | Current engine state, initially zero | Ignored |
| DM1 | Zero | Ignored |
| DM2 | Control and outstanding transfer limits | Board mask `0xffff_037b` |
| DM4 | Captured error syndrome, initially zero | Zero clears the capture |
| Other | Zero | Ignored |

The [Qualcomm firmware checks](https://github.com/qualcomm/qemu-hexagon-testing/blob/498c1e855439fcee8474f52cc4526e0fa2af48d9/hexagon-arch-tests/src/bin/test_dma.rs#L695-L735)
specify a nonzero DM2 readback pattern and idle register values. Their
reset assertion applies to a later DMA version. RAX uses a reset value
of `0x40` for priority inheritance and implements the transaction
controls exercised by those tests. The reset value and exact reserved
bit mask for V68 and V69 still require independent confirmation. Both
[pinned translators](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/gen_tcg.h#L1459-L1486)
return zero for the DMA read operations. The differential tests use
idle values and privilege exceptions. They cannot validate the writable
fields.

`HexagonVcpu::dma()` and `HexagonRegState::dma` expose the same
per-context register model. A nondefault DM2 value by itself selects the
`RAXHD001` envelope, followed by the 32-bit little-endian DM2 and
one ordinary Monitor record. Nested envelopes, redundant reset state,
reserved bits, a wrong profile and a pre-V68 destination are rejected
before restoring any state. A legacy record starts with reset controls.

### User DMA

`dmstart`, `dmlink`, `dmresume`, `dmpause`, `dmpoll` and `dmwait` issue
alone in slot 0 on V68 and V69. Configuration word `0x68` reports
version 1. [Qualcomm's firmware](https://github.com/qualcomm/qemu-hexagon-testing/blob/498c1e855439fcee8474f52cc4526e0fa2af48d9/hexagon-arch-tests/src/bin/test_dma.rs#L1629-L1655)
identifies version 1 on V68. The [V68N board definition](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/hw/hexagon/machine_cfg_v68n_1024.h.inc#L37)
and a differential physical read agree. V69 uses the same profile
pending an independent version readback.

Each descriptor starts with a 32-bit next pointer, flags, source and
destination, in the guest byte order. Payload bytes retain their order.

| Record | Layout | Copy |
| --- | --- | --- |
| 16 bytes, aligned to 16 bytes | Size bits 25–24 are zero | Flags bits 23–0 give the byte count |
| 32 bytes, aligned to 32 bytes | Size bits 25–24 are one, Type 0 with zero attributes and offsets | Word 5 gives height and width, word 6 gives destination and source strides, high half first |

The engine processes descriptors in list order, including ordered
dependencies. Bypass flags share the backing RAM view. The link store
participates in the CPU packet transaction. The engine samples the
next pointer as it finishes the current record and writes DONE (bit 31)
only after every payload store completes. A completed tail can also
be extended after the engine goes idle. Invalid sizes, alignment,
unsupported layouts and rectangles wider than either stride stop the
engine. DM0 retains the descriptor address and error state 2. DM4 bit 0
stays set until cleared separately. DM2 bit 9 enables a single exception
with cause `0x28` on a reporting command. Pausing an error returns its
saved DM0, which can later be restored with `dmresume`.

All accesses use User permissions, even from Monitor code. Descriptors
need read and write, sources need read and destinations need write.
The engine retries blocked translations, preserving completed bytes.
`dmwait` and `dmpoll` report the failing virtual address and access.
Each successful physical write invalidates overlapping reservations.
Device transfers and later DMA versions are outside this RAM model.

Progress is deterministic. A row fragment has up to 256 bytes and does not
cross a 4 KiB page on either side. The engine copies the first fragment of a
descriptor in front of the next packet. After that it copies up to 64
fragments in front of every packet whose number in the thread is a multiple of
64, so that [native regions](README.md#native-regions) can run in between. A
descriptor that cannot start, because one of its translations is missing, is
tried again in front of the same packets.
Poll can advance another fragment. A wait drains up to 1,024
fragments per interpreter call and retries at the same PC if still busy.
Pause finishes a partially copied descriptor before returning the next
pointer. These scheduling choices, zero-length behavior, rejection of
already completed descriptors and the treatment of nonzero reserved
fields are model assumptions. The two QEMU oracles stub data transfers.

A busy engine, error or captured syndrome uses `RAXHD002`, followed by
five little-endian 32-bit values and one ordinary CPU record. The values
are DM2, DM0, DM4, bytes already copied within the descriptor (excluding
stride padding) and 1 for a pending exception, 2 for a descriptor that could
not start yet, or 0. Only a Monitor image can carry a nondefault DM2. The ordinary image retains its own HVM, hardware
or flat profile and still undergoes all existing restore checks.

## Instruction cache address maintenance

`icinva(Rs)` is a solo instruction available in all modes.
[V69 PRM pp. 129, 326 and 358](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf)
defines the translation check. A hardware JTLB miss enters vector 4 with
cause `0x62`, the packet PC in ELR and the complete unaligned operand in
BADVA. Execute or user permission denial silently cancels invalidation.
An allowed translation can refer to a physical address outside RAM.
No data is loaded from that address. An overlapping translation raises
the ordinary imprecise multiple-match event after retirement.

The CPU serializes successful invalidation and evicts every translated
packet containing a word with the same VA bits 11 through 5. This covers
a packet crossing a 32-byte line and aliases on other pages. It leaves
unrelated translations and the active floating-point enable mask intact.
Comet clients use the HVM execute check. A denied access cancels the
operation, while an unreadable page-table descriptor still causes a
machine check. The flat CPU has no translation permissions to check.

The [pinned system emulator](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/imported/macros.def#L1971-L1974)
has an empty `fICINVA` body. The `hardware::mmu::icinva` and
`hvm_memory::icinva` tests therefore use explicit fault frames and cache
hit counts as their checks.

## Instruction fetch

On the Monitor board, [SYSCFG.ICEN](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/reg_fields_def.h.inc)
enables 32-byte instruction fills. Fetch checks alignment and JTLB
permissions before looking up a word, including on hits. An untranslated
address uses the board's global cacheable mapping. With MMUEN set,
the board caches policies 0, 1, 5 and 7 and bypasses the array for
devices, uncached pages and reserved policies. These choices follow
[V69 §5.10](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=89) and the attribute
numbers in [HVM Table 9-5](https://docs.qualcomm.com/doc/80-NB419-3/80-NB419-3_REV_A_Hexagon_Virtual_Machine_Specification___.pdf#page=37).
A short backing region that contains the demanded word can still
serve it without a fill. A completed fetch survives a later packet
exception.

The V62 and V69 tag formats use the virtual page and either a global
match or the current ASID. The V65–V68 manuals describe narrower tag
ports. On this board those ports expose physical bits above the set.
The CPU retains each filled line's complete 36-bit physical origin so
a truncated tag cannot produce a false hit. The first unreserved
invalid way is preferred, followed by the first unreserved way. A set
with all ways reserved bypasses on a miss. These are board choices.
The pinned system emulators do not supply nonzero tag readback.

Changing RAM does not overwrite a resident instruction. Invalidate
the line to expose the new bytes. A native packet is selected using
the fetched words. The lifter stores the packet image and revision in
`OpKind::HexagonEncodedCommit`. The interpreter checks all words before
issuing the packet when ICEN is set. A stale block exits as unsupported
at the packet PC, before any register, store or counter update. A caller
can use `HexagonHardware::cached_instruction_word` to obtain the visible
word on a hit. It returns `None` on a miss or denied access. A memory
backend supplies a side-effect-free `SmirMemory::hexagon_instruction_bytes`
for fills. The older hand-built commit variants remain usable with
ICEN clear.

## Indexed data and L2 cache operations

The Monitor ports `dctagr`, `dctagw`, `dccleanidx`, `dcinvidx` and
`dccleaninvidx` select L1 data tags. Their L2 counterparts operate on a
separate array. These slot 0 operations consume old register values and
never translate the selector. Writes require a solo packet. Reads and
maintenance allow ALU and non-floating-point XTYPE companions. A packet
fault cancels the update.

The [L1 selector](80-N2040-46_REV_B_Hexagon_V68_Programmers_Reference_Manual.txt#L77975)
uses Rs[11:5] and way Rs[2:0] on V62 and V65. The board assumes this
layout for V4 through V60 as well. V66 and later use Rs[10:5] and
way Rs[1:0]. The diagnostic port carries the tag in bits 23:0 and state
in bits 30:29. V62 and V65 distinguish the two clean encodings on read.
The newer write-through profile maps 0b11 to 0b01 as specified for V68
and V69. The same mapping for V66 and V67 is a board choice.

The unsegmented L2 has 1,048,576 bytes / (8 ways × 128 bytes) = 1,024
sets. [Tag reads and writes](80-N2040-46_REV_B_Hexagon_V68_Programmers_Reference_Manual.txt#L80986)
use Rs[31:8] and Rs[7:0]. The manuals leave nonexistent entries undefined.
RAX reads zero and discards writes to those entries. [Maintenance by
index](80-N2040-46_REV_B_Hexagon_V68_Programmers_Reference_Manual.txt#L79920)
uses Rs[17:8] and Rs[2:0]. Tag bits 31:30 carry attributes, 28:8 hold
PA[35:15], 4 and 3 hold lock and reserve, and 2:0 hold state. Cleaning
changes dirty state 6 to clean state 4. Invalidation clears the state
field while retaining the other visible bits. This applies to global
kills as well.

Ordinary loads and stores still use coherent RAM without allocating data
tags. These ports model explicit tag state. Both pinned system simulators
return zero even after nonzero writes. The differential tests check reset
and zero-valued maintenance on both. Nonzero tests use the bit fields in
the [V69 PRM, pp. 315, 328 and 332](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf)
and the revision-specific layouts above.

A single thread without attached peripherals or live vector files, and
with L2GCA clear, uses `RAXHS008` when either array contains nonzero
entries. It stores the full hardware state, including idle mode and
instruction fetch origins. The later formats carry the same arrays. A
V66–V69 Monitor board always writes `RAXHS012`.

In `RAXHS008`, two row counts of 64 bits each precede their respective
arrays, L1 then L2. Each row has a 16-bit set × ways + way key and a 32-bit port value.
Restore requires strictly increasing keys within the array, in-range
selectors and canonical nonzero values. Earlier versions supply empty
arrays.

## L2 locks by address

`Pd=l2locka(Rs)` and `l2unlocka(Rs)` are Monitor instructions in
slot 0. Both allow ALU and non-floating-point XTYPE companions. Pd is
a late, exclusive result. Another slot may read the packet's old Pd.
It cannot use Pd.new or contribute a second write to Pd. The
[V68 instruction description](80-N2040-46_REV_B_Hexagon_V68_Programmers_Reference_Manual.txt#L80739)
agrees with V62 and [V69 p. 331](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf).
As with global L2 operations, availability before V62 is provisional.

The board translates the byte address with the packet-entry JTLB.
PA[16:7] selects one of 1,024 sets. A valid entry with matching
PA[35:15] identifies the line. A lock hit returns 0xff and preserves
the existing state and attributes. An unlock hit clears only the lock
bit. An unlock miss has no effect.

On a lock miss, the board selects the lowest numbered available invalid
way, then the lowest numbered replaceable valid way. It excludes locked
and reserved ways. The new row is clean and locked. If all ways are
unavailable, Pd receives zero. The model introduces no transient
failures. A coherent fill updates the diagnostic row without an extra
architectural data read or MMIO callback. Data remains in backing RAM.
This policy does not model external fill traffic or its timing.

RAX treats a missing translation as a data read miss (0x70) and cancels
all peer effects. This choice follows the allocating fetch and the
general address rules. Neither system simulator translates this address.
[Upstream's lock and unlock implementations](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/sys_macros.h#L129-L135)
always report lock success and discard unlock. The differential tests
compare successful predicates and companion results on both targets
and check privilege entry on upstream. Separate tests cover exhaustion,
JTLB misses, repeated hits, duplicate mappings and physical bit 35.

## Global L2 maintenance

`l2gclean`, `l2gcleaninv`, `l2gunlock` and `l2kill` issue alone in
slot 0 and require Monitor privilege. Clean changes state 6 to state 4.
Clean-and-invalidate and kill clear the state field. Unlock clears only
bit 4. Each visits all populated ways, including locked lines. The
first two operations also accept an even-aligned GPR pair.

For a 128-byte line, the low seven address bits select a byte. Set
bits 7:5 therefore supply PA[14:12]. Concatenating the diagnostic tag's
PA[35:15] with those three bits yields the 24-bit physical page number.
The ranged operations visit a line when
`(page & Rtt[23:0]) == Rtt[55:32]`. A match bit outside the mask
prevents all matches. Neither operand undergoes virtual translation.
The [V68 global instruction table](80-N2040-46_REV_B_Hexagon_V68_Programmers_Reference_Manual.txt#L80215)
and [V69 PRM, pp. 329–330](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf)
agree with V62. Support before V62 is provisional. The earlier User
manuals do not establish which Monitor instructions are present.

The board publishes the coherent tag changes at retirement and keeps
[SYSCFG.L2GCA, bit 31](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/reg_fields_def.h.inc#L94)
set through the next packet's register reads. The next retirement clears
the bit unless it launches another global operation. The manuals specify
background processing without a fixed latency. One packet is the board's
timing model. Both pinned system simulators return zero immediately.
The differential test therefore checks completion after a synchronization
packet and the preservation of both source registers.

A checkpoint of a single thread without attached peripherals or live
vector files uses `RAXHS009` while L2GCA is set. It has the full HS008
layout, even with no tag rows. The later formats keep L2GCA in their own
system register image. The bit records an outstanding
completion indication. Restore never issues the operation a second time.
Older versions require L2GCA to be clear.

## Indexed instruction cache operations

The Monitor board selects 32 KiB of instruction storage with 32-byte
lines. Each line contains eight words. `ictagr`, `ictagw`, `icdatar`,
`icdataw` and `icinvidx` take a register selector in slot 2 and issue
alone. They require Monitor privilege and never translate the selector.
The board implements the ECC data-write port starting at V66.

The table lists the inclusive Rs bit ranges used by the board. The
lowest one or two Rs bits select a way, and Rs[4:2] selects a data word.
The read and write ports have different widths on some revisions.

| Revision | Ways | Tag read / write set | Data set | Invalidate index |
|---|---:|---|---|---|
| V4, V5, V55, V60, V62 | 2 | 13:5 / 13:5 | 13:5 | 13:5 |
| V65 | 4 | 12:5 / 12:5 | 11:5 | 12:5 |
| V66 | 4 | 12:5 / 12:5 | 9:5 | 13:6 |
| V67, V68 | 2 | 12:5 / 13:5 | 13:5 | 13:6 |
| V69 | 4 | 12:5 / 12:5 | 12:5 | 12:5 |

These choices use the supervisor and single-thread maintenance tables
in the V62 (80-N2040-36 C), V65 (80-N2040-39 A), V66 (80-N2040-42 A),
[V67](https://docs.qualcomm.com/doc/80-N2040-45/80-N2040-45.pdf), [V68](80-N2040-46_REV_B_Hexagon_V68_Programmers_Reference_Manual.txt)
and [V69](https://docs.qualcomm.com/doc/80-N2040-50/80-N2040-50_REV_AA_Qualcomm_Hexagon_V69_ProgrammerS_Reference_Manual.pdf#page=325)
programmer's reference manuals. V69 pp. 325–326 describe the four-way
geometry explicitly. Its p. 324 summary uses a different way count.
V4 through V60 provisionally use the V62 layout. The board treats the
V66 invalidation selector as an eight-bit set number. V67 and V68
invalidate both 32-byte lines selected by the same upper eight bits.

A tag write puts Rt[30] and Rt[31] into the valid and reserved bits,
read back as Rd[1] and Rd[0]. The V62 and V69 formats preserve G, ASID
and VA[31:12] in Rd[31:4]. V65 exposes 23 tag bits in Rd[31:9] even
though the write description gives 24 bits. V66 through V68 expose
the 21 supplied bits starting at Rd[10]. Unassigned bits read as zero.
Invalidation clears valid across the selected ways and preserves
the remaining tag fields and data. A tag or data write also evicts
matching native code.

`RAXHS005` and `RAXHS006` apply to a running single thread without
attached peripherals, live vector files, tag rows or a pending L2
completion. The later formats carry the array and its origins too.

An array containing only maintenance data uses `RAXHS005`. The HS004
prefix and G file are followed by a little-endian 64-bit count and up to
1,024 ordered 38-byte rows before the CPU payload. Each row holds a 16-bit set/way
selector, a 32-bit read-format tag and eight 32-bit data words. Zero
rows, duplicates, reserved bits and impossible selectors are rejected.
An empty array uses the previous wire formats.

`RAXHS006` extends the array with a 64-bit count and sorted pairs of
16-bit selectors and 64-bit physical line addresses. It is used while
origins are live or the array contains data outside the explicit write
port's reach. A selector must name a valid filled way. The origin must
be 32-byte aligned, fit in 36 bits and agree with the set and visible
tag. Invalidation removes its origin. Prior images load without origins.

Both pinned QEMU system builds return zero after nonzero writes to
these arrays. The differential program checks reset and register
preservation. The `hardware::icache` tests check nonzero readback,
invalidation, privilege, revision selection and checkpoint validation.

## Independent checks

The [reproduction commands](README.md) build both system emulators.
The September Qualcomm version clears SSR.UM on direct delivery and
routes User traps differently. Guest tests therefore use the corrected
[upstream event handler](https://github.com/qemu/qemu/blob/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon/hexswi.c#L764-L848)
on a one-thread V68N_1024 machine.

Each of the 48 Guest vector instructions encodes a distinct `trap1`
marker. The Monitor handler reads S and G state and emits 16 words, including IPENDAD and both VID registers.
The saved ELR and marker identify the Guest entry independently. The
test checks every packet on the way to the Monitor, including the
boundary at which native execution hands a VM operation to the CPU.
Separate fixed-word cases inspect state at GEVB before the marker runs.
They cover all 256 service numbers and exercise all 32 register selectors.
