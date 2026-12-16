# Hardware Guest delivery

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

These tests exercise software requests and register-supplied IDs.
External interrupt sources still need a device controller.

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
