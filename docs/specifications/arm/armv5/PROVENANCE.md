# ARMv4 / ARMv4T / ARMv5T / ARMv5TE / ARMv5TEJ & ARM926EJ-S Specification Provenance

## 1. Normative Primary Architecture References

This manifest records the authoritative architectural manuals and board specifications governing the pre-ARMv6 32-bit ARM implementation (`ARMv4`, `ARMv4T`, `ARMv5T`, `ARMv5TE`, `ARMv5TEJ`, `ARM926EJ-S`, `VFP9-S`, Intel `XScale`, and Wireless MMX `iwMMXt`/`iwMMXt2`) in `rax`.

| Domain | Canonical Title | Issuing Organization | Document ID / Revision | Key Architectural Scope |
|---|---|---|---|---|
| Base ISA & VMSAv4/v5 MMU | *ARM Architecture Reference Manual* (2nd Edition / ARMv5) | ARM Limited | ARM DDI 0100I (2005) | ARMv4, ARMv4T, ARMv5T, ARMv5TE, ARMv5TEJ A32 & Thumb-1 (T16) encodings; interworking rules (`BX` vs `BLX` vs `LDR pc`/`LDM {pc}`); pre-ARMv6 unaligned word rotation (`ROR (addr & 3) * 8`) and `SCTLR.A` alignment faults; VMSAv4/v5 MMU (FCSE, Coarse/Section/Fine L1 tables, Large/Small subpage `AP0..AP3`, 1 KiB Tiny pages, `SCTLR.S`/`R` protection); exception entry/return priorities. |
| ARM926EJ-S Core, CP15, TCM, CP14 | *ARM926EJ-S Technical Reference Manual* | ARM Limited | ARM DDI 0198E (r0p5) | `MIDR = 0x4106_9265`, `CTR = 0x1D11_2152`, `TCMTR`; `CP15 c1` `SCTLR.L4` (bit 15 disables ARMv5 load-to-PC interworking for ARMv4T compatibility); `CP15 c7` test-and-clean (`MRC p15, 0, r15, c7, c10, 3`) and test-clean-invalidate (`c7, c14, 3`) setting `CPSR.Z = 1` when clean; `CP15 c9, c1, 0/1` DTCM & ITCM region registers; `STR pc` / `STM {pc}` and register-shifted `R15` storing/reading `PC + 12`; CP14 Jazelle registers (`JIDR`, `JOSCR`, `JMCR`). See ARM DDI 0100I A2-64 and A4-21 for `JOSCR.CD`, `JOSCR.CV`, `JMCR.JE` and `BXJ`. |
| VFPv2 Coprocessor | *VFP9-S Vector Floating-Point Coprocessor Technical Reference Manual* | ARM Limited | ARM DDI 0274H (r1p2) | `FPSID = 0x4101_1090`, VFPv2 16x64-bit (`D0..D15`) / 32x32-bit (`S0..S31`) register bank, `FPEXC.EN` gating without ARMv6 `CPACR`, short-vector `LEN`/`STRIDE`, subnormal & bounce trap semantics. |
| Vectored Interrupt Controller | *PrimeCell Vectored Interrupt Controller (PL190) Technical Reference Manual* | ARM Limited | ARM DDI 0181E | 32-line IRQ/FIQ routing, 16 priority vectored slots (`VECTCNTL0..15`, `VECTADDR0..15`), `VECTADDR` (`0x30`) hardware priority daisy-chain/acknowledge, PrimeCell ID `0x0004_1190` / `0xB105_F00D`. |
| Dual Timer | *ARM Dual-Timer Module (SP804) Technical Reference Manual* | ARM Limited | ARM DDI 0271D | Dual 16/32-bit down-counters (`0x00`, `0x20`), free-running/periodic/one-shot modes, `/1`, `/16`, `/256` prescalers, PrimeCell ID `0x0014_1804`. |
| Real Time Clock | *ARM PrimeCell Real Time Clock (PL031) Technical Reference Manual* | ARM Limited | ARM DDI 0224B | 1 Hz `RTCDR`/`RTCMR`/`RTCLR`/`RTCCR` counter, match interrupt, PrimeCell ID `0x0004_1031`. |
| UART | *PrimeCell UART (PL011) Technical Reference Manual* | ARM Limited | ARM DDI 0183G | Serial TX/RX FIFOs, `UARTFR`, `UARTCR`, `UARTIMSC`/`UARTMIS`/`UARTICR`. |
| Versatile/PB Board | *RealView Versatile/PB926EJ-S User Guide* | ARM Limited | ARM DUI 0225D (HBI-0118) | Linux `MACH_TYPE = 387` (`0x183`); SDRAM `0x0000_0000`; `SYSREGS` `0x1000_0000` (`SYS_ID = 0x4100_7004`, `SYS_LOCK = 0xA05F`, `SYS_RESETCTL` `0x40`); `SIC` `0x1000_3000` -> VIC IRQ 31; `PL190` VIC `0x1014_0000`; `SP804` timers `0x101E_2000` (IRQ 4) & `0x101E_3000` (IRQ 5); `PL031` RTC `0x101E_8000` (IRQ 10); `PL011` UART0..2 `0x101F_1000..0x101F_3FFF` (IRQs 12..14). |
| Integrator/CP + CM926EJ-S | *Integrator/CP User Guide* & *Integrator/CM926EJ-S User Guide* | ARM Limited | ARM DUI 0159B & ARM DUI 0221B | Linux `MACH_TYPE = 275` (`0x113`); Core Module `0x1000_0000` (`CM_ID = 0x4113_9261`, `CM_CTRL` `REMAP` bit 2 switching `0x0000_0000` boot alias to SDRAM); triple counter-timers `0x1300_0000` (PIC IRQs 5, 6, 7); Primary Interrupt Controller `0x1400_0000`; `PL031` RTC `0x1500_0000` (IRQ 8); `PL011` UART0 `0x1600_0000` (IRQ 1) & UART1 `0x1700_0000` (IRQ 2). |
| Intel XScale & Wireless MMX | *Intel XScale Core Developer's Manual* & *Intel Wireless MMX Technology Developer Guide* | Intel Corporation / Marvell | 273473-002 & 251793-002 (iwMMXt / iwMMXt2) | `CP15 (15, 0, 1, 0)` `CPAR` (`bits[13:0]`, CP0/CP1 gating); 40-bit DSP accumulator `acc0` (`MAR`, `MRA`, `MIA`, `MIAPH`, `MIA<x><y>`); 64-bit SIMD registers `wR0..wR15` and control registers `wCID`, `wCon`, `wCSSF`, `wCASF`, `wCGR0..wCGR3`; `WLDR*`/`WSTR*`, `TMCR`/`TMRC` (incl. `r15` NZCV transfer), `TMCRR`/`TMRRC`, `TINS*`, `TEXTRM*`, `TMOVMSK*`, `TBCST*`, `TMIA*`, and packed ALU/MAC/iwMMXt2 Q15 operations. |
| Linux ARM Kernel ABI | *Linux Kernel ARM Booting, Kuser Helpers, & EABI/OABI Syscall Conventions* | Linux Kernel Project | `Documentation/arch/arm/booting.rst`, `arch/arm/kernel/entry-armv.S`, UAPI 6.19 | ATAG list (`0x5441_0001..0x5441_0009`) at `ram_base + 0x100` & DTB boot (`r0 = 0`, `r1 = mach_type`, `r2 = atags_or_dtb`); `[vectors]` `0xFFFF_0000` helpers (`__kuser_helper_version` = 5, `__kuser_get_tls` reading `0xFFFF_0FF0` on pre-v6K, `__kuser_cmpxchg`, `__kuser_dmb`, `__kuser_cmpxchg64`); EABI (`r7`, `SWI 0`) vs OABI (`SWI 0x900000 + nr`) syscall ABI; `AT_PLATFORM` (`"v4l"`, `"v5l"`) and `AT_HWCAP`. |

The [SP804](../../../../crates/devices/src/timer/sp804_timer.rs) and
[PL031](../../../../crates/devices/src/timer/pl031_rtc.rs) unit tests take their
expected values from the PDFs below, retrieved from Arm on 2026-12-22.

| Document | Source | SHA-256 |
|---|---|---|
| ARM DDI 0271D, 23 January 2004 | [Arm documentation service](https://documentation-service.arm.com/static/5e8e2102fd977155116a4aef) | `b7b3f8b472a9213dd59f4d96ca4c8e4ba9f36a2f5c82eeecce758109185894bf` |
| ARM DDI 0224B, October 2001 | [Arm documentation service](https://documentation-service.arm.com/static/5fa133b9b209f547eebd2bc1) | `76acb1001858c426e4a1be347303ef0a53ca68486d3ba988c42a1a7fb1862e6d` |

---

## 2. Key Architectural Divergence Summary (Pre-v6 vs ARMv7-A)

1. **Interworking**:
   - `ARMv4`: Thumb does not exist; `BX` and `BLX` are `UNDEFINED`; `MSR`/`SPSR` restore masks `CPSR.T` to `0`.
   - `ARMv4T`: Only `BX Rm` (and exception return restoring `SPSR`) interworks. `BLX` is `UNDEFINED`. `LDR pc`, `LDM {pc}`, `POP {pc}`, and ALU writes to `R15` do **not** change `CPSR.T`.
   - `ARMv5T` / `ARMv5TE` / `ARMv5TEJ`: `BX`, `BLX`, and `LDR pc` / `LDM {pc}` / `POP {pc}` interwork **unless** ARM926EJ-S `CP15 c1 L4` (bit 15) is `1` (which suppresses load-to-PC interworking for ARMv4T binary compatibility). Non-`S` ALU writes to `R15` (`MOV pc, Rm`, `ADD pc, pc, Rm`) still do **not** interwork (that was added in ARMv7).
2. **Thumb-1 Split 16-bit `BL` / `BLX`**:
   - On pre-Thumb-2 cores (`V4T`, `V5T`, `V5TE`, `V5TEJ`, `XScale`, `Iwmmxt`, `Iwmmxt2`, `V6`, `V6K`), every Thumb instruction fetch is **one 16-bit halfword (2 bytes)**.
   - Prefix `0xF000..0xF7FF` (`H = 10`) is an independent 16-bit instruction writing `LR = (PC + 4) + (SignExtend11(imm11) << 12)`.
   - Suffix `0xF800..0xFFFF` (`H = 11`) is an independent 16-bit instruction branching to `LR + (imm11 << 1)` and writing `LR = (PC + 2) | 1`.
   - Suffix `0xE800..0xEFFF` (`H = 01`) is `BLX` **only** on `ARMv5T+` with `imm11[0] == 0` (`hw & 1 == 0`); on `ARMv4T` or when `hw & 1 == 1`, it is a 2-byte `UNDEFINED` instruction and must never fetch `PC + 2`.
3. **Unaligned Memory Accesses**:
   - When `SCTLR.A == 1`: word accesses (`addr & 3 != 0`), halfword accesses (`addr & 1 != 0`), and `LDRD`/`STRD` (`addr & 7 != 0`) raise Data Abort (`DFSR = 0x1` Alignment Fault, `FAR = addr`) prior to base-register writeback.
   - When `SCTLR.A == 0`: `LDR` and `SWP` read the aligned word at `addr & !3` and rotate right by `(addr & 3) * 8` bits; `STR`, `LDM`, and `STM` truncate the address to `addr & !3`; `LDRH` reads `addr & !1` and rotates right by `(addr & 1) * 8` bits.
4. **Pipeline `R15` (`PC`) Offset**:
   - On ARM7/ARM9/ARM926EJ-S/StrongARM/XScale (`V4..=Iwmmxt2`), `STR pc`, `STM {..., pc}`, and data-processing instructions with register-specified shifts (`Rm, <shift> Rs`) observe `R15 = PC + 12`, whereas immediate-shifted data-processing instructions observe `R15 = PC + 8`.
5. **Changed Wireless MMX registers (`wCon`)**:
   - Bit 0 (`CUP`) tells that `wCSSF`, `wCASF` or one of `wCGR0..wCGR3` has changed, bit 1 (`MUP`) that one of `wR0..wR15` has. An instruction that writes both kinds sets both bits. `TMCR wCon` clears them.
   - The source is `concan_save` in Linux 6.19 [arch/arm/kernel/iwmmxt.S](https://github.com/torvalds/linux/blob/master/arch/arm/kernel/iwmmxt.S), which saves the registers of a task that loses the unit by these bits. It moves the six control registers with `WSTRW` and `WLDRW`.

---

## 3. Verified External Differential Oracles

Recorded on host workspace (`2026-12-14`):

- **User-mode differential oracle**: `/usr/bin/qemu-arm` — `qemu-arm version 11.0.3 (Debian 1:11.0.3+ds-2ubuntu2)` (verified CPU targets: `sa1100`, `sa1110`, `ti925t`, `arm926`, `arm946`, `arm1026`, `arm1176`, `cortex-a15`).
- **System-mode differential oracle**: `/usr/bin/qemu-system-arm` — `QEMU emulator version 11.0.3 (Debian 1:11.0.3+ds-2ubuntu2)` (verified machine targets: `-M versatilepb -cpu arm926`, `-M integratorcp -cpu arm926`).
- **Assembler / compiler encoding oracle**: `/usr/bin/arm-none-eabi-gcc` / `/usr/bin/arm-none-eabi-as` — `arm-none-eabi-gcc (15:15.3.rel1-1) 15.3.1 20260627` (verified `-march=armv4`, `-march=armv4t`, `-march=armv5t`, `-march=armv5te`, `-march=armv5tej`, `-mcpu=arm926ej-s`, `-mcpu=xscale`, `-mcpu=iwmmxt`, `-mcpu=iwmmxt2`).

### ARM926 board memory in RAX

Versatile/PB and Integrator/CP each expose one RAM bank at physical address
zero. The VM defaults to 128 MiB and accepts 128 through 256 MiB. The first
device window starts at `0x1000_0000`, so 256 MiB ends at `0x0fff_ffff`.
Integrator/CP also maps the same SDRAM at `0x8000_0000`.

The VM rounds the requested byte count up to a 4 KiB page boundary. That
extent determines the physical mapping, checkpoint size, `ATAG_MEM` and
the initial stack pointer (16 bytes below the end of RAM). An external DTB
must describe a single zero-based memory bank. The loader updates its
`reg` property using the root node's [address and size cells](https://devicetree-specification.readthedocs.io/en/stable/devicetree-basics.html).
It checks the kernel, boot parameters and initrd for range errors and
overlaps with boot data before writing to guest memory.

### ARM Linux entry and data layouts

The pre-v6 Linux personality selects OABI for ARM-state SWIs in
`0x900000..=0x9fffff`. An EABI `SVC #0` or a Thumb SVC reads R7 even in
the same process. See Linux's [entry code](https://github.com/torvalds/linux/blob/master/arch/arm/kernel/entry-common.S),
[ARM syscall table](https://github.com/torvalds/linux/blob/master/arch/arm/tools/syscall.tbl)
and [OABI wrappers](https://github.com/torvalds/linux/blob/master/arch/arm/kernel/sys_oabi-compat.c).
OABI passes unpadded 64-bit argument pairs. Its `stat64`, `epoll_event` and
`sembuf` sizes are 96, 12 and 8 bytes respectively. The EABI sizes are
104, 16 and 6 bytes. Syscall availability still depends on the Linux
personality and its configured host services.

### Reproducing the ARM32 comparisons

Run `A32DIFF_REQUIRE=1 cargo +stable test --locked --no-default-features --features guest-arm,x86_64-suite,smir-jit --test arm_diff32 -- --nocapture`
with `A32DIFF_FILTER` unset. The pre-v6 oracle compares the guest signal
number on faults and checks registers, masked CPSR, relative PC and scratch
memory on retirement.

| QEMU CPU | Cases in the 2026-12-15 run |
|---|---:|
| SA-1100 | 4,533 |
| TI925T | 4,807 |
| ARM946E-S | 4,809 |
| ARM926EJ-S | 4,809 |
| **Pre-v6 subtotal** | **18,958** |
| Cortex-A15 integer, memory and VFP replay | 46,332 |
| **All external ARM32 cases** | **65,290** |

The separate `arm926_boards` target compares board programs with
`qemu-system-arm`. The microkernel checks cross-machine determinism.
Neither contributes to the instruction counts above.
