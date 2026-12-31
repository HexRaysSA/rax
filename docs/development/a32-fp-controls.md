[← Documentation home](../../README.md)

# AArch32 FP access controls

The standalone AArch32 executor and the AArch32 view of an AArch64 PE share
`crates/isa/arm/src/aarch32/execute/fp_controls.rs`. Classification and permission checks occur
after the instruction predicate passes and before register or memory effects.
The enclosing PE supplies exception-level presence, security state, execution
widths, and its actual controls. Standalone reset state is not substituted for
mixed-width guest state.

The native [A32 and Thumb regions](../architecture/smir.md#aarch32-and-thumb-regions)
run VFP and Advanced SIMD instructions as host code or through a helper that calls
the interpreter. They do so only for instructions that pass these checks in the
state that the region is compiled for. They do not use the A32 and T32 SMIR
lifters, which sections below report as unsupported for FP.

The policy implements the represented controls below. This component does not
close the broader A32-FP finding.

| Control | Represented behavior |
| --- | --- |
| CPACR.cp10 | Denied, privileged-only, and full-access values; ignored in Hyp mode |
| CPACR.ASEDIS | AdvSIMD denial outside Hyp mode |
| CPACR.D32DIS / NSACR.NSD32DIS | Optional D16–D31 disable and Non-secure clamp on configured Armv7-A D32 PEs |
| FPEXC.EN | Ordinary data-access gating; system-register exceptions; effective EN=1 at A32 EL0 under A64 EL1 |
| NSACR | Non-secure CPACR/HCPTR clamps, mixed-width defaults and privilege traps |
| HCPTR.TCP10/TASE | Lower-EL Hyp trap or same-Hyp Undefined Instruction entry, with EC=7 syndrome |
| HCPTR/CPTR_EL2.TCPAC | Valid EL1 CPACR access traps to EL2, with EC=3 syndrome |
| CPTR_EL2.TFP/FPEN | Ordinary and VHE higher-EL FP controls |
| CPTR_EL3.TFP/TCPAC | FP, CPACR and represented HCPTR traps to EL3 |
| HCR.TID0/TID3 | VMRS FPSID/MVFR group traps after ordinary FP permission checks, with EC=8 syndrome |

Hyp control registers are available in Hyp mode, or in Monitor mode with
SCR.NS=1, when the EL is implemented. Non-secure EL1 cannot rewrite the
represented Secure/Hyp controls. CPACR is shared between Secure and Non-secure
states. CP11 does not independently gate FP execution; software should program
it consistently with CP10.

Configured Armv7-A, Armv7-A with virtualization, and Armv7-A with LPAE select
the read/write D32 disable controls in Arm DDI0406C.d A2.6.2, B1.11.1, and B4.1.
Both bits reset to zero. `NSACR.NSD32DIS` forces the Non-secure `CPACR.D32DIS`
view to one and ignores writes to that bit without changing the shared backing
value. Hyp bypasses the CPACR restriction. Program the matching `ASEDIS` bit
with either disable control. RAX applies the scalar bank restriction if the
disable bit is set alone, a combination Arm defines as unpredictable.

The physical register count in MVFR0 and the stored values of D16–D31 stay
intact. The standalone backend restores the saved CPACR and NSACR values and
reapplies the target's configured ISA before publishing the CPU state. VFP
scalar instructions that access those registers take Undefined
Instruction after the ordinary FP access checks. A block transfer with a span
crossing the effective bank boundary takes Undefined at decode before writeback
or memory effects. Armv8-A reserves both bits as zero. [Arm DDI0406C.d,
A2.6.2, B1.11.1, and B4.1](../specifications/arm/aarch32-fp-profile/armv7ar-ddi0406cd.pdf)
· [Arm DDI0487B.a, page K1-6103](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)

Mixed-width CPACR, HCPTR and HCR guest transfers project and commit the enclosing
PE's storage. Derived effective FPEXC.EN does not overwrite stored FPEXC32_EL2.EN.
Both direct arithmetic handlers and shared admission use the same effective
permission value.

The installed QEMU 11.1.2 reference does not implement the optional
AdvSIMD-specific access traps in its version-tagged `neon_access_check` path.
The retained NSACR.NSASEDIS witness and an additional HCPTR.TASE witness complete
the AdvSIMD instruction, while the same instruction under HCPTR.TCP10 traps.
Readback retains the programmed NSASEDIS/TASE bits. These results remain
explicit reference differences; they do not replace the selected RAX profile's
Arm-defined access checks. The pinned QEMU source and provenance are under
`a32-fp-controls/references/qemu-11.1.2`; release commit
`4fc49f46dc95d4a27de2509e7fceb2931e91faeb`. The release source explains the
observed distinction; the installed binary has a matching version string but
has not been reproduced from that source. Raw witnesses remain under
`four-findings-a32-profile/reference-hyp-v4` and `reference-hyp-v5-tase`.

Unallocated FP coprocessor transfers and represented invalid VMRS/VMSR register,
opcode or Rt forms raise Undefined Instruction instead of reaching the generic
unmodelled-coprocessor no-op/read-zero fallback. Instruction-specific reserved
encoding checks remain a separate inventory; this statement does not cover every
AdvSIMD encoding.

Hyp exception entry saves the instruction address in ELR_hyp, preserves the
banked SPSR and syndrome, clears IT/IL, and selects HVBAR+0x04 for an Undefined
Instruction taken in Hyp or HVBAR+0x14 for a lower-EL trap. An A32 Undefined
Instruction taken to ordinary Undefined mode uses LR=PC+4; T32 uses LR=PC+2,
including a 32-bit T32 instruction. EL0 Undefined Instruction is routed to Hyp
when HCR.TGE requires it. Fault entry does not retire the faulting instruction.

## Mixed-width NSACR access

An AArch32 Non-secure read at EL1 or EL2 returns `0x00000c00` when the
enclosing PE has no EL3 or implements EL3 in AArch64. A write takes Undefined
Instruction. In Secure EL1, an access traps to an enabled AArch64 Secure
EL2, or to AArch64 EL3 when Secure EL2 is absent. The trap reports EC
`0x03`, the transfer direction and the mapped register number. The access
check takes O(1) time and space.
[Arm NSACR access pseudocode](https://df.lth.se/~getz/ARM/SysReg/AArch32-nsacr.html)

The software-vCPU test enters AArch32 with ERET and checks 16 read/write
cases across ARM and Thumb. The partitions are Non-secure EL1 with EL3
absent, Non-secure EL1 under AArch64 EL3, Secure EL1 trapping to AArch64 EL3,
and Non-secure EL2. The test checks execution state, handler PC, retirement,
destination register preservation and, for the Secure trap, ELR and ESR.
On the parent revision the mixed-width executor returned an unsupported
coprocessor-transfer error.

The seven owning ARM integration targets passed 47,632 tests. The full
library suite passed 13,215 with five ignored. Both runs were unfiltered
and reported zero failures.

| Assumption or boundary | Impact | Falsification probe |
| --- | --- | --- |
| The enclosing PE implements EL3 in AArch64 or omits EL3. | High | Run both configurations and verify identical Non-secure read and write outcomes. |
| Selecting the fallback does not change the standalone Armv7 NSACR bank. | High | Compare the standalone bank behavior and the complete owning A32 targets. |
| HSTR.T1 interception precedes these defaults on profiles that implement it. | High | Set HSTR.T1 and require an EL2 trap. See the mixed-width HSTR qualification below. |
| Secure EL2 routing follows the represented security controls. | Medium | Toggle SCR_EL3.EEL2 with FEAT_SEL2 enabled. The public-vCPU and QEMU probes observed the corresponding EL3 and EL2 vectors. |

QEMU 11.1.2 independently reproduced the Non-secure read value, the
Undefined write, and the Secure EL3 syndromes `0x0fe40403` (read) and
`0x0fe40402` (write). Its no-security Armv7 Cortex-A15 returned Undefined
for both operations. Eight further public-vCPU cases switch the Secure
trap between EL2 and EL3 in ARM and Thumb. QEMU independently confirms
both destinations and ESR values for ARM. Physical Arm remains untested.

## Mixed-width HSTR interception

The AArch64 HSTR_EL2 register and its AArch32 Hyp alias share the enclosing
PE's system register bank. The CPU checkpoint already includes that bank.
The new trap control uses a reserved checkpoint slot. A generic value
from a pre-HSTR checkpoint leaves the control at RAX's reset value of zero.
Bits 63:16, T14, and T4 read as zero and ignore writes. An EL3 read exposes zero when the profile omits AArch32 or EL2. The stored trap selection applies
only when EL2 is enabled in the current security state and the effective
VHE host combination is clear.
[Arm HSTR_EL2](https://df.lth.se/~getz/ARM/SysReg/AArch64-hstr_el2.html)
[Arm AArch32 HSTR](https://df.lth.se/~getz/ARM/SysReg/AArch32-hstr.html)
[Arm A64 shared pseudocode, AArch64_CheckCP15InstrCoarseTraps](../specifications/arm/pauth/shared_pseudocode-2025-12.xml#L13037)

For scalar MRC and MCR transfers, the CRn selector is checked
after the instruction predicate and the EL0 privilege gate, then before
register-specific traps and effects. Trap delivery preserves the source
register and reports EC 0x03 through ESR_EL2 or the AArch32 Hyp HSR.
Each transfer performs one constant-time selector check with no allocation.
A selected EL1 transfer can take this trap even when RAX lacks its
ordinary register effects. With the selector clear, the existing execution
boundary still applies.

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| HSTR_EL2.T1 intercepts the NSACR access before its ordinary read or write rule. | High | Toggle T1 for ARM and Thumb NSACR reads and writes. Require zero retirement and the original operand on a trap. |
| The AArch32 Hyp alias uses the enclosing EL2 bank. | High | Write and read the alias in Hyp, enter AArch32 EL1 and check the resulting exception syndrome. |
| Saved generic values cannot arm the new control. | High | Restore a legacy-format generic value at the exact architectural encoding, then read HSTR_EL2 from EL2 and require zero. Check that AArch64 reads and writes below EL2 take Undefined Instruction. |
| The trap-only path cannot perform the ordinary operation. | High | Set T1 for a SCTLR read and T7 for the legacy CP15 wait and CP15DMB. Check ARM and Thumb syndrome, unchanged R0, handler PC, and zero retirement. Clear the selectors and require the same unsupported-state result as the parent. |
| The selector respects register class, privilege and condition execution. | High | Toggle C0, C1 and C13 selectors for ID_ISAR5, CPACR and TPIDRURW. Require EL0 NSACR denial and a false ARM condition to keep their existing result. |

QEMU 11.1.2 matched eight ARM/Thumb NSACR cases for AArch64 EL2 and eight
for AArch32 Hyp, including enabled and disabled controls. The independent
18-case public step probe covered CPACR, ID_ISAR5, TPIDRURW, denied EL0
NSACR, and a false ARM condition. The owning regressions also exercise
restore into a fresh core with the original trap selector. A separate
QEMU Cortex-A53 run reproduced the T1 and T7 cases with ESR values
`0x0fe00401`, `0x0fe81c00`, and `0x0fea1c14`, with six enabled and six
disabled cases. The RAX parent stopped with an unsupported execution state
for an enabled legacy CP15 wait. With the trap selected, the candidate
delivered all six ARM and Thumb exceptions. The candidate's six disabled
controls preserved the parent boundary. Other CP15 forms and physical Arm qualification remain open.

The seven complete owning integration targets passed 47,598 tests. The full
library passed 14,145 with 5 ignored. Both runs reported zero failures
and zero filtered cases.

### HSTR traps paired CP15 accesses

An AArch32 `MCRR p15` or `MRRC p15` uses the `CRm` field to select
the `HSTR_EL2.T<n>` bit. Scalar coprocessor transfers select the bit from
`CRn`. The mixed-width AArch64 backend checks the paired trap after the
instruction predicate and operand admission. This applies to A32 and T32
encodings. It leaves each underlying CP15 register's existing behavior in
place when the HSTR trap does not apply.

The paired exception class is 0x04. Its syndrome preserves the transfer
direction, option, CRm and both register numbers. AArch64 EL2 observes the
enclosing register numbers for banked AArch32 operands. The product probe
checks SVC and FIQ banks. An admitted trap retires zero instructions and
preserves the source pair. The selector and syndrome checks take constant
time and require no additional checkpoint state.

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| Paired transfers use CRm. | High | Select an MRRC/MCRR with CRm=2 and compare T2, T1 and no trap bit in both encodings. |
| Both register identifiers survive entry to AArch64 EL2. | High | Use banked R8/R9 in FIQ and require X24/X25 in the syndrome. |
| An intercepted write does not change the underlying register. | High | Use a paired write which reports an unsupported operation with T2 clear and require an architectural trap with T2 armed. |

The scalar-only baseline returned unsupported on the first intercepted
paired operation. The paired candidate passed the focused regression's
48 combinations. Separate QEMU 11.1.2 probes produced 24 AArch64 EL2
observations, 48 AArch32 Hyp observations across two QEMU targets, and
eight additional banked-register observations. Other CP15 encodings and the full A32-FP finding remain open.

## Standalone AArch32 HSTR and checkpoint ownership

The standalone adapter retains guest HSTR writes when AArch32 Hyp is
implemented. Hyp can read and write the register. Monitor access follows
SCR.NS and reads zero when EL2 is absent. Eligible Non-secure lower modes
use the HSTR selector for scalar and paired CP15 traps. A trapped transfer
preserves its operand and retirement frontier.

When no newer field is live, the standalone raw context API uses `RAXA3203`
for an active HSTR value and `RAXA3202` for a reset value, and complete
standalone backend records use `RAXA3204`, which always stores the four-byte
HSTR field. A physical reservation, event state or pre-Armv6 state selects
[`RAXA3205` to `RAXA3209`](a32-context/README.md) for both. Those records also
carry HSTR. Versions 1 and 2 import
with HSTR cleared. Restore rejects reserved bits before publishing CPU state.
The enclosing AArch64 PE continues to own the mixed-width register.

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The stopped CPU owns its trap control. | High | Write HSTR in Hyp, restore into a separately constructed VM, and require a precise trap at the next lower-mode CP15 instruction. |
| A malformed control cannot change an admitted CPU. | High | Import an image with a reserved bit set and compare the destination's checkpoint before and after rejection. |
| Older records cannot inherit the target's active control. | High | Restore a version-2 idle record onto an armed target and read HSTR through the guest ABI. |
| HSTR reserved bits are RES0 in the represented profile. | Medium | Write all ones and require 0xbfef. Compare trap delivery separately from QEMU readback. |

The pre-fix guest read back zero after writing T7. The candidate passed all
three focused tests, 47,632 tests across seven owning
integration targets, and 13,230 tests with 5 ignored in the full
macOS library. The QEMU guest executed the Hyp-to-SVC transition and agreed
with all 24 trap outcomes. In eight runs QEMU read back bits 4 or 14 that
the Arm register specification marks RES0. The RAX control follows the
specified mask. Physical Arm and remaining privilege and instruction
profiles stay open.

[Arm Architecture Reference Manual, EL2 configurable controls](https://support.arm.com/documentation/ddi0487/md/-Part-G-The-AArch32-System-Level-Architecture/-Chapter-G1-The-AArch32-System-Level-Programmers--Model/-G1-22-Configurable-instruction-controls/-G1-22-5-EL2-configurable-controls?lang=en)
[Arm AArch32 HSTR register description](https://df.lth.se/~getz/ARM/SysReg/AArch32-hstr.html)

## Configured Armv7-A EL2 and platform HSTR

The standalone VMM uses its configured ISA to set `ID_PFR1.Virtualization`
and admit FP-related EL2 control access.

| Configuration | Virtualization field | HSTR and HCPTR |
| --- | --- | --- |
| `v7_a` | 0 | Absent |
| `v7_a_virt` | 1 | Present |
| `v7_a_lpae` | 1 | Present |
| `v8_a32` | 1 | Present |

On `v7_a`, guest writes and exception returns cannot enter Hyp. The public
CPU state setter and private checkpoint admission enforce the same mode
constraint. Admission normalizes the old read-only virtualization field
on an image with reset Hyp state. It rejects active Hyp state before
publishing CPU state.

S3C64xx stores HSTR as a four-byte little-endian field in `RAXS3C08`, in
`RAXS3C09` when a reservation is live, or in `RAXS3C10` when event state is
live. It also reads the field from `RAXS3C03` to `RAXS3C07` files. S5L8900
writes `RAXSLI05` for event state and `RAXSLI04` for a reservation, both with
HSTR. Otherwise it uses `RAXSLI03` when HSTR is active and retains its
preceding format when HSTR is zero.
Records that omit the field import with HSTR cleared. Admission rejects
reserved bits before publishing guest state.

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| Configured Armv7-A has no Hyp state. | High | Read the capability field in both instruction states, attempt HSTR and HCPTR access and attempt entry using CPS, MSR, RFE and the CPU state setter. |
| Dormant legacy EL2 state can be imported with the capability normalized. | High | Import a checkpoint with the old capability bit set, then set HCR in the same image and verify that rejection preserves the destination. |
| HSTR belongs to the stopped CPU. | High | Arm HSTR.T1 in Hyp and require the same lower-mode CP15 trap across live execution, warm restore and source-free cold restore on both adapters. |
| A rejected import preserves the armed target. | High | Set the reserved HSTR bit 4 in a new context and compare the admitted CPU image before and after rejection. Restore a version-2 context and verify guest HSTR reads zero. |

Baseline failures showed the unwanted EL2 capability and a zero readback
after writing HSTR.T1. The three focused VMM tests passed on macOS Arm64.
The unfiltered library and seven owning integration targets passed
61,528 tests with zero failures and 49 ignored cases.
The S5L8900 test also passed from a working directory without the optional
default NAND dump, with the kernel file removed before cold restore.
Independent Cortex-A15 and max guests under QEMU 11.1.2 exercised eight
combinations of A32/T32 state and HSTR.T1. They reported
`HSR=0x0fe40441` with T1 set and completed the CPACR read with T1 clear.
Both RAX adapters delivered the same syndrome, with the destination
register and faulting instruction's retirement count unchanged.
This qualification covers the configured capability and CP15 trap
continuation. Broader Hyp instruction and stage-2 translation semantics
and physical AArch32 verification remain open.
[Arm Architecture Reference Manual, Armv7-A and Armv7-R, sections A1.4, B3.15, B4.1.64, B4.1.73 and B4.1.94](../specifications/arm/aarch32-fp-profile/armv7ar-ddi0406cd.pdf)

## Guest HVC and ERET around an HSTR trap

The standalone AArch32 executor admits HVC from Non-secure privileged
code when its hypervisor-call control is enabled. HVC retires once, saves
CPSR and the next PC in the Hyp frame, and delivers its 16-bit argument
through HSR. A call from below Hyp enters at `HVBAR + 0x14`. A call
executed in Hyp enters at `HVBAR + 0x08`.

ERET restores the saved status and aligns the preferred return address
according to the restored instruction state. In Hyp it uses `ELR_hyp`.
In other exception modes it uses LR. The canonical Thumb encoding also
serves as `SUBS PC, LR, #0` on Thumb-2 profiles without EL2. Where an
AArch64 PE owns the Hyp bank, its checked exception-return path supplies
the return state. The configured standalone profiles reject direct CPS
or MSR changes between Hyp and lower modes.

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| HVC finishes the call instruction. | High | Enter Hyp from a guest HVC in both instruction states and compare HSR, SPSR, retirement, and the first PC after ERET. |
| The HSTR fault leaves its CP15 transfer ready to retry. | High | Take another Hyp exception at the CPACR read, clear HSTR in the handler, and require ERET to retry the same transfer exactly once. |
| A stopped HVC frame survives coordinated checkpoint restoration. | High | Save the VM in the handler before its first instruction, then compare completion after a live run, warm restore, and cold restore after removing the source kernel. |
| Thumb exception return preserves the destination IT state. | Medium | Use the last instruction of an IT block to return into a different saved IT block, and require its flags, IT mask, and aligned PC to survive. |

QEMU 11.1.2 ran eight cases across Cortex-A15 and max, with both lower and
Hyp instruction states. The guest observed `HSR=0x4a00a529` for HVC,
`HSR=0x0fe404e1` for the CPACR trap, and a zero CPACR read after retry.
Four further cases entered HVC from Hyp in A32 and T32, read the saved
mode and instruction state, and returned through the exact next PC.
The baseline `fca98c2f4` entered Undefined at `0x4` and left the
retirement count at five when the guest executed HVC at `0x50000160`.
Five focused tests passed on macOS Arm64, covering both standalone
platforms and the return bank owned by an enclosing AArch64 PE.
The unfiltered library and seven owning integration targets passed
61,542 tests with zero failures and 49 ignored cases.
The S3C64xx public register projection reported zero for SPSR when this test
was written, so the guest writes and reads SPSR directly to verify the private
frame. The projection now reports the SPSR of the current mode, or zero in a
mode without one. The S5L8900
fixture names an absent NAND source to avoid host-local media.
The oracle scripts, raw observations and baseline log are under
`/Users/int/dev/rax-audit-work/four-findings-a32-guest-hyp-2026-11-27/`.
The scope here is guest call and trap continuation. Stage-2 translation,
physical AArch32, and the remaining exception return forms stay open.
[Armv7-A HVC and ERET, sections B1.9.6 and B9.3.3–4](../specifications/arm/aarch32-fp-profile/armv7ar-ddi0406cd.pdf)

## Register-pair admission and data routing

`VMOV_ss` encodes the first single register as `Vm:M`; odd starts S1 through
S29 are legal. `VMOV_d` uses `M:Vm`, including D16 through D31. The decoder and
executor preserve this distinction. Invalid PC operands, a single pair starting
at S31, and equal GPR destinations for a transfer to core registers select the
Undefined outcome for the specified unpredictable operands. These decode
constraints precede FP control checks. Failed ARM conditions and Thumb IT
conditions suppress execution and effects.

`a32_fp_pairs` covers 54,810 legal GPR/FP register-field combinations, all other
registers and flags, invalid-operand priority, failed predicates, and 252
mixed-width projections. Independent QEMU guests complete 124 single-pair and
128 double-pair data-projection cases across ARM and Thumb; their inputs and
outputs remain under `four-findings-a32-pair-admission`. The first Thumb harness
used the M-profile semihosting BKPT and timed out after printing correct data;
it is excluded from completed-run counts. Corrected A-profile T32 SVC runs
complete normally. See the [Arm semihosting ABI](https://github.com/ARM-software/abi-aa/blob/main/semihosting/semihosting.rst).

Invalid or privileged FP system-register accesses retain the existing
`ExecResult::Undefined` diagnostic API. A valid instruction denied by FP access
controls returns the architectural Undefined Instruction exception instead.
The complete existing VFP binary verifies the distinction.

## Legacy VFP double-register block transfers

The odd-count FLDMX and FSTMX encodings transfer one to sixteen consecutive
registers in D0 through D15. Invalid lists and bases are rejected before
checking access permissions. For N registers, the encoded word count is
2N + 1, so the encoded address span is 8N + 4 bytes, at most 132 bytes.
Only 8N bytes are accessed. The trailing word contributes to the
decrement-before start address and writeback. Both legacy and ordinary
scalar double-register transfers use CPSR.E to order the two words.
The standalone backend applies data byte order to word and halfword
accesses and fetches according to BE8 instruction order. A transfer takes
O(N) time and O(1) auxiliary space.

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The odd count selects a legacy D-register block. | High | Enumerate ARM and Thumb list fields. A zero count, D16, or a list crossing D15 must take the decode fault before an access trap. |
| The trailing word contributes to the address span alone. | High | Place the final transferred word at the mapping boundary. Verify the base update and both transferred words. |
| Both CPU adapters use the same data byte order. | High | Compare the eight guest bytes and the D15 value in both byte orders through standalone and mixed-width backends. |

The parent returned Undefined for `0xec80fb03`. The composed revision
passed 47,634 tests across seven owning integration binaries.
The Cortex-A15 QEMU guest
independently matched all 24 tested ARM and Thumb encodings across transfer
direction, addressing mode, and byte order. Physical Arm execution remains
unverified.

[Armv7-A/R former VFP mnemonics](https://support.arm.com/documentation/ddi0406/c/Application-Level-Architecture/Instruction-Details/Alphabetical-list-of-instructions/F---former-Floating-point-instruction-mnemonics)

## Banked register in a cross-width trap syndrome

An AArch32 CPACR or HCPTR system-access trap to AArch64 reports the X-register
view of the transferred register in `ESR_ELx.ISS[9:5]`. The same rule applies to
VMRS ID-group traps to AArch64 EL2. For example, FIQ R8 is X24 and supervisor
R14 is X18. The flag-setting MRC form with encoded Rt=15 reports 31. An
AArch32 Hyp trap reports the encoded R-register number in HSR.

The implementation reuses the register mapping used by mixed-width execution.
Syndrome construction takes O(1) work and storage. The RAX tests cover ARM and
Thumb, CPACR reads and writes routed to EL2 and EL3, HCPTR reads and writes
routed to EL3, FPSID and all three MVFR reads, and unchanged guest registers
and retirement counts at the trap.

QEMU 11.1.2 independently agreed on the ten CPACR and four HCPTR cases. In four VMRS cases it
reported the encoded AArch32 register number. Both the pinned Arm 2025-12
syndrome pseudocode and DDI 0487B.a specify the AArch64 view for those traps.
[Pinned Arm pseudocode](../specifications/arm/pauth/shared_pseudocode-2025-12.xml#L12926)
[Arm DDI 0487B.a, D7.2, page D7-2263](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)
[Qualification and observations](a32-fp-controls/banked-register-traps.json)

## Primary provenance

The pinned Arm XML 2025-12 pseudocode is
`docs/specifications/arm/pauth/shared_pseudocode-2025-12.xml`, SHA-256
`84c3572ef27cb9a7b12cba314d62d1b8afd71c770ee92d818cbdb4dc6ac37d6b`.
Relevant functions are `AArch32_CheckAdvSIMDOrFPEnabled`,
`AArch32_CheckFPAdvSIMDTrap`, `AArch32_CheckAdvSIMDOrFPRegisterTraps`,
`AArch64_CheckFPAdvSIMDTrap`, `AArch32_SystemAccessTrapSyndrome`,
`ConditionSyndrome`, `AArch32_EnterHypMode`,
`AArch32_TakeUndefInstrException`, and `AArch32_TakeHypTrapException`.
VMRS/VMSR instruction pseudocode also appears in the pinned
`docs/architecture/arm/asl/arm_instrs.asl`.

Register access and profile details are cross-checked against manufacturer
manuals, without treating a named processor as the complete identity of this PE:

- [Arm ARMv7-A/R Architecture Reference Manual, HCPTR and PL2 access](https://documentation-service.arm.com/static/5f8daeb7f86e16515cdb8c4e).
- [Arm Cortex-A15 TRM, HCPTR and NSACR clamps](https://documentation-service.arm.com/static/5f042143dbdee951c1cd7f8c).
- [Arm Cortex-R52+ TRM, HCPTR fields](https://documentation-service.arm.com/static/66548bde4072745e25d841c5).
- Local Cortex-A9 DDI0388G, CPACR shared storage and NSACR access permissions.

## Assumption register

| ID | Assumption/selected policy | Stress test and falsification probe | Status |
| --- | --- | --- | --- |
| A1 | Newer pinned Arm XML defines access ordering when older local ASL differs | Compare complete access-check functions and probe competing denial controls | Retained; revision pinned |
| A2 | Reserved CPACR.cp10=2 selects the permitted deny outcome | Exercise the reserved value at EL0/EL1 and verify no FP effects | Explicit constrained-unpredictable policy |
| A3 | For EL0 under A64 EL2 with {TGE,RW}={1,0}, effective EN=1 is selected | Execute with stored EN=0 and verify execution leaves stored EN unchanged | Explicit implementation-defined policy |
| A4 | T32 trap syndromes report CV=1 and the instruction's current IT condition | Trap a passing IT NE instruction and inspect ISS[24:20] without advancing IT | Explicit implementation-defined policy |
| A5 | The represented PE does not implement optional EL3 SDD Undefined priority | Inventory advertised feature flags and the EL3 control surface | No SDD feature advertised; must revisit if added |

## Evidence and limits

The owning `a32_fp_controls` test target executes in both backend/storage CI
selections. Its contracts include guest control-register writes, full syndrome
fields, denied-effect preservation, A32/T32 predicates, Hyp frames, and actual
software-backend zero-retirement transitions. Full validation results and exact
frozen inputs are retained separately; the existence of this document is not a
claim that those gates passed.

Independent QEMU inputs under
`/Users/int/dev/rax-audit-work/four-findings-a32-profile/` retain tool versions,
encodings, linked guest binaries, stdout/stderr, commands and SHA-256 manifests.
`reference-mixed-v2` executes actual ERET transitions and confirms six FP access
traps to EL2/EL3, including Secure A32 EL1 configured with SCR.RW=0.
`reference-hyp-v4` confirms CPACR bypass and TCP10 denial in Hyp; its NSASEDIS
case remains a mismatch: NSACR reads 0x00008c00 but the AdvSIMD instruction
executes. The RAZ/WI hypothesis is falsified by guest readback. The underlying
reference-model cause is unknown; the mismatch is retained rather than removed
from the expected architectural domain. QEMU is not physical Arm validation.

| Impact | Remaining boundary | Blocks full A32-FP closure |
| --- | --- | --- |
| High | Complete reserved encoding/feature admission across ARM, Thumb and all FP instruction groups | Yes |
| High | CPU capability/profile consistency and all direct/lifted/native representations | Yes |
| High | Complete checkpoint preservation of new and pre-existing private/security/exception state | Also tracked under C-STATE |
| Medium | Reference-model NSASEDIS discrepancy and physical A32 validation | Validation scope remains qualified |

The component adds FP control handling; it does not establish A32 MMU/LPAE,
full virtualization, secondary startup, complete checkpoint restoration, or
physical native execution.

## Restricted scalar operating modes

MVFR0.FPRound and MVFR1.FPDNaN/FPFtZ now participate in scalar instruction
admission under the explicitly selected synchronous support-code subarchitecture.
Access permission traps retain priority over an unsupported runtime mode; reserved
capability values reject dependent encodings first. Defined restricted profiles
identify the private FPSID support-code interface. FPSCR read/write semantics
and raw identity storage remain unchanged. See [restricted scalar VFP modes](a32-restricted-fp/README.md)
for primary sources, complete owning validation, checkpoint continuation and limits.

## Integer VPADD selector

Integer VPADD requires bit 24 clear in A32 and bit 28 clear in T32. The
set-bit vector encoding belongs to VQRDMLAH on FEAT_RDM implementations.
VPMIN and VPMAX accept either selector for signed and unsigned elements.
These checks take constant time and storage.
[Arm DDI0597 ID032025, PDF pages 1182 and 1220](../specifications/arm/aarch32-isa-2025-03.pdf)

The owning tests vary all D, N and M register fields, sizes, selectors and Q
values in both execution states. They also check failed Thumb IT predicates,
competing access denials and mixed-width zero retirement. An independent
QEMU Cortex-A15 run matched 32 controls, including the six legal VPADD
results and preserved data on Undefined. LLVM's Armv8.1-A disassembler
independently identifies the corresponding VQRDMLAH encoding in A32 and T32.
The complete `a32_fp_controls`, `arm_vfp_a32`, and `arm` targets passed
151, 524, and 46,850 tests on Apple Silicon. Workspace all-target Clippy and
format checks passed.

## AArch32 FEAT_RDM

VQRDMLAH and VQRDMLSH execute in A32 and T32 when `ID_ISAR5.RDM` is 1 and
the profile has a D32 register bank and `MVFR1.SIMDInt` is 1. Guest
readback applies the same capability checks. The standalone default reports
RDM 0. Mixed-width CPUs derive the field from `ID_AA64ISAR0_EL1.RDM`
and report it through both AArch32 MRC and AArch64 MRS of the AArch32 ID
register. Raw saved capability values are preserved. A missing, incompatible,
or reserved capability selects Undefined before FP permission traps.
Executed Thumb IT slots select the architecturally permitted Undefined outcome.
[Arm DDI0597 ID032025, VQRDMLAH and VQRDMLSH, PDF pages 1220–1227](../specifications/arm/aarch32-isa-2025-03.pdf)
· [Arm DDI0487B.a, G6.2.107–108](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)

For signed input lanes `a`, `b`, and accumulator `d`, with lane width `w` of
16 or 32 bits, the unsaturated result is
`d + ((s * 2 * a * b + 2^(w-1)) >> w)` using an arithmetic shift. The sign
`s` is +1 for VQRDMLAH and -1 for VQRDMLSH. Signed saturation to width `w`
then sets sticky FPSCR.QC if any lane clips. Intermediate arithmetic fits
signed 128 bits. Execution uses time and storage linear in lane count, bounded
by eight lanes. A scalar source is sampled before the destination is changed.

An independent QEMU 11.1.2 run matched 64 cases across A32, T32, both initial
QC values, D and Q forms, indexed and vector operands, and the `max` and
`cortex-a15` CPU models. The RAX controls also check minimum-times-minimum
without premature saturation, reserved capability fields, mixed-width readback,
and TID3 traps. The full A32 FP controls, VFP A32, and ARM targets passed 155,
524, and 46,850 tests. The A32/T32 SMIR lifters report these operations as
unsupported. Physical AArch32 execution and the broader profile audit remain
open.

The readback regression reproduced a D16 guest reporting RDM=1 while a
legal RDM word returned Undefined. It now checks D16, missing and reserved
SIMDInt, and reserved RDM levels. The mixed-width cases also retire a
legal RDM word with SIMD floating-point arithmetic disabled. The 64 QEMU
cases were replayed against the enabled and absent standard profiles.
All 47,661 tests across `a32_fp_controls`, `arm`, `arm_vfp_a32`, and
`isa_oracle` passed on Apple Silicon.

## AArch32 FEAT_AA32BF16

The standalone software CPU enables BF16 with host-configured
`ID_ISAR6.BF16=1`. The mixed-width software CPU takes the same explicit
selection from the saved `ID_ISAR6_EL1` entry and requires the supported
A64 BF16 level and AArch32 execution state support. Both default to BF16
absent and require D32, FPSP, SIMDInt, and SIMDSP before reporting the
feature. Guest ID reads and instruction admission use the same projection.
The test varies each prerequisite, including reserved field values, and
checks for Undefined before an enabled FP access trap.
[Arm Feature Names, pp. 81–82](../specifications/arm/audit-reference-inputs/feature_names_109697_2025_09_en.pdf)

Scalar narrowing preserves the other destination halfword, honors FPSCR
rounding, DN and FZ, and takes enabled exceptions before writing its
destination. Vector narrowing and widening fused multiply-add use
StandardFPCR and accumulate exception status. Dot products and matrix
multiply-accumulate use the fixed BF16 operation. The decoder enforces Q
register alignment, preserves A32 scalar conditions, and applies the T32
IT restrictions by instruction. These instructions use bounded time
and storage per word.
[Arm DDI0597 ID032025, pp. 875–876, 888–889, 912–913, 916–919, 936–938, 1092–1093 and 2229–2230](../specifications/arm/aarch32-isa-2025-03.pdf)

The baseline rejected all 14 opt-in probes. With BF16 enabled, the
software interpreter matched QEMU 11.1.2 `max` on 896 legal cases and
eight malformed Q operands across A32 and T32. The disabled profile
matched all 904 Cortex-A15 cases. Comparisons covered the instruction
outcome, every D register, and FPSCR, including high register numbers,
source and destination overlap, exceptional operands, and all scalar
rounding modes. Regressions cover mixed-width state import, access
priority, scalar exception enables, and SMIR rejection. Physical
AArch32 execution remains unverified.

## AArch32 dot product, integer matrix, and complex SIMD allocations

The earlier allocation fix covered profiles without FEAT_DotProd, FEAT_AA32I8MM,
or FEAT_FCMA. It routed those allocations to Undefined before coprocessor
dispatch. The predecessor decoded `0xfc220d04`
(`VSDOT.S8`) as `STC`. The masks cover the vector and indexed dot products,
the integer matrix operations, and the vector and indexed complex operations.
Decode takes constant time and storage.
[Arm DDI0597 ID032025, VCADD, VCMLA, VSDOT, VUDOT, VSMMLA, VUMMLA, VUSMMLA, VSUDOT, and VUSDOT](../specifications/arm/aarch32-isa-2025-03.pdf)

LLVM MC supplied words for 16 forms in each execution state. A QEMU 11.1.2
Cortex-A15 guest reported 32 undefined instructions and completed both legal
FP move controls with the expected D0, D1, and FPSCR values. RAX checked
register preservation, mixed-width fault priority, SMIR rejection, and
neighboring FP16 and `CDP2` encodings. All 47,551 tests across the four owning
targets passed on Apple Silicon. Physical AArch32 execution remains unverified.

The earlier profile suppressed `ID_ISAR6.I8MM[27:24]` while preserving
the raw saved field. The I8MM implementation below supplies the effective
view for standalone CP15, AArch64 MRS and mixed-width MRC.
[Arm ASL definitions](../architecture/arm/asl/arm_regs.asl),
[Linux arm64 sysreg field table](../specifications/arm/native-context-feature-registers/linux-sysreg.txt)

## AArch32 FEAT_FCMA

VCADD and both forms of VCMLA now execute in A32 and T32. Standalone
AArch32 takes the feature from the saved or configured `ID_ISAR5.VCMA`.
Mixed-width PEs derive it from `ID_AA64ISAR1_EL1.FCMA` for both AArch64 MRS
and AArch32 MRC. Effective VCMA requires value 1, the D32 bank, SIMDInt,
and SIMDSP. FP16 operands separately require SIMDHP=2. The standalone
reset profile reports VCMA=0. The guest readback and instruction gate use
the same dependencies and retain the raw state representation.

Invalid Q register pairs and absent features report Undefined before FP
access traps. Thumb skips a failed IT predicate and selects Undefined for
an executed IT slot. Each pair uses the Advanced SIMD standard FP controls.
VCMLA fuses the multiply and add with a single rounding, and the indexed
form samples its complex source before writing any destination register.
Results update FPSCR cumulative flags. Execution takes O(p) time and
constant extra storage, with at most four complex pairs.
[Arm DDI0597 ID032025, VCADD pages 799–801 and VCMLA pages 839–844](../specifications/arm/aarch32-isa-2025-03.pdf)

LLVM MC verified identical architectural words for the A1 and T1 forms.
QEMU 11.1.2 executed 88 legal `max` cases and 88 Cortex-A15 Undefined
controls. The 44 distinct legal result vectors are replayed in both states
with full D-register and FPSCR comparisons. They cover both element and
vector widths, all rotations, indexed aliasing, fused rounding, and NaN
and subnormal handling. The A32/T32 SMIR lifters report these operations as
unsupported for interpreter fallback. Physical AArch32 execution and
the remaining FP profile audit remain open.
[QEMU replay vectors](../../tests/suites/backend/a32_fp_controls/complex-qemu.tsv)

## AArch32 FEAT_DotProd

The previous executor returned Undefined for `VSDOT` even with the DP
feature bit set. Vector and indexed `VSDOT` and `VUDOT` now execute in A32
and T32. Standalone AArch32 takes DP from its saved or configured
`ID_ISAR6.DP`. Mixed-width PEs derive it from `ID_AA64ISAR0_EL1.DP` and
expose the same effective field through AArch64 MRS and AArch32 MRC.
Readback and execution require DP=1, a D32 register bank, and SIMDInt.
The standalone reset profile reports DP=0. The saved field uses the
existing format.
[Arm ID_ISAR6](https://developer.arm.com/documentation/111107/2026-03/AArch32-Registers/ID-ISAR6--Instruction-Set-Attribute-Register-6)

Absent features and invalid Q register pairs select Undefined before FP
access traps. A failed Thumb IT predicate skips the instruction. An executed
IT slot selects Undefined. Each result lane adds four byte products to the
32-bit accumulator modulo 2^32 and preserves FPSCR. A signed byte product
ranges from -16,256 to 16,384 and an unsigned product ranges from 0 to 65,025.
Both four-product sums fit in a signed 32-bit temporary. The indexed form
reads its source before either half of the destination is written.
Execution takes O(lanes) time and constant extra storage for at most four lanes.
[Arm DDI0597 ID032025, VSDOT pages 1325–1328 and VUDOT pages 1446–1449](../specifications/arm/aarch32-isa-2025-03.pdf)

LLVM MC verified 18 A1/T1 encoding pairs. QEMU 11.1.2 completed 36
enabled cases with `max` and reported Undefined with unchanged registers
and FPSCR for all 36 Cortex-A15 controls. The replay covers both
signednesses, both vector widths, both indexed lanes, high registers,
aliasing, and 32-bit wrap. RAX also exercises reserved feature levels,
the D16 and SIMDInt prerequisites, invalid register pairs, and HCPTR trap
priority. All 47,660 tests across `a32_fp_controls`, `arm`, `arm_vfp_a32`,
and `isa_oracle` passed on Apple Silicon. The SMIR lifters use interpreter
fallback for this instruction family. Physical AArch32 execution and the
remaining FP audit stay open.
[QEMU replay vectors](../../tests/suites/backend/a32_fp_controls/dot-product-qemu.tsv)

## AArch32 FEAT_AA32I8MM

`VSMMLA`, `VUMMLA`, `VUSMMLA`, `VUSDOT` and `VSUDOT` now execute in
A32 and T32. The standalone CPU selects the feature with
`ID_ISAR6.I8MM=1`. A mixed-width CPU requires the saved
`ID_ISAR6_EL1.I8MM=1` selection, `ID_AA64ISAR1_EL1.I8MM=1`, and
AArch32 EL0 support. Both use the effective D32 and SIMDInt checks for
ID readback and instruction admission. The default AArch32 selection
is absent. The existing saved ID field carries the selection.
[Arm Feature Names, page 41](../specifications/arm/audit-reference-inputs/feature_names_109697_2025_09_en.pdf)

The matrix forms reuse the A64 `MatMulAdd` arithmetic. Each result
lane accumulates eight products of bytes into a 32-bit lane. The dot
forms accumulate four products and select the signedness of each
source separately. Each intermediate product has magnitude at most
65,025, so the largest sum of products has magnitude at most 520,200
and fits in `i32`. The destination addition wraps modulo 2^32.
Execution uses bounded time and constant auxiliary storage per
instruction. The result leaves FPSCR and condition flags unchanged.
[Arm DDI0597 ID032025, pages 1355–1356, 1434–1435 and 1450–1457](../specifications/arm/aarch32-isa-2025-03.pdf)
[Arm MatMulAdd pseudocode](../specifications/arm/pauth/shared_pseudocode-2025-12.xml#L48286)

| Assumption | Falsification probe |
| --- | --- |
| The decoded operands select the prescribed widths, register pairs and indexed lane. | LLVM MC agrees on all 32 A1/T1 word pairs. Tests vary odd Q fields and the reserved matrix selector. |
| ID readback and operation admission share a profile. | Test reserved I8MM levels, D16, absent SIMDInt, absent FP16/FP32 SIMD, and competing HCPTR traps. Reimport a mixed-width profile and verify guest ID and execution. |
| T32 checks the predicate before rejecting a restricted IT slot. | A failed predicate skips the operation. A passing predicate reports Undefined ahead of the access trap, with unchanged vector registers. |
| Source operands survive destination aliasing. | Replay mixed signs, vector and indexed overlap, all three matrix operand layouts, high registers and 32-bit wrap with QEMU 11.1.2. |

The baseline returned Undefined for a valid enabled `VSMMLA`. The
candidate matched 64 enabled QEMU `max` cases and 64 Cortex-A15
Undefined controls. All 47,677 tests passed across the five owning
targets on Apple Silicon with `smir-jit`. Unsupported SMIR operations
continue through interpreter fallback. Physical AArch32 execution and
the wider profile and security/debug audit remain open.
[QEMU replay vectors](../../tests/suites/backend/a32_fp_controls/i8mm-qemu.tsv)

## AArch32 JSCVT capability readback

`VJCVT.S32.F64` consumes a binary64 operand. The software AArch32 profile
advertises `ID_ISAR6.JSCVT=1` only when the selected JSCVT field is 1 and
`MVFR0.FPDP` selects VFPv2 or VFPv3 double-precision arithmetic, and
`MVFR0.SIMDReg` selects a D16 or D32 register bank. Guest
CP15 MRC and the mixed-width `ID_ISAR6_EL1` MRS use the same projection as
instruction admission. The selection stored in the CPU context stays intact.
The projection takes constant time and constant auxiliary storage.
[Arm Feature Names, pages 57–58](../specifications/arm/audit-reference-inputs/feature_names_109697_2025_09_en.pdf)
[Arm DDI 0487B.a, G6.2.107](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)

| Assumption | Falsification probe |
| --- | --- |
| An enabled conversion requires an implemented binary64 arithmetic profile. | A32 and T32 MRC advertise the feature when FPDP is absent or reserved, or the enabled conversion fails with a defined FPDP value. |
| The selected profile supplies an implemented FP register bank. | Keep FPDP enabled and compare ID readback and execution with SIMDReg=0, 1, 2, 3 and 15. The denied path must preserve FP state. |
| A mixed-width CPU uses the imported AArch32 profile for both guest ID aliases. | A64 MRS, A32 MRC and A32/T32 execution disagree after importing the MVFR0 value. |

The first correction covered `FPDP`. At `9f583c746`, both extended
regressions still advertised JSCVT with `FPDP=2, SIMDReg=0`. The
register-bank correction passed 640 standalone and 40 mixed-width
configurations, including both ARM and Thumb encodings. All 47,683 tests
passed across the five owning targets on Apple Silicon with `smir-jit`.
Physical AArch32 qualification remains open.

### CP15 feature ID group interception

`HCR.TID3` intercepts EL1 reads of the base CP15 feature ID group when
EL2 is enabled in the current Security state. In the mixed-width model,
Secure EL2 also requires `FEAT_SEL2` and `SCR_EL3.EEL2=1`.
Mixed-width Armv8-A execution also intercepts `ID_MMFR4` and the
additional defined CP15 identification encodings. The selected
`ID_ISAR6` trap applies even when the register reports zero. The same
check admits the trap through mixed-width preflight and selects its
execution outcome before reading the register. The classification uses
constant time and auxiliary space.
[Arm DDI 0487B.a, D7.2 and G6.2, HCR_EL2 and HCR](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)
[Arm ID_ISAR5 register access pseudocode](https://arm.jonpalmisc.com/latest_sysreg/AArch32-id_isar5#access-instructions)

| Assumption | Falsification probe |
| --- | --- |
| An intercepted MRC has no destination or retirement effect. | Run every selected encoding in ARM and Thumb. Require EC `0x03` at EL2, the exact ISS, unchanged R2 and PC, and zero retirements. |
| The feature ID group excludes MIDR, CTR and MPIDR. | Enable TID3 and issue those otherwise adjacent reads. Require the normal access outcome. |
| A hypervisor can intercept a read whose value the mixed-width CPU does not supply. | Compare the same MRC with TID3 set and clear. The clear case preserves the existing mixed-width availability check. |
| Secure EL1 uses TID3 when EL2 is enabled for Secure state. | Read `ID_ISAR5` in ARM and Thumb with Secure EL2 enabled, with `SCR_EL3.EEL2` clear, and with `FEAT_SEL2` absent. Also clear TID3 as a control. Check the EL2 trap, syndrome, PC, R2 and retirement count. |

The parent continued after a Non-secure EL1 `ID_PFR0` read with TID3
set. QEMU 11.1.2 trapped all 28 base-group ARM and Thumb reads on each
of its Cortex-A15 and Cortex-A53 models. The Cortex-A53 model trapped
all 30 additional and optional cases with AArch32 EL2. With AArch64 EL2
it matched all 128 syndrome and control probes, including 58 TID3
traps. The Cortex-A15 model did not implement the later encoding traps.
The five owning RAX test targets passed all 47,728 tests. Physical
AArch32 execution remains unverified. The raw results and guest sources are in
`/Users/int/dev/rax-audit-work/four-findings-a32-tid3-2026-11-26/`.

Parent `3913a2180` let the Secure EL1 `ID_ISAR5` read retire with TID3
set and Secure EL2 enabled. QEMU 11.1.2 `max` entered Secure EL1 with
EL3 `ERET` and trapped both the ARM and Thumb instructions to EL2 with
ESR `0x0fea0045`. It reached the follow-up HVC with TID3 clear and the
follow-up SMC with Secure EL2 disabled. All eight reports completed.
The five owning RAX suites passed 47,729 tests. Physical AArch32
qualification remains open.
The guest program and raw results are in
`/Users/int/dev/rax-audit-work/four-findings-a32-secure-tid3-2026-11-26/`.

The configured standalone Armv8-A AArch32 profile applies the extended
CP15 identification group when HCR.TID3 is set. It selects the permitted
trap for its read-as-zero ID_MMFR4. The regression varies the configured
ISA, instruction state, and HCR.TID3 while checking the destination
register, saved PC, syndrome, and retirement. MIDR reads serve as
controls. Revision `48b8c9e45` retired the first selected Armv8-A
ID_MMFR4 read with HCR.TID3 set. The corrected build passed all 123
selected executor, standalone backend, and S3C64xx tests. A QEMU 11.1.2 rerun
reproduced all 256 archived observations byte for byte. The extended group
accounted for 112 observations, including 28 traps on the Cortex-A53 model
with AArch32 EL2. The Cortex-A15 model retired all 56 extended-group reads.
[Arm DDI 0487B.a, HCR.TID3 and ID_MMFR4](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)

### VMRS ID trap priority

For normal AArch32 EL1 execution, `VMRS FPSID` and `VMRS MVFR0–2`
check local coprocessor permission and EL2 FP access before the EL2 ID
trap. The ID trap takes precedence over `CPTR_EL3.TFP`. FPSID uses
`HCR_EL2.TID0`, and the three MVFRs use `HCR_EL2.TID3`. The checks use
constant time and auxiliary space.
[Arm FPSID access pseudocode](https://arm.jonpalmisc.com/latest_sysreg/AArch32-fpsid#access-instructions),
[Arm MVFR0 access pseudocode](https://arm.jonpalmisc.com/latest_sysreg/AArch32-mvfr0#access-instructions),
[Arm MVFR1 access pseudocode](https://arm.jonpalmisc.com/latest_sysreg/AArch32-mvfr1#access-instructions),
[Arm MVFR2 access pseudocode](https://arm.jonpalmisc.com/latest_sysreg/AArch32-mvfr2#access-instructions)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| Normal EL1 execution takes the ID trap before the EL3 FP trap. | High | Set the applicable TID bit and `CPTR_EL3.TFP`. For each register in ARM and Thumb, require EL2 EC `0x08`, the exact ISS, unchanged R2 and PC, and zero retirements. |
| Each control retains its own priority. | High | Clear the TID bit to observe EL3 EC `0x07`. Set `CPTR_EL2.TFP` to observe EL2 EC `0x07`. Clear CPACR permission to observe Undefined ahead of both traps. |
| The guest executes outside halted Debug state. | Medium | The Arm register pseudocode has a separate `EL3SDDUndefPriority()` path for `EDSCR.SDD` in halted Debug state. The regression checks ordinary guest instruction execution. |

Parent `b59e6eaf7` reported EL3 EC `0x07` for the first combined FPSID
case. In 48 QEMU 11.1.2 `max` guests, the eight combined TID and EL3 TFP
cases also selected EL3. QEMU's VMRS translator checks general FP access
before calling its HCR ID trap helper. The remaining 40 cases exercised
each individual trap, EL2 TFP priority, local Undefined, and ordinary
read completion. RAX implements the priority in Arm's per-register
access pseudocode. All 47,730 tests across the five owning suites passed.
Physical AArch32 qualification and halted Debug state remain open.
[QEMU 11.1.2 VMRS translator](https://github.com/qemu/qemu/blob/v11.1.2/target/arm/tcg/translate-vfp.c#L722-L798)

The guest code and raw results are in
`/Users/int/dev/rax-audit-work/four-findings-a32-vmrs-id-priority-2026-11-26/`.

## AArch32 execution below EL2 without EL3

On the represented Non-secure PE without EL3, `HCR_EL2.RW` selects the
EL1 execution width. With `RW=0`, guest `ERET` can enter AArch32 EL1 or
EL0. The saved `SCR_EL3` slot has no effect on either decision. The FP
access path uses this same EL1 width when interpreting `FPEXC.EN`. With
EL1 in AArch32, arithmetic first checks `FPEXC.EN`, then checks
`CPTR_EL2.TFP`. The width check uses constant time and space.
[Arm ELStateUsingAArch32K](../specifications/arm/pauth/shared_pseudocode-2025-12.xml#L45817),
[Arm IsSecureBelowEL3](../specifications/arm/pauth/shared_pseudocode-2025-12.xml#L46678),
[Arm AArch32 FP access ordering](../specifications/arm/pauth/shared_pseudocode-2025-12.xml#L2086)

| Assumption | Falsification probe |
| --- | --- |
| The no-EL3 PE implements Non-secure EL2. | Confirm that ID_AA64PFR0_EL1 reports absent EL3 and that ERET enters A32 and T32 at both lower levels with HCR_EL2.RW=0. |
| FPEXC.EN has priority over the higher FP trap when EL1 uses AArch32. | Arm CPTR_EL2.TFP, vary FPEXC.EN, and check the exception class, destination EL, original PC, FP state, and retirement count. |

On the parent, ERET loaded the expected PC but remained in AArch64 EL2h
when the saved SCR_EL3 slot held zero. The corrected software backend
passed all eight combinations of ARM or Thumb, EL0 or EL1, and FPEXC.EN
clear or set. The denied FP instruction retains its PC, state, and
retirement count in every case. The complete `a32_fp_controls`,
`a32_fp_pairs`, `arm`, `arm_vfp_a32`, and `isa_oracle` binaries passed
47,682 tests on Apple Silicon.
[Owning regression](../../tests/suites/backend/a32_fp_controls.rs)

QEMU 11.1.2 confirmed entry in both encodings and modes. Twelve of
sixteen probes matched the pinned access order or its controls. QEMU
selected the EL2 FP trap in the four combined cases with FPEXC.EN clear
and CPTR_EL2.TFP set. With CPTR_EL2.TFP clear, QEMU distinguished local
Undefined Instruction from a completed FP operation in all eight cases.
The pinned QEMU translator tests the exception target before the enable
bit, which accounts for the observed priority. The pinned Arm access order
governs the priority case. Physical AArch32 qualification remains open.
[QEMU v11.1.2 VFP access check](a32-fp-controls/references/qemu-11.1.2/target/arm/tcg/translate-vfp.c#L219)

The unfiltered Apple Silicon library run passed 13,277 tests with zero
failures and five ignored. It tested these source files over
`b8e1c9b8e0a3d0023187594616c06a0756210f42` with the PC virtual-wire and
software-disable LVT masking changes also applied.

## Effective SCR_EL3.RW and AArch32 below EL2

On the modeled PE with EL3, a Non-secure EL2 that supports only
AArch64 makes `SCR_EL3.RW` effectively 1. EL1 still follows
`HCR_EL2.RW`. If both privileged lower levels are AArch64-only,
`SCR_EL3.RW` is also effectively 1. These width decisions leave the
stored register intact. When EL1 is AArch64, AArch32 EL0 ignores the
stored `FPEXC.EN` value. Selection takes constant time and space.
[Arm EffectiveSCR_EL3_RW](../specifications/arm/pauth/shared_pseudocode-2025-12.xml#L46017),
[Arm ELStateUsingAArch32K](../specifications/arm/pauth/shared_pseudocode-2025-12.xml#L45817),
[Arm AArch32 FP access ordering](../specifications/arm/pauth/shared_pseudocode-2025-12.xml#L2086)

| Assumption | Falsification probe |
| --- | --- |
| Non-secure EL1 follows HCR_EL2.RW when the stored SCR_EL3.RW bit is clear and EL2 supports only AArch64. | Attempt ERET to ARM and Thumb Supervisor mode. With HCR_EL2.RW set, require IL and the original EL3h. With it clear, require AArch32 EL1. |
| AArch32 EL0 under an AArch64 EL1 treats FPEXC.EN as enabled. | Execute VADD after guest ERET with FPEXC.EN clear. Require its binary32 result, advanced PC and one retirement. Repeat with AArch32 EL1 and require the denied instruction to preserve registers, PC and retirement. |
| Secure EL1 without Secure EL2 follows the stored SCR_EL3.RW selection when AArch32 EL1 is present. | Repeat the guest transitions with SCR_EL3.NS clear and both HCR_EL2.RW values. |

The parent entered AArch32 Supervisor mode where ERET should have set IL.
The corrected CPU passed all 16 mixed-width and FP-access configurations.
The five complete A32 and ISA oracle test binaries passed 47,683 tests on
Apple Silicon. QEMU 11.1.2 separately ran six A64, ARM and Thumb EL0
controls on Cortex-A76 and Neoverse-N1 models with AArch64-only EL1 and EL2.
Each model retired the FP instruction before the following Undefined.
Those model controls cover the all-AArch64 privileged profile. The mixed
EL1 profile uses the pinned Arm pseudocode and the RAX regression.

The unfiltered native Intel Linux KVM library passed 14,231 tests with zero
failures and 99 ignored. It tested these source files over
`e0c83ee4e6ae82f046638028e2e4e40f8650d741` with the other
checkpoint and exception-return changes applied. The raw log SHA-256 is
`f48aed218dd82309d1c21e32172419db29f73e214e282f9b31a2e1890a619e04`.

## Original ARM audit replay

The audit author's `audit_arm/repro_full_cpu.rs` ran unchanged against the
published software CPU implementation at
`dacaae9ab251703aedeab104b6a5f3f332ebe770`. The source SHA-256 is
`d4d06f509b2df4d2c34dc8d723ca8aa80ffdead7e04ecada5a7b1bf0befa1285`.
All six A32 scalar FP cases now agree with the expected S0 and FPSCR values in
section 5.3. The six A64 FP controls reproduced their original output
byte-for-byte. The seven A64 memory cases returned the expected values or
public fault classes and addresses. The harness does not expose walk levels.
[Original audit](audit-2026-10-source/audit_root_en.md#53-distinguishing-a32-fp-failures-from-passing-a64-controls)

The isolated source projection copied the original file into `examples/`
and used `cargo +stable run --locked --no-default-features --features
x86_64-suite,smir-jit,hvf,debug --example audit_arm_replay`. The comparison
checked the original case order and all printed result bits, status bits,
and public memory fault fields. Replay stdout SHA-256 is
`fad241e33c6369474152d55111d72d2a2baab8baa7cb3d1a3f711526e99d9716`.
Optional profiles, security and debug controls, and physical A32 execution
remain open.

## AArch32 differential CPU state

The `arm_diff32` target now installs D0–D31 and FPSCR in an AArch32 user CPU
and executes the instruction through the ordinary fetch, decode, and step
path. It then reads those registers, FPSCR, the successor PC relative to the
instruction, NZCVQ/GE/T, the integer registers, and the scratch window. Every
successful comparison checks those fields. Before this change the audit replay's
division-by-zero case reported its input value `0x3f800000` and FPSCR `0`.

The reference guest uses the Linux AArch32 signal ABI. It checks that execution
reaches the trailing breakpoint, bounds the VFP frame walk to `uc_regspace`,
and reports whether it captured D0–D31 and FPSCR. The driver rejects incomplete
or invalid records. The ARM differential job installs the cross compiler and
sysroot and requires a working oracle. The oracle binary is built inside
Cargo's temporary target directory. [Linux AArch32 signal frame](https://github.com/torvalds/linux/blob/master/arch/arm/include/asm/ucontext.h)

The six audit inputs cover infinity, quiet NaN, division by zero, invalid
division, upward rounding, and flush-to-zero. Linux QEMU 5.2.0 with `-cpu
cortex-a15` matched the raw results and flags in both ARM and Thumb. Enabling
the integer sweeps exposed host arithmetic overflow in `SMMLA`/`SMMLS` and
`SSAT #32`. Rotated T32 `SXTB`, `SXTH`, `UXTB`, and `UXTH` also lost the
decoded source register and rotation. The arithmetic corrections keep the
architecture's result bits at their signed boundaries. The T32 extensions
now use the encoding's source and rotation fields, with separate A32 and T16
controls.
[Arm instruction pseudocode](../architecture/arm/asl/arm_instrs.asl)

All 46,332 Cortex-A15 cases matched across seven oracle batches, including
the 12 VFP replays. Four complete integration binaries passed 47,394 tests
with no ignored cases on Linux AArch64. All 57 AArch32 executor unit tests
also passed. Forcing a nonexistent cross compiler failed the required mode
and produced an explicit skip in optional mode.
The qualification receipt and logs are under
`/Users/int/dev/rax-audit-work/four-findings-a32-differential-state-2026-11-24`.

| Assumption | Falsification probe |
| --- | --- |
| The driver compares post-instruction FP and execution state. | Replay the six audit inputs in both execution states. Independently corrupt D31, FPSCR, PC and T and require all four differences to appear. |
| The reference record belongs to the instruction that reached the sentinel. | Compare normalized PC across ARM, T16 and T32. A missing VFP frame, wrong wire version, failed process or incorrect record count must fail the test. |
| Integer arithmetic stays within architectural result widths. | Exercise signed accumulation and round-only overflow, shifted `SSAT #32` with Q clear and set, and all four legal rotation amounts with byte and halfword extension. |

Run locally on Linux with `qemu-arm`, `arm-linux-gnueabihf-gcc`, and the
armhf C sysroot installed.

```sh
A32DIFF_REQUIRE=1 cargo test --locked --no-default-features --features guest-arm --test arm_diff32 -- --nocapture
```

High-impact coverage stays open for the remaining optional FP profiles,
security/debug controls, and physical AArch32 execution.

## A32 and T32 CP10 transfer allocation

The decoder returns Undefined for opcodes 1 through 6 in the conditional
CP10 core-transfer space. Opcode 0 selects the single-register VMOV
encoding. Opcode 7 selects the floating-point system-register transfer.
The check takes constant time and storage.
[Arm DDI 0597 ID032025, pages 1492 and 1525](../specifications/arm/aarch32-isa-2025-03.pdf)

| Assumption | Falsification probe |
| --- | --- |
| Opcodes 1 through 6 are unallocated for both transfer directions. | Vary all extension and core register fields in both ARM and Thumb. Require the Undefined decode for all 6,144 combinations. |
| The allocation decision precedes higher-level FP permission checks. | Attempt both transfer directions in a mixed-width PE with CPTR_EL2.TFP armed. Require the Undefined diagnostic, unchanged register state and PC, and zero retirement. |
| The allocated transfers still reach their intended decode. | Compare both single-register VMOV directions and VMRS/VMSR against LLVM MC and a Cortex-A15 QEMU guest in both instruction sets. |

The parent classified `0xee200a10` as a generic MCR. The independent
LLVM MC and QEMU 11.1.2 controls each matched 32 cases, including the
24 rejected encodings and eight allocated transfers. In QEMU the
rejected cases entered the guest Undefined vector with the expected
ARM or Thumb state.

On macOS arm64, the five complete Cargo targets passed with no ignored
or filtered cases. The results were 198 in `a32_fp_controls`, 5 in
`a32_fp_pairs`, 46,850 in `arm`, 529 in `arm_vfp_a32`, and 102 in
`isa_oracle`. The complete run log has SHA-256
`1f60cb5ef4a2fa844f37642b5b0307797883acd6a39f073a9f65b7b41f477ab7`.
The independent 64-result oracle log has SHA-256
`fb85f24e1f7418943cc3ee90cbfff7f1aacda6dc0b94a0d3e1ad74e5cb50806c`.

## CP10 and CP11 pair and memory allocation

Reserved encodings in the conditional CP10/CP11 64-bit transfer and
load/store space select Undefined Instruction after the allocated VFP
decoder paths. The shared decoder applies the same allocation rules to
T32. The selected check takes constant time and storage.
[Arm DDI 0597 ID032025, pages 1490–1491 and 1523–1524](../specifications/arm/aarch32-isa-2025-03.pdf)

| Assumption | Falsification probe |
| --- | --- |
| A reserved FP prefix cannot execute a generic coprocessor operation. | Vary the reserved D, o3, opc2 and P/U/W partitions across ARM, Thumb, CP10 and CP11. The rejected encoding must preserve CPU state and retirement even with an FP trap armed. |
| Allocated neighboring transfers retain their decode. | Compare two-core-register VMOV, scalar VLDR and VSTR, and CP15 MCRR/MRRC in both instruction sets. |

The parent decoded `0xec400a00` as MCRR. The regression exercises
14,336 reserved decode combinations, 56 mixed-width executions and 12
neighboring decode controls. LLVM MC and QEMU 11.1.2 agreed on all 64
independent cases. QEMU ran 56 guest Undefined Instruction cases and eight
allocated transfer controls on Cortex-A15. Its data-address controls used
mapped, aligned RAM. The independent log SHA-256 is
`ead7065e7f4638fbb9c4e0b297b141832c88fa0cc45c1b63c44aed48a7f8dd97`.

The five unfiltered owning targets passed 47,651 tests on native Intel
Linux with `smir-jit`. The runs reported zero failures, ignored cases,
and filters. The complete Cargo test log SHA-256 is
`760df3090fd5fb1689726e04baae1fd0132c474e60e531bf06d43d66b70e28eb`.

## CP8 and CP9 pair and memory allocation

The conditional A32 and corresponding T32 decoder selects Undefined for the
unallocated size-00 and size-01 pairs and for unallocated scalar memory forms.
Size 01 (`CP9`) retains the immediate FP16 `VLDR` and `VSTR` forms. The check
takes constant time and storage.
[Arm DDI 0597 ID032025, pages 1490–1491 and 1523–1524](../specifications/arm/aarch32-isa-2025-03.pdf)

| Assumption | Falsification probe |
| --- | --- |
| Conditional allocation depends on size and the P/U/W partition. | Vary the A32 condition, direction, D bit and low-field samples. Check every P/U/W partition in A32 and T32, and keep both address signs as positive FP16 controls. |
| A reserved prefix selects Undefined before higher-EL FP access. | Arm CPTR_EL2.TFP and check the diagnostic, retirement, PC, and register state for CP8 and CP9 pair and memory words. |
| Unconditional complex SIMD is a separate allocation. | Decode `VCMLA.F16` and `VCADD.F32` in both instruction sets and compare with LLVM's disassembly. |

The parent decoded `0x0c010800` as `STC` and failed the mixed-width Undefined
check for `0xec410810`. QEMU 11.1.2 `max` took the Undefined vector in all 56
reserved cases and completed all ten allocated controls. The witness compares
D0, D1, FPSCR and an aligned 32-bit RAM location after each instruction. The
FP16 store controls also check preservation of the adjacent halfword. The
observation SHA-256 is
`56eedc100e578aa819c6ac46a5a7a32dc4630d11290f3e0447885d7487b876d7`.

The seven unfiltered integration targets passed 47,762 tests on macOS arm64,
including ARM and Thumb SMIR JIT, with zero ignored cases. The mixed-width
regression passed eight reserved transfer probes with CPTR_EL2.TFP enabled.

## AArch32 crypto capability readback before instruction support

The earlier AArch32 ID_ISAR5 projection cleared the AES, SHA1 and SHA2 fields.
The current profile admits those fields with the corresponding interpreter
support and feature selection.
[AArch32 Advanced SIMD crypto](a32-crypto/README.md)

The AES field also governs the 64-bit polynomial multiply form. The
software AArch32 decoder had no execution support for these encodings.
The projection preserves other represented AArch32 capabilities and
the raw checkpoint fields. AArch64 ID_AA64ISAR0 crypto reporting uses
its own feature view. The mask takes constant time and storage.
[Arm DDI0487B.a, ID_ISAR5_EL1 field descriptions](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)

| Assumption | Falsification probe |
| --- | --- |
| Disabled AArch32 crypto forms stay Undefined even with nonzero saved ID fields. | Assemble the raw instruction families with LLVM. Execute each A32/T32 encoding with the raw ID values enabled and require Undefined and unchanged SIMD data. |
| Readback masks the same fields through CP15 and AArch64's AArch32 alias. | Import feature images with both defined and reserved values. Read from ARM and Thumb, then compare the AArch64 alias and unchanged AArch64 crypto controls. |
| Narrow polynomial multiplication has a separate allocation. | Execute VMULL.P8 in ARM and Thumb under the same setup and require completion. |

The unchanged decoder rejected 30 encodings for AArch32 AES, SHA and
VMULL.P64 across the two instruction sets, and executed both VMULL.P8
controls. Its output SHA-256 is
`c0a04cf7442941ba28aa0a89ec44c8aa872440254755cc24c4fb4712fd7c62a0`.
QEMU 11.1.2 Cortex-A15 rejected the same 30 inputs and ran both P8
controls with AArch32 ID_ISAR5=0. The QEMU max model reported nonzero
fields and ran all 32 inputs. These runs exercise decoded allocation
and the feature contrast on an independent model. The Cortex-A15 and
max output SHA-256 digests are
`0ad4da6178bbdcff3b5ab5d6f54e2fc7194d5a4873fb70cc183c18cb29eecbd4`
and `a38f6623d1ebc218a93fb38ba2b38d11f172c3dfcf6ccdf208ec6aa3d29cbba9`.

Before the fix, both restored-profile readback tests failed on physical
Intel Linux. The standalone test read `0x01001120` instead of
`0x01000000`. The mixed-width test read `0x1100fff1` instead of
`0x11000001`. Both passed with the projection in place. The five
unfiltered owners passed all 47,651 tests across `a32_fp_controls`,
`a32_fp_pairs`, `arm`, `arm_vfp_a32`, and `isa_oracle`. The combined
passing log SHA-256 is
`022553e1317fdde2e83e2ac3c1f46fdd53623cfa41a12367eb7b97a6b11adda5`.

## Retirement after restoring the maximum instruction counter

A standalone AArch32 checkpoint accepts every unsigned 64-bit retirement
counter value. Successful ARM and Thumb retirement now increments it modulo
2^64. The shared budget runner measures the delta with wrapping subtraction.
Exception entry leaves the counter unchanged.

| Assumption | Falsification probe |
| --- | --- |
| A decoded FP instruction can retire across the counter boundary. | Start at `u64::MAX` in each instruction set, directly and after loading the same saved state into a fresh vCPU. Require one retired unit, counter zero, PC advanced by four bytes and the exact destination bits. |
| FP access denial remains nonretiring at the boundary. | Repeat with FPEXC.EN clear. Require the Undefined Instruction vector, the original destination bits and the maximum counter value. |

A public-API probe restored a `RAXA3202` record containing `u64::MAX`
and triggered the old debug overflow while retiring `VADD`. The baseline
log SHA-256 is `9ac45392dd8e5d404e2a0e821b298f8a99f7dd279d6f91d6b462d19627f92481`.
The direct and restored ARM and Thumb regression passed on Intel Linux.
The unfiltered library and ten integration targets passed 61,985 tests,
with 100 opt-in tests ignored. The combined log SHA-256 is
`7d26dd5fd5e3b583e9f725f1ccc9219b78bff2a5a9c9ab4abbe5ef477dacc7c8`.

## Short-vector reporting on Armv8-A

The Armv8-A software PE returns zero in MVFR0.FPShVec[27:24] through
both AArch64 `MRS MVFR0_EL1` and AArch32 `VMRS MVFR0`. Scalar execution
uses that same effective value. The profile uses read-as-zero and
write-ignored behavior for FPSCR.Len and Stride. In the trapping profile,
FPEXC32_EL2.TFV consequently reads as one and ignores writes. The
projection is a constant-time mask and preserves the raw imported
MVFR0 record. The standalone legacy AArch32 executor still supports its
optional ARMv7 short-vector profile.
[Arm DDI0487B.a D7.2.32, D7.2.75 and G6.2.107](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)

| Assumption | Falsification probe |
| --- | --- |
| Both register views use the Armv8-A field and preserve unrelated capabilities. | Import all 16 field values. Read the complete word in AArch64 and AArch32, then export and compare the original raw value. |
| The execution profile uses read-as-zero short-vector controls. | With a reserved raw FPShVec value, write Len, Stride and DN in ARM and Thumb. Verify FPSCR retains only DN and that scalar VADD produces the expected result and retires. |

On parent `99187938a`, the first regression exposed FPShVec=1 through
the AArch64 alias and the second raised Undefined on scalar VADD with a
reserved raw field. The baseline log SHA-256 is
`afb58b1548200b3e6971de3c8c8d69da2be362b4c214bf8ae8ec24326cd75a93`.
Two pre-existing FPEXC tests expected TFV to read zero when an imported
FPShVec field was nonzero. Their updated assertions exercise imported
and default IDs, write-ignored TFV, the VHE permission matrix, and
EL1 rejection. The old expectations failed with a readback of
`0x6400079f` and a comparison value of `0x6000079f`.

QEMU 11.1.2 Cortex-A53 and Cortex-A57 controls reported the same
`0x10110222` through both MVFR0 views in all four ARM and Thumb cases.
Those models retained the written Len and Stride fields in FPSCR.
After clearing those fields, both models retired VADD with the expected
binary32 result. The model log SHA-256 is
`17bb24230c79bc429bb5e7e0594ce0b662f3bb2b07b1e32d038f3f837d7e0f6b`.
Physical AArch32 behavior remains unverified.

The unfiltered macOS Arm64 integration targets passed 47,687 tests with no
failures or ignored cases. This includes 201 `a32_fp_controls`, 5
`a32_fp_pairs`, 46,850 `arm`, 529 `arm_vfp_a32` and 102 `isa_oracle` tests.
Two macOS library runs received SIGKILL before their result summaries. The
second used test optimization level 1, SHA-256 optimization level 3 and
three test threads. Both logged successful execution of the two changed
FPEXC unit tests. The interrupted log SHA-256 digests are
`e4bdbc457ffc36ac0c7182f87c80af23d05c4d6a98749d61c8a6671167bcc8ee`
and `97689566360df5c38b854dbc75b61c662140bd395b51a05d0b07eff71695ed60`.

The physical Intel Linux run hit its 6,800 s command limit while running
the library's detached PC interrupt checkpoint tests. It recorded no
failures before interruption. The partial log SHA-256 is
`b956027273c3390ab2f2709416188be768c1f461896b3e4ef58f91d4c15c6884`.

The macOS Arm64 library run with the same four FP input files and the
parallel HVF candidate passed 11,078 tests, with five ignored and no
filters or failures. Two stopped RISC-V GSC test subprocesses completed
after receiving SIGCONT. The source of the stops is unknown. The passing
log SHA-256 is
`cc9d98fb75058880c735dd16772d033543445daf976a3c282e37d3fc6274a349`.

## Reserved scalar data-processing and core transfers

After matching the scalar floating-point data-processing prefix, ARM and
Thumb now decode unallocated opcode and precision combinations as Undefined.
After the allocated FP16 transfer has been selected, CP8 and CP9 core-transfer
words also decode as Undefined. These allocation checks use constant time and
space and run before FP permission checks and architectural effects.
[Arm DDI0597 ID032025, printed pages 1492–1496 and 1526–1530](../specifications/arm/aarch32-isa-2025-03.pdf)

The parent decoded `0x0e800a40` as CDP and successfully executed reserved word
`0xee000810` through the generic coprocessor path. The regression checks
predicate-independent allocation across the conditional ARM space, rejection
with CPACR, HCPTR and FPEXC denial states, unchanged mixed-width register
state and retirement, and rejection by both SMIR lifters.

| Assumption | Falsification probe | Result |
| --- | --- | --- |
| The reserved encodings take Undefined Instruction with FP enabled. | Run a bare-metal guest with an Undefined vector and a separate completion marker. Include the adjacent allocated instruction in each case and check that it reaches completion. | QEMU 11.1.2 `max` took Undefined for all 10 reserved ARM/Thumb cases and completed all 12 allocated controls, including the unconditional VFMAL adjacent to the CP8 word. |

The QEMU receipt SHA-256 is
`b9bd55d650a09c6571550236b134a61ab98035667b2ed04fad32b3e4200c7612`.
The five complete RAX integration targets passed 47,690 tests with zero
failures or ignored tests. The initial ARM run received SIGKILL. Its complete
46,850-case rerun used two test threads. Physical AArch32 execution remains
unverified.

## Single-register VMOV reserved fields

A32 A1 and T32 T1 mark bits 6:5 and 3:0 of the CP9 `VMOV.F16` and
CP10 `VMOV` single-register core transfers as `(0)`. RAX selects
Undefined Instruction for nonzero values at decode, before dispatch to
FP access checks. Undefined is one of the permitted Armv8-A outcomes
for these fields. The archived ASL represents them as `x` in its opcode
matcher. That representation identifies the instruction class, while
the encoding diagrams and SBZ rules govern the permitted outcomes.
Canonical transfers retain the existing core and single-register
operands. The check takes constant time and storage.
[Arm DDI 0597 ID032025, pp. 1094–1096](../specifications/arm/aarch32-isa-2025-03.pdf)
[Arm DDI 0487B.a, § K1.1.9](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)

| Assumption | Falsification probe | Result |
| --- | --- | --- |
| Both instructions have the same SBZ positions. | Exercise all 64 combinations, all 16 core and 32 scalar register selectors, both directions, and both instruction sets in RAX. Run all 64 combinations at S3 with FP enabled on QEMU. | The CP10 and CP9 baselines classified `0xee002a11` as MCR and `0xee002911` as VMOV.F16, respectively. The QEMU matrix returned Undefined on 756 nonzero cases and the expected copied value on all 12 canonical cases. |
| The selected Undefined outcome preserves state and the ARM predicate. | Compare all GPRs, D registers, FPSCR and CPSR on the standalone path. Use an Armv8.2-A mixed-width profile with CPTR_EL2.TFP enabled and canonical transfers as trap controls. | The baseline already rejected the tested CP10 words in standalone execution. The corresponding nonzero CP9 fields selected the FP16 transfer. |

The independent reference was QEMU 11.1.2. Its Cortex-A15 and `max`
512-case single-precision guest log SHA-256 is
`82bedb295362ef4e60e01ed6c027dbbc0228864f6e598d98163947ff0d9dca9c`.
Its FP16-capable `max` 256-case guest log SHA-256 is
`7266d44a12e635aaad37f28b2cc0db4ac95b0157fa86c532529e61a99ad7aa88`.

The final macOS Arm64 run passed all 47,695 tests across five complete
targets. The totals were 203 `a32_fp_controls`, five `a32_fp_pairs`,
46,850 `arm`, 535 `arm_vfp_a32`, and 102 `isa_oracle`. The mixed-width
control uses Armv8.2-A so canonical `VMOV.F16` reaches the FP access trap.
The first mixed-width control used the default Armv8.0-A profile, which
rejected canonical `VMOV.F16` at feature admission.

Physical AArch32 qualification and the remaining optional profile, security
and debug controls stay open.

## VMRS and VMSR reserved fields

The shared A32 and T32 decoder selects Undefined Instruction for `VMRS` and
`VMSR` when any bit in [7:5] or [3:0] is set. Bit 4 remains the register-transfer
selector. The encoding diagrams mark the checked bits `(0)`, and Armv8-A
permits selecting Undefined for those values. The decoder checks the fields
with a constant-time mask before FP access checks can read or write state or
select an FP access trap. The existing conditional execution rules still
apply. [Arm DDI 0597 ID032025, pp. 1124–1125 and 1127–1128](../specifications/arm/aarch32-isa-2025-03.pdf)
[Arm DDI 0487B.a, § K1.1.9](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)

| Assumption | Falsification probe | Result |
| --- | --- | --- |
| The two transfer directions share the same seven SBZ bits in A32 and T32. | For each encoding, vary all 127 nonzero field patterns over the tested GPR and special-register selectors. Check the corresponding zero-field decode. | The parent decoded `0xeef00a11` as `VMRS`. The candidate classified all 34,290 nonzero combinations as Undefined and retained all 272 canonical decodes, including `VMRS APSR_nzcv, FPSCR`. |
| Reserved forms select Undefined before a competing FP access trap when the predicate passes. | Compare GPRs, FPSCR, FPEXC and CPSR on the standalone path for passing and failing predicates. Compare canonical controls with CPTR_EL2.TFP set on the mixed-width path. | The parent executed `0xeef12aff` and returned `Continue`. The candidate preserved state and retirement on rejection and preserved state when the predicate failed. Canonical controls retained the EL2 FP access trap. |
| The guest Undefined marker distinguishes rejection from a retired instruction. | Reset R2 and FPSCR before each word, set the marker only in the Undefined vector, and verify both values after resuming. Include the zero-field read and write as positive controls. | On QEMU 11.1.2, `cortex-a15` and `max` agreed in A32 and T32. All 1,016 nonzero FPSCR transfers took Undefined and preserved R2 and FPSCR. All eight canonical transfers retired with the expected register effects. |

The pre-fix regression log SHA-256 is
`d1deef0a137eb1c6aca8395d012798f56b46bb2365535b4c0e9172ce28086462`.
The independent QEMU receipt SHA-256 is
`cba3049e0b9605bc35e3ca1ae959c592c1e9bd3811de6eb3df729d4d2eee95b3`.
On macOS Arm64, five unfiltered targets passed 47,697 tests with no failures
or ignored cases. The targets were `a32_fp_controls` (205), `a32_fp_pairs` (5),
`arm` (46,850), `arm_vfp_a32` (535), and `isa_oracle` (102). The combined
log SHA-256 is
`ba5748685ede5bed8b562427ce69f74dcddd4ef471f05c198247d8bd7e4fe39b`.
Formatting, whitespace and scoped Clippy checks passed. The unfiltered
library run reproduced the existing Darwin code-signing failure. The isolated
rerun returned `EINVAL` where the test expects `EPERM`. Its log SHA-256 is
`2c07b7fc49ab9a8ef95a4e4ef6866ac87f034f2957d3678eacddea4a886d2a30`.
[Prior PC checkpoint qualification](pc-machine-checkpoint/README.md#acpi-s5-power-off-across-restore)

The Linux-only `arm_diff32` harness requires `qemu-arm` and was omitted on
macOS. The independent controls ran system-mode guests with `qemu-system-arm`.
Physical AArch32 execution and the remaining profile, security and debug
controls stay open.

## Scalar compare with zero and move-immediate reserved fields

`VCMP` and `VCMPE` against zero mark bits 5 and 3:0 as `(0)` in the A2 and
T2 encodings. Scalar immediate `VMOV` marks bits 7 and 5 as `(0)` in A2
and T2. The shared decoder selects Undefined for nonzero reserved fields
before FP access checks. Register-source variants still use their encoded
source registers, and scalar immediate `VMOV` still uses all eight literal
bits. The decode checks take constant time and space.
[Arm DDI 0597 ID032025, pp. 845–853 and 1105–1108](../specifications/arm/aarch32-isa-2025-03.pdf)
[Arm DDI 0487B.a, § K1.1.9](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)

| Assumption | Falsification probe | Result |
| --- | --- | --- |
| The field masks are shared by A32 and T32 at all three precisions. | Vary every reserved field combination, all 32 destination selectors and all A32 condition codes in the conditional space. Include canonical encodings and adjacent register-source forms. | The parent decoded 96,768 reserved words as FP operations. |
| Reserved encodings reach Undefined before FP access checks. | Exercise A32 and T32 with FP enabled, with local denial or with a higher FP trap armed. Check unchanged FP and general registers, status and mixed-width retirement. | The parent executed `0xeeb50a41` on the standalone path and failed the mixed-width Undefined assertion. |
| The Undefined vector distinguishes rejection from execution in the independent guest. | Seed D0, D1 and FPSCR before each guest word. Check both destination effects and compare flags for canonical words. Check the vector marker and original state for reserved words. | QEMU 11.1.2 `max` rejected all 390 reserved encodings and executed all 18 canonical controls. |

QEMU observation SHA-256 is
`4133bda5c99fca4d44062a56080a5c7af1c97e05addc86779003316e02d780ab`.
The decoder matrix covers 104,448 words from 16 instruction-set and
condition combinations, three precisions, 32 destinations, and 68 field
patterns. Before the fix, 63 of the 68 patterns per combination were
misclassified. The QEMU matrix uses both instruction sets, all three
precisions and all 68 field patterns with one destination.

All five complete targets passed 47,700 tests with zero failures or ignored
cases. The targets were `a32_fp_controls` (208), `a32_fp_pairs` (5), `arm`
(46,850), `arm_vfp_a32` (535) and `isa_oracle` (102). The combined log SHA-256
is `7bcacbb8c8de8bccf826e2803740389832567fb540a93be3c6ba33c1db34f2d4`.
Physical AArch32 behavior for these fields remains unverified.

## Lane VMOV and core-register VDUP reserved fields

Both directions of lane `VMOV` and the core-register form of `VDUP` mark
bits [3:0] `(0)` in A32 A1 and T32 T1. RAX selects Undefined Instruction
for nonzero values before checking FP permissions. The shared decoder
uses a constant-time mask. The condition and Thumb IT rules still apply.
[Arm DDI 0597 ID032025, pp. 920-921, 1103-1104 and 1116-1117](../specifications/arm/aarch32-isa-2025-03.pdf)
[Arm DDI 0487B.a, § K1.1.9](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)

| Assumption | Falsification probe | Result |
| --- | --- | --- |
| Both instruction sets reserve the same four bits. | Vary all 16 field values over 12 transfer forms, every D and core register selector, and both instruction sets. Include canonical and pre-existing invalid operands. | The parent decoded `0xee400b11` as `VMOV` and executed `0xee402b11`. |
| The encoding check precedes FP access and has no data effects. | Compare GPRs, vector registers, FPSCR and retirement on the software paths, with an EL2 access trap armed on the mixed-width PE. Check ARM condition and Thumb IT skips. | Canonical controls reach the intended operation or EL2 access trap. The reserved words preserve register state and do not retire on the mixed-width PE. |
| The independent guest distinguishes Undefined from canonical execution. | Reset R2, D0 and D1 before each word. Check the vector handler marker and original state on rejection. Check the result and untouched registers on canonical operations. | QEMU 11.1.2 `cortex-a15` and `max` rejected all 720 nonzero cases and executed all 48 canonical cases. |

The decode matrix covers 196,608 inputs. The independent QEMU receipt
SHA-256 is `81e00d4b61dfd3e873f57654f087df4675238e75f5655473690fc081a821fa86`.
On macOS Arm64, all 47,708 tests passed across five complete targets with no
failures or ignored tests. The targets were `a32_fp_controls` (216),
`a32_fp_pairs` (5), `arm` (46,850), `arm_vfp_a32` (535), and `isa_oracle` (102).
The combined log SHA-256 is
`a72f67d5233e1e81d22ff1afa60f2fa9d6284f536478923c472ea534e030aceb`.
Physical AArch32 execution remains unverified.

## FPSCR on scalar-only and integer Advanced SIMD profiles

The shared FP system-register transfers are available when the PE implements
scalar FP or Advanced SIMD. An integer-only Advanced SIMD PE can read and
clear cumulative saturation with VMRS and VMSR, and can read its feature
registers and control FPEXC.EN. The same CPACR, FPEXC, privilege and trap
checks apply. The register file by itself admits no system-register access.

FPSCR.QC is available with Advanced SIMD. AHP requires half-precision
conversion and FZ16 requires half-precision data processing. The integer-only
profile selects zero for the unavailable FPSCR fields. A mixed-width PE
updates the AArch64 FPCR and FPSR fields exposed by the AArch32 profile.
The FPSCR projection and commit use constant time and auxiliary space.

| Profile | FPSCR access and applicable field behavior |
| --- | --- |
| Scalar FP without Advanced SIMD or half-precision | Scalar flags and controls, with QC, AHP and FZ16 read as zero |
| Scalar FP with half conversions | AHP is writable |
| Integer-only Advanced SIMD | VMRS and VMSR expose QC |
| Advanced SIMD with floating-point operations | SIMD exceptions can accumulate in FPSCR and defined half capabilities expose AHP and FZ16 |
| Register file without either extension | FP system-register transfers are Undefined |

Arm DDI0406C.d specifies FPEXC and FPSCR in B4.1.57-58 and the shared
VMRS/VMSR encodings in A8.8.349-350 and B9.3.21-22. Arm DDI0487B.a
G6.2.50 defines the AArch64 mapping and distinguishes half conversion from
half data processing. [Armv7-A/R reference](../specifications/arm/aarch32-fp-profile/armv7ar-ddi0406cd.pdf)
[Armv8-A reference](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)

| Assumption | Falsification probe |
| --- | --- |
| Integer SIMD does not require scalar FP for the shared registers. | Saturate eight signed byte lanes in A32 and T32, observe and clear QC through FPSCR, and require scalar VADD to remain Undefined. Toggle FPEXC.EN and require the ID and FPEXC reads to succeed while FPSCR access is denied. |
| Half conversion and arithmetic expose different fields. | Compare all-ones VMRS/VMSR across scalar-only, conversion-only and full-half profiles. Seed unavailable bits in raw state before checking the architectural read. |
| A32 FPSCR writes update only the visible view of shared state. | On a mixed-width PE, seed additional A64 QC, AHP and FZ16 state, then check preservation through guest VMRS and VMSR in both A32 and T32. Verify that visible A64 status and control fields update. |

The parent `7c9b695c6` failed all four new regressions. QEMU 11.1.2
Cortex-A15 and Cortex-A8 returned QC with Advanced SIMD and zero with
`neon=off,vfp-d32=off`. A32 and T32 agreed. The Cortex-A15 model reported
scalar half conversion and returned the written AHP value. The Cortex-A8
model also returned the written AHP value with both half-conversion fields
clear. DDI0406C.d defines the absent field as UNK/SBZP, and RAX selects
zero for that profile. Integer-only profile qualification uses the Arm
specification and the RAX execution regressions. Physical AArch32
qualification remains open.

The complete `a32_fp_controls`, `a32_fp_pairs`, `arm`, `arm_vfp_a32`
and `isa_oracle` suites passed 47,715 tests with zero failures or ignored tests.
The Linux-only `arm_diff32` target executed zero tests on macOS. LLVM MC
23.0.0git independently assembled the tested A32 and T32 transfers and
the signed 8-bit saturating add.

On macOS Arm64, the native JIT suites passed all 26 A32 cases and all
25 T32 cases. These suites test the SMIR lifters, which leave the shared FP
system-register transfers to the interpreter. Native A32 and Thumb regions have
host code for `VMRS` and `VMSR`. A `VMSR` that changes a control in `FPSCR` for
which the region was compiled calls the runtime.

### FPSCR for pure FP16 Advanced SIMD

RAX admits pure Advanced SIMD FP16 data processing in synthetic profiles
with `SIMDHP=2` and no scalar FP or `SIMDSP`. The FPSCR view for this
configuration now exposes FZ16 and cumulative exceptions alongside QC.
AHP stays clear because FP16-to-FP32 and FP32-to-FP16 conversions require
`SIMDSP`. Arm DDI0487B.a G6.2.50 defines FZ16 for both scalar and SIMD
half data processing. G6.2.108 defines the capability fields and constrains
Armv8-A hardware profiles.
[Armv8-A reference](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)

| Assumption | Falsification probe |
| --- | --- |
| Guest FPSCR transfers expose the status and controls of admitted half operations. | Write all ones and read back QC, FZ16 and the cumulative flags. Add the smallest half subnormal to zero and add opposite infinities in a second lane. Toggle FZ16, compare the raw result and require IOC in both cases. |
| The half data path has its own admission boundary. | Require the FP32 add and half-to-FP32 conversion to report Undefined. With absent, conversion-only or reserved SIMDHP fields and SIMDSP clear, require all-ones writes to read back only QC. |
| The shared register projection retains the half controls and status. | Import the pure-half capability fields on a mixed-width PE and step VMSR, VADD.F16 and VMRS. The intermediate add must flush the subnormal and the later read must report IOC. |

The parent returned only QC for the half data-processing profile. The
corrected regressions cover standalone and mixed-width execution in ARM
and Thumb. The five owning suites passed 47,725 tests. QEMU 11.1.2 `max`,
with a full FP profile, independently matched the result and FPSCR for
the four instruction-set and FZ16 combinations. The RAX synthetic profile
cases qualify its guest view. Physical AArch32 qualification remains open.
The scripts and results are in
`/Users/int/dev/rax-audit-work/four-findings-a32-pure-simd-half-2026-11-26/`.

## FP16 multiply-long mnemonic

The decoder renders the subtract-long instruction as `vfmsl` for both
vector and indexed A32 and T32 encodings. A sweep compared 32,768 words
per instruction set in the scalar FP and adjacent coprocessor space with
LLVM 23.1.3. It found the `vfmls` spelling on 256 sampled indexed forms
per instruction set. Arm defines `VFMSL` for both forms.
[Arm DDI 0597 ID032025, pp. 950–955](../specifications/arm/aarch32-isa-2025-03.pdf)

The regression checks both instruction sets, both source forms, and the
`VFMAL` add control against the assembly mnemonics. It
failed on the parent and passed with the corrected spelling. The complete
`a32_fp_controls`, `arm` and `arm_vfp_a32` suites passed 47,614 tests.

## ARM1176-style VFPv2 selection

`aarch32_isa = "v6"` and `"v6_k"` select D16 VFPv2 on the software
S3C64xx and S5L8900 machines. VFP data execution starts with `FPEXC.EN`
clear. Privileged guest code can enable it with `VMSR`. Admission rejects
Advanced SIMD, D16–D31 operands, and VFPv3-only instructions. VFP short-vector
controls remain available under the existing standalone execution path.
Complete checkpoints carry the selected capability IDs and FP controls in
the CPU record. The checks take constant time and space per instruction.
Historical base-only files stored the ISA setting but omitted the FP
capability IDs. For such a file the restored FP capabilities come from the
configured destination.

Arm DDI 0301H Tables 20-3 through 20-5 define the VFP11 registers and
their access modes. The access table below assumes CPACR permits the
instruction. The setting uses the VFP11 allocation and RAX's synchronous
support-code ABI, identified by the FPSID subarchitecture field. Physical
VFP11 asynchronous exception state and its support code remain outside
this qualification. [ARM1176JZF-S Technical Reference Manual](https://documentation-service.arm.com/static/5e8e294efd977155116a6ca3)

| Register reads | Supervisor, EN=0/1 | User, EN=0 | User, EN=1 |
| --- | --- | --- | --- |
| FPSID, MVFR0, MVFR1 | Available | Undefined | Available |
| Selector 5 (MVFR2 on newer profiles) | Undefined | Undefined | Undefined |

| Assumption | Basis | Falsification probe | Impact |
| --- | --- | --- | --- |
| The VM applies the configured FP profile. | Software CPU factory and complete backend record. | Compare `v6`, `v6_k`, and `v7_a` using guest ID reads, a scalar add, a VFPv3 immediate, and an operation targeting D16. Repeat the admission checks on a fresh owner restored from the `v6_k` file. | High |
| The VFP11 ID access policy depends on privilege and enable state. | DDI 0301H Table 20-4. | Vary all four ID selectors, A32 and T32, CPACR permissions, privilege, and FPEXC.EN. On denial the destination register must retain its original value. | High |

Both regressions failed on `2cde00194`. QEMU 11.1.2 `arm1176` confirmed the
privileged register results, the reserved selector and the disabled User
MVFR denials. Its User-mode FPSID read succeeded with FPEXC.EN clear, and
its User-mode MVFR0 and MVFR1 reads faulted with FPEXC.EN set. For those
three cases the RAX setting follows Table 20-4. The observed QEMU values
and process commands are in the retained 16-case receipt, SHA-256
`0c56e5a21045dd0417f9b77e7f4a1d786fde3d3c523f3f35e621a5c3511b1b8c`.
The same QEMU model returned binary32 `0x40400000` for `1 + 2`, then
independently rejected the VFPv3 constant move and the operation targeting
D16. The arithmetic receipt has SHA-256
`de2a16ec1a6f08371ba390476f9ccc7e67d5c31aced4af81057886d97bc9f07a`.
The `a32_fp_controls`, `a32_fp_pairs`, `arm`, `arm_vfp_a32`, and `isa_oracle`
suites passed 47,730 tests. The five owning library modules passed 170
tests. Library Clippy passed with warnings denied.
The inputs and receipts are under
`/Users/int/dev/rax-audit-work/four-findings-vfpv2-id-access-2026-11-26/`.

### ARM1176 coprocessor permissions

The ARM1176-style setting starts with CP10 and CP11 access denied. The
guest initializes both fields in CPACR before using the VFP system
registers. `FPEXC.EN` separately gates FP data operations. The guest view
of CPACR exposes only CP10 and CP11. Neither CPACR nor NSACR exposes the
later Armv7 SIMD and D32 disable fields. NSACR retains the ARM1176
coprocessor, cache and TLB lockdown, and DMA permissions.
[ARM DDI 0301H, Tables 3-44, 3-45 and 3-51](https://documentation-service.arm.com/static/5e8e294efd977155116a6ca3)

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| No external coprocessor is attached to the modeled machine. | Write all ones to guest CPACR and read it back. Only the CP10 and CP11 fields should remain. | High |
| The ARMv6 register view applies only to the selected ARM1176-style profile. | Read CPACR at startup with `v6`, `v6_k`, and `v7_a`. Enable both fields from guest code and restore the `v6_k` checkpoint into a fresh VM. Read CPACR again and check that the restored guest sees its programmed value. | High |
| Reserved NSACR fields have zero readback in this model. | Write its reserved bits together with the CP10, CP11, CL, TL, and DMA fields. Require the defined bits to survive guest readback. | Medium |

On `992d1c92d`, guest reset readback was `0xc0f00000`. The two regression
cases exercise decoded CP15 transfers and the configured VMM. QEMU 11.1.2
on `raspi0` confirmed the CP10/11 reset permissions and the single- and
double-precision access decisions in Secure and Non-secure states. QEMU read
`0xc0000000` from reset CPACR and retained reserved NSACR bits. RAX chooses
zero readback for those reserved fields. The 11-case receipt SHA-256 is
`21777d8a37e2d6574e042756bdf23688c1822340e9016ba20ec901bdb1858384`.
The inputs, guest outputs and results are under
`/Users/int/dev/rax-audit-work/four-findings-arm11-coprocessor-controls-2026-11-26/`.
The five affected integration binaries passed all 47,730 tests, and the
VMM backend-context test module passed all 18 tests.
Unequal CP10 and CP11 permissions are outside the defined VFP domain.
Physical ARM1176 validation and asynchronous VFP11 exceptions remain open.
[Arm Architecture Reference Manual, DDI 0100I, B3-17](https://www.scs.stanford.edu/~zyedidia/docs/arm/armv6.pdf)

### ARM1176 FPSCR modes

On ARM1176, `MVFR1[7:0]` describes media extensions. The zero reset value
carries no information about the availability of `FPSCR.DN` or `FPSCR.FZ`.
The software VFPv2 profile uses its scalar arithmetic for both settings of
these controls and applies the `FPSCR.RMode` setting. This interpretation
uses the existing ARM1176 profile identity and takes constant time and
space. [ARM DDI 0301H, Tables 20-6 and 20-10](https://documentation-service.arm.com/static/5e8e294efd977155116a6ca3)

The VMM regression on `4c83a81d` obtained `S0=0x00000000` where the guest
addition at reset `FPSCR` should produce `S0=0x40400000`. Its revised
sequence runs on `v6`, `v6_k`, and `v7_a`, and tests retirement again
after restoring a `v6_k` checkpoint into a fresh owner. QEMU 11.1.2 with
an `arm1176` CPU matched the result and guest-visible FPSCR in all 22
binary32 and binary64 reference cases. They cover all four rounding
settings, both NaN modes, and both input flush settings. The rounding test
adds `2^-24` or `2^-53` to 1, exactly half the distance to the next
representable value in binary32 or binary64. Round toward positive infinity
selects that next value. All tested modes set `FPSCR.IXC` for the tie.
The reference receipt SHA-256 is
`3322d32d2ce1bcda07a8a57fc0bf513075470904472ebb528311fd5622d01b07`.
The five owning integration binaries passed 47,731 tests. Library Clippy
passed with warnings denied.

| Assumption | Basis | Falsification probe | Status |
| --- | --- | --- | --- |
| ARM1176 `MVFR1=0` leaves both DN and FZ settings usable for RAX's software VFP. | DDI 0301H Tables 20-6 and 20-10. | Read zero from guest MVFR1 and vary DN, FZ, and rounding through guest FPSCR writes. Compare raw binary32 and binary64 results and FPSCR against the QEMU guest. | Confirmed for the tested scalar cases. |
| Complete checkpoints retain the selected profile. | The backend CPU record carries FPSID, MVFR and FPSCR. | Restore the checkpoint into a fresh VMM, then require the reset-FPSCR VADD to retire at the next guest PC. | Checked by the VMM regression. |

Physical ARM1176 behavior, including the high-impact VFP11 asynchronous
bounce and replay path, remains open. The evaluated results describe software
execution of the arithmetic, including inputs for which ARM1176 hardware
delegates to support code.

### ARM1176 flush sign

With FPSCR.FZ set, the ARM1176 software profile replaces a subnormal
binary32 or binary64 input with positive zero and raises IDC. A nonzero
result whose exact magnitude is below the minimum normal is flushed to
positive zero before rounding and raises UFC. An actual zero operand
retains its sign. The interpreter derives the flush rule from CPU identity
and FPSCR at instruction entry and applies it on each short-vector lane. The
checkpoint representation continues to store the CPU identity and the
raw FPSCR. Each scalar evaluation uses constant time and storage with
respect to operand width and vector length.
[Arm DDI 0301H, sections 18.5.2, 22.5 and 22.9](https://documentation-service.arm.com/static/5e8e294efd977155116a6ca3)

The parent `7abe41862` returned `0x80000000` for multiplying the negative
binary32 subnormal `0x80000001` by +1 with FZ set. The regression also
tests division by a negative subnormal, negative tiny results, square
root, negated multiply, widening and narrowing, and two short-vector
lanes with different causes. The five owning integration binaries passed
47,733 tests. All 18 VMM backend-context tests passed, including the
negative-input control on a restored S3C64xx `v6_k` guest. Library Clippy
passed with warnings denied.

QEMU 11.1.2 `arm1176` preserved the sign in the six sign-discriminating
cases and matched the result and FPSCR in four signed-zero and
gradual-underflow controls. The positive-zero expectations follow the
VFP11 manual. The QEMU outputs and Rust logs are under
`/Users/int/dev/rax-audit-work/four-findings-arm11-flush-sign-2026-11-26/`.
The QEMU receipt SHA-256 is
`3c85e4ab802884a3d3c8a9e246ec3fda428a1d500b62e809ba185e229671ef6a`.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| The selected ARM1176 profile uses VFP11's positive-zero rule on a flush. | Divide +1 by a negative subnormal and require +infinity with IDC and DZC. Multiply the negative minimum normal by 0.5 and require +0 with UFC. Repeat at both widths and compare the default modern profile's signed results. | High |
| A sticky UFC flag and an actual negative zero are independent of a new flush. | Write UFC alongside FZ before multiplying negative zero by +1. Require negative zero with the original UFC. Clear FZ and run a representable subnormal through the same multiply. | High |
| The flush rule applies after checkpoint restoration and throughout short-vector execution. | Restore a fresh `v6_k` owner and require positive zero and IDC. Use two vector lanes with an input flush and a result flush and require both flags. | High |

Physical VFP11 timing and asynchronous support-code behavior remain
high-impact validation boundaries.

### ARM1176 default NaN in negated multiply

VFP11 default-NaN mode returns a positive canonical NaN when arithmetic
consumes or generates a NaN. The result is `0x7fc00000` for binary32 and
`0x7ff8000000000000` for binary64. Under the selected ARM1176 profile,
`VNMUL` retains the canonical sign when FPSCR.DN is set. The multiply
supplies the FPSCR exception flags. `VNEG` edits the operand sign in every
mode. `VNMUL` negates propagated NaNs with DN clear and follows the later
Arm profile's sign rule on later CPUs. The instruction-entry profile hint
is derived from the CPU identity that checkpoints store. The result
selection takes constant time and storage per lane.
[Arm DDI 0301H, section 18.5.3 and Tables 20-1 and 20-2](https://documentation-service.arm.com/static/5e8e294efd977155116a6ca3)

The parent `1e58c0e68` returned `0xffc00000` for a quiet NaN multiplied
by +1 with DN set. The new regression varies quiet and signaling NaNs,
an invalid zero-times-infinity product, a finite product, and a separate
`VNEG` at both widths with DN clear, DN set, and both DN and FZ set. It
checks the legacy and later profiles. A fresh S3C64xx `v6_k` restore
executes the signaling-NaN case in RunFast mode and checks the result and
both IOC and the earlier sticky IDC. The five owning integration binaries
passed 47,734 tests. All 18 VMM backend-context tests passed, including the
S3C64xx restore regression. Library Clippy passed with warnings denied.

QEMU 11.1.2 `arm1176` returned negative canonical NaNs for all 12
DN-enabled `VNMUL` cases. It matched the other 18 results. Its FPSCR
observations matched all 30 expectations. QEMU `cortex-a15` matched all
30 later-profile expectations. The ARM1176 sign expectation follows
the VFP11 manual. The assembled guests and raw observations are under
`/Users/int/dev/rax-audit-work/four-findings-arm11-default-nan-2026-11-26/`.
The ARM1176 receipt SHA-256 is
`1f6316dc30dd8edb2fd291778813694067162cc44f2271e48dad80d1fe1bbcc8`.
The Cortex-A15 receipt SHA-256 is
`7a46e890c2a0c6773da18ccb04750ccf2fadcfca331cb10c18a9590ad6832c2d`.

| Assumption | Dependent result | Falsification probe | Impact |
| --- | --- | --- | --- |
| The VFP11 arithmetic DN rule applies to `VNMUL`. | A positive canonical result with DN set. | Exercise both widths with a quiet NaN, a signaling NaN and zero times infinity. Read the result bits and FPSCR with DN and RunFast controls. | High |
| NaN sign selection is separate from `VNEG`, finite results and the later profile. | Scope of the result-sign change. | Clear DN, execute `VNEG` with DN set, negate a finite product, and repeat under the later profile. | High |
| The selected CPU identity is sufficient to recover the result rule after a file restore. | `v6_k` resumes the configured arithmetic. | Restore a new VMM, set RunFast in the guest, and require a positive canonical result with IOC and retained IDC. | High |

Physical ARM1176 execution and asynchronous exception replay remain open.

#### ARM1176 invalid products with DN clear

With FPSCR.IOE clear, an invalid `VNMUL` product yields the positive
Default NaN and sets FPSCR.IOC even with FPSCR.DN clear. This applies to
zero times infinity in either operand order, including a subnormal that
FPSCR.FZ flushes to zero. The result and the current operation's IOC
distinguish a generated Default NaN from a propagated canonical quiet NaN
when DN is clear. Sticky IOC alone has no effect on the sign decision.
[Arm DDI 0301H, Table 20-1 and §§22.6–22.6.2](https://documentation-service.arm.com/static/5e8e294efd977155116a6ca3)

The baseline `8bea42a95` returned `0xffc00000` for `VNMUL.F32` with
+0, +infinity, and FPSCR initially zero. The regression covers both
precisions and both profiles, including a canonical quiet NaN with IOC
already set. A fresh S3C64xx `v6_k` checkpoint restore also executes the
invalid product after a guest write clears DN, FZ, and cumulative status.
All 47,734 tests across the five owning binaries and all 18 backend-context
tests passed.

QEMU 11.1.2 `arm1176` matched the FPSCR field in all 16 independent
system-guest observations and produced a negative canonical NaN in the
10 cases where Table 20-1 and §22.6.2 specify a positive one. The guest
sources and receipt are in
`/Users/int/dev/rax-audit-work/four-findings-arm11-invalid-product-2026-11-26/`.
The receipt SHA-256 is
`328bad49d011e66368513343e9f3b3ae21079c9244ab54c8f74785b9f6ed00e1`.

| Assumption | Dependent result | Falsification probe | Impact |
| --- | --- | --- | --- |
| VFP11 invalid-product default handling applies across both FZ settings with DN and IOE clear. | Positive Default NaN and newly raised IOC. | Test signed zeros in both operand positions. Multiply a subnormal by infinity with FZ clear and set and check the result bits, IOC, and IDC. | High |
| Per-operation IOC distinguishes the generated canonical NaN from a propagated canonical quiet NaN when DN is clear. | Propagated NaNs retain the existing sign operation. | Seed sticky IOC, then negate a product with a canonical quiet NaN operand. Check the result sign and retained IOC. | High |

Physical ARM1176 execution and asynchronous exception replay remain open.

#### ARM1176 invalid products in VMLS and VNMLA

The VFP11 chained operations round the product and accumulate separately.
With FPSCR.IOE clear, a product that generates a Default NaN passes its
positive canonical bits into the accumulator stage. This follows DDI 0301H
even with DN clear. The multiply stage retains its own exception flags,
and a finite accumulator then receives the positive NaN. The addend sign
operation follows the completed product stage, including any flush to zero.
The sign selection takes constant time and storage per lane.
[Arm DDI 0301H, §18.4.1, Table 20-1 and §§22.6–22.6.2](https://documentation-service.arm.com/static/5e8e294efd977155116a6ca3)

The parent `584f79ad7` produced `0xffc00000` for `VMLS.F32` with
DN and IOE clear, a finite accumulator, and a zero-times-infinity product.
The regression checks both widths, both operand orders, input and product
flushing, and a propagated quiet NaN. The fresh S3C64xx file restore
exercises `VMLS.F32` after a guest write clears the cumulative flags.
All 47,735 tests in the five owning suites and all 18 backend-context
tests passed.

QEMU 11.1.2 matched all 28 later-profile result and FPSCR pairs, and all
28 ARM1176 FPSCR readings. On ARM1176 it returned a negative canonical NaN
in the 12 DN-clear cases where the manual specifies a positive one.
The guests and observations are in
`/Users/int/dev/rax-audit-work/four-findings-arm11-subtract-accumulate-2026-11-27/`.
The receipt SHA-256 is
`152a56b3ab486af5955e96cd52dc9e55dea198951243a91c8c42580de85a3f9e`.

| Assumption | Dependent result | Falsification probe | Impact |
| --- | --- | --- | --- |
| The disabled invalid-operation rule applies to the chained product. | VMLS and VNMLA with a finite accumulator deliver a positive Default NaN and set IOC. | Execute both encodings and precisions with either operand order, then repeat with a subnormal flushed before multiplication. | High |
| Rounding and flushing precede the product's sign change in a chain. | The accumulator receives the sign of the completed addend and the product's status. | Multiply the smallest normal by 0.5 with FZ set. Add the negated product to negative zero and require negative zero and UFC. | High |
| The guest's profile remains authoritative after restoring the checkpoint. | The first stage produces the legacy result in the replacement owner. | Restore a fresh S3C64xx VMM, clear FPSCR in the guest, and check the VMLS destination and IOC. | High |

Physical ARM1176 execution and asynchronous support-code behavior remain open.

## AArch32 exception-return instruction admission

In Hyp, A32 flag-setting ALU writes to PC, the A32 banked LDM/STM forms,
A32 and T32 RFE/SRS, and T32 `SUBS PC, LR, #imm8` with a nonzero
immediate take Undefined Instruction before accessing memory or updating
registers. A predicate that fails prevents execution. ERET remains the
allocated Hyp instruction at the zero-immediate T32 encoding. Outside
Hyp, System mode can execute RFE. The T32 IA and DB transfers require
Thumb-2, and an executing T32 return must be outside or last in an IT
block.

SPSR's Thumb IT fields are writable on Thumb-2 profiles through their
respective MSR byte selectors. Each successful Thumb exception return
replaces the handler's IT state with the destination's saved state.
The backend advances the handler's IT state only when the instruction
runs without restoring CPSR or is skipped by its condition.

Arm DDI 0406C.d B1.3.3 specifies the SPSR byte selectors. B9.1.1
covers exception-return restrictions. B9.3.5, B9.3.6, B9.3.13 and
B9.3.15–B9.3.20 specify the listed instructions.

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| Hyp admission precedes the execution datapath. | High | Decode each architectural form and check that the fault leaves flags, selected registers and backing memory unchanged. Use both banked and aliased stack forms. |
| Thumb-2, rather than optional Armv8 PSTATE flags, determines whether SPSR holds writable IT bits. | High | Run guest MSR and MRS on standalone V7-A and compare the value byte for byte. Return to the saved Thumb IT block via both SUBS and RFE, then verify the next instruction is skipped. |
| Predicate-failed instructions do not restore CPSR. | High | Use identical state except the condition flags. The handler advances through its IT block and retains its mode and registers. |
| System RFE has no banked-SPSR dependency. | Medium | Load the destination PC and status from the two frame words and check both return state and writeback. |

The complete macOS software targets passed 13,784 engine, 46,850 arm, 290 capi tests with zero
failures. The composed shared-exclusive and exception-admission changes
passed 82 focused tests. QEMU Cortex-A15 and max agreed on System RFE,
Hyp MOVS/SUBS and SRS. The RFE and banked-multiple Hyp fixtures
produced different QEMU behavior. The modeled rules follow DDI 0406C.d.

### AArch32 illegal execution state

The configured standalone Armv8-A AArch32 CPU checks CPSR.IL before fetching an
instruction. The standalone emulator, S3C64xx and S5L8900 frontends use the
same admission rule. The exception banks the old PSR and clears IL for handler
execution. Undefined exceptions targeting Hyp use HSR.EC 0x0e with HSR.IL set.

Three regressions confirm that the fault takes priority over ordinary execution
and an unmapped fetch. Six QEMU `max` cases agreed on the vector, saved PC and
PSR, and HSR for both instruction sets across local Undefined, local Hyp and
HCR.TGE routing. The mixed AArch64 CPU execution path has separate admission.

### Legacy AArch32 exception return alignment

Legacy ALU and load-multiple exception returns restore CPSR.T from the saved
PSR. The restored state selects halfword alignment in T32 and word alignment
in A32. The saved target's low bit does not select the instruction set.
This covers A32 `MOVS pc,lr`, `LDM^ ...,{pc}`, and the decoded `POP` alias.

Six unaligned A32 return cases reproduced the wrong address or state before
the fix. The regression also checks the matching T32 cases, the instruction
at the returned PC, and writeback for LDM and its stack alias. QEMU Cortex-A15
and max matched all 24 cases on register and memory-sourced returns.

### ARM1176 enabled Input Subnormal exception

The synchronous VFPv2 software profile raises the enabled Input Subnormal
exception for binary32 and binary64 operands independently of FPSCR.FZ.
It preserves the original FP registers and FPSCR on this exception. With
IDE disabled, FZ selects positive-zero substitution with sticky IDC or
ordinary gradual underflow. Scalar arithmetic, comparison, narrowing,
widening and FP-to-integer conversion use the same input rule. A rounded
intermediate product in VMLA or its variants is internal to that guest
instruction. The accumulator is still an encoded input. Each input test
uses constant time and storage. [Arm DDI 0301H, sections 20.3 and 22.5](https://documentation-service.arm.com/static/5e8e294efd977155116a6ca3)

The parent retired 20 instructions with a subnormal operand and IDE set
when FZ was clear. The regression covers these cases and their FZ-set
counterparts in A32 and T32, along with two exact tiny-product controls,
IDE-disabled arithmetic, a failed predicate, signed zero, and VABS. The
A32 executor and Arm integration suites passed 63 and 46,850
tests. The local QEMU 11.1.2 `arm1176` profile read IDE as zero after all
four attempted sets. Its independent guest validates the disabled arithmetic
controls. Its observation file has SHA-256 `026d209669f32c67bbf0c9f9427b8bef54ee7954ad94fac6f9658bca83d43fcc`.
Physical VFP11 deferred exception state and replay remain open.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| The enabled exception observes the encoded FP input under either FZ setting. | Supply a negative subnormal to real A32 and T32 opcodes at both widths. Require a synchronous exception and byte-identical FP registers and FPSCR. | High |
| The internal rounded product cannot supply the separate Input Subnormal cause. | Multiply the minimum normal by 0.5 and add it to zero in VMLA. Require exact completion with IDE set. | High |
| Predicate skips and sign edits never attempt FP arithmetic. | Skip a predicated multiply and execute VABS on the same bits. Require no trap and their respective destination results. | Medium |

### Legacy AArch32 return status admission

Legacy AArch32 exception returns check the saved mode against the implemented
exception levels and security controls. An invalid target takes Undefined
Instruction before committing the destination bank or base-register writeback.
RFE reads its frame before the target mode can be checked. A return from
Monitor to a lower mode selects saved security using SCR.NS.

The ARM and Thumb RFE regression checks frame permissions and writeback as well
as the saved mode. Cases include a reserved mode, unavailable Hyp, invalid
Monitor entry, and an admitted Monitor return to Non-secure SVC.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| The target mode is decoded before register publication. | Use an invalid destination with writeback requested. Require Undefined Instruction and compare the base register, CPSR, and visible register bank. | High |
| An admitted Monitor exception return selects the lower security state. | Set SCR.NS, return to SVC and inspect the Non-secure flag along with CPSR and PC. | High |

[Arm DDI 0406C.d sections B1.3.3 and B9.3.15](https://documentation-service.arm.com/static/5f8daeb7f86e16515cdb8c4e)
On the composed source, 64 A32 executor and three live Hyp cases passed. The complete Arm target passed 46,850 tests and the C API target passed 291.

### ARM1176 underflow at the rounding boundary

When FPSCR.FZ is clear, the ARM1176 software profile checks for underflow
after rounding. A result rounded to the minimum normal keeps IXC and
suppresses the current operation's UFC. An enabled underflow exception
still traps for a rounded tiny result. With FZ set, ARM1176 uses the
pre-rounding test, returning positive zero with UFC even when UFE is set.
Other VFP profiles retain the shared Arm rounding behavior. The correction
is constant time and uses no additional state.
[Arm DDI 0301H, sections 20.3 and 22.9](https://documentation-service.arm.com/static/5e8e294efd977155116a6ca3)

The regression uses the midpoint just below the minimum normal, at both
signs and all four rounding modes in ARM and Thumb. Multiplying the
minimum normal by `1 - 2^-24` for binary32 or `1 - 2^-53` for binary64
creates that midpoint exactly. The binary64-to-binary32 conversion uses
the same binary32 midpoint. The test checks output bits, accrued status,
and preservation of the FP destination at a trap. All 63
A32 executor tests and 46,850 Arm integration tests passed.

The QEMU 11.1.2 ARM1176 model matched all 32 gradual-underflow result
patterns. In the 16 gradual cases rounded to a normal value it still set
UFC. When FZ was set its negative inputs produced negative zero. All UFE
write attempts read back clear, so its guest probes qualify values and
expose model differences but provide no enabled-trap observation.
The receipt SHA-256 is `eed340b3af2416efb1a3d431edf9198fcb6b5d29dca303088c30467a07b1fb8a`.
Physical VFP11 deferred exception handling remains open.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| An operation rounded to the minimum normal is inexact without underflow when FZ is clear. | Exercise the midpoint with positive and negative signs under all FPSCR rounding modes. Require IXC only on a normal result, including with UFE enabled. | High |
| A tiny result still traps when underflow is enabled. | Round the same midpoint to the largest subnormal and require the underflow cause and an unchanged destination. | High |
| FZ applies the pre-rounding ARM1176 rule. | Enable FZ and UFE together and require positive zero and UFC in every midpoint case. | Medium |

### Reset FP capabilities of configured Armv7-A guests

The standalone `v7_a`, `v7_a_virt` and `v7_a_lpae` settings start with
the modeled D32 VFPv4 and Advanced SIMD profile. MVFR1 reports
`0x11111111`, including half-precision conversion and fused multiply-add.
The Armv8 FP and Advanced SIMD additions use MVFR2 and ID_ISAR6 capability
fields. The Armv7-A reset profile clears those fields. Its FPSCR view
reads FZ16 as zero, and execution rejects the Armv8 allocations before
permitting FP state changes. The configured `v8_a32` profile retains the
extended capability view. Complete files preserve their recorded FP
capability words, including files made before this reset correction.
Register-only files use the configured target profile.

The baseline `ebdd3152e` exposed MVFR1 `0x13211111` on a configured
Armv7-A guest. The corrected macOS Arm64 build passed all 10 configured
AArch32 EL2 tests and all 19 S3C64xx runtime tests, including separate
checks of the reset profile and older capability replay.

| Assumption | Dependent result | Falsification probe | Impact |
| --- | --- | --- | --- |
| The configured Armv7-A variants expose VFPv4 with half conversion. | Guest MVFR1 and instruction admission. | Read MVFR1, MVFR2 and ID_ISAR6. Exercise VADD.F32, VCVTB.F32.F16 and VFMA.F32 in A32 and T32 on each configured variant. | High |
| Armv8-only FP operations and FZ16 depend on the selected capabilities. | Nonretiring Undefined on the Armv7-A variants. | Compare VADD.F16, VSELGE.F32 and VFMAL.F16 with `v8_a32`. Check preserved FP registers and status on rejection and test FZ16 readback after a guest write. | High |
| The complete record contains the prior CPU's FP capabilities. | Compatibility with earlier Armv7-A checkpoint producers. | Reapply an Armv7-A record that retained the older extended capabilities. Require its prior MVFR1 value and successful half arithmetic. | High |

QEMU 11.1.2 executed 36 system-guest observations across Cortex-A15 and
`max` in A32 and T32. Cortex-A15 reported MVFR1 `0x11111111`, rejected
VMRS MVFR2, and read ID_ISAR6 as zero. Both models executed FP32 add,
half conversion and FP32 fused multiply-add. The three Armv8 instructions
executed on `max` and took Undefined on Cortex-A15. The receipt SHA-256 is
`b8c95e43aa7aa0c3d700ef969e4f8b877a390b979b91fe47e9ad12e4384e8a91`.
[Arm DDI0406C.d, § B1.11 and Table B1-24](https://documentation-service.arm.com/static/5f8daeb7f86e16515cdb8c4e)

### Mixed-width WFI and WFE control routing

An AArch32 wait hint executing under the mixed-width PE observes the effective
SCTLR, HCR and SCR controls. The predicate resolves before checking the event
latch for WFE or a pending interrupt for WFI. A masked pending timer interrupt
can complete WFI without leaving the PE asleep. A trap records the original PC.
A32 traps use the permitted unconditional condition syndrome. Thumb traps use
CV=0 and retain the pre-trap IT state in the saved processor state.

The predecessor reproduced an admitted WFI that should trap and a pending
interrupt that still left the PE asleep. The mixed-width and owning AArch64
test selectors passed 45 tests on the candidate. A QEMU 11.1.2 guest
verified the predicate, destination and return address for eight A32 and
Thumb cases routed to AArch64 EL2. QEMU reported COND=AL and cleared the saved
IT state in the two trapped Thumb cases. Arm's
`ConditionSyndrome`, `AArch64_WFxTrap` and `GetPSRFromPSTATE`
define the RAX model for those fields.

[Arm A-profile register specification](https://support.arm.com/documentation/ddi0601/2026-09/AArch64-Registers/SCTLR-EL1--System-Control-Register--EL1-)

### A32 banked register transfer admission

User, System and Hyp modes take Undefined Instruction for executed A32 user-bank
transfers and legacy exception returns that require banked state. The check
follows predicate evaluation and precedes memory and register effects.
The covered forms include A32 LDM and STM user-bank transfers, multiple
loads returning through PC, their stack aliases, and flag-setting ALU
writes to PC.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| Admission takes priority over the datapath when the predicate passes. | Execute each forbidden form with both aligned and unaligned addresses. Compare all visible registers, CPSR, and RAM across the exception. | High |
| A failed condition performs no banked transfer. | Change only the encoding condition and check that the same operation leaves its registers and RAM intact without an exception. | High |

[Arm DDI 0406C.d sections B9.1.1, B9.3.5, B9.3.6 and B9.3.18](https://documentation-service.arm.com/static/5f8daeb7f86e16515cdb8c4e)
On the composed source, 65 A32 executor and three live Hyp cases passed. The complete Arm target passed 46,850 tests and the C API target passed 291.

### Armv8-A AArch32 illegal exception returns

The configured standalone Armv8-A AArch32 engine retains the current mode
and sets CPSR.IL on an illegal exception return. It restores the admitted
saved flags, selects zero for the architecturally permitted T and IT
values while IL is set, and clears the local exclusive reservation and
its backing registration. Legal returns normalize reserved IT values and
apply the destination exception level's SCTLR.ITD or HSCTLR.ITD rule.
The CPU checks IL before fetching or retiring the destination instruction.

The regressions cover A32 MOVS, LDM, POP, RFE, and ERET, T32 RFE and ERET,
Hyp syndrome delivery, and checkpoint capture after a shareable exclusive
load followed by a return. The composed execution tests passed 68 A32
executor, 40 standalone and eight EL2 cases. QEMU 11.1.2 matched all 20
A32 reference cases and five of the six true-Hyp ERET cases. With
HCR.TGE=1, its ERET reached SVC. RAX follows Arm's
IllegalExceptionReturn pseudocode for that case.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| Saved illegal modes cannot publish a new current mode. | Exercise reserved, higher-level and non-AArch32 destinations. Require IL, a retained mode and admitted flags. Execute the next step and check the exception syndrome without destination retirement. | High |
| ITD selects the destination EL's system control register. | Seed opposite SCTLR and HSCTLR values. Return through T32 RFE and ERET with valid single- and multi-instruction IT fields, reserved fields and A32 target state. | High |
| The local reservation has one backing registration. | Execute shareable LDREX, return and capture a checkpoint immediately. The next STREX must fail and leave RAM unchanged. | High |

On profiles with an event register, the standalone path sets the
[local event latch](#standalone-aarch32-event-waits) on an exception return.
The mixed-width AArch64 path has separate admission. There an A64 ERET and an
AArch32 ERET from Hyp mode set the latch. Other AArch32 exception returns do
not set it. This gap, debug exception catches and physical Arm execution
remain open.
[Arm AArch32 exception return and shared pseudocode](../specifications/arm/pauth/shared_pseudocode-2025-12.xml#L4189)

### Standalone AArch32 WFI admission

On a standalone AArch32 profile with the Virtualization Extensions, HCR.TWI
traps an executed non-secure PL0/PL1 WFI when it would wait. The trap does
not retire the instruction. It records the source instruction state, original
PC, length and Thumb IT state before changing to Hyp. A pending interrupt can
complete the board's WFI with the interrupt masked. Secure and Hyp WFI retain
their local behavior.

The guest and embedder tests reproduce the previously accepted wait and verify
the corrected trap, state restoration and lack of retirement. QEMU 11.1.2
independently verified the trap, A32 syndrome, retry PC and false predicate for
six cases using its cortex-a15 and max models. The composed owning selectors
passed 120 tests. WFE is covered by
[standalone AArch32 event waits](#standalone-aarch32-event-waits). Other wait
instruction encodings and physical AArch32 remain open.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| HCR.TWI is consulted only for an otherwise waiting instruction. | Toggle the predicate, SCR.NS, the Hyp mode, virtualization capability and the masked IRQ line while keeping the instruction unchanged. | High |
| The trap records the attempted instruction boundary. | Compare ELR_hyp, HSR, SPSR_hyp, retired count and the fresh checkpoint target for A32 and Thumb. | High |

[Arm DDI 0406C.d HCR and WFI](https://documentation-service.arm.com/static/5f8daeb7f86e16515cdb8c4e)

### Standalone AArch32 event waits

An executed WFE consumes a pending event before evaluating HCR.TWE. When
no event or eligible interrupt is pending, HCR.TWE traps a non-secure PL0
or PL1 WFE on profiles that implement virtualization. HSR uses EC
`0x01`, with TI set for WFE. WFI retains its separate interrupt wake
condition and leaves the event latch intact. A32 and Thumb exception
returns set the local event latch. SEV signals every instantiated PE of the
same VM. Armv8-A SEVL signals the executing PE. A PE released by an event
while waiting in WFE consumes that event at the wake boundary.

The event latch begins clear, a choice for an architectural UNKNOWN reset
value. The backend's private image carries the latch and the WFE wait
type. A waiting PE may have an event pending when captured. Legacy
records use a clear latch and the historical interrupt-wait behavior
when halted. A coordinated restore publishes the saved latch only after
the complete restore passes admission. It retains the destination's VM
event binding, so a new SEV can reach the restored PE.

Legacy capture checks all AArch32 PEs for a pending event or a WFE
wait. Warm restore checks the same boundary before replacing a PE with
the legacy CPU projection. The legacy halt bit represents interrupt
waits and cannot encode either event state. A complete checkpoint can
replace live event state with its saved latch and wait type.

The latch read, consume, and local signal use constant time and storage.
SEV visits the instantiated PEs in linear time and stores one latch per
PE. Armv6T2 executes the WFE and SEV hints as NOPs. Physical asynchronous
aborts, the architectural timer event stream, debug events, and physical
Arm execution are outside this validation.
[Arm DDI 0406C.d §§ A8.8.425, B1.8.13, B1.14.9 and B3.13.7](https://documentation-service.arm.com/static/5f8daeb7f86e16515cdb8c4e)
[Arm DDI 0487B.a § G1.17](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)

The parent returned `Halt` after SEV with HCR.TWE set. The independent
QEMU 11.1.2 Cortex-A15 and AArch32 Cortex-A53 guests produced 24 cases.
They matched the WFE trap class, instruction kind, instruction length,
and predicate rejection for all three encodings. QEMU took the first
admitted WFE trap immediately after ERET and chose CV=1 for Thumb.
RAX follows the event-register ordering in the Arm manual and selects
its permitted CV=0 Thumb representation. The observation SHA-256 is
`3c098f311b5a3c7e1eb8e1b9c656124ddb5450908fcff2364c501c4e07ba7ce2`.

On an Apple Silicon host, 159 selected interpreter, backend, machine and
checkpoint tests passed. The S3C64xx and S5L8900 tests each ran two guest
CPUs through the VMM scheduling loop and observed one wake in live, warm
and cold runs. Two additional mixed-width AArch64 wait-hint tests passed.
The two-CPU tests use prepared online CPUs and do not exercise firmware
startup of a secondary CPU.

| ID | Assumption | Dependent result | Falsification probe | Impact |
| --- | --- | --- | --- | --- |
| A1 | An already registered event is consumed before HCR.TWE is consulted. | A WFE after SEV completes, and the next empty WFE traps. | Execute both ARM and Thumb variants. Read the instruction-syndrome bits on the second WFE and repeat with a masked pending interrupt at WFI. | High |
| A2 | The modeled WFE wake consumes one latched event. | The restored PE resumes the first wait and blocks at the second wait. | Stop two PEs with a pending SEV. Compare live, warm and cold file outcomes, then execute a new SEV on the restored peer. | High |
| A3 | A WFI wake uses interrupt state. | An event broadcast leaves its sender parked at WFI. | Check the sender's unchanged retired count across an entire coordinator turn with a pending event. | High |
| A4 | A legacy checkpoint cannot round-trip a WFE wait or a pending event. | Capture and public-only restore fail before changing the live frontier. | Stop in WFE with an empty latch and in WFI after SEV. Compare private context, coordinator, and a RAM sentinel after rejected restores. Restore the complete image at both boundaries. | High |

### AArch32 implementation and cache identification traps

| HCR control | AArch32 EL1 read accesses | AArch32 EL1 write access |
| --- | --- | --- |
| TID1, bit 16 | TCMTR, TLBTR, REVIDR, AIDR | None |
| TID2, bit 17 | CTR, CCSIDR, CLIDR, CSSELR | CSSELR |

The trap requires EL2 to be enabled in the current Security state. An
admitted transfer reports EC `0x03` with the original CP15 encoding and
direction. The shared executor checks the predicate and EL0 privilege
first. The mixed-width preflight allows interception of a transfer whose
ordinary effects are unavailable on that execution path. The selector
has constant time and storage cost. Ordinary cache selection and cache
properties remain outside this change. An AArch64 EL2 with `TGE=1`
masks TID1. It masks TID2 when VHE is enabled and `E2H=1` as well.
[Arm DDI 0406C.d §§ B1.14.2 and B3.17](../specifications/arm/aarch32-fp-profile/armv7ar-ddi0406cd.pdf)
[Arm DDI 0487B.a Tables D1-51 and D1-52](../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)
[Arm DDI 0615 A.d, HCR_EL2](https://documentation-service.arm.com/static/649ae5b238511951cb799288)

The parent `eb540bb48` retired the TCMTR read with TID1 set. QEMU 11.1.2
executed 132 cases on Cortex-A15 and AArch32 Cortex-A53. Of these, 130
matched the trap selection and syndrome fields for this RAX profile. The
two Cortex-A15 REVIDR reads with TID1 set completed. A separate readback
showed `REVIDR=MIDR=0x414fc0f0`, the Cortex-A15 model's unimplemented
REVIDR alias. The Cortex-A53 model supplied a distinct revision register
and trapped both reads. The observation SHA-256 is
`8a1fe69f692052a083f8dc962acf33158e557a7d74b2d38fbd732596e7955e08`.
All 16 added QEMU controls took the Undefined exception at EL0 or
skipped the false predicate at EL1 as expected. They covered a TCMTR
read and a CSSELR write in A32 and T32. Their observation SHA-256 is
`de41f04238352842d574511459f8cfc3b15f0517c6bd09d7ba8bd5b6c2fc0fd1`.

On Apple Silicon, all 240 tests in `a32_fp_controls` and all 15 selected
EL2 and shared-policy library tests passed against the same source base.
The VMM test enables each bit with a guest MCR, verifies the full HSR
and saved PC on Armv7-A and Armv8-A profiles, and checks that EL0 takes
Undefined without retiring the transfer. The mixed-width tests verify
the diagnostic exception and the preserved instruction boundary.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| The represented REVIDR encoding can be intercepted independently of MIDR. | Arm TID1 and compare both selector outcomes. With TID1 clear, compare the value of both registers when the reference model differs. | Medium |
| TID2 is direction-sensitive for cache-identification writes. | Toggle TID2 for equivalent MCR and MRC transfers. Require a write trap for CSSELR and no TID2 trap for CTR writes. | High |
| An enabled identification trap supplies a precise restart boundary. | Compare the destination register, retirement count, exception syndrome, and saved PC after an A32 or T32 transfer. | High |

### AArch32 implementation-defined CP15 traps

HCR.TIDCP (bit 20) intercepts scalar MCR and MRC from AArch32 EL1 when
EL2 is enabled. Both A32 and T32 use the same selector. Opcode fields
`opc1` and `opc2` are independent of the selector.

| CRn | CRm selected by HCR.TIDCP |
| --- | --- |
| c9 | c0-c2, c5-c8 |
| c10 | c0, c1, c4, c8 |
| c11 | c0-c8, c15 |

The trap reports EC `0x03` and the encoded fields in HSR or ESR_EL2.
The transfer leaves its source and destination registers and retirement
count intact. The modeled EL0 choice is Undefined Instruction. The
selector does constant work and requires constant auxiliary space.
Paired CP15 transfers remain under the separate HSTR rule.

Parent `919c45385` continued the armed A32 write `0xee692fb0`. QEMU 11.1.2
matched all 416 Hyp trap and control observations across Cortex-A15 and
AArch32 Cortex-A53. A second Cortex-A53 run matched all 84 selected
syndromes at AArch64 EL2. All 180 trapped transfers reported condition field
`0x1e`, including the implementation-defined Thumb condition field.
The observation SHA-256 values are
`d632ca6e5698ba0316cb877351732228a405d151caeb07ecbbd9236d4c49c0d8` and
`4eacea2c87f15825fff1d6f2e53aeb10fb0fb9e239a43745c5e994483e3e44f6`,
respectively. Physical AArch32 and AArch64 execution remain unverified.

On Apple Silicon, all 787 tests in `a32_fp_controls`, `a32_fp_pairs`, and
`arm_vfp_a32` passed. All 15 tests in the VMM EL2 profile suite passed.
The new VMM regression writes HCR from the guest and checks HSR, saved PC,
retirement, and EL0 Undefined entry after live execution, warm restore,
and cold file restore after removal of the original kernel file.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| Each CRn/CRm pair determines selection for either scalar transfer direction. | Toggle HCR.TIDCP over all 48 pairs for both states and check direction, opcode and register fields. Exercise paired transfers with the same control armed. | High |
| The VMM resumes the same HCR owner after complete file restore. | Write HCR in Hyp and compare the saved PC, syndrome and retirement on live, warm and source-free cold execution. Clear the live HCR before warm restore. | High |

[Arm DDI 0406C.d § B1.14.3](../specifications/arm/aarch32-fp-profile/armv7ar-ddi0406cd.pdf)
[Arm AArch32 and AArch64 coarse trap pseudocode](../specifications/arm/pauth/shared_pseudocode-2025-12.xml#L2890)

### Standalone guest exceptions for FP admission

The standalone vCPU delivers architecturally rejected decoded FP
instructions through the guest's Undefined Instruction route. The checks
run after the instruction predicate and before FP register writes or
memory effects. The local handler receives the attempted PC plus 4 B for
A32 or 2 B for T32 in LR. When HCR.TGE routes the denial to Hyp, ELR_hyp
holds the attempted PC and HSR.EC is `0x00`. A valid FP instruction denied
by HCPTR still takes its specific EC `0x07` trap.

The direct instruction executor keeps its `ExecResult::Undefined`
diagnostic for the same admission failures. Standalone conversion applies
to explicit `UNDEFINED` decode results and to FP access admission. A
decoder error reports a host diagnostic on every profile. An `UNKNOWN`
result or a missing instruction implementation does so on Armv6 and later
profiles. A configured pre-Armv6 profile enters the guest's Undefined
handler for both.

Revision `2bb7b7bdc` reported a host `InvalidInstruction` when an Armv7-A
guest attempted the Armv8-A half-precision VADD. An independent QEMU
11.1.2 guest matrix passed 20 cases across Cortex-A15, Cortex-A15 with a
D16 bank, and `max`. The eight rejections produced the expected Undefined
frame and saved source instruction state. The twelve controls completed.
The D16 model verifies register-span rejection. RAX specifically tests
software-selected D32DIS on a configured D32 bank.
The local QEMU receipt SHA-256 is
`11a8cca1c711ca3414d15ef477b972d13aecbc23d91a6324692030129d0ea9a8`.

Local validation passed 46 standalone backend tests, 242 FP control tests,
5 paired FP tests, 46,850 Arm tests, 540 A32 VFP tests, and 102 ISA oracle
tests. The C API regression entered the guest vector through `rax_emu_start`
in both instruction states. Physical A32 validation remains open.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| Undefined entry derives its return PC from the source instruction state. | Execute the same unavailable 32-bit opcode in A32 and T32. Verify saved CPSR, LR, no retirement, unchanged FP and core operands, and execution of the guest vector. | High |
| A predicate skip or an allocated instruction follows its existing path. | Use a false A32 condition or Thumb IT condition with HCPTR armed. Enable the condition to observe the uncategorized Hyp entry, then substitute an allocated instruction and require EC `0x07`. | High |

[Arm AArch32 Undefined Instruction entry](../specifications/arm/pauth/shared_pseudocode-2025-12.xml#L2518)

#### Undefined results from the decoder

The standalone vCPU enters the guest handler for an explicitly undefined
decode such as the unallocated scalar FP size in `0xee310802`. It evaluates
the predicate first and leaves the rejected instruction unretired. The
unconditional A32 decoder marks unhandled miscellaneous encodings as
`UNKNOWN`. An allocated instruction with no executor implementation, such as
`CDP2 p0`, also retains the host diagnostic. Both diagnostics apply to Armv6
and later profiles.
The Advanced SIMD immediate-shift decoder explicitly classifies selector
`0b1011` as undefined when `L:imm6` selects the shift encoding.

The baseline returned `InvalidInstruction` for `0xee310802`. QEMU 11.1.2
agreed with the guest vector, source state and LR in all four executing
rejections across the Cortex-A15 and `max` models in A32 and T32. Four
false-predicate controls, including a T32 `IT EQ` block, and four allocated
`VADD.F32` controls completed. Armv7-A allows an implementation choice for
data-independent undefined instructions with failed conditions. RAX skips
those instructions. The QEMU receipt SHA-256 is
`a09b6397f7e8f88081f2fd437c48bd44451cd5ad1762db34a8fd82530ba7e01b`.
Twelve more QEMU probes enabled HCR.TGE and HCPTR with CPACR and FPEXC
admitting FP access. Both instruction states reported EC `0x00` for
the unallocated encoding and EC `0x07` for allocated `VADD.F32`. ELR_hyp
held the address of the rejected instruction and all four false predicates
skipped. The Hyp receipt SHA-256 is
`7a3d8f3685117ed2e78c96934be35d13882a073e78113d90290a3b38f88feeb3`.

All 47,739 tests passed across `arm`, `arm_vfp_a32`, `a32_fp_controls`,
`a32_fp_pairs` and `isa_oracle`. The standalone backend and C API
regressions entered the guest vector in both instruction states. Physical
AArch32 execution remains unverified.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| The undefined decode reaches the guest without publishing an operand or retirement. | Compare the integer and FP operands, saved CPSR and LR before running the vector in both instruction states. | High |
| The predicate and Hyp routing retain their priority. | Arm HCR.TGE and HCPTR, then compare the false predicate, unallocated encoding and allocated FP instruction. Require a skip, EC `0x00` and EC `0x07` respectively. | High |
| The unimplemented executor paths retain their diagnostics. | Execute `CDP2 p0` and verify the faulting PC and retirement count. | Medium |

[Arm DDI 0406C.d §§ A5.1.2, A6.1.1, A7.4.4 and B1.9.2](../specifications/arm/aarch32-fp-profile/armv7ar-ddi0406cd.pdf)
