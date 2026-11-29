# Intel HVF x87 control transfers through MMIO

The Intel HVF owner handles the 2 B memory operands of `FLDCW`, `FNSTCW`
and `FNSTSW`. It verifies the direction, width and translated address before
dispatch. A separate `FWAIT` in the waiting store spellings retains its own
instruction boundary. The no-wait stores can transfer the control and status
words while an unmasked exception is pending.

A completed `FLDCW` normalizes the Intel control word and recomputes the
exception summary and busy bits from the sticky flags and new exception masks.
The next waiting x87 instruction observes a newly unmasked exception. The
XSAVE overlay preserves x87 stack contents, tags and pointers and the MXCSR and
vector banks. Inactive x87 state uses its architectural initial values. The
overlay takes linear time and space in the bounded XSAVE image size.

The native checkpoint reader binds a pending load to a valid x87 admission
boundary and 2 B input request. The input and captured instruction length
survive owner replacement. The no-wait output captures its value before
dispatch and retains it until acknowledgment. A failed completion remains
fenced with the retained reply.

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The three instruction forms each have a single 2 B operand. | High | Exercise the ModR/M encodings, wrong EPT directions, LOCK, register forms and a preceding FWAIT. Keep nearby data bytes as guards. |
| The Intel FCW and FSW rules apply to the admitted native profile. | High | Execute all 65,536 control inputs and every combination of six exception flags and six masks on a physical Intel Xeon E5-1650 v3. Verify the reported values and the old x87 stack and vector state. |
| The checkpoint owns its instruction and transfer after dispatch. | High | Replace the instruction with UD2 before recreating the owner. Match direct and restored transactions against guest RAM and check the saved RIP of the #MF from FWAIT. Fail instruction retirement in the SDK model and check that the fenced record applies no second update. |

The baseline rejected four selected encodings before dispatch. QEMU 11.1.2
and Rosetta both left FSW at `0x3801` after unmasking the sticky invalid-operation
exception. The physical Intel result was `0xb881`. Hardware also confirmed the
control word's reserved-bit normalization.

[Intel SDM Volume 1 §8.1.3.3 and Volume 2A FLDCW, FNSTCW and FNSTSW](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

All 377 tests in the six owning SDK model and integration targets
passed. The portable Intel library passed 53 tests. The 22 prepared
runner and 16 workflow contract tests passed. The eight-case Intel
guest linked and its signature and Hypervisor.framework entitlement
were verified. Native MMIO execution is pending.
