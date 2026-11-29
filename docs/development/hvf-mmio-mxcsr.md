# Intel HVF MXCSR MMIO

`LDMXCSR`, `VLDMXCSR`, `STMXCSR` and `VSTMXCSR` transfer exactly 4 B
between MXCSR and a translated memory operand. The planner checks the decoded
direction and effective address against the EPT exit. Native control admission
uses the guest CR0, CR4, XCR0 and RFLAGS. The legacy and VEX control rules come
from the Type 5 exception class.
[Intel SDM Vol. 2A Table 2-22 and the instruction reference](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

A supported load updates MXCSR, publishes any matching data-breakpoint causes
and retires. A reply with a bit outside the captured host MXCSR mask delivers
`#GP(0)` in protected mode with the old RIP and MXCSR. Its data-breakpoint
causes are discarded. If the VM-entry event slot is occupied, the native owner
retains the failure and reply and fences further execution. Store dispatch
captures MXCSR in the ordinary 4 B MMIO output packet and retires on device
acknowledgment.

| Assumption | Falsification probe |
| --- | --- |
| The original decode and mask remain authoritative across restore. | Replace the destination's code before re-observing the pending access. Require the original request and reject records with a different mask, missing native provenance, disabled guest controls or the wrong packet width. |
| The MXCSR update preserves unrelated FP state. | Compare x87, XMM and YMM in standard and compacted XSAVE images with SSE active and in its initial state. Require the SSE in-use bit to survive conversion to standard format. |
| A reserved bit faults before retirement. | Compare RIP, RF, debug state and the VM-entry exception fields after valid and reserved replies. Repeat before and after replacing the owner. |

The unchanged engine rejected the first legacy load at decode. The candidate
passed all 375 tests in the six complete MMIO, SDK-owner, event, run-loop,
debug and ABI targets. The 51 Intel backend library tests also passed.
The workflow contract and prepared runner passed 16
and 22 tests respectively. The new 14-case Intel guest cross-built and its
Hypervisor.framework entitlement and signature were checked.

QEMU 11.1.2 agreed on the four valid load and store cases. It accepted
`0x80001f80` in each reserved-bit load and raised no exception. The documented
Intel behavior and the SDK-model assertions govern those cases. The hosted
profile compares MMIO with the corresponding RAM instruction through the
actual Intel guest, including restoration of pending transfers and a queued
fault.

The first hosted run reached the first device read and stopped when the test
queried live public state while MMIO completion was pending. The test now
checks the unretired RIP through the stopped checkpoint record. The original
run qualified zero cases.
[Hosted run 46208811681](https://github.com/HexRaysSA/rax/actions/runs/46208811681)

## Hosted Intel execution

The signed guest on revision `a68a00258e4b713acfae9839795992710d6c8882` passed all
14 cases through Hypervisor.framework in an Intel macOS runner with nested
virtualization. Six ran directly and eight replaced the stopped owner before
resuming. Legal legacy and VEX transfers matched the corresponding RAM
instructions in eight cases. Six reserved-bit cases delivered `#GP(0)` at
the original RIP, including restores with the invalid reply already queued.
Artifact digests and all 4,999 engine and 33 consumer source files matched the
run's pinned inputs. Bare-metal Intel macOS coverage is open.
[Hosted run 46211063112](https://github.com/HexRaysSA/rax/actions/runs/46211063112)
