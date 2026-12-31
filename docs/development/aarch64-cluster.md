[← Documentation home](../../README.md)

# Software AArch64 CPU and interrupt ownership

The software VMM gives the configured processing elements one VM-owned GIC.
The coordinator starts with CPU 0 online. A valid PSCI `CPU_ON` queues the target
entry point, context ID and return execution state; the target remains
`ON_PENDING` until the coordinator installs that entry state. `CPU_OFF` parks the
calling PE. `AFFINITY_INFO` observes the same state machine, including aggregate
levels. These paths do not turn a secondary power-off into machine shutdown.

Software PSCI `CPU_SUSPEND` implements two original-format core-local states.
`PSCI_FEATURES` returns `0` for both function IDs.

| Power state | Wake and guest entry | Checkpoint owner |
| --- | --- | --- |
| `0x00000000` | An interrupt resumes at the next instruction. The PE retains its architectural state and ignores the entry and context arguments. | Per-CPU WFI latch. |
| `0x00010000` | A physical interrupt routed to the PE wakes it. The PE resets its architectural state, preserves the caller's return endianness, and starts at the physical entry with the supplied context in R0 or X0. | Shared PSCI phase, resume address, context and return state. The existing CPU and GIC records retain the timer and interrupt frontier. |

The coordinator keeps a suspended PE online. `AFFINITY_INFO` reports ON and
`CPU_ON` returns `ALREADY_ON`. Powerdown keeps the shared interrupt controller,
system counter and retirement totals. The reset entry starts with address
translation disabled and asynchronous exceptions masked. An already pending
physical interrupt takes the same reset entry. SEV, debugger wake, and a
virtual exception alone cannot complete powerdown. AArch32 callers use the
32-bit function ID and can select a Thumb entry.

Other state encodings return `INVALID_PARAMETERS`. A powerdown entry must be
aligned and backed by guest instruction RAM. Admission checks the same
constraint when restoring the shared record, before publishing restored
execution. Powerdown records use execution tags `RAXEXE17` and `RAXEXE18`
without and with PL011, respectively. Checkpoints with no suspended CPU use
`RAXEXE15` and `RAXEXE16`. Generated device trees advertise implicit WFI.
Software-backend guests can request powerdown explicitly.

See [Arm DEN0022D](../specifications/arm/psci-den0022.pdf) sections 5.1.2,
5.4.2.1, 5.4.3–5, 5.4.9, 5.7, 6.4 and 6.9.

| Assumption | Falsification probe |
| --- | --- |
| An interrupt-routed wake is distinct from an event or a host wake. | Send SEV and call host wake before routing an SGI. Check that the PE retires zero instructions while parked and that the SGI survives reset for guest acknowledgement. |
| CPU-local reset preserves the platform clock and resume ABI. | Compare the source and restored VMM at the timer deadline, including the physical counter, endianness, context argument, return PC and retirement count. |
| Pre-powerdown records have no pending powerdown entry. | Change the execution tag in both directions and require both inconsistent records to fail decoding. |
| An ordinary CPU step does not need the PSCI control lock. | Poison the control lock and verify the existing HVC, SMC and SEV error paths. HVC and SMC retain retirement up to the failed firmware call. SEV fails before altering the event latches. |

Freestanding two- and four-PE software guests exercised SGI wakeup. The CLI
restored four files with their original kernel paths absent, including a
capture for each secondary in the four-PE guest. Changing the saved entry to
the PL011 window caused restore to fail before guest output. A separate VMM
test replayed physical timer wakeup in both topologies through the shared
retired-with-idle clock.

The flat topology retains the existing MPIDR affinity values `0..count-1`.
The device tree lists every configured CPU, its affinity and `enable-method =
"psci"`. Each PE binds its own ICC registers, IRQ mirror and timer PPIs. Shared
GIC distributor state is independent of CPU architectural reset. Resetting or
starting a PE therefore preserves the distributor and other PEs' interfaces.
External SPI levels supplied through the VM API reach the shared controller.

Redistributors use the existing low window until the UART boundary. Additional
frames occupy a separate region above both the low devices and guest RAM. The
GIC device-tree node lists the actual region count and stride. `GICR_TYPER.Last`
terminates each contiguous redistributor region (IHI0069H12.11.37), including
the low region when additional frames occupy the high region. Targeted SGIs use
all affinity fields and range selectors; all-other-PE requests exclude their
sender. An already-active SPI cannot be acknowledged again before deactivation.
RSS is advertised where range selectors are implemented.

The full-machine software profile resets into the Non-secure world and enables
the advertised HVC conduit. Its A32 and T32 HVC paths validate EL/enable controls
and retire exactly once on successful dispatch. Disabled calls remain at the
fault frontier. Conditional ARM HVC and Thumb HVC inside IT select UNDEFINED from
the documented constrained-unpredictable outcomes. Nonzero firmware immediates
do not dispatch PSCI. A32 callers receive `NOT_SUPPORTED` for every 64-bit
PSCI function identifier, including `AFFINITY_INFO` (DEN0022D5.2.1). Standalone and user-mode construction keep their existing
reset profile.

## Shared platform checkpoint

A software ARM cluster stores its shared state in the execution extension. The
tag is `RAXEXE15` without PL011 and `RAXEXE16` with it, or `RAXEXE17` and
`RAXEXE18` while a CPU is suspended. `RAXEXE02` files remain readable. The
bounded payload contains GIC configuration, distributor/SPI state, every PE's
private interrupt and CPU interface state, the power state machine and queued
requests, and the redistributor mapping. IRQ mirrors remain target-owned Arcs;
restoration republishes their levels rather than replacing their identities.
Other architectures use `RAXEXE04` for the PC platform, `RAXEXE09` for the RV64
platform and `RAXEXE01` when no platform record is needed.

Admission checks topology, queue/state/online agreement and target mapping before
publication. Both platform locks are acquired before the VMM CPU/RAM commit;
the shared graph is published only after that commit succeeds. A failed commit
leaves the shared platform state unchanged. This does not make legacy fallible
CPU imports or every other device a whole-VM transaction. Software AArch64 SMP
restoration rejects records missing required shared interrupt/power state.

The graph payload complements architectural CPU projections. Checkpoints also
save the private CPU context, exclusive reservations and the retired clock, and
the debugger can select a CPU. Apple Silicon HVF CPUs enter the guest in
[finite host slices](arm-native-host-scheduling/README.md). All-writer quiescence,
full replay, other native tiers and physical Intel HVF qualification remain in the
audit scope; see [AArch64 private checkpoints](aarch64-checkpoints/README.md) for the
remaining checkpoint work. This change does not establish full C-STATE or C-SMP
completion.

With the default wall clock, each CPU of the cluster has its own host thread. The
CPUs take turns under the [coordinator](execution-coordinator.md) with a retired
clock, with a checkpoint schedule or with `--threading-mode deterministic`. On the
wall clock, they run compiled
[multi-block regions](../architecture/smir.md#aarch64-guest-execution) that
retire many instructions per native entry. The
[one-instruction native tier](a64-bounded-native/README.md) serves retired
clocks, a budget of one, single steps, and `run` for embedders that request fault
exits. Its actual
2/4-CPU VMM test checks fair quanta, native entry on
every CPU, cold-cache file restoration, and continuation against uninterrupted
execution. This is software scheduling with native JIT execution on Apple
Silicon; it does not qualify physical Intel virtualization.

## Validation and assumptions

`aarch64_cluster` exercises actual adapter instructions and public VM calls:
startup/pending/invalid/duplicate requests, 32-bit arguments, CPU_OFF/restart,
independent ICC/redistributor/timer state, masked WFI and active-SPI conservation.
Mixed-width cases execute ARM HVC and Thumb secondary instructions. Internal
unit tests cover graph publication, IRQ handle retention and framed admission.

`tools/vm/checkpoint/aarch64_cluster_oracle.py` assembles the same guest for QEMU and
the real RAX CLI with 1, 2 and 4 CPUs. It checks secondary context IDs, per-PE
priority masks, SGI delivery and EOI, WFI and CPU_OFF. The 2/4-CPU runs also save
and resume in a new process after the source kernel path is removed. This is
execution evidence, not proof of every private CPU field or native scheduling.

| ID | Assumption / basis / dependent result | Stress test and falsification probe | Status |
| --- | --- | --- | --- |
| S1 | The board uses flat affinities, matching existing MPIDR construction; PSCI, FDT and SGI routing must agree. | IDs 0/15/16/122/123/254, absent affinities and reserved bits. Any disagreement between CPU identity and target selection falsifies it. | Tested within the represented topology. |
| S2 | The VMM coordinator owns guest instruction entry and power-request draining. | Pending startup, power-off and restoration at instruction boundaries. Any execution before entry installation falsifies it. | Confirmed for the software coordinator. Apple Silicon HVF has [its own record](arm-native-host-scheduling/README.md). |
| S3 | A CPU reset does not reset a VM-owned GIC. | Preserve BSP distributor/priority state while starting and resetting secondaries. A changed BSP bank falsifies it. | Covered by adapter and guest controls. |

CPU_ON target lookup takes O(1) time; queue insertion takes amortized O(1).
Aggregate affinity queries take O(N). Shared checkpoint time/storage is
O(32N + I + A + L + Q), for N PEs, I SPIs, A active-priority entries, L queued LPI
entries and Q power requests. No throughput claim is made.

Private CPU state and reservations are saved in
[checkpoints](aarch64-checkpoints/README.md). Medium-impact remaining work includes
broader GIC security/legacy profiles and measured high-CPU-count performance.

Primary references, archived under `docs/specifications/arm`, are Arm DEN0022D
(PSCI1.1), sections 5.1.3–5.1.5, 5.2 and 5.5–5.7; Arm IHI0069H, affinity routing
and ICC/GICR register descriptions; and the Arm A32/T32 ISA v2025-03 HVC A1/T1
entry. `cluster-provenance.json` records exact source URLs, hashes and notices.

Software reservation coherence for tracked RAM writers is described in
[aarch64-reservations.md](aarch64-reservations.md). Writers outside its tracked
paths still need coordination by their owner, also during a checkpoint.

The [event-latch repair](a64-events/README.md) adds synchronous SEV broadcast,
local SEVL, atomic WFE consumption and conditional ARM/Thumb publication. It
retains the serialized Boolean and each target's stable handle across admitted
CPU restoration. Native PAuth writeback preserves a signal received in a helper.
Its event qualification does not close the remaining full audit findings.

## AArch32 CPU_ON data endianness

The software cluster includes the calling core's CPSR.E in the AArch32
secondary's requested PSTATE. The entry address still selects ARM or
Thumb independently. The existing pending CPU_ON record already carries
this PSTATE, so the same bit reaches the destination on direct startup
and after reloading a pending checkpoint. Older records retain the
endianness in their saved PSTATE. Setting the bit takes constant time
and adds no storage to the request.
[Arm DEN 0022D, section 6.4.3](../specifications/arm/psci-den0022.pdf)

| Assumption | Falsification probe |
| --- | --- |
| The pending request carries CPSR.E from the cold-start caller. | Queue CPU_ON from little- and big-endian ARM and Thumb callers. Restore the pending request from disk and run the target in the opposite instruction set. |
| The bit governs real memory access. | Have the started core execute LDR on bytes `01 23 45 67`. Require `0x01234567` with E=1 and `0x67452301` with E=0. |

QEMU 11.1.2 on a two-core Cortex-A15 model provides an independent
encoding and data-order check. Both instruction sets loaded the expected
value when the secondary selected its data order with SETEND. Its
firmware CPU_ON loaded the little-endian value even when the caller used
SETEND BE. Arm DEN 0022D specifies caller endianness for the inherited
state. The QEMU result establishes the data-order control and the model's
firmware divergence.

On physical Intel Linux, the software-cluster regression failed before
the fix with saved PSTATE `0x20` instead of `0x220` for the big-endian
ARM caller. It passed after the fix for all four combinations of caller
instruction set and byte order, along both the direct and restored
paths. All 68 tests across the unfiltered `aarch64_cluster`,
`runtime_checkpoint_bundle`, `checkpoint_resume`, and
`checkpoint_cpus` targets passed. These runs qualify the software
cluster. The focused and integration logs have SHA-256 digests
`9d071376493059e00c0e2323db3221cdf3246d6ae027e93bc9b222b7c18f6fe9`
and `855ce17d7ca5bbbb27d4072caa8af2c151c21c9000c53a34cde8fe91126001b3`.

## Admission of a saved CPU_ON request

The software AArch64 cluster now checks the address of each pending
CPU_ON before preparing replacement CPUs or opening restore resources.
Guest CPU_ON and checkpoint restore share the alignment and mapped
instruction RAM check, including exclusion of the GIC distributor,
redistributor frames, and PL011 UART. Restore validates each requested PSTATE, including the target PE's saved
execution controls and the effective PSCI settings for AArch32 requests. The snapshot representation is unchanged.
Validation visits each pending request once and uses bounded storage per
request.

| Assumption | Falsification probe |
| --- | --- |
| A saved CPU_ON targets instruction RAM and a representable PSTATE. | Reload source-free bundles with an unmapped entry, a GIC or UART entry, and an invalid saved PSTATE. Require rejection before publication. |
| Invalid admission leaves live ownership intact. | Compare the directly observed CPU, shared controller, RAM, clock, and scheduler state after each failed restore. |
| Valid pending startup still reaches the target PE. | Reload the unmodified guest-produced file, run the coordinator, and require the secondary's register marker. |

The baseline published a file with a pending startup at
`0xfffffffffffffffc`. The corresponding fixed-source test rejected
each malformed record and continued the unmodified file on physical
Intel Linux using the software backend. The failing and passing log
digests are
`989288f5405262c507fbf0c67e36e021cf45a4a22ccd7adec37297e040760228`
and `327c35663724e8af44a9ddce2d1820af80c951f4e4abf66a9316edb4059e705a`.

The four unfiltered cluster and checkpoint integration targets passed
all 68 cases in the isolated startup-admission build. Its Cargo log
SHA-256 is
`373526b96d66c1a0d3a49896143e2f6c652501fc402646c1d0ccdcbab3ce864d`.
The integrated source also passed both startup regressions together.
The startup-admission and AArch32 endianness logs have SHA-256 digests
`3f5b9bcfaa494cea237cbcb629bbce0818f04724fc502d2f556009df1ba8c0d4`
and `ba73d0f0f2102b83769cdf9a1d7b5cd01441da2bc00cd5345f6f238eab808b40`.
All 68 cluster and checkpoint integration cases passed again with
both fixes in the same build. That Cargo log has SHA-256 digest
`8144a5d5d07df0a0e3706e7e2958204d5f9e24535a48342825475b7cd9c02b1b`.

The complete library binary at
`d5499b63e40599e4e53ee8aec20f701a3269913d` ran on Intel Linux with
`smir-jit,debug,kvm,x86_64-suite`. It reported 14,262 passes, 100 ignored
tests and one failure, with zero filtered. Both PSCI regressions passed.
The Linux user-mode procfs PID-reuse test expected PID 101 and observed
102. The complete library log SHA-256 is
`b0b88315749aa5ff57a01b7fb06a1f2bd9ac9950119700604661fcf2f2945dd0`.
