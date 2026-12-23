[← Documentation home](../../../README.md)

# SDK control-register write and readback probes

The earlier SDK observation from
[run 41954251789](https://github.com/HexRaysSA/rax/actions/runs/41954251789)
reported mandatory bits in the write masks for guest CR4 and the CR0/CR4
guest/host masks. The [primary SDK header](../../specifications/apple/hypervisor-sdk-27.2/hv_vmx.h)
defines a bit set in both returned masks as mandatory one. It says an
incompatible write may fail. That does not establish the effective value
after an accepted write.

The [probe](../../../tools/backend/hvf/intel_vmcs_native.c) now records six ordered
write/readback operations on its unentered vCPU, after its existing field/MSR
observations. It destroys that vCPU and VM afterward. It executes no guest
instruction and does not modify RAX's CPU-transfer implementation.

| Probe | Write interface | VMCS field read back | Requested value |
|---|---|---|---|
| cr0-vmcs | VMCS | `0x6800` | `0x80010033` |
| cr4-vmcs | VMCS | `0x6804` | `0x220` |
| cr0-mask | VMCS | `0x6000` | `0x20` |
| cr4-mask | VMCS | `0x6002` | `0` |
| cr0-register | Register API | `0x6800` | `0x80010033` |
| cr4-register | Register API | `0x6804` | `0x220` |

The four CR0/CR4 probes also read the architectural register API. Each operation
retains its write status, raw VMCS read status/value, and register read
status/value where applicable. Unattempted register reads have an explicit
false marker and null status/value. An API error is an observed result, not a
successful write. The wrapper requires the complete ordered probe inventory;
its success flag identifies a completed observation, without asserting that
the requested values were accepted or that a guest could enter.

The existing manual `native-intel-hvf-availability.yml` workflow collects this
probe. [Qualification](sdk-control-write-qualification.json) retains the earlier
mask records and the changed probe's compile/link/signature checks. The local
Apple Silicon negative control returned before VM creation, so it made none of
the six writes. The [native observation](sdk-write-observation-41984088353.json) from run
41984088353 completed all six writes successfully. Raw readbacks exactly
matched the requested values, including the requests missing reported
mandatory bits. CR0/CR4 VMCS and register readback matched before guest entry.
This SDK accepted these requests without normalization in this measurement.
The later [RAM-entry matrix](ram-entry-controls.md) shows their consequence at
VM entry: the SDK normalizes both masks, and neither the masks nor the write
interface causes the failed entry.

The first probe emitted a synthetic unsupported status for the two mask rows,
where no register read was attempted. Those two fields are not SDK error
observations. The raw record is retained unchanged; the corrected probe marks
them unattempted with null status and value. Its local cross-build/signature
check and pre-VM Apple Silicon refusal passed. The
[corrected native record](sdk-write-observation-41985634674.json) from
[run 41985634674](https://github.com/HexRaysSA/rax/actions/runs/41985634674)
again completes all six writes and matching raw readbacks, with null status and
value for the two unattempted register reads. No guest instructions run in
either write-only measurement. The separate [RAM-entry matrix](ram-entry-controls.md)
measures the entry-time consequence, because API readback alone does not prove
equal execution behavior.

| ID | Assumption | Dependent result | Stress test / falsification probe | Status |
|---|---|---|---|---|
| A1 | The earlier mask constraints apply to the current Intel SDK host | Candidate explanation for the first RAM-control failure | Capture current masks and compare both write interfaces with their readbacks; differing masks or normalization can disprove that explanation | Constraints confirmed on the new SDK host. The masks as the cause of the failure are falsified: stale read shadows caused it |

High impact: this is a constraint/normalization investigation, not proof of the
native failure's cause. The [first-frontier failure](README.md) was closed by the
[read-shadow correction](control-shadow-import.md) and
[run 42006230493](native-checkpoint-pass.md). The added six operations take
constant time/storage; the existing complete probe remains linear in its field and MSR inventories.
