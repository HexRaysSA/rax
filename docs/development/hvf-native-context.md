[← Documentation home](../../README.md)

# Intel HVF checkpoint producer

The Intel backend emits producer kind `7` (`HVF_INTEL_CONTEXT`) for CPU and
shared VM records. New CPU records use the inner tag `RAXHVI05`, which adds the
TSC-deadline image and complete MMIO data-breakpoint causes. The reader also
accepts `RAXHVI01` through `RAXHVI04`. New shared records use `RAXHVG03`, which
marks a configured CPU topology. The reader also accepts `RAXHVG01` and
`RAXHVG02`, and a VM restored from such a record keeps writing `RAXHVG02`.

Since `RAXHVI02`, CPU records retain software-owned architectural PAT state.
Explicit `RAXHVI01` input migrates only when its field schema, disabled link
pointer, valid raw PAT slot, and fixed reset-value architectural PAT are
consistent; ambiguous or malformed records reject before SDK writes.
Since `RAXHVG02`, shared records use the split PC RAM geometry. Explicit
`RAXHVG01` input remains compatible through 3 GiB; larger legacy flat layouts
reject. See
[native PC RAM layout](kvm-native-ram/README.md). The original qualification
record retains the tag used by that earlier run.
Files require both records, the ordered CPU projections, execution/clock state,
and the complete physical backing image. A public register projection alone is
rejected for native restore.

The [qualification record](hvf-native-context-qualification.json) separates
portable admission, SDK-model execution, SDK ABI checks, and physical Intel
execution. The complete audit findings remain open.

## State and admission

Each CPU record retains 25 SDK register values, the admitted guest/control VMCS
schema, six SDK-managed syscall/kernel-GS/TSC-AUX MSRs, and the full host-sized
XSAVE image. It also retains canonical TPR including subclass bits, APIC_BASE,
HLT/shutdown state, a guest TSC time point, deferred input/output continuations,
received input bytes after failed completion, error latches, host step state, and the original running/pending clock binding. Read-only exit information and host-owned VMCS pointers are not writable
restore state. Remaining intercept/exception profiles require separate
qualification.

The public x87 projection retains 80-bit values and reconstructs full tags from
FXSAVE's abridged tags. XSAVE initial components ignore stale register bytes.
Standard MXCSR handling is independent of the SSE in-use bit; compacted images
use their corresponding initialization rule. Public overlays materialize initial
legacy state before marking it in use and preserve opaque host components.
PAT is software-owned architectural state. Intercepted RDMSR/WRMSR and public
emulator-state import/export use the same validated value, retained in each
private CPU record. Reserved PAT byte values and unprivileged MSR accesses inject
#GP without retiring the instruction. The SDK-private link-pointer and PAT
VMCS slots are excluded from initialization and checkpoint field banks.
IA32_MISC_ENABLE retains the existing fixed intercepted profile. Architectural
PAT readback does not qualify physical memory-cache-type behavior. The
[native SDK observations](hvf-intel-sdk/README.md) record the constructor failure
and the SDK access restrictions that motivated this change; corrected native
guest qualification subsequently passes in the
[130-case run](hvf-intel-frontier/native-checkpoint-pass.md). The later
[149-case run](hvf-native-startup/README.md) also executes deadline restoration,
HLT interrupt delivery and actual multi-CPU startup.

The profile identifies guest CPUID configuration, supported host CPUID leaves,
XSAVE component geometry/MXCSR mask, VMX capabilities, admitted VMCS fields,
control policy, and physical TSC frequency when the host supplies it. Host APIC
identity and both current enabled XSAVE-size fields (CPUID leaf `0x0d`,
subleaves 0 and 1, EBX) are normalized. Maximum supported size, component
offsets, and capability bits remain strict compatibility inputs. Destination profile,
CPU identity, complete field banks, public/private projections, topology, and
RAM/MMIO association must agree before publication. No host address is encoded.

CPU payloads are bounded by 1,048,576 bytes of XSAVE state plus 131,072 bytes of
metadata, the 8-byte tag and a 44-byte TSC-deadline image. Shared payloads are
bounded by 67,108,864 bytes plus their tag. Decoders reject unknown versions, truncated/trailing bytes, malformed
field banks, invalid XCR0, and inconsistent pending transactions. These limits
are distinct from the outer checkpoint section limits.

### Queued VM-entry events

Capture, decode, and destination admission validate an active VM-entry event
against its saved guest state before any restore writes begin. An external
interrupt requires RFLAGS.IF and no STI or MOV SS blocking. A virtual NMI
requires no STI, MOV SS, or virtual-NMI blocking. HLT and shutdown admit only
the event types permitted by Intel VMX. Wait-for-SIPI admits none. The checks
also cover reserved event encodings and the active error-code and instruction-
length payloads. The SDK does not expose `IA32_VMX_BASIC[56]` in the recorded
profile, so the per-vector error-code matching controlled by that bit remains
an SDK/VM-entry check. [Intel SDM Vol. 3C §§28.2.1.3, 28.3.1.4–5](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Assumption | Dependent behavior | Validation probe |
| --- | --- | --- |
| A clear valid bit leaves the event inactive. | Inactive slot and unused payload values remain byte-for-byte compatible. | Decode and re-encode records with stale data in the inactive or unused fields. |
| Guest activity and interruptibility constrain each queued event. | Capture and decode reject an incompatible record before restore. | Check NMI and IRQ blocking, HLT and shutdown exceptions, wait-for-SIPI, and valid versus reserved fields. |
| The event belongs to the stopped CPU's VMCS. | A file restores each queued event to its original owner. | Save and restore 1, 2, and 4 CPUs with distinct queued events in the SDK model. |

RAX's synthetic #GP uses the guest CR0.PE field that VM entry will load. In
real-address mode, the entry information queues vector 13 with no error code
and leaves the unused payload field untouched. In protected mode, including
virtual-8086 and IA-32e mode, it queues vector 13 with a zero error code. The
SDK model checks an invalid PAT write at the original RIP, then captures and
restores the pending real-mode event. The test retains a distinct value in the
unused payload field to detect an unintended write.
[Intel SDM Vol. 3C §§28.2.1.3, 28.6.1.3](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

### Legacy PAE paging

Active legacy PAE can retain four cached PDPTEs whose values differ from the
table in guest RAM. The native Intel record carries the four VMCS fields.
Capture and restore through the legacy public CPU projection reject this
paging mode because the projection has no cached bank.
[Intel SDM Vol. 3A §5.4.1, PDPTE Registers](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

GitHub-hosted Intel macOS passed the whole-file continuation at
`a7aa74916648ca91a03512783084bc69fd4d7889`. The guest enabled PAE paging and
emitted `0x5a` before capture. The test then zeroed the PDPT in RAM and
confirmed all four cached entries in the private record. After destroying the
source VM and deleting its kernel, the test restored a fresh VM, verified the
zeroed RAM table and the saved VMCS bank, and required the guest to emit `0xa5`.
The same run passed both pending XMM checkpoint continuations.
[Hosted Intel checkpoint job](https://github.com/HexRaysSA/rax/actions/runs/45484576112/job/138766416831)

The job log and GitHub artifact metadata report ZIP SHA-256
`98a46e4d84d1bef12dec92b537458167b15c8b845b334c0515cab069c436b116` for
artifact `14967066760`.

Hosted run `45759324408` at `22dfee6aad54` passed the PAE file continuation
again. The signed harness exercised both legacy rejections, verified the
cached bank in the source and fresh target, and resumed execution with the
PDPT in RAM still zero. The retained PAE log SHA-256 is
`ce51b1c50dda761e6c229b66c218af7313c732041edc035d1aa618dc302ae18b`.
[Hosted PAE and pending-MMIO checkpoint job](https://github.com/HexRaysSA/rax/actions/runs/45759324408/job/139705341644)

Hosted Intel run `45791687610` passed the PAE continuation at
`b59e6eaf75b367b33692de744e1a39ff0d1fa078` alongside the two warm and two
fresh pending-MMIO continuations. The verified archive retained the PAE
log with SHA-256
`092edaf1affda28167a25687967bec67602e5cfb44c9cd6b695d7da3298a4e93`.
[Hosted warm and fresh checkpoint job](https://github.com/HexRaysSA/rax/actions/runs/45791687610/job/139812034242)

## Publication and rollback

The registered memory layout retains the PCI bridge. Its interrupt sink
takes a weak VM reference and upgrades it for each delivery so the final
VM owner can release the SDK VM and RAM even when a callback survives.

The VM boundary excludes owner requests, IRQ-queue writes, CPU lifetime changes,
and mapping changes. Existing VMM device/RAM guards cover controlled writers;
independent raw aliases still require caller quiescence.

The VMM captures a destination backup before writes. CPU state is programmed
while all owners are stopped, followed by RAM/shared state and derived TPR/TLB
publication. A partial SDK failure fences ordinary entry. Rollback restores
CPU/private state, RAM, and shared state, including the original host-clock
binding and VM epoch; failed rollback poisons the VM so peers
cannot enter or capture a partially restored machine.

Forward VM restore retains the current debugger's MTF and #DB/#BP controls and
clears stale completion notifications. Rollback uses the original destination
notification state. Raw CPU-context import uses the captured debugger payload;
it is a CPU operation and requires independent device consistency from its
caller. A raw import containing host debug controls requires the `debug` feature.
Guest RFLAGS.TF remains independent of that host capability.

All scoped CPU captures use one `hv_tsc_clock` anchor. Raw backend restores
establish the shared TSC epoch at the first attempted SDK entry. A managed VMM
restore starts both the shared TSC and device clocks at its first scheduling
turn. Parallel execution validates the phase and starts the clock before
transferring any vCPU to its worker. Each vCPU uses that shared epoch to
install its offset on entry. Rollback
restores the destination's original running or pending clock domain. Time spent
in a failed restore counts toward an already running host-clock relation. TSC
offset arithmetic wraps modulo `2^64`. The relative-clock APIs are resolved at
runtime and require their macOS 11-or-later SDK availability. Missing APIs cause
explicit admission failure.

### Paired Intel TSC and VMM checkpoint capture

The stopped Intel lease now carries one `hv_tsc_clock()` result and its
paired host-monotonic instant. The shared record and each vCPU record use
the lease's TSC value. The VMM uses the paired instant to capture its wall
clock and all LAPIC countdowns. Apple defines the SDK clock as a monotonic
host-TSC-rate counter with an implementation-dependent offset.
[Retained SDK declarations](../specifications/apple/hypervisor-sdk-27.2/hv.h)

RAX brackets the SDK call with two host-monotonic samples and uses the
midpoint. If the native observation lies in that interval, the alignment error
is at most half the bracket duration, rounded up to the next nanosecond.
The clocks remain in their original units and the wire record keeps its
existing layout. Sampling the pair uses constant time and space.

The SDK model held the clock call open for at least 150 ms. At the parent,
the VMM saved 162,110,333 ns, 51,958 ns after the model's upper witness at
162,058,375 ns. The regression requires the saved clock to lie within the
interval observed inside the SDK call.

All 112 Intel owner SDK-model tests passed, including the paired-clock
regression and the 1, 2 and 4 vCPU file restores and rollback cases. The
Arm64 macOS library check and x86-64 Linux KVM cross-check also passed.

The first hosted startup run saved a terminal source at ACPI S5. Its
156,805-byte file contains `RAXPCD05` with the power-off flag set to 1.
The restored VM retained the `0x600d600d` boot marker, as required for
a powered-off checkpoint. The continuation fixture now emits a serial
marker before shutdown and receives an ordinary host console quit. This
leaves the source live at the BSP's yield loop while the APs are halted.
[Initial hosted run](https://github.com/HexRaysSA/rax/actions/runs/46270935193)

The revised `vmm-startup` profile passed all nine hosted cases on virtualized
Intel macOS 15.7.9, build 24G830, with SDK 15.5. It verified cold boot, detached
file continuation, and firmware discovery for one, two and four vCPUs. Each
detached restore changed the marker to `0x700d700d` with the source kernel
absent. Each secondary handled two additional fixed IPIs after restore.
Verification matched both published archive digests, the signed untranslated
x86-64 consumer and its Hypervisor entitlement, all source inputs, and the
serial and continuation witnesses. The timing interval assertion was exercised
in the SDK model. Bare-metal Intel execution remains open.
[Verified hosted run](https://github.com/HexRaysSA/rax/actions/runs/46272491717)

| Assumption | Dependent result | Falsification probe |
|---|---|---|
| The SDK samples its counter during the call | The midpoint bounds host-time alignment error | Hold the SDK call open and check the saved wall time against both interval witnesses. |
| The stopped lease covers all native CPU and shared records | Every record carries the same native anchor | Validate the native graph, then restore detached files with one, two and four vCPUs. |
| The continuation source is live when captured | The new marker and IPI counts require actual post-restore execution | Require the guest serial signal and a BSP stop at the yield loop. The terminal source in the first run falsified this assumption. |

### Coordinated Intel checkpoint clock restore

The previous restore published the VMM wall clock before starting the native
TSC epoch. A two-vCPU SDK-model probe waited 150 ms after restore, then
recaptured with no native entry in the SDK trace and unchanged CPU
projections. The wall clock advanced from 15,520,187 ns to 181,583,187 ns,
a difference of 166,063,000 ns.

Restore now commits the saved clock phase in a stopped state. On the first
managed scheduling turn the backend repeats the paired host-monotonic and TSC
sample under its exclusive lease. It checks the saved wall phase before
publishing the shared epoch and releasing the CPUs. Device timers can then
advance during HLT, including TSC deadlines whose vCPU has yet to enter the SDK.
In the round-robin scheduler, the first scheduling turn follows console and
debugger stop checks and the dispatch of pending checkpoint I/O. The default
engine for several vCPUs starts the clocks before it creates its worker threads
and before it polls the console or GDB. It finishes pending checkpoint I/O
before that, unless a GDB transport is attached. Terminal checkpoints can return
without starting the clocks. This is a constant-time activation for the full CPU
graph.

At `fea2473f1331`, all 113 SDK-model owner tests, 14 timing tests, and eight
portable Intel checkpoint-format tests passed. The model held the saved phase
across a 150 ms pause without entering the SDK, rejected a mutated wall base
before entry, and restored an ACPI S5 checkpoint with its clocks still stopped.

The hosted Intel run passed all nine startup, detached continuation, and
firmware-discovery cases on untranslated Intel macOS 15.7.9 in a virtual
machine. Each detached restore, with one, two, or four vCPUs, held the saved
wall phase across a 25 ms pause and advanced it during execution. Every
secondary handled two more fixed IPIs after restore. Verification matched both
archive digests, the signed consumer and its Hypervisor entitlement, the
source hashes, and the three serial clock-hold markers.
[Hosted Intel startup run 46275706655](https://github.com/HexRaysSA/rax/actions/runs/46275706655)

The hosted checkpoint test saved a halted BSP with a future LAPIC TSC
deadline. A warm restore preserved both clock phases across a 25 ms pause.
The resumed BSP executed the interrupt handler and completed its port output.
The LAPIC cleared the deadline, and the CPU returned to the runnable state.
The same job passed the pending MMIO, legacy PAE, live GDB, queued INIT, and
SMP ISO regressions. The checkpoint archive digest and its pinned source
revision, entitlement record, and all six test logs were verified. Both
hosted runs used virtualized Intel macOS. Bare-metal Intel remains unverified.
[Hosted Intel checkpoint run 46275703753](https://github.com/HexRaysSA/rax/actions/runs/46275703753)

| Assumption | Dependent result | Falsification probe |
|---|---|---|
| The CPU set remains stopped through activation | Native and device clocks start from one paired sample | Recapture before the first turn, perturb the staged wall base, and check rejection before SDK entry. |
| A scheduled turn can start before any halted CPU enters the SDK | A restored TSC deadline can wake an entirely halted VM | Capture a halted BSP with a future deadline. Require the restored guest to execute the interrupt gate and complete its port output. |

## Evidence boundary

`hvf_intel_owner` executes the production Intel backend and VMM through Rosetta
with SDK functions supplied by the test executable. It covers real `.rxc` file
round trips, pending I/O, debugger publication/rollback, clock rebasing, and
injected partial SDK failures. It creates no physical Hypervisor VM and executes
no native guest instruction. Portable library tests cover XSAVE projection and
record admission without the native SDK.

The hosted `mmio` profile covers its represented RAM/MMIO/MSR, deadline,
startup and interrupt paths. Separate profiles cover other MMIO and interrupt
forms. The [native consumer](../../tools/backend/hvf/README.md) selects them.
Injected rollback failures are covered by the SDK model. IRQ/device
conservation, replay and bare-metal Intel execution remain open.
[Audit ledger](audit-remediation-2026-10.json)

### Hosted checkpoint workflow

[native-intel-hvf-checkpoint.yml](../../.github/workflows/native-intel-hvf-checkpoint.yml)
saves and restores real checkpoint files with the `rax-vm` library tests on
hosted Intel macOS. It is started by hand. The table compares
[run 46275703753](https://github.com/HexRaysSA/rax/actions/runs/46275703753) at
`fea2473f1331` with
[run 51192067352](https://github.com/HexRaysSA/rax/actions/runs/51192067352) at
`01bcb515b563`:

| Test | 29 November 2026 | 23 December 2026 |
| --- | --- | --- |
| A halted BSP wakes at its restored TSC deadline | Passed | Passed |
| [Pending XMM transfer](hvf-mmio-xmm.md#pending-xmm-transfer-in-a-native-vmm-file) with two and four vCPUs | Passed | Passed |
| Legacy PAE with cached PDPTEs | Passed | Passed |
| Resume through GDB after a saved triple fault | Passed | Failed: the device was accessed although the request had to stay pending |
| Saved INIT waits for a pending MMIO request | Passed | Failed: the secondary CPU was still online at the end |
| SMP ISO boot with two and four vCPUs | Passed | Passed |

The cause of the two failures is unknown. The later run is the first one since
several vCPUs run on [one host thread each](hvf-native-scheduling/README.md#default-engine)
by default.
