[← Documentation home](../../../README.md)

# Intel interrupt-window acknowledgement

Restoring a native checkpoint may restore primary execution-control bit 2.
When RFLAGS.IF is set and STI/MOV-SS blocking is absent, this requests a VM exit
before an instruction. The former handler resumed without clearing the request,
so the same window could exit repeatedly without reaching a queued guest exit.

The handler now clears only bit 2 and verifies the full primary-control readback.
Monitor-trap and other control bits retain their current values. An already
cleared request needs no write. A read, write, or readback failure propagates
through the existing native-entry fence before another guest entry. A window
acknowledgement consumes no caller-owned interrupt, advances no guest RIP, and
does not create an instruction retirement or debugger completion.

The acknowledgement takes O(1) work and storage: one read if already cleared,
otherwise two reads and one write. Existing iterative dispatch remains O(n) for
n internal exits with O(1) host stack.

## Evidence boundary

The existing compiled backend with an independently specified SDK model observed
five failing window regressions and two passing event-slot/SDK-acknowledged
partitions. These are iteration results, not a complete owning-target result.
Complete affected targets passed: 12 event/policy cases, 14 run-loop cases,
52 actual-owner SDK cases with debug and 49 without debug, all unfiltered and
without ignored cases. Workspace format/check/build/clippy and Intel-target
clippy passed. Seven focused SDK cases also passed; these overlap the complete
targets. Exact receipts and unchanged-parent-library proof boundaries appear in
[qualification.json](qualification.json).

The SDK fixture also now models normal VM exits clearing entry-event valid and
failed entry preserving it. No backend operation was added to clear this
hardware-owned bit. Explicit normal/failed-entry cases accompany that fixture
correction.

The fixture runs actual RAX owner, entry, checkpoint and dispatch code against
modeled SDK storage. It executes no Intel guest instruction and does not create
a native Hypervisor VM. The later sections record native IRQ profiles on hosted
Intel macOS. Bare-metal Intel qualification, general interrupted-event
reinjection and deterministic replay remain open.

## Checkpoint with a queued CPU entry event

The native `entry-irq` profile runs an Intel HVF guest that arms a LAPIC timer,
enables interrupts and halts. In the restored case the stopped CPU accepts
vector `0x51` into its entry slot and the LAPIC acknowledges it before capture.
A fresh VM and vCPU reuse the stopped guest memory, restore the LAPIC model
and load the captured CPU record. The test resumes without injecting the event
again. It checks that the handler has yet to run at restore, runs exactly once
after entry, clears the in-service timer with a guest EOI and returns to the
original guest execution. A direct run exercises the same handler and checks.

Both cases passed at `ef0673a138a99ff96099929d3673e829746fcd6f` on a virtualized
Intel Core i7-8700B running macOS 15.7.9 with SDK 15.5. The process ran x86-64
without translation. The signed executable, both workflow archives and 4,767
engine inputs matched the recorded source.
[Native job](https://github.com/HexRaysSA/rax/actions/runs/44366953908/job/135023164979)
[Artifact verification](native-entry-irq-verified.json)
[Observations](native-entry-irq-observations.jsonl)

Both cases passed again at `748b0a5937bb098d146d114e9de56cd5c35ae197` on
hosted Intel macOS. The direct and restored observation records match the
earlier run byte for byte. The downloaded executable passed strict signature
verification, and all 4,884 engine inputs matched the source revision.
[Repeat native job](https://github.com/HexRaysSA/rax/actions/runs/45064920436/job/137338825983)

This exercises the native CPU record and its relationship with the caller-owned
LAPIC. The profile uses one CPU and in-memory records. Concurrent interrupt
sources and general interrupted-event reinjection remain open. The
[checkpoint workflow](../hvf-native-context.md#hosted-checkpoint-workflow)
separately covers complete VM checkpoint files with two and four CPUs. The local
build and workflow checks are recorded in
[entry-irq-qualification.json](entry-irq-qualification.json).

## Sources

The retained [Intel SDM](../../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf),
Vol. 3C Section 26.6.2/Table 26-6 and Appendix C define the control and exit reason
7. Sections 29.2 and 28.8 distinguish normal-exit and failed-entry handling of the
entry-event valid bit. The primary checksum, assumptions and falsification probes
are retained in [qualification.json](qualification.json).

## Controller-owned IRQs during native slices

The Intel HVF VMM checks for an eligible PIC or local APIC request after
normal arbitration. A finite slice can ask the CPU owner to watch for an
interrupt window when guest IF, an STI/MOV-SS shadow, or an occupied entry
slot delays that request. VM exit reason 7 then yields to the coordinator
before the next guest instruction. Normal PIC/LAPIC arbitration offers the
vector on the following turn. The controller acknowledges it only after the
entry slot accepts it.

Only the coordinator asks for this watch, in its serial turns and in
[posted rounds](../hvf-native-scheduling/README.md#parallel-intel-hvf-rounds).
It runs VMs with one vCPU, and larger VMs with `--threading-mode deterministic`
or snapshot triggers. By default each vCPU of a larger VM has its own host
thread, and these threads do not ask for a watch. They check the controllers
again before the next slice, so an interrupt that was blocked at entry waits
until the current slice ends, normally within 10 ms.

A watch set by the slice is cleared before it returns, including when the
host deadline or a different guest exit wins. The CPU owner's quiescence
guard covers the whole operation. A restored window control remains armed
until it produces a window exit. Setting or clearing the control verifies
full readback and takes O(1) work and storage. IRQs that first become pending
during a native slice are observed by the next VMM controller poll.
When the SDK capability cannot toggle the control, delivery uses the normal
controller polls at host-slice boundaries.

The `irq-window` native profile runs `STI; NOP; CLI` in three cases. A run
without the watch completes with its IRQ still queued. The direct and
stopped-restore cases yield before CLI, accept the same queued vector once,
and execute the guest's EOI and continuation marker.

### Hosted Intel witness

All three cases passed at the signed revision
`1ce2a958e4b7b121bcfdb1ca995a02bb6c878b81` on a virtualized
Intel macOS 15.7.9 runner with SDK 15.5. The probe ran in
a native Intel process. The verifier matched both workflow archives, the signed
executable, and 4,846 source files.
[Native job](https://github.com/HexRaysSA/rax/actions/runs/44572002098/job/135729325300) [Verified receipt](native-irq-window-verified.json)
[Guest observations](native-irq-window-observations.jsonl)

| Case | Guest handler visits | Controller after continuation |
| --- | ---: | --- |
| Unarmed control | 0 | Vector pending |
| Direct | 1 | EOI accepted |
| Fresh vCPU with restored LAPIC | 1 | EOI accepted |

The restored case uses a stopped CPU record, guest RAM, and a caller-held
LAPIC image. The [checkpoint workflow](../hvf-native-context.md#hosted-checkpoint-workflow)
covers coordinated file restore. Native multi-CPU IRQ ordering remains open.
Portable coordinator tests separately covered four CPU selections and the PIC
and LAPIC priority gates.

## Controller-owned NMIs

The Intel VMX profile enables virtual NMIs when the SDK capability allows
it. VM entry then blocks another NMI until the guest's IRET removes the
block. In serial turns and posted rounds the coordinator watches primary
execution-control bit 22 for each selected CPU with a pending local APIC NMI.
Exit reason 8 yields before the next instruction. The default engine with one
host thread per vCPU has no NMI watch. It offers a blocked NMI again before the
next slice. In both cases the LAPIC retains the NMI until VM-entry injection
accepts it. BSP arbitration offers an NMI the entry slot before a competing PIC
IRQ. Guest IF and LAPIC processor priority govern maskable interrupts separately.

The checkpoint records the guest interruptibility field and the VM-entry
event slot. A legacy record can adopt the virtual-NMI policy when all other
profile fields match and its saved NMI block is clear. An older producer's
unrecorded handler state cannot be reconstructed. Restore rejects a legacy
physical-NMI block on migration and rejects a queued NMI when the target
lacks virtual blocking. A target with virtual blocking can deliver NMIs
through controller polls if its SDK disallows toggling the window control.

| Assumption | Dependent behavior | Falsification probe |
| --- | --- | --- |
| VM entry establishes the virtual block and IRET clears it. | The queued second NMI waits for the first handler to return. | An interruptible VM-entry slot after the handler's OUT and before IRET, or a watched slice that passes the first instruction after IRET. |
| Restore preserves the VMCS interruptibility field before execution. | A restored CPU resumes in the original handler. | Acceptance of another NMI immediately after restoring the stopped handler to a fresh CPU. |
| The software controller retains an event until the CPU accepts it. | Each selected CPU watches only its own pending NMI. | A blocked AP NMI disappears, arms another CPU's watch, or is suppressed by a maskable priority gate. |

The `nmi-window` native probe has unarmed, direct and restored cases and
records each handler visit. Its restored case covers a stopped CPU record
and reused guest RAM. The coordinator and SDK-model tests exercise selected
CPU routing, VMX controls and publication without executing guest instructions.
[Intel SDM, Vol. 3C, Sections 27.2, 27.3, 28.2.1.1 and 28.6.1.1](../../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

### Maskable IRQ control at the virtual-NMI revision

The three maskable IRQ cases repeated at `14207bec0fd12e03bc6dcb168b0bb261a3867ffb`
on a virtualized Intel macOS 15.7.9 runner. The unarmed IRQ remained pending.
The direct and restored cases delivered one handler visit each and accepted
EOI. Their observation file is byte-for-byte identical to the earlier control.
The receipt verifies both workflow archives, the signature on the x86-64
consumer and the fingerprints of 4,878 engine inputs. This evidence covers
maskable IRQ behavior on the revision that enables virtual NMIs.
[Hosted job](https://github.com/HexRaysSA/rax/actions/runs/44650128989/job/136002666451)
[Verified receipt](native-irq-window-virtual-nmi-revision.json)
[Guest observations](native-irq-window-observations.jsonl)

### Hosted virtual-NMI entry failure

Attempt 2 of the NMI run used the same signed revision and a virtualized
Intel host with macOS 15.7.9 and SDK 15.5. Framework availability and the
signed consumer passed verification. The first NMI returned exit reason
`0x80000021` before the handler's port exit. Bit 31 denotes VM-entry
failure and the basic reason `0x21` denotes invalid guest state. The run
completed zero of its three NMI cases. The failing field is unknown.
[Hosted job](https://github.com/HexRaysSA/rax/actions/runs/44648442574/job/136020341962)
[Verified failure receipt](native-nmi-window-failure-verified.json)
[Intel SDM, Vol. 3C, section 28.8](../../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

On a first-handler failure, the probe creates a fresh VM per control
and reports the request result, guest RIP and RFLAGS, and observed exit.
Each control changes one input used by the failing case.

| Assumption under test | Control and falsification probe |
| --- | --- |
| The guest enters successfully with its configured state and no event. | Skip the NMI request and require the initial guest's HLT. |
| The public state projection does not alter VM-entry admission. | Supply the explicit initial state instead of projecting it from the vCPU. Compare the first handler exit. |
| An NMI can enter before the first guest instruction. | Complete a guest OUT first, then inject with IF clear. Compare the first handler exit. |
| IF does not gate NMIs. | Set IF for the cold entry and compare the first handler exit. |

The controls run only after a failure and produce no successful-case
records. The verified failure blocks native NMI qualification in C-HVF.

### Cold entry without an event

The first diagnostic run lost communication with the hosted runner during
guest execution. The signed build survived. The run produced neither guest
observations nor a guest log, so the failure phase within the guest probe
is unknown. [Hosted job](https://github.com/HexRaysSA/rax/actions/runs/44661487412/job/136040528403)

The independent `nmi-baseline` profile uses the same cold VM construction,
IDT and guest state as `nmi-window`. It leaves the VM-entry event slot empty
and requires HLT at the expected RIP, the continuation marker, and zero NMI
handler visits. The assumption that the cold guest state itself permits
VM entry is falsified if that control returns a VM-entry failure. The
baseline runs in its own job and its single observation covers only entry
without an injected event. Each `nmi-window` diagnostic logs its phase before
the host entry call or teardown.

The Intel macOS consumer cross-build linked and passed strict signature
verification with the hypervisor entitlement. All 21 prepared-consumer tests
and 16 workflow checks passed locally. The dispatch choices match the probe's
profile list. The cross-build performed no guest entry.

The `1190a9e3a` hosted Intel run produced one successful `nmi-baseline-hlt`
record with zero NMI handler visits. The signed executable and both archives
matched their digests. The 4,879 engine files and 15 consumer inputs matched
the Git tree. The host reported an untranslated GenuineIntel process inside a
macOS 15.7.9 guest. This verifies the cold setup without an injected event.
Virtual NMI delivery and bare-metal Intel execution remain open.
[Native control](https://github.com/HexRaysSA/rax/actions/runs/44671968208/job/136074789095)

### Phase diagnostics on the hosted runner

The phased `nmi-window` run at `4b2bff026` preserved the signed guest
consumer before entering the execution step. The hosted runner then lost
communication. GitHub retained one build archive and did not publish a
runtime archive. The build archive matched the service's digest. Its
4,879 engine inputs and 15 consumer inputs matched the commit, and the
x86-64 executable passed strict signature verification with the hypervisor
entitlement.

The cold-entry control and the phased probe used byte-identical guest
executables. The control verified entry with an empty event slot. The
phased run yielded no handler count or phase observation, so whether the
first injection or a subsequent diagnostic ran is unknown. Native
virtual-NMI delivery remains unqualified.
[Hosted job](https://github.com/HexRaysSA/rax/actions/runs/44673875789/job/136080967265)
[Verified build receipt](native-nmi-phase-build-verified.json)

### Hot entry and independent SDK control

The signed `nmi-hot-entry` consumer reached its ordinary guest port marker
and completed it before offering the NMI. The next entry failed with reason
`0x80000021`, before any handler port exit. [Hosted RAX consumer](https://github.com/HexRaysSA/rax/actions/runs/44738498804/job/136295848412)

The independent SDK-only program staged event `0x80000202` with guest
interruptibility initially zero. The empty event slot reached HLT, and
the maskable IRQ produced one handler visit, IRET, and continuation. Both
NMI trials, with IF clear or set, failed with reason `0x80000021` and exit
qualification zero. The saved interruptibility value was 8 and no handler
instruction ran. The runner required the virtual-NMI pin control, so the
probe could not test entry with that control disabled. The program uses the
Apple SDK directly. It reproduces the failure on the virtualized Intel
runner independently of the RAX backend. The cause in the host stack and
bare-metal behavior remain unknown.
[Hosted SDK-only control](https://github.com/HexRaysSA/rax/actions/runs/44743699288)

- Tested SDK probe revision `9df2e9c5990415f5ceb0de7ed4c4b07bc3354adf`
- Runtime artifact `14632670471`, SHA-256 `83de7c43dde09996458b492fb503391f6c3f8aa098217acd708b8617a2f39df5`

### Active and halted NMI entry

The [hosted port cases](../hvf-mmio-xmm.md#hosted-intel-stopped-input-qualification)
delivered NMIs after a guest HLT and executed a count update in each handler.
That handler ends in HLT. The earlier SDK cases injected into an active
guest whose handler would exit on OUT before IRETQ. The
`nmi_entry_boundaries` workflow input varies those two conditions independently
with IF set. It uses the same SDK-only consumer and a fresh VM for every
case. Empty-event and IRQ controls establish the initial state and the
control path that resumes after a port exit inside the handler.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| The guest's activity can account for the different results. | Compare activity 0 and 1 with the same handler. The halted cases must execute HLT before injection and record the HLT-state field. | High |
| The OUT in the handler can account for the different results. | Vary OUT without changing the entry activity. Check that an admitted NMI increments the visit register once and that IRETQ preserves the stack and flags before the next HLT. | High |

An NMI is permitted when VM entry loads the HLT activity state. A rejected
entry is recorded as a diagnostic outcome. The local x86-64 cross-build
passed strict signature verification. It performed no guest entry.
[Intel SDM Volume 3C, §§28.3.1.5 and 28.6](https://cdrdv2-public.intel.com/835758/325384-sdm-vol-3abcd.pdf)


The signed SDK probe ran on the same macOS 15.7.9 build and runner image
version as the hosted RAX port profile. The empty event and external IRQ
controls reached their expected HLT. The four NMI cases all failed with
VM-entry reason `0x80000021`, qualification zero and interruptibility 8.
None reached the handler. These observations eliminate the two tested
variables as sufficient explanations for the difference in the SDK
fixture. The hosted RAX handler reaches HLT after its guest count update.
Return through IRETQ was tested separately below.
[SDK boundary run](https://github.com/HexRaysSA/rax/actions/runs/46228786871)

The workflow validated six observations. The four NMI rows record failed
delivery. Artifact `15297142487` SHA-256
`fa171b5de7888d55f8d53dc75fae295c0f6bf4dfec8cc8c0200fa706cb526355`
and its signed x86-64 binary matched the retained receipts. Strict
signature verification, the hypervisor entitlement and all three C
source hashes matched revision `79152e7e9a0bf5f3bab50825c63a410a7d968bb6`.

### Halted NMI return and queued checkpoint state

The `halted-nmi-return` profile uses the native RAX port-debug fixture.
The guest reads an input byte, takes its port breakpoint, and reaches HLT.
The NMI handler records its visit and executes IRETQ. Two further HLT
instructions let the probe observe the architectural state after each
return.

Hosted Intel run `46229814867` at
`6379d86a423c5caa24f92bc0cc950177e4b3ef28` passed the live-owner case.
Both NMIs ran and returned to the guest, advancing RIP from `0x1000c` to
`0x1000e` at the two subsequent HLTs. The fresh owner captured after
queuing the first NMI restored successfully and then returned an
unexpected exit before the first expected HLT. The original assertion
recorded only the failed HLT check.
[Hosted Intel NMI return run](https://github.com/HexRaysSA/rax/actions/runs/46229814867)

The expanded profile records the exit and visit count for each case. A
fresh owner resumes with the event already queued. A second fresh owner
executes one HLT at a separate address before importing that same
frontier. The final case restores the halted state before requesting the
first injection, which tests event admission after private state
publication.

Hosted Intel run `46231413522` at
`f9c00e8e63899736b8bf340daa6c450fbf91dc6e` confirmed both live returns
and reported VM-entry failure `0x80000021` in each restored case. RIP
remained `0x1000c`, and no restored case reached the NMI handler.
The execution archive SHA-256 is
`d2609f322a325398a32b8249085626c06b41d858f8a0bbdc778ef2a8987fbfff`.
[Hosted Intel restore variants](https://github.com/HexRaysSA/rax/actions/runs/46231413522)

The next probe also republishes a queued checkpoint on the original
owner and exercises the explicit VMCS HLT-to-active transition on both
live and restored owners. It applies that transition before injection
when the snapshot has an empty slot and after restore when the snapshot
already owns the NMI.

Hosted Intel run `46232409713` at
`ebdd3152eec8e9ff0ca7ffeb490498bd3faab4de` delivered both NMIs in all
three live-owner cases, including restore of the original owner's queued
checkpoint. All five reconstructed-owner cases failed VM entry with
`0x80000021` at `0x1000c` before either NMI reached its handler. Setting
guest activity to active left this result unchanged. Verification matched
the signed executable and all engine and consumer sources to the run's
archived inputs. The execution archive SHA-256 is
`53c892234f86a2c6932f5193cbc4c95745c49adcd149bc215bb65059f77dda9a`.
[Hosted Intel owner and activity comparison](https://github.com/HexRaysSA/rax/actions/runs/46232409713)

Two additional cases vary what the reconstructed owner executes. One
repeats the original port input, #DB delivery, IRETQ, and HLT before
importing the queued event. The other imports a checkpoint with an
empty slot, enters the guest and requires another HLT before requesting
the NMI. The latter records whether failure occurs during the empty
entry or with the NMI queued. The cause of the fresh-owner failure is
unknown.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| A handler visit can return and release the guest's NMI blocking. | Require IRETQ to preserve RSP and RFLAGS and reach the next HLT, then require a second NMI to be accepted and delivered once. | High |
| The pre-entry event slot survives stopped restore. | Save after injection and before re-entry. Reconstruct the CPU and require both visits and both sequential continuation PCs. | High |
| Native entry before restore could affect delivery on the new owner. | Compare fresh and primed owners importing the same queued state, then compare restoring a halt before injection. | High |
| VMCS activity state could account for the native entry failure. | Change activity to active without executing a guest instruction, then compare visits and continuation PCs. Repeat on the live owner. | High |
| Reapplying the saved state could change how the SDK handles VM entry. | Restore the queued record on its original CPU owner and compare with the fresh-owner case. | High |
| Completing the same guest exception before import could affect delivery. | Repeat the original guest prefix on the replacement owner before importing the queued NMI. Require the prefix to reach the same HLT with the same RSP and RFLAGS. | High |
| An empty entry after import could distinguish general re-entry failure from failure during event delivery. | Resume the restored guest with an empty slot and require a HLT with zero NMI visits. Record the outcome when then attempting delivery on that owner. | High |

### SDK interrupted external interrupt control

The `irq_vectoring` workflow input runs the signed SDK-only control in
isolation. After the guest's first port exit, the control unmaps the
page containing its IDT gate for vector `0x40` and injects the interrupt.
It checks the EPT violation, the accessed byte range, and the saved RIP,
RSP and visit count. After remapping the gate, it clears the undefined
bit 12 of IDT-vectoring information before publishing the external
interrupt to the VM-entry field. The resumed guest must enter the handler
once, execute IRET, and reach its original HLT with the original RSP
and RFLAGS. The control archives the signed executable and raw output.
[Intel SDM, Vol. 3C, sections 28.6.1.2 and 29.2.4](../../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Assumption | Falsification probe |
| --- | --- |
| The interrupt gate read produces a recoverable EPT exit during event delivery. | Require a valid type-0 vectoring record for vector `0x40`, a read of the gate, the original guest RIP and RSP, and zero handler visits before replay. |
| The selected external interrupt can be restaged after the mapping is restored. | Require one handler visit and the original guest continuation after IRET. |

Hosted run `45088917371` at `9f583c7460b8f039ecb28c81c19264bc32bf47c7`
observed exit reason `48`, qualification `0x581`, GPA `0xc400`, and
vectoring information `0x80000040`. The stopped guest had RIP `0x10002`,
RSP `0x1ff000`, and zero handler visits. Reoffering the external
interrupt after mapping the gate reached the handler port once and
returned through IRET to the original HLT. Artifact `14780238652` matched
its published SHA-256. Verification matched all three compiler inputs to
Git and checked the archived x86-64 executable signature and hypervisor
entitlement. The host reported an untranslated Intel process in a VM.
[Hosted SDK control](https://github.com/HexRaysSA/rax/actions/runs/45088917371/job/137413778124)

### RAX continuation after an EPT violation during event delivery

For a plain EPT violation with valid IDT-vectoring information, the stopped
owner retains the event in the VM-entry fields. It copies the event type and
vector, clears undefined bit 12, and carries the error code or instruction
length when the corresponding event type uses it. It clears NMI blocking for
a retained NMI so the next delivery attempt can establish blocking again.
It publishes the entry information last, with readback verification for every
written field. The existing native CPU record already carries these fields,
so capture and restore use the same event ownership as an accepted interrupt.

The public run call returns the affected guest-physical address and leaves
the vCPU stopped. A subsequent entry rechecks the current memory layout
before attempting delivery. An unresolved mapping faults again with the
same event. A successful entry consumes the existing slot. Controller code
cannot replace a retained event with a newly pending interrupt. No scalar
MMIO exit or guest instruction retirement is produced by retaining it.
The transfer uses O(1) work and storage per interrupted delivery.

| ID | Assumption and dependent result | Stress test and falsification probe |
| --- | --- | --- |
| V1 | EPT data access with valid vectoring fields terminates the current run call at the delivery boundary. The Intel SDM defines those fields in sections 29.2.4 and 29.2.5. | Deliver an external IRQ to a gate covered by a PCI BAR. Require preserved RIP and RSP, zero handler visits, a repeatable error while the BAR covers the gate, and a single visit after disabling decode. |
| V2 | The stopped owner can retain the event using its existing VM-entry state. Section 28.2.1.3 defines the valid fields. | Restore onto a fresh CPU owner and require the original IRQ to occupy the slot. In the SDK model, vary hardware exception, NMI, and software event types and require only their defined payload or blocking changes. |
| V3 | Publication failure cannot be treated as a recoverable stop. | Fail the SDK during an event-field write and require no further entry. Treat reserved event encodings, instruction lengths above 15 bytes, execute accesses, and asynchronous accesses as invalid for this continuation. Admit a zero-length software event only when IA32_VMX_MISC bit 30 permits it. |

The model regression failed on the predecessor with `InterruptedDelivery`
and a prohibited guest entry. The native `irq-vectoring` workflow profile
tests production entry on live and freshly restored CPU owners. Both cases
use the ordinary dynamic PCI layout path to expose the IDT page before retry.
SDK NMI-blocking handling also has independent precedent in the pinned
[Linux VMX implementation](https://raw.githubusercontent.com/torvalds/linux/v6.19/arch/x86/kvm/vmx/vmx.c).

All 312 unfiltered x86-64 tests passed under Rosetta across the SDK-owner,
exit dispatch, event injection, memory layout, MMIO, and workflow-policy
targets. The focused log SHA-256 is
`30fd2516d9532961b0ac2efeee2692c2776bc91e0d338ef766a2ee7edb075337`.
All nine macOS Arm64 VMX deadline and exit-classification unit tests
passed. The broader Arm64 library invocation ended with SIGKILL after
recording a Darwin code-signing test failure. The x86-64 workspace
all-target check and all 22 prepared-consumer Python tests passed.
The cross-built x86-64 guest verified with the hypervisor entitlement.

Hosted Intel run `45278608531` executed the production `irq-vectoring`
profile at `bb638ac700049e9d43ebccb28a39ad2116e97988` on macOS 15.7.9
(24G830). The platform probe reported an untranslated GenuineIntel process
on a virtualized host. The signed guest ran both cases successfully.
[Hosted RAX IRQ-vectoring run](https://github.com/HexRaysSA/rax/actions/runs/45278608531/job/138056836311)

| CPU owner | EPT GPA | Stopped RIP | Resumed RIP | Stopped and resumed RSP | IRQ handler visits |
| --- | --- | --- | --- | --- | --- |
| Original | `0xc400` | `0x10002` | `0x1000d` | `0x1ff000` | 1 |
| Fresh owner restored from a native CPU record | `0xc400` | `0x10002` | `0x1000d` | `0x1ff000` | 1 |

Independent archive verification matched all 4,918 engine inputs and 22
probe inputs to Git, validated the two observation records, and confirmed
the x86-64 executable's strict signature and hypervisor entitlement.
The executable SHA-256 was
`b66111735a94a1a7213039cd5934221421e54e5720157afde483bd34c3ce3d25`.

- Build archive `14869621741` matched SHA-256
  `b0f8709a6e62709fa71aa86eff55ef2dadd2683f71d47f68b9e1e10227d80bdb`.
  [Signed build archive](https://github.com/HexRaysSA/rax/actions/runs/45278608531/artifacts/14869621741)
- Execution archive `14868979998` matched SHA-256
  `1eb58dbc48be8123164c9b93d3f9489a26ec9feef4bec6519b7a7a94367a3777`.
  [Native execution archive](https://github.com/HexRaysSA/rax/actions/runs/45278608531/artifacts/14868979998)

The `master` repeat at `997f31499cced003ed9da8f6dbcc2b2a037d02bf`
passed both cases on hosted macOS 15.7.9 (24G830). Both observation
rows matched the GPA, RIP, RSP, and handler visit count above. The
host reported an untranslated GenuineIntel process and a virtualized
host. Independent verification matched all 4,921 engine inputs and
22 probe inputs to Git, checked the x86-64 executable signature and
hypervisor entitlement, and bound the execution to executable SHA-256
`2139bf100053ad58d6196b90d3d4971eaba2c3b5a80afd8732ac730a93797930`.
[Hosted repeat](https://github.com/HexRaysSA/rax/actions/runs/45322378300/job/138203743652)

- Build archive `14888940843` matched SHA-256
  `6003cba5f646d5ba8434d8f99ee7068688e096b2f12b48cd71ecbdc6a9e29158`.
  [Signed build archive](https://github.com/HexRaysSA/rax/actions/runs/45322378300/artifacts/14888940843)
- Execution archive `14888861572` matched SHA-256
  `b6cbdcd730b82a507ff73e0fdcb54e70d69d3fb3850c856c29785513b1ffc795`.
  [Native execution archive](https://github.com/HexRaysSA/rax/actions/runs/45322378300/artifacts/14888861572)

The `master` repeat at `46a3d6aa10951164ea53431ed21b755c8b3c7537`
passed both cases with the same observations on hosted macOS 15.7.9
(24G830). The runner reported an untranslated GenuineIntel process on a
virtualized host. Local verification matched 4,923 engine inputs and
22 probe inputs to Git, checked the signed x86-64 guest and its hypervisor
entitlement, and matched the executable SHA-256
`1ddd4569246095c982c397d686b79801771c60dbcf30e0cfbc63ca0d138f761e`
across the build and execution archives.
[Hosted Intel run #105](https://github.com/HexRaysSA/rax/actions/runs/45339652091/job/138259980738)

- Build archive `14894599586` matched SHA-256
  `8f20e4df712dec939bfd6c4c75421932357ba557110bd9bb6211dd0a29deb7a6`.
  [Signed build archive](https://github.com/HexRaysSA/rax/actions/runs/45339652091/artifacts/14894599586)
- Execution archive `14894979204` matched SHA-256
  `e92db3a075fa33f3346a2a413616ade8a17416275378f4777393c803d4428d6d`.
  [Native execution archive](https://github.com/HexRaysSA/rax/actions/runs/45339652091/artifacts/14894979204)

Run `45350630932` repeated the two IRQ-vectoring cases on `master` at
`6f5b57634255b323af0527ee1aa80cb031c6a353`. The original and restored
owners each stopped at GPA `0xc400` and took the handler once after the
mapping changed. Both observations matched the RIP and RSP values above.
The runner reported an untranslated GenuineIntel process on a virtualized
host. Local verification matched 4,924 engine files and 22 probe files to
that Git revision, verified the executable signature and hypervisor
entitlement, and bound both archives to executable SHA-256
`32d159130522da26e1d51ab6e6f687deb3148b3fb078aab69930e0de4c4f1eab`.
[Hosted Intel run #106](https://github.com/HexRaysSA/rax/actions/runs/45350630932/job/138295876018)

- Build archive `14900064674` matched SHA-256
  `90a861047add841d72c633826e3852c9b9321d4d3ea55ee33f2c3f4a5cd5b2d2`.
  [Signed build archive](https://github.com/HexRaysSA/rax/actions/runs/45350630932/artifacts/14900064674)
- Execution archive `14900244252` matched SHA-256
  `4b67e827a577145c1dde23f612ba79084f52ab7001b8377dbd19e1a0675ae7de`.
  [Native execution archive](https://github.com/HexRaysSA/rax/actions/runs/45350630932/artifacts/14900244252)

Other interrupt-delivery exits, including intercepted nested exceptions and
task gates, require separate handling. A gate or stack that remains assigned
to a device cannot complete through this RAM mapping path. General event
reinjection, native NMI qualification, and bare-metal Intel remain open.

### Checkpoint admission of queued exception payloads

Capture, decode, and restore admission check the saved event type, vector, and
guest `CR0.PE` before accepting an error-code payload. The Intel hardware
exceptions that deliver an error code outside real-address mode are `#DF`,
`#TS`, `#NP`, `#SS`, `#GP`, `#PF`, `#AC`, and `#CP`. Real-address exceptions
clear the deliver-error-code bit. `INT n` uses its saved instruction length
even if `n` is an exception vector. The inactive entry slot preserves both
unused payload fields. Validation applies to existing CPU record versions.
[Intel SDM Vol. 3A Table 7-1 and Vol. 3C sections 28.2.1.3 and 29.2.4](../../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Assumption | Dependent result | Stress test and falsification probe |
| --- | --- | --- |
| RAX saves an architectural event from its own fault injection, its interrupt controller, or Intel IDT vectoring. | Its error-code flag follows the event type, vector, and `CR0.PE`. | Toggle that flag for each represented hardware exception and for `INT 13` and `INT 14` with `CR0.PE` clear and set. A wrong flag must fail capture, decoding of independently serialized bytes, and same-profile restore admission. |
| Event payload fields are meaningful only when selected by the active event. | An unused field survives checkpoint decode and re-encode. | Put out-of-range values in both unused fields and require byte-for-byte round trips for a pending external IRQ and an inactive slot. |

The portable regression found 36 invalid admissions across the 80 cases
before this change. All 21 Intel context unit tests and 76 tests across five
portable integration targets passed with the new check. Under Rosetta, all
102 Intel SDK model tests passed, including restore of a real-address
`#GP` without an error code and a protected-mode `#GP` with one. The two
sections below add the native witness: checkpoints captured during delivery of
`#GP(0x30)` resumed on a fresh owner in the `long-mode-events` and
`long-mode-event-stack` profiles.

### Long-mode hardware and software event replay

The `long-mode-events` profile uses the same 64-bit interrupt gate at GPA
`0xc0d0` for a hardware `#GP` and for `INT 13` (decimal). A segment
load with selector `0x30` exceeds the GDT limit of `0x2f` and generates
`#GP(0x30)`. Both events run with the original CPU owner and with a fresh
owner restored from a checkpoint captured while delivery was stopped.
[Intel SDM Vol. 2B MOV and Vol. 3A section 7.14](../../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Event | Handler entry frame | Saved RIP relative to event instruction | Error-code observation |
| --- | ---: | ---: | --- |
| Hardware `#GP` | 48 B | 0 B | `0x30` |
| Software `INT 13` | 40 B | 2 B | Error observation register retains its seed |

| Assumption | Dependent result | Stress test and falsification probe |
| --- | --- | --- |
| The covered gate causes an EPT data-access stop before either frame is built. | Both events can reach the same stopped owner boundary. | Require the GPA to fall within the 16 B gate, with RIP and RSP at their original values and zero handler visits. A second entry at the same layout must stop at the same GPA. |
| VM-entry replay uses the saved vectoring fields. | Exposing the gate resumes delivery on either CPU owner. | Replace both bytes of the source instruction with HLT before exposing the gate. A missed replay halts before the guest reaches the handler or continuation. Require one handler visit, the applicable frame, and the original RSP after IRETQ. |

The QEMU TCG reference independently builds the two unobstructed frames
and reproduces their byte counts, saved RIP, and selector error. The x86-64
HVF consumer cross-built and passed signature and entitlement verification.

Hosted run [45814028830](https://github.com/HexRaysSA/rax/actions/runs/45814028830/job/139888985168)
executed all four cases on an untranslated Intel process in a macOS VM
at source revision `6b5d731ea505f3a3619e64d16d06eec4cf16866d`. The
verifier bound the signed consumer and both archives to that revision and
compared the four ordered observations with the QEMU reference.
All four stopped at GPA `0xc0d0`, entered the handler once and resumed
with the original RSP. The archived executable has SHA-256
`25ece56d60009a015a6df7caf89f240588c0da0541ccf63b0c65a38c7045d77a`.
Other delivery boundaries and bare-metal Intel macOS remain open.

The signed consumer is in artifact `15133721345` of that run and the raw
observations are in artifact `15133301936`. GitHub keeps both until
2027-02-24.

### Exception error-code admission and delivery-stack replay

The stopped Intel owner and its checkpoint reader check the same
architectural error-code rule for hardware exceptions. The owner checks
the IDT-vectoring error-code flag before it writes either the payload or
the valid entry information. An inconsistent exit prohibits further
entry. The entry slot remains inactive after the rejected transfer.
[Intel SDM Vol. 3A Table 7-1 and Vol. 3C sections 28.2.1.3 and 29.2.4](../../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

The `long-mode-event-stack` profile covers the page below GPA `0x1ff000`
with a PCI BAR. The guest starts with RSP at `0x1ff000` or `0x1ff010`,
so the delivery frame falls wholly within the covered page or crosses
its upper boundary. Each arrangement runs hardware `#GP` and software
`INT 13` with both the original and a freshly restored CPU owner.

| Assumption | Falsification probe |
| --- | --- |
| A retained event must also be readable by the checkpoint decoder. | Invert the error-code flag for each hardware exception vector in real-address and protected modes. The SDK model must reject all 64 records before writing the entry event or error-code fields. The predecessor retained 32. |
| A write to the frame is the event-delivery access that stopped execution. | Require an EPT GPA in the part of the expected frame covered by the BAR, an unchanged stopped RIP and RSP, zero handler visits, and a repeated stop at the same GPA. |
| One retained event supplies the resumed frame even when the write crosses a page. | After exposing RAM and replacing the source instruction with HLT, require one handler visit, the 48 B hardware or 40 B software frame, the expected saved RIP and selectors, and the original RSP after IRETQ. |

QEMU 11.1.2 independently verified the four unobstructed event and stack
combinations. It produced the expected frame sizes, error-code behavior,
saved CS, SS, RSP and RIP, and one handler visit for each combination.

The signed x86-64 consumer from commit `85baca705773` passed all
eight cases on a hosted Intel macOS runner with nested virtualization
and Hypervisor.framework enabled. Four ran with the original owner and
four after fresh checkpoint restore. All eight matched the expected
stack placement, retry and handler behavior. Both artifact digests and
the engine source manifest were checked against the run. Bare-metal
Intel execution remains open.
[GitHub Actions run 46206308650](https://github.com/HexRaysSA/rax/actions/runs/46206308650)
