[← Documentation home](../../README.md)

# Managed native CPU ownership and checkpoint boundaries

## Public VMM checkpoint records

The whole-VMM checkpoint producer has been available since `799f0f2a8b` on
Linux x86-64 KVM. It records the ordered CPU banks, the shared VM bank,
captured platform resources and physical RAM in one bundle. It settles
supported native I/O through the real VMM buses before capture and carries
represented deferred exits and terminal I/O in the CPU records. The restore
transaction admits the full graph before setters. In-place restore backs up
native banks and RAM, and a fresh restore can discard an unpublished VM.

Production capture uses `Vmm::take_snapshot_bundle`. The older ignored
`native_checkpoint_declares_and_captures_its_private_producer` test exercises
the isolated vCPU API and omits the VM-owned resources. The internal results
below retain the behavior of the revisions they tested.

The physical Intel Linux `kvm_minimal` integration target passed the
source-free VMM file test for one, two and four CPUs. It checked the exact
native LAPIC CPUID view and retained firmware RAM, and ran the guest UART
and power-off paths on a new VM after removing the source kernel. It also verified
that missing CPU or shared VM records leave the target RAM unchanged.
The full library and eight integration results are recorded in
[HVF memory layout validation](hvf-memory-layout.md#pci-bar-boundaries-and-dispatch-priority).

The 15 opt-in checkpoint I/O tests that existed at `d5d3a441e` passed on a
physical Intel Xeon E5-1650 v3 with Linux 6.8.0-138-generic and `/dev/kvm`.
The runtime cases exercised parallel UART continuation, in-flight MMIO
read-modify-write, power-off quiescence, late CPU-setter rollback, deadline
activation, timer wake from the all-halted state, and RTC and i8042 delivery.
The KVM implementation and fixtures matched the tested source. The selected
native run log SHA-256 is
`0867a9dd9266eed1ae21366c52bfdd2fdbf5b56d0df8901afdf3703aeea1bb50`.
These tests are now in `rax-vm` under `runtime::checkpoint::io::tests`. The
namespace has gained tests since then, which that run does not cover.

Capture refuses a CPU whose TSC deadline has been reached but not yet
delivered, whose LAPIC timer still holds a one-shot or periodic count, or whose
LAPIC is disabled. A later attempt can succeed once KVM has delivered the timer
interrupt, which clears the deadline, or once the guest has cleared the count or
enabled the LAPIC again. Other gaps are broader kernel profiles and full
cross-platform qualification. Standalone vCPU export retains its existing
projection contract.

Managed KVM CPU descriptors, run mappings and registered RAM now share one VM
owner. The owner retains weak CPU membership; a checkpoint boundary upgrades
and pins the complete configured set. Native entry and state access take a read
lease, while checkpoint publication takes the VM writer lease. A destroyed CPU,
an unmanaged SDK CPU, or raw SDK VM access prevents a managed checkpoint.

The lock order is reader admission, VM exclusion, profile/membership, then
native CPU core. Writer intent blocks new readers with a condition variable;
the exclusive boundary drops before reader admission reopens. Device
service runs outside both the CPU guard and the entry lease. Raw SDK descriptor
access is unsafe and retains the guards for its borrow; its contract forbids
escaping native run-buffer pointers or bypassing pending-completion invariants.
Poisoned native ownership disables subsequent managed entry and state changes.

The private deadline worker uses the Linux UAPI value of `SIGEV_THREAD_ID`
because the Rust `libc` musl bindings omit the constant. Both libc profiles
still use their own `sigevent` layout and `timer_create` interface. An x86-64
Linux guest under QEMU exercised the musl path with `libc` 0.2.189. The worker
received `SI_TIMER` and the caller timed out with `EAGAIN`.
[Linux v6.8 UAPI](https://github.com/torvalds/linux/blob/v6.8/include/uapi/asm-generic/siginfo.h)

Checkpoint capture settles represented PIO/MMIO through the originating CPU's
actual device buses before taking writer/device/RAM locks. Native completion
uses the owned worker's entry-only signal mask and immediate-exit control. A
follow-up native exit is retained. Device failure latches a state error; a
power-off reply publishes VM shutdown before waiting for other native entries
to yield. Public native entry uses bounded 10 ms slices without exposing those
internal scheduling exits as guest events. An additional native counter-loop
regression reproduced a checkpoint writer blocked across the earlier retry
loop, and a second native control reproduced a writer blocked by a requested
5 s host slice. The wrapper now releases exclusion between slices, and native
entry uses a maximum 10 ms host quantum after validating the original request.
Native controls showed that per-slice lease release alone still permits a
writer timeout; the explicit admission gate avoids dependence on RwLock
fairness. The corrected native regression passed eight scenarios, and the complete
11-test host-slice target passed with no failures, ignored or filtered tests.
Later frozen-root qualification is recorded below. Diagnostic PC observation remains
available after an I/O failure, while state import and further entry reject.

Checkpoint construction now initializes the managed PC platform before native
CPU creation. It retains the source-free restore contract: the original kernel
and media files need not exist, and captured firmware bytes are not replaced
by a fresh boot publication. The separate uninitialized `new_resume` staging
constructor retains its existing contract. Native controls exercise 1, 2 and
4 CPU topologies and the restored UART path; CPU creation alone is not evidence
that application processors execute. The complete `kvm_smp` target separately
exercises native startup and multi-CPU execution.

Internal, versioned native banks represent configured/runtime CPUID, register,
system/debug/event/MP state, XCRs, XSAVE, MSRs, admitted nested state, LAPIC
banks, common TSC/clock state, PIC/IOAPIC banks and the owned 24-GSI source
levels. Admission checks every CPU and its actual target owner before native
setters. The SDK `serde` feature and pinned `zerocopy` derives provide checked
representations rather than copying arbitrary native padding as a wire format.
The VMM bundle producer uses these banks under the whole-VM boundary.

## Precise native exception events

Managed VM topology setup enables `KVM_CAP_EXCEPTION_PAYLOAD` and
`KVM_CAP_X86_TRIPLE_FAULT_EVENT` where available. CPU bank version 4 requires
both resulting validity flags. It retains pending and injected exceptions
separately and keeps event reads from delivering pending CR2 or DR6 payloads.
The public `get_state` projection reads registers without accessing the event
or multiprocessing banks.

See sections 4.31, 4.32 and 7.17 of the
[Linux v6.8 KVM API](kvm-public-state/references/kvm-api-v6.8.rst).
In the physical Intel KVM control, the same guest #GP(0) was restored after
source destruction in 70 legacy CPU cases and 70 precise CPU cases. The
legacy destination reported an injected event in every case. The precise
destination reported a pending event in every case. Both ran the simple
guest's handler. The RAX owner tests restore pending and injected #GP through
fresh 1-, 2- and 4-CPU graphs and require exactly one handler invocation per
CPU. A stopped #PF control preserves both the pending payload and the previous
CR2 across capture and a public register overlay. The active L2 tests below
cover one intercepted #GP. The public VMM checkpoint producer, added in
`799f0f2a8b`, records these event banks.

## Pending triple-fault shutdown

KVM represents the request independently of the ordinary exception slot.
Internal CPU bank versions 2 and 3 did not record it. An idle exception
slot does not establish that no shutdown is pending, so restore rejects those
versions before loading any native banks. New capture requires both precise
event capabilities.

An Intel KVM control queues a double fault while a rejected RDMSR still owes
completion. Completing only the RDMSR queues the triple fault. Both sets of
70 source CPU cases shut down on their next entry. With the legacy event
interface, all 70 fresh destinations ran the guest handler and reached HLT.
With precise shutdown capture, all 70 shut down before executing the handler
or the instruction after the RDMSR. The managed-owner regression exercises the
kernel-generated request on fresh 1-, 2- and 4-CPU graphs after source
destruction. A separate active L2 control observes the resulting triple-fault
exit to L1. These controls predate the
[public VMM checkpoint records](#public-vmm-checkpoint-records) and do not
exercise a VM checkpoint file.

## Active nested VMX and SMM restore

Restore installs vCPU events and the multiprocessing state before the nested
state. The event setter changes the CPU's SMM mode and can discard nested
state. The VMX setter checks the target's current SMM mode before accepting
its saved VMXON and guest-mode flags.
[Linux v6.8 VMX restore](https://github.com/torvalds/linux/blob/v6.8/arch/x86/kvm/vmx/nested.c#L6184-L6211)
[Linux v6.8 KVM selftest load order](https://github.com/torvalds/linux/blob/v6.8/tools/testing/selftests/kvm/lib/x86_64/processor.c#L949-L964)

On physical Intel KVM, the Linux v6.8 SMM selftest passed with events before
nested state. Moving only the nested-state setter ahead of events made the
kernel reject the SMM image with `EINVAL`.
[Linux v6.8 SMM selftest](https://github.com/torvalds/linux/blob/v6.8/tools/testing/selftests/kvm/x86_64/smm_test.c#L173-L193)

The managed-owner fixture runs L2 and settles its port output through RAX
before capture. It serializes native banks, compares with uninterrupted
execution, releases the source VM, vCPUs and registered RAM backing, then
restores into newly registered memory. It checks L1's VMCALL exit, #GP vector
and error code, triple-fault exit, and VMCALL after returning from SMM. Each
case uses one, two and four vCPUs. Physical Intel KVM passed all 12 cases
(28 restored vCPUs). Events-first restore cleared the original `EINVAL`
while preserving the other three continuation paths.

The fixture supplies the SMM address space and directly starts each vCPU.
Public SMRAM ownership, AMD SVM, platform startup and a complete public
checkpoint remain outside this qualification. The retained public-producer
backlog test failed at the same declaration check before and after the fix.
The other 100 KVM library tests passed. The full native `kvm_minimal`,
`kvm_smp` and `kvm_host_slices` targets passed 15, 31 and 15 tests.
Linux workspace all-target Clippy passed.

Restore admission also checks VMX against the incoming SMM event bank before
any CPU or shared-controller setters. It rejects a missing SMM-validity bit,
an active L2 in SMM, and a suspended VMX state outside SMM. On physical Intel
KVM, corrupting the last CPU of each 1-, 2-, and 4-vCPU graph rejected both
types of mode conflict and the missing-validity cases. Every target CPU kept
its initial RIP. The previous restore returned `EINVAL` after changing the
target RIP from `0x1000` to `0x1104` in the one-vCPU control. All 12 valid
source-destruction continuations and all 100 implemented KVM library tests
passed with the new admission check.
[Linux v6.8 vCPU event format and setter](https://github.com/torvalds/linux/blob/v6.8/arch/x86/kvm/x86.c#L5046-L5155)

The same restore admission rejects invalid common nested-state flags and
checks the saved VMX pages before any setter runs. Active and suspended L2
states require a loaded VMCS12 payload. Ordinary VMXON and VMCS12 pointers
must be distinct and 4 KiB aligned. Header-only VMXON, where no VMCS12 is
loaded, remains a separate valid state. CPU capabilities, full VMCS contents
and shadow VMCS compatibility still depend on the admitted native profile.
The admission checks take constant time and auxiliary space per CPU. On
physical Intel KVM, 36 malformed records corrupted only the last vCPU in
each 1-, 2-, or 4-vCPU graph. Every target kept its initial RIP on rejection.
All 12 valid source-destruction continuations and all 100 implemented KVM
library tests passed.
[Linux v6.8 common nested-state setter](https://github.com/torvalds/linux/blob/v6.8/arch/x86/kvm/x86.c#L5786-L5814)
[Linux v6.8 VMX nested-state setter](https://github.com/torvalds/linux/blob/v6.8/arch/x86/kvm/vmx/nested.c#L6147-L6266)

### Suspended VMXON before VMCS load

On the tested Intel Linux `6.8.0-138-generic` host, `KVM_SET_NESTED_STATE`
accepted a 128-byte suspended VMXON record and readback showed its SMM VMXON
flag cleared. The v6.8 setter returns early for VMXON without a loaded VMCS,
before installing the SMM flags. An uninterrupted control and a raw restored
control both executed `RSM` followed by `VMXOFF`, so that suffix alone cannot
verify the saved state.
[Linux v6.8 nested setter](https://github.com/torvalds/linux/blob/v6.8/arch/x86/kvm/vmx/nested.c#L6213-L6257)
[Linux v6.8 SMI and RSM callbacks](https://github.com/torvalds/linux/blob/v6.8/arch/x86/kvm/vmx/vmx.c#L8132-L8171)

RAX preflights this record on a disposable VM with the saved CPU's configured
CPUID and IRQ controller configuration. It compares the header returned by
KVM with the captured header. If KVM drops the suspended flag, a fresh,
exclusively managed destination can reconstruct it through an SMI. A
destination which has already run, begun a restore, or exposed its native
descriptors rejects this fallback before changing any destination banks.

The fallback reserves one 4 KiB page in the SMM address space for the CPU
save area. It sets up VMXON outside SMM and uses a private thread with a
pending signal to let KVM process the SMI and stop before guest instruction
execution. It checks the SMM entry location and the full 128-byte nested
header. The page is removed before installing the captured CPU and IRQ
banks. The normal first-entry clock gate applies the saved clock after
restore. A failure after scratch registration fences the destination, and
the VM holds the backing until KVM confirms removal or the VM closes. Each
restore uses one scratch page and processes affected CPUs sequentially.
[Linux KVM API, KVM_SET_SIGNAL_MASK](https://docs.kernel.org/6.8/virt/kvm/api.html#kvm-set-signal-mask)

An independent raw-KVM matrix on physical Intel exercised 24 cases with 1,
2 or 4 vCPUs, userspace or kernel IRQ controller ownership, and queued or
unqueued SMI states. The source was destroyed before restoring into a new
VM. The checks covered the exact nested header, the entire 2 MiB RAM image,
the peer register canaries and the final `RSM`/`VMXOFF` continuation. The
queued-SMI cases relocated SMBASE and verified exactly one additional handler
entry. On a host with the lossy setter, the public VMM restore accepts such a
record only into a new VM. An in-place restore is refused before any bank
changes.

The managed RAX regression reproduced the parent rejection and passed all
12 fresh-destination cases with the fallback. It checked full RAM, saved SMM
events, restored SMBASE, source-free continuation, and removal of the scratch
registration. The same run passed the 12 active or SMM-suspended L2 controls,
101 implemented KVM library tests and 15 `kvm_minimal` integration tests.

| Assumption | Stress test and falsification probe |
| --- | --- |
| The pending signal services the queued SMI without executing guest code. | Require current SMM state, an empty SMI queue and the original handler entry RIP and CS base immediately after EINTR. |
| The temporary slot does not persist in the resumed VM. | Register an overlapping GPA in an adjacent slot after restoration. A stale scratch registration makes KVM reject the overlap. |
| The suspended header and saved event bank are independently significant. | Compare the full header and restore a second pending SMI. An extra or missing handler entry or a changed header fails the continuation. |

## PC RAM layout

The [PC RAM layout](kvm-native-ram/README.md) supplies configured low/high RAM,
boot metadata, native registrations and collateral MMIO admission. Retained
backing padding is not advertised guest RAM, and the 3--4 GiB device window
remains unmapped in KVM. PCI route-cache and older checkpoint compatibility are
documented with that layout.

## Qualification

The combined Linux qualification uses an immutable source view, a source-bound
compiler cfg, hashed reference inputs and a retained test executable. Earlier
overlapping Cargo views reused an incorrect cached test binary; that result and
the overlapping broad qualifications were superseded. A zero-test result is
not accepted. The final qualification records distinguish each actual Cargo
target from nested child test output and from tests that self-skip.

The source identity and complete gate results will be recorded alongside the
native RAM and MOVSXD qualification before publication. The current complete
library run remains pending. The updated writer-admission candidate passes
all-target workspace Clippy/build checks and the complete 27-test native SMP
and 11-test host-slice targets, with no failures, ignored or filtered tests in
either target. Its selected root-library namespaces pass 14 owner, eight access,
16 state-bank, four CPUID, four APIC, seven completion, six VMM service, three
port-service, three MMIO-frontier and 16 debugger-memory tests. Those namespace
runs filter other root-library tests and do not replace the unfiltered gate.

All 244 C API Rust tests, 19 C/C++ consumers and seven ABI objects also pass
for the updated frozen writer-admission candidate. The consumer run links a
retained, hashed dynamic library and removes its owned build artifacts.
The [host fixture controls](native-host-test-assumptions/README.md)
explain the socket/netlink test corrections without changing host sysctls.

| ID | Assumption | Basis | Dependent result | Stress test | Falsification probe | Status |
|---|---|---|---|---|---|---|
| NO1 | Managed descriptors share one VM owner and exclusion | `MemoryOwner` registry and retained boundary cores | Native FD/RAM lifetime | Drop wrappers; use foreign or incomplete membership | A freed FD or admitted mutation under the boundary | Updated 14 owner, eight access and 16 state-bank checks passed; complete library pending |
| NO2 | Device service can re-enter native CPU/IRQ APIs after native locks drop | Callback placement in `checkpoint/io.rs` | Completion and power-off ordering | Actual PIO/MMIO, short replies, failures and executing peers | Deadlock, duplicate effects or peer entry after power-off | Updated seven completion, six VMM service and three port-service checks and complete 11-test host-slice target passed; complete library pending |
| NO3 | Restore constructs the native platform before CPUs | Managed PC initialization and captured construction controls | Source-free restore | Remove source kernel; compare CPUID, UART and firmware for 1/2/4 CPUs | Changed native profile, failed UART or rewritten firmware | Updated complete 15-test minimal target passed, including the 1/2/4-CPU source-free construction control; complete library pending |
| NQ1 | Per-slice read-lease release alone admits a pending writer | Initial correction and native control | Initial quiescence design | Native counter loop with a stopped checkpoint request | Writer timeout despite finite slices | Falsified; retained-CPU repetitions also gave two passes and three failures |
| NQ2 | Explicit writer intent blocks readers until exclusive release | Admission mutex/condition variable and boundary drop order | Updated native quiescence | Four public-run and four requested 5 s native loops; frozen RAM under the boundary | Timeout, changing RAM under the boundary or a spurious architectural exit | All eight scenarios and the complete 11-test owning target passed; broader checks pending |
| NO4 | Qualification identifies the compiled source | Source tags, compiler dependency records and retained executable hashes | Reported test evidence | Reject foreign cached artifacts and zero-test results | Missing fresh compilation, changed input hashes or zero actual cases | Fresh product/owning builds confirmed; test-only fixture repair is separately hashed; complete library checks pending |

## Managed PC PIT ownership

The KVM-backed VMM uses the shared 8254 model for ports `0x40` through `0x43`
and the speaker at `0x61`. Wide accesses consume or produce one byte per
element, with zero-filled upper input lanes. The speaker refresh bit comes
from VM time. The timer starts unprogrammed and its counters, latches, GATE
and outstanding edge travel in the existing device checkpoint. Historical
KVM files containing the untouched userspace placeholder restore an
unprogrammed timer.

The native PIC and I/O APIC receive channel 0 on GSI 0, as in KVM's default
PC routing. Configured unmasked virtual-wire watchdog inputs receive NMIs.
The serialized PIT and the interrupt controllers retain their edge state.
This path does not reproduce KVM PIT2's internal reinjection queue or mixed
LINT0 watchdog broadcasts to inputs configured for other delivery modes.
The coordinator bounds native entry by the next PIT edge, with a 100 microsecond
minimum slice to let guests make progress at short divisors. The public SDK
`create_pit2` method still creates the kernel PIT. The managed VMM clock
continues to use its existing checkpoint publication path. The VMM bundle
restore installs the private KVM state. Capture still refuses the LAPIC timer
phases listed under
[Public VMM checkpoint records](#public-vmm-checkpoint-records).

The retained Linux v6.8 [KVM API](kvm-public-state/references/kvm-api-v6.8.rst)
defines IRQ line publication and the separate kernel PIT2 API. The native
speaker-width and file-round-trip regressions are in the `kvm_smp` target.
The native owner test covers the combined GSI 0 and LINT0 NMI route with 1, 2,
and 4 vCPUs.

## LAPIC TSC-deadline activation

The native CPU MSR bank retains the guest's absolute `IA32_TSC_DEADLINE`
value. The stopped owner clears the destination's previous deadline, installs
the LAPIC timer mode and stages the saved MSR values with the other native
clock state. A stopped recapture reads those values from the staged image.
The managed first-entry gate rebases every vCPU's TSC offset before writing
the corresponding deadlines, with native entry still excluded.

Linux can accept a deadline MSR write while the LAPIC is in another timer
mode and discard the value. It evaluates a write in deadline mode against the
target vCPU's current guest TSC. Writing before a backward TSC rebase can
therefore latch a premature interrupt. See the retained Linux v6.8
[`lapic.c`](kvm-native-private-state/references/linux-lapic-v6.8.c).

The managed-owner regression exercises an armed future deadline across
source destruction, a paused recapture and guest entry on the selected vCPU.
The expired and periodic LAPIC timer cases have additional ownership
requirements.

## Public checkpoint admission of a future TSC deadline

Capture compares each armed absolute deadline to that vCPU's guest TSC at
the common native clock cut, using the vCPU's retained offset. A deadline
in the future can be staged with the clock and re-armed after rebasing the
destination. A reached deadline can still be waiting in a private KVM
expiry latch. Capture therefore rejects a nonzero MSR whose deadline has
been reached. Native entry stays excluded while sampling the CPU banks and
clock. A TSC wrap in that interval also rejects an armed deadline.

Existing records with an idle deadline retain their representation.
Admitting an armed record requires an enabled native LAPIC in deadline
mode. The runtime still rejects capture of a programmed LAPIC countdown.
The common clock sample uses O(N) storage and O(N) native samples for N
vCPUs. Deadline admission uses the sorted vCPU clock records and costs
O(log N) per armed CPU with constant extra storage.

| Assumption | Falsification probe |
| --- | --- |
| The same clock cut can be compared in each vCPU's TSC coordinates. | Give two vCPUs different offsets and use a deadline that is future on one and reached on the other. |
| Stopped recapture retains the armed state. | Restore into an independently constructed VM, wait longer than the saved timer interval, and compare the repeated stopped checkpoint. |
| A resumed deadline produces one correctly ordered guest IRQ. | Require a guest marker before the handler, verify the handler's TSC is at least the saved deadline, and require a second guest marker after IRET. |

The Linux x86-64 library test binary cross-builds with the checkpoint
regressions. The isolated public-admission replay observes rejection at
the parent revision and preserves TPR with the fix. Its reached-deadline,
wrong timer mode, and countdown controls still reject. The native VMM
regression passed on a hosted Linux x86-64 runner using `/dev/kvm` at
commit `11b352ecb`. The exact test ran once and exercised 1, 2, and 4 vCPUs.
It saved the armed deadline to disk, destroyed the source VM, restored a new
VM and verified interrupt entry at or after the guest deadline. That workflow
also passed all 15 `kvm_minimal`, 16 `kvm_host_slices` and 32 `kvm_smp` tests,
and built the release executable with the default features and fat LTO.
[Native KVM run 44736204405](https://github.com/HexRaysSA/rax/actions/runs/44736204405/job/136288240373)

Already-expired timer phases and other private kernel timer state remain open.

## Remaining full checkpoint work

High impact: raw LAPIC banks do not serialize all timer phase and pending-source
state. The [native timer controls](kvm-native-private-state/lapic-timers/README.md)
retain actual counterexamples. The experimental expired one-shot normalization
uses an intermediate encoding without an established production contract.
Expired and programmed LAPIC timer phases and native profiles that admission
rejects remain open, and so does native platform metadata for nondefault or
bare construction. The VMM bundle restore carries terminal and deferred native
state, rolls back a failed in-place restore and coordinates first entry.

The subsequent [halt, IRQ readiness and CR8 correction](kvm-native-owner/halt.md)
passes the complete 15-case host-slice and 31-case SMP targets, plus selected
17-case owner, 16-case state-bank and seven-case native completion namespaces.
Its source-free internal bank controls retain halt and CR8 across 1/2/4 CPUs.
The then-pending workspace and unfiltered library gates subsequently passed
within the frozen-source boundaries recorded below. Those internal
controls do not exercise the public checkpoint producer.

The [common first-entry clock gate](kvm-native-owner/first-entry.md) now stages
the saved native epoch until managed entry. Its four new native controls pass
in the complete 21-case selected owner namespace, including source-free 1/2/4-CPU
guest RDTSC continuations. The VMM bundle restore also binds the software
[device clock](kvm-native-owner/device-clock.md) to that epoch and restores the
original clocks when it rolls back. Of the timer state, only the LAPIC phases
that capture refuses remain open.

The later Linux frozen root passes 13330 tests with zero failures and 82 ignored;
the Apple Silicon frozen root passes 12408 with zero failures and 36 ignored.
The [host fixture qualification](native-host-test-assumptions/qualification.json)
retains both results with their source hashes. These are frozen-source results
for unchanged components, not a new whole-checkout run. They supersede the
earlier pending broad-gate notes.

Physical Intel macOS HVF execution remains unverified. The owned-bank, RAM and
construction changes do not close C-STATE, C-SMP, C-HVF or A32-FP. They provide
the native ownership and admission boundary that the VMM checkpoint producer
uses.

Primary sources retained in the repository include Linux v6.8
[`x86.c`](kvm-native-private-state/references/linux-x86-v6.8.c),
[`lapic.c`](kvm-native-private-state/references/linux-lapic-v6.8.c),
[`irqchip.c`](kvm-native-private-state/references/linux-irqchip-v6.8.c),
[`i8259.c`](kvm-native-private-state/references/linux-i8259-v6.8.c),
[`ioapic.c`](kvm-native-private-state/references/linux-ioapic-v6.8.c), and
[`irq_comm.c`](kvm-native-private-state/references/linux-irq-comm-v6.8.c).
Their adjacent provenance records preserve URLs, versions and checksums.

The archived [Rust 1.98 RwLock
contract](kvm-native-owner/references/rust-rwlock-1.98.html) explains why
checkpoint admission cannot rely on an implicit writer preference.
