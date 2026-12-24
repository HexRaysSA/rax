[← Documentation home](../../../README.md)

# Intel native host scheduling

The VMM selects an optional finite host-slice contract for native CPUs that
implement it. A host yield returns `None`; a real guest exit returns `Some`.
The coordinator advances its CPU cursor without inventing HLT, guest instruction
retirement or debugger completion. Backends without this optional contract retain
their existing dispatch; this component does not make their entry bounded.

Intel entry remains on its permanent SDK owner and holds admitted RAM backing
through the synchronous entry operation. The serial coordinator interval is
10 ms. One deadline spans all internal CPUID/MSR/control exits in that turn.
Prepared I/O and debugger completions take priority over another entry attempt.
An actual returned I/O, debug or failed-entry reason is dispatched before a
later deadline check.

The SDK expects absolute mach ticks. With `numer/denom` nanoseconds per tick:

```
ticks = ceil(interval_ns * denom / numer)
end   = now_ticks + ticks
```

The u128 intermediate covers the multiplication and addition. The result must
fit u64 and must differ from the SDK FOREVER sentinel, u64::MAX. Conversion
rounding excess is nonnegative and less than one mach tick; this bound excludes
SDK/hardware timer granularity and host scheduling overhead. For the retained
Apple Silicon timebase 125/3, 10,000,000 ns converts to 240,000 ticks exactly.
Zero/oversized intervals and invalid timebases reject before native entry.
Hardware without the SDK preemption timer returns an error and fences later
entry; the coordinator never substitutes an unbounded run in that case.
This is an SDK-entry deadline, not a hard real-time completion guarantee.

The preemption timer belongs to the SDK. Pin-control bit6 is normalized only in
copied checkpoint/control-readback values; other client control differences still
reject. Both visible and hidden SDK timer models are covered. Each SDK entry
supplies either the finite deadline or the documented FOREVER value, preventing
an earlier finite deadline from becoming a later standalone run's policy. No
host deadline enters the guest record, and no serialized layout changes. Restore
validates the fixed pin policy without writing that field, so it does not rely on
the SDK silently masking a client write of its timer bit.

The final check that can skip entry runs under admitted memory before clock and
priority preparation. Once preparation begins, the same deadline is submitted to
the SDK even if preparation exhausts the interval. A skipped host turn therefore
does not consume a restored CPU's pending clock rebase.

A plain synchronous data EPT violation during event delivery retains the event
in the VM-entry fields and stops the run call. The owner can attempt delivery
again after memory layout repair. Other interrupted-delivery reasons still
fence entry. Failed-entry reasons retain priority over undefined vectoring
data. Only the plain timer exit reason produces a host-timer yield.
[Intel event delivery interrupted by EPT](../hvf-interrupt-window/README.md#rax-continuation-after-an-ept-violation-during-event-delivery)

## Default engine

As of December 2026: a VM with several vCPUs runs each of them on its own host
thread by default, with or without `--hvf-parallel-vcpus` and with or without
GDB. Each thread runs 10 ms host slices and dispatches its own device exits.
[Scheduling and time](../../reference/command-line.md#scheduling-and-time) lists
the conditions.

The coordinator on this page runs VMs with one vCPU, and larger VMs with
`--threading-mode deterministic` or snapshot triggers. The hosted runs of
November 2026 below used this coordinator. The default engine passed the
952-case `mmio` profile on hosted Intel macOS in
[run 51192071974](https://github.com/HexRaysSA/rax/actions/runs/51192071974) at
`01bcb515b563`. That profile starts, restores and enumerates CPUs in VMs with
two and four vCPUs. Two tests of the
[checkpoint workflow](../hvf-native-context.md#hosted-checkpoint-workflow)
failed at the same commit.

## Parallel Intel HVF rounds

`--hvf-parallel-vcpus` or `hvf_parallel_vcpus = true` in the boot configuration
opts into parallel Intel HVF rounds. Set the CLI option again on checkpoint
resume. The setting is host policy. When the coordinator runs several vCPUs with
this option, it posts a bounded entry to each online owner and collects every
successful post before dispatching device exits. Each entry has a 1 ms host
slice cap. The coordinator starts at the saved cursor, rotates the first CPU
after each round, and dispatches exits in that round's CPU order. Without the
option, or while a GDB transport is attached, it enters the CPUs serially.
The round uses O(V) transient storage and performs one post and collection per
online vCPU, where V is the configured vCPU count.
The entry budget is measured in host time. Guest instruction interleaving
and interrupt timing can vary across runs.

The coordinator offers controller events before posting and passes the
remaining maskable interrupt and NMI window hints to the owning CPU. The default
engine has no such hints, so an interrupt or NMI that is blocked at entry waits
until the current slice ends, normally within 10 ms. The coordinator
completes the collected device exits before delivering queued INIT or SIPI.
An INIT generated by one exit can otherwise clear another CPU's input before
the coordinator supplies its reply. A post failure still drains every
successful submission. A host yield does not advance the retirement count.

A posted slice reserves its CPU until collection. The owner holds the VM's
shared execution lock while admitting and executing the slice. Stopped VM
capture checks the reservation count before waiting for exclusive access.
A waiting writer can delay a posted peer that still needs its shared lock
to enter the SDK. Capture checks again under exclusive access to catch
a post that acquired a shared lease after the first check. These are
constant-time checks. The reservation spans queued, running, and completed
SDK entries until the caller collects them.
Neither the reservation nor the host deadline enters the checkpoint file.

| Assumption | Falsification probe |
| --- | --- |
| The configured owners can enter the SDK independently. | Hold each modeled SDK call open until all two or four owners have reported entry. Check creator-thread identity. |
| Capture rejects a published reservation without waiting for SDK owners to return. | Hold all modeled SDK owners after entry and require the capture error within 2 s before releasing them. |
| The collector is the checkpoint publication boundary. | Release the SDK calls, then attempt VM capture, CPU state access and a duplicate post before collection. Repeat capture after the last collection. |
| A peer retains its exit through round dispatch. | Collect a BSP INIT write and a secondary input in one round. Require the input reply before the secondary observes INIT. |

The SDK overlap regression failed on the parent before posting its first CPU.
Its baseline log SHA-256 is
`551c85ba8a6e159a8a63125265dd316cc882ad0e96b49bfa53cf37c4facc7dee`.
The capture regression on `40dd035bf` timed out after 2 s while the
SDK owners were still held. The corrected regression passed 12 runs
with both two and four owners in every run. These Rosetta tests exercise
the Intel backend with modeled SDK entry. The baseline and repeated-run
log SHA-256 digests are
`ee497cac12d83d27ca15e62bce75a7c366daa80e29b5eb31545da278461a3fcd`
and `b9b7ad4c000aee49a28e76a347e87b9bd117e7e14748892f34861b039d555c88`.
All 101 tests in the unfiltered `hvf_intel_owner` target passed under
Rosetta in 367.61 s. The log SHA-256 is
`5bc2365e16f441198bfe0b5f67bf50ea9344a02cbb7a4b6f0f2edefd8a714c00`.
With per-exit INIT delivery restored in the parallel dispatcher, the input
callback observed one prior INIT. The Linux baseline log SHA-256 is
`2a5e0397da5dee287951dfa6981b983c1575d5a1b9028d59e06badbaa8e282b5`.

The unfiltered macOS x86-64 tests under Rosetta passed all 318 cases across
the CLI, checkpoint configuration, complete SDK-owner suite, and related
HVF and CI-policy targets. The log SHA-256 is
`7619bd2c3556678822c105189ff06c62e461e8ab6404e3db37f94b785708d059`.
The modeled tests supply their own SDK symbols. The separately cross-linked
native consumer passed strict signature verification with the Hypervisor
entitlement. Hosted Intel execution is a separate qualification gate.
All 55 Python qualification-tool tests passed.

The focused Linux coordinator suite passed all 11 tests with the corrected
dispatch order. Its log SHA-256 is
`cab689b14e995145b5f24b9302c0394b5b162d949d4abd3713dbfb3708932471`.
On a physical Intel Xeon with KVM, the existing hardware-only checkpoint
test passed with two and four vCPUs. It starts the APs through INIT/SIPI,
collects each CPU's UART request in native rounds until all are pending, and
restores a detached file. Each restored CPU reports its own expected input
byte and the trailing byte remains in the UART. Its log SHA-256 is
`da74caa3ddae9bdcc57df03af3349b81688605d4aa7c12c2a0940a1b1312335b`.
All 15 `kvm_minimal` tests passed with the opt-in native memory-layout cases
enabled. The log SHA-256 is
`b8b843383324c62c13e7f302b1ad9e83cca569e6292569a6e64a8a02c19132e6`.
The separate unfiltered Linux library command reached its 6,800 s time
limit in the runtime tests with no failures recorded. Its partial log
SHA-256 is `ce2c82d4a0532c84a338f7a7044730734f4248c6042fdbc34b987740fc641212`.

The macOS Arm64 library run with the final parallel candidate and the Armv8-A
FP mask passed 11,078 tests with 5 ignored, zero filters and zero failures.
It covers the common coordinator. The separate x86-64 Rosetta binaries cover
the Intel SDK owner interface. Two stopped RISC-V GSC test subprocesses in the
macOS library run completed after receiving SIGCONT. The source of the stops
is unknown. The passing log SHA-256 is
`cc9d98fb75058880c735dd16772d033543445daf976a3c282e37d3fc6274a349`.

### Hosted Intel checkpoint continuation

The signed library harness ran on a virtualized Intel macOS runner at
`238489518de0713f21e236a0766a28bacc5d2b30`. The restored VMM selected
parallel rounds. AP1 completed one pending MOVLPD read in the two-vCPU file.
AP3 completed one pending MOVHPD write in the four-vCPU file. The producer
prepared each AP directly and the consumer reattached the test device. Both
source kernels and VMs were absent when the consumers resumed. Independent
inspection of the downloaded files verified the saved UD2 and pending I/O
descriptors for both APs. [Run 45180604600](https://github.com/HexRaysSA/rax/actions/runs/45180604600)

| Artifact | SHA-256 |
| --- | --- |
| Archive | `1584aa28ba5bd7c1f1f2f92c98fcd9f4e4b5a588f1c66a59d5443ffb37ac2b41` |
| Signed harness, as recorded on the runner | `a33215647e79561b850c9ac1ab90ffbf7de447cd95573e36a9e9ab34ed3e59e3` |
| Native test log | `5900f1416913406b4b5e58e3cfe68b5a870ced8efcc540746adaf5becb8c3df3` |
| Two-vCPU AP1 file | `9eeb9701aaace4a737081e09faaa58e160c17b8647cff15d05d739be494e7dd7` |
| Four-vCPU AP3 file | `9311b7c62092a975da359db25874dcd0f4d6e3529e2b95019424811ecb93a778` |

### Hosted Intel profile interruptions

The combined MMIO and coherence run at
`238489518de0713f21e236a0766a28bacc5d2b30` preserved a signed build. Its
last visible guest marker was `first-observer-entry` for case 952, the first
single-vCPU coherence case. GitHub marked the job failed after the runner
lost contact. The cause of the runner loss is unknown. The job published
no execution archive, so it contributes no verified observation rows.
The build archive SHA-256 is
`8bb7a952ca6138e673337ba29f0eaa7a2b510ae94d897acd6b1ed4bd662c3498`.
[Run 45180605252](https://github.com/HexRaysSA/rax/actions/runs/45180605252)

The standalone 952-case MMIO rerun at
`8d3117ad584b8e95a1671fc866f98d7cea0f458c` also lost runner contact. The last
marker inspected in the live log was `legacy-mmio-debug` at case 928.
Verification was limited to the signed build archive with SHA-256
`9eaa1d3249d52fd0b5a336bf8adebdf65d12a3906e703aab746cc881f795c79b`.
The cause of the runner loss is unknown.
[Run 45186720218](https://github.com/HexRaysSA/rax/actions/runs/45186720218)

### Hosted Intel first-page MMIO coherence

The standalone coherence profile at
`8d3117ad584b8e95a1671fc866f98d7cea0f458c` passed all 16 cases on hosted Intel
macOS. Four cases had an active guest peer rewriting a shared page table.
The four observers collectively received both recorded first-page GPAs
(`0x40000080` and `0x40200080`) and all completed the device reply and halted.
The four peers recorded 279,656, 402,661, 400,495 and 356,133 iterations.
Independent verification checked the archive digest, the pinned source inputs
and the terminal CPU record and progress for every case.
[Run 45186722694](https://github.com/HexRaysSA/rax/actions/runs/45186722694)

The execution archive SHA-256 is
`09f66bfeafe685e69b123ab4a5d347490ccd54d4125b4c2bef85ef3f56390763`.
These raw-owner cases exercise first-page GPA selection. Following-page
translation and concurrent instruction-byte consistency remain open.

### Hosted Intel guest startup and detached restore

The standalone `vmm-startup` profile at
`1ee27d3c091b7bf06f0991a9f804780535b19a3b` passed all nine cases on hosted Intel
macOS. All cases requested parallel Intel HVF rounds. For each configured
topology, the guest discovered its CPUs through the firmware tables and checked
their CPUID identities. The boot CPU started each secondary with INIT/SIPI.
Each secondary handled and acknowledged two fixed IPIs before capture and
two more after a fresh VMM restored the file with the source VM and kernel absent.
[Run 45196131451](https://github.com/HexRaysSA/rax/actions/runs/45196131451)

| vCPUs | Guest CPU IDs | Boot IPI counts by CPU | Total IPI counts after restore |
| --- | --- | --- | --- |
| 1 | 0 | 0 | 0 |
| 2 | 0, 1 | 0, 2 | 0, 4 |
| 4 | 0, 1, 2, 3 | 0, 2, 2, 2 | 0, 4, 4, 4 |

The fixture checked online and halted state, the native private record for
every CPU, and equality of the public CPU projections before and after restore.
It removed the checkpoint files after successful continuation. Independent
verification checked the archived inputs, observation rows, identities and
per-CPU counts. A missing secondary, duplicate IPI or reuse of the source
kernel would fail these checks. This exercises fixed IPI delivery and a
specific halted-state continuation.

| Artifact | SHA-256 |
| --- | --- |
| Execution archive | `2bc19d7f1b157353fdf4b0b1f13ab32466cc26509e1a293ef65603ccf0df5ef4` |
| Guest stdout | `f39f849085faaa04cc67a6d13074f18bbfdc142cf4788d9d378e0740d88bc65a` |

## Qualification boundary

The coordinator baseline observed two unbounded-entry failures. The corrected
coordinator cases passed 4/4. Complete affected backend binaries passed 202
tests; complete SDK-model targets passed 45 with debug and 43 without debug.
The full root library passed 11541 with 5 ignored, and the C API
library passed 225; 19 C/C++ consumers ran successfully. Workspace
format/check/build/clippy passed. Doctest commands executed no examples and
ignored five; exact counts appear in qualification.json. Counts overlap helpers.
The production ABI tool checks the actual Mach layout, field offsets and both
signatures against x86/Arm SDK compilers; swapped Rust fields fail both.
The retained SDK-model file tests cover 1/2/4 native CPU records and rollback.
The hosted continuation above is the guest execution check for those two
pending XMM operations in the parallel VMM path.

Physical Intel execution is unavailable on the current Apple Silicon host.
Already-expired SDK return freshness and hardware timer visibility remain
unverified. The original A32-FP, C-STATE, C-SMP and C-HVF findings remain
incomplete. Native Apple SME/FPSR restoration, startup and clocks of other
backends and deterministic replay retain their previous open status.

As of December 2026: the
[`irq-window`, `irq-vectoring`, `long-mode-events` and `long-mode-event-stack` profiles](../hvf-interrupt-window/README.md)
have verified the interrupt window and the replay of events interrupted by EPT
faults on hosted Intel macOS. NMI delivery passed there only after a guest HLT,
both on the original CPU owner and on
[fresh owners restored before that HLT](../hvf-port-io-breakpoints/README.md).
A fresh owner restored from an already halted state or with an NMI queued
[failed VM entry](../hvf-interrupt-window/README.md#halted-nmi-return-and-queued-checkpoint-state).
Native multi-CPU IRQ ordering and bare-metal Intel remain unverified. The KVM and
Apple Silicon HVF backends now run bounded host slices too.

## Sources

The retained [Apple hv.h](../../specifications/apple/hypervisor-sdk-27.2/hv.h)
defines `hv_vcpu_run_until`, Mach absolute deadlines, FOREVER and unsupported
timers. The retained [Mach header](../../specifications/apple/hypervisor-sdk-27.2/mach_time.h)
defines the timebase layout and calls. The retained
[Intel SDM](../../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf),
Vol. 3C Section 26.6.1/Table 26-5, Section 27.5.1 and Appendix C define
pin-control bit 6, timer operation and exit reason 52.

Component evidence and explicit assumptions are recorded in [qualification.json](qualification.json).

Subsequent interrupt-window acknowledgement and the SDK event-slot model correction
are qualified in [Intel interrupt-window acknowledgement](../hvf-interrupt-window/README.md).
