[← Documentation home](../../../README.md)

# Native AArch64 checkpoint integration

Native VMM guest startup, scheduled multi-CPU execution and stopped checkpoint
transport are locally qualified on physical Apple Silicon. Guest CPU_ON starts
secondary CPUs; pending power transitions, shared GIC state and in-flight scalar
I/O survive actual `.rxc` files and fresh VMM restoration.

Native PSCI dispatch accepts `HVC #0` and `SMC #0`. Other immediates surface
as unsupported firmware calls before any PSCI register or power update, with
the PC retained as reported by the SDK. The SDK reports the following PC for
HVC and the instruction PC for trapped SMC. Arm DEN0028 section 2.10 assigns
nonzero HVC immediates to vendors and reserves nonzero SMC immediates.
[SMC Calling Convention](https://developer.arm.com/documentation/den0028/latest)

On Apple M4 Max with macOS 27.3 build `26C5047e` and SDK 27.2, the baseline
dispatched `HVC #1` as `SYSTEM_OFF`. The signed regression covers immediates
`1`, `0x8000` and `0xffff` against `SYSTEM_OFF`, `CPU_OFF` and `CPU_ON` through
each conduit, followed by a successful immediate-zero shutdown. It checks
the trap PC, argument registers and power request queue. A separate SDK-only
control verifies the immediate and raw exit PC for all eight conduit/immediate
pairs. The gate takes constant time and adds no SDK calls.

Full C-STATE, C-SMP and C-HVF remain incomplete. Streaming FPSR preservation,
already-entered VM reconstruction, complete clock/timer/debug/replay and writer
coordination, broader I/O/IRQ profiles and bare-metal Intel execution remain open.

## Historical qualification

[qualification.json](qualification.json) records exact source manifests, command
receipts, primary sources, assumptions and boundaries.

| Source phase | Executed result | Scope |
|---|---|---|
| v39, final source | 94 portable and 3 signed native tests passed | Power/format/snapshot/configuration; both PSCI conventions/conduits including the 32-bit affinity parameter; SDK PC wrap and owner clocks. |
| v37, before the final argument-width and PC-wrap fixes | 20 signed native checkpoint tests and 1 owner-clock test passed | Guest-driven startup, 1/2/4-CPU file continuation, coordinator execution, pending start/stop, I/O, GIC, rollback and lifecycle; streaming failure explicitly excluded. |
| v36, earlier source | 59 runtime tests passed, 21 native tests ignored | Broader software coordinator, device, storage and private-state file paths. This is not current-source execution of the whole runtime suite. |

The two final production changes narrow AFFINITY_INFO's level argument to its
specified uint32 width and use wrapping PC addition. Earlier represented inputs
have identical behavior; their new edge cases passed on the final signed binary.
Those historical checks covered production-library check, Clippy and format.
The UART ownership group below records later complete-library and workspace
results. None of these ARM results establishes native Intel execution.

## UART ownership admission, 2026-11-05

[UART qualification](uart-qualification.json) records three observed pre-fix
failures: save, load and native restore accepted a missing UART image. The
corrected source rejects each before destination publication. Fifteen portable
native ARM file tests passed. Three signed physical Apple Silicon tests passed:
pre-entry rejection preserving CPU/RAM/UART/coordinator state, actual 1/2/4-CPU
file continuation, and an active UART interrupt continuation. The negative
pre-entry test exercises SDK state, not guest instruction execution.

The complete owning library on the combined source passed 12406 tests with
zero failures and 36 ignored. C API passed 244; format, workspace Clippy,
all-target build, no-JIT library check and doctest commands succeeded. Doctests
executed zero examples and ignored five. An earlier interrupted root attempt is
retained and is not counted as a pass. These are results for the recorded source
and executable, before later Intel and concurrent Windows changes. The tested
combined bundle source also includes pending Intel-controller changes, excluded
from this UART publication. The ARM admission branch and corresponding test
changes are retained. The UART admission check itself takes constant time and
storage.

## Producer graph and admission

A native AArch64 bundle contains the complete ordered public CPU set, one
`HVF_AARCH64_CONTEXT` private record per CPU, one required shared VM record,
and physical memory covering the actual native RAM window. The private CPU
and shared VM records use distinct inner version tags, `RAXHVA06` and
`RAXHVM03`. Required outer section 16 uses `RAXVMC01` framing. Readers must
recognize each required producer version before publication.

Complete native files also require coordinator, clock and PL011 UART images.
The UART image preserves its unread receive FIFO and control registers. A
missing UART image rejects before file replacement or destination CPU, RAM,
device and coordinator publication; restore must not retain an unrelated
destination console state. This admission requirement uses the existing
execution section and does not change a wire tag or register layout. Raw CPU
and shared-context codecs remain available for intermediate record inspection.

Native public projections have no software keyed execution object. File
admission validates them against typed native records. Standalone and software
snapshot admission retains the keyed-state requirement. Missing records,
foreign producers, differing CPU profiles, public/private disagreement,
inconsistent CPU0 state, and differing RAM/GIC topology are rejected. A
projected low-memory image cannot replace actual native physical RAM.

Native CPU records are limited to 131080 bytes including their eight-byte tag.
Shared framing is limited to 67174400 bytes. The inner shared codec reserves
65536 bytes for topology and IRQ metadata. Lengths are checked before payload
allocation. GIC bytes are opaque SDK state: portable framing does not establish
SDK compatibility.

### PL011 output and GIC input agreement

An AArch64 virt checkpoint that carries both device owners requires agreement
between the saved PL011 output and SPI 33. The UART output uses the runtime
calculation over the receive FIFO and interrupt mask. The emulator compares it
with the GIC's saved physical input and preserves independent software-pending
and edge latches. HVF compares it with the last successfully published line
level, with a missing entry representing the initial low level.

The check runs during stopped capture and before public save, load, or restore
can publish the bundle. The existing record layouts also admit older coherent
files. The additional lookup uses constant auxiliary space. It takes constant
time for the emulator and logarithmic time in the size of the sorted HVF line
table. The SDK's serialized GIC state remains opaque.
[Machine IRQ map](../../../crates/platform/src/arm_virt.rs),
[SDK GIC state contract](../../specifications/apple/hypervisor-sdk-27.2/hv_gic_state.h),
[original audit section 7.2](../audit-2026-10-source/audit_root_en.md#72-state-included-in-checkpoints).

The baseline accepted nine contradictory pairs on both save and load across
one, two and four CPUs. The corrected validator rejected all 18 operations,
preserved the existing destination file on a failed save, and accepted all
matching pairs. Stopped emulator capture and signed native capture on Apple
M4 Max reproduced the defect and passed after the fix. A guest-generated
software-pending SPI survived file restore with the physical input low.

## Native counter and timer continuation

The SDK defines `CNTVCT_EL0 = mach_absolute_time() - vtimer_offset` in Mach
ticks. Copying only the offset allows the guest counter to include detached
time. `RAXHVM03` records one Mach tick sample in the offset domain of every
saved vCPU, plus the tick timebase. Restore admits a matching rate and uses
one offset adjustment, `first_entry_tick - saved_tick` modulo 2^64. Each
owner applies it before entering the guest. Later peers use that same
adjustment, and existing `CNTV_CVAL_EL0` values stay in guest ticks. A capture
before the first entry retains the waiting clock sample. `RAXHVM02` imports
with its historical host-relative behavior because it contains no sample.
Capture and rebasing cost O(1) per vCPU.
[Apple Hypervisor SDK 27.2, hv_vcpu_set_vtimer_offset](../../specifications/apple/hypervisor-sdk-27.2/hv_vcpu.h)

On Apple M4 Max, a signed SDK-only control measured the relation at zero,
positive and wrapping offsets. The two-vCPU file regression on the parent
observed the first guest count 628,114,121 ticks (26.17 s at 24 MHz) past its
allowed interval. The corrected run checked both guest reads against host
entry intervals, confirmed that the later vCPU shared the first entry's
epoch, and checked capture both before and after that entry.

A second signed two-vCPU file regression on the same host captured CPU 0 with
a future virtual timer deadline and CPU 1 inside its interrupt handler after
acknowledging PPI 27. After detaching for longer than CPU 0's remaining timer
interval, it restored both vCPUs. CPU 0 observed a count below its deadline
before taking PPI 27 at or after the deadline. CPU 1 finished the saved handler
without another vector entry and took a new PPI 27 when rearmed. A separate
SDK-only probe observed automatic PPI 27 delivery through the in-kernel GIC,
including the active bit on acknowledgement and its clearing after end of
interrupt. The file regression covers the native Group 1 virtual timer path
on Apple M4 Max with macOS 27.3.

The same file regression passed for the EL1 physical timer, with PPI 30.
It additionally brackets CPU 0's initial `CNTPCT_EL0` read using host ticks and
the vCPU's saved offset. This excludes a zero or host-absolute counter read.
An SDK-only control with the in-kernel GIC checked that `CNTPCT_EL0` and
`CNTVCT_EL0` follow the same Mach tick offset at zero and at positive and
wrapping offsets. A separate comparator control measured `CNTP_TVAL_EL0` in
that same domain and acknowledged PPI 30 only after its deadline. The SDK
control without an in-kernel GIC trapped `CNTPCT_EL0`. The clock-domain
observations apply to the in-kernel GIC profile used by RAX on the tested host.
[Arm Generic Timer](../../specifications/arm/generic-timer/arm-102379_0100_02.pdf)

## Ownership, capture and restoration

One permanent worker creates, accesses, runs and destroys each SDK vCPU. The
front end can move between caller threads. A shared exclusion boundary prevents
native entry, IRQ changes, mapping changes and topology changes throughout
checkpoint capture or restoration. Public/private CPU pairs come from one
owner operation. Shared GIC state is captured once, separately from per-CPU ICC
registers. Mapped guest backing outlives its SDK mapping.

A target register/feature inventory is discovered independently before entry.
Capture includes supported system registers, 32 Q registers, debug controls,
virtual timer mask/offset, SError, supported active SME storage, pending scalar
MMIO reads, undispatched scalar writes, consumed reply data and deferred destination-write errors. New SDK
APIs are resolved when complete checkpoint support is inspected; missing APIs
prevent complete checkpointing without importing newer symbols at backend load.
Optional ZT0 presence follows the independently recorded SME2 capability.

The SDK SIMD setter takes a C vector argument. A leaf AArch64 assembly wrapper
loads that value into V0 before tail-calling the SDK function. A Rust byte-array
aggregate does not have the equivalent calling convention.

`Vmm::new_resume_bundle` constructs a fresh native destination. Admission is
repeated under the stopped backend boundary. The transaction backs up all CPU
records, shared GIC state and physical memory, then restores CPU architecture,
RAM, shared GIC state and per-CPU ICC/TLB state. Device, clock and coordinator
publication follows successful backend restoration. On failure, the backend
restores the backups; a failed rollback disables further native entry.

The SDK specifies GIC restoration before any destination vCPU has entered.
Restoration into an already-entered native VM therefore rejects before mutation.
Reconstructing a running native VM for in-place restoration remains unfinished.
Bare CPU projections and standalone private CPU imports cannot replace the
coordinated CPU/RAM/device transaction.

An outgoing scalar MMIO store retains the faulting PC, address and complete
operand until successful dispatch is acknowledged through
`VCpu::complete_io_out`. Acknowledgement is recorded before publishing the
absolute next PC; a failed PC write retries retirement without redispatch.
Schema `RAXHVA06` explicitly imports V4/V5 records with their historical
already-advanced PC. See [the store-frontier qualification](../arm-native-store-frontier/README.md).
The historical v12 signed native test covered real file restoration, repeated
pending exits, VMM dispatch/acknowledgement and guest PSCI shutdown.

A failed native destination-register write preserves the full device reply.
After file restoration, the original error is surfaced, then the same reply is
retried without performing another device read. Short replies retain the request.

## Parallel VMM scheduling

By default, each vCPU of a VM with several vCPUs runs on its own host thread.
With `--threading-mode deterministic` or with snapshot triggers, the VMM uses
round-robin turns instead. There, `--hvf-parallel-vcpus` or
`hvf_parallel_vcpus = true` opts into parallel AArch64 HVF rounds. Supply the
option again on checkpoint resume. The VMM posts a slice to each online owner and
collects every posted reply before dispatching MMIO or applying queued PSCI
transitions. With a debugger transport attached, the VMM uses serial entry.

Each ARM owner uses the existing 10 ms requested slice and its nominal 5 ms
SDK cancellation period. Host and SDK scheduling affect elapsed time.
The coordinator visits each online vCPU once in rotating order, using
O(V) time and storage per round for V configured vCPUs. A yield changes
host scheduling without advancing the guest retirement count.

Posting reserves each owner through result collection. CPU state access and
VM checkpoint admission reject an outstanding slice, including a slice whose
owner has returned and whose caller has yet to collect it. Dropping a vCPU
drains its own reply before exclusive SDK teardown. The reservation and
slice policy remain host state outside the checkpoint format.
[SDK vCPU owner and cancellation contract](../../specifications/apple/hypervisor-sdk-27.2/hv_vcpu.h).

On a physical Apple M4 Max, guests with two and four vCPUs started their
secondaries through PSCI. Every CPU release-stored a RAM marker and
acquire-loaded every peer's marker before exiting for a PL011 write. The
signed test checked one posted cohort and the VMM's round and dispatch
methods, including each write's PC retirement and the usable peers left
after dropping a posted owner. A separate
executable linked to the production backend reproduced a lost peer exit when
checkpoint rejection waited on the exclusive lock. With the early rejection,
every posted owner reached its exit even when capture was attempted before its
peers were posted. A signed CLI test emitted one distinct UART byte per CPU
and shut down after all stores retired in both serial and parallel modes.

A separate CLI test captured parallel two- and four-vCPU guests via SIGUSR1
while CPU 0 polled PL011 and its peers waited on a RAM flag. After the source
VM exited and its kernel image was removed, the resumed guest consumed a UART
byte, released its peers, emitted a second distinct byte per CPU, and powered
off. Independent file inspection checked each saved PC and private CPU
record, the online mask, the PL011 and shared native records, and the RAM
markers for both phases. The signed parallel tests in
[terminal I/O](terminal-io.md#pending-peer-mmio-in-a-parallel-round) cover a
shutdown that coincides with a peer MMIO exit. Parallel deterministic replay
remains unqualified.

## Executed validation and limits

The frozen v8 root library test binary passed six portable native-format,
65 snapshot and 11 configuration tests. Five explicitly selected ignored native
tests passed on physical Apple Silicon after signing the actual root test binary
with `com.apple.security.hypervisor`:

- Actual 1-, 2- and 4-CPU VMMs saved and loaded real `.rxc` files, restored fresh
  native VMs, completed pending eight-byte MMIO loads and executed guest
  continuations. The files contained 32 Q registers per CPU, ESR/FAR, timer
  compare values, shared SDK GIC bytes and IRQ output levels.
- An injected SDK-boundary destination-write failure preserved consumed PL011
  data through a real file. Restoration retried that data and left the next
  input byte unread. This is injection evidence, not a naturally observed SDK
  register-write failure.
- A real SDK rejection of a deliberately invalid opaque GIC image occurred
  after CPU/RAM restoration. Rollback preserved both CPUs' private state,
  shared GIC/IRQ state and destination RAM.
- CPU destruction closed surviving front ends before more SDK entry.
- A natural short read reply reported incomplete status; a full reply completed.

Portable tests use synthetic CPU storage and opaque GIC bytes. They establish
framing, coherence, rejection and file persistence, not native execution.
The earlier v4 runtime run passed 59 tests with two native tests ignored, then
those two were executed explicitly on its signed binary. That result is not a
full runtime execution against the later restoration changes. Complete affected
library/workspace and relevant feature/platform gates remain required.

The v9 signed run passed seven native tests and failed one newly added SME
execution test. Full private-state equality before 1/2/4-CPU continuation,
failed-rollback poisoning and legacy-projection rejection passed. The new SME
test assumed WFI would stop execution. A direct SDK probe demonstrated continued
execution past WFI with SME active; the test then reached uninitialized code.
The corrected guest uses explicit PSCI SYSTEM_OFF. This test correction is not
a native SME restoration fix; its four-mode execution remains under v12 validation.

Two additional pre-fix regressions were observed: a completion error without
its consumed reply was accepted, and an undispatched native store disappeared
through a real file. The missing-reply correction passed all eight v10 portable
native-format tests; 65 snapshot and 11 configuration tests also passed.
An initial v10 configuration filter selected zero tests; only the corrected
`config::` run counts as execution. Schema 03 and store acknowledgement are
under v12 validation, including actual VMM device dispatch and guest continuation.

## Primary sources

Exact SDK headers and retrieval provenance are retained under
[the macOS 27.2 Hypervisor SDK reference](../../specifications/apple/hypervisor-sdk-27.2/provenance.json).
Relevant contracts are `hv_vcpu.h` (owner thread, SME transitions and timers),
`hv_vcpu_types.h` (handle/vector ABI), `hv_gic_state.h` (stopped capture and
shared blob contents) and `hv_gic.h` (restore before entry and ICC registers).

[Primary Linux register metadata](../../specifications/arm/native-context-feature-registers/provenance.json)
identifies `ID_AA64SMFR0_EL1.SMEver[59:56]`, with encoding 1 introducing SME2.
Apple's headers identify the 64-byte SME2 ZT0 register and its ZA-enabled access
contract. Two pre-fix decoder tests reproduced missing/unsupported ZT0 admission;
the corrected v6 tests passed.

## Assumption register

| ID | Assumption | Stress test and falsification probe | Status |
|---|---|---|---|
| N1 | Stopped owner operations coherently capture and restore native public/private state. | Compare every field before guest continuation and execute across all streaming/ZA modes. | Represented non-streaming continuation passed; streaming FPSR preservation remains open as documented below. |
| N2 | Complete native files require independently admitted CPU/backend/VM and physical RAM records. | Remove records, alter identity/profile/projection/topology, and replace native RAM with a low-only image; require rejection before publication. | Represented v8 admission tests passed. |
| N3 | A late shared SDK error can restore the prior CPU/RAM/GIC state. | Submit well-framed invalid SDK GIC bytes after changing source CPU/RAM/IRQ data; compare every target private record and RAM after rejection. | v8 actual SDK rejection and rollback passed. |
| N4 | Consumed input survives a failed native destination write. | Inject one write failure, save/load a real file, resume, and verify that the next PL011 byte remains unread. | v8 passed. |
| N5 | A complete native ARM file owns its UART state. | Remove only the UART image; require save/load and pre-entry native restore rejection before destination changes; retain FIFO/control and active-IRQ positive controls for 1/2/4 CPUs. | Three pre-fix rejection tests failed; all corrected component tests passed. |

The exact 2025-12 [ZERO (tile) instruction XML and notice](../../specifications/arm/native-context-feature-registers/sme-zero-provenance.json)
are retained unchanged from the previously pinned Arm archive. The operation
checks SME/ZA enablement and clears the selected ZA tiles. LLVM MC independently
provided the guest instruction encodings.

## Streaming FPSR counterexample

The corrected v12 SME test passed both non-streaming modes, including actual
ZERO {ZA} after real file restoration. In streaming mode, the pre-entry SDK
getter returned FPSR=1, but guest continuation and the post-entry getter exposed
`0x0800009f`. Z/P comparisons passed before this FPSR assertion failed.

Direct SDK probes reproduce the difference independently of RAX. Guest MRS and
the SDK getter agree. Writing FPSR through the SDK again does not preserve 1 on
re-entry. A guest SMSTART/MSR FPSR/MRS FPSR sequence observes 1 within one entry;
a later entry beginning at MRS, without a guest mode transition, observes
`0x0800009f`. The raw architectural FPSR encoding is not accepted as an SDK
system-register alternative. These observations do not establish a working
native entry/restoration path; complete streaming checkpoint continuation
remains unfinished. The failing test is retained.

The SDK header documents FPSR effects of streaming-mode changes. The retained
[Arm SME supplement, DDI0616 B.a](references/arm-sme-ddi0616ba.pdf),
B1.2.1 rule RMHTLZ on page 32, specifies FPSR=0x000000000800009f when the
effective value of PSTATE.SM changes. Neither contract establishes that ordinary
hypervisor re-entry should act as a guest mode transition. The diagnostic is
scoped to this physical host and SDK. The earlier reference to the local generic
SVE pseudocode did not establish this SME rule and has been corrected.

## Bounded findings

- High: guest-visible streaming FPSR preservation fails on this host, including
  direct SDK re-entry. A working entry/restoration path remains required.
- High: timer/IRQ profiles beyond the qualified Group 1 EL1 physical and virtual
  timers require execution evidence.
- High: scalar input/output and the represented active UART SPI case now have
  native file-continuation evidence. Broader I/O profiles and independently
  concurrent device writers remain unfinished requirements.
- High: streaming FPSR, entered-VM reconstruction and broader I/O profiles still
  require their full final evidence.
- High: guest-driven two/four-CPU native startup and coordinator continuation
  are qualified. Full bounded scheduling, debug and replay semantics remain open.
- High: bare-metal Intel HVF evidence remains absent. Hosted Intel qualification
  is recorded in [Native HVF scheduling](../hvf-native-scheduling/README.md).
- Medium: a null SDK GIC-state object now uses the same null-safe owner as GIC
  configuration; the injected null-return branch has not been executed.

## Historical terminal gates

The v12 format/snapshot/configuration selections passed 9/65/11 tests. The signed
physical native selection completed with eight passed, one failed, zero ignored.
Its failure is the retained streaming FPSR assertion. Both non-streaming modes
passed; the streaming ZA-enabled fourth mode was not reached after the third
mode failed. Complete workspace/all-target checking passed, including C API
compilation. The complete unfiltered archived v12 root library test binary finished with
11376 passed, zero failed and 11 ignored in 4652.04 s. This qualifies the frozen
v12 source, not the later schema 04 changes. No completed semantic-group commit has
been made, and all four audit findings remain open.

## Native register-overlay correction

The v13 signed regression observed an unserviced MMIO read disappearing after
an unrelated X5 edit through `update_state`. The native front end inherited the
default implementation, which delegates to `set_state` and cancels pending I/O.
The v14 override applies the owner-thread public register overlay directly.
Explicit successful `set_state` replacement retains its cancellation semantics.

The corrected physical native test passed unserviced-read, consumed-reply and
unacknowledged-write cases. Complete private native Context equality allows only
the intended X5 change; rejected EL2h overlays leave the whole state unchanged.
All 85 focused format/snapshot/configuration tests passed again. These are v14
results, distinct from the archived v12 full-library run.

The native-only build uses a task-local pass-through workspace wrapper to obtain
a different Cargo executable filename in the same cache. This preserved the
then-running v12 executable. The official
[Cargo environment-variable contract](references/cargo-environment-variables.html)
and its [retrieval provenance](references/cargo-provenance.json) are retained.
No global Cargo configuration or compiler flags changed.

## Active SPI qualification

The direct SDK probe acknowledged group-1 level-sensitive SPI 33 at priority
0x80, saved and restored active GIC state, and observed reassertion after EOI
while the input remained high. Deassertion followed by EOI produced spurious
IAR 1023 and RPR 255, with no active/pending bit. The v15 signed physical RAX VMM/file test passed (one selected test,
zero failures or ignores). Its [guest source](active-uart-spi.s) and independent LLVM
[encoding provenance](active-uart-spi-provenance.json) are retained. It combines
PL011 receive state, a pending FR read, active GIC priority, real `.rxc` restore,
actual VMM input dispatch and IRQ deassertion. Before and after file restoration
the complete private CPU contexts agree. Guest EOI/IAR observes SPI 33 again
while the UART level is high; consuming byte 0xab through the VMM then lowers
the line, and the next EOI/IAR observes spurious 1023 and running priority 255.
The final UART state and backend IRQ shadow both record deassertion. This masked-IAR fixture does not
establish exception-vector delivery or architectural SMP startup.

The VMM publishes the PL011 level after servicing a guest MMIO exit and
before automatic checkpoint capture. It publishes the device's level even
when native CPU completion reports an error after the device was serviced.
The earlier path waited for the next console poll. A signed physical baseline
consumed the last RX byte, advanced the guest PC, and saved SPI 33 asserted
with an empty UART. The file regression checks that read boundary and the
inverse transition when a guest write unmasks RX with input queued.

## Terminal native CPU state

The v16 signed physical baseline failed after restoring a real SYSTEM_OFF/HVC
file: the next CPU run did not retain its terminal Shutdown result. That first
assertion did not print its unexpected exit or PC, so this receipt alone does
not establish post-shutdown marker execution. Later variants were not reached.

The corrected implementation adds a private shutdown latch, includes it in
experimental CPU schema 04, restores it through the coordinated transaction,
and reports Shutdown before another SDK entry. Ordinary register overlays
retain this state; explicit `wake` and successful `set_state` replacement clear
it. At v17, terminal records rejected unfinished input/output transactions; the
later [terminal-I/O correction](terminal-io.md) preserves a peer's dormant
transaction across VM-wide shutdown and file restart. The v17
physical test passed all four variants (one selected test, zero failures or
ignores). Repeated terminal runs preserve the complete private context; register
overlays retain the latch, and both explicit restart APIs execute the marker.
The portable selection passed nine tests and failed one stale fixture that
used version 4 as its unknown tag. That literal is now invalid `?`. The v18
format/snapshot/configuration selections passed 10/65/11 tests, and workspace
formatting passed. The actual active UART/GIC VMM/file continuation also passed
again with schema 04. Only the portable fixture differs between v17 and v18 Rust
inputs; the four-case native terminal test was not redundantly re-executed. No complete-group or
full-library v17 passing claim follows from the native result. The independently assembled
[HVC/SMC streams](terminal-psci.s) and their [provenance](terminal-psci-provenance.json)
cover SYSTEM_OFF and SYSTEM_RESET. Explicit embedding restart is not a claim
that a complete architectural cold boot has been implemented.

## Register APIs, helper validation and CPU lifetime

The earlier blanket teardown policy was a RAX regression. A signed direct-SDK
pthread control executes a surviving CPU after a peer is destroyed, then
recreates CPU 0 in the same VM after its original owner exits. The public RAX
regression failed after peer destruction in v22 and passes in v23. Destruction
now releases that logical identity after the permanent owner joins; surviving
CPUs retain the VM and mapped backing. Actual failed owner teardown still
poisons subsequent operations, and incomplete CPU sets still reject complete
checkpoints. VM-destroy failure retains mapped backing rather than freeing it;
that rare failure branch was source-reviewed, not fault injected.

The MMIO helper now creates a fresh VM per independent case to isolate guest
and controller state. The maintained state/MMIO CLIs passed in v21, including
63 state-verifier mutations, and both native helpers pass on the v23 library:
12 state cases plus invalid-mode rejection, and 108 MMIO loads with 216 short
replies, 216 repeated pending exits and explicit state replacement. The tools
use Cargo's reported archives, verify signatures and remove temporary native
executables without copying library archives into evidence.

The earlier review overstated a second setup requirement. Live `create_vcpu`
permits an unconfigured topology, and `admit_memory` checks backing identity
only when a mapping exists. The unconfigured/unmapped state helper therefore
remains an intentional register-API compatibility control. Its v23 runtime
result passes. Complete checkpoint capture has stronger graph
requirements than standalone register access.

The software AArch64 shutdown overlay and native PC-only write regressions fail
in v19 and pass after correction. v23 passes 14 ordinary owning integration
tests and both explicitly selected signed native tests, covering pending input,
pending output and terminal PC updates as well as peer destruction, identity
reuse and retained-VM execution. The C API shutdown/explicit-restart regression
passes in the 224-test v21 C API suite; that suite predates the v23 native
lifetime edits. The root VMM peer-lifetime test and new startup-failure test pass in v24;
complete current root-library/platform gates remain pending. These results do not close the
streaming FPSR counterexample, entered-VM reconstruction or architectural SMP.

## Validation cleanup

Native validation through v23 is terminal. The single Cargo cache and scratch
root were deleted at 06:44 UTC after process/open-handle checks, removing
1133 files and 3043192832 allocated file bytes. Repository source/index
fingerprints and original guest processes 28735/28737 were preserved. Exactly
the original checkout and one integration worktree remain. Subsequent active
A32 validation reuses the same single cache location; remove it when idle.


## Native construction ownership, v24

The SDK handle now becomes an owned core immediately after successful
allocation, before MPIDR setup or kick-thread creation. Later constructor
errors and unwinds therefore run the permanent owner's destructor. This also
uses the existing failed-destroy VM poison path for rejected initialization.
Kick-thread creation uses the fallible
[Rust Builder API](https://doc.rust-lang.org/std/thread/struct.Builder.html#method.spawn);
[the retained standard-library references](references/rust-thread-provenance.json)
document its distinction from the panicking free `spawn` function. The SDK
owner-thread destruction contract is retained in `hv_vcpu.h`.

v24 builds the actual root library test executable and passes 86 portable
format/snapshot/configuration tests. The explicitly selected signed native
peer-lifetime and injected kick-startup failure tests pass. The latter proves
peer access, logical-ID reuse, complete capture and subsequent VM allocation
after the injected error; actual OS resource exhaustion was not reproduced.
The real-file test passes one/two/four-CPU continuation, including recycling
CPU1 before capture in the two- and four-CPU sources. All restored private
contexts compare equal before pending MMIO completion and guest continuation.
Normal production-library check and Clippy pass across the workspace, including
C API compilation. This is not a complete root-suite or C API runtime result.

The stronger v25 case recreates logical CPU2 before CPU1 in a four-CPU VM.
Only the test fixture changes from v24; production sources remain identical.
It passes the signed native file test: all four restored private contexts
compare equal and every CPU completes its pending read and executes its guest
marker. This observes logical creation order, not internal SDK handle allocation.
Across v24/v25 there are 86 portable passes, four selected signed-native test
passes and four retained actual checkpoint files. Earlier production checks are
reused because only the test fixture changed in v25. The checkpoint group
remains in progress, including streaming FPSR, entered-VM restoration, complete
clock/timer/writer coordination and actual native SMP requirements.


## Native coordinator and owner clocks, v30/v31

Native owner requests now forward the caller's timing context explicitly and
remove that binding at request completion. The signed owner test checks two
nested contexts, exact manual retirement publication and a subsequent unbound
request. This is a worker-binding test, not a native hardware retirement meter.

The actual signed root executable passes 15 selected checkpoint tests, plus
that owner test. This includes the previous restore/rollback, active PL011 SPI,
shutdown, pending I/O and owner-lifetime cases. New two/four-CPU tests execute
guest RAM writes and MMIO through actual coordinator turns, save actual `.rxc`
files, restore through `Vmm::new_resume_bundle`, preserve a nonzero cursor and
continue all online CPUs. Another test verifies SDK-GIC-handled WFI returns to
the coordinator. CPUs are prepared online explicitly: native PSCI startup is
still open. Cancellation does not claim retired instructions.

There are 86 selected portable context/snapshot/configuration passes. The
complete retirement-budget and timing binaries pass 16 and 12 tests. Workspace
library check and Clippy pass; these are not a complete current root-suite,
all-target-link, doctest or C API runtime result. Native inputs are frozen in
`coordinator-v30-source.json`; they remain unchanged by the later A32 SIMD base
admission commit, whose own complete targets are separately qualified.

The separately rerun streaming test still fails: FPSR1 becomes guest-visible
`0x0800009f` with SM enabled. Non-streaming ZA-off/on phases pass before that
failure. Streaming ZA-on is not reached; no streaming fix is claimed.

An exploratory exact-budget implementation was withdrawn after independent SDK
controls exposed GIC-handled WFI: the SDK advances PC, retains the step bit and
waits internally; cancellation followed by another entry can execute the next
instruction before a software-step exit. The proposed kick-exclusion lock also
prevented return from that wait. Raw v29 failure/sample, source archive and SDK
v7/v8 controls are retained. This falsifies that candidate on the tested M4 /
macOS27.2 combination; it is not a general impossibility claim. Native exact
retirement, startup, debugger CPU selection, clocks/replay, entered-VM restore
and full timer/interrupt/writer coherence remain open. Intel peers are still
offline, with processor types unknown.

The durable receipt is `coordinator-qualification-v31.json`. It and
`coordinator-v30-source.json` are kept outside this repository;
[audit-remediation-2026-10.json](../audit-remediation-2026-10.json) lists the
path of the receipt. Build and scratch directories are removed after
all phase processes terminate; source, raw failures and pinned tools remain.


## Native PSCI startup and power graph

The native ARM virtual platform exposes flat Aff0 CPU identities and AArch64
EL1. Guest `CPU_ON` (SMC32 or SMC64 convention, through HVC or SMC) requests
secondary entry; the coordinator installs the owner-thread CPU entry and only
then marks that CPU online. SMC32 arguments are truncated to 32 bits without
changing the caller's AArch64 execution state. Reserved affinity bits,
out-of-topology CPUs, unaligned entry points and entry points outside mapped
RAM reject. `AFFINITY_INFO` supports affinity level zero; duplicate startup
returns `ON_PENDING` or `ALREADY_ON` according to the retained transition.

Startup uses EL1h with DAIF masked, X0 containing the context identifier,
SCTLR_EL1.I/C/M clear, and SCTLR_EL1.EE copied from the requesting CPU.
The SDK-created SCTLR platform value supplies the other initial control bits.
SME mode, public architectural storage, timer controls, consumed input,
unacknowledged output and deferred I/O errors are initialized before startup is
acknowledged. Previously entered CPUs require the SDK TLB invalidation API
for restart. That API is available from macOS 27; older-host hotplug execution
has not been established. Startup resolves these operations independently of the
complete checkpoint API set.

`CPU_OFF` stops the calling CPU without a VM shutdown. Its pending stop blocks
further native entry until the coordinator removes it from the online set.
`SYSTEM_OFF` and the existing reset-as-shutdown behavior apply to the whole VM,
including a request made by a secondary CPU. Explicit `wake` and state replacement remain
the public restart operations; register overlays retain the terminal state.

Shared native version 02 introduced the ordered start/stop queue, per-CPU power
states, the caller's endianness for each pending start and VM-wide shutdown.
Version 03 retains these fields alongside the virtual-counter sample.
While the VM is running, requests are inspected without consumption and removed
individually after successful publication. Shutdown keeps them in the graph
and prevents the coordinator from observing them or acknowledging a previous
offer. The software and native VMM startup paths hold the power lock from
request admission through both entry installation and acknowledgement.
The coordinator marks the CPU online only after that operation succeeds.
An unacknowledged stop blocks guest entry in the backend, so the coordinator
can retain its online bit until the backend acknowledges the stop. The
checkpoint reader also admits older images with the bit already cleared.
Explicit wake makes the retained requests available in their original order.
A partial startup failure leaves every unacknowledged request available for
retry and checkpointing. Bundle admission checks the power graph against the
coordinator's online set. Native file completion also requires the coordinator
and VM clock sections. Earlier experimental version 01 records lack this
information and are rejected explicitly.

| ID | Assumption and basis | Dependent result | Falsification probe | Status |
|---|---|---|---|---|
| PS1 | The backend blocks a CPU with an unacknowledged stop before it can execute another instruction. | The VMM may retain the online bit on acknowledgement failure. | Execute CPU_OFF, intervene with shutdown at acknowledgement, restore the file and wake. The stopped CPU must still return HLT after retry. | Covered by the coordinator regression and existing native CPU_OFF test. |
| PS2 | Startup preparation and acknowledgement use the same backend power lock. | A shutdown cannot strand a started CPU with a pending graph entry. | Interrupt the old split acknowledgement, check the resulting file, and exercise a failed native register write while an additional start remains queued. | Covered by the coordinator and native partial-start regressions. |

With Q queued requests, acknowledgement takes O(Q) time and O(1) additional
storage. The low-level embedding API can still install and acknowledge startup
in separate calls. Both paths use the same checkpoint encoding.

The primary contract is [Arm DEN 0022D](../../specifications/arm/psci-den0022.pdf),
sections 5.5-5.7, 5.10 and 6.4. The signed native regressions cover actual guest
startup, two- and four-CPU coordinator execution, CPU2 publication failure with
CPU3 queued, pending start/stop file restoration, CPU power-off/restart, both
calling conventions/conduits, data endianness and secondary-initiated shutdown.
Their current execution receipts are maintained in the audit ledger; source
presence alone is not native execution evidence.

The terminal power regression queues a guest `CPU_ON` for CPU 2 and
`CPU_OFF` from CPU 1, then executes `SYSTEM_OFF`. Its four-CPU checkpoint
restores after removal of the boot image. Before wake, the normal VMM run
and stale direct transition calls must preserve the coordinator's online
set, the shared power graph, and the captured per-CPU context. After wake,
the two requests must be available in the same order. CPU 1 must stay
parked and CPU 2 must reach PL011 after writing its saved context marker.

The VMM reads the native owner's terminal latch before console input, timer
polling or CPU selection. Repeated calls to `Vmm::run` before wake preserve the
complete scheduler state, including the next CPU.

On an Apple M4 Max running macOS 27.3 build 26C5035r, the parent applied
both requests during the first terminal run, changing the online mask
from `[true, true, false, false]` to `[true, false, true, false]`. The
signed regression passed with the fix and observed marker `0x3001` after
wake. An independent parser recovered identical power states, online bits,
and ordered requests from both saved files. The fixture uses the normal
serial coordinator path. Simultaneous SDK entry during a shutdown
transition requires separate evidence.

Power graph validation uses O(n) time and O(n) scratch space for n CPUs.
Transition publication/removal uses O(n) time; retained requests and states use
O(n) space and contain at most one pending transition per CPU (n <= 255).


The v35 endianness regression initially assumed that this Apple M4 Max guest
profile could execute with EE=1. Its target assertion failed. An independent
signed SDK probe read ID_AA64MMFR0_EL1=0x10000f100022 (BigEnd=0, not implemented):
the SDK initially accepted SCTLR_EL1.EE=1, but native entry cleared that bit and
the guest MRS observed EE=0. The corrected test compares the target to the
caller's actual execution mode and records the feature value. This host proves
little-endian startup only; portable graph tests separately preserve pending
big-endian metadata. The raw failure and both independent probe versions remain
retained rather than being converted to a native big-endian coverage claim.
