# Hypervisor.framework SDK contract

The [SDK DEBUGCTL observer](../../../docs/development/hvf-debugctl-sdk/README.md)
records guest MSR access and TF/BTF stepping separately from RAX execution.
Run `intel_debugctl_native.py --output <new-directory>` on Intel macOS, or add
`--compile-only` for a signed cross-build. The native availability workflow
retains this sixteen-case diagnostic alongside its RAM-entry controls, comparing
VMCS fields with native and managed MSR bindings.

[Scalar MMIO data breakpoints](../../../docs/development/hvf-mmio-data-breakpoints/README.md)
use the validated linear byte range and guest DR0-DR3/DR7, retain deferred causes
under pending-I/O exclusion, and deliver #DB after completion. The native
consumer retains its qualified 482-case prefix, including 192 data-debug cases. The independent
Linux KVM control is `intel_data_breakpoint_kvm.c`; its recorded observations
also replay through the portable matcher tests. Neither a cross-build nor a
substituted SDK establishes native guest delivery.

[Scalar I/O breakpoints](../../../docs/development/hvf-port-io-breakpoints/README.md)
add CR4.DE and DR7 I/O matching with existing deferred completion/context fields.
The current consumer retains its prior 928 cases, including 384 watched-port
combinations, 48 inactive-condition controls and 14 rejected-reply continuations.
Those 928 cases have an exact-source native result linked in that document.
The independent Bochs records are a software-model reference; the retained KVM
counterexample is not an I/O conformance pass.

[Pending-MMIO producer provenance](../../../docs/development/hvf-mmio-legacy-debug/README.md)
adds explicit producer tags, legacy admission checks and 24 native controls.
The 952-case profile has an exact-source native result linked in that document.

The separate [MMIO translation-coherence diagnostic](../../../docs/development/hvf-mmio-coherence/README.md)
uses `intel_mmio_native_probe.py --profile coherence` and expects sixteen cases.
The default `mmio` profile retains its 952-case selection. The profiles bind all
compiled consumer sources and admit only prepared artifacts for the selected
case count. The coherence profile preserves failures. Its exact-source native baseline
reproduces four concurrent guest-writer failures with twelve controls passing;
compiler and SDK-model results are identified separately.

The `vmm-startup` profile runs nine existing VMM cases independently of the
other MMIO cases. It checks guest-directed INIT/SIPI and fixed IPIs, detached
file continuation with new IPIs, and guest firmware discovery at one, two and
four vCPUs. It uses the same fixtures and vCPU scheduling as the full MMIO
profile. Run `intel_mmio_native_probe.py --profile vmm-startup --output <new-directory>`.
The [hosted Intel qualification](../../../docs/development/hvf-native-scheduling/README.md#hosted-intel-guest-startup-and-detached-restore)
records the verified coverage.

[Exit-address authority](../../../docs/development/hvf-mmio-exit-address/README.md)
uses the hardware GPA for the recorded first guest page and retains the existing
following-page inspection policy. The `combined` profile keeps all 952 prior
cases and appends the sixteen coherence controls, expecting 968 ordered rows.
The [hosted Intel coherence results](../../../docs/development/hvf-native-scheduling/README.md#hosted-intel-first-page-mmio-coherence)
record the repeated first-page qualification and its scope.

The [MOVBE diagnostic](../../../docs/development/hvf-mmio-movbe/README.md) uses
`intel_mmio_native_probe.py --profile movbe` and expects twelve cases. It runs
each legacy load and store width both directly and after restoring a pending
operation into a fresh native vCPU. The diagnostic verifies the exit address,
access width and output bytes, public state exclusion while pending, and
retirement with the expected register and flags. Native results are recorded
separately from the portable planner tests.

The [CMOVcc diagnostic](../../../docs/development/hvf-mmio-cmov.md) uses
`intel_mmio_native_probe.py --profile cmov` for twelve cases. It checks both
condition outcomes at each legacy width, including restore into a fresh native
vCPU before the device reply.

The separate consumer build takes Rust library search paths from Cargo's
compiler artifact messages. Intel retry 42275979517 attempt 2 built the
engine successfully, then failed to resolve the separate consumer's
dependencies under Cargo 1.100. The build report retains the emitted search
paths with the other compiler inputs.
[Cargo build-cache layout](https://doc.rust-lang.org/cargo/reference/build-cache.html)

## Intel host stepping and deferred output completion

```sh
cargo +stable test --locked --no-default-features --features all-guests,all-personalities,hvf,debug \
  --test hvf_native_debug --test hvf_run_loop --test hvf_sync_exits
```

Intel host single stepping uses VMX monitor-trap control, independently of guest
RFLAGS.TF. Changing host step mode preserves guest registers and modifies only
the monitor-trap bit of the current primary processor controls. Capability
checks precede changes; SDK writes require exact readback. A failed change is
recoverable only after the complete previous control word is verified restored.
The compatibility setter cannot return errors, so any unsuccessful request
latches a failure that prohibits subsequent execution and state capture.

MTF exits return a host debugger stop. They can follow event delivery or one
REP iteration and do not establish an exact retired-instruction count. Supported
non-branch instruction emulation clears RF, expires STI/MOV-SS blocking, and
retains or generates the guest's pending instruction-step trap according to TF
and IA32_DEBUGCTL.BTF. Host stops leave that guest trap pending. The native
profile checks IA32_VMX_MISC.HLT support before admitting VM-entry HLT activity;
a pending unblocked guest debug trap can wake a halted CPU on entry.

Scalar port and MMIO writes retain their output operands until
`complete_io_out` acknowledges device dispatch. Before acknowledgment, another
run returns the same output and architectural-state capture is rejected.
Acknowledgment retires the instruction and completes a pending host step. An
SDK failure after device acknowledgment fences the CPU and prevents replaying
the committed device effect. A run before the reply to an input returns the same
request again, and inputs retain their existing completion-error latches. The
[native checkpoint record](../../../docs/development/hvf-native-context.md)
saves the pending request with the private CPU state. Device callbacks that
partially mutate before returning an error do not acquire rollback semantics from this CPU-side protocol.

`hvf_native_debug` executes production control, retirement, output and SDK-bridge
policies with injected host failures. It does not create a native VM. SDK ABI
checks and Intel-target compilation provide separate evidence. Hosted Intel macOS
runs cover guest data and I/O breakpoints for emulated accesses,
[native checkpoint restoration](../../../docs/development/hvf-native-context.md#hosted-checkpoint-workflow)
and the [guest TSC](../../../docs/development/hvf-tsc-deadline/implementation.md).
Bare-metal Intel execution remains open. HVF does not report retired
instructions, so the backend's instruction count is always zero.

Architectural sources are the retained December 2024 Intel SDM, Vol.3B
19.3.1.1/19.3.1.4, Vol.3C 27.5.2, 28.3.1.5, 28.7.1–28.7.3, 29.3.3–29.3.4,
and Vol.3D Appendix A.3/A.6. Exact installed Apple SDK VMX headers and provenance
are retained in `docs/specifications/apple/hypervisor-sdk-27.2/`.

## Intel owner and VM lifetime

Intel vCPU creation, access and destruction belong to the thread that created
the SDK handle. The public Intel vCPU now forwards synchronous operations to a
permanent worker; its private core is explicitly non-Send. Each request binds
the caller's VM clock for that operation and restores the worker's previous
binding afterward.

The VM and registered RAM remain retained until every CPU owner has joined.
Failed CPU destruction fences peer operations and new CPU creation. If final
SDK VM destruction fails, mapped backing is quarantined rather than freed.
CPU creation, ordinary requests, IRQ publication and RAM-map changes participate
in the same VM exclusion. Checkpoint record operations use the matching held
boundary without reacquiring its read lease.

```sh
cargo +stable test --locked --no-default-features --features all-guests,all-personalities,hvf,debug \
  --test hvf_owner --test hvf_intel_owner
```

`hvf_owner` tests the production worker and VM-lifetime policies on portable
hosts. `hvf_intel_owner` runs the actual public Intel backend with SDK functions
supplied by the test executable. It requires an Intel macOS target, creates no
hardware VM, and is cfg-empty elsewhere. On Apple Silicon, the Intel executable
can run through Rosetta when available. To discard its unused SDK framework
dependency when cross-running, use a local target flag:

```sh
CARGO_TARGET_X86_64_APPLE_DARWIN_RUSTFLAGS="-C target-cpu=x86-64-v3 -C link-arg=-Wl,-dead_strip_dylibs" \
  cargo +stable test --locked --no-default-features --features all-guests,all-personalities,hvf,debug \
  --target x86_64-apple-darwin --test hvf_intel_owner
```

These tests establish the listed Rust/SDK-boundary behavior, including moved
front ends and held checkpoint leases. They do not establish physical Intel
VMX execution, complete XSAVE/private context restoration, native scheduling,
or interrupt-device conservation. The architectural register projection includes
x87 and SIMD state. The [native context record](../../../docs/development/hvf-native-context.md)
saves the complete private state.
The exact SDK ownership and XSAVE API contracts are retained in
`docs/specifications/apple/hypervisor-sdk-27.2/hv.h` with
`intel-owner-provenance.json`.

## Native syscall and SWAPGS MSRs

Intel CPU creation binds STAR, LSTAR, CSTAR, FMASK, KERNEL_GS_BASE and TSC_AUX
to SDK-managed native state. Each binding, initial zero write and readback must
succeed before the CPU is returned. A failed setup destroys the partial CPU on
its owner thread. This gives native SYSCALL/SYSRET, SWAPGS and RDTSCP the same
backing used by handled MSR accesses; syscall targets are no longer discarded.
CSTAR remains a readable/writable register on Intel; this does not enable
SYSCALL in compatibility mode.

The public STAR/LSTAR/CSTAR/FMASK fields read and write that SDK execution bank,
including during architectural checkpoint projection. SDK errors propagate;
failed register import or handled execution fences subsequent CPU entry and
capture. Checkpoints save and restore Kernel-GS and TSC_AUX through the native
private record, together with the XSAVE image and pending I/O.

Run the complete `hvf_intel_owner` target with the Intel cross-running command
above. Its `native_msr` cases substitute SDK functions and execute the actual
backend constructor, public projection, MSR exit handlers and held checkpoint
path. They do not execute hardware SYSCALL, SYSRET, SWAPGS or RDTSCP. Physical
Intel qualification remains required. SDK ABI checks include all three added
native-MSR function signatures. Primary SDK/article sources and an independent
QEMU SDK client are retained under
`docs/specifications/apple/hypervisor-sdk-27.2/native-msr/`; the Intel SDM
December 2024 Vol.4 Table 2-2 defines the corresponding architectural MSRs.

## SDK ABI verification

Run the compiler-backed check on macOS with Xcode command-line tools, Python 3,
and stable Rust available:

```sh
python3 tools/backend/hvf/check_sdk_abi.py --work-dir ./target/hvf-sdk-abi
cargo +stable test --test hvf_sdk_abi -- --nocapture
```

The probe extracts the register enum, relevant type aliases, constants and every
Intel foreign function declaration from the actual bindings source. A standalone
Rust program reports values, widths and alignments; Clang checks those results
and function pointer types against the installed Intel SDK headers. A second
Clang invocation checks the shared error and mapping constants against the Arm64
SDK headers. The Mach timebase layout and field offsets, and both Mach clock function
signatures, are extracted from `crates/backend/src/hvf/common/deadline.rs` and checked for both SDK
targets. The work directory retains commands, compiler versions, header and
source hashes, generated probes and diagnostics. A missing tool or compiler
failure fails the check. The Cargo target is compiled only on macOS.

The probe performs source and compiler ABI checks. Native Intel VM creation,
VM-exit behavior, guest execution and Arm64 hypervisor function signatures require separate
validation. The probe also checks every declared VMCS field with explicit SDK
name aliases, plus the actual shared exit-information field used at runtime. Rosetta can run the x86_64 test process
on Apple Silicon; it does not establish native Intel hypervisor execution.

The SDK defines Intel vCPU identifiers as 32-bit unsigned integers. Register IDs
include separate IDT, GDT, LDT and TSS fields before CR0, so architectural register
numbers cannot substitute for SDK identifiers. VMX capabilities use
`hv_vmx_read_capability`. The Intel and Arm64 APIs have different function
signatures and are compiled under their respective architecture gates.

## XSETBV and XSAVE enumeration

```sh
cargo +stable test --test hvf_xsetbv
python3 tools/backend/hvf/xsetbv_oracle.py --llvm-bin /path/to/llvm/bin --work-dir ./target/hvf-xsetbv
```

The Intel exit adapter reads the live CR0/CR4, privilege state, EAX/ECX/EDX and
configured XSAVE capabilities. It validates before writing XCR0. Success writes
XCR0 through the SDK register API before advancing RIP. Failure queues a hardware
exception at the faulting instruction. #GP carries error code zero when CR0.PE
is set. Real-address-mode #GP and all #UD events have no error-code payload.
A queued synchronous exception takes priority over a pending IRQ. Host API
errors propagate without manufacturing successful retirement.

| Condition | Result |
| --- | --- |
| XSAVE absent or CR4.OSXSAVE0 | #UD |
| Protected-mode CPL1-3 or virtual8086 | #GP(0) |
| Nonzero ECX, x870, unsupported bit, invalid component dependency | #GP with the guest-mode error-code rule |
| Valid configured XCR0 value 1,3,7 | XCR0 write, then RIP advance |

Upper32 bits of RAX/RCX/RDX do not participate in XSETBV. The configured x87/SSE/
AVX profile advertises XCR0 mask 7, a576-byte base area, and a256-byte YMM_Hi128
component at offset 576. CPUID.1.OSXSAVE follows live CR4.OSXSAVE; CPUID.D.0.EBX is
576 or 832 bytes according to enabled AVX state. These layout rules do not claim
support for additional CPUID-configured state components. Dependency checks for
MPX, AVX-512 and AMX do not advertise those extensions.

The independent probe boots a Haswell-noTSX QEMU TCG guest, verifies XCR0 mask 7
and the AVX component layout, installs actual #UD/#GP handlers and executes 114
instructions. OSXSAVE0/1, three ECX selectors and 19 candidate values produce
three successful writes, 57 #UD and 54 #GP cases. It compares fault vector/error,
XCR0, instruction-boundary behavior, commit order and dynamic CPUID fields with
the actual product decision/commit module. All records and completion markers
must be present. The host-independent Cargo target additionally checks CPL,
virtual8086, ignored high halves, each reserved bit and host API failures.

TCG instruction execution supplies an independent architectural reference for
this listed CPL0 profile. Mock host calls and compiler/link checks do not prove
native Intel VMX calls, VM-entry delivery or every pending-event interleaving.
The original CR-access and MMIO exit defects remain separate. Internal exits use the shared iterative driver described below; actual native
VMX transitions and the individual handler effects retain their separate limits.

## Iterative VM-exit dispatch

```sh
cargo +stable test --test hvf_run_loop
```

The Intel backend drives internal exits in one loop. It checks halt state
before every entry, executes the selected handler once and either resumes or
returns its public exit/error. CPUID, completed RDMSR/WRMSR, external-interrupt,
interrupt-window, CR-access and XSETBV exits no longer recurse through `VCpu::run`.
Work is O(n) for n internal exits; driver stack and auxiliary space are O(1).

Bit31 of the VM-exit reason identifies VM-entry failure. It takes priority over
the low16-bit basic reason and returns `VcpuExit::FailEntry` with the raw 32-bit
reason. It cannot become an ordinary exception, shutdown or MMIO dispatch.

The host-independent tests execute the actual driver. They cover all 65536
basic codes under four non-failure flag partitions, 65536 entry-failure codes,
every handled reason, MSR public/resume outcomes, preparation exits and all host
error phases. One million internal exits complete on a65536-byte thread stack.
The controlled recursive/low16-only reproducer overflows that small stack and
fails two entry-failure/error tests. The driver delegates port, MMIO, MSR, control and interrupt effects to their
individual handlers. Shared dispatch tests do not certify native Intel delivery.
Remaining CR-access and MMIO semantics retain their explicit limits below.

## CR8 transfers and state access

```sh
cargo +stable test --test hvf_cr8
python3 tools/backend/hvf/cr8_oracle.py --llvm-bin /path/to/llvm/bin --work-dir ./target/hvf-cr8
```

The configured CR8 load/store VM exits now transfer the selected architectural
GPR and SDK TPR state. The GPR qualification index follows Intel table29-3 and
uses an explicit mapping to SDK register identifiers. A valid CR8 value0-15
writes TPR=value<<4, clearing its low subclass nibble, before advancing RIP.
MOV from CR8 writes a zero-extended64-bit TPR[7:4] into the selected GPR.
Reserved CR8 bits require #GP(0) with unchanged TPR/GPR and faulting RIP.

The attached per-CPU software LAPIC now owns the complete TPR byte; CR8 reads
its high nibble. Native entry refreshes the SDK mirror from that owner. Public
state import preserves the subclass when its CR8 class is unchanged, including
when only GPRs change; a changed class clears the subclass. Explicit MOV-to-CR8
always clears the subclass. Invalid CR8 values reject before any CPU-state
write. A failed SDK priority/state publication permanently prohibits entry
through that CPU because the SDK may have partially changed. Rebinding or
import cannot clear this failure. A read failure before mutation is retryable.
The existing CR8 and `u32` TPR wire fields retain their layouts.

```text
qualification -> recognized CR8 transfer -> GPR/TPR commit -> RIP advance
                           |
                           +-> reserved CR8 bits -> #GP(0), faulting RIP
```

Other control-register exit forms return an explicit host error with their raw
qualification and leave RIP unchanged. Guest writes to masked CR0 and CR4 bits and
optional CR3/CR4 intercepts still need implementation; this bounded group does
not claim to implement them.

The six original host-independent tests cover all 16 GPRs, all 256 TPR byte reads,
all 16 valid CR8 writes, every one of 60 reserved CR8 bits, unrepresented control
forms, every reserved qualification bit and host-failure boundaries. Seven
additional tests execute the production priority-publication policy with an
explicit SDK substitute, including partial-write failures and entry exclusion.
The actual QEMU long-mode guest executes 335 instructions and retains all raw
records.

| Input class | RAX requirement | QEMU11.1.2 TCG result |
| --- | --- | --- |
| 272 legal transfers | Exact CR8/TPR transfer | Independent match |
| 63 reserved-bit writes | #GP(0), no TPR/RIP commit | Masks to low 4 bits and writes TPR |

The probe validates the RAX local profile against Intel for every record and
compares legal transfers independently. It reports all 63 raw disagreements;
reserved-bit exception behavior is primary-source validation, not a QEMU match.
The installed reference permits precisely this known masking behavior or the
correct architectural fault, and rejects other unexplained reference results.
The product consumer additionally executes actual software guest MMIO and CR8
instructions against the same controller, comparing all 272 legal records. Since
Cargo 1.100, dependency libraries are no longer in `target/debug/deps`, so
[cargo_artifacts.py](../../build/cargo_artifacts.py) lists the directories that
`rustc` must search:

```sh
cargo +stable build --locked --no-default-features --features all-guests,all-personalities,x86_64-suite,smir-jit,hvf --lib
target="${CARGO_TARGET_DIR:-target}"
PYTHONPATH=tools/build python3 -B -c 'import sys
from pathlib import Path
from cargo_artifacts import library_dependency_flags
print(*library_dependency_flags(Path(sys.argv[1])), sep="\n")' \
  "$target/debug/librax.rlib" > "$target/priority-compare.args"
rustc +stable --edition=2024 tools/backend/hvf/priority_compare.rs \
  --extern "rax=$target/debug/librax.rlib" "@$target/priority-compare.args" \
  -o "$target/priority-compare"
"$target/priority-compare" target/hvf-cr8/cases.bin target/hvf-cr8/results.bin
```

Expected output reports `compared_legal:272`, `retained_reserved_primary_cases:63`
and `mismatches:0`. The 63 reserved-bit records remain assessed separately by
the original driver. Generated x86 JIT execution under Rosetta and substituted
SDK tests do not prove physical Intel VMX/exception delivery. See
[task-priority coherence](../../../docs/development/task-priority-coherence.md)
for checkpoint bindings, PPR subclass behavior and evidence. Disabling or
relocating the APIC through `IA32_APIC_BASE` and x2APIC mode are not supported.
[Native scheduling](../../../docs/development/hvf-native-scheduling/README.md) and
[interrupt windows](../../../docs/development/hvf-interrupt-window/README.md) have
their own pages.

## Per-CPU initial APIC identity and BSP state

```sh
cargo +stable test --locked --no-default-features --features all-guests,all-personalities,hvf --test hvf_apic_identity
```

Configured guest IDs now reach CPUID's initial-APIC field and the supported HVF
extended-topology leaf. APIC-base reads start with BSP set on CPU zero, and BSP
writes update represented state after SDK instruction completion. Failed native
completion fences entry; unrepresented mode/enable/relocation writes inject
`#GP(0)` without retirement. The seven tests cover identity masks, CPU defaults,
successful publication, all other single-bit changes and partial SDK failures.
The actual-profile CPUID case requires macOS with `hvf`; six portable policy
cases remain available elsewhere. See [CPU identity](../../../docs/development/x86-cpu-identity/README.md)
for the context version boundary, software INIT/SIPI behavior, independent QEMU
observations and remaining full-profile/native gates.

## Synchronous exit IP, halt and event information

```sh
cargo +stable test --test hvf_sync_exits
python3 tools/backend/hvf/sync_exit_oracle.py --llvm-bin /path/to/llvm/bin --work-dir ./target/hvf-sync-exits
```

HLT advances past the complete instruction before setting the software halted
flag. A failed advance leaves that flag unset. `wake()` clears the flag without
advancing again. CPUID, RDMSR and WRMSR use the actual VM-exit instruction length,
including accepted prefixes, rather than assuming two bytes.

Straight-line EIP advancement uses 32-bit storage outside 64-bit mode; RIP uses
64-bit storage in 64-bit mode. CS.D controls decoding defaults and does not make
fallthrough EIP16-bit. The arithmetic is `(current+length) mod2^32` or `mod2^64`,
with length measured in bytes and required to be1-15. Subsequent code-segment,
canonical-address and fetch faults are separate from this arithmetic.

| Information | Encoding | Meaning |
| --- | --- | --- |
| VM-exit interruption information | 0x4404 | Event causing this exit |
| IDT-vectoring information | 0x4408 | Interrupted delivery of another event |

Exception/NMI exits read 0x4404 through the same shared field selector exercised
by the boundary tests and checked against Apple SDK headers. They preserve the
existing vector-only public exit shape. An invalid record reports a host error;
it does not fabricate vector0 or substitute IDT-vectoring information. The
[interrupt-window page](../../../docs/development/hvf-interrupt-window/README.md)
describes error codes and the replay of an event whose delivery was interrupted.

The SDK probe now validates 85 declared VMCS field values, 29 explicit SDK-name
aliases and the actual shared runtime field selector. A wrong-selector mutation
fails both boundary tests and SDK assertions. The owning tests cover
full 32/64-bit IP arithmetic, malformed lengths, all 65536 exit/IDT vector pairs,
invalid/error records, a halt/wake/halt sequence and failed writes of the native
activity state.

The independent guest uses actual debug traps after CPUID in 16-bit and 32-bit
protected code segments with4GiB limits. Twelve cases combine instruction lengths
2,3,15 with ordinary offsets and64KiB boundary crossings. Every case must record
both debug traps and its exact next EIP/CS. Full32-bit EIP is compared; only the
16 defined CS selector bits are compared and raw stack padding is retained.
The initial 16-bit truncation hypothesis fails three cases; the legacy fixed
length 2 CPUID effect fails eight. The final helper matches all twelve.

These are IP/halt/event-source checks, not complete native retirement proof.
RF handling, single-step traps and MMIO are described in the sections on host
stepping and decoded MMIO. VM-entry arbitration is checked separately below.
Control-register exits other than CR8 transfers return a host error. Wider
APIC/device coherence remains open. These tests run no native Intel VMX code.

## VM-entry event arbitration

`cargo +stable test --test hvf_event_injection` exercises the same boundary used
by the Intel adapter. An occupied VM-entry event slot blocks both IRQ and NMI
requests. IRQs require IF=1 and no STI/MOV-SS blocking; NMI blocking alone does
not block IRQs. NMIs ignore IF and require no STI/MOV-SS/NMI blocking.
A pending unblocked guest debug trap also blocks both requests. An NMI request
returns a configuration error if the host does not offer virtual NMIs.

A blocked request returns `Ok(false)` and remains owned by the caller, as required
by `VCpu`. It is not privately queued for later duplicate delivery. A successful
VMCS write returns `Ok(true)` and clears software halt. Read/write failures are
propagated and leave halt unchanged. The availability query returns false on a
host read error. Existing synchronous events retain their slot.

This covers arbitration at the adapter boundary. Interrupt-controller retention,
VM-entry failure recovery, event-delivery faults and pending debug state,
concurrent callers and native Intel delivery require separate validation.

The `real-mode-gp` profile in `native-intel-hvf-mmio.yml` uses an invalid
guest `WRMSR` to `IA32_PAT` to provoke `#GP`. One case enters the handler
directly. The other interrupts delivery on the IVT gate read and restores the
pending fault on a fresh SDK owner. Both cases require one visit to the
handler, a 6-byte `IP:CS:FLAGS` frame, and successful `IRET` to the next
instruction with the original stack pointer and PAT value.

### Hosted Intel NMI entry

The real RAX `nmi-hot-entry` case reached its initial port exit with IF clear.
The backend accepted the NMI after the port completion. The next entry
returned `0x80000021` before the guest handler reached its port marker.
[RAX native guest run](https://github.com/HexRaysSA/rax/actions/runs/44738498804)

`intel_nmi_entry_native.py` reproduces the transition using the Hypervisor
Framework SDK directly. The signed x86-64 consumer ran as a native Intel
process inside a hosted macOS VM. The pin capability was
`0x0000007f0000003f`, which requires virtual-NMI blocking in this environment.
The NMI cases read back a staged entry event of `0x80000202` and began with a
clear guest interruptibility field.
[SDK observation run and result archive](https://github.com/HexRaysSA/rax/actions/runs/44743699288)

| Event after the initial port exit | Observed result |
| --- | --- |
| None | Guest reached HLT with zero handler visits. |
| Maskable IRQ, IF set | Handler ran once and IRET returned to the guest. |
| NMI, IF clear | Entry failed with `0x80000021`, qualification zero, and zero handler visits. The saved NMI-blocking bit was set. |
| NMI, IF set | Same entry failure, saved interruptibility, and handler count. |
| NMI with virtual blocking disabled | The reported pin capability disallowed this control. Guest entry was skipped for this case. |

The direct SDK result establishes the failure without RAX in this hosted
environment. The Intel architecture associates entry reason 33 with
guest-state validation, and qualification zero leaves the specific check
unknown. Whether bare-metal Intel macOS exhibits the same failure is unknown.
[Intel SDM Volume 3C](https://cdrdv2-public.intel.com/812396/326019-sdm-vol-3c.pdf)

## Emulated instruction interrupt shadows

`cargo +stable test --test hvf_interrupt_shadow` checks completion of saved
STI/MOV-SS blocking after a successful emulated instruction. The VM exit saves
the pre-instruction state. Advancing IP now also clears bits0-1, preserving every
other interruptibility bit. This allows an IRQ after an emulated `STI; HLT`
sequence. The shadow is read before IP is written; failed reads or IP writes do
not change it. A failed shadow write propagates the host error after the IP write;
this is not an atomic rollback protocol.

Fault injection paths do not advance IP and do not use this completion boundary.
RF, pending debug exceptions/TF, full event delivery and controller ownership
remain separate. This change covers shadow expiration only. Native Intel VMX
execution remains unverified on Apple Silicon.

The independent shadow oracle runs six actual CPL0 `STI; CPUID` and `STI; HLT`
sequences, using instruction lengths 2/3/15 and 1/2/15 respectively. It polls PIC
IRR to prove IRQ0 is pending before STI. Every case records exactly one hardware
IRQ and its full next EIP. The same product completion and event-eligibility
boundaries must permit the IRQ after completion. The previous IP-only effect
fails all six comparisons; the corrected boundary matches all six. These are
TCG direct-instruction records, not native VMX exit delivery.

```sh
python3 tools/backend/hvf/interrupt_shadow_oracle.py --llvm-bin /path/to/llvm/bin --work-dir ./target/hvf-shadow
```

## Scalar port-I/O completion

```sh
cargo +stable test --test hvf_port_io
cargo +stable build -p rax-backend --features guest-x86_64 --lib
python3 tools/backend/hvf/port_io_oracle.py --llvm-bin /path/to/llvm/bin \
  --work-dir ./target/hvf-port-io --product-rlib target/debug/librax_backend.rlib
```

The Intel scalar port handler accepts only VMX size codes 0/1/3 (1/2/4 bytes).
String or REP-qualified forms return an explicit unsupported-form error before
any device exit or IP advance. Undefined qualification bits are ignored. String
INS/OUTS transfer, address translation and restart semantics remain separate.

OUT emits the exact low AL/AX/EAX bytes in little-endian order. Input captures
RAX and the validated VM-exit instruction length before returning its device
request. Completion requires exactly the requested number of bytes. IN AL/AX
preserves the upper RAX bits; IN EAX zero-extends. Success writes RAX before
advancing the complete instruction and expiring its interrupt shadow.

The existing void completion API retains a terminal error on malformed data or
host failure. Every later run reports that error before guest execution; it is
not consumed after one report. A run before completion returns the same request
without entering the guest. Until the request is complete, a CPU-state write is
refused and an IRQ or NMI is not accepted. Duplicate or unsolicited completion is
an explicit error.
A failed advance after a successful RAX write can leave RAX modified; no atomic
host rollback or automatic retry is claimed.

Eight owning tests cover every port/width/direction, invalid/string forms,
all byte/word values, dword zero-extension, exact framing, instruction lengths,
host failures and repeated error observation. The independent QEMU long-mode
guest executes 36 IN instructions across three widths, immediate/DX encodings
and six initial RAX patterns. It compares full RAX and before/after flags;
actual lower input bytes are retained, without assuming a device constant.
The previous input effect fails 20 records and six owning tests; two controls
still pass. Scalar port input and output have run natively on hosted Intel macOS
in the [`port-debug` cases](../../../docs/development/hvf-port-io-breakpoints/README.md).
String port I/O is not supported and returns the explicit error above. The
[native checkpoint record](../../../docs/development/hvf-native-context.md)
includes a pending input, its reply and the terminal error.

## Decoded scalar MMIO

[Native Intel memory admission and PCI routing](../../../docs/development/hvf-memory-layout.md)
exclude padded backing and device pages, follow live BAR relocation/restore, and
service ordinary RAM data sharing a page with a subpage BAR. `hvf_memory` tests
the actual mapping policy and adapter with a substituted SDK. It provides no
physical Intel execution evidence.

```sh
cargo +stable test --test hvf_mmio --test hvf_guest_translation --test hvf_memory
python3 tools/backend/hvf/mmio_oracle.py --llvm-bin /path/to/llvm/bin --work-dir ./target/hvf-mmio
```

An EPT exit becomes scalar device I/O only after validating a data read XOR
write, valid translated GLA, absence of event delivery and absence of special
shadow-stack, paging-verification or asynchronous accesses. An exit for an RMW
operand must report a write and may also report a read. Guest RAM permission
faults are not MMIO. Instructions are fetched incrementally, at most 15 bytes,
through read-only guest translation. Only required instruction bytes are read.
Introspection preserves page-table A/D state; hardware guest permission checks
are distinct from this inspection path.

Supported translations are identity, nonPAE32-bit paging with PSE/PSE36,
legacy PAE using the architectural cached VMCS PDPTEs, and four-level IA32e
paging with4KiB/2MiB/1GiB leaves. LA57 and malformed/nonpresent mappings stop
before device access. The configured CPUID physical-address width is used.
Legacy PAE inspection never reloads a changed guest PDPT from RAM.

The transfer path accepts a complete scalar MOV, MOVSX, MOVSXD or MOVZX memory operand.
[MOVSXD admission and native records](../../../docs/development/hvf-mmio-movsxd.md)
cover all three operand-size forms without changing the checkpoint input format.
Legacy [CMOVcc memory operands](../../../docs/development/hvf-mmio-cmov.md) use
the same translated read path for either condition outcome and retain the
captured register effects until the device responds.
Additional [scalar ALU reads](../../../docs/development/hvf-mmio-alu-read.md) support
ADD/ADC/SUB/SBB/AND/OR/XOR register results and CMP/TEST flag-only effects;
[modifying scalar operands](../../../docs/development/hvf-mmio-rmw.md) use RMW
transactions, and so do [shifts and rotations](../../../docs/development/hvf-mmio-shifts/README.md),
[SHLD and SHRD](../../../docs/development/hvf-mmio-double-shifts/README.md) and
[CMPXCHG8B and CMPXCHG16B](../../../docs/development/hvf-mmio-cmpxchg8b/README.md).
The path also accepts these memory operands:

- [MOVBE](../../../docs/development/hvf-mmio-movbe/README.md) and
  [MOVNTI](../../../docs/development/hvf-mmio-movnti/README.md);
- [BT](../../../docs/development/hvf-mmio-bit-test/README.md), ADCX, ADOX and CRC32;
- [POPCNT](../../../docs/development/hvf-mmio-alu-read.md#memory-source-popcnt),
  [BSF, BSR](../../../docs/development/hvf-mmio-alu-read.md#memory-source-bsf-and-bsr),
  [TZCNT and LZCNT](../../../docs/development/hvf-mmio-alu-read.md#f3-prefixed-bsf-and-bsr-aliases);
- [ANDN, BEXTR, BLSI, BLSMSK and BLSR](../../../docs/development/hvf-mmio-alu-read.md#bmi1-device-reads);
- [BZHI, PDEP and PEXT](../../../docs/development/hvf-mmio-alu-read.md#bmi2-bit-selection-device-reads),
  [SHLX, SHRX, SARX and RORX](../../../docs/development/hvf-mmio-alu-read.md#bmi2-shift-and-rotate-device-reads)
  and [MULX](../../../docs/development/hvf-mmio-alu-read.md#mulx-device-reads);
- XLAT, LODS, STOS and SCAS;
- [MUL and IMUL](../../../docs/development/hvf-mmio-multiply.md),
  [DIV and IDIV](../../../docs/development/hvf-mmio-divide.md) and
  [SETcc](../../../docs/development/hvf-mmio-setcc.md);
- [x87 control words](../../../docs/development/hvf-mmio-x87-control.md) and
  [MXCSR](../../../docs/development/hvf-mmio-mxcsr.md);
- [SSE and AVX transfers, operations and conversions](../../../docs/development/hvf-mmio-xmm.md),
  including F16C.

The effective address, including active segment
base and address-width wrapping, must match the exit GLA. Every byte must map
to the reported contiguous GPA range outside RAM. Moffs metadata now retains
all segment overrides. SDK GPR indices are shared with CR8 conversion.

Stores return the actual low register bytes or sign-extended immediate; reads
retain the exact GPR part, original value, width, extension and instruction
length. High-byte and 16-bit writes preserve untouched bits; 32-bit writes
zero-extend. Completion requires exact framing and commits the destination
before retirement. EPT retirement expires STI/MOVSS blocking and clears RF.
Malformed input or a host error remains terminal before later execution,
CPU-state writes and external-event injection. Partial host commits are not
rolled back. The existing void completion API is unchanged.

The immutable reference fixture contains 1204 direct TCG long-mode RAM
instructions: 912 loads and 292 stores across all 16 GPRs, high-byte aliases,
MOVSX/MOVZX, widths 1/2/4/8, immediate sign extension, two data patterns and two
flag patterns. Every register, all 8 observed data bytes and before/after flags
are compared with the product plan. The fixture presents the operand as an
MMIO hole to exercise planning; these records do not prove native device or
VMX delivery. Re-running the oracle must reproduce the exact fixture bytes
and pass the complete MMIO owning binary. Input is 202272 bytes; output is
183028 bytes including 20 framing bytes; guest RAM is64MiB.

Atomic forms other than the RMW operations above, other string instructions,
vector forms not described in the linked pages, segment-register, APX-only and
incomplete metadata forms remain unsupported.
Guest TF now uses the common scalar MMIO retirement boundary, with pending
debug traps preceding IRQ/NMI injection; see
[guest debug qualification](../../../docs/development/hvf-mmio-guest-debug/README.md).
Guest page-table changes that race with the first page of an access
[passed on hosted Intel macOS](../../../docs/development/hvf-native-scheduling/README.md#hosted-intel-first-page-mmio-coherence).
Races on a following page and wider controller/device ordering remain open.


## Native Apple Silicon consumers

The backend lives in [crates/backend/src/hvf/aarch64](../../../crates/backend/src/hvf/aarch64/).
Portable tests read checkpoint records under `context/` and exercise PSCI
transitions under `power/` without linking Hypervisor.framework.

The maintained state and scalar-input probes execute the public RAX backend
and vCPU interfaces in signed native consumers:

```sh
python3 -B tools/backend/hvf/arm64_native_state_probe.py \
  --repo "$PWD" --work-dir /tmp/rax-native-state-evidence \
  --target-dir /tmp/rax-hvf-target
python3 -B tools/backend/hvf/arm64_mmio_native_probe.py \
  --repo "$PWD" --work-dir /tmp/rax-native-mmio-evidence \
  --target-dir /tmp/rax-hvf-target --llvm-bin /path/to/llvm/bin
```

If the linker is installed separately, pass `--lld /path/to/ld.lld` to the MMIO
probe. The state, MMIO and stack probes obtain Rust dependency directories from
Cargo's compiler artifacts, including per-package output directories.

Use an actively owned Cargo target directory for `--target-dir`. Both commands
can share it. Evidence directories retain guest inputs, raw observations and
verification manifests. The probes select Cargo's exact reported library
artifacts, record their hashes, verify executable signatures, and remove their
temporary native executables. They do not copy library archives into evidence.
`cleanup.json` records executable cleanup. Remove the idle Cargo cache after
validation; retain the evidence needed for review.

The state probe covers twelve current/banked-SP cases, rejected invalid modes
and 63 verifier mutations. Bare native register access permits an unconfigured,
unmapped VM. Complete checkpoint capture has additional topology/RAM graph
requirements. The scalar-input probe uses a fresh VM/CPU cohort for each case
to isolate guest and controller state. Individual CPU destruction preserves
surviving CPUs and permits reuse of the released logical identity. It covers 108 loads,
short replies, repeated pending exits and explicit state replacement. Neither
probe establishes native retirement budgets, architectural SMP or Intel HVF.

## VMCS capability validation

`cargo +stable test --test hvf_controls` executes the shared initialization
sequence with deterministic host-call traces. All four used capability banks
must be read successfully and satisfy the requested controls before the first
VMCS write. Required controls are preserved; unavailable controls and
contradictory required-one/allowed-one masks return explicit errors. The unused
VM-exit capability query is removed. Low32 capability bits require one; high32
bits permit one, as defined in Intel SDM Vol.3D AppendicesA.3/A.4.

The existing pin, processor, secondary and entry policy is retained, including
EPT, unrestricted guest, RDTSCP, CR8/I/O/HLT exits and EFER/IA-32e entry controls.
The policy still starts in IA-32e mode; complete guest mode transitions remain
separate. Host capability errors include the bank and SDK error. VMCS write
errors propagate with prior successful writes visible; constructor failure
destroys the newly allocated vCPU. There is no atomic rollback claim.

The tests cover all 256 single-bit mask cells, a high requested bit, 65536
seeded valid 32-bit masks, all 128 inconsistent bank/bit cells, every requested
control bit, all 4 capability read failures and every write failure boundary.
The controlled prior behavior failed four of the seven tests that existed then.
These are software contract and SDK compilation checks. Native Intel capability
queries, VM entry and hardware execution require separate validation.
