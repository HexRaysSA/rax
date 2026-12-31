[← Documentation home](../../README.md)

# Software x86 checkpoint contexts

Software x86 CPUs export producer kind 4 in required checkpoint section 14.
A versioned record carries their represented CPU, private execution, MMU, and
user-mode state. Its tag names the state that was live at capture:

| Tag without / with the PC I/O APIC bound | Written when |
| --- | --- |
| `RAXX8603` / `RAXX8604` | None of the states below is live |
| `RAXX8605` / `RAXX8606` | A MOV/POP SS instruction-breakpoint shadow is pending |
| `RAXX8607` / `RAXX8608` | NMIs are blocked |
| `RAXX8609` / `RAXX8610` | A port input has been issued |
| `RAXX8611` / `RAXX8612` | A port input reply has been received but not yet fully written to memory |
| `RAXX8613` / `RAXX8614` | An MTRR differs from its reset value |

If several states are live, the last matching row applies. The record still
contains the other states. `RAXX8601` and `RAXX8602` are only read. Version 2
preserves the original base layout and adds the user-mode consumed DR6 snapshot;
the optional snapshot must match the presence of a user binding. Attempt-local
trace suppression is reconstructed as false. See the frozen
[pre-integration control](x86-context-integration/README.md) for wire provenance
and rejection tests.

Complete immutable boot media are stored once in required section 15,
independently of the 16 MiB per-CPU record limit. The C API outer format remains
7 and the VM producer kind remains 4.

## State and bindings

| State | Capture and restore contract |
| --- | --- |
| Registers and system registers | Preserve the raw register image, plus the existing public materialized projection; reject conflicting projections |
| x87, lazy flags, MSRs, PKRU, MXCSR, halt and interrupt shadow | Preserve the legacy emulator image and validate its architectural invariants |
| XCR0 and XGETBV1 | Preserve both controls; validate XCR0 against the selected ISA configuration before publication |
| Optional ISA capabilities | Preserve all nine software capability switches; reset retains the selected configuration |
| Input completion | Preserve port, width, register or memory destination, and batch count, separately from any undelivered JIT exit |
| Port output | Retain the port and sampled operand in the deferred-exit record until device dispatch acknowledges the write |
| Deferred JIT exits and VSIB restart | Use a stable exit representation independent of debug build features; deliver a pending exit once before further execution, without retirement |
| User mode | Preserve pending syscall/exception traps, compatibility mode, consumed debug status, and all 128 private GDT bytes |
| Memory observations | Preserve recording/fetch configuration and ordered buffered access records; draining consumes each record once |
| Inline LAPIC | Preserve every modeled field and elapsed timer phase; restore rebases phase into the target clock domain |
| RAM, shared LAPIC, PCI and process translation | Retain the target's external bindings; require matching binding modes and PCI aperture |
| Mini-BIOS | Preserve RAM-size reporting and the complete optical-medium identity and content |
| Decode, TLB, native-code and promotion caches | Reconstruct cold, retaining logical pending exits/restart hints; active verifier transactions must finish before capture |

CPU and MMU capture use exhaustive Rust destructuring so a newly added field
requires an explicit classification. This does not replace behavioral tests.
The safe ownership boundary is between synchronous CPU/native invocations;
independent shared writers must be stopped by the caller, which the VM runtime
does for its own vCPUs and devices.

## Native retirement and deferred exits

Runtime x86 JIT regions retain one original instruction per CFG block. The
lifter records its exact source encoding. O2 retains its ordinary cross-
instruction optimization; the compiler then reconstructs the original dynamic
instruction CFG, including NOPs and branches whose semantic operations vanished.
Native
admission rejects missing, multiple, or cross-instruction provenance before
emitting executable code. Validation takes O(B + I + O) time and O(B) auxiliary
space for B blocks, I source encodings and O semantic operations. Reconstruction
uses O(B + I + O) time and space and follows original edges rather than sorting
guest PCs; merged chains can cross backward in the address space.

The x86 and AArch64 host bridges carry an append-only absolute wrapping
retirement counter. A completed block increments it in O(1) time without
changing guest registers or flags. Successful early exits commit explicitly;
fault/deoptimization exits leave the current instruction uncounted. A native
CALL commits only after its return-address push succeeds and transfers the
count through the interpreted callee. Verification restores the original count
before replay and compares the resulting retirement count.

A pending native I/O exit is captured after its instruction has retired.
Delivery and input completion consume that existing state without another
retirement. `run_retirement_budget` uses this counter to bound a turn, including
its native regions, and the VM runtime uses such turns to schedule several
software vCPUs.

Software-x86 records `RAXX8609` and `RAXX8610` append the issued input port and
preserve the NMI block flag. `RAXX8610` also requires the PC I/O APIC binding.
On resume the VMM dispatches issued port reads and writes before polling host
input or entering any CPU. Dispatch leaves the scheduling cursor and retirement
count in place. Each additional `REP INS` or `REP OUTS` element issues its own
request during ordinary execution. A saved output to ACPI S5 shuts the machine
down at that boundary.

Writes use the existing deferred `IoOut` record. Machine restore admits one
pending port transaction per vCPU and accepts output widths of 1, 2, or 4 bytes.
The VMM clears the saved write after device acceptance. A failed acquisition of
either the legacy PIC or UART lock leaves the UART and the pending write intact.

Older records can recover the port from a queued JIT input exit whose width and
count match the pending destination. Machine restore rejects a pending input
with no recoverable port. Standalone context import still permits explicit
completion by the caller. A base-only snapshot cannot capture or replace a live
VM with issued software-x86 port I/O.

## Immutable resource section

Section 15 uses schema 1 and follows sections 11/13/14 when present. It precedes
PCI, physical-memory, storage-media and RAM payloads. Its little-endian payload
has no padding:

| Field | Bytes |
| --- | ---: |
| Tag `RAXRES01` | 8 |
| Unique resource count | 4 |
| Each table row: kind, logical byte length, SHA-256, compressed byte length | 4 + 8 + 32 + 8 |
| Resource frames in table order | Explicit lengths |

x86 machines use kinds 1 and 2. Kind 1 identifies a complete boot CD medium.
Kind 2 carries immutable PC checkpoint byte images copied into mutable device
owners before publication (see
[PC device checkpoints](pc-machine-checkpoint/README.md)). Kinds 3 to 6 carry
GSC state, GSC AP flash, S5L8900 state and S5L8900 NAND. A present empty medium
differs from an absent binding. Keys are strictly ordered and unique.

The format admits at most 1024 resources and 68,719,476,736 logical bytes in
aggregate. Each medium uses exactly one regular Zstandard frame with at most
8,388,608 bytes of decoder history. Full decompressed length and SHA-256 must match before any binding is
published. Truncated, concatenated, skippable, trailing, duplicate and unordered
frames or table rows reject. Required-section aliases and extraction through
the base-only snapshot API also reject.

Reported RAM, storage media and immutable resources together must fit within
68,719,476,736 bytes, including projection-only bundles without a physical-memory
section. The resource table is checked against the remaining budget before
reading compressed payloads. Full physical backing retains its existing
separate limit accounting for RAM padding.

Restoration verifies that the resource dictionary equals the union of all CPU
and PC device references. A machine-only dictionary can use its public CPU and
PC ownership records without an opaque CPU context section; native producers
still require their complete private graph. Missing and unreferenced media reject before changing live CPUs,
RAM or devices. Verified media are shared through `Arc` across restored CPUs.
Existing immutable bindings can be retained during map reconstruction without
copying or recompressing them.

With C CPUs, P total CPU/observation bytes, R unique resources and M unique
resource bytes, framing and compression take O(P + M + R log R) time and
O(P + M + R) space, excluding guest RAM and compression workspace. Source
identity capture currently hashes each CPU's attached medium; when all C CPUs
share one medium, that adds O(CM) hashing work. Decoder history is bounded
independently of M.

## Publication and compatibility

Software x86 prepares replacement CPUs offside over the target's admitted
bindings. Resource lookup, profile validation, context decoding and replacement
allocation complete before publication. VMM capture also retains the existing
execution/controller, clock, physical-memory and PCI components.

The C API writes format 7 for both system and user x86 engines. It keeps the
public and legacy emulator images, adds the producer-kind/length/backend record,
then a u64 resource-section length and complete resource bytes before region
records. Zero resource length means no immutable media. Restore constructs a
candidate CPU and memory map before replacing the engine. Format 1/2 inputs
retain their original projection-only semantics; omitted private state cannot
be reconstructed. Earlier libraries cannot read format 7.

Map/unmap/protect reconstruction preserves full backend state. Architectural
reset retains ISA and BIOS configuration but clears architectural execution
state. The public `rax_emu_icount` starts at zero after context restoration;
the backend's raw count is retained through a separate observation origin.

## Assumptions and verification

| ID | Assumption and dependent result | Stress test or falsification probe |
| --- | --- | --- |
| X1 | Media identity depends on full content rather than the original host path | Read an unread CD sector in a fresh CLI process after removing the original ISO path |
| X2 | Only derived host caches may be discarded | Import over a populated target decode cache and resume native I/O and partial instruction frontiers |
| X3 | External bindings belong to the target | Restore over distinct RAM/controllers; reject mismatched binding modes before changing target state |
| X4 | Per-CPU transport does not prove SMP execution | Require separate VMM secondary-startup, scheduling and IPI workloads |

The owning regressions exercise pending register and forward/backward REP input,
XCR0, profile rollback, TLS, syscall traps, BIOS disk and memory services,
buffered memory records, relative timer phase, malformed contexts/resources,
and fresh VMM file continuation for 1/2/4 actual software CPUs. The file tests
explicitly step each CPU; the SMP proof obligation remains separate.

`tools/vm/checkpoint/x86_context_oracle.py` compares QEMU and RAX guest output and
restores one actual file without the source ISO path. The retained predecessor
emits `S` uninterrupted and `F` after restore. The corrected path must emit `S`
in both processes. `tools/vm/checkpoint/x86_context_capi.py` exercises guest
XSETBV/XGETBV through an actual exported library in 32- and 64-bit modes,
including map reconstruction and the documented public counter origin.

The audit ledger records final executed counts, failed fixture attempts and
host coverage. Translated x86 tests do not establish physical Intel HVF
behavior. Native VSIB execution requires a suitable host and cannot be inferred
from a preserved restart field.

## Remaining full-audit requirements

The other backends have [their own contexts](backend-contexts.md). The VM runtime
parks all vCPUs before a checkpoint, starts secondary CPUs through INIT and SIPI,
and bounds JIT turns by retirement. If a KVM or HVF restore fails late, the VM
rolls its CPUs, shared state and RAM back.

The remaining A32 admission controls and MMIO and interrupt validation of Intel
HVF on bare-metal Intel macOS are still open. Preparing software x86 replacements
does not by itself establish complete VM transactions.
