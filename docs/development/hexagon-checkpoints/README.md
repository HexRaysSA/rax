[← Documentation home](../../../README.md)

# Hexagon private checkpoints

Hexagon public registers show the packet-entry image while work is pending;
they omit the emulator instruction total, local reservations, forwarding, queued input/output and
deferred RAM writes. Three actual parent VMM-file regressions observed counter
reset, discarded input completion and lost modeled LL/SC rights. A controlled
local reversal of the C writer reproduced three exported-ABI state losses.
The intended writer was restored exactly before final validation.
[qualification.json](qualification.json) records the results and source hashes.
It names the raw evidence and reversal files, which are kept outside the
repository.

Producer kind 9 (`RAXHX006` through `RAXHX010` for flat guests) retains
represented working and packet-entry
registers, pending packet/input, deferred stores, undelivered outputs, finished
state, GPR/predicate/HVX forwarding, temporary/gather state, profile, packet
counter, FP trap phase and any live reservation. A pending duplex slot keeps
its original word and decodes against the admitted ISA at resume. Target ISA
and byte order must
match; private/public registers and phase/cursor/index/range invariants are
checked before publication. Retained duplex parse bits must classify a duplex
word; all three normal-word parse values reject before target mutation. An
adversarial public-API probe observed acceptance before this extra guard.
Target memory ownership is retained. Idle PC/register overlays preserve private
state. During a pending packet, identical-state and same-public-PC retries
are no-ops; destructive register or PC changes reject before mutation. These
non-reset paths also preserve restored reservations in the C API.

The scalar forwarding history stores one entry per ordinary instruction,
including canceled and predicate-only instructions. Constant extenders do not
take an entry. Each byte identifies R0 through R31 or holds `0xff` for an
instruction with no eligible scalar destination. The history excludes address
writeback and pair destinations. The reader accepts `RAXHX001` records at
packet boundaries and when no normal word remains to issue. It rejects a
legacy suspended prefix with missing instruction positions or ambiguous
multiple writes before publication.

The guest-visible PKTCOUNT value lives in C19:18. It counts only enabled,
exception-free packets. The emulator's separate instruction total remains
in the private image. With an explicit User permission or an outstanding
PKTCOUNT write, `RAXHX009` (flat) and `RAXHM008` (HVM) prefix the
`RAXHX006` or `RAXHM005` body with two bytes. The first byte contains
DIAG pending in bit 0, PKTCOUNT write pending in bit 1 and the User
permission in bits 3:2 (0 default, 1 deny, 2 grant). Bits 7:4 are zero.
The second byte holds the effective FP mask or `0xff` for the USR value.

DIAG and PKTCOUNT cannot both own slot 3. The reader rechecks the issued
instruction and the device phase and reconstructs the pending half-writes
from the saved packet-entry GPRs. The working counter must still equal
the entry value. Older records default to the board permission and reject
a counter already changed in the middle of a packet.

The integer processor cycle and Qtimer counts live in C15:14 and C31:30.
A clock grant override or a nonzero phase correction selects `RAXHX010`
(flat) or `RAXHM009` (HVM). Two bytes precede the PKTCOUNT and FP bytes
described above. The first uses bits 1:0 for UPCYCLE permission and bits
3:2 for UTIMER permission with the same encoding. Bits 7:4 must be zero.
The second is a correction from 0 to 124 in units of 1/125 Qtimer tick.
The fraction at replay is `(4 × UPCYCLE + correction) mod 125` in these
units. A 64-bit cycle wrap adds 89 modulo 125 to the correction. Older
images use the board grants and zero correction. Clock values cannot
change between entry and completion of a suspended packet.

With the default permissions and zero phase correction, a DIAG instruction
sharing a suspended packet with a device transfer
uses `RAXHX008` (flat) or `RAXHM007` (HVM). The byte after the tag holds
the effective FP mask described below, or `0xff` when it agrees with USR.
The remaining payload retains the complete admitted words even when
only device completion is pending. The reader rechecks packet grouping,
the issue cursor and the DIAG operands without fetching modified code.
The receiving thread sends the packet-entry values once at retirement.
Observer channels, queued host events and ETM permission stay with the
host session. At the next packet boundary the writer returns to the
ordinary format.

`RAXHX007` and `RAXHM006` are emitted only while the effective FP trap
enables differ from the packet-entry USR. After the eight-byte tag, one
byte holds the effective mask in bits 4 through 0, corresponding to USR
bits 29 through 25. The remaining bytes have the original `RAXHX006` or
`RAXHM005` layout. Reserved bits and redundant masks are rejected. A
suspended transfer can have a different working USR, so the comparison
uses the last retired state. The earlier tags and full register-only
restores start with the visible enables active. An idle register overlay
preserves the mask unless the host explicitly changes the enable bits.

`RAXHX006` adds a count of pending scatter-accumulate elements at the end of
the write log. Each carries an aligned address and a 2-byte or 4-byte addend.
The addition uses live RAM under the shared allocation lock after queued
outputs are acknowledged. A second CPU can therefore modify the target
during suspension without losing an update. Earlier images retain ordinary
store semantics for their entire write log.

`RAXHX005` retains all admitted words when a normal word remains to issue.
The reader checks the packet shape, cursor, forwarded vector inputs and
selected new-value store source against those words before publication.
Resuming uses this image even if guest code changes. A forwarded VMEM
load is read once and its saved bytes survive changes to RAM. Older images
lack the word image and fail admission when any normal word remains to
issue. They can still represent pending final inputs, retained duplex
slots and undelivered outputs subject to the other checks.

`RAXHX003` introduced the pending floating-point instruction marker. Earlier
suspended images are rejected if enabled sticky flags make that marker
ambiguous. `RAXHX004` adds a 4-byte or 8-byte reservation size. Readers reject
an older image with a live reservation because its address alone cannot
determine the size. An unaligned, unmapped, unreadable or MMIO reservation
also rejects before publication. Locked accesses execute last in slot 0
and cannot share a packet with an MMIO instruction. There is no separate
speculative reservation to restore on a packet fault.

The publication permit installs the saved physical reservation after RAM
restoration. CPU stores, tracked host writes and aliased memory views share
allocation locks and invalidate every overlapping reservation. Even an
identical write counts. A neighboring store outside the reserved bytes
leaves the right intact. Raw untracked mmap writes require coordination
by the embedding application.

CPU preparation is detached. Capture and guest entry reject before a matching
RAM publication permit is committed; cancellation and foreign scopes do not
enable execution or change the live CPU. A malformed or missing final CPU
record rejects before any CPU or RAM changes. Deferred stores remain private
until the packet's remaining outputs have been returned and the next step
commits. A previously returned CPU output counts as delivered under the
existing interface and is not replayed.

The C API writes format 10 with this producer, after preparing/copying the
complete offside memory image. Raw packet counts survive; public
`rax_emu_icount` restarts at zero. Mapping changes retain a live reservation
only when the entire reserved range keeps the same physical backing and
the original monitor still holds it at publication. A map
that cannot bind pending RAM rejects before replacing the engine. Legacy VMM
files without private sections and C formats 1/2 retain projection-only
semantics and cannot reconstruct omitted state.

| Resource | Bound |
| --- | ---: |
| Private record including tag | 16 MiB |
| Deferred store entries | 4,096 |
| Bytes in one deferred store | 65,536 |
| Undelivered MMIO outputs | 16 |
| Bytes in one MMIO output | 4 |
| Scalar forwarding positions | 4 |
| Guest words in a packet | 4 |

Collection bounds precede decoded allocation; aggregate payload and RAM ranges
are admitted separately. For C CPUs, B encoded bytes and N collection entries,
framing/decode and collection transfer take O(C+B+N) time and O(B+N)
auxiliary space, excluding address-map admission. Reservation/store admission
also incurs memory-map lookup and region-visitation costs. RAM transfer moves
O(R) bytes, with mapping costs separate. These are algorithmic bounds.

The original checkpoint qualification recorded 25 passing focused tests. Basic counter and exact-image preservation covers
ten ISA variants times both byte orders. V68 little-endian packet tests cover
buffered GPR/HVX results, mutable-code duplex resume, returned output
conservation, deferred RAM and cancellation. Actual 1/2/4-CPU files retain
counts, pending input and disjoint local reservations. The complete owning
machine binary passed 175 tests, and the complete SMIR lift binary passed 313.
The complete root library passed 11,643 with zero failures and 35 ignored;
the C API passed 239. The selected signed Apple Silicon native-file case passed
1/2/4-CPU scenarios. Fresh C/C++ passed 19 programs and seven ABI compilation
checks. Workspace formatting, all-target check/build and Clippy passed.
Doctests executed zero examples with five ignored.

| ID | Assumption and dependent result | Falsification probe | Qualification |
| --- | --- | --- | --- |
| HX1 | Counters require private bytes | Actual files and C restore | Parent/reversal failures and repaired continuation |
| HX2 | Read completion/forwarding is pending packet state | Complete saved input without another read or early GPR commit | File/unit/C ABI cases passed |
| HX3 | Checkpoints retain modeled local rights; maps may invalidate them | LL/save/restore/SC and reserved-range removal/readdition | The original qualification covered disjoint addresses. Current packet tests also exercise competing writers |
| HX4 | Pending duplex decoding uses its original word | Modify code after slot1 suspends | Original slot0 resumed |
| HX5 | RAM/output/forwarding have distinct publication phases | Return one output, preserve the remainder and deferred RAM/HVX state | Passed |
| HX6 | Admission is bounded and detached | Oversized field counts, cancellation/foreign scope, corrupt final CPU, legacy input | Passed |

| Impact | Remaining boundary |
| --- | --- |
| High | All four original full findings remain open, including native in-flight/IRQ/clock/replay, SMP and physical Intel requirements |
| High | Untracked raw aliases and physical Hexagon execution remain outside the software monitor tests |
| High | Existing unsupported ordered MMIO write/read packets are not enabled by this checkpoint work |

Since December 2026, V65 and later support packets that write to a device in
slot 1 and read from a device in slot 0. A checkpoint after the write retains
the pending input. See
[Packet issue slots](../../architecture/hexagon/README.md#packet-issue-slots).

Instruction words were checked with the installed LLVM 23 Hexagon assembler;
state-preservation expectations compare actual modeled execution and
file/exported-C continuation. No physical Hexagon qualification was performed.
The full ignored native CPU-profile module was not rerun, and its independent
streaming FPSR reentry failure remains unresolved. No physical Intel execution
or Intel cross-target compilation is claimed.
