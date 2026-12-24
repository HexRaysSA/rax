[← Documentation home](../../../README.md)

# Native Intel control read shadows on public state import

The public system-register importer wrote guest CR0/CR4 while leaving their
read shadows at constructor defaults (`0x20` and zero). The
[22-case SDK matrix](ram-entry-controls.md) reproduces the native RAX failed-entry
boundary once native MSR bindings are installed. All five variants with full
CR0/CR4 shadows then execute the RAM control to HLT; changing only masks or the
write API does not do so.

The [importer](../../../crates/backend/src/hvf/x86_64/native/registers/convert.rs) now writes the supplied
logical CR0 and CR4 to their full SDK read-shadow fields before writing the
guest control-register fields. The existing error path prohibits further CPU
use if any SDK state write fails. This is constant work and storage. No private
record schema changes: the existing VMCS bank already saves both shadow fields,
and raw checkpoint restore continues to restore that bank.

The [public API regression](../../../tests/suites/backend/hvf_intel_owner/native_msr.rs)
imports reset, long-mode, protected-mode and repeated long-mode control values
through the actual backend/owner thread with SDK storage supplied by the test
executable. It requires each shadow to equal the imported value, including
cleared bits after a mode change. It does not execute a guest. The original
converter fails its first CR0 assertion (`0x20` versus `0x60000010`); the corrected
converter passes the focused regression. The complete owner binary passes all
60 tests, with no failures, ignored tests or name filters, including raw bank
restore, rollback and 1/2/4-CPU checkpoint-file transactions. Source inputs stay
unchanged throughout that run. Clippy and the two changed Rust files' formatting
checks also pass. The owned build cache was removed afterward.

The 130-case actual RAX consumer also compiles, links and passes entitlement
signature verification using the corrected library. That local check runs on
Apple Silicon and executes zero native Intel guest cases. Its first direct
link attempt omitted the host dependency search path; adding the same host
and target paths used by the production driver corrected that tooling error.
The temporary consumer compiler directory was removed after verification.

| ID | Assumption | Dependent result | Stress test / falsification probe | Status |
|---|---|---|---|---|
| A1 | The failing RAX RAM control is attributable to stale control read shadows | Native RAX entry correction | Reproduce the failed-entry reason in the SDK matrix; compare full-shadow and mask/API-only variants; rerun the actual RAX consumer | Confirmed through native RAM/MMIO entry in run 41992554080; later private capture fails independently |
| A2 | Updating the two fields preserves raw checkpoint and owner behavior | State-transfer compatibility | Run the complete owner binary, including private bank restoration, rollback, debug/session state and 1/2/4-CPU file transactions | Confirmed within all 60 SDK-model owner tests. Native continuation later passed in [run 42006230493](native-checkpoint-pass.md) |

High impact: raw SDK CR4/EFER normalization remains visible in the positive
observations, so this correction does not establish every architectural
control-register transition, MSR policy or public-state projection. Medium
impact: the hosted Intel system is a hypervisor guest; bare-metal Intel behavior
is not established. The four full audit findings remain open.

The later actual RAX run passes 118 native cases and then fails its first private
PAT checkpoint because the SDK has changed the producer's control-register
masks. The [mask-policy record](control-mask-policy.md) retains that separate
failure and the constructor correction. It does not qualify a full native run.

## Guest-visible control-register readback

The [Intel SDM](../../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf),
combined revision 086, volume 3C, §26.6.6 specifies that
guest CR0/CR4 reads take masked bits from the VMCS read shadow and unmasked
bits from the backing register. RAX applies `(backing & !mask) | (shadow &
mask)` in both the live state API and new public checkpoint projections.
This costs constant time and space per vCPU. The private checkpoint continues
to save and restore the full VMCS bank. Pending instruction admission uses
the backing controls that governed execution at the exit.

The wire layout is shared with prior producers. Admission reconstructs both
complete public CR0/CR4 pairs from the saved VMCS bank and accepts an exact
match to either the guest-visible pair or the historical backing pair. The
rest of the public and emulator records must also match. A restored historical
checkpoint reports guest-visible values on the next live read or capture.
Older readers can reject new checkpoints when the two pairs differ.

| Assumption | Dependent result | Falsification probe |
|---|---|---|
| The SDK exposes the read shadow and mask applied to guest reads | Live and saved CR0/CR4 | Compare both projected registers directly with guest `MOV` reads across a pending port output and fresh native restore. |
| Raw VMCS controls govern the saved instruction boundary | Pending vector I/O admission | Set CR4.OSXSAVE on only one side of the mask in each direction. Require admission to follow the backing register. |
| Earlier producers exported the full backing pair | Historical checkpoint compatibility | Reproduce the historical wire record, admit it against its exact public state, and reject a pair mixing distinctly different raw and guest-visible values. |

The earlier hosted SDK probe observed guest CR0.NE clear with the backing bit
set. The raw register bank still determines execution behavior. Emulation
of guest writes to masked control bits and legacy x87 IRQ13 delivery remain
high-impact limits. Physical Intel validation remains open.
[SDK probe and raw observations](../hvf-intel-sdk/README.md)

### Hosted Intel readback validation

The portable regression reproduced the backing-pair mismatch on the parent
implementation. All 130 selected portable tests and the full 111-case Intel
SDK-model owner suite passed with the correction. The owner test verifies
the raw backing values and shadows after destroying the source VM, restoring
into a fresh SDK owner, and capturing again.

The initial [hosted run](https://github.com/HexRaysSA/rax/actions/runs/46267681433)
reached the pending output and exposed a probe-order error. The live API
requires acknowledgment before a read. The corrected probe captures the
still-pending checkpoint, acknowledges the output, and compares both live
control registers with the values left by the original guest `MOV`
instructions. It then destroys the source CPU, VM, and RAM, restores the
pending output into fresh owners, acknowledges it, and compares with the
second set of guest `MOV` results.

Both cases passed in [hosted run 46268695111](https://github.com/HexRaysSA/rax/actions/runs/46268695111)
at `618c2e78dc6f` on virtualized Intel macOS 15.7.9 (24G830), SDK 15.5.
Values agreed at capture, after acknowledgment, and after resumed execution.

| Guest CR0.NE | Guest CR0 | Guest CR4 |
|---|---|---|
| Clear | `0x80010013` | `0x2220` |
| Set | `0x80010033` | `0x2220` |

The build and execution archives matched their published SHA-256 digests.
All 5,019 engine and 39 consumer input hashes matched the recorded source
commit. The execution report referenced the same signed x86-64 binary as the
build report, and independent signature and Hypervisor entitlement checks
passed. Bare-metal Intel macOS and writes to masked control bits remain open.
