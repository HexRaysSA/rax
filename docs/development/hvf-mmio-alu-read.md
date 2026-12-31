# Scalar ALU reads from MMIO

[Scalar guest TF completion](hvf-mmio-guest-debug/README.md) supersedes the historical TF limit recorded below; other debug profiles remain open.

Intel HVF now accepts device-read operands for ADD, ADC, SUB, SBB, AND, OR, XOR,
CMP and TEST. Previously the planner rejected these instructions even when the
EPT exit described an ordinary read. The four baseline positive groups failed
with `unsupported MMIO instruction operands or effects`.

The planner captures the operand width, other source value, incoming flags,
destination register part and instruction length. It validates the complete
metadata and guest address before returning an ordinary `MmioRead`. The reply
then determines the arithmetic result and flags. Register-result operations
publish the captured destination; CMP/TEST publish flags without a GPR write.
Neither operation writes the device. Memory-destination arithmetic retains its
separate RMW path.

Widths are 1, 2, 4 and 8 bytes. High-byte and 16-bit destinations preserve the
other register bits; dword destinations zero extend. ADC/SBB use the captured
carry/borrow. Immediate CMP/TEST operands retain the decoder's architectural
extension. Completion publishes register/flags before instruction retirement,
which clears RF and uses the existing interrupt-shadow handling. Exact reply
width is required before any publication. The existing completion error latch
continues to prevent later execution and duplicate publication after an SDK
failure; complete recovery/private checkpoint representation remains open.

The independent corpus executes 721 unique encodings with four memory values
and two incoming flag states: 5,768 QEMU 11.1.2 TCG instructions. Each records all
16 GPRs, unchanged memory, and before/after RFLAGS. Only AF for logical/test
instructions is excluded as ISA-undefined. The product comparison uses the
actual metadata planner and InputState completion with an MMIO-hole operand,
including RF1 at the emulated EPT frontier and RF0 after retirement. No product
helper generates expected instruction results.

The owning tests also cover operand order, sign extension, delayed carry,
partial registers, qword signed-overflow boundaries, flags-only publication,
duplicate/overlapping completion, short replies and every SDK publication
failure stage. Unit cases establish 16/32-bit code-mode admission; independent
instruction-record comparison is long-mode evidence. Full legacy/native debug,
exception and device profiles retain their separate requirements.

The immutable fixture is `tests/fixtures/hvf/mmio-alu-read-v1`. Its manifest
records framing, producer/tool hashes and actual reference commands. Reproduction
uses a new output directory and automatically removes compiled guest/consumer
artifacts:

```sh
cargo +stable build --locked -p rax-backend -p rax-model-x86_64 \
  --features rax-backend/guest-x86_64 --lib
python3 -B tools/backend/hvf/mmio_alu_oracle.py \
  --out /path/to/new-evidence-directory --llvm-bin /path/to/llvm/bin \
  --product-rlib target/debug/librax_backend.rlib
cargo +stable test --locked --no-default-features \
  --features guest-arm,guest-x86_64,x86_64-suite,smir-jit,hvf --test hvf_mmio
```

`--capture` requires an absent fixture and refuses to overwrite retained data.
The qualification JSON records the current 65 selected tests, fresh product
comparison, Arm-host checks, Intel macOS target compile check, Clippy and format
results. Cross-compilation and QEMU RAM instructions do not establish physical
Intel VMX exits or actual device delivery.

Primary semantics are the retained Intel SDM revision 086 instruction entries,
including CMP Vol.2A 3-179–3-180 and TEST Vol.2B 4-713–4-714. The qualification
includes source hashes, assumption probes and explicit plane/coverage limits.

The Intel mapper and RAM classifier now leave out device windows and backing
padding; see [memory layout](hvf-memory-layout.md). The
[native context record](hvf-native-context.md) saves the private CPU state.
Remaining high-impact work includes physical Intel execution, remaining
atomic/string/vector/segment/APX profiles, exception completion,
IRQ/controller coherence and failure recovery. The original A32-FP/C-STATE/C-SMP/C-HVF
objective remains incomplete.

## Memory-source POPCNT

Intel HVF admits translated 2-, 4- and 8-byte POPCNT reads. A pending read
captures the destination and the incoming flags. The exact-width reply
supplies the count. Completion clears CF, PF, AF, SF and OF, and sets ZF
exactly when the source is zero. A 16-bit result preserves the upper register
bits and a 32-bit result zero extends. Completion uses constant time and
space for the supported widths. [Intel SDM Volume 2B, POPCNT](https://cdrdv2-public.intel.com/774492/325383-sdm-vol-2abcd.pdf)

The parent rejected the legal operand as unsupported. The portable regression
checks the requested width, the serialized pending operation, exact register
and flag results and one retirement. A separate 960-case reference on physical
Intel executed native memory-source POPCNT over five input values and all 64
combinations of the six status flags at each width. The Intel macOS workflow
also exposes a `popcnt` profile with direct and source-free restored reads.

The hosted Intel macOS 15.7.9 run with SDK 15.5 executed all 12 cases on
`a1c320246a8e5ad5da3039f245b43886bbbdd7ce`. All six width/value pairs
completed both directly and after restoring into a fresh native CPU. The
runner reported `hypervisor_guest=1`. The downloaded artifact matched its
published SHA-256, and all 4,783 recorded engine inputs and ten consumer and
tool inputs matched the tested Git tree. Bare-metal Intel macOS execution,
compatibility-mode device exits and broader interrupt profiles remain open.
[Native workflow run 44428586669](https://github.com/HexRaysSA/rax/actions/runs/44428586669)

| Assumption | Stress test and falsification probe |
| --- | --- |
| The captured device reply supplies the full source at its encoded width. | Exercise zero and nonzero replies at all three widths. A register-source value, extra device access, wrong partial write or changed control flag falsifies the contract. |
| A pending POPCNT resumes at the same instruction frontier. | Serialize the pending read, restore it, complete the reply and require one retirement. The native profile additionally requires the following guest marker and HLT. |

## Memory-source BSF and BSR

Intel HVF accepts translated 2-, 4- and 8-byte reads for `0F BC /r` (BSF)
and `0F BD /r` (BSR). BSF returns the lowest set-bit index and BSR returns
the highest set-bit index. The pending read accepts exactly the decoded byte
width before updating any guest state. A nonzero 16-bit source produces a
partial register write. A nonzero 32-bit source zero-extends the written
index in 64-bit mode. For a zero source, completion sets ZF and keeps the
entire captured destination by issuing no register write. For a nonzero source
it clears ZF. RAX preserves the prior value of the other flags that Intel
leaves undefined. These choices match the direct software executor, and the
result calculation takes constant time and space for the admitted widths.
[Intel SDM Volume 2A, BSF and BSR, pp. 3-125 to 3-128](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

Before the change, the portable test reached the decoded MMIO frontier and
failed with `unsupported MMIO instruction operands or effects`. The independent
Linux oracle executed 1,536 RAM-operand cases on a physical Intel Xeon
E5-1650 v3 (Haswell). It varied two instructions, three widths, four source
patterns and all 64 initial arithmetic-flag combinations. It compared the
destination for nonzero sources, ZF for every source and preserved DF. All
384 zero-source observations retained the full destination on that CPU.
The portable tests also cover 16- and 32-bit instruction modes, operand-size
overrides, short replies and pending-checkpoint admission. The `bit-scan`
native profile runs 36 long-mode MMIO cases, including restoration of the
pending read into a fresh native vCPU. Each case checks that the guest
continues through a following register marker and HLT.

Hosted Intel macOS 15.7.9 (24G830), SDK 15.5, executed all 36 cases on
`f837b851703e09ba10fb0d1e2be9f405659d253c`. All 18 instruction, width and
value combinations passed both directly and after restoration. The runner
reported `hypervisor_guest=1`. The execution artifact matched its published
SHA-256, and all 4,786 engine inputs and 11 consumer and tool inputs matched
the tested Git tree.
[Native workflow run 44437835424](https://github.com/HexRaysSA/rax/actions/runs/44437835424)

| ID | Assumption and dependent result | Falsification probe | Status |
| --- | --- | --- | --- |
| B1 | The device reply is the entire source operand. The translated EPT record and decoded width supply its identity. | Test zero, the top bit, and mixed bits at every width. Reject mismatched direction, short replies, and register-only forms. | Confirmed in the portable MMIO tests. |
| B2 | Leaving the undefined zero-source destination unchanged is the selected RAX behavior. | Complete a zero reply with a nonzero upper half and require no destination write. Compare the defined flags against the physical CPU without including its undefined outputs in the comparison mask. | Confirmed for RAX. The Linux observations are host-specific. |
| B3 | Pending records retain the scan direction and instruction length. | Serialize both operations, restore, and require the expected result, flag transition and exactly one retirement. | Confirmed in the portable tests. |

## F3-prefixed BSF and BSR aliases

For `F3 0F BC /r` and `F3 0F BD /r`, the Intel vCPU owner measures how
its processor executes each encoding. The register-only probe uses a
nonzero value with both extreme bits set. The count instructions produce
zero and set ZF for that value. The legacy scans clear ZF. The two bits
are recorded independently and select the MMIO completion operation.
This probe is separate from the CPUID feature words exposed to the guest.
Intel documents processors that execute TZCNT while its CPUID bit is clear.
[Intel 8th and 9th Generation Core Specification Update, CFL010](https://cdrdv2-public.intel.com/337346/337346_008.pdf)

On a processor executing the count form, TZCNT and LZCNT work over the
decoded 16-, 32- or 64-bit operand and return that width for a zero source.
They set CF for a zero source and ZF for a zero result. RAX retains the
incoming values of the undefined flags. A legacy scan uses the BSF or BSR
contract above. The pending descriptor records the resolved operation before
the device reply and restores that operation without probing again. New
descriptor variants follow the existing variants in the serialized enum.
Planning and completing the count use constant time and space beyond
the existing decode and address validation.
[Intel SDM Vol. 2A pp. 3-634–635 and Vol. 2B pp. 4-723–724](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

The baseline decoded the instruction, then rejected the read as unsupported.
A physical Intel Xeon E5-1650 v3 passed 1,920 RAM cases spanning the two
instructions, three widths, five source values and every initial combination
of the six arithmetic flags. KVM guests on the same processor executed both
count instructions with their guest CPUID feature bits either set or clear.
QEMU 11.1.2's `core2duo` and `max` profiles independently distinguished the
two legacy scan results from the count results. The native `bit-count` profile
compares each translated device read with the same instruction and input in
RAM. It checks 48 device completions, including 24 after restoration into a
fresh native vCPU.

Hosted Intel macOS 15.7.9 (24G830), SDK 15.5, executed both count forms and
passed all 48 device cases on `ce9e6ed8038934224917f1ee99b40f9dbe120723`.
The runner reported `hypervisor_guest=1`. The execution artifact matched its
published SHA-256, and all 4,786 engine inputs and 11 consumer and tool inputs
matched the tested Git tree. The legacy fallbacks were exercised in the
portable tests and the QEMU profile control.
[Native workflow run 44441741303](https://github.com/HexRaysSA/rax/actions/runs/44441741303)

| ID | Assumption and dependent result | Falsification probe |
| --- | --- | --- |
| C1 | The native owner and its HVF guest execute the same F3 encoding. | Compare each MMIO result and defined flags to the same instruction operating on guest RAM, including the source that distinguishes ZF. |
| C2 | Both count features can be selected independently. | Test all four combinations in the portable planner. A zero source distinguishes a count equal to the width from a scan with no destination write. |
| C3 | The saved descriptor contains the operation selected at the device-read frontier. | Serialize and restore the read before applying the reply, then verify exact width, destination, flags and single retirement. |

High impact. Native compatibility-mode exits, bare-metal Intel macOS, wider
interrupt coherence and the broader guest CPUID policy remain open.

## Scalar SCAS

Intel HVF accepts one translated 1-, 2-, 4- or 8-byte read for scalar SCAS.
Completion compares the selected accumulator width with the reply and
updates CF, PF, AF, ZF, SF and OF. DF selects whether the index advances or
retreats by the operand size. The guest address size controls index wrapping
and the 32-bit index write zero-extends in 64-bit mode. RAX and RCX retain
their values. A pending read records the accumulator, index, flags and
instruction length. Restore checks the captured CPU boundary before allowing
the reply. The completion uses constant time and auxiliary storage.
[Intel SDM Volume 2, SCAS](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

The two owning regressions failed on the parent because the MMIO planner
rejected the scalar instruction. All 118 portable MMIO tests and 16 workflow
checks passed at `746a89486`. An x86-64 userspace reference under Rosetta
confirmed the defined flags and index movement for ten RAM-operand cases.
Those cases covered all operand widths, both directions, and the
address-size override.

Hosted Intel macOS 15.7.9 (24G830), SDK 15.5, passed all 22 string-MMIO
cases at `746a89486e864d0d3ca3fe76de990fbb2f6ec734`. Five scalar SCAS
cases ran directly and the same five ran after restoration into a fresh
vCPU. Each case verified its device reply and the following guest marker.
The runner reported an untranslated GenuineIntel process and
`hypervisor_guest=1`. The execution archive matched its published SHA-256.
All 4,884 engine inputs and 17 consumer and runner inputs matched the
tested Git tree. [Hosted Intel run](https://github.com/HexRaysSA/rax/actions/runs/44777966388/job/136432769442)

| Assumption | Falsification probe |
| --- | --- |
| The device reply is the complete right-hand operand. | Compare all four operand widths to RAM-operand observations. An index or arithmetic flag mismatch falsifies the operand or width selection. |
| The restored read still refers to the saved scalar instruction boundary. | Restore into a fresh CPU and check the index, count, accumulator and flags before completion. Require one device access, one retirement and the following guest marker. |

Repeated SCAS is described in [its own section](#device-read-continuation). It
preserves the original comparison flags across the whole repeat instruction so a
later fault can restart with the specified flags. Bare-metal Intel macOS and
compatibility-mode device exits remain open.

## Repeated SCAS native reference

A reference run at `464886c66559883c6cf9acaad8b29cbcbe3de54c` passed
28 cases on hosted Intel macOS 15.7.9. Six new guest-RAM cases observed the
frame after one repeat iteration for both prefixes. In all six, RIP still
named the instruction, RDI had advanced once, and RCX had decremented once.
The Intel process was untranslated and the runner reported
`hypervisor_guest=1`. The archive SHA-256 and all 4,884 engine inputs and
17 consumer and runner inputs matched. [Hosted Intel reference run](https://github.com/HexRaysSA/rax/actions/runs/44793066710/job/136485480945)

| Prefix | Operand page-fault frame RFLAGS | Guest single-step frame RFLAGS | Monitor-trap RFLAGS | Injected interrupt frame RFLAGS |
| --- | --- | --- | --- | --- |
| REPNE | `0x10053` | `0x10153` | `0x10253` | `0x10253` |
| REPE | `0x10013` | `0x10113` | `0x10213` | `0x10213` |

The arithmetic bits match entry in all four observations per prefix. The
injected interrupt follows a monitor-trap stop after one completed element.
On page-fault retry, the guest mapped the missing leaf and returned through
IRETQ, and the second element produced the terminating arithmetic flags.

| Assumption | Falsification probe |
| --- | --- |
| The flags distinguish entry state from the first completed comparison. | Seed REPNE with arithmetic flags `0x51` and arrange a first compare producing `0x95`. Seed REPE with `0x11` and arrange a first compare producing `0x44`. Read the saved frame flags and the monitor-trap state after one completed element. |

Bare-metal Intel macOS and free-running interrupt timing at a repeat
boundary remain unverified.

### Device-read continuation

Intel HVF completes one translated device read per REPE or REPNE SCAS
element. It decrements the address-sized count, advances or retreats the
index by the operand size, and checks both the new count and ZF from the
comparison. The final element publishes its arithmetic flags and advances
RIP. A continuing element leaves the repeat RIP and entry arithmetic flags
visible with the updated count and index. A detached pending read retains
the repeat condition, count, comparison operands and instruction boundary.
Validation rejects an exhausted or inconsistent saved count. Each element
uses constant time and auxiliary storage apart from the existing decode and
translation checks.
[Intel SDM Volume 2, REP and SCAS](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

The baseline portable planner rejected repeated SCAS. The corrected
sources passed all 120 portable MMIO tests and all 16 workflow checks.
All 99 Intel SDK-model owner tests passed unfiltered under Rosetta.
The 48-case native consumer type-checked, including four widths and
direct and restored device reads across the fault, debug and interrupt
boundaries above.

Hosted Intel macOS 15.7.9 passed all 48 string-MMIO cases at
`f5226139dde9541c7e7433bd2ae7dac4507c568f`. The run added eight
two-element direct or detached device cases and twelve direct or detached
device cases at a fault, guest debug trap, or monitor-trap and injected
interrupt boundary. The arithmetic bits and complete observed RFLAGS
values matched the corresponding RAM observations above. The guest
retried each repaired page fault and completed the next element.
The runner reported an untranslated GenuineIntel process and
`hypervisor_guest=1`. The execution artifact SHA-256
`73962ef0a67d6e9360ed76caf42b03d513495982d100b07d2c6ace805ec7abcd`
and all 4,884 engine and 17 consumer and runner source hashes matched.
[Hosted Intel device execution](https://github.com/HexRaysSA/rax/actions/runs/44811578736/job/136549223944)

| Assumption | Falsification probe |
| --- | --- |
| A continuing element preserves entry arithmetic flags at the tested guest and host boundaries. | Start with status bits distinct from the first compare. Inspect the guest fault, debug and interrupt frames and the host monitor-trap stop after one element. |
| A pending checkpoint identifies the same read and count frontier. | Destroy the source vCPU, restore the pending read in a new vCPU, and require the same next request, flags, count and index. Reject saved zero and mismatched counts. |
| Completion distinguishes exhaustion from a condition mismatch. | Test both ending conditions, four widths, both directions and address-size override in the device path. Verify the following guest marker once. |

Bare-metal Intel macOS, compatibility-mode device exits and free-running
interrupt timing at a repeat boundary remain open.

## XLAT byte-table reads

Intel HVF resolves the implicit address using unsigned `AL` and the
address-size-selected `BX`, `EBX`, or `RBX`. It applies offset wrapping before
the selected segment base, then checks the translated exit address and device
range. A valid exit exposes one byte read. Completion replaces `AL`, preserves
the rest of `RAX` and the arithmetic flags, and advances the saved instruction
once. The existing scalar input record carries the pending byte and destination
through detached restore. Decode and planning use constant auxiliary storage
with the existing 15-byte instruction limit. [Intel SDM, Volume 2D, XLAT](https://cdrdv2-public.intel.com/874247/334569-090-sdm-vol-2d.pdf)

The parent rejected the positive MMIO regression as unsupported. The corrected
portable MMIO, guest-translation, and port-I/O suites passed 156 tests.
QEMU 11.1.2 TCG executed 96 RAM-backed XLAT cases and preserved all observed
registers and flags except the destination byte. The reference sampled six
index bytes, two flag images, and eight encodings, including 32-bit offset
wrap, FS/GS, and ignored repeat prefixes on the selected CPU model. The raw
register stream SHA-256 is
`87664bb97e7c682c3cdf238cb57aa077edf44936d4e5d2aa65f53d67f3ae09b0`.

| Assumption | Falsification probe |
| --- | --- |
| The offset wraps at the selected address size before segmentation. | Exercise 16- and 32-bit wrap, nonzero FS/GS, and a synthetic exit at the wrong address. |
| The device read completes one instruction. | Serialize the pending input, restore it, and check the exact byte width, accumulator, flags, and single retirement. |
| The native guest observes the same result using RAM or a device. | The `string-mmio` profile compares the post-instruction state for RAM, direct device reads, and detached pending reads. |

The unfiltered Intel SDK-model suite passed all 101 cases under Rosetta.
Hosted Intel macOS 15.7.9 with SDK 15.5 passed all 60 guest cases at
`1698d13949302647eeb858480bc34339068246b1`. The host ran an untranslated
Intel process inside a hypervisor. The twelve XLAT cases cover four encodings
with RAM, direct device input, and a detached pending read restored into a
fresh vCPU. The 48 preceding string operations matched the earlier hosted
observations byte for byte. Verification matched both archive digests, the
executable signature and Hypervisor entitlement, 4,917 engine inputs, and
21 consumer and runner inputs. The observation stream SHA-256 is
`939a5af57da96d0176a19d64a62dcb182fe469f8fe1865d12871168655ebd5ae`.
[Hosted Intel guest execution](https://github.com/HexRaysSA/rax/actions/runs/45255192496/job/137975051945)

Bare-metal Intel macOS remains a high-impact qualification gate. The portable
tests cover the 16- and 32-bit address calculations used in compatibility and
legacy modes. Actual XLAT device exits in those code modes remain a separate
Intel HVF qualification gate.

## BMI1 device reads

Intel HVF plans a single 4 B or 8 B device read for ANDN, register-controlled
BEXTR, BLSI, BLSMSK, and BLSR. The pending scalar record stores the destination,
any register source, and entry RFLAGS. The planner requires a read-qualified
EPT exit at the resolved linear and physical addresses. Completion publishes
the destination and RFLAGS and advances RIP once. Direct software execution
and MMIO completion share the operation. Each uses constant time and space
for the supported operand widths. The shared operation preserves undefined
flags deterministically. [Intel SDM, Vol. 2A, VEX encoding and BMI1](https://cdrdv2-public.intel.com/874240/325462-090-sdm-vol-1-2abcd-3abcd-4.pdf)

The parent rejected the first valid ANDN read as unsupported. The full
portable MMIO, x86-64 ISA, and workflow suites passed 191, 28,561, and 16
tests, respectively. The ISA suite reported three ignored tests. QEMU 11.1.2
TCG executed 24 long-mode and four protected-mode RAM cases with zero
differences in the destination and defined flags. The BLSI reference checks
carry clear for zero and set for a nonzero source, matching the SDM operation
and flags table. The QEMU observation stream SHA-256 is
`c69835bbe83b2752863bdb3eed6d83bfcd00729fc1697f187c95d9bfd1a83c7b`.

| Assumption | Falsification probe |
| --- | --- |
| BMI1 updates the destination and the defined flags. | Compare both widths with QEMU RAM execution. Include BEXTR start and length boundaries, zero BLS sources, and signed results. |
| VEX.W and the high bit of VEX.vvvv are ignored for these three-byte VEX encodings outside 64-bit mode. | Vary both bits in 32-bit protected-mode QEMU and in portable 16- and 32-bit planning. |
| The pending descriptor carries the same operation and retirement frontier after restore. | Serialize and strictly decode the pending input, then check the read width, exact register and flag writes, and one RIP advance. The `bmi1` hosted profile exercises 24 direct reads and 24 restores into fresh VM and vCPU owners. |

The Intel macOS consumer cross-built and passed strict signature verification.
Hosted Intel run `45877345239` at `4c83a81d` passed all 48 cases on
virtualized macOS 15.7.9. The observations include 24 direct reads and
24 fresh-owner restores, with 24 reads of each operand width. The two
archive digests and executable signature matched. All 4,954 engine and 32
consumer and runner files matched the pinned revision. The observation
stream SHA-256 is
`3536feeb8860cdbf8299921c78c155afb3097b3f5255f00bdd33c31c65cd4356`.
[Hosted BMI1 profile](https://github.com/HexRaysSA/rax/actions/runs/45877345239)

The original hosted profile uses a 64-bit code segment.

### BMI1 device reads in IA-32e compatibility mode

The `bmi1-compat` profile covers ANDN, BEXTR, BLSI, BLSMSK, and BLSR in
16- and 32-bit code segments. It pairs each code width with both address
widths and exercises all values of VEX.W and the high bit of VEX.vvvv.
Every instruction reads 4 B. EDI starts at `0x18000` so a 16-bit address
selects `0x8000` and a 32-bit address selects `0x18000`. Distinct DS,
FS, and GS base setups place the intended operand at the same device GPA.
[Intel SDM, Volume 2, BMI1 instructions](https://cdrdv2-public.intel.com/671110/325383-sdm-vol-2abcd.pdf)

The profile checks 192 encoding and operand combinations. Each case completes
directly and after restoring the pending read into fresh VM and vCPU owners.
The probe checks the read address and width, exact result and RFLAGS, one
RIP advance at completion, and the guest marker followed by HLT. It records
the mode, encoding controls, restore status, result, RFLAGS and final RIP
for all 384 cases. The regular compatibility profiles use the same
transaction checks.

Independent QEMU 11.1.2 TCG and physical Intel KVM guests executed the same
192 cases from RAM. Their EAX, defined EFLAGS, EDI, and ECX matched in every
case. The 144 raw EFLAGS differences were confined to architecturally
undefined PF and, for BEXTR, SF.

Hosted run 45915053012 at `c239e7347ab34dcdcc4bb86e2c6671dc5ce968d9`
passed 192 direct reads and 192 fresh-owner continuations on virtualized
Intel macOS. The x86-64 process ran without translation. Post-run verification
matched the destination and defined flags for every observation against both
RAM references and checked the final RIP and complete case matrix. The
downloaded executable passed strict signature, slice, and hypervisor
entitlement checks. Both archive digests matched, and all 4,975 engine files
and 32 consumer and runner files matched the pinned revision. The observation
stream SHA-256 is
`9bc01d2b3c1ac5eab75a862b5b1116bbc9020f3ca0219373b8342e3cecca715c`.
Bare-metal Intel macOS and wider MMIO, interrupt, and checkpoint coverage
remain open.
[Hosted BMI1 compatibility profile](https://github.com/HexRaysSA/rax/actions/runs/45915053012)

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| The address-size selection and segment base determine the GPA. | Seed distinct high and low offsets, vary the code and address sizes independently, and require the expected 4 B device read. | High |
| VEX.W and the high bit of VEX.vvvv are ignored in the selected code segments. | Run all four bit combinations for each operation and operand case and compare the result and defined flags to both QEMU and physical Intel KVM RAM execution. | High |
| Restore retains the pending operation and its unretired instruction boundary. | Replace both owners before replying. Require the same pending exit, one RIP advance, exact EAX and RFLAGS, and the guest marker. | High |

### BMI2 bit-selection device reads

Intel HVF completes 32- and 64-bit memory forms of BZHI, PDEP, and PEXT with
one 4 B or 8 B device read. BZHI uses the memory value as its source and the
low byte of the register operand as its index. PDEP and PEXT use the memory
value as a selection mask. BZHI updates CF, ZF, SF, and OF. PDEP and PEXT
preserve RFLAGS. The pending input records the operation, operand width,
destination and source-register value for continuation in a fresh vCPU owner.
[Intel SDM, Volume 2B](https://www.intel.com/content/dam/www/public/us/en/documents/manuals/64-ia-32-architectures-software-developer-vol-2b-manual.pdf)

The baseline rejected all 20 valid portable cases. The fixed path passed
206 portable MMIO tests and 28,561 direct x86 tests. Independent x86 RAM
execution through Rosetta matched 24,576 destination and defined flag
observations. The Intel macOS consumer cross-built and passed strict signature
verification for the 40-case `bmi2-bit-selection` profile.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| The operand roles and widths match the encoding. | Check 4 B and 8 B reads with sparse, full, empty and high-bit masks, and reject invalid VEX.L or register-only input for the device exit. | High |
| BZHI derives its defined flags from the masked result and low byte of the index. | Exercise zero and width-boundary indices, with seeded RFLAGS and high source bits, then compare defined flags against RAM execution. | High |
| The pending read keeps the same retirement boundary after owner replacement. | Recreate both owners before replying and verify the device read, destination, RFLAGS, a single RIP advance, and the subsequent HLT. | High |

Hosted run 46217632808 passed all 40 cases at `495b71e7ce18ed800eb68ffcde6edb4617132e82` through
Hypervisor.framework on virtualized Intel macOS. It completed 20 direct
reads and 20 pending reads restored onto fresh VM and vCPU owners. The
x86-64 process ran without translation. All 40 result rows matched the
expected case matrix. Both archive digests, strict executable signature,
hypervisor entitlement, 5,001 engine files, and
35 consumer and runner files matched the pinned
inputs. The observation stream SHA-256 is
`cc3e2cc0ae3853fd782f48ce54c673400e98209ae356d74b760aff12e9bcce95`.
Bare-metal Intel macOS validation remains open.
[Hosted Intel HVF BMI2 profile](https://github.com/HexRaysSA/rax/actions/runs/46217632808)

### BMI2 shift and rotate device reads

Intel HVF completes the 32- and 64-bit memory forms of SHLX, SHRX, SARX, and
RORX with one 4 B or 8 B device read. SHLX, SHRX, and SARX take their count from
a general-purpose register. RORX takes an immediate byte. All four mask the
count to five or six bits for a 32- or 64-bit operand respectively and preserve
RFLAGS. A pending read captures the operation, width, destination, and count
before the device reply.
[Intel SDM, Volume 2B](https://www.intel.com/content/dam/www/public/us/en/documents/manuals/64-ia-32-architectures-software-developer-vol-2b-manual.pdf)

The baseline rejected all 16 valid portable cases. The fixed path passed
208 portable MMIO tests and 28,561 direct x86 tests. Independent x86-64 RAM
execution through Rosetta matched all 32,768 shift and rotate comparisons
with seeded RFLAGS. The signed Intel macOS guest cross-built for the 32-case
`bmi2-shifts` profile.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| Count masking and signed right shifts match the instruction encoding. | Execute both widths with zero, width, width plus one, and maximum counts, then compare with independent x86-64 RAM execution. | High |
| Device completion preserves RFLAGS and advances RIP once. | Seed RFLAGS, check the exact device read size and result, and stop at the following HLT. | High |
| The recorded count and read width survive a vCPU owner change. | Replace both owners before replying and compare with direct completion. | High |

Hosted run 46219618122 passed all 32 cases at `217f3bf7ddf21831c5103c50f44bdaf66e1a135a` through
Hypervisor.framework on virtualized Intel macOS. It completed 16 direct
reads and 16 pending reads restored onto fresh VM and vCPU owners. The
x86-64 process ran without translation. All 32 result rows matched the
expected case matrix. Both archive digests, strict executable signature,
hypervisor entitlement, 5,001 engine files, and
36 consumer and runner files matched the pinned
inputs. The observation stream SHA-256 is
`445932d71b5f8e0fa052e702cda6f4cfd97073e8e0de6dcd5a24b1850692fe84`.
Bare-metal Intel macOS validation remains open.
[Hosted Intel HVF BMI2 profile](https://github.com/HexRaysSA/rax/actions/runs/46219618122)

### MULX device reads

The Intel HVF path completes a 32- or 64-bit memory MULX with one 4 B or 8 B
device read. It multiplies the device value by the EDX or RDX value recorded
at the exit. It writes both product halves, zero-extends 32-bit destinations,
and preserves RFLAGS. The high half wins if both destinations name the same
register. The pending read stores the factor and both destination indices.
[Intel SDM, Volume 2B, MULX](https://cdrdv2-public.intel.com/868141/253667-089-sdm-vol-2b.pdf)

The baseline rejected all 36 valid portable cases. The fixed path passed
210 portable MMIO tests and 28,561 direct x86 tests. Independent x86-64
RAM execution through Rosetta matched all 12,288 operand, alias, and
RFLAGS comparisons. The signed Intel macOS guest cross-built for the
24-case `mulx` profile.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| The factor and device address are read before writing either result. | Alias each destination with RDX and the high destination with the address base. Check the original read address and both values. | High |
| When the two destinations alias, the high half wins. | Use a product with unequal halves, seed the destination, and verify the final register and preserved flags. | High |
| A restored request completes at the same instruction boundary. | Replace both native owners before replying, then check the 4 B or 8 B read, destination values, RFLAGS, RIP and following HLT. | High |

Hosted run 46220400193 passed all 24 cases at `f429d1b5b9238a02b43612a1922c918201175aff` through
Hypervisor.framework on virtualized Intel macOS. It completed 12 direct
reads and 12 pending reads restored onto fresh VM and vCPU owners. The
x86-64 process ran without translation. All 24 result rows matched the
expected case matrix. Both archive digests, strict executable signature,
hypervisor entitlement, 5,001 engine files, and
37 consumer and runner files matched the pinned
inputs. The observation stream SHA-256 is
`b54243dafa63c43029e7c1d5a3d5aee258812e54483d7905a1a49784974ed6f0`.
Bare-metal Intel macOS validation remains open.
[Hosted Intel HVF BMI2 profile](https://github.com/HexRaysSA/rax/actions/runs/46220400193)

### CPU state for pending integer ALU reads

A resumable native Intel checkpoint binds a pending register or flag-only
integer ALU read to the stopped CPU's RFLAGS and the original destination
register, when the operation has one. The implicit multiply forms check
their recorded RDX state. MULX also checks the saved EDX or RDX factor and
the mode and register ranges in which its saved operation is valid. These
checks apply to supported legacy checkpoint tags and the current format.
A terminal I/O record may contain a partially applied SDK write. Its
retained reply and failure continue to block further retirement.

The baseline admitted nine disagreements between the saved CPU and a
pending ADD, MUL, MULX or CMP. The fixture derives each pending operation
from real instruction metadata and independently encodes each changed CPU
record. The portable format suite passed 23 tests. Under
Rosetta, the Intel SDK owner model and MMIO integration suites passed
110 and 210 tests respectively.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| A pending decode captures the stopped CPU's destination value and flags. | Change a register bank and the matching public CPU projection together. Require capture and file decode to reject a disagreement with the operation. Preserve the matching control and unrelated registers. | High |
| RDX is an input to the pending multiply and supplies retained bits where the instruction requires them. | Mutate saved RDX for MUL and MULX. Require rejection while the ADD and CMP controls remain admissible. | High |
| A completion failure is terminal even when the saved register state has changed. | Retain a reply and failure, alter a destination and round-trip the record. Require the failure to stay visible and the CPU to remain unable to complete the request. | High |

After the CPU-boundary check was added, hosted run 46222528461 passed all 24
MULX cases at `cfd11bfb386a536ece205091ae911d93f81b8fd6` through
Hypervisor.framework on virtualized Intel macOS. It completed 12 direct
reads and 12 pending reads restored onto fresh VM and vCPU owners. The
x86-64 process ran without translation. All 24 result rows matched the
expected case matrix. Both archive digests, strict executable signature,
hypervisor entitlement, 5,001 engine files, and
37 consumer and runner files matched the pinned
inputs. The observation stream SHA-256 is
`b54243dafa63c43029e7c1d5a3d5aee258812e54483d7905a1a49784974ed6f0`.
Bare-metal Intel macOS validation remains open.
[Hosted Intel HVF BMI2 profile](https://github.com/HexRaysSA/rax/actions/runs/46222528461)

### CPU state for pending scalar loads, divides, and exchanges

A resumable native Intel checkpoint requires the CPU register bank and
saved MMIO decode to agree at the stopped instruction. This also covers
the destination state retained by a MOV load, the original dividend for
DIV and IDIV, and the flags and register state retained by XCHG and XADD.
Byte division checks AX in its saved full register and leaves RDX
independent. CMPXCHG8B and CMPXCHG16B compare the saved expected and
replacement operands with the CPU register pairs. Terminal failures retain
the device reply and failure state even if a register write had already
taken effect.

The portable fixture reproduced eleven baseline disagreements. It tests
both capture and independent file decode. The native CPU format suite
passed 23 tests. The x86-64 SDK model and MMIO integration
suites under Rosetta passed 110 and 210 tests respectively.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| The saved operation belongs to the stopped CPU state. | Re-encode disagreeing register banks with matching public projections. Require both capture and file decode to reject them. | High |
| Byte division depends on AX, while wider division also depends on the high half of the dividend. | Change RDX alone. Accept the byte record and reject the wider record. | High |
| An SDK completion can fail after applying a register write. | Repeat the mismatches with a retained reply and terminal failure. Require the saved failure to survive. | High |

Three independently pinned hosted runs passed on `a072503bcdb6bd1deda575a0cf8785c05e823737`.
The signed consumers ran untranslated through Hypervisor.framework on
virtualized Intel macOS. All observation groups, ZIP digests, source
digests, and executable entitlements matched their receipts. Bare-metal
Intel macOS validation remains open.

| Profile | Direct | Fresh owner | Observation SHA-256 |
| --- | --- | --- | --- |
| [implicit-divide](https://github.com/HexRaysSA/rax/actions/runs/46224273000) | 32 | 48 | `d349307280b5187dd6854e0c19eabaf50d0a25eafcd98d478aff74eea645190b` |
| [cmpxchg8b](https://github.com/HexRaysSA/rax/actions/runs/46224279761) | 6 | 6 | `b022e4d28f4582984c452ecf7ff296d7c5545493c2fc40262ada7422f12b64a8` |
| [cmpxchg16b](https://github.com/HexRaysSA/rax/actions/runs/46224286108) | 8 | 8 | `1e69e36deb24076adf9ec2d134ab5dcae105e7d7378d0a311ca3f89e8639b700` |

The 48 fresh-owner divide cases included 32 pending device reads and 16 already queued divide faults.
