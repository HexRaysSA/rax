[← Documentation home](../../README.md)

# XMM transfers through Intel HVF MMIO

Paths below `/Users/int/dev/rax-audit-work/` on this page name evidence on the
machine that recorded it. That evidence is not in the repository.

## Legacy SSE2

Legacy SSE2 MOVD and MOVQ memory operands transfer 4 or 8 bytes. Loads
replace the destination XMM register with the zero-extended device reply.
Stores submit the low 4 or 8 bytes of the current lane in little-endian
order. All forms preserve RFLAGS, GPRs, and upper YMM/ZMM bits.
[Intel Software Developer's Manual, Volume 2, MOVD/MOVQ and MOVQ](https://cdrdv2-public.intel.com/825743/325462-sdm-vol-1-2abcd-3abcd-4.pdf)

The planner recognizes memory forms with mandatory prefix `66` and
opcodes `0F 6E` and `0F 7E`, as well as the `F3 0F 7E` load and the
`66 0F D6` store. At `6E` and `7E` under the `66` prefix, REX.W
selects an 8-byte transfer. The existing translated EPT exit checks
validate direction, linear address, exact device width, and RAM exclusion.

A pending load retains its XMM index, width and instruction length in
the native CPU checkpoint. Existing pending-record variant ordinals are
preserved. Stores use the existing output record with immutable bytes.
The deferred I/O owner retires the instruction after completion and
retains a failure without repeating the device transaction.

The native owner uses the full SDK XSAVE image. An inactive SSE component
reads as zero regardless of the stale lane bytes in the image. On a load,
the owner materializes inactive legacy state before activating the SSE
component. Compact images use the existing normalization path, which
retains the architectural contents of every present extended component.
One overlay takes O(N + C²) time and O(N + C) space for an N-byte XSAVE
image with C component descriptors.
[Intel Software Developer's Manual, Volume 1, XSAVE and XRSTOR](https://cdrdv2-public.intel.com/868137/325462-089-sdm-vol-1-2abcd-3abcd-4.pdf)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The EPT record identifies one ordinary legacy SSE2 device operand. | High | Exercise all six encodings and reverse their reported directions. Require the exact width and reject the mismatched exits. |
| The owner changes only the destination architectural XMM lane. | High | Compare the complete standard image around XMM0 and XMM15. Seed inactive SSE bytes and live YMM upper bytes in both standard and compact images. |
| A detached callback can continue at the same RIP. | High | Capture a pending read and write, destroy the original VM, restore on a fresh SDK owner, and complete the same packet once. Check final RIP, RFLAGS and XSAVE state. |

The parent metadata rejected all six encodings as unsupported. The
candidate passed the 109-case MMIO suite and the 8-case translation suite.
Independent x86-64 Linux execution against ordinary RAM matched all six
encodings. It verified the transfer width and value, destination XMM
value, preserved upper YMM bits, RFLAGS and adjacent memory. This
exercise covers Intel instruction semantics. All 98 cases in the Intel
SDK-model owner suite passed with no exclusions. Its XMM regression
preserved the XMM and extended state, resumed read and write packets
after destroying the source VM, and verified a single retirement at the
expected RIP. The model replaces the hypervisor API with test storage.

The `legacy-xmm` hosted Intel profile runs all six cases directly and
after restoring a fresh vCPU. The Intel macOS consumer cross-build linked
and passed strict signature verification with the hypervisor entitlement.
All 21 prepared-consumer tests and 16 pinned-workflow checks passed.
The complete macOS library suite passed 13,220 tests with 5 ignored, zero
failures, and zero filtered cases.
The hosted Intel run executed all 12 cases on macOS 15.7.9 with the
real Hypervisor.framework backend. The runner verified the prepared
consumer signature and reported six successes on a fresh vCPU and six
after detached restoration. Its availability probe reported an
untranslated Intel process in a hypervisor guest. Physical Intel macOS
and operands that mix RAM and device memory remain open. Later sections
describe 16 B and 32 B transfers.

[Hosted execution observations](https://github.com/HexRaysSA/rax/actions/runs/44711344124)

- Tested commit `44c81f236c7e2399913f2a5df4aafe88ef948370`
- Signed consumer SHA-256 `b489c25de09f64b800351ca8e3f6e459eafa55ed54f2eb3586e1e2e5abf42da4`
- Observation stream SHA-256 `89593872de38c050034d9e0e320510e64710af12c373dc5cb45d4ee7fbbf34c1`

## VEX scalar transfers

Six VEX MOVD/MOVQ forms use the same 4-byte and 8-byte device transactions.
VEX loads also clear the destination's architectural upper lanes. The
pending input record distinguishes legacy and VEX completion while retaining
the established serialization of legacy records. Stores use the same
immutable output packets as the legacy forms.

The composed portable MMIO suite passed all 117 cases, including the prior
pending-record formats. Both direct and detached-restore execution of all
six forms passed on Intel macOS 15.7.9 with SDK 15.5. The runner reported an
untranslated Intel process inside a hypervisor guest. The runtime archive
matched its published digest, and 4,883 engine inputs and 18 consumer and
runner inputs matched Git blobs at the tested revision.

- Tested commit `0a7ec6836fa0ab764a40debd8d9fdcb81882caf9`
- Runtime artifact `14646035309`, SHA-256 `21898e68b7d06c64c02e2c6943a0b06489489719e13d59a08f8d709a268e1fa3`

[Hosted VEX execution](https://github.com/HexRaysSA/rax/actions/runs/44763145540)

## Unaligned 16-byte transfers

The Intel HVF planner admits legacy `MOVDQU` and VEX.128 `VMOVDQU` for
ordinary translated device operands. Each accepted exit carries the full
16-byte operand. Legacy loads preserve upper vector state. VEX loads zero
the destination's upper lanes. Stores preserve both the source register and
flags. The pending CPU record uses distinct, appended variants for whole-XMM
reads and writes. Older scalar packets retain their established ordinals and
width constraints.

| Assumption | Falsification probe |
| --- | --- |
| The unaligned guest operand maps to a contiguous device range. | Reverse the exit direction, alter the reported GPA, or put RAM within the extent. A device callback before validation falsifies admission. |
| The load updates only the architectural destination. | Use independent low and upper lane patterns and compare all 16 registers after completion. Require the VEX form to clear the selected register's upper lanes. |
| The restored transaction retains its full data and retirement point. | Destroy the source after a 16-byte request, restore the native CPU record, send the complete response once, and verify data, RIP and flags after re-entry. |

The metadata baseline at `748b0a593` rejected the newly tested legacy memory
form before device dispatch. The complete repaired MMIO, Intel SDK-model
owner, and ISA oracle executables passed 122, 99, and 102 cases respectively.
Both pending-record codec regressions passed. The 21 prepared-consumer
tests and the 247 tests in the unfiltered ARM64 macOS C API suite passed.
Four independent RAM controls on physical Intel Linux validated the exact
guest encodings at an unaligned address, including preserved and cleared
upper YMM bits and adjacent store bytes. Device-hole behavior requires
native HVF execution.
[Intel Software Developer's Manual, Volume 2, MOVDQU and VMOVDQU](https://cdrdv2-public.intel.com/835757/325383-sdm-vol-2abcd.pdf)

The first unfiltered Intel-target library invocation ended with SIGKILL
before libtest produced a summary. The log records a process-broker
failure and failure of the x86-64 Darwin `/usr/bin/true` guest at
`0x10005024c` before the kill. The 42-test broker module passed on the same
executable. A clean `748b0a593` parent and an exact candidate rerun both
reproduced the Darwin guest failure at that PC. Host logs did not identify
the SIGKILL sender. The interrupted log SHA-256 is
`4b54784cc26149a0ba3a07cad8b62da1130cb54415d99fd9fe4aeba8a35750e9`.

A separate native Intel Linux run timed out after 3,600 seconds before
libtest printed a summary. The retry used the unfiltered root library
target with optimization level 1 and KVM enabled. The six user-mode
failures observed by the time of publication reproduced in a separate
run at clean parent `11b9a053d3b31ad4456b76e57160d6a812de4b47` on the
same host. On the clean parent, five Darwin ptrace tests reached a
finished-child assertion and the Linux procfs test expected PID 101
and observed 102.
The clean-parent log SHA-256 is
`b7793ca4abcd2d2d565e133bb0c8b22477170a3b386b7a2e31743ee75307fced`.
The unfiltered retry and the hosted Intel macOS device-hole witnesses
remain in progress at publication.

## Aligned 16-byte transfers

The Intel HVF planner admits legacy `MOVDQA` and VEX.128 `VMOVDQA`
when the guest linear address is 16-byte aligned and maps to a contiguous
device range. It checks alignment before invoking a device. It uses the
same 16-byte completion record as the other whole-XMM transfers. Legacy
loads preserve the destination's upper state. VEX loads clear it.

| Assumption | Falsification probe |
| --- | --- |
| The alignment requirement applies to the guest linear address. | Run every offset from 1 through 15 for both encodings and directions. A device effect on a misaligned operand falsifies admission. |
| No guest register or memory update precedes a hardware alignment fault. | On physical Intel, compare the saved RIP and error code, destination bytes and adjacent memory. Under KVM, place the misaligned operand in an MMIO hole and count guest #GP entries and exits. |
| Whole-XMM continuation also covers the aligned forms. | Use independent low and upper lane values for loads and stores. The hosted probe includes direct execution, fresh-CPU restore with the request outstanding, and misaligned accesses without device replies. |

The pre-change planner rejected aligned memory metadata as unsupported.
The repaired Cargo targets `hvf_mmio`, `hvf_intel_owner`, and `isa_oracle`
passed 123, 99, and 102 cases respectively, with zero failures, ignored
cases or filters. The prepared consumer linked as an x86-64 Mach-O and
passed strict hypervisor signature verification. All 54 Python consumer
and workflow tests passed.

Four ordinary RAM controls passed on a physical Intel Xeon E5-1650 v3.
All 60 misaligned encoding/offset combinations took `#GP(0)` at the
instruction RIP. Independent KVM executions of the four forms at
misaligned device address `0x40000083` entered the guest #GP handler
once, resumed after IRET, and reached HLT without an MMIO exit. These
controls cover Intel instruction and KVM device-hole behavior. The
hosted Intel HVF profiles separately exercise Hypervisor.framework.
[Intel Software Developer's Manual, Volume 2, MOVDQA and VMOVDQA](https://cdrdv2-public.intel.com/835757/325383-sdm-vol-2abcd.pdf)

- Physical Intel RAM log SHA-256 `ff7b7c8844402513015663ac5de4206a72efe5b87b1250c56a418e07f9f9e0b7`
- KVM device-hole log SHA-256 `b559a75016c7604e4633a4f4c657aa1b9bbfe2ef8777f959a58018a7a5f4ce8c`

## Hosted Intel macOS execution

All 76 cases passed on Intel macOS 15.7.9 with SDK 15.5. The runners
reported an untranslated Intel process and a hypervisor guest. The
unaligned commit was `79cd65ea38adee94c316f4d649f9d04320ed7b81`.
The aligned commit was `8be5c610f84c67b90aa893d2e1d3687321d27240`.

| Profile | Direct transfers | Transfers after restore | Guest alignment faults | Hosted run |
| --- | ---: | ---: | ---: | --- |
| Unaligned legacy | 8 | 8 | 0 | [45100578896](https://github.com/HexRaysSA/rax/actions/runs/45100578896) |
| Unaligned VEX.128 | 8 | 8 | 0 | [45100578487](https://github.com/HexRaysSA/rax/actions/runs/45100578487) |
| Aligned legacy | 10 | 10 | 2 | [45100739580](https://github.com/HexRaysSA/rax/actions/runs/45100739580) |
| Aligned VEX.128 | 10 | 10 | 2 | [45100739545](https://github.com/HexRaysSA/rax/actions/runs/45100739545) |

Each restored transfer resumed the outstanding request from a saved
native CPU record after destroying the source VM. The aligned profiles
included four misaligned guest accesses across the two encodings.
Each reached the guest #GP handler once, observed error code zero, and
continued through IRET without an MMIO exit. The verifier matched the
archived executable's signature and hypervisor entitlement, all 4,894
engine inputs and 18 consumer inputs to Git, and the exact guest rows.

| Run | Runtime artifact ID | Artifact SHA-256 |
| --- | ---: | --- |
| 45100578896 | 14785961487 | `f0119c58bfcd5c520cfd920cba3185ee4ee2391f3b2dc61d5ee45bf7776aa4fd` |
| 45100578487 | 14785706347 | `7f09f38e8777c67b3bfb86b0c63039bb2af6bc465261807eb0659ee751e0c19b` |
| 45100739580 | 14785273262 | `c506fe3c85790f7632901db8c920173aba63622c95db6ae5223efab709b20907` |
| 45100739545 | 14785449261 | `48dcc8ff89f6310d2007bc5aec3a360f6042649f5b78ebc37445e1eb4c9b0c2b` |

### Full library result on Intel Linux

The unfiltered library run for the unaligned MOVDQU and VMOVDQU change
finished with 14,246 passed, six failed and 100 ignored. The clean parent
`11b9a053d3b31ad4456b76e57160d6a812de4b47` reproduced all six failure names,
locations and assertion results on the same Intel host and profile. Five
Darwin ptrace cases stopped at the child-status guard in `family.rs:311`.
The Linux procfs lifetime case observed PID 102 when it expected PID 101.

| Run | Log SHA-256 |
| --- | --- |
| Unfiltered library with the unaligned change | `b27c4a3dd848b853eef9de1b295c6c4c8ac186277d8204586d9789200b5a3f42` |
| Same six tests on the clean parent | `b7793ca4abcd2d2d565e133bb0c8b22477170a3b386b7a2e31743ee75307fced` |

## Packed floating-point moves

Legacy MOVUPS, MOVUPD, MOVAPS and MOVAPD and their VEX.128 forms use the
same full-XMM request and completion records. Loads replace all 16 bytes
of the XMM destination. Legacy loads preserve the upper YMM half, and
VEX loads clear it. Stores publish exactly 16 bytes and preserve the
source register. The APS and APD forms check 16-byte alignment of the
guest linear address before preparing a device request.
[Intel Software Developer's Manual, Volume 2, MOVUPS, MOVUPD, MOVAPS and MOVAPD](https://cdrdv2-public.intel.com/835757/325383-sdm-vol-2abcd.pdf)

| Assumption | Falsification probe |
| --- | --- |
| The SIMD element type leaves the 16-byte transfer unchanged. | Check byte identity and surrounding canaries for both element types, both directions, high XMM indices and VEX2/VEX3. |
| Aligned forms fault before device I/O. | Use the same encoding with nonzero low address bits. The Intel control requires #GP(0) at the transfer RIP and no modification. The native profile requires uninterrupted progress through the guest handler with no device request. |
| A pending checkpoint retains the width and retirement frontier. | Destroy the producer before restoring the native record. Check exactly one re-emitted request, one completion, preserved flags and the first following RIP. |

On a physical Intel Xeon E5-1650 v3, 24 operand-form and direction
combinations matched 204 ordinary RAM transfers and 180 #GP(0) controls.
The control checked all input and output bytes and both halves of YMM15.
Its log SHA-256 is
`5a2e9ad941fd9d82a27e1a4fb2c6fd2bbdecfde90a8f219e4cd121083ab9460b`.

The preceding source rejected the new packed-move test with
`Unsupported`. With both decoders and native planning updated, the
unfiltered `hvf_mmio` and `isa_oracle` binaries passed 124 and 102
cases on Intel Linux. Their combined terminal log SHA-256 is
`58147b088ca49f4f21f94d1e07b74ae72abb2b8c9e8caab30a225a605c718a58`.

The Intel macOS target executed under Rosetta with 99 `hvf_intel_owner`,
124 `hvf_mmio`, and 102 `isa_oracle` passes. A separate signed Intel
consumer linked successfully, and all 54 harness tests passed. The Cargo
log SHA-256 is `d0ed3fdae3851dd4f6c56bc3e7558570734dd2728d1e869dd078040394bae0e0`.

### Packed moves on hosted Intel macOS

Both profiles passed at `fe94eaf17b034575179b4a3b6a4fbed1ece32a52`
on Intel macOS 15.7.9 (24G830) with SDK 15.5, inside hosted VMs.
Each profile ran 18 direct transfers, 18 transfers after restoring the
outstanding request, and six guest #GP(0) cases. The newly admitted
packed moves account for eight direct transfers and eight restored
transfers in each profile. The full transfer set covered
all 16 destination bytes and the architectural upper YMM state. Each
alignment case entered the guest handler without a device access.

| Profile | Hosted run | Runtime artifact ID | Artifact SHA-256 |
| --- | --- | ---: | --- |
| Legacy | [45105063520](https://github.com/HexRaysSA/rax/actions/runs/45105063520) | 14787347682 | `6aba4a0d0c2f7b66a5239def51d2166aa1c289058370b565a3454fd7e321bd54` |
| VEX.128 | [45105064902](https://github.com/HexRaysSA/rax/actions/runs/45105064902) | 14787268668 | `b386157a4b4124b4c14d4e578fe082f91a18b133b64aba7d355d11dbbf00e937` |

The independent verifier checked 4,895 engine and 18 consumer inputs
against Git, the complete guest result rows, and the archived signed
consumer's hypervisor entitlement. The signed executable SHA-256 was
`3aa79d8ffeecb3df1dae4f82ed8df59222551d317287965b048bb386fee9e254`.

## Scalar floating-point moves

Legacy MOVSS and MOVSD and canonical VEX.128 VMOVSS and VMOVSD
transfer exactly 4 and 8 bytes, respectively. Memory loads clear the
unused upper bits of XMM. Legacy loads preserve the upper YMM half,
while VEX loads clear it. Stores publish the scalar bytes and preserve
the source register. Legacy register-to-register forms retain a
separate merge dependency in decode metadata. Device admission
requires a memory operand, the reserved VEX.vvvv value, and the
canonical L=0 encoding for VEX forms.
[Intel Software Developer's Manual, Volume 2, MOVSS and MOVSD](https://cdrdv2-public.intel.com/874240/325462-090-sdm-vol-1-2abcd-3abcd-4.pdf)

| Assumption | Falsification probe |
| --- | --- |
| The scalar register is carried in the low bytes, while the legacy memory load clears the rest of XMM only. | Seed both halves of YMM and compare all lane bytes after both directions and prefixes. |
| A scalar store has no effect on adjacent bytes. | Use byte canaries at every offset from 0 through 15 for all 12 raw Intel encodings. |
| A restored request has the original scalar width and retirement frontier. | Destroy the source before rebuilding the CPU with a held request. Check one completion, the exact next RIP and unchanged flags. |

The scalar regression failed at the preceding source with a decode
result of `Unsupported`. On physical Intel Linux, the unfiltered
`hvf_mmio` and `isa_oracle` targets passed 125 and 102 tests.
The two test logs have SHA-256 digests
`b8f892ba77d1f5ef40ba51e5703b61a76f1eaa73e1f812fdf6d2b44a17b617d3`
and `70f377f0afc9b911c2afe860c7932c717bfa942de4b1758c629f5865349ff896`.

On a physical Intel Xeon E5-1650 v3, 192 ordinary RAM transfers matched
the expected operand and adjacent bytes. Four reserved VEX.vvvv
controls took #UD at the expected instruction RIP. The standalone
oracle log SHA-256 is
`880cff1fd2ef24cf9b8c4a9e6bd30d87a0aa3fd6109552fa64d6925c459f9bfc`.

Under Rosetta, all 99 Intel owner, 125 MMIO and 102 ISA oracle cases
passed, with zero failures, ignored or filtered cases. The signed
Intel consumer linked and passed strict signature verification.
All 54 harness tests passed. The Cargo log SHA-256 is
`e9f430de60565360bc1f7ea43f79bda0dba4a07dd87b7df33a0a86c0bd0ebaad`.

### Scalar moves on hosted Intel macOS

The legacy and VEX profiles both passed at
`0413b84d0984633de7bb9798dcf3c7621368d631` on Intel macOS 15.7.9
(24G830) with SDK 15.5, inside hosted VMs. Each profile ran 22 direct
transfers, 22 after destroying the source and restoring the held
request, and six guest #GP(0) cases. The newly admitted scalar
forms account for four direct and four restored transfers per
profile. The guest checks the full vector state, exact device width
and bytes, and the instruction retirement boundary.

| Profile | Hosted run | Runtime artifact ID | Artifact SHA-256 |
| --- | --- | ---: | --- |
| Legacy | [45106991272](https://github.com/HexRaysSA/rax/actions/runs/45106991272) | 14787898106 | `8351e7abbbc3694787aef02d2393bdbeb4f910cb6f0b40542f15d7c989131029` |
| VEX.128 | [45106994761](https://github.com/HexRaysSA/rax/actions/runs/45106994761) | 14788491444 | `fd00bf0ac0454b9e67928e76fd8f2a7c6548e3dd6b9d1da6f24d1844aa06a897` |

The independent verifier matched 4,895 engine and 18 consumer inputs
against Git, verified the signed consumer's hypervisor entitlement,
and checked all 100 guest observation records. Both runs used the same
signed executable SHA-256
`ee0bdd05d6cd9e92f79877fdf64ff177a50af24d293a5e97c13b5b4d9c98eaf9`.
The observation digests are
`e5c4bf74f0b80870a10e1a6cf70df3b45bd243f93ad9657328c7960ff89dd456`
for legacy and
`41a708193462f3974824704721ac5301fd05135f9c541f2b6107922da7fcaeff`
for VEX.128.

## 256-bit VEX moves

Intel HVF handles the memory forms of VEX.256 VMOVDQU, VMOVDQA,
VMOVUPS, VMOVUPD, VMOVAPS and VMOVAPD as 32-byte transfers. The planner
validates the entire operand as contiguous device space. The owner checks
CR4.OSXSAVE and the SSE/AVX bits of XCR0 before publishing the request.
The aligned forms require a 32-byte boundary.

A read completion replaces the low XMM lane and the YMM upper lane,
clears any higher destination lane, and preserves the other registers and
MXCSR. A store publishes all 32 source bytes and preserves the vector
state. An inactive upper bank must become architectural zero before
activating it, so a load cannot expose stale upper bytes from neighboring
registers. State overlay takes O(n) time and space in the bounded XSAVE
image length. A held request records its width, operand provenance, and
retirement boundary. Older record variants keep their original encoding.
[Intel Software Developer's Manual, Volume 2, VMOVDQA and VMOVUPS](https://cdrdv2-public.intel.com/874240/325462-090-sdm-vol-1-2abcd-3abcd-4.pdf)

| Assumption | Falsification probe |
| --- | --- |
| The selected VEX forms transfer 32 bytes and use only the affected register. | Run both directions through both VEX prefix lengths across offsets 0 through 31. Compare canaries, the complete register, and precise #GP(0) state. |
| The selected VEX width governs alignment and data breakpoints. | Attempt an aligned form at offset 16 and watch the last operand byte and the first byte beyond it. |
| A held transfer can resume without source CPU state or repeated device dispatch. | Capture with a request pending, destroy the source CPU, import the native record, and require the same request, one completion, and the exact next RIP. |

The preceding source rejected the VEX.256 planner regression as
unsupported. On physical Intel Linux, the updated source passed all
126 MMIO planner cases, all 102 ISA oracle cases, and the full x86-64
suite with 28,561 passes and 3 ignored. The combined Cargo log SHA-256
is `a060515ac38f2dc7bbf73fe04bd97c86c7929172aab5c85a0a8a4db90caaa9cd`.

The independent physical Intel Xeon E5-1650 v3 control exercised 24
operand-form, direction, and prefix combinations over 32 offsets. It
observed 396 ordinary RAM transfers and 372 precise #GP(0) alignment
faults. Its stdout SHA-256 is
`ca9b7a778b636b05e734db8a69068908c566956664ca43703b2b5446d79c2f8d`.

The Intel macOS target running under Rosetta passed 100 simulated owner,
126 planner, and 102 ISA oracle cases. The Cargo log SHA-256 is
`77912c739089f9e8d25c8c9cc59f00eabdfecae712520c4e78fcd696974d0eb1`.
The signed Intel consumer linked and passed strict verification.
All 54 Python harness tests passed with compatibility-mode and VEX.256
profiles both registered.

The 46 Intel context and XSAVE library tests passed on Linux,
including both new YMM cases. Their Cargo log SHA-256 is
`274641761a820882722de192ac9ea7654a057022901aac516cb2fa71795cc53a`.

Hosted run [45109199728](https://github.com/HexRaysSA/rax/actions/runs/45109199728)
at `fdd58e2f543652573319a794c852f8892979dc5a` recorded all 24 new YMM
transfers among 74 completed cases. Verification matched 4,895 engine
inputs and 19 consumer inputs against Git and checked the executable's
signature and entitlement. The first YMM fault case reached HLT with the
correct next RIP and marker, then the fixture compared RDI
`0x40000090` against the XMM offset `0x40000083`. The fixture now compares
the unchanged register with the actual input. That first run did not
qualify the six YMM fault cases. Runtime artifact `14789082181` has
SHA-256 `b75f09c05cfeba237afde432489a16824b801e26abf8b6d98b9c9b4b58cc74ce`.

### VEX.256 on hosted Intel macOS

After the fixture correction, hosted run
[45110104241](https://github.com/HexRaysSA/rax/actions/runs/45110104241)
passed all 80 cases at revision
`7aa582e930482130d5386e9148b78e2a246b5b5b` on Intel macOS 15.7.9
(24G830), SDK 15.5, inside a hosted VM. The 256-bit cases account for 12
direct transfers, 12 transfers after restoring the pending request into
a fresh CPU, and six #GP(0) cases. Each fault verified one handler
visit and the saved fault RIP, and checked the continuation marker,
RDI, RFLAGS and vector banks after IRET. The six 128-bit alignment
controls and all 44 other transfers also passed.

Independent verification matched all 4,895 engine inputs and 19
consumer inputs against Git, checked all observation rows, and verified
the Intel executable's signature and hypervisor entitlement. Runtime
artifact `14789423250` has SHA-256
`f76825086d7ae99c73e14578a1b67b1ae516bfd5232c315f013ba8d1a0b718db`.
Its observation SHA-256 is
`4e71f004e31b07850d41f6ef347a6f7160984c4be26bd356c444ffaf4d8b4abe`.
The signed executable SHA-256 is
`30adf73b5b75863f78f887a45ba03e4211a9df35142e61afaf7d9e4334705f74`.

## IA-32e compatibility-mode MMIO

### 32-bit code segments

The 32-bit compatibility profile enters with CS.L=0, CS.D=1, and
IA32_EFER.LMA=1. It uses nonzero DS or FS bases, general-purpose
register and moffs encodings, both address sizes, and scalar and
packed XMM operations. The profile checks the resolved GPA, all
payload bytes, register lanes and flags, and the continuation RIP
and marker. Restore cases destroy the source CPU and VM, recreate
the CPU, check the saved execution mode, and reobserve the same held
request before completing it.

| Width | Native direct | Native after restore |
| --- | ---: | ---: |
| 1 byte | 2 | 2 |
| 2 bytes | 2 | 2 |
| 4 bytes | 2 | 2 |
| 8 bytes | 2 | 2 |
| 16 bytes | 2 | 2 |

Hosted run [45108768817](https://github.com/HexRaysSA/rax/actions/runs/45108768817)
at `6da3000e5367d878b8ebed3aa6cd8d232e1d2d1d` completed all 20
cases in an untranslated Intel process on virtualized macOS 15.7.9
(24G830), SDK 15.5. Verification matched 4,895 engine inputs and
19 consumer inputs against Git, checked the signed executable and
hypervisor entitlement, and checked all 20 rows. Runtime artifact
`14789405159` has SHA-256
`8b68e9ccca7c1a07e50d526d5ce8a2335336ac63534e2674c3b3065e87b02faa`.
Its observation SHA-256 is
`e8a1b7fb42dfdcc678d582c90d5e0674ead95cc675b9c8c28a46a2ffae265c0b`.

After the two compatibility profiles began sharing VM construction and
request checks, hosted run
[45111980380](https://github.com/HexRaysSA/rax/actions/runs/45111980380)
at `f3fb15f9d2dbc2da8b360365f8fb09aabefeccab` passed all 20 cases
again on the same macOS and SDK versions. The observation file is
byte-for-byte identical to the first run. Verification matched 4,896
engine inputs, 19 consumer inputs, and the signed executable. Runtime
artifact `14790696209` has SHA-256
`2d19cf16697aba4f579cc3909facb90e9f053e30d10d4686cd992d0deb799a8e`.

The direct KVM API witness on a physical Intel Xeon E5-1650 v3
executed all ten forms with the same addressing and bytes over
ordinary RAM and verified eight device-hole forms. KVM split each
16-byte transfer into two consecutive exits and reported internal
emulation error 1 for both MOVSD hole accesses before dispatch. Both
MOVSD RAM controls completed. The witness output SHA-256 is
`bba2954cb814e1bd7b12e006da3ae314a3531ab6242f5f3f0b54f6f27a1bb67c`.

### 16-bit code segments

This profile uses CS.L=0, CS.D=0, CS.base=`0xe000`, and a guest entry
offset of `0x2000`. The instruction fetch resolves to `0x10000`. It
checks DS, the implicit SS selection for BP+SI, a GS override, and a
32-bit address override with an offset beyond 16 bits. The expected
operand GPA is `0x40000080`. The same continuation and held-request
checks apply to the scalar and packed operands.

| Operand width | Native direct | Native after restore |
| --- | ---: | ---: |
| 1 byte | 2 | 2 |
| 2 bytes | 2 | 2 |
| 4 bytes | 2 | 2 |
| 8 bytes | 1 | 1 |
| 16 bytes | 1 | 1 |

Hosted run [45110996856](https://github.com/HexRaysSA/rax/actions/runs/45110996856)
passed all 16 cases at revision
`172afefd95f52c1bce725d6b76fa4095aa930d87` on Intel macOS 15.7.9
(24G830), SDK 15.5, inside a hosted VM. Independent verification
matched all 4,895 engine inputs and 19 consumer inputs against Git,
verified the signed executable and hypervisor entitlement, and
checked all observation rows. Runtime artifact `14790161199` has
SHA-256 `ac14ed84fdf7c45853d398bab8be19b2fbf1396d1bd0485844ba187123e8142d`.
Its observation digest is
`5f2696c080e5f3411150277c7e445adf124788c19193bcc105988a81bdb1fb7c`.

The physical Intel Linux KVM witness completed all eight forms against RAM
and seven against a device hole. The MOVSD load from the hole reported
KVM internal emulation error 1 before device dispatch. The same MOVSD
form completed on both hosted HVF paths. The KVM witness output SHA-256 is
`28ab44a169011735a21ea4011cb9cd35c1d1782258cdeac4bfe9c0df85ee56e4`.

## Streaming vector loads

Intel HVF handles memory-source MOVNTDQA and VEX VMOVNTDQA. On a
translated device exit the planner validates the full operand range and
publishes one read. It treats the non-temporal hint as an ordinary
transfer, a behavior Intel permits, so the device receives only the bytes
of the operand. Both VEX.W values are admitted. The existing pending XMM
and YMM records carry the address, width and retirement state into a
fresh owner. Validation and completion take O(B) time and use O(1)
auxiliary space for B bytes of operand data.
[Intel SDM, Volume 2B, MOVNTDQA](https://cdrdv2-public.intel.com/782156/325383-sdm-vol-2abcd.pdf)

| Encoding | Device read | Linear alignment | Destination after completion |
| --- | ---: | ---: | --- |
| Legacy SSE4.1 | 16 B | 16 B | XMM updated, upper YMM preserved |
| VEX.128 | 16 B | 16 B | XMM updated, upper YMM cleared |
| VEX.256 | 32 B | 32 B | Whole YMM updated |

| Assumption | Falsification probe | Evidence |
| --- | --- | --- |
| The device transfer depends on the operand bytes alone. | Decode both VEX lengths and W values, test a write exit and misalignment, and place the RAM operand immediately before a protected page. | The parent rejected the legacy form as unsupported. The independent x86 RAM oracle under Rosetta matched all 10 aligned cases, including the five guard-page cases. |
| The ordinary vector-read record is sufficient to complete this load once. | Capture the pending request, destroy the original owner, recreate it and check the re-emitted width, next RIP, unchanged flags and both vector banks. Also require the misaligned instruction to deliver #GP(0) before issuing a device request. | The `legacy-ntload` and `vex-ntload` native profiles exercise direct, fresh-owner and guest #GP cases for all five encodings. |

The MMIO planner, guest translation, ISA oracle, x86-64 and workflow
pinning suites passed 28,865 tests, with three x86-64 tests ignored.
All 55 Python tooling tests passed. The Intel macOS consumer cross-built
and passed strict signature verification on Arm64.

The baseline test log SHA-256 is
`83421704a758553690b8c8e77b8a8a7898d206199e76b44beda831943c72365a`.
The corrected Cargo test log SHA-256 is
`fce666f964fa59b1c4463ecf3b83870d53cfc4549aee8f25b59f546a706334b7`.
The Rosetta observation SHA-256 is
`0d570340d48375db0076dd547f533779acb5ca824be11538edb3c2b213045ef7`.

On hosted Intel macOS 15.7.9 (24G830), SDK 15.5, the `legacy-ntload`
profile passed all three cases at `6070f39454bcb0999ea1b9ffebd9678843fd4148`.
The native x86-64 consumer completed one direct read and one restored
read, and the misaligned load delivered guest #GP(0) before a device
request. Independent verification checked the sources against Git, the
consumer signature and entitlement, both artifact digests, and every
observed width and result against the predetermined reference rows.
[Hosted legacy run](https://github.com/HexRaysSA/rax/actions/runs/45772658201)

The legacy runtime artifact `15095912784` has SHA-256
`3b49180f872686ebe32ae983dd6e89a7b19ff8c51ccc2e8b113586dbe1cba901`.
The observation SHA-256 is
`a795505f72fe4570059dc9d8a866e602e1f40c11c5da993c4f43986373bf44cb`.

The `vex-ntload` profile used the same revision, environment and signed
executable. All 12 cases passed, with one direct read, one restored read
and one misalignment fault for each of VEX.128.W0, VEX.128.W1,
VEX.256.W0 and VEX.256.W1. Independent verification checked both artifact
digests and matched all observed widths and results to the reference rows.
[Hosted VEX run](https://github.com/HexRaysSA/rax/actions/runs/45772665050)

The VEX runtime artifact `15096687290` has SHA-256
`e4d3e05e8bcf2b5b529749ba7c3d1a4933ec6c95dd63872161067c454586d22e`.
The observation SHA-256 is
`a4a35fa6245403ff74eb36fa64c9ab95c414eb50b1d510043f21161858eede7f`.

EVEX device operands and bare-metal Intel macOS qualification remain open.

## Streaming vector stores

Legacy MOVNTPS, MOVNTPD and MOVNTDQ publish 16-byte device writes.
Their VEX forms publish 16 bytes from XMM or 32 bytes from YMM. The
planner checks natural alignment and the full guest physical range before
publishing a request. Device dispatch and acknowledgment use the existing
vector store path. The source register and flags survive completion and
pending-request restore. Address validation and payload copying take
O(width) time and at most 32 bytes of payload storage.
[Intel SDM, Volume 2B, MOVNTDQ, MOVNTPD and MOVNTPS](https://cdrdv2-public.intel.com/782151/253667-sdm-vol-2b.pdf)

| Assumption | Falsification probe |
| --- | --- |
| Each encoding writes the full vector without modifying its source. | Test every legacy, VEX.128 and VEX.256 form with register 15 and compare all operand bytes, source bytes and neighboring memory. |
| Misalignment faults before a device effect. | On Intel hardware, test every nonzero in-width alignment offset and verify #GP(0), exact fault RIP and unchanged memory. In HVF, require the guest #GP handler, with no device request. |
| A pending write preserves its width and bytes through restore. | Destroy the source VM and vCPU, restore the native record into a fresh CPU, and compare the request, completion RIP and both vector banks. |

The parent rejected `44 0f 2b 3f` as unsupported metadata. The failing
regression log has SHA-256
`8cbd25ba2dad720c6456b176a6950286fa64e9dd11fe44284255a0d286b19ea3`.
On a physical Intel Xeon E5-1650 v3, all 15 aligned ordinary-RAM stores
published the expected bytes after SFENCE and preserved YMM15. All 321
misaligned cases reported #GP(0) at the instruction and preserved the
entire memory range. The hardware log SHA-256 is
`3ed7b623176855fb3591139329aebc26ffff845d5d9d5fb75630eb57f558c940`.

On Intel Linux the fixed regression passed. The unfiltered `hvf_mmio`,
`isa_oracle`, and `x86_64` targets passed 127, 102, and 28,561 cases
respectively. The x86-64 target reported three ignored cases. The
combined Cargo log has SHA-256
`8f4db62039746a3c8f04bd6806379aec04843e625bc1ffc1aaddaf80a52db399`.

The direct KVM witness on physical Intel completed all 15 forms over
ordinary RAM, including exact payload and source-register checks. All 15
misaligned device-hole cases reached #GP(0) with no device write. The
three aligned legacy stores reached device dispatch as two contiguous
8-byte writes each. The twelve aligned VEX stores reported KVM internal
emulation error 1 before writing any device byte. The aligned and
misaligned MOVDQA controls also passed. The output SHA-256 is
`6960b7685365c0ef1a64cf15df7d25aacd17f7c0ce3a3d93433d93e0190c0590`.

The macOS Intel-target build on Apple Silicon passed all 100 modeled
Intel owner cases, 127 MMIO planner cases, 102 ISA oracle cases and 16
workflow pinning cases. All 54 Python tooling tests passed. The linked
x86-64 consumer passed strict Hypervisor entitlement signature
verification. The Cargo log SHA-256 is
`7dfe7180267c19022641ddc11146e2c29ef9cc0395b579a12333105838b8b0c9`.

### Streaming stores on hosted Intel macOS

Both streaming profiles passed at
`64231ad19dfc9bf6dd728d8387b2ac23b77aedfb` in an untranslated Intel
process on virtualized macOS 15.7.9 (24G830), SDK 15.5. The restore cases
checked the re-emitted held write and its exact bytes before completing
it and reaching the first following instruction. The fault cases checked
the saved RIP and error code, exactly one guest #GP handler visit, and
continuation through IRET.

| Profile | Bytes | Direct | Restored | Faults | Hosted run |
| --- | ---: | ---: | ---: | ---: | --- |
| Legacy | 16 | 3 | 3 | 3 | [45116138845](https://github.com/HexRaysSA/rax/actions/runs/45116138845) |
| VEX.128 | 16 | 6 | 6 | 6 | [45116138484](https://github.com/HexRaysSA/rax/actions/runs/45116138484) |
| VEX.256 | 32 | 6 | 6 | 6 | [45116138484](https://github.com/HexRaysSA/rax/actions/runs/45116138484) |

Independent verification matched 4,896 engine inputs and 19 consumer
inputs to Git and checked the consumer's signature, entitlement and all
45 rows. The signed executable SHA-256 was identical across the runs,
`32588ee308bf51765f6563b461c44809e67946c1b059b5e26eb199238964f873`.

| Runtime artifact | Artifact SHA-256 | Observation SHA-256 |
| ---: | --- | --- |
| `14792705624` | `c75495bdb706661c315f051052f4ea33147d00e46aaa729f215cee51811a945e` | `ad6529032cdb61647d5faad2eab4304d337260b23130cebc72ae59564ad38634` |
| `14791784352` | `9d6a371b961235dd4238cf05e1ffdd8674413085af3814b3ae5f9925ff6d9758` | `42d2851855036373f743425e48d8e334da922e5427711f31d2781f12ad131ba2` |


The same signed build repeated all 130 ordinary vector cases after the
shared harness change. All 50 legacy rows and 80 VEX rows matched the
prior observation files byte for byte. Runtime artifacts `14792091707`
(legacy) and `14792350901` (VEX) have SHA-256 digests
`fae81ef664b561912ab5660b8f970f10dea822ac52ea6bbe429d256fb862302b`
and `e106a7ab8cee66745afcfb6d0421e1aac1b4e309563e602fd34d759bc4b818ba`.
[Hosted legacy repeat](https://github.com/HexRaysSA/rax/actions/runs/45116138869)
[Hosted VEX repeat](https://github.com/HexRaysSA/rax/actions/runs/45116138813)

## High and low XMM lane transfers

The memory forms of MOVLPS, MOVHPS, MOVLPD and MOVHPD transfer exactly
8 bytes. An SSE load preserves the other lane of the destination and its
upper YMM state. An AVX load reads the other lane from its explicit
merge source and clears the upper destination state. Stores publish the
selected lane and preserve all registers. The pending read stores the
eight merge bytes before device dispatch. Read completion and write
acknowledgment use the common bounded vector retirement path. The new
pending-read discriminant follows the existing variants. Payload selection
and merge use constant time and space.
[Intel SDM, Volume 2B, MOVHPD, MOVHPS, MOVLPD and MOVLPS](https://cdrdv2-public.intel.com/782151/253667-sdm-vol-2b.pdf)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The unaligned memory operand is eight bytes wide. | High | Use an operand at RDI+3 for both directions, both lanes, both prefixes and legacy, VEX2 and VEX3 encodings. Check the translated address and memory width. |
| The preserved lane is independent of the device reply. | High | Use separate destination, merge source and input values. Round-trip pending reads with both lanes, then complete with exactly eight bytes. Reject seven and nine bytes without register or RIP changes. |
| VEX.128 uses vvvv only for the load's merge source. | High | Reject L=1 and store encodings with nonreserved vvvv. Reject register-only forms at the device interface. |

The baseline rejected `44 0f 12 7f 03` before planning an MMIO load.
The candidate passed the full local `hvf_mmio`, `isa_oracle` and
`ci_actions_pinned` targets with 130, 102 and 16 cases, respectively.
On Intel Linux, `hvf_mmio`, `isa_oracle` and `x86_64` passed 28,793
cases with three ignored, zero filtered and zero failures. The
complete Cargo log SHA-256 is
`5b316f2a4549f594d44a89d6824c151233fc5cc35cd33624ea29933b5dca2521`.
The Intel macOS cross-target run passed 348 tests, including all 100
simulated SDK owner tests, and built and signed the Intel guest consumer.
All 54 probe-tool tests passed. The cross-target Cargo log SHA-256 is
`189bc0acb5af7e2cfce6a3ee5764b71ecbe3027d398769e5d65cde22d5d18564`.
An independent user-mode test on a physical Intel Xeon E5-1650 v3
confirmed the exact low and high lane behavior for all 16 legacy and
VEX2 forms. A KVM guest on the same host confirmed all 24 legacy,
VEX2 and VEX3 forms against RAM. KVM reported internal emulation error
1 before device dispatch for all 24 MMIO-hole attempts. The user-mode
and KVM log SHA-256 digests are
`12033c9d100b7fd6c284b0edceaf92a87ca1f8f3c3ef426f91fb0721150ac2fc`
and `ff145b1a95d27f3f5d24638649acd50f7e739df224bf92c10532caaaf08e7ce4`.

Hosted Intel macOS executed all 48 lane cases at
`1ce5f5a0ccfde47fcaff4903d05cd9e14a4ffc7b`. The cases covered 24 direct
transfers and 24 transfers completed by a fresh owner from a raw stopped-CPU
record. The signed consumer SHA-256 was
`d390d5e095a2f62f5df9cf5eff081456e28e7ca0d6bdd82c5e893a986ae05f7d`.
Verification matched 4,899 engine inputs and 19 consumer inputs to the
dispatched commit. The ordered lane observations SHA-256 was
`8cc519ffc9bb9457224ee7812ab8bb661239c71e4962c899b1d450a47fd1d10e`.
The host reported a GenuineIntel CPU, an untranslated process, and a
hypervisor guest. [Lane execution artifacts](https://github.com/HexRaysSA/rax/actions/runs/45123636044)

The broad profile independently passed all 952 cases with the same signed
consumer. Its ordered observations matched the earlier run byte for byte
at SHA-256 `f316c6b261debf8afb68c175859bfc438d4f71098ee3fae282361d71df7faec1`.
All 17 stage markers matched, including native startup IPIs, VMM-file
continuation and CPUID at 1, 2 and 4 vCPUs. The VMM-file cases capture
after guest shutdown.
[Broad execution artifacts](https://github.com/HexRaysSA/rax/actions/runs/45123636232)

## Pending XMM transfer in a native VMM file

The whole-VMM pending-XMM run at `e41891df` reached the hosted 45-minute
library build limit before guest entry. The artifact contains dependency
build and HVF availability records. The checkpoint workflow then built
the same test harness with only the required `hvf` feature enabled. It now
builds the `rax-vm` library tests with `hvf`, `debug` and the default guests.
Cross-building on Apple Silicon produced a signed Intel macOS harness
and listed the exact pending-XMM test. The cross-build Cargo log
SHA-256 is `4d252cad70768fdd5a844ae92306d8e49c6deb8cface8247cd0d891ad64c3be1`.
[Hosted build timeout](https://github.com/HexRaysSA/rax/actions/runs/45134222791)

Two later hosted Intel runs reached checkpoint capture. The artifact from
`349dc81a9` contains a two-vCPU VMM file with AP1 stopped at the pending
read and the original guest instruction replaced by UD2. The file
SHA-256 is `b5d92a20abef91d1d72828779daa1e32f3a4daaec3da2ac106ef7a09a36408fc`.
Both runs stopped at restore configuration validation because the fixture
set 16 MiB after constructing the configuration. The fixture now supplies
128 MiB through `VmConfig::from_sources`, which enforces the same minimum
as the restore path. The updated Intel macOS harness cross-built and
passed strict signature verification. All 16 workflow policy tests passed.
[First stopped AP1 capture](https://github.com/HexRaysSA/rax/actions/runs/45140821048)
[Second restore-validation failure](https://github.com/HexRaysSA/rax/actions/runs/45141965732)

The corrected run at `43e93dd77e1f787e37b5003bb041c7a765d433d7` passed
both file continuations. The workflow signed and verified the harness,
then ran it untranslated on a hosted Intel Core i7-8700B with macOS
15.7.9 and SDK 15.5. The test destroyed the source VM and removed its
kernel file before constructing the target from the checkpoint.

| Configured vCPUs | Restored vCPU | Pending transaction | Checkpoint SHA-256 |
| --- | --- | --- | --- |
| 2 | AP1 | `MOVLPD` read of 8 B | `ccff306f3c8bbb1531ac62f3e3dce41fb42dfc12bef65e01ab89fed5af0f7643` |
| 4 | AP3 | `MOVHPD` write of 8 B | `cea2ae31c0306011c1573e52cc12b059d1b6b5a27209180024831a760af117bc` |

| Assumption | Falsification probe |
| --- | --- |
| The target resumes a saved transaction from the VMM file. | Replace the stopped instruction with UD2 before capture, inspect the saved execution and HVF records and require `Vmm::run` to advance the selected AP to the instruction after shutdown. |
| The pending access completes once at the right address and width. | Require zero callbacks before resume, one matching read or write callback after resume, the expected XMM15 state and rejection of a second completion. |

Independent inspection confirmed both files' topology, stopped state and
UD2. The retained log SHA-256 is
`5d4aa1ae646ac35af1cddc2d467cb6429e87e6ff53aadefaef5f6451537e74e8`.
The signed harness digest reported by the workflow is
`7c275f15020b4a91de1869c7021f5879afa5e0fd16b9a8ae8661e96d40ead82d`.
The downloaded archive matched GitHub's SHA-256
`e17ea1e1fe194f82294c6405c5ba1a2a138de70ace60ed5dad33282124d41fd9`.
The fixture prepares the APs directly and reattaches a test MMIO device
on the target. Device-private restoration, guest-driven AP startup in
the same test, and bare-metal Intel macOS execution remain open.
[Passing native VMM-file execution](https://github.com/HexRaysSA/rax/actions/runs/45148465791)

### Legacy capture with a pending secondary MMIO exit

Hosted Intel run `45759324408` at `22dfee6aad54` passed the extended
file continuation. Legacy capture succeeds before the AP issues MMIO.
While the request is pending, it fails with the AP identity and performs no
device callback. The complete file restores on fresh owners with the source
VM and kernel removed, then `Vmm::run` dispatches the pending operation once.
The stopped read and write both transfer 8 B.

| Configured vCPUs | Restored vCPU | Transaction | Checkpoint SHA-256 |
| --- | --- | --- | --- |
| 2 | AP1 | `MOVLPD` read | `54e1430fa1c527cb8037ce37f988e27ba350516c513d2c64a4796bcf64b5bacf` |
| 4 | AP3 | `MOVHPD` write | `92bd0dece8ebb3937ed53fc056cf8fd4e0506a52709e3bda45248a73606abe5c` |

Independent archive inspection checked the public and private CPU counts,
the coordinator's online mask and the replacement `UD2` in both RAM images.
The downloaded ZIP matched GitHub's SHA-256
`dd8b544917b95b0a73028e3f7b3c658fe4f1db422481079743565578b4a8cb12`.
The runner used untranslated Intel macOS in a virtualized host. The later
warm-restore run exercises legacy rejection in a target with pending Intel
MMIO.
[Hosted Intel checkpoint job](https://github.com/HexRaysSA/rax/actions/runs/45759324408/job/139705341644)

### Warm restore with pending secondary MMIO

Hosted Intel run `45778197890` completed source capture for the two-vCPU
read case. The test stopped before warm restore because it looked for the
warm VM's pending `MOVHPD` write in the input request field. Intel HVF
stores a pending write in the output record with its instruction length.
The corrected fixture checks both fields for the stopped and restored CPUs.
It also verifies that the four-vCPU restore clears pending input and output
from the AP that becomes offline. LLVM independently assembles both lane
transfers as 6 B instructions.
[Failing hosted Intel fixture](https://github.com/HexRaysSA/rax/actions/runs/45778197890/job/139766937812)

The archived AP1 checkpoint contains both CPU records, online mask `[1, 1]`
and `UD2` in place of the original read. Its SHA-256 is
`f4268f66998b973d773f870923396fdcac90ca2adbdd193b90693c4f0824c67c`.

Hosted Intel run `45791687610` passed the corrected fixture at
`b59e6eaf75b367b33692de744e1a39ff0d1fa078`. Both legacy restore entry points
rejected the incomplete state while preserving the stopped target's CPU
packet, public CPU state, scheduler and RAM. Complete restore then replaced
the pending work and resumed the saved operation on the existing VM. At
four vCPUs, the restore took AP2 offline and cleared both of its pending I/O
fields. Both files also resumed on fresh owners using parallel host rounds
after the original kernel had been deleted. Each continuation observed one
device callback and checked the final RIP and XMM15.
[Passing hosted Intel checkpoint job](https://github.com/HexRaysSA/rax/actions/runs/45791687610/job/139812034242)

| Configured vCPUs | Saved operation | Work replaced in the existing VM | Saved online mask | Checkpoint SHA-256 |
| --- | --- | --- | --- | --- |
| 2 | AP1 `MOVLPD` read, 8 B | AP1 `MOVHPD` write, 8 B | `[1, 1]` | `826a82228db3f8a80f9205eac529bc26b4a071fbd07f35da0c5c2c946a6a3679` |
| 4 | AP3 `MOVHPD` write, 8 B | AP2 `MOVLPD` read, 8 B | `[1, 0, 0, 1]` | `432ba466dfa8bce58fa8a93f446d84b1b4dfc33145ad366584c7511084b6d400` |

An independent parser verified the public and private record counts, the
online masks and the replacement `UD2` in both RAM images. GitHub artifact
`15104332729` matched archive SHA-256
`20e27f3bc510ec360e9cf2db4b762e1a16d0bce9ed07624693b845b779b0c9a1`.
The signed harness SHA-256 was
`1b45e5aa310da296cd17cbcb95673bb812a06bde183e74529afdb6e9ded8bbd4`
and its MMIO log SHA-256 was
`da164f477cf6d8746c4fa8b3a9d7874f297430da7e60409a18e421238d045ce9`.
The runner used untranslated Intel macOS in a virtualized host. Bare-metal
Intel macOS, broader MMIO profiles and interrupt conservation remain open.

| Assumption | Falsification probe |
| --- | --- |
| The saved record holds the exact stopped operation and retirement frontier. | Check the read packet or the write packet and its 6 B instruction length. Require the other field to be empty and the RIP to point to the stopped instruction. Repeat on the existing and fresh VM. |
| Complete warm restore replaces the target's old work and CPU topology. | Restore a two-vCPU read over a pending write and a four-vCPU write over a different AP's pending read. Check the replaced RAM and CPU records, then require one device callback after restore. |

## Packed logical reads

Intel HVF handles device reads for the packed AND, AND-NOT, OR, and XOR
forms with PS, PD, and integer operands. Legacy SSE reads an aligned
16-byte operand, updates its destination XMM register and preserves the
upper YMM state. VEX.128 reads 16 bytes and clears the upper destination
state. VEX.256 reads 32 bytes and writes the full YMM result. Both VEX
encodings use the explicit vvvv source and accept unaligned operands.
The completion leaves RFLAGS and other registers unchanged. The pending
record retains the source bytes alongside the operation and width and
appends its discriminant after the existing wire variants. Bytewise
completion takes O(width) time and O(width) space, with width bounded at
32 bytes.
[Intel SDM Volume 2, ANDPS/ANDPD/PAND, ANDNPS/ANDNPD/PANDN, ORPS/ORPD/POR, XORPS/XORPD/PXOR](https://cdrdv2-public.intel.com/843829/325383-sdm-vol-2abcd-dec-24.pdf)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The memory operand is read-only and the vector length determines its width. | High | Plan legacy, VEX2 and VEX3 encodings with both VEX lengths. Check the exact address, width and operand roles. Test a write exit, register-only instructions and illegal prefixes. |
| Legacy alignment and destination preservation differ from VEX. | High | Run all 12 legacy operations on aligned RAM and require a fault at offset 3. Run all 48 VEX forms at offset 3, using distinct source and destination registers and populated upper lanes. |
| The pending input can retire once without refetching the instruction. | High | Restore into a fresh owner after replacing the original opcode with UD2. Check the re-emitted request, result bytes, PC and untouched flags and vector registers. Reject short and long replies without publishing a write or retiring. |

All 60 MMIO planning cases rejected the source operand before the fix.
The failing log SHA-256 is
`8f5041f624f46b5a28c222a96d6ac3991c9bcfb6487b92c94663a2f9f2598b11`.
An independent test on a physical Intel Xeon E5-1650 v3 executed all
60 encodings against ordinary RAM, verified every destination byte and
unchanged flags, and observed SIGSEGV for all 12 misaligned legacy
controls. The 60 ordered hardware result fingerprints have SHA-256
`a028d8357966a7cd97eac40c6f75410cb87f527661e572c8b78903228b1ffc2c`.

The complete Intel Linux runs passed 133 `hvf_mmio`, 102 `isa_oracle`,
and 28,561 `x86_64` tests. The x86-64 suite reported three ignored
cases. All three suites reported zero failures and zero filtered tests.
The combined log SHA-256 is
`07720149f7d9a637605658409f86991c88125a8e3a5afbf64f1c85da5d79b40b`.
The complete Intel Linux C API library suite passed 250 cases with five
ignored, zero failures and zero filtered. Its log SHA-256 is
`4abc0ae62c8efe00a9682c90e466acdb8b604f7589fa17c9e6d86a7b625b6a02`.

On Apple Silicon the Intel-target tests passed all 351 cases, including
100 simulated SDK owner cases and 16 CI pinning cases. The consumer
linked for Intel macOS and passed strict signature verification with
the Hypervisor entitlement. All 54 Python tooling tests passed.
The test log SHA-256 is
`c1be95f8a566ce29ec9a3a121adcf9d62f8e556e98610a02c611488750cff505`.
Hosted Intel macOS passed 132 cases at
`a201e8be7d7a03a37df9b4d2d83f8a5169ad596d`. The 60 direct cases and
60 fresh-owner restores independently matched the physical Intel RAM
fingerprints. All 12 misaligned legacy forms reported a guest fault at
the original RIP. Verification matched 4,901 engine inputs and 19
consumer inputs to the dispatched commit and checked the executable's
signature and Hypervisor entitlement. The executable SHA-256 was
`7e607b8fe99fa5ddea78f5ac2c54a5f3e7d9d2080bc70dc03ab48cb63ddafd1f`.
The ordered observations SHA-256 was
`ca06a8d927b8b872a3b9c9f5d1a9cc8e876af668224368d373db9f0e99ccca16`.
[Hosted packed logical execution](https://github.com/HexRaysSA/rax/actions/runs/45134602125)

## Packed bit-test reads

Intel HVF handles memory-source PTEST, VPTEST, VTESTPS and VTESTPD on
an MMIO hole. PTEST reads an aligned 16-byte operand. VPTEST accepts
VEX.W values zero and one. VTESTPS and VTESTPD require VEX.W=0 and use
only bit 31 or bit 63 of each element, respectively. Both VEX widths
accept unaligned operands and consume exactly 16 or 32 bytes. No
vector register is written. Retirement clears OF, SF, AF and PF,
sets ZF when the operands have no selected bits set in common, and
sets CF when every selected bit set in the device reply is also
set in the register operand. Other flags are preserved. The pending
record carries the original register bytes, flags, length and form.
Reduction takes O(width) time with width bounded at 32 bytes and
O(1) working space.
[Intel SDM Volume 2, PTEST, VPTEST, VTESTPD and VTESTPS](https://cdrdv2-public.intel.com/782156/325383-sdm-vol-2abcd.pdf)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| Memory is the second, read-only operand. | High | Vary all nine legal forms, then present a write exit, register-only form, reserved vvvv, missing mandatory prefix and illegal VEX.W. Confirm no device data is read during planning. |
| Legacy memory alignment and VEX width belong to the decoded form. | High | Vary all 15 misaligned offsets on the Intel reference and use unaligned x86 VEX controls. Check the guest fault RIP and the exact device request width. |
| A saved request retains the full reduction inputs and changes flags only. | High | Restore after replacing the opcode with UD2, exercise all four CF/ZF outcomes and check the original XMM and upper YMM bytes, unchanged unrelated RFLAGS, one retirement and rejection of short and long replies. |

The baseline rejected all nine encodings in the portable MMIO planner.
The failing log SHA-256 is
`0971edf902c1b07c58649775388e40f788b7561bd94597070a0eca0b94ada978`.
On a physical Intel Xeon E5-1650 v3 an independent process executed
36 ordinary-RAM flag cases, observed SIGILL for all four VEX.W=1
floating controls, and observed SIGSEGV at every misaligned legacy
offset. The 55 ordered hardware observations have SHA-256
`d2672ca52d96783954eb4033f4123d6b7c612bb52cec419f827c764d38c9fa6c`.

The complete Intel Linux suites passed 136 `hvf_mmio`, 102
`isa_oracle` and 28,561 `x86_64` tests with three x86-64 cases ignored
and zero failures or filtered cases. Cargo log SHA-256 is
`87b050bdedd47473d26eece240c59ada321001e5a829a023e6d5fdd3fc7bc4fa`.
The Intel macOS cross-target run passed 354 cases on Apple Silicon,
including all 100 simulated SDK owner cases and 16 CI pinning checks.
Its Cargo log SHA-256 is
`3861a8d925213fdf2e443ed2196a408c08fac3279170b404bbe2e91dcd6f105d`.
The cross-target guest consumer linked and passed strict signature and
entitlement checks. All 54 Python tooling tests passed. The complete
Intel Linux C API library suite passed 250 cases with five ignored,
zero failures and zero filtered. Its log SHA-256 is
`bd9b4ff898c54f04b7b64f9fdfee2e8f48c0e796ecdcf4d246b5357dbfcdcf97`.

Hosted Intel macOS passed all 73 cases at
`d69e2efb28bcc5042d016849a58179db7c35f4c1`. The 36 direct cases and
36 fresh-owner restores independently matched the physical Intel flag
results. The unaligned legacy control reported the original fault RIP.
Verification matched 4,902 engine inputs and 19 consumer inputs to
the dispatched commit and checked the executable signature and
Hypervisor entitlement. The executable SHA-256 was
`677c7949e9bdf274377b7a3a8cbdc6c6a5ba041e64bc5ffa66ef6447197e0bd2`.
The ordered observations SHA-256 was
`ae35bd61e771aa6164af072a1ed2823931b41d7bdbb90cf6de19332d62fa9ba0`.
[Hosted packed bit-test execution](https://github.com/HexRaysSA/rax/actions/runs/45139966944)

## Packed integer comparisons

Legacy SSE and VEX encodings of packed integer equality and signed
greater-than comparisons now admit one vector input from the device.
The decoder identifies the distinct legacy and VEX source registers
and the opcode map. Each 8-, 16-, 32- or 64-bit element becomes all ones
or all zeroes. Legacy forms preserve the upper YMM half, VEX.128 clears
it, and VEX.256 writes both halves. RFLAGS is unchanged. The existing
pending vector record appends a typed comparison operation after its
original operation values. Completion takes O(width) time and bounded
storage for a maximum width of 32 B.
[Intel SDM Volume 2B, PCMPEQB through PCMPEQQ and PCMPGTB through PCMPGTQ](https://www.intel.com/content/dam/www/public/us/en/documents/manuals/64-ia-32-architectures-software-developer-vol-2b-manual.pdf)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| Legacy and VEX operands have different source roles. | High | Compare a device reply with distinct XMM15 and XMM8 seeds. Check the destination, upper half, unchanged flags and exact next RIP. |
| Signed order is determined per element. | High | Rotate equal, negative, boundary and opposite-sign pairs through every vector position. Compare each lane against the hardware mask. |
| The pending read retains the original comparison. | High | Serialize the pending read and complete it once after restore, then require a duplicate reply to make no further writes. Replace the original opcode with UD2 in the native restore fixture. |

The parent rejected the metadata for all 24 selected legacy and VEX3
encodings. The regression log SHA-256 is
`e487208b2f63d435c3babc07add2618a6723fb8e28fd38e3000428c07c5a7d63`.
The physical Intel RAM oracle recorded 96 correct masks with unchanged
flags and eight legacy misalignment faults. Its ordered results have
SHA-256 `c7c15dbc88300b974e3f2c647a6d7526a8ed01063d9249980b3d824bc88be5ed`.

The unfiltered Intel Linux targets passed 137 `hvf_mmio`, 102
`isa_oracle` and 28,562 `x86_64` cases, with three ignored x86-64
cases. The Cargo log SHA-256 is
`4ae02b53c5cf1a4a9dc32962a3c4e5830a9988118f7b425f7ede4d2c9fa97ed2`.
On Apple Silicon the Intel macOS target passed 355 modeled and portable
tests, including 100 SDK-owner and 16 CI policy tests. The Cargo log
SHA-256 is `2f1c310b8a912252a6f1d632a50c2eadf0658eb51866e2ac0279f45493d119ec`.
All 55 Python tests passed and the Intel guest executable passed strict
signature verification.

Hosted Intel macOS passed all 104 cases at
`c01cfd0b0b6c2357035781cb40904b6b8bd3a0de`. The 48 direct and 48
fresh-owner pending read cases matched the independent physical Intel
RAM results. Eight legacy misalignment controls reached the guest fault
handler at the original instruction. Verification matched 4,902 engine
inputs, 19 consumer inputs and the signed, entitled executable with
SHA-256 `9990814b59bfb91ebf441be0f1a2965a58d897ac6d9f03c47b4e95e7ac6ab4ad`.
The ordered observations SHA-256 is
`0dc1462173443300f5058ee7a47ec027ae1f533be678513b4b07ed319e9de211`.
The process ran untranslated on Intel inside a hosting hypervisor.
[Hosted packed comparison execution](https://github.com/HexRaysSA/rax/actions/runs/45148267711)

## Packed integer addition and subtraction

Legacy SSE and VEX `PADDB/W/D/Q` and `PSUBB/W/D/Q` read one 16 B or
32 B device operand. Subtraction uses the legacy destination or the
explicit VEX register source as the minuend. Each lane computes its
result modulo 2^w, where w is 8, 16, 32 or 64 bits. There is no carry or
borrow across lanes. Legacy forms preserve the upper YMM half, VEX.128
clears it, and VEX.256 writes the full destination. RFLAGS is preserved.
The new operation values follow the existing comparisons in the pending
record. Completion takes O(width) time and bounded storage for at most
32 B of device input.
[Intel SDM Volume 2B, PADDB/PADDW/PADDD/PADDQ and PSUBB/PSUBW/PSUBD/PSUBQ](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The device operand supplies the second source and never receives a write. | High | Plan both VEX prefixes at both widths and the legacy forms. Check the selected source and destination, then present the same operand as a write exit. |
| Overflow and underflow wrap within the encoded lane width. | High | Rotate an all-ones plus one, zero minus one, signed boundary, and unequal operands. Check every result byte, all unrelated vector registers, RFLAGS and the following RIP. |
| The pending operation survives a fresh owner and legacy alignment still faults. | High | Serialize every encoding and complete once. The native profile replaces the opcode with UD2 before rebuilding the owner. Test all eight legacy forms at a misaligned address. |

All 40 legacy, VEX2 and VEX3 encodings failed baseline MMIO planning.
The regression log SHA-256 is
`8b446c71d5638a719bf95bc854f44bef74fad885bdde113321c2cfd31e788be8`.
The physical Intel Xeon E5-1650 v3 RAM oracle confirmed 160 operand
cases with unchanged flags and eight legacy alignment faults. Its
observation stream SHA-256 is
`bf563321c24809c4631f801cdb2f6d93361e241bd6943e5f91ee19507ef2f884`.

With the fix applied to `cd34ff1ca`, unfiltered validation on physical
Intel Linux passed 138 `hvf_mmio`, 102 `isa_oracle` and 28,562 `x86_64`
tests, with three `x86_64` tests ignored. Its log SHA-256 is
`242ddb2e2c289c2d7ba6b22cd22208a0d503ab1afce026a70f06cf87f0441091`.
The Intel Darwin cross-target run under Rosetta passed 138 `hvf_mmio`,
100 `hvf_intel_owner`, 102 `isa_oracle` and 16 `ci_actions_pinned`
tests. Its log SHA-256 is
`5617ea5dfbab5cd48cd5cb6ce49226a03c16c3e7ae696594e327ded39df34d12`.
The native consumer built and passed strict signature verification.
All 55 local Python tests passed.

Hosted Intel HVF run `45152935165` at
`7979b0e029b1d6172ab4eb0f9dd9a891a70f1f66` passed 160 direct reads,
160 reads completed on fresh native vCPU owners, and eight legacy
alignment faults. All 328 observations matched the independent physical
Intel RAM oracle. Verification matched the uploaded archives, signed
executable and hypervisor entitlement, 4,903 engine inputs and 19
consumer inputs. The observation stream SHA-256 was
`cd4b7d8a1f681d25f7debfa126cf81e1044821b54bab2340095f94d095b9b86e`.
The Intel process ran untranslated inside a hosted macOS VM.
[Hosted packed addition and subtraction execution](https://github.com/HexRaysSA/rax/actions/runs/45152935165)

## Packed saturating integer addition and subtraction

Legacy SSE and VEX `PADDSB/W`, `PADDUSB/W`, `PSUBSB/W` and
`PSUBUSB/W` read one 16 B or 32 B device operand. Subtraction uses
the legacy destination or the explicit VEX register source as its
minuend. Signed lanes clamp to −128 through 127 or −32,768 through
32,767. Unsigned lanes clamp to 0 through 255 or 0 through 65,535.
The largest intermediate is 131,070, so widening each lane to a signed
32-bit integer covers every sum and difference. Legacy instructions
require 16 B alignment and preserve the upper YMM half. VEX.128 clears
that half and VEX.256 writes the full register. RFLAGS is preserved.
The pending vector record appends the saturation operations after its
existing values. Completion takes O(width) time and bounded storage for
at most 32 B of device input. Intel HVF does not support MMX or EVEX device
operands of these instructions.
[Intel SDM Volume 2B, PADDSB/PADDSW, PADDUSB/PADDUSW, PSUBSB/PSUBSW and PSUBUSB/PSUBUSW](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The second operand supplies exactly one device read. | High | Exercise legacy SSE, VEX2 and VEX3 at each legal width. Check the register roles, reject a write exit and a register-only form, and require legacy misalignment to fault before requesting device data. |
| Saturation is independent in every lane. | High | Rotate distinct register and device inputs through each signed and unsigned limit and an in-range result. Compare each lane, the upper YMM half and unchanged RFLAGS. |
| The saved request contains enough state for one retirement. | High | Round-trip each pending operation, complete it twice and verify one register update and one RIP advance. Rebuild the native owner after replacing the instruction with UD2. |

All 40 encodings failed baseline MMIO admission. The regression log
SHA-256 is
`c8150cff2a01c6ae5869395d9037dee1a3f58680bed0787268fa89c97d70a23d`.
An independent physical Intel Xeon E5-1650 v3 RAM oracle confirmed
320 operand cases with unchanged flags and eight legacy misalignment
faults. The observation stream SHA-256 is
`27b2eb1489b3fb324465a0cd4742560987e25614e2dec0a71ad49e6264e1777b`.

On Apple Silicon under Rosetta the Intel macOS target passed all 141
portable MMIO tests. Their log SHA-256 is
`2ea1406bc7cd0a1a0da614f7f99a852d0d4907135c94b716869193c159dff426`.
All 55 Python host-tool tests passed. The Intel guest consumer linked
and passed strict signature and Hypervisor entitlement checks. The
`vector-saturating` workflow profile exercises 160 direct device reads,
160 reads completed on fresh vCPU owners and eight legacy alignment
faults.

Physical Intel Linux passed the unfiltered `hvf_mmio`, `isa_oracle`
and `x86_64` targets with 141, 102 and 28,562 cases, respectively.
Three `x86_64` cases were ignored. The Linux qualification log
SHA-256 is
`5ad29bbc95a3fa06a7b09748da890078bac68184ce2e2286f26adacc014e202d`.
The full Intel macOS cross-target run also passed 104 SDK-owner tests,
102 ISA-oracle tests and 16 Actions policy tests under Rosetta. The
combined cross-target log SHA-256 is
`dcf1f20ca4ddc36c523dc5b59a0de7626a52e0e4de91e76889ac77a137a0d8f9`.

Hosted Intel HVF run `45313352560` at
`1584b55ef3cad979fbdc556c2cb9944aa9806b70` passed all 160 direct
reads, 160 fresh-owner restores and eight legacy alignment faults.
All 328 observations matched the independent physical Intel RAM oracle.
Verification matched both uploaded archives, the signed executable and
Hypervisor entitlement, and all 4,920 engine inputs and 20 consumer
inputs to the dispatched revision. The observation stream SHA-256 is
`17c728b61b4f45028fecead4d642e48b4fe1f0e276681cf2b1521c9e120b3565`.
The executable SHA-256 is
`229f67a93cad45920e1a5b040d9cb5a3e8c9b938b993421bf14263e9ee837cb2`.
The job ran untranslated on Intel inside a hosted macOS 15.7.9 VM.
Bare-metal Intel macOS remains unverified.
[Hosted packed saturation execution](https://github.com/HexRaysSA/rax/actions/runs/45313352560/job/138174178991)

## Packed integer minimum and maximum

The Intel HVF MMIO planner admits the twelve signed and unsigned byte,
word and doubleword minimum and maximum mnemonics in legacy SSE and VEX
forms. Each selects one input element per lane and requests one 16 B or
32 B device read. Legacy SSE requires 16 B alignment and preserves the
upper YMM half. VEX.128 clears it and VEX.256 replaces the full
register. The operations preserve RFLAGS. The pending record appends
two operation values to retain the lane width and signedness. Completion
uses O(width) time and bounded storage for at most 32 B of input.
Intel HVF does not support MMX or EVEX device operands of these instructions.
[Intel SDM Volume 2B, sections PMAXSB through PMINUD, and Volume 2D, Table B-35](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The memory source has the encoded width, and each lane compares independently. | High | Check 12 legacy, 24 VEX3 and 8 VEX2 encodings. Rotate signed extrema, unsigned extrema and equal operands, with distinct legacy and VEX register roles. |
| A stopped owner can reproduce the pending result with no instruction reread. | High | Round-trip every descriptor through the typed codec and submit the reply twice. The native profile also replaces the instruction with UD2 before reconstructing the owner. |
| Legacy and VEX have different alignment and upper register rules. | High | Check upper-half preserve, clear and replacement. Send VEX reads at offset 3 B, reject legacy misalignment during planning, and check the guest fault on Intel HVF. |

At parent `3a246941a`, all 44 memory encodings failed MMIO admission.
The unfiltered baseline passed 141 tests and failed the new regression.
Its log SHA-256 is
`b9291462b3cfdbb233871817b30b36d34659a195acd5e46420577617feeb8bea`.
The repaired Apple Silicon build passed 142 MMIO, 102 ISA-oracle,
16 Actions policy and 28,561 x86-64 tests. Three x86-64 tests were
ignored. All 55 Python HVF tool tests passed. The cross-built Intel guest
consumer linked and passed strict signature verification. The
`vector-min-max` profile expects 176 direct reads, 176 fresh-owner
completions and 12 guest alignment faults.

An independent RAM executable under Rosetta matched all 176 result and
flag checks. Rosetta allowed all 12 misaligned legacy cases, so that
run qualifies result bytes and flags only. The physical Intel Linux
host was unreachable from this session. The observation stream
SHA-256 is
`aa082edda24bed64dc24b8231e35223bfd3920477c2771173bd8cbc59370b44c`.

The hosted Intel job at `bd7f3ffcbe978b67fa7b0a1ba321f6308f7aa7f4`
passed all 364 cases. The untranslated Intel process ran inside a macOS
15.7.9 VM (build 24G830). All 176 direct and 176 reconstructed-owner
destination signatures matched the independent RAM run. The 12 legacy
misalignment cases reported guest #GP(0) at RIP `0x10000`. Bare-metal
Intel macOS remains unverified.
[Hosted minimum and maximum execution](https://github.com/HexRaysSA/rax/actions/runs/45318040784/job/138189559507)

Verification checked both artifact ZIP digests against GitHub metadata,
the Hypervisor entitlement, the executable signature, and the hashes of
4,921 engine input paths and 20 consumer input paths at the tested
revision. The 364-row execution stream SHA-256 is
`63b3cc22c31f61b36670b876d3ed59d687347ed1aab638f74bb035d7b3d03a45`.

## Packed uniform shifts with a device count

Intel HVF plans one 16 B device read for each legacy SSE and VEX memory
form of PSLLW/D/Q, PSRLW/D/Q, and PSRAW/D. VEX.256 reads a 32 B source
register and still reads 16 B from the device. Only the low 64 bits of
the reply supply the unsigned count shared by every lane. Logical
shifts zero the lane at or above its width. Arithmetic right shifts
saturate the count at the lane width minus one. The operations
preserve RFLAGS. Legacy SSE preserves the upper YMM half, VEX.128
clears it, and VEX.256 replaces it. VEX.W is ignored.
[Intel SDM Volume 2B, PSLLW through PSRLQ](https://cdrdv2-public.intel.com/782151/253667-sdm-vol-2b.pdf)

The decoder, address validation, data-breakpoint range, live SDK exit,
and pending-read descriptor use the encoded count operand width. The
checkpoint appends one operation variant and holds the captured source
register and instruction length alongside the destination. Completion
takes O(n) time for n lanes and bounded storage for a 32 B result.
MMX, EVEX, immediate, register-count and per-element shifts are outside
this MMIO profile.

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The count read is exactly 16 B even with a YMM destination. | High | Place the last count byte at a page boundary with RAM immediately after it. Verify the saved descriptor width and reject both 15 B and 32 B replies before any architectural write. |
| The instructions use the full low qword and ignore the high qword. | High | Set the high qword to all ones and exercise counts 0, 1, width minus 1, width, width plus 1, 256, and 2^64 minus 1 across all 56 encodings. |
| The captured request is sufficient to retire once. | High | Serialize every descriptor, reload it, and submit the same reply twice. The native profile replaces the original opcode with UD2 before restoring a fresh SDK owner. |
| The selected memory forms have distinct alignment and upper-register behavior. | High | Reject misaligned legacy SSE during planning and check #GP(0) in the native guest. Use unaligned VEX reads and inspect the full vector banks and RFLAGS before and after completion. |

At parent `33c1dd8d3`, all 56 encodings failed MMIO metadata
admission. The baseline log SHA-256 is
`360fad236fced8e233235815bb3d72eb5be745d4b0fa22e62115a68de3fb1b0d`.
The repaired Apple Silicon build passed 144 MMIO, 102 ISA-oracle,
16 Actions policy, and 28,561 x86-64 tests. Three x86-64 tests were
ignored. All 55 Python HVF tool tests passed.

An independent RAM executable under Rosetta matched 392 results,
upper register halves, and before/after RFLAGS pairs. Its observation
stream SHA-256 is
`68bcbac5b403ce36464518db90136f4e410c4cdcf49a5254fd767c2f009174af`.
The Intel macOS cross-target `hvf_intel_owner` and `hvf_mmio` targets
passed 104 and 144 tests, respectively, under Rosetta. The owner
target supplies model SDK calls. The verification log SHA-256 is
`5609fb8ed6a800c1f425db48f78def33777e514fc76a29c502fdd22645e5a3bc`.
The guest consumer cross-built from `0d6097e60` and passed strict
signature verification. Its executable SHA-256 is
`ffd0aedf792ba587cbf7af9fe381b3b149d3dffa66c17a7a5614638250dabce8`.
At `870127acc`, the `vector-uniform-shifts` profile passed 392 direct
reads, 392 fresh-owner completions, and eight legacy alignment fault
cases on virtualized Intel macOS. All 784 direct and fresh-owner
results matched the independent RAM fingerprints. The prepared source,
signed executable and both archives were verified. The execution archive
SHA-256 is `051c833718a8c165edb373b625822944765cb6f686ad8da71cd78a02ff3038f7`.
[Hosted uniform-shift execution](https://github.com/HexRaysSA/rax/actions/runs/45478645398/job/138745518634)

## AVX2 per-element shifts with device counts

Intel HVF supports the AVX2 VEX memory forms of VPSLLVD/Q, VPSRLVD/Q, and
VPSRAVD. The instruction requests 16 B with an XMM destination or 32 B
with a YMM destination. Each destination element uses the full unsigned
32-bit or 64-bit count in the corresponding little-endian device
element. Logical shifts produce zero when the count reaches the element
width. Arithmetic right shifts at that boundary produce the sign fill.
The VEX.128 form clears the upper half of the destination YMM register.
The VEX.256 form replaces the full register. RFLAGS are preserved.
[Intel SDM Vol. 2C, VPSLLVW through VPSRLVQ](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

The pending-read descriptor derives the input width from the vector
encoding and stores the source vector, destination and instruction
length. Completion processes at most eight
lanes in O(n) time for n lanes and uses a fixed 32 B result buffer. The
new operation follows the existing wire variants. The supported VEX
encodings use map 0F38 with mandatory prefix 66. The public instruction
metadata API reports all three operands and the encoded count width
for both memory and register forms. Register forms use the ordinary
execution path. Intel HVF does not support EVEX device operands of these
shifts.

| Assumption | Dependent behavior | Validation probe |
| --- | --- | --- |
| VEX.L determines the device width for this family. | The requested width is 16 B or 32 B. | Place the read across a page boundary and RAM immediately after it. Move RAM one byte earlier and require planning to reject before any device access. |
| Each lane consumes its own full-width count. | Large counts zero logical lanes or sign-fill arithmetic lanes. | Rotate counts 0, 1, width minus 1, width, width plus 1, 256 and the all-ones element through all lanes. |
| The saved source is sufficient for completion. | A pending read can write and retire once after restore, including when source and destination alias. | Restore each descriptor, submit the reply twice and verify one write and one retirement. Reject replies one byte short or long. |

The baseline rejected all 30 legal cases in the MMIO planning matrix.
The Apple Silicon build passed 146 MMIO, 102 ISA-oracle, 16 Actions
policy, and 28,561 x86-64 tests, with three x86-64 cases ignored.
The Intel-target build passed all 100 owner model tests and all 146
portable MMIO tests under Rosetta. All 55 Python HVF tooling tests
passed. The C API suite passed 259 tests with 21 ignored. An independent
RAM probe executed 140 raw x86-64 cases under Rosetta and matched the
full vector results and before/after RFLAGS. At `870127acc`, the
`vector-variable-shifts` profile passed 70 direct guest reads and 70
fresh-owner checkpoint completions on GitHub-hosted Intel macOS.
[Hosted variable-shift execution](https://github.com/HexRaysSA/rax/actions/runs/45478695798/job/138745701864)

## Packed integer unpack with a device operand

Intel HVF supports the SSE2 PUNPCKL/H forms and their VEX.128 and
VEX.256 equivalents for 8-, 16-, 32-, and 64-bit elements. The MMIO
path reads the full 16 B or 32 B encoded memory operand. Within each
16 B lane, it alternates elements from the selected 8 B halves of the
register and device operands. The result preserves RFLAGS. Legacy SSE
preserves the upper YMM half, VEX.128 clears it, and VEX.256 replaces
both halves. [Intel SDM Volume 2B, PUNPCKHBW and PUNPCKLBW](https://cdrdv2-public.intel.com/782151/253667-sdm-vol-2b.pdf)

The pending read stores the register operand and appends two operation
variants to the existing checkpoint format. Completion takes O(w) time
and uses a w-byte result buffer for w equal to 16 or 32 B.

| Assumption | Impact | Validation probe |
| --- | --- | --- |
| The device read width follows the encoded memory operand. | High | Check the planned width and reject writes, wrong prefixes and unsupported operand forms. |
| VEX.256 selects halves independently in both lanes. | High | Use distinct bytes across both operands and all lanes, then compare the full YMM result and RFLAGS against two independent RAM patterns under Rosetta. |
| A restored read can complete without decoding the original instruction. | High | Round-trip the pending descriptor and submit the reply twice. The native profile also replaces the original instruction with UD2 before restoring a fresh owner. |

At parent `646a25452`, all 40 legal encodings failed MMIO metadata
admission. The baseline log SHA-256 is
`278ad984c1b32445f625aeb80b6ed9f65a8a88ef20dbf93347c3675293b8c71f`.
The independent RAM probe matched 80 results and RFLAGS pairs. Its
observation stream SHA-256 is
`50eeba1759a2b951d921ec68174f9d7ed61cdc411bc400fb70110b35be40ea99`.
The Apple Silicon build passed 147 MMIO and 28,561 x86-64 tests, with
three x86-64 tests ignored. All 55 Python HVF tool tests passed.
The Intel-target guest cross-built and passed strict signature verification.
At `870127acc`, the `vector-unpack` profile passed 40 direct reads, 40
fresh-owner checkpoint completions, and eight legacy alignment fault cases
on GitHub-hosted Intel macOS.
[Hosted unpack execution](https://github.com/HexRaysSA/rax/actions/runs/45478730327/job/138745819912)

## Packed integer multiplication with a device operand

Intel HVF handles the memory forms of PMULLW, PMULHW, PMULHUW,
PMULUDQ, PMADDWD, PMULLD, PMULDQ, PMULHRSW, and PMADDUBSW in legacy
SSE and VEX encodings. The device read covers the full 16 B or 32 B
encoded operand even when an operation uses only the even doublewords.
The low-product and signed pairwise sum operations wrap to their
destination width. PMULHRSW rounds the signed word products before
truncation. PMADDUBSW multiplies unsigned register bytes by signed
device bytes and clamps each adjacent sum to the signed 16-bit range.
Legacy SSE preserves the upper half of the destination YMM register,
VEX.128 clears it, and VEX.256 writes both halves. RFLAGS are preserved.
[Intel SDM Volume 2B, PMADDUBSW through PMULUDQ](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

The pending read captures the source vector, destination, and
instruction length. Completion uses O(w) time and a fixed 32 B result
buffer, where w is the encoded operand width in bytes. The new
operation follows the existing checkpoint variants. MMX and EVEX
encodings are outside this profile.

| Assumption | Dependent behavior | Validation probe |
| --- | --- | --- |
| The encoded vector width determines the full read size. | The device supplies 16 B or 32 B, including any lanes ignored by the operation. | Check the planned width for all 55 encodings and reject write exits, wrong prefixes, and unaligned legacy reads. |
| Signedness, wraparound, and saturation apply independently to each result element. | Each product or pairwise sum matches the architecture, including endpoint cases. | Compare the full XMM or YMM destination and the before/after RFLAGS against two RAM operand patterns per encoding. |
| The retained source vector is sufficient to retire the instruction. | A completed read updates the destination and advances the instruction pointer once. | Serialize and reload the pending read and submit the reply twice. The native profile also replaces the original instruction with UD2 before restoring a fresh owner. |

At parent `1c46b4fcb`, all 55 legal encodings failed MMIO metadata
admission. The baseline log SHA-256 is
`00218da9187e3c2d796eeacac4bf7defadd8c027eb3ef4a28116a2c1ee434b8c`.
The independent x86-64 RAM probe under Rosetta matched all 110 vector
results and RFLAGS pairs. Its observation stream SHA-256 is
`401154183c32f63ec23f431da3ad2a43ccff39b7c65dbdb4be6c24341f16af0d`.
The Apple Silicon build passed 149 MMIO, 102 ISA-oracle, 16 Actions
policy, and 28,561 x86-64 tests. Three x86-64 tests were ignored. All
55 Python HVF tool tests passed. The Intel macOS guest consumer cross-built
and passed strict signature verification. Its executable SHA-256 is
`ac228aecd29ed97e922986f3f9aedc40b6edac3d98c46c1f51a5b62bae5a9f0b`.
At `870127acc`, the `vector-multiply` profile passed 110 direct reads, 110
fresh-owner checkpoint completions, and nine legacy alignment fault cases
on GitHub-hosted Intel macOS.
[Hosted multiply execution](https://github.com/HexRaysSA/rax/actions/runs/45478777263/job/138745997273)

## Packed byte shuffle with a device control operand

Intel HVF handles XMM `PSHUFB` and VEX.128 and VEX.256 `VPSHUFB`
memory forms. Each control byte selects a byte in its own 16 B lane
using bits 3:0, or produces zero when bit 7 is set. The full encoded
control operand is read once. The SSE form requires 16 B alignment
and preserves the upper half of the destination YMM register. VEX.128
clears that half, and VEX.256 replaces both halves. RFLAGS are preserved.
[Intel SDM Volume 2B, PSHUFB](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

The pending read retains the shuffle source before the device access.
The operation follows the previous packed operations in the checkpoint
encoding. Completion takes O(w) time and uses a w-byte result buffer for
w equal to 16 or 32 B.

| Assumption | Dependent behavior | Validation probe |
| --- | --- | --- |
| VEX.W is ignored for both lengths. | W=0 and W=1 request the same width and select the same operands. | Decode and prepare both encodings at each length. |
| The control is lane-local. | VEX.256 never selects data from the other 16 B lane. | Use distinct source bytes in each lane and compare the full destination against x86-64 RAM execution. |
| The retained source is sufficient at completion. | A pending read completes once after a checkpoint round-trip. | Decode the saved pending descriptor, submit the reply twice, and verify one register write and retirement. |

The `vector-shuffle` native profile runs five direct reads, five
fresh-owner checkpoint continuations, and a misaligned SSE guest #GP
control. It uses the same operands as the portable planner tests.

At parent `c616f1fb0`, the two regression tests failed because the MMIO
metadata decoder did not recognize the shuffle. The baseline log SHA-256
is `47955693667cab7b3020e2184d3dcbc646a757efd139e5cd983216838e7f9157`.
The Rosetta RAM probe covered every control byte value at each width
and matched all 85 complete YMM and RFLAGS observations. The stream
SHA-256 is `e27b0fec1a5854e185158c5d899b59ac7367c1e15f4f4ef1ed99e220ce322770`.
The Apple Silicon build passed 151 MMIO, 102 ISA-oracle, 16 CI-policy,
and 28,561 x86-64 tests, with three x86-64 tests ignored. All 55 Python
HVF tool tests passed. The Intel macOS guest consumer cross-built and
passed strict signature verification.

At `36379389b`, the hosted Intel macOS run passed all 11 cases. Its
execution record identifies a native Intel process in a virtualized host
and matches the local source and consumer digests. The execution artifact
SHA-256 is `cd8c1f35991bf17a1948ba27e414c28a3d139728ef2d27381dacdd119dadeba9`.
[Hosted shuffle execution](https://github.com/HexRaysSA/rax/actions/runs/45524791799/job/138905342889)

## Two-source packed shuffles with immediate control

The Intel MMIO planner handles the legacy XMM and VEX.128/.256 memory
forms of `SHUFPS`, `SHUFPD`, and `PALIGNR`. Each instruction projects one
read-only device operand of 16 or 32 bytes. The pending record carries the
immediate and first source until the device reply arrives. The existing
completion path writes the result and advances RIP once. Legacy XMM writes
preserve the upper lane. VEX.128 zeroes it and VEX.256 writes both lanes.

| Instruction | Control and lane rule | Validation probe |
| --- | --- | --- |
| `SHUFPS` | Four two-bit selectors are reused in each 128-bit lane. The first two results select from the register and the last two from the device reply. | Use distinct inputs and compare all 256 controls at every width. |
| `SHUFPD` | Each 128-bit lane takes two one-bit selectors, one per source. VEX.256 uses bits 3:2 for the upper lane. | Vary both lanes' selections independently and set the unused high control bits. |
| `PALIGNR` | Each 128-bit lane shifts the concatenated register and device bytes by an unsigned count, with device bytes in the low half. | Check counts 0, 16, 31, 32 and 255 on both lanes. |

The register and memory roles and alignment rules follow Intel SDM revision
086, Volume 2B, pages 4-223 through 4-225 and 4-642 through 4-650.
[Intel instruction reference](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

The parent rejected legacy `SHUFPS` metadata as unsupported. The translated
x86-64 RAM probe under Rosetta matched full YMM and RFLAGS for all 2,304
cases, covering every immediate in each of nine encoding forms. The
observation stream SHA-256 is
`3b9210eedb3f59058b3d924c8f386850ebaa9124ecfaca8422a3dc674b2fed34`.

The `vector-immediate-shuffle` Intel HVF profile exercises all nine forms
directly and after restoring the pending read into a fresh CPU owner. Three
legacy misalignment controls check that the guest takes #GP.

The Apple Silicon build passed 154 MMIO, 102 ISA-oracle, 16 CI-policy,
and 28,561 x86-64 tests, with three x86-64 tests ignored. All 55 Python
HVF tool tests passed. The Intel macOS guest consumer cross-built and
passed strict signature verification.

At `70cb0ff9e`, the hosted Intel macOS run passed all 21 cases. The
execution record identifies a native Intel process on a virtualized host
and matches the local engine source, consumer and support digests. The
direct and restored destination fingerprints match the independent RAM
observations. All three legacy misalignment cases took #GP. The execution
artifact SHA-256 is
`3a81b4fd3300d22a7819c82256baa3898fbed40a21f06bdb6517d2756d67b514`.
[Hosted immediate-shuffle execution](https://github.com/HexRaysSA/rax/actions/runs/45534894120/job/138938975892)

## Packed blends with immediate control

The Intel MMIO planner handles the legacy and VEX memory forms of
`BLENDPS`, `BLENDPD` and `PBLENDW`, and the VEX.W0 forms of `VPBLENDD`.
Each form requests a single 16 B or 32 B device read, including when the
immediate selects zero elements from the device. The pending descriptor
retains the immediate and the first source. The completion path writes
the vector and retires the instruction once.

| Form | Mask indexing | Verification |
| --- | --- | --- |
| `BLENDPS` and `VPBLENDD` | One bit per 32-bit element across the vector. | Independently vary all eight bits at 128 and 256 bits. |
| `BLENDPD` | One bit per 64-bit element across the vector. | Vary unused high bits and the selections in both halves. |
| `PBLENDW` | One bit per 16-bit element, reused in each 128-bit half. | Supply distinct inputs in both halves and compare all 256 masks. |
| Legacy and VEX destination state | Legacy preserves the old upper half. VEX.128 clears it and VEX.256 writes it. | Check the full YMM result and reject misaligned legacy, reserved VEX.W1 `VPBLENDD`, and register-only forms at the planner boundary. |

The instruction descriptions are in Intel SDM revision 086, Vol. 2A,
pp. 3-96 through 3-99, Vol. 2B, pp. 4-242 through 4-243, and Vol. 2C,
pp. 5-444 through 5-445. The legacy memory operands require 16 B alignment.
VEX.W is ignored for the three instructions that also have legacy forms.
[Intel instruction reference](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

The parent rejected legacy `BLENDPS` before planning the device read.
The independent Rosetta RAM probe covered 4,352 encoding and mask pairs
at two placements each, including a source ending at an inaccessible
page. All 8,704 observations matched full YMM results and preserved
RFLAGS and MXCSR. The SHA-256 of the full vector results in form and mask
order is
`6a57bb9dc894bf9086023b04340cde3e586c52795b663ce5d4f8bf58a26483ad`.
The verifier and raw observations are in
`/Users/int/dev/rax-audit-work/four-findings-hvf-immediate-blend-2026-11-26/`.

The `vector-immediate-blend` hosted Intel profile selects masks 0x00,
0xa5 and 0xff for each of the 17 forms. It exercises direct completion
and a separate restore into a fresh CPU owner, and checks three legacy
misalignment faults inside the guest.
The Apple Silicon build passed 172 MMIO, 102 ISA-oracle, 16 CI-policy
and 28,561 x86-64 tests, with three x86-64 tests ignored. All 55 Python
HVF tool tests passed. The Intel macOS consumer cross-built and passed
strict signature verification.

Hosted Intel macOS run `45754610462`, attempt 1 at `e5b5be0ef`, passed
51 direct reads, 51 pending reads restored into fresh CPU owners, and
three guest #GP controls. The observed device widths and full destination
fingerprints matched the independent RAM reference. The verifier checked
the signed Intel consumer, pinned engine and profile sources, and both
artifact hashes. The runtime report identifies a virtualized Intel host.
The execution artifact SHA-256 is
`74bfa8542e059bdebd64e2a80ab4bebaf71b885e283d50371f08f87bff956fe2`.
[Hosted immediate-blend execution](https://github.com/HexRaysSA/rax/actions/runs/45754610462/job/139690190862)

## Packed blends with a register mask

Intel HVF projects one 16 B or 32 B device read for legacy and VEX.W0
`BLENDVPS`, `BLENDVPD` and `PBLENDVB`. The legacy mask is XMM0.
VEX identifies the mask in the high nibble of the last instruction byte.
The low nibble has no selection effect. The vCPU reads the first source
and mask while stopped at the exit, before publishing the device request.
It retains one sign bit per element in the pending read alongside the
first source. A device reply uses those captured values and retires the
instruction once. The pending wire format appends a vector operation
discriminant and uses the existing read envelope.

| Assumption | Falsification probe |
| --- | --- |
| The mask uses the top bit of each byte, doubleword or quadword. | Vary the other bits, test zero and full selection, and select individual low and high elements. |
| All source values belong to the pending read. | Alias the VEX mask with the first source and the destination. Round-trip the pending read and compare the full YMM vector. Send the device reply twice and require one retirement. |
| VEX.W1 and legacy misalignment do not issue device reads. | Present reserved W, missing prefix, register-only and misaligned forms to the planner and check that device memory is never consulted. |

The instruction definitions are in Intel SDM revision 086, Vol. 2A,
the `BLENDVPD` and `BLENDVPS` entries, and Vol. 2B, the `PBLENDVB`
entry. [Intel instruction reference](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

The parent returned unsupported metadata for legacy `BLENDVPS`.
The Rosetta RAM probe ran 255 input cases at two placements, including
the end of a readable page. All 510 observations matched full YMM
results and preserved RFLAGS and MXCSR. The concatenated vector results
for the first placement have SHA-256
`1c0772b6b25e06c5bcc2b1117519d260025295a34e74fab84885fe9579f27405`.
The source, encodings and raw results are in
`/Users/int/dev/rax-audit-work/four-findings-hvf-register-blend-2026-11-26/`.
The hosted `vector-register-blend` profile exercises those input cases
directly and after restoring the pending read into a fresh CPU owner.
It also exercises three legacy misalignment faults.
The Apple Silicon build passed 175 MMIO, 102 ISA-oracle, 16 CI-policy
and 28,561 x86-64 tests, with three x86-64 tests ignored. All 55 Python
HVF tool tests passed. The Intel macOS consumer cross-built and passed
strict signature verification.

Hosted Intel run `45756410639` at `4baf5cf6cff6` passed 255 direct reads,
255 fresh-owner continuations and three guest general-protection faults.
The 510 transfer results matched the independent Rosetta RAM fingerprints.
The exact source, executable digest and both downloaded artifacts were
verified. The execution artifact SHA-256 is
`f7357c46cdfaac53aa6a7f9bea1150d01424a51c1fde3e890dd44f590d9f3318`.
The runner reported a virtualized Intel host.
[Hosted register-mask blend execution](https://github.com/HexRaysSA/rax/actions/runs/45756410639/job/139695959776)

## Two-source 128-bit lane permutations

Intel HVF projects one 32 B device read for the VEX.256.W0 memory forms of
`VPERM2F128` and `VPERM2I128`. The pending record carries the first source
and the immediate. The device reply supplies the second source. Each
destination half selects from the four input halves or becomes zero.
The completion writes the full YMM destination and advances RIP once.
The permutation takes constant time and uses fixed-size storage.
[Intel SDM revision 086, Vol. 2C, pp. 5-503 through 5-506](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Assumption | Falsification probe |
| --- | --- |
| Bits 1:0 and 5:4 select the low and high destination halves, respectively. Bits 3 and 7 override their selectors with zero. | Exercise all 256 controls for each opcode with distinct bytes in all four input halves. Toggle the ignored bits 2 and 6 and compare the full YMM result. |
| The full source is read even when neither output half uses it. | Run the RAM reference with a source whose last byte is in an inaccessible page. Check both the zeroing control 0x88 and the first-source-only control 0x00 for each opcode. Check a 32 B device request at the planner. |
| The pending read retains the captured input and retires once. | Serialize and restore the read, replay a duplicate reply, and check one full YMM write and one retirement. Reject an inconsistent 128-bit descriptor. |
| The encodings require 256-bit length, W0 and mandatory 66. | Change those fields separately. Confirm the register form still decodes and cannot produce a device read. |

The parent rejected `VPERM2F128` at metadata decode. The Rosetta RAM
reference produced 1,024 observations at two placements. All four
cross-page guard probes faulted when byte 32 was inaccessible. The
contiguous references preserved RFLAGS and MXCSR. The 512 full vectors
at the first placement have SHA-256
`c75e2212d0cf632e5e47c206b4f665aed25e4487ace402f51239aeb1a3500174`.
The sources and raw results are under
`/Users/int/dev/rax-audit-work/four-findings-hvf-permute-halves-2026-11-26/`.

The `vector-permute-halves` hosted profile covers each of the 25 pairs of
distinct half actions for both opcodes, directly and after restoring into
a fresh CPU owner. The profile defines 100 guest cases.

The Apple Silicon build passed 177 MMIO, 102 ISA-oracle, 16 CI-policy and
28,561 x86-64 tests, with three x86-64 tests ignored. All 55 Python HVF
tool tests passed. The Intel macOS guest consumer cross-built and passed
strict signature verification. These local checks used a tree based on
`4baf5cf6c`. The HVF changes were preserved byte for byte when advancing
past an unrelated Windows change before publication.

Hosted Intel run `45758023326` at `d12aaa25a927` passed all 100 cases.
For each of the 50 direct reads and 50 fresh-owner continuations, the
32 B request and result matched the independent Rosetta RAM reference.
The exact source, executable digest and both downloaded artifacts were
verified. The execution artifact SHA-256 is
`415ac9a16b7aef74808201a1521dbad6a2e451fecb083987d6f42d3a826aa9af`.
The runner reported a virtualized Intel host.
[Hosted lane-permutation execution](https://github.com/HexRaysSA/rax/actions/runs/45758023326/job/139701170044)

## Full-register AVX2 permutations

Intel HVF projects one 32 B device read for each of these VEX.256 memory
forms. The operation selects across the full YMM source. The pending
read captures the selectors before device dispatch. Completion writes
the destination once, advances RIP by the instruction length and leaves
RFLAGS unchanged. It uses fixed-size storage and time proportional to
the 32 B result.

| Instruction | Selector | VEX fields |
| --- | --- | --- |
| `VPERMPS`, `VPERMD` | Low three bits of each 4 B lane in the register operand | W0, `vvvv` selects the register |
| `VPERMQ`, `VPERMPD` | Four consecutive 2-bit fields in the immediate, from least to most significant | W1, encoded `vvvv` is `1111` |

[Intel SDM revision 086, Vol. 2C, pp. 5-509, 5-531, 5-535 and 5-538](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Assumption | Falsification probe |
| --- | --- |
| A 32 B read supplies the entire operand, including when a selector repeats one lane. | Compare two unaligned RAM placements. Put byte 32 in an inaccessible page and require a fault. Check the address, width and read direction in the MMIO path. |
| Each selector copies its lane without an FP operation. | Compare all 256 immediates per qword opcode and 16 seeded index vectors per dword opcode against the RAM result. Verify RFLAGS and MXCSR in the RAM probes. |
| Encodings require L1, the specified W bit and mandatory 66. | Change each independently and require rejection. Change reserved `vvvv` for each immediate form. Compare a valid register form and reject its use for an MMIO exit. |
| The saved read retains the selected operation and the captured selector. | Serialize and reload each pending read. Reject a 128-bit descriptor. Send a short reply and verify no retirement, then send a complete reply and a duplicate to a separate restored copy and require exactly one YMM write and retirement. |

The parent `933d0a9ad` rejects the first `VPERMPS` device case at
metadata decode. The Rosetta RAM reference produced 1,088 observations
across 544 instruction cases at two placements. All four inaccessible
last-byte probes faulted. The SHA-256 digest of the 544 vectors in case
order is `5e5e6dc2ef8139990934f98c94c891fa306d605f5f98a275d22cc3a2defeab01`.
Raw sources and results are under
`/Users/int/dev/rax-audit-work/four-findings-hvf-full-permutations-2026-11-26/`.

The `vector-full-permutation` hosted profile defines 96 Intel HVF cases.
It runs 48 opcode and selector combinations, each directly and after
restoring into a fresh CPU owner with the original instruction replaced.
It checks the 32 B request, the full vector bank, RFLAGS and retirement.

The Apple Silicon build passed 180 MMIO, 102 ISA-oracle, 16 CI-policy
and 28,561 x86-64 tests, with three x86-64 tests ignored. All 55 Python
HVF tool tests passed, as did library Clippy with warnings denied. The
Intel macOS guest cross-built and passed strict signature verification.
Local gates used a candidate based on `933d0a9ad`.

Hosted run `45802151298` passed at
`538ce19ad5e4d3302005746a2e38478b95688cdd` on a virtualized Intel host.
All 48 direct and 48 fresh-owner cases reported a 32 B read and matched the
independent RAM reference. The verifier checked the case ordering, source
revision, archive digests, executable signature and hypervisor entitlement.
The raw observations have SHA-256
`a58cc438602e45bf92ed6c8ba3d3a56d6840d1acc1641edab15729231f5da17f`.
[Hosted Intel execution](https://github.com/HexRaysSA/rax/actions/runs/45802151298/job/139847870903)

- Build archive `15113859121` matched SHA-256
  `8a701d2a227edae818a046616ed06a2e64b8ce54ca5fb4e1e476f486fece35ec`.
  [Signed build archive](https://github.com/HexRaysSA/rax/actions/runs/45802151298/artifacts/15113859121)
- Execution archive `15114499568` matched SHA-256
  `0012a251b6cb16c3d4cffd4fc99a7ce92250d196397770275f8876ccb6dbe918`.
  [Native execution archive](https://github.com/HexRaysSA/rax/actions/runs/45802151298/artifacts/15114499568)

The qualified scope is unmasked VEX.256 device reads. Bare-metal Intel,
EVEX and wider interrupt and checkpoint qualification remain open.

## VEX permutations within a 128-bit lane

Intel HVF projects one 16 B or 32 B device read for the VEX forms of
`VPERMILPS` and `VPERMILPD`. Immediate forms read the data from the
device. Variable forms read the selectors from the device and save the
vector data register in the pending read before dispatch. A result element
can select only from the same 128-bit lane. Completion writes the
destination and advances RIP once. The 16 B form clears the upper half
of YMM. Both forms use time linear in operand width and fixed storage.

| Instruction | Immediate selector | Variable selector |
| --- | --- | --- |
| `VPERMILPS` | Two bits per destination element, repeated in each 128-bit lane | Bits [1:0] of each 32-bit memory element |
| `VPERMILPD` | One bit per destination element across the vector | Bit [1] of each 64-bit memory element |

The mandatory prefix is 66 and VEX.W is zero. An immediate form requires
encoded VEX.vvvv = 1111b. The existing immediate doubleword shuffle
descriptor can represent `VPERMILPS`. The other new operations append
discriminants and retain the existing pending-read wire values.
[Intel SDM revision 092, Vol. 2C, VPERMILPD and VPERMILPS](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The encoded vector width is the device read width. | High | Run both widths at an unaligned address and at the end of a mapped page. Check the exit address and exact request width. Reject device writes and register-only forms. |
| The register source and selectors stay in their lanes. | High | Vary all 256 immediates per width and opcode. For variable forms, alias source and destination and vary both the selector and its ignored bits. Compare the entire YMM result. |
| A pending record carries sufficient data for one completion. | High | Round-trip the record. Check that a short reply changes no state and that a correct reply followed by a duplicate writes the vector and retires only once. |
| Encodings and saved operations retain their VEX constraints. | High | Vary W, the mandatory prefix, reserved immediate vvvv and the immediate length. Try a legacy descriptor for the new variable forms and immediate quadword operation. |

The parent `47c8336a8` rejects the first immediate device case at
metadata decode. The portable pending-read tests and the Rosetta RAM
oracle use 1,152 cases. The RAM oracle recorded 2,304 observations at
two placements and verified RFLAGS and MXCSR. The ordered 32 B result
stream from the two paths has SHA-256
`0e7f55ac725f1c315ce5d2e77e35597c8d19c4eee27a67da9b6658fae0c88032`.
Inputs and observations are retained under
`/Users/int/dev/rax-audit-work/four-findings-hvf-lane-permutations-2026-11-26/`.

The `vector-lane-permutation` native profile covers 64 cases directly
and after restoring into fresh CPU owners, for 128 observations. It
checks the device address and width, the vector bank, RFLAGS and RIP.
The signed Intel macOS consumer cross-built and passed signature
verification. All 182 portable MMIO tests and 55 Python HVF tool tests
passed on Apple Silicon. Library Clippy passed with warnings denied.

Hosted run `45808225455` at `0d0c5434f060548f28750d2c2db3f1560c281f87`
passed on virtualized Intel macOS. All 64 direct and 64 fresh-owner
observations matched the independent RAM reference in case order.
The guest requested 16 B in 64 cases and 32 B in 64 cases. Verification
matched the pinned source hashes and the same signed executable across
the two artifacts. The observation stream has SHA-256
`795dec49fc553301be1f0f4abd36d9e30ffc482204a159ebb5f7bdcf2cb5a187`.
[Hosted Intel execution](https://github.com/HexRaysSA/rax/actions/runs/45808225455/job/139868982186)

- Build archive `15130298711` matched SHA-256
  `819a989e3d5df7b7d720c7ffcccc65efff8efc44d78b77815a7fe015a137197e`.
  [Signed build archive](https://github.com/HexRaysSA/rax/actions/runs/45808225455/artifacts/15130298711)
- Execution archive `15129983937` matched SHA-256
  `c9824a92237145a538eaffa277692c3152c7dc6bb458210e8af2378d5d9f95e9`.
  [Native execution archive](https://github.com/HexRaysSA/rax/actions/runs/45808225455/artifacts/15129983937)

EVEX device reads and bare-metal Intel qualification remain open.

## Unary packed shuffles with an immediate control

Intel HVF supports the legacy XMM and VEX.128/.256 memory forms of
`PSHUFD`, `PSHUFHW` and `PSHUFLW`. The pending read stores the
destination, instruction length, encoding and immediate. The result depends
on the device reply alone. The reply is 16 or 32 bytes and each 128-bit lane
uses the same four two-bit selectors.

| Instruction | Selected elements | Elements copied directly from the reply |
| --- | --- | --- |
| `PSHUFD` | Four doublewords per lane | None |
| `PSHUFHW` | Four words in the high quadword of each lane | The low quadword |
| `PSHUFLW` | Four words in the low quadword of each lane | The high quadword |

Legacy completion preserves the upper half of the YMM destination. VEX.128
clears it and VEX.256 writes the entire YMM register. Completion advances
RIP once and preserves RFLAGS. The planner and completion use constant
auxiliary space and process at most 32 bytes excluding address translation.
The new pending-read record has an appended discriminator in the existing
format. Existing discriminators keep their previous values.

| Assumption | Falsification probe |
| --- | --- |
| The memory reply supplies both the selected and copied words. | Seed the destination with different bytes and compare both halves for all 256 controls and fifteen opcode forms. |
| The VEX encoding reserves `vvvv` and ignores W. | Reject a noncanonical `vvvv`, exercise VEX.128 and VEX.256 with W=1, and compare equivalent W=0 and W=1 outputs. |
| The legacy form requires aligned memory and the VEX forms permit unaligned memory. | Shift the device address by three bytes and compare the legacy exception against VEX completion. |
| A pending read contains enough state to resume. | Deserialize before supplying the reply, check that a short reply produces no register or RIP writes, and check that a second full reply produces no extra effects. |

Intel SDM revision 086, Volume 2B, pages 4-424 through 4-433, defines the
opcodes and per-lane results. Volume 2A, table 2-21 on page 2-29, defines the
legacy alignment exception and VEX rules.
[Intel instruction reference](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

At parent `3f5af0970`, metadata rejected legacy `PSHUFD` as unsupported.
All 3,840 exact instruction cases matched the YMM and RFLAGS reference on
x86-64 RAM under Rosetta. These runs provide the register-result oracle for
the MMIO cases. The observation stream SHA-256 is
`3dcd919a3acef9421c1a1e5251b28c70a760606894141bce4851331b1cd3e5fc`.

All 181 tests across four MMIO and related targets passed, including the
3,840 serialized pending-read continuations. The x86-64, ISA-oracle and CI
policy suites passed 28,679 tests with three x86-64 cases ignored. All 55
Python HVF tool tests passed. The Intel macOS consumer cross-built and
passed strict signature verification.

The expanded `vector-immediate-shuffle` profile adds 15 direct reads, 15
fresh-owner reads and three legacy alignment checks. GitHub's virtualized
Intel macOS runner passed all 54 cases at `95717254c036`. The 48 direct and
fresh-owner read observations matched the RAM reference, and all six legacy
misalignment cases took #GP. The verifier matched each case identifier,
reply width and register fingerprint, and checked the prepared executable
and source digests. The execution artifact SHA-256 is
`a25035997d160cee8d37f3c1ef689dbfe4347143487fb6e6baf9937bf4d9e4fc`.
[Hosted unary-shuffle execution](https://github.com/HexRaysSA/rax/actions/runs/45541362144/job/138960415743)

This group covers SSE2 and VEX. MMX, EVEX, and bare-metal Intel macOS
qualification remain open.

## Packed integer narrowing with saturation

Intel HVF completes legacy, VEX.128 and VEX.256 PACKSSWB, PACKSSDW,
PACKUSWB and PACKUSDW when the second data operand is a device read.
Admission uses the instruction's opcode map and operand form. This keeps
map 0F38 VPACKUSDW distinct from the map 0F streaming stores with the
same opcode byte. Legacy memory forms require 16 B alignment. VEX
memory forms admit unaligned input.

| Instruction | Signed source element | Destination range |
| --- | --- | --- |
| PACKSSWB | 16 bits | -128 to 127 |
| PACKSSDW | 32 bits | -32,768 to 32,767 |
| PACKUSWB | 16 bits | 0 to 255 |
| PACKUSDW | 32 bits | 0 to 65,535 |

The planner requests one 16 B or 32 B device read. Within each 128-bit
lane, the low 8 B of the result come from the saved register source
and the high 8 B come from the device reply. Completion preserves RFLAGS
and all other vector registers. Legacy XMM writes preserve the destination's
upper YMM half, VEX.128 writes clear it, and VEX.256 writes both halves.
The private record appends one operation to the existing binary vector
read discriminants. The register source, encoding and retirement length
use the existing record fields. For an admitted operand of B bytes,
completion takes O(B) time and uses O(1) auxiliary space.

Intel SDM revision 086, Volume 2B, pages 4-190 through 4-207 specify the
opcodes, signed input, independent 128-bit lanes and Type 4 exception
class. Volume 2A section 2.5 describes the memory alignment rules.
[Intel instruction reference](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Assumption | Falsification probe |
| --- | --- |
| Both inputs are signed, including unsigned-output forms. | Test negative inputs, both saturation bounds, and values just inside and outside each range. Compare exact opcodes against ordinary x86-64 RAM execution. |
| The opcode map, full width and two sources survive decode and restore. | Run 26 SSE and VEX encodings, including both VEX.W values. Verify the metadata, saved source, device width, single retirement and restored result. Reject the register form as a device access. |
| Legacy and VEX keep the existing alignment and upper-register behavior. | Test four misaligned legacy forms with zero device effects. Present every VEX form at a 3 B offset and verify upper YMM behavior per encoding. |

The parent `7722e07c4` rejected all 26 covered encodings before device
dispatch. The seven complete local Rust suites passed 28,876 tests, with
three opt-in x86 cases ignored. All 55 probe-tool tests passed. The Intel
macOS consumer compiled and passed strict signature verification on
Apple Silicon.

The independent Rosetta run matched the full YMM result and RFLAGS for
52 ordinary-RAM cases. Its observation SHA-256 is
`2a7a317820f09778c78000d8ca19348dd0d91594da3d1caba8319457db9475eb`.
The virtualized Intel macOS runner passed all 108 `vector-narrow` cases
at `f76c57f362b5`. All 104 direct and fresh-owner observations matched
the independent ordinary-RAM register fingerprints, and all four legacy
misalignment cases took #GP. The execution artifact and prepared source
and executable digests were verified. The execution artifact SHA-256 is
`89facd80633db6a765b46c8c71e61718158b6d66c787dc115d946fea22ba7393`.
[Hosted saturation execution](https://github.com/HexRaysSA/rax/actions/runs/45552421539/job/138996447435)

MMX and EVEX device reads and bare-metal Intel macOS remain open.

## Packed horizontal integer arithmetic

Intel HVF completes `PHADDW`, `PHADDD`, `PHADDSW`, `PHSUBW`, `PHSUBD`
and `PHSUBSW` with a device memory operand. Dispatch produces
one 16 B or 32 B read. Legacy SSSE3 memory operands require 16 B alignment.
VEX.128 and VEX.256 accept unaligned sources and both VEX.W values.

| Instructions | Element width | Adjacent-pair operation |
| --- | --- | --- |
| PHADDW / PHSUBW | 16 bits | Add or subtract modulo 2^16 |
| PHADDD / PHSUBD | 32 bits | Add or subtract modulo 2^32 |
| PHADDSW / PHSUBSW | 16 bits | Signed add or subtract clamped to [-32,768, 32,767] |

Each 128-bit lane reduces adjacent elements within each operand. The saved
register supplies the low 8 B of the result and the device reply supplies
the high 8 B. Completion preserves RFLAGS. Legacy writes preserve the
upper YMM half, VEX.128 writes clear it, and VEX.256 writes both lanes.
The pending read preserves its encoding, source and retirement length
through the private checkpoint codec. The operation appends one
discriminant to the existing vector-read format. For a reply of B bytes,
completion takes O(B) time and O(1) auxiliary space.

Intel SDM revision 086, Volume 2B, pages 4-290 through 4-302 defines the
encodings, reduction order, saturation and exception class. Volume 2A
section 2.5 describes VEX alignment behavior.
[Intel instruction reference](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Assumption | Falsification probe | Result |
| --- | --- | --- |
| Both source halves are reduced in order, independently in each 128-bit lane. | Execute 30 encodings with two dissimilar source patterns. Include both signed overflow directions, odd/even order, distinct high lanes and both VEX.W values. | All 60 Rosetta RAM cases matched the arithmetic reference and preserved RFLAGS. |
| The pending descriptor retains enough state for one device completion. | Serialize and reload the descriptor, consume one reply, then try the reply again. Compare the destination, width, address and retirement effect against the RAM reference. | The parent `1ad4231e3` rejected all 30 encodings. The revised portable MMIO tests admit and complete them. |
| Alignment and prefix admission are encoding specific. | Use an unaligned VEX operand and test misaligned legacy operands, absent mandatory prefixes and register-only forms. | The portable planner admits the VEX memory reads and excludes those legacy faults and non-device forms. |

The RAM observation SHA-256 is
`c7969f36c61a08a05bee264febe125f0b3865e3d4a68a5abe5c3dcb2d3346c96`.
The `vector-horizontal` profile passed all 126 cases on a virtualized
Intel macOS runner at `3fd3aea4da86`. All 120 direct and fresh-owner
completions matched the independent RAM fingerprints, and all six legacy
misalignment controls took #GP. The execution archive, prepared source
and signed executable digests were verified. The execution archive
SHA-256 is `2e132851abf9d6dde4a25959b52301a55ba4bc4763641227c42f5bf6f3149f03`.
[Hosted horizontal arithmetic execution](https://github.com/HexRaysSA/rax/actions/runs/45556419300/job/139009447317)

MMX device reads and bare-metal Intel macOS qualification remain open.

## Packed unsigned averages and absolute differences

Intel HVF completes `PAVGB`, `PAVGW` and `PSADBW` with a single 16 B
or 32 B device reply. The legacy SSE2 forms require 16 B alignment.
VEX.128 and VEX.256 accept unaligned device operands, including both
VEX.W values in the three-byte prefix. The existing vector-read record
retains the source register, encoding and retirement length, with three
appended operation discriminants.

| Instructions | Operation | Bounds |
| --- | --- | --- |
| PAVGB / PAVGW | Compute the unsigned average of each element pair, rounding upward. | The pre-shift sum including the rounding increment is at most 511 for bytes and 131,071 for words. |
| PSADBW | Sum unsigned byte-pair distances in each consecutive 8 B group. | Each 64-bit output group contains a 16-bit sum in [0, 2040] and 48 zero bits. |

Completion preserves RFLAGS. Legacy XMM writes preserve the upper YMM
half, VEX.128 clears it and VEX.256 writes all 32 bytes. For B bytes,
completion takes O(B) time and O(1) auxiliary space.
[Intel SDM 253667-093US, Volume 2B, PAVGB/PAVGW and PSADBW](https://cdrdv2-public.intel.com/929354/253667-093-sdm-vol-2b.pdf)

| Assumption | Falsification probe | Result |
| --- | --- | --- |
| Averages use unsigned elements and retain the carry before rounding. | Include 255 + 255, 65,535 + 65,535, odd and even sums, and elements across the sign boundary. | All 42 Rosetta RAM cases matched the independent YMM and RFLAGS expectations. |
| PSADBW sums independent groups and clears their high bits. | Exercise zero, maximum 2040, both subtraction orders and different groups within one YMM register. | Full 32 B register comparisons matched the RAM oracle. |
| A device request survives restore and retires once. | Exercise all 21 encodings with two input patterns, complete a fresh pending descriptor and a decoded copy, and reject a duplicate reply. Check misaligned legacy, missing mandatory prefix, LOCK, and register-only forms. | Parent `3fd3aea4d` rejected all 21 encodings. Both new regressions pass with the existing vector read and writeback path. |

The complete local Rust targets passed 28,880 tests with three opt-in
x86 tests ignored. The independent RAM observation SHA-256 is
`0245865eba948a59602dc7f8b2db868f2c001c5c605e49583f8bdc5010137c36`.
The `vector-unsigned` profile passed all 87 cases on a virtualized Intel
macOS runner at `eb357bf6dad8`. All 84 direct and fresh-owner completions
matched the independent RAM fingerprints, and all three legacy alignment
controls took #GP. The execution archive, prepared source and signed
executable digests were verified. The execution archive SHA-256 is
`7839416f4839029b86a481d665223bf8806ecbf5812f125b2cdd276ae39f7622`.
[Hosted unsigned arithmetic execution](https://github.com/HexRaysSA/rax/actions/runs/45557848605/job/139014141189)

MMX, EVEX and bare-metal Intel observations remain outside this qualification.

## Packed sign with a device operand

The Intel HVF MMIO planner decodes the legacy XMM, VEX.128 and VEX.256
memory forms of `PSIGNB`, `PSIGNW` and `PSIGND`. It requests one 16 B or
32 B read. A legacy operand requires 16 B alignment. Both VEX.W values
use the same operation and allow unaligned reads.

Each signed device element selects a result for the corresponding
register element. Negative selects modular negation, zero selects zero,
and positive preserves the register element. Negation of the minimum
signed value preserves its bit pattern at that element width. For B bytes,
completion uses O(B) time and O(1) auxiliary space. It preserves RFLAGS,
preserves the upper half of legacy YMM destinations, clears it for
VEX.128 and writes all 32 B for VEX.256. The pending I/O format appends
one operation discriminant and retains the existing source bytes,
destination encoding and instruction length.
[Intel Software Developer's Manual, PSIGNB/PSIGNW/PSIGND](https://cdrdv2-public.intel.com/782156/325383-sdm-vol-2abcd.pdf)

| Assumption | Falsification probe | Observed result |
| --- | --- | --- |
| Each control lane selects its own result at the encoded width. | Run 15 exact instruction encodings on ordinary x86 RAM under Rosetta with two input patterns, including minimum signed values, zero and both nonzero control signs. Check the complete YMM destination and RFLAGS. | All 30 cases matched. LLVM disassembly confirmed each encoded instruction and its memory operand. |
| A pending reply completes once after decode and restore. | Plan all 15 forms, serialize and restore each pending read, and present a duplicate reply. Try legacy misalignment, register-only sources, invalid mandatory prefixes and LOCK. | The baseline rejected all 15 supported forms. The corrected planner admitted each supported form and rejected the controls. Each accepted reply produced one register write and one retirement. |

The complete `hvf_mmio`, `hvf_guest_translation` and `x86_64` targets passed
28,734 tests with 3 opt-in x86 tests ignored. The independent RAM
observation SHA-256 is
`1f6111b21f5970273702f51f42c13858635c3ad2a998cd4e816fbdaaa22d95ea`.
The Intel macOS consumer cross-built and passed strict code-signature
verification. The local build ran on Arm64.
The `vector-sign` profile passed all 63 cases on virtualized Intel macOS
at `ebc675bb7121`. All 30 direct reads and 30 fresh-owner completions
matched the independent RAM fingerprints, and all three legacy
misalignment controls took #GP. The prepared source, signed executable
and both archives were verified. The execution archive SHA-256 is
`0f8c5f54dbd71e89429905bc8fe59acdc1ee3f69edb1b6d6804449f739333256`.
[Hosted packed sign execution](https://github.com/HexRaysSA/rax/actions/runs/45715190897/job/139559351993)

MMX device reads and bare-metal Intel macOS qualification remain open.

Commands, inputs, disassembly and logs are under
`/Users/int/dev/rax-audit-work/four-findings-hvf-packed-sign-2026-11-25/`.

## Packed absolute value with a device operand

The Intel HVF planner handles `PABSB`, `PABSW` and `PABSD` with a
memory source and a legacy XMM, VEX.128 or VEX.256 destination. Each form
requests one 16 B or 32 B read and computes unsigned magnitudes from the
signed elements. The minimum signed value keeps its bit pattern within
the element width. Completion takes O(B) time for B reply bytes and uses
O(1) auxiliary space.

Legacy operands require 16 B alignment and preserve the upper half of
the destination YMM register. VEX.128 clears that half and VEX.256 writes
all 32 B. Both VEX.W values use the same operation and allow unaligned
reads. RFLAGS are preserved. The new operation uses the existing
unary-vector checkpoint record, with an appended operation discriminant.
[Intel SDM, PABSB/PABSW/PABSD/PABSQ](https://cdrdv2-public.intel.com/774492/325383-sdm-vol-2abcd.pdf)

| Assumption | Falsification probe | Observed result |
| --- | --- | --- |
| Each device element determines its own magnitude at the encoded width. | Execute all 15 exact encodings against RAM under Rosetta with two input patterns. Include the signed minimum, signed maximum, zero and mixed signs. Check all 32 destination bytes and RFLAGS. | All 30 RAM observations matched. LLVM disassembly verified the memory operands. |
| Restoring a read preserves the operation and retires it once. | Serialize the pending read for each form and replay the same reply twice. Deserialize a legacy pending `VPSHUFD` byte record and compare the exact reserialized bytes and completion. | The baseline rejected all 15 absolute-value forms before planning a read. The corrected planner admitted all 15, completed each direct and restored read once, and preserved the legacy record byte for byte. |

The complete `hvf_mmio`, `hvf_guest_translation`, `x86_64`, `isa_oracle`
and `ci_actions_pinned` targets passed 28,855 tests, with 3 opt-in x86
tests ignored. The admission tests also cover register sources, write
exits, invalid VEX operands, LOCK, legacy misalignment, MMX and EVEX.

The `vector-absolute` profile passed all 63 cases on virtualized Intel
macOS at `45a277537b52`. All 30 direct reads and 30 fresh-owner
completions matched the independent RAM fingerprints, and all three
legacy misalignment controls took #GP. Verification covered the exact
source, both artifact archives and the signed executable. The execution
archive SHA-256 is
`ec4b00cc439bd41c25ddb3db8f328f704fdbe235ccb5f4139f23c63b96103068`.
[Hosted packed absolute-value execution](https://github.com/HexRaysSA/rax/actions/runs/45722378457/job/139583614606)

MMX and EVEX device operands and bare-metal Intel macOS qualification
remain open.

The RAM observation SHA-256 is
`3aa78dcb1a58c034d1781a8ecc9e0387013379823c2ec2e8d2187433c08e151d`.
The exact inputs, disassembly and logs are under
`/Users/int/dev/rax-audit-work/four-findings-hvf-packed-absolute-2026-11-26/`.

## Packed sign and zero extension from a device operand

Intel HVF handles legacy `PMOVSX*` and `PMOVZX*` and their VEX.128 and
VEX.256 forms. Each instruction requests one read of the encoded memory
operand. The request size is the number of destination elements times the
source element width. Completion extends those elements in order and uses
O(B) time for B destination bytes and O(1) auxiliary space.
[Intel SDM, PMOVSX and PMOVZX](https://cdrdv2-public.intel.com/774492/325383-sdm-vol-2abcd.pdf)

| Element widths | Legacy and VEX.128 read | VEX.256 read |
| --- | ---: | ---: |
| 8 bits to 16 bits | 8 B | 16 B |
| 8 bits to 32 bits | 4 B | 8 B |
| 8 bits to 64 bits | 2 B | 4 B |
| 16 bits to 32 bits | 8 B | 16 B |
| 16 bits to 64 bits | 4 B | 8 B |
| 32 bits to 64 bits | 8 B | 16 B |

All forms preserve RFLAGS and allow unaligned operands in the tested
privilege and alignment-check configuration. Legacy preserves the upper
128 bits of YMM. VEX.128 clears them and VEX.256 writes all 256 bits. The
pending-read codec appends an operation discriminant and derives the read
size from that operation and the saved encoding.

| Assumption | Falsification probe | Observed result |
| --- | --- | --- |
| Each packed widening instruction consumes exactly its source bytes. | Execute the 60 encodings on x86 RAM via Rosetta with two patterns. Use an unaligned source and place the last source byte immediately before a protected page. Check all 32 destination bytes and RFLAGS. | All 240 observations matched. The RAM observation SHA-256 is `910fde8ec9eb8ee00c24fd45a343098ee6fd7f5bb4e190357d2d93ff2b8e6e08`. |
| The pending transaction retains its width and retires once. | Put a byte of RAM immediately after the MMIO operand, compare the decoded register and memory widths, restore each read, and submit a duplicate or truncated reply. | The baseline rejected all 60 forms in metadata decoding. The corrected planner emits the shorter transaction and the completion updates the destination and retires once. A truncated reply produces no architectural write. |

The complete `hvf_mmio`, `hvf_guest_translation`, `x86_64`, `isa_oracle`
and `ci_actions_pinned` targets passed 28,857 tests, with 3 opt-in x86
tests ignored. The Intel macOS consumer cross-built and passed strict
signature verification. Those local checks ran on Arm64.

On virtualized Intel macOS, the `vector-widening` profile at
`a3dc1093ceddf` passed all 240 cases. All 120 direct device reads and
120 fresh-owner completions matched the independent RAM fingerprints and
the exact reply widths. The widths were 2 B in 24 cases, 4 B in 64 cases,
8 B in 104 cases and 16 B in 48 cases. Both downloaded artifact archives,
the signed executable and the source hashes matched. The execution archive
SHA-256 is
`f9fe5af34659f2cd2d1eafe269e229974165de8c9145ab514a3ebc1b9c3ece5a`.
[Hosted packed widening execution](https://github.com/HexRaysSA/rax/actions/runs/45747505600/job/139667036243)

EVEX device reads and bare-metal Intel qualification remain open.

The exact RAM inputs, output and local validation logs are under
`/Users/int/dev/rax-audit-work/four-findings-hvf-packed-widen-2026-11-26/`.

## AES instructions with a device operand

Intel HVF plans one 16 B device read for legacy AESENC, AESENCLAST, AESDEC
and AESDECLAST and their VEX.128 forms. VEX.256 takes one 32 B read and
applies the round independently to the two 128-bit lanes. The legacy and
VEX.128 encodings of AESIMC and AESKEYGENASSIST take one 16 B read.
The legacy forms require 16 B alignment and preserve the upper half of
YMM. VEX permits the unaligned operand tested here. VEX.128 clears the
upper half of YMM and VEX.256 replaces all 32 B. These forms preserve
RFLAGS. [Intel SDM revision 086, Volume 2A, AES instruction entries and
Type 4 exception class](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

The round descriptor preserves the encoding and the original source
register bytes across a pending-read checkpoint. The unary descriptor
preserves the encoding and the immediate for AESKEYGENASSIST. The new
operations are appended to their serialized enums so existing operation
discriminants retain their meanings. Completion writes the destination
and advances RIP once.

| Assumption | Falsification probe | Observed result |
| --- | --- | --- |
| Each encoding uses the original source and transforms the correct lanes. | Compare all 32 destination bytes after a pending-read restore with an independent QEMU 11.1.2 RAM run. Use different inputs in both halves of YMM and verify the device read width. | All 192 round cases matched. The 2,080 unary cases also matched, including all 256 AESKEYGENASSIST immediates in both encodings. |
| Legacy memory operands require 16 B alignment. | Misalign the legacy round operand by 3 B in the model and the independent RAM guest. | The model rejects the access. QEMU delivered one #GP(0) at the faulting RIP for each round and preserved all 32 destination bytes. |
| Unary VEX encodings require L=0 and reserved vvvv bits set to ones. | Change either field on each valid unary encoding before decode. | Both invalid field settings were rejected for both instructions. |

The QEMU round and unary byte streams have SHA-256 values
`ea7fe5c4f8a9c3852c620cd3c74aa93c0bbfc0256963be74a87285f2da353e01`
and `fbaaece384f60cede79be087cd693fd6fd8df82a76aa1ffc592713f48fbd7478`,
respectively. The unaligned legacy control stream has SHA-256
`ff932c8663299ad86e484a5a1e52a12bd2c74498cb7cf33edb3d8eb0d80c4001`.
Inputs, output and local validation logs are under
`/Users/int/dev/rax-audit-work/four-findings-hvf-aes-rounds-2026-11-26/`.

The `vector-aes-rounds` native profile covers 32 direct reads, 32 reads
after fresh-owner restore and four legacy alignment faults. The
`vector-vaes-rounds` profile covers 16 direct and 16 restored VEX.256
reads on a VAES-capable CPU. On Arm64 macOS, the `hvf_mmio`,
`hvf_guest_translation`, `x86_64`, `isa_oracle` and
`ci_actions_pinned` targets passed 28,873 tests with three ignored.
The Intel macOS consumer cross-built and passed strict signature
verification.

The `vector-aes-unary` profile covers legacy and VEX.128 AESIMC on
16 operands and AESKEYGENASSIST on two operands at each of eight
immediates. It checks 64 direct reads and 64 fresh-owner restores with
16 B device replies. The legacy forms include two #GP(0) alignment
controls. VEX.128 reads use an operand misaligned by 3 B. The harness
checks that the restored pending read completes from its saved state
after the original instruction is overwritten. Its 130 expected
records use independent QEMU RAM results for the 128 successful reads
and the x86 alignment rule for the two fault controls. This profile
cross-built for Intel macOS and passed strict signature verification.

Hosted Intel run `45845605439` at `b2360a8f3` passed all 68 cases of
`vector-aes-rounds`. All 32 direct and 32 fresh-owner completions used
16 B device replies and matched the full-YMM fingerprints from the
independent QEMU RAM run. All four legacy alignment controls raised #GP(0).
The run's source and consumer digests matched the pinned revision, and
the execution artifact identified the signed executable from the build
artifact. The execution artifact SHA-256 is
`66bb56b44d06ac4fc666600f0b7636bcca3c15f51f737f93e0c345ad1ecc9b74`.
The host reported a native Intel process in a virtualized environment.
[Hosted AES-round execution](https://github.com/HexRaysSA/rax/actions/runs/45845605439)

Hosted Intel run `45850814932` at `31ce1ec1c` passed all 130
`vector-aes-unary` cases, covering 64 direct reads, 64 restored pending
reads, and both legacy alignment controls. The host reported an untranslated
Intel process on virtualized macOS 15.7.9. The execution receipt identified
the signed consumer and matched the archived source hashes to the pinned
revision. The observation stream SHA-256 is
`d01341dea61c52cf1d77a2f81d2fccd91af7c61d814f65daeb054b549599671c`.
[Hosted AES unary execution](https://github.com/HexRaysSA/rax/actions/runs/45850814932)

Native execution of the VEX.256 profile, bare-metal Intel, and EVEX support
remain open.

## Carry-less multiplication with a device operand

Intel HVF plans one 16 B device read for legacy PCLMULQDQ and VEX.128
VPCLMULQDQ, and one 32 B read for VEX.256 VPCLMULQDQ. The pending record
keeps the original source vector, encoding and immediate. Completion
uses immediate bits 0 and 4 to select the two 64-bit factors within
each 128-bit lane, writes the destination once, and advances RIP once.
Legacy preserves the upper half of YMM, and VEX.128 clears it.
The product requires 64 bit tests per lane and constant auxiliary
space for the supported widths. [Intel SDM revision 090, Vol. 2B,
PCLMULQDQ opcode table and operation](https://cdrdv2-public.intel.com/874240/325462-090-sdm-vol-1-2abcd-3abcd-4.pdf)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| One device transaction supplies both selectable qwords of each lane. | High | Check the exact width, address and source index for each encoding. Serialize and restore the request, and require one destination write and one retirement after two completion attempts. |
| The same immediate selects the factors within each lane. | High | Vary all 256 immediate bytes, both VEX.W values and eight distinct pairs of input vectors. Compare the complete 32 B destination including the legacy upper-half canary. |
| Legacy alignment is checked before device access. | Medium | Place the legacy operand 3 B past alignment and reject the plan. The QEMU RAM guest must deliver one #GP(0) at the faulting RIP and retain all 32 destination bytes. |

QEMU 11.1.2 executed 2,048 aligned legacy controls and 4,096
unaligned VEX.128 controls, half for each lane's inputs. The VEX.256
reference combines the two independent 16 B results for each input.
This QEMU build lacks the VPCLMULQDQ feature required for VEX.256.
The direct VEX.256 control stopped after the first two 16 B cases.
[QEMU v11.1.2 TCG CPUID feature masks](https://github.com/qemu/qemu/blob/v11.1.2/target/i386/cpu.c#L929-L938)

The parent decoder rejected the first legacy case as unsupported.
The corrected portable MMIO test matched all 6,144 pending-read
restores. The four owning integration targets passed 28,859 tests
with three ignored. All 21 focused library tests passed. Library
Clippy with warnings denied and the Intel macOS HVF compile check
also passed.

The raw QEMU stream has SHA-256
`806a87b7bb038bfbb589cda937f0b680323b40a2ddfbd2dac6a786a784230b80`.
The misalignment control has SHA-256
`93386b51c164c7a6445a6270c063e4ad9b40aefce9f0502bf3d0f946dd190fc6`.
The inputs and raw observations are under
`/Users/int/dev/rax-audit-work/four-findings-hvf-pclmul-2026-11-26/`.
The hosted Intel workflow has two execution profiles. `vector-pclmul`
requires 32 actual device-read results for legacy and VEX.128 plus a
legacy #GP(0) alignment check. `vector-vpclmul` requires 16 device-read
results for VEX.256, which requires host VPCLMULQDQ support. Each legal
profile varies both factor selectors, ignored immediate bits and VEX.W
where applicable. It tests direct completion and restoration into a fresh
owner after the original instruction bytes are overwritten. Each read
must match the encoded width, and the complete vector bank and RFLAGS
must match after retirement and after the next guest instruction.
The workflow rejects incomplete observation sets and binds the consumer
and all of its Rust inputs to the signed executable. Local validation
matched the profile constants to the retained QEMU bytes, disassembled
25 instruction encodings with LLVM, passed 22 prepared-consumer tests,
and cross-built and verified the Intel executable signature.

Hosted Intel run `45862366065` at `847f3b003` passed all 33 narrow
cases on virtualized macOS 15.7.9. The artifact contains 16 direct
reads, 16 fresh-owner restores, and one legacy alignment fault. The two
archive digests and the executable signature matched, and all 4,953
engine and 31 consumer and runner files matched the pinned revision.
The observation stream SHA-256 is
`f9b1b849bbce45df4cc8a23e6285dd60801538aabb1df73616180baa6e2e2d4e`.
[Hosted narrow profile](https://github.com/HexRaysSA/rax/actions/runs/45862366065)

The wide profile at the same revision returned `Shutdown` on the first
`VPCLMULQDQ ymm15, ymm8, [rdi + 3], 0`, before any device-read
observation. The bootstrap had read back guest XCR0=7. LLVM matches the
seven encoded bytes. The runner's VPCLMULQDQ capability and the guest
exception vector are unknown. Native VEX.256, bare-metal Intel and EVEX
remain open. [Hosted wide profile](https://github.com/HexRaysSA/rax/actions/runs/45862371988)

The wide runner now executes that first opcode in fresh guests with both
ordinary RAM and an unmapped device operand. It records host and guest
`CPUID.07H.0:ECX`, where bit 10 enumerates VPCLMULQDQ, and requires the
guest to read back XCR0=7. A guest IDT captures the exception vector,
saved RIP and architectural error code when present. Qualification
requires the feature bit on both sides, normal retirement for both
operands, and a 32 B device read at `MMIO + 3`. The 16 result and restore
cases follow on success.
[Intel CPUID reference, table 1-2](https://www.intel.com/content/dam/develop/external/us/en/documents/architecture-instruction-set-extensions-programming-reference-806695.pdf)

QEMU 11.1.2 TCG independently confirmed the halt marker, the #UD frame
for `UD2` and the #GP frame with nonzero error code `0xf8` for an invalid
segment selector. With XCR0=7 and the VPCLMULQDQ CPUID bit clear, the exact
wide instruction also produced #UD. The QEMU controls check the guest
diagnostic layout. Raw register and stack observations, the replay script,
and the QEMU result file are under
`/Users/int/dev/rax-audit-work/four-findings-hvf-vpclmul-diagnostics-2026-11-26/`.
The QEMU result file SHA-256 is
`61d960616e02f1fddd6552697b3002ce246e36d49f53e7d0b0cdcb86ba2bfaf1`.

Hosted Intel run `45882652682` at `7abe41862` confirmed an instruction
admission failure on virtualized macOS 15.7.9. The native Intel process
and both guests reported `CPUID.07H.0:ECX=0`, and both guests read back
XCR0=7. Both probes reached the guest #UD handler with saved RIP `0x10000`.
The device probe produced zero device reads, so VEX.256 MMIO remains
unqualified. The two archive digests, signature, and all 4,954 engine
files and 32 consumer and runner files matched the pinned revision.
The native guest stderr SHA-256 is
`7c77b518a87d452c23363c15f06f52b0412eb1e41e7aaf33783a3bff800b0010`.
[Hosted diagnostic run](https://github.com/HexRaysSA/rax/actions/runs/45882652682)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The Intel runner can execute the tested encoding far enough to reach the device read. | High | Require real MMIO exits at the exact operand width. Execute VEX.256 separately so an unsupported opcode cannot satisfy the narrow profile or erase its observations. |
| The test guest can distinguish instruction admission faults from device-path failures. | High | Run the same opcode with a RAM operand and a device operand. Compare feature bits, exit reason, exception frame, and retirement marker. Check frame offsets against independent known #UD and #GP controls. |
| Lane results are independent of native owner replacement. | High | Require the same 32 B result and flags with direct completion and after checkpoint restore. Compare the low 16 B to ordinary QEMU RAM execution and the wide upper 16 B to the independent second-lane VEX.128 RAM result. |

## Packed-string comparisons

Intel HVF plans one unaligned 16 B device read for SSE4.2 packed-string comparisons
in the legacy and VEX.128 encodings. The parent rejected all 16 tested combinations
of opcode, encoding, and W bit as unsupported metadata. Completion reuses the
packed-string evaluator used by the software x86 instruction path. It preserves
the other RFLAGS bits during result publication and clears AF and PF.
[Intel SDM, Vol. 2B, PCMPESTRI through PCMPISTRM](https://cdrdv2-public.intel.com/782151/253667-sdm-vol-2b.pdf)

| Opcode in map `0F 3A` | Legacy mnemonic | Lengths | Destination |
| --- | --- | --- | --- |
| `60` | `PCMPESTRM` | Signed EAX/EDX or RAX/RDX | XMM0 |
| `61` | `PCMPESTRI` | Signed EAX/EDX or RAX/RDX | ECX |
| `62` | `PCMPISTRM` | First zero element of each input | XMM0 |
| `63` | `PCMPISTRI` | First zero element of each input | ECX |

The pending read retains the left XMM operand, the effective signed lengths for
explicit forms, the control byte, and the flags and retirement inputs. VEX mask
forms zero the upper YMM0 half. Legacy mask forms and both index forms preserve
it. The evaluator uses O(n^2) comparisons in the worst case, with at most 16
elements per operand. The pending record uses constant space.

The `packed-string` workflow profile compares 128 encodings and control inputs
against guest execution of the same instructions with RAM operands. Each case
then runs with a device operand both directly and after restoring into a fresh
VM and vCPU, for 256 device observations. The probe replaces the saved opcode
with `UD2` before the old VM is dropped.

Local validation passed 237 tests across the MMIO, guest translation, event
injection, and workflow policy suites. All 22 prepared-consumer tests passed.
Intel-target Clippy and the native consumer type-check passed. LLVM decoded all
128 profile inputs and their `[RDI + 3]` memory operands. Executing those same
128 inputs against RAM under Rosetta matched the shared evaluator for the
index, mask, flags, preserved length registers, and upper YMM0 half.

Hosted run `45996257998`, attempt 1, at `b3706981b` passed 128 direct reads
and 128 fresh-owner completions. Its untranslated Intel process ran on
virtualized macOS 15.7.9 (`24G830`). The signed executable and entitlement
verified locally. Both archive digests matched GitHub metadata. The recorded
4,979 engine inputs and 32 probe and runner inputs matched Git at the pinned
revision. A separate RAM run under Rosetta reproduced all 256 archived result
signatures after normalization of the preserved input fields.
[Hosted Intel packed-string profile](https://github.com/HexRaysSA/rax/actions/runs/45996257998/job/140496297829)

| Artifact | SHA-256 |
| --- | --- |
| Signed build archive `15198962472` | `40a5f80558ae9e1170bbe76dbc9d0eb6ace811d834a2c26bffcc4719aab805f0` |
| Execution archive `15198503484` | `1e7601703219e69cf0d45afc3df833fd88cfb729b12480a255bb15b5f2b26758` |
| Signed x86-64 executable | `92401b669bf6a36f1b07369f31e8cb897264f5a4bc53f87d03e2560595db6062` |
| Hosted observations | `1395c1ca7b5158ec562f617ea4ba1c9f2647bf7a1461fb8bbae54f069202a34e` |
| Rosetta signature output | `1ebc4bf16bd943f3e33a32146a4e7d3f0d9ba0a0d5be4f40137bd3c9d4cb59a3` |

The Rosetta test source, observations, and LLVM disassembly are under
`/Users/int/dev/rax-audit-work/four-findings-hvf-packed-string-2026-11-27/`.
The Rosetta observation log SHA-256 is
`99acef9a94fae36170bd7d66a2953e5244cea40adf12b79ac51474fe5b9c09a6`.
The archive verification receipt and signature probe are in `native-45996257998/`
under the same directory. Bare-metal Intel macOS qualification remains open.

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The input is one contiguous 16 B read. | High | Check the unaligned exit address and width. Reject inconsistent direction, reserved VEX fields, and 15 B or 17 B completions. |
| Saved inputs suffice to complete one retirement. | High | Round-trip the pending record, check destination and flag publication order, and attempt a second completion. The native profile also restores into fresh owners with `UD2` at the saved PC. |
| The evaluator matches native RFLAGS, index or mask, and upper-lane behavior. | High | Compare the complete XMM and upper YMM arrays, RCX, RFLAGS, and both length registers against the native RAM reference across the profile. |

## SSE3 and AVX duplicate moves

Intel HVF plans one read for a legacy SSE3 or VEX duplicate move with a
memory source. A pending read retains its operation, register index,
encoding and instruction length. Its reply updates the physical XMM or
YMM register and retires once. The operation copies raw bits and leaves
MXCSR and RFLAGS unchanged.

| Instruction | Legacy and VEX.128 read | VEX.256 read | Result in each 128-bit lane |
| --- | --- | --- | --- |
| MOVDDUP | 8 B | 32 B | Duplicate bits 63:0 into both 64-bit elements |
| MOVSLDUP | 16 B | 32 B | Duplicate even 32-bit elements |
| MOVSHDUP | 16 B | 32 B | Duplicate odd 32-bit elements |

A legacy 16 B source must be 16-byte aligned. The 8 B form follows
Type 5 alignment rules. The VEX forms reserve the encoded `vvvv` field
and ignore `W`. A legacy write preserves the upper YMM half. VEX.128
clears it, and VEX.256 writes both lanes. See Intel SDM revision 086,
Vol. 2A Tables 2-21 and 2-22 and Vol. 2B pp. 4-55–4-57, 4-119–4-124.
[Intel instruction reference](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Assumption | Stress test | Impact |
| --- | --- | --- |
| The width is an instruction property. | Put ordinary RAM immediately after an 8 B device operand and verify the request width. The independent RAM witness places every form immediately before a guard page. | High |
| The saved request contains every input needed for completion. | Serialize each pending read, reject a short reply, and check that a valid reply followed by a duplicate produces one vector update and one retirement. | High |
| Bit copies are independent of FP status. | Use signaling and quiet NaN bit patterns and preset the MXCSR precision flag. Compare the register contents, RFLAGS and MXCSR across the RAM instruction. | High |

The Rosetta RAM witness produced 18 matching observations across the nine
architectural forms. It covers ordinary offsets and guard-page boundaries.
The Intel HVF workflow profile is `vector-duplicate`. Its matrix has 21
direct completions, 21 completions after restoring a fresh owner, and two
legacy alignment faults. The RAM witness qualifies register behavior under
translation. The workflow also exercises 54 guest data-breakpoint cases.
It watches the preceding byte, the following byte, and the last operand byte.
Each configuration runs directly, after pending-input restore, and after
restoring the post-retirement debug state.

Hosted Intel macOS run 46199869367 at `36860ae571b60ea68986e48d7a976f29364b9511`
passed all 98 cases. All 42 duplicate-move results match the independent
RAM fingerprints. The two misaligned legacy reads raised guest `#GP` at the
instruction. The 54 watch cases recorded 36 no-hit outcomes and 18 single
guest `#DB` outcomes at the next RIP, with only DR6.B0 set among the breakpoint
causes and the following instruction still unexecuted. Both archived source
manifests, the signed x86-64 guest binary, and its hypervisor entitlement
matched the pinned build. The native Intel process ran inside a hosted VM.
[Hosted Intel execution](https://github.com/HexRaysSA/rax/actions/runs/46199869367)

## Guest data breakpoints for narrow unary vector reads

Guest breakpoint matching uses the decoded device operand width. A 2 B
`PMOVSXBQ` read can produce 16 B of register state. The earlier matcher used
16 B for the watch and could set a deferred B0–B3 cause for an unaccessed byte.
An extracted baseline branch paired with the production address matcher
returned 0x1006 instead of 0x1002 in six narrow-width cases. Both full-width
controls returned 0x1002.

The corrected dispatch uses the same width as pending device completion.
The portable test covers the 60 widening encodings with watches before, in,
and after the operand, plus an in-range write-only watch. The SDK-owner
regression transfers a pending 2 B read to fresh CPU, VM and RAM owners and
checks both the result and the staged VMCS causes. Existing saved records
carry their already-computed pending debug state. Those records lack the
original linear address required to recalculate old causes. Timing and
auxiliary storage for the watch calculation remain O(1).

## XMM element insertion and extraction with a device operand

Intel HVF plans one scalar-width transfer for the legacy SSE or VEX.128
XMM memory forms below. The immediate selects the element. `INSERTPS`
selects its memory source directly, then applies the zero mask to the
result. None of these scalar-width accesses requires 16 B alignment.

| Read into XMM | Write from XMM | Width |
| --- | --- | --- |
| `PINSRB` | `PEXTRB` | 1 B |
| `PINSRW` | `PEXTRW` | 2 B |
| `PINSRD`, `INSERTPS` | `PEXTRD`, `EXTRACTPS` | 4 B |
| `PINSRQ` | `PEXTRQ` | 8 B |

The legacy read merges with the destination and preserves the upper YMM
half. The VEX read merges with its explicit XMM source and clears the
upper half. A pending read owns its saved merge input, immediate, XMM
index and instruction length. A pending write owns the exact extracted
bytes and retires only after acknowledgement. Guest data-watch matching
uses the transfer width in both directions. See Intel SDM revision 086,
Vol. 2A Table 2-22 and pp. 3-365 and 3-521, and Vol. 2B pp. 4-284,
4-288, 4-303 and 4-307.
[Intel instruction reference](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| Only the decoded operand reaches the device. | Check unaligned and page-end addresses, wrong exit direction, VEX.L, reserved extraction vvvv, and the adjacent watched byte. | High |
| A saved transaction retains the inputs needed for one completion. | Restore fresh CPU, VM and RAM owners with `UD2` at the saved RIP. Check exactly one completion, the resulting XMM state or store payload, and the next RIP. | High |
| Immediate handling is independent of the FP environment. | Vary the insertion lane, ignored source bits and zero mask on the RAM reference. Compare all 32 vector bytes, the memory operand, RFLAGS and MXCSR. | High |

The pre-change planner rejected all 20 encodings before device dispatch.
The Rosetta RAM witness returned 200 matching observations, using five
immediates and both unaligned and guard-page placements. The owning MMIO
and ISA-oracle binaries passed 199 and 102 tests. All 108 SDK-owner tests
passed, including eight stopped element transactions with watches at the
last operand byte or the byte after it.

The signed `xmm-elements` guest completed all 200 cases at revision
`1a6c62f9af1a74ca2fad2a359ed610446dd4fda8` on hosted Intel macOS
15.7.9 (24G830). The run passed 100 direct transactions and 100 continuations
restored into fresh owners. Every reported transfer width, 32 B vector
state, and device operand matched the independent Rosetta RAM reference.
The archive verifier matched 5,033 input file hashes to Git, checked both
archive digests, and verified the x86-64 executable signature and hypervisor
entitlement. The observation stream SHA-256 is
`a9c4763a9b37db4094872b9b453f0a6de541e225d82cf3d6730801e700b40324`.
Bare-metal Intel execution and the remaining MMIO, interrupt and
checkpoint coverage are open.
[Hosted Intel run 46201703481](https://github.com/HexRaysSA/rax/actions/runs/46201703481)

### Stopped vector and port input consistency

The Intel owner now checks each saved scalar port input against RAX. It also
checks the preserved lane for legacy XMM merge loads, the saved destination
source for legacy packed operations, and the flags captured by PTEST and
PCMPxSTRx. Explicit-length string comparisons verify the captured EAX/EDX or
RAX/RDX length pair. A terminal SDK error may occur after a register update, so
those records retain their failed transaction and suppress replay.

The predecessor admitted inconsistent MOVHPS, PADDB, PTEST, PCMPESTRI and
PCMPISTRI records. The portable Intel checkpoint and XSAVE test selectors passed
46 tests. The matching controls restored byte for byte, and each
terminal completion still retained its failure. The next section records
hosted qualification of this change. Bare-metal Intel remains open.

#### Hosted Intel stopped-input qualification

Five hosted Intel macOS jobs ran the signed guest consumer from
`7ae5cccd5b197ed59ed448476771db32a8ab4fa2` inside a hypervisor guest.
Together they passed 955 cases.

| Profile | Direct | Restored | Other | Workflow |
| --- | ---: | ---: | ---: | --- |
| XMM lanes | 24 | 24 | 0 | [46227319148](https://github.com/HexRaysSA/rax/actions/runs/46227319148) |
| Vector logic | 60 | 60 | 12 alignment faults | [46227321660](https://github.com/HexRaysSA/rax/actions/runs/46227321660) |
| Vector bit test | 36 | 36 | 1 alignment fault | [46227324488](https://github.com/HexRaysSA/rax/actions/runs/46227324488) |
| Packed string | 128 | 128 | 0 | [46227326999](https://github.com/HexRaysSA/rax/actions/runs/46227326999) |
| Port debug priority | 96 | 288 | 48 debug controls and 14 fenced replies | [46227329319](https://github.com/HexRaysSA/rax/actions/runs/46227329319) |

Each vector result matched its corresponding direct and fresh-owner
fingerprint. The packed-string consumer also ran an independent native RAM
reference for each form. The port program tested all four restore selectors
across both trap flag and host stepping settings. While a device transaction
or its guest debug trap was pending, both external event injections were
denied. After the guest completed the transaction, handled any #DB, and
halted, it accepted the selected IRQ or NMI and its handler ran once. All
192 halted-port NMI cases completed. The separate hosted cold and running
PIO-entry NMI failures and bare-metal Intel macOS remain open.
[Earlier SDK NMI control](hvf-interrupt-window/README.md#hot-entry-and-independent-sdk-control)

Both downloaded archive digests, the Mach-O CPU type, strict code signature
and hypervisor entitlement matched the source and execution receipts.
Verification from Git blobs checked 5,005 engine files and 37 consumer
files against the reported source fingerprints. The separate portable
context tests exercise malformed captured register images.

### Retained scalar port output

A stopped Intel HVF CPU already contains the bytes of a pending scalar OUT
separately from its actual accumulator. Capture and decoding require the
payload to match the low 1, 2, or 4 B of RAX. Completing OUT advances the
instruction and publishes the device acknowledgment. It leaves RAX
unchanged, including when acknowledgment fails. The validation's time
and space bounds are constant per CPU.

The regression constructs a genuine-width pending packet and tests each
payload byte independently. The predecessor accepted all seven changed
bytes in both capture and direct serialized-record decoding. The
corrected owning selectors passed 47 portable context
and XSAVE cases. A change outside the stored width still passes.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| A pending scalar OUT is sourced from the accumulator. | For each width, flip every payload byte in turn without changing the bank. Require rejection at capture and at decoding of independently serialized bytes. | High |
| Upper accumulator bytes are outside the port operand. | Change bit 48 in RAX and repeat capture with the same payload. | Medium |

### VEX broadcast device reads

The planner issues one translated read for a scalar or a 128-bit tuple.
The replay descriptor stores the source width and vector destination. The
reply repeats those bytes into the destination and VEX.128 clears the
upper half of the YMM register. The operation preserves flags and retires
once after a complete reply.

| Instruction | Read size (B) | Destination |
| --- | ---: | --- |
| `VPBROADCASTB` | 1 | XMM or YMM |
| `VPBROADCASTW` | 2 | XMM or YMM |
| `VBROADCASTSS`, `VPBROADCASTD` | 4 | XMM or YMM |
| `VPBROADCASTQ` | 8 | XMM or YMM |
| `VBROADCASTSD` | 8 | YMM |
| `VBROADCASTF128`, `VBROADCASTI128` | 16 | YMM |

The portable test makes the byte after the expected operand RAM to catch
oversized device requests. It serializes the in-flight read, verifies that a
short reply leaves the vector and retirement frontier untouched, and
delivers the exact reply twice to verify one publication. Independent
Rosetta RAM execution matched all thirteen result vectors and the VEX.128
upper-half clearing. The `vector-broadcast` hosted workflow profile covers
thirteen direct and thirteen fresh-owner device reads.

Intel specifies the encodings and operand widths in Vol. 2C.
[Intel SDM, VBROADCAST and VPBROADCAST](https://cdrdv2-public.intel.com/850976/326018-087-sdm-vol-2c.pdf)

#### Hosted Intel broadcast qualification

The signed x86-64 consumer built from `c34b55ed3aed9dee83e4818d70933862fbb6b906`
passed all 26 cases on hosted Intel macOS with nested HVF. For each of the 13
memory forms, the direct and reconstructed-owner runs exposed a pending
read of the specified width and completed it once. All 26 fingerprints matched the
independent Rosetta RAM reference. The native consumer also checked all
four destination chunks, flags, and the retirement boundary. Bare-metal
Intel macOS validation remains open.
[Hosted Intel run 46258272952](https://github.com/HexRaysSA/rax/actions/runs/46258272952)

Verification matched both archive digests, the prepared executable hash,
the strict Mach-O signature, and the hypervisor entitlement. Source hashes
matched 5,018 engine inputs and 38 consumer inputs read from Git.

### VEX YMM lane transfers

| Memory form | Device transfer | Register effect |
| --- | --- | --- |
| `VINSERTF128`, `VINSERTI128` | Read 16 B | Replace one destination lane with device data and copy the other lane from the first source. |
| `VEXTRACTF128`, `VEXTRACTI128` | Write 16 B | Copy the selected source lane to the device. |

Bit 0 of the immediate selects the 128-bit lane. Insertion retains the
first source as part of the pending read. Extraction materializes the
selected bytes in the existing 16 B output packet before publishing the
device request. Each operation preserves flags and retires once after
successful completion. The time and memory bounds are constant per
transaction.

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| Only the decoded 16 B operand reaches the device. | Use an unaligned operand with RAM immediately after it. Reverse the exit direction and try the register-only encodings. | High |
| Lane selection and encoding admission follow the VEX forms. | Exercise both lanes with upper immediate bits set, change VEX.L, VEX.W or pp, and change reserved extraction vvvv. Check register aliasing and the compatibility-mode source selector separately. | High |
| The stalled transaction retains everything needed for one completion. | Supply a short reply and then a duplicate reply in the portable test. The hosted profile also restores pending transactions into fresh owners with `UD2` at the saved RIP. | High |

The predecessor rejected `VINSERTF128` in metadata before device
dispatch. The portable HVF MMIO suite passed all 215 cases. An independent
x86-64 RAM probe under Rosetta matched 40
observations across the four forms, five immediates and two placements.
The `xmm-elements` native profile includes 20 direct and 20 restored YMM
lane transactions. The x86-64 macOS library and guest consumer built, and
the signed consumer passed strict signature verification.

Encoding and exception rules follow Intel SDM Vol. 2A §2.3.5 and the four instruction entries in Vol. 2C.
[Archived combined volumes](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf) [Intel SDM Vol. 2C](https://cdrdv2-public.intel.com/929355/326018-093-sdm-vol-2c.pdf)

#### Hosted Intel YMM lane qualification

The signed consumer at `32a81b009b2e17a86accb86159cf186dd06b087d`
passed all 240 `xmm-elements` cases on nested Intel macOS 15.7.9
(24G830, SDK 15.5). All 40 new observations matched the independent
RAM probe's device payload and all 32 B of vector state. The native
consumer checked the remaining vector registers, RFLAGS and
retirement in all 20 direct and 20 reconstructed-owner cases.
[Hosted Intel run 46265538641](https://github.com/HexRaysSA/rax/actions/runs/46265538641)

Verification matched both archive digests, all 5,018 engine input hashes
and 38 consumer input hashes against Git, and the x86-64 consumer's
signature, executable hash and hypervisor entitlement. The observation
stream SHA-256 is
`6f2b0c99a07fe4cbd3dcb1f4a7d2f62eb00ca2a6c07bebe6692759e87c0c3c2e`.
Physical Intel validation remains open.

### VEX F16C packed conversions

| Memory form | Device transfer | Architectural effect |
| --- | ---: | --- |
| `VCVTPH2PS xmm, m64` | Read 8 B | Widen four binary16 elements and clear the destination upper YMM half. |
| `VCVTPH2PS ymm, m128` | Read 16 B | Widen eight binary16 elements. |
| `VCVTPS2PH m64, xmm, imm8` | Write 8 B | Narrow four binary32 elements. |
| `VCVTPS2PH m128, ymm, imm8` | Write 16 B | Narrow eight binary32 elements. |

The pending read record retains the destination, MXCSR, exception delivery
control and guest data-breakpoint causes. A successful reply publishes the
destination and MXCSR through one XSAVE update. The pending write record
retains the converted bytes and the MXCSR flags to accrue when the device
acknowledges the write. Restore checks the write against the recorded vector
source and rounding control. A successful completion retires once. An unmasked
exception queues the guest fault at the instruction RIP and suppresses destination
publication. Each conversion pass processes n = 4 or 8 lanes in O(n) time.
Scratch data is bounded by a 32 B vector and a 16 B device operand.

Some Intel models can update MXCSR before a store VM exit. The pending
record preserves the SDK's captured MXCSR and merges accrued flags
idempotently at completion.
[Intel Core 11th generation erratum TGL037](https://edc.intel.com/output/DownloadPdfDocument?id=7228)

| Assumption | Falsification probe | Impact |
| --- | --- | --- |
| The decoded memory range covers the entire packed operand. | Exercise both widths with unaligned addresses and adjacent RAM canaries, reverse the EPT direction and change reserved VEX fields. | High |
| MXCSR and AVX controls apply at the stopped guest boundary. | Compare the vector, store bytes and MXCSR against the identical Intel RAM instruction with signaling NaNs, subnormals and a rounding tie. Check the fault frame and retained destination for unmasked invalid. | High |
| Reconstructing an owner preserves a pending conversion. | Capture requests on both sides, destroy the VM and vCPU owners, restore the record and complete once. Check the stopped RIP and compare the full modeled FP image. | High |

The predecessor rejected the F16C memory form in the MMIO metadata decoder.
The portable suites passed 216 MMIO, 15 VM-exit and 19 event-injection tests.
The conversion filter passed 16 tests, including 10 direct and direct-to-SMIR
F16C regressions. The Intel model passed 20 focused MMIO tests across two new
F16C regressions and existing continuation, debug and migration cases.

Intel defines the memory widths, VEX encoding and Type 11 exception conditions
in the instruction entries and the instruction-format chapter.
[Intel SDM Vol. 2A, Table 2-26](https://cdrdv2-public.intel.com/843847/253666-sdm-vol-2a-dec-24.pdf)
[Intel SDM Vol. 2C, VCVTPH2PS and VCVTPS2PH](https://cdrdv2-public.intel.com/929355/326018-093-sdm-vol-2c.pdf)

#### Hosted Intel F16C qualification

The signed consumer at `75ecc7ab6034cc08c61c6aef4feef3e60282c33b`
passed all 20 cases on nested Intel macOS 15.7.9 (24G830, SDK 15.5).
Each case compared the intercepted operand with the same instruction
executed against guest RAM. Eight cases reconstructed the VM and vCPU
while the transfer was pending. Twelve exercised isolated unmasked
invalid operation and compared the selected fault, saved RIP, MXCSR and
destination state. The narrow form also exercised a rounding tie under
MXCSR round-toward-positive-infinity. Bare-metal Intel macOS and mixed
unmasked exception classes remain unverified.
[Hosted Intel run 46281695681](https://github.com/HexRaysSA/rax/actions/runs/46281695681)

Both archive digests, the x86-64 signed consumer and its hypervisor
entitlement matched. Verification matched 5,021 engine and 40 consumer
source hashes against Git. Execution artifact 15318547408 has SHA-256
`e7a79caf513ee9d3497c4fe0db1142079a5750c18cfc295d9512c1c0beddd5f6`.

### Packed binary32 to signed dword conversions

| Encoding | Memory read | Destination on successful completion |
| --- | ---: | --- |
| `CVTPS2DQ`, `CVTTPS2DQ` (SSE2) | 16 B | Four dwords in XMM. Preserve the upper vector lanes. |
| `VCVTPS2DQ`, `VCVTTPS2DQ` (VEX.128) | 16 B | Four dwords in XMM. Clear the upper vector lanes. |
| `VCVTPS2DQ`, `VCVTTPS2DQ` (VEX.256) | 32 B | Eight dwords in YMM. Clear the upper vector lanes above YMM. |

The planner checks the translated memory address and exit direction. The
SSE2 forms require 16 B alignment. VEX accepts unaligned sources, ignores
VEX.W, and requires the encoded VEX.vvvv field to be `1111b`. The hardware
and the native owner both enforce guest FP control admission for the selected
encoding.

The conversion uses the binary32 encoding directly. The rounding forms use
MXCSR.RC, and the truncation forms use round toward zero. DAZ substitutes zero
for a subnormal input. Finite fractional source operands can set Precision.
NaN, infinity, and out-of-range inputs set Invalid and yield `0x80000000`
when masked. The valid `-2^31` boundary has the same result bits and sets no
exception. An unmasked Invalid stops the pack before Precision is detected.
A delivered fault leaves the destination and RIP unchanged and discards the
pending data-breakpoint causes. CR4.OSXMMEXCPT selects `#XM` or `#UD`.
Completion takes O(n) time for n = 4 or 8 lanes and a fixed 32 B result buffer.
[Intel SDM Vol. 1 §§11.4.1.6, 11.5.3.2–3 and Vol. 2A instruction entries](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

The pending input retains the encoding, destination, length, MXCSR,
exception control, and breakpoint causes. Restore checks those controls
against the saved CPU image. A fault or completion error can leave accrued
MXCSR status visible. The record accepts an updated MXCSR only when it
matches the flags derived from the retained device reply. A terminal
completion failure remains fenced after restore.

| ID | Assumption and basis | Dependent result | Stress test and falsification probe | Status |
| --- | --- | --- | --- | --- |
| A1 | The Intel pre-computation and post-computation phases apply to the packed conversions. | Fault flags and retirement. | Put a quiet NaN and a fractional value in separate lanes. Compare `#XM`/`#UD`, MXCSR, saved RIP, and destination against guest RAM. | The 36 hosted SIMD-fault cases match. |
| A2 | The captured tuple stays authoritative while device input is outstanding. | Cold continuation and exact width. | Replace the stopped SDK owner and present different instruction bytes at the saved RIP. The pending request must reappear without guest entry. After a failed injection, restore the reply and reject redispatch. | The SDK-model tests pass. All 42 hosted reconstructed-owner cases match guest RAM. |
| A3 | Guest RAM outputs can distinguish each upper-lane policy. | XSAVE publication. | Seed an upper destination sentinel and compare all 32 B across the three forms. | The masked Rosetta probe matched 32 observations. The hosted comparison matched all 86 cases. |

The predecessor rejected `66 0F 5B 07` before issuing a device request. The
complete MMIO and SDK-model suites passed 220 and 117 tests. The C API unit
suite passed 295 tests and left its 40 ignored cases disabled. QEMU 11.1.2
delivered `#GP` for a misaligned SSE2 RAM operand. It completed unmasked
conversion cases without a guest SIMD fault on both tested CPU models, so
those runs supply no unmasked-fault evidence. The `packed-i32` hosted profile
compares fresh and reconstructed-owner MMIO against the same native guest RAM
operation. Bare-metal Intel qualification and EVEX MMIO remain open.

#### Native MXCSR mask discovery

The first hosted run passed the two round-to-nearest SSE2 cases. It stopped
while reading CPU state after guest RAM execution with DAZ enabled. The
guest had accepted DAZ, but RAX enforced an MXCSR mask that excluded bit 6.
The SDK model reproduces that error when its initial image provides no mask
and RAX falls back directly to `0xffbf`.
[Hosted Intel run 46301100486](https://github.com/HexRaysSA/rax/actions/runs/46301100486)

The native owner now checks host FXSAVE when the SDK image leaves
`MXCSR_MASK` zero. An explicit SDK mask still governs admission. When
both sources return zero, the fallback remains `0xffbf`. FXSAVE reads a
512 B area and leaves the host FP state intact.
[Intel SDM Vol. 2B, FXSAVE](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

An otherwise identical destination with mask `0xffff` accepts a previously
saved `0xffbf` record. A load of MXCSR already waiting for its device reply
keeps the issuing owner's recorded mask across repeated checkpoints. The
portable record rejects the reverse change and other producer differences.

#### Hosted Intel packed binary32 conversion qualification

The signed consumer at `20a415f7d25d66fedf213f605e464d0433c7f1d3`
matched the guest RAM reference in all 86 cases on nested Intel macOS 15.7.9
(24G830, SDK 15.5). The 48 successful conversions exercised all rounding
modes, including DAZ, FTZ, and a pre-existing MXCSR status bit. The 24
`#XM` and 12 `#UD` cases compared the fault RIP, status and unchanged
destination against the same Intel RAM instruction. Two misaligned SSE2
cases delivered `#GP(0)` without a device read. Forty-two cases destroyed
and reconstructed the native owner while the device read was outstanding.
[Hosted Intel run 46303459298](https://github.com/HexRaysSA/rax/actions/runs/46303459298)

Independent verification matched the 86 recorded 32 B vector images, MXCSR
values and fault addresses. Both archive digests, all 5,028 engine inputs
and 41 consumer inputs, and the signed x86-64 consumer's executable hash
and hypervisor entitlement matched. The observation stream SHA-256 is
`b4c231f9ce7711c49aaafba66edbb83445a47ea181b89e065838d374a5c3f5ec`.

The shared F16C completion path also passed all 20 existing hosted cases
at `cc377db35b8cc910293555471979a09fcc7efe15`. The observation stream
matched the pre-refactor F16C run byte for byte.
[Hosted Intel F16C run 46301716867](https://github.com/HexRaysSA/rax/actions/runs/46301716867)

### Packed binary64 to signed dwords

`CVTPD2DQ` and `CVTTPD2DQ` use the same deferred input and SIMD retirement
path. The source width comes from the instruction encoding. The pending
record keeps it independently of the destination width. The first three
wire discriminants continue to decode historical packed binary32 records.

| Encoding | Device transfer | Result in XMM | Upper YMM |
| --- | --- | --- | --- |
| SSE2 | 16 B, 16 B alignment | Two dwords in the low 8 B, high 8 B zeroed | Preserved |
| VEX.128 | 16 B | Two dwords in the low 8 B, high 8 B zeroed | Zeroed |
| VEX.256 | 32 B | Four dwords | Zeroed |

The conversion rounds each finite source to an integer before checking the
signed 32-bit range. For example, `2147483647.5` rounds to `2147483648`
under round-to-nearest-even and raises invalid. Truncation yields
`2147483647` and raises precision. Invalid lanes contribute the indefinite
integer when masked. DAZ substitutes signed zero before conversion.
Unmasked invalid suppresses the pack's precision stage. Completion takes
O(n) time for n source lanes and uses a fixed 32 B result buffer.
[Intel SDM Vol. 1 §§11.4.1.6, 11.5.3.2–3 and Vol. 2A CVTPD2DQ and CVTTPD2DQ](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| Source size and destination width are independent. | High | Issue both VEX lengths with upper-YMM and high-XMM sentinels. Require one exact-width device request and the expected 32 B register image. |
| MXCSR controls both rounding and fault priority. | High | Mix NaN and fractional lanes, vary all rounding modes at both signed limits, and toggle DAZ with signed subnormal inputs. Compare status, exception vector, fault RIP and destination. |
| Pending input carries the entire conversion boundary. | High | Replace the native CPU owner while the read is outstanding. Require the restored request with the same width before guest entry. Read back the original binary32 wire format as a compatibility check. |

The predecessor rejected `F2 0F E6 07` before a device request. The
complete MMIO and Intel SDK-model suites passed 223 and 117 tests. The
`packed-double-i32` hosted profile ran commit
`3c12531dc04819edf4f1b6e372c384b767cd8421` on nested Intel macOS 15.7.9
(24G830, SDK 15.5). All 134 RAM and MMIO comparisons passed, including
66 reconstructed-owner cases. The guest observed 24 `#XM`, 12 `#UD`,
and two legacy alignment `#GP(0)` faults.
[Hosted Intel run 46315560587](https://github.com/HexRaysSA/rax/actions/runs/46315560587)

An independent Python calculation matched each 32 B vector image, MXCSR
value and fault address. Both artifact digests, the signed hypervisor
entitlement and executable hash, 5,032 engine inputs, 41 consumer inputs,
and both build scripts matched the pinned source and run. The observation
stream SHA-256 is
`68b0f72d5c3e8b170f1948fe960d6be9c2c3592d60c3b1a313a7e5e1c751186e`.
EVEX and bare-metal Intel qualification remain open.

### Packed binary32 and binary64 precision conversions

`CVTPS2PD` and `CVTPD2PS` device reads use the packed SIMD input
continuation. The encoding determines the device read width independently
of the destination register width.

| Instruction | Encoding | Read | Destination | Upper YMM |
| --- | --- | --- | --- | --- |
| `CVTPS2PD` | SSE2 | 8 B | Two binary64 values in XMM | Preserved |
| `VCVTPS2PD` | VEX.128 | 8 B | Two binary64 values in XMM | Zeroed |
| `VCVTPS2PD` | VEX.256 | 16 B | Four binary64 values in YMM | Two converted values |
| `CVTPD2PS` | SSE2 | 16 B, 16 B alignment | Two binary32 values in XMM, high 8 B zeroed | Preserved |
| `VCVTPD2PS` | VEX.128 | 16 B | Two binary32 values in XMM, high 8 B zeroed | Zeroed |
| `VCVTPD2PS` | VEX.256 | 32 B | Four binary32 values in XMM | Zeroed |

Completion uses the SMIR precision conversion's integer rounding for each
source lane. MXCSR controls rounding, denormal inputs, flush-to-zero and
exception masks. An unmasked operand exception suppresses the pack's
result exceptions. `CR4.OSXMMEXCPT` selects `#XM` or `#UD` for an unmasked
SIMD exception, and fault completion preserves the destination and fault
RIP. The conversion takes O(n) time for n source lanes and uses a fixed
32 B result buffer. [Intel SDM Vol. 1 §§11.5.2–3 and Tables D-11, D-12,
D-16 and D-17, and Vol. 2A CVTPS2PD and CVTPD2PS](../specifications/x86_64/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| Source width and destination width follow the encoding independently. | High | Compare all six forms against Intel guest RAM with an unaligned binary32 source, a misaligned SSE2 binary64 source, and upper-YMM sentinels. |
| MXCSR status is reproducible after a device read. | High | Compare signed ties, signaling NaNs, denormal input, exact and inexact exponent exceptions, and mixed fault priority against Intel guest RAM. |
| The existing checkpoint record can retain the new boundary. | High | Restore all six forms into a new native owner before returning the device bytes, and decode historical integer-conversion records. |

The baseline rejected `0F 5A 07` before requesting device data. The full
portable MMIO suite passed 228 tests, and the Intel SDK model passed 113.
The `packed-precision` profile at `77b6e326f497376ef5d8e94e9a76f287708a79c8`
matched Intel guest RAM in all 103 cases on nested macOS 15.7.9 (24G830,
SDK 15.5). The cases included 51 reconstructed owners, 48 `#XM` faults,
six `#UD` faults, and one legacy alignment `#GP(0)` before device access.
[Hosted Intel run 46320813405](https://github.com/HexRaysSA/rax/actions/runs/46320813405)

Independent verification matched all vector images, MXCSR values and fault
addresses. Both archive digests, the signed consumer's executable hash, and
the hashes of all 5,036 engine inputs and 41 consumer inputs matched. The
observation stream SHA-256 is
`e9cbb0195986b00a24fb995f7eeb3c9b41c1ae90618ec146e82ef748c8d42779`.

### Packed signed dwords to binary32 and binary64

| Instruction | Encoding | Device read | Result | Upper YMM |
| --- | --- | --- | --- | --- |
| `CVTDQ2PS` | SSE2 | 16 B, 16 B alignment | Four binary32 values in XMM | Preserved |
| `VCVTDQ2PS` | VEX.128 | 16 B | Four binary32 values in XMM | Zeroed |
| `VCVTDQ2PS` | VEX.256 | 32 B | Eight binary32 values in YMM | Four converted values |
| `CVTDQ2PD` | SSE2 | 8 B | Two binary64 values in XMM | Preserved |
| `VCVTDQ2PD` | VEX.128 | 8 B | Two binary64 values in XMM | Zeroed |
| `VCVTDQ2PD` | VEX.256 | 16 B | Four binary64 values in YMM | Two converted values |

Binary64 has 53 significand bits and exactly represents every signed 32-bit
integer. The binary32 conversion rounds from that exact value with the saved
MXCSR rounding mode. At the first positive tie, `2^24 + 1` is halfway
between `2^24` and `2^24 + 2` in binary32. Round-to-nearest-even selects
`2^24` and round-toward-positive selects `2^24 + 2`. Both set precision
status. Binary64 conversion leaves MXCSR status intact. When precision is
unmasked, binary32 conversion raises `#XM` or `#UD` according to
`CR4.OSXMMEXCPT` before committing the destination or advancing RIP.
Completion takes O(n) time for n source lanes and uses a fixed 32 B result
buffer. [Intel SDM Vol. 2A, CVTDQ2PS and CVTDQ2PD](https://cdrdv2-public.intel.com/812383/253666-sdm-vol-2a.pdf)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The instruction encoding fixes the read width independently of the result width. | High | Exercise all six forms with unaligned addresses where allowed, a misaligned SSE2 binary32 source, and upper-YMM sentinels. Reject register-only, reserved VEX.vvvv and EVEX forms in the device planner. |
| Binary32 completion rounds once and reports only precision for an inexact lane. | High | Convert positive and negative ties and both signed endpoints with all four rounding modes. Unmask precision and check the exception vector, fault RIP and unchanged destination. Inexact input confined to the high half can affect only VEX.256. |
| Checkpoint replay retains the issuing controls and supports earlier packed-conversion records. | High | Freeze each device read before its reply, reconstruct the owner and compare the resumed result with the same instruction on Intel guest RAM. Rerun the historical wire-format check. |

The baseline stopped before a device read for `0F 5B 07` because the
metadata decoder did not cover the instruction. All 400 portable tests
passed across the MMIO, ISA oracle, pinned workflow, event injection, guest
translation, run-loop and synchronous-exit suites. The 230 MMIO tests
included the historical packed-conversion wire-format check.

The `packed-i32-to-fp` profile at `9fcf74efd93d184cd2e007d0bb7533a798cb0ec0`
matched Intel guest RAM in all 73 cases on nested macOS 15.7.9 (24G830,
SDK 15.5). The cases included 36 reconstructed CPU owners, six `#XM`
faults, six `#UD` faults and one legacy alignment `#GP(0)` before device
access. [Hosted Intel run 46328327554](https://github.com/HexRaysSA/rax/actions/runs/46328327554)

An independent integer-rounding calculation matched all vector images,
MXCSR values and fault addresses. Both archive digests, the signed
executable hash and the hashes of all 5,039 engine and 41 consumer inputs
matched. The observation stream SHA-256 is
`7f16a08ab9826c64c5913e5710a0326b1e0f26408276b308be2d2db9fa49690b`.
EVEX and bare-metal Intel macOS qualification remain open.

### Scalar conversions with an XMM destination

| Instructions | Device source | XMM result |
| --- | --- | --- |
| `CVTSI2SS`, `VCVTSI2SS` | Signed 32-bit or, in 64-bit code, signed 64-bit integer | Binary32 in bits 31:0 |
| `CVTSI2SD`, `VCVTSI2SD` | Signed 32-bit or, in 64-bit code, signed 64-bit integer | Binary64 in bits 63:0 |
| `CVTSS2SD`, `VCVTSS2SD` | 4 B binary32 | Binary64 in bits 63:0 |
| `CVTSD2SS`, `VCVTSD2SS` | 8 B binary64 | Binary32 in bits 31:0 |

Legacy SSE preserves the destination above the low scalar lane. VEX copies
those XMM bits from its explicit merge operand and clears upper YMM. The
retained MMIO descriptor saves the merge data, issuing MXCSR, exception
control and data-breakpoint causes. Restore compares the consumed part of the
merge operand, the FP execution controls and the accrued status with the
saved CPU before completing input. The pending-input discriminator was
appended after the existing records.

Conversions take one 4 B or 8 B read. The integer path rounds its exact source
in one step. For example, near `2^62` binary32 has spacing `2^39`, so
`2^62 + 2^38 + 1` rounds to `2^62 + 2^39` in nearest-even mode. Rounding
through binary64 would erase the final `+1` and select `2^62` on the second
rounding. Scalar completion takes O(1) time and space. Precision conversion
applies DAZ before arithmetic, observes FTZ on a tiny result, and prioritizes
unmasked invalid and denormal exceptions. An unmasked exception accrues the
relevant MXCSR status and leaves XMM, upper YMM and the instruction pointer at
the fault frontier. The planner admits the portable VEX.L=0 forms. Intel
cautions that VEX.L=1 can behave differently across processor generations.
[Intel SDM Vol. 2A, CVTSD2SS, CVTSI2SD, CVTSI2SS and CVTSS2SD](https://cdrdv2-public.intel.com/835757/325383-sdm-vol-2abcd.pdf)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The encoding determines source width and both vector register roles. | High | Exercise each legacy and VEX form, W=1 in compatibility code, and extended destination and merge registers. Use distinct vector sentinels in the hosted guest. |
| Restored input uses the issuing precision and generates the same exception as native RAM. | High | Restore at a pending read. Vary rounding, NaN and denormal handling, exception masks and `CR4.OSXMMEXCPT`. Check destination, MXCSR, debug publication, and retirement or fault RIP. |
| Historical MMIO checkpoint payloads remain readable. | Medium | Rerun the historical packed conversion wire-format check in the portable suite. Compare native saved frontiers before and after reconstructing the owner. |

The baseline rejected `F3 0F 2A 07` before requesting device bytes.
[Hosted Intel macOS run 46331221234](https://github.com/HexRaysSA/rax/actions/runs/46331221234)
matched guest RAM for all 212 device observations at `2bdf4f78212ea`,
including 106 reconstructed CPU owners, 36 `#XM` and 16 `#UD` outcomes.
Independent arithmetic and state checks matched every observation. The signed
executable, prepared inputs and both archive digests matched the dispatched
revision. The observation stream SHA-256 is
`cb74c6aad314f5c46b72f1d42dcfb7dc2ebdc969f1d501ab93df451f22847445`. The runner was virtualized. EVEX and bare-metal Intel macOS
qualification remain open.

### Scalar conversions to a general-purpose register

| Instructions | Device source | Rounding |
| --- | --- | --- |
| `CVTSS2SI`, `VCVTSS2SI` | 4 B binary32 | MXCSR.RC |
| `CVTSD2SI`, `VCVTSD2SI` | 8 B binary64 | MXCSR.RC |
| `CVTTSS2SI`, `VCVTTSS2SI` | 4 B binary32 | Toward zero |
| `CVTTSD2SI`, `VCVTTSD2SI` | 8 B binary64 | Toward zero |

The decoder selects the memory width from the mandatory prefix. A 64-bit
integer destination requires 64-bit code and a width bit. A 32-bit result
zero-extends into the saved GPR. DAZ substitutes signed zero for a subnormal
input. The supported SIMD exceptions are invalid and precision. The exact
conversion checks the signed range after rounding, so for binary64
`2^31 - 0.5`, nearest-even exceeds the signed dword maximum and truncation
returns `2^31 - 1`. Masked invalid produces the integer indefinite bit
pattern. Conversion and completion use O(1) time and space.
[Intel SDM Vol. 2A, CVTSD2SI, CVTSS2SI, CVTTSD2SI and CVTTSS2SI](https://cdrdv2-public.intel.com/835757/325383-sdm-vol-2abcd.pdf)

Completion commits MXCSR status before publishing the destination, guest data
breakpoints and retirement. An unmasked exception stops that sequence after
MXCSR, at the saved instruction. The appended pending-input record retains
the original destination and FP controls. A failed host write retains the
reply, and restore accepts only CPU state consistent with that reply and the
MXCSR-before-GPR write order.

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The source size is independent of the destination size. | High | Exercise all 16 legacy and VEX.L=0 forms, W=1 in 32-bit compatibility code, and an extended register destination. |
| MXCSR and the destination match the executing CPU at the stopped boundary. | High | Vary RC, DAZ, exception masks and CR4.OSXMMEXCPT. Restore before the device reply and recheck the result or fault RIP against native RAM. |
| Partial host completion cannot be replayed with mismatched CPU state. | High | Force a GPR write failure after MXCSR commits. Retain the reply, round-trip the record and reject a forged destination or the destination committed before MXCSR. |

The baseline rejected `F3 0F 2D 07` at metadata admission. The
`scalar-fp-to-integer` hosted profile compares 512 device observations against
Intel guest RAM, including 256 reconstructed CPU owners. The profile uses
64-bit code and unaligned 4 B and 8 B operands. All 512 observations passed in
[hosted run 46332448679](https://github.com/HexRaysSA/rax/actions/runs/46332448679)
at `cde6a2197`. EVEX and bare-metal Intel macOS qualification remain open.
