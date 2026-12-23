# A32/T32 D16 register-bank admission

`MVFR0.SIMDReg=1` exposes D0-D15; S0-S31 alias that bank. The
standalone executor now rejects D16-D31 operands and block transfers whose
last D register exceeds D15 before FP access traps, destination writes,
memory operations, or base writeback. Advanced SIMD requires the D32 bank.
`SIMDReg=0` and reserved field values do not enable FP instructions.

The guard distinguishes operand roles: conversion integer/S-register operands,
fixed-point fractional immediates, VMOV literals, and zero comparisons do not
accidentally count as high D registers. Core pair/lane moves and scalar memory
transfers use decoded FP operands. Register-bank admission does not infer a
double-precision arithmetic requirement from a 64-bit storage operand.

The D32 path remains available to the enclosing AArch64 PE. D16 is a standalone
A32 configuration, not a claimed valid ARMv8-A mixed-width profile. Scalar
precision, divide/square-root feature fields, Advanced SIMD subfields, coherent
feature identity and the remaining security/debug cases require separate
qualification before A32-FP can be closed.

## Evidence and reproduction

[Arm reference and QEMU provenance](provenance.json) records the retained
primary sources, exact field definitions and runtime evidence. [Assembly](cases.s)
and [assembler output](assembly.json) retain 35 paired ARM/Thumb encodings.
The independent Cortex-A15 campaign passes 132 cases: 33 operations, two
execution states and two actual accepted D16/D32 profiles. Directed conversions
require a newer architecture than Cortex-A15, so their four RAX controls use
the manual's register-bank rules rather than that QEMU model as an oracle.

The RAX baseline passes the full-bank controls and fails four regression groups:
scalar high-D access, core/memory transfers, crossing block transfers and
Advanced SIMD under D16. Raw failure logs remain in the audit evidence.
The registered `a32_fp_controls` target owns these regressions; no new Cargo
test target or CI shard is required.

```sh
cargo test --locked --no-default-features \
  --features guest-arm,x86_64-suite,smir-jit,hvf --test a32_fp_controls \
  -- --test-threads=1 --nocapture
```

[Validation receipts](qualification.json) record 31 owning tests, 497 VFP tests,
five core-pair tests, formatting and scoped Clippy, all passing.
Runs validate the combined integration checkout, which also contains unfinished
native checkpoint changes; they do not imply closure of C-STATE, C-SMP or C-HVF.

## Standalone FP control register views

The standalone guest CP15 view derives fixed bank controls from `MVFR0.SIMDReg`
and Advanced SIMD controls from the bank and `MVFR1.SIMDLS`/`SIMDInt`. D16
lacks Advanced SIMD. With D32, either implemented field keeps the Advanced
SIMD controls available for its instruction class. Fields shown below ignore
writes. The view uses existing checkpoint fields and takes O(1) time and
space. The AArch64-hosted AArch32 view uses its own system controls.
[Arm DDI0406C.d for CPACR, HCPTR and NSACR](../../../specifications/arm/aarch32-fp-profile/armv7ar-ddi0406cd.pdf)

| Profile | Field | Guest readback |
| --- | --- | --- |
| D16 | CPACR.ASEDIS/D32DIS [31:30] | `0b11` |
| D16 | NSACR.NSASEDIS/NSD32DIS [15:14] | `0b11` |
| D16 | HCPTR.TASE [15] | `1` |
| D32 without Advanced SIMD | CPACR.ASEDIS/D32DIS [31:30] | `0b10` |
| D32 without Advanced SIMD | NSACR.NSASEDIS/NSD32DIS [15:14] | `0b10` |
| D32 without Advanced SIMD | HCPTR.TASE [15] | `1` |
| D32 with Advanced SIMD | CPACR.D32DIS [30], NSACR.NSD32DIS [14] | `0` |

The paired ARM and Thumb regression writes the affected fields as zero,
one, then zero with unrelated register bits enabled. It runs on both banks
and reads HCPTR from Hyp mode. The predecessor failed in both instruction
sets. The D16 controls could read as zero, and D32 NSACR read back a set
NSD32DIS bit despite CPACR.D32DIS being unimplemented.

The baseline log SHA-256 is
`555d9aac03e1886131406527def2dfabb0b7b7206d10b6f6c7cacc18fff48686`.
All 47,691 tests in the five unfiltered macOS Arm64 targets passed with
zero failures or ignores. The final log SHA-256 is
`4ac6a0e85de366c0db6816ade0505f5fdb7dd1ccfa16a26961c6eee8438bc278`.

```sh
cargo test --locked --no-default-features \
  --features all-guests,all-personalities,hvf,debug \
  --test arm_vfp_a32 --test a32_fp_controls --test a32_fp_pairs \
  --test arm --test isa_oracle -- --test-threads=4
```

QEMU 11.1.2 Cortex-A15 with `neon=off,vfp-d32=off` reported MVFR0
`0x10110221` and CPACR `0xc0f00000` after writes of both `0x00f00000`
and `0xc0f00000`. Its synthetic D16 preset retained writes to NSACR
bits [15:14] and HCPTR bit [15]. The table follows the Arm register
definitions for those fields. The physical standalone D16 control behavior
remains unverified.

Arm DDI0406C.d A2.6 defines the D32 scalar register bank independently of
Advanced SIMD. B4.1 defines `ASEDIS`, `NSASEDIS`, and `TASE` as read-as-one,
write-ignored (RAO/WI) where FP is present and Advanced SIMD is absent. The
predecessor returned zero for all three fields after guest writes of zero
under scalar-only D32, in both ARM and Thumb. The scalar D32 instruction
control already passed. Baseline commit `4ed02f48a`, log SHA-256
`a709ffd5cf8a4eb4e4daf5b285e8fb7f1edde381201c876f0b6ef9d53ccbd3dd`.

The regression covers three writes per register across five profiles and
both instruction sets. Under scalar-only D32, it checks `VADD.F64` into D16
and denial before effects for 13 Advanced SIMD instruction shapes per
instruction set. The same five unfiltered macOS Arm64 targets passed all
47,692 tests with zero failures or ignores. The final log SHA-256 is
`82d266c4f4bdb0bd03b7b372fa7b48881b92dc5dec429b47fd2b3c5d2e6b19f8`.

QEMU 11.1.2 Cortex-A15 passed 12 adjacent D16/no-NEON and
D32/NEON controls (three operations in ARM and Thumb). It rejected
`-cpu cortex-a15,neon=off,vfp-d32=on` at startup. Scalar-only D32 expected
register behavior therefore comes from the Arm manual. Physical A32 behavior
and an independent executable model for this profile are unverified.

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| Standalone MVFR0.SIMDReg=1 selects the D16 bank with FP and no Advanced SIMD. | High | Use the existing high-register and Advanced SIMD rejection controls alongside the CP15 write/read matrix. A D16 case with Advanced SIMD effects invalidates the derivation. |
| The D32 profile leaves D32DIS unimplemented. | Medium | Verify CPACR.D32DIS and NSACR.NSD32DIS after writes of both bit values. Check that the other writable disable and trap bits still respond. |

## Assumption register

| ID | Assumption | Basis | Dependent result | Stress test and falsification probe | Status |
|---|---|---|---|---|---|
| RB1 | The public standalone MVFR0 bank field constrains executable register accesses. | Arm DDI0487B.a G6.2.107 and independent accepted QEMU profiles. | D16 admission. | High registers in each operand role, block transfer crossing D15; successful execution of an absent register falsifies it. | Baseline exposed the violation; all represented corrected controls pass. |
| RB2 | Scalar S-register and nonregister encoding bits must remain legal with D16. | S0-S31 alias D0-D15; instruction encodings and QEMU controls. | Legal controls preserved. | S31, fixed-point immediates, VMOV literal and zero comparison; rejection falsifies preservation. | Independent and corrected RAX controls passed. |
| RB3 | A standalone D32 profile with both SIMDLS and SIMDInt absent has no executable Advanced SIMD instruction class. | DDI0406C.d A2.6, B4.1; RAX capability checks use the same two fields. | Fixed ASEDIS, NSASEDIS and TASE, with scalar D16-D31 available. | Exercise all three controls with both fields clear and with each implemented alone. A denied high-D scalar VADD, an accepted Advanced SIMD instruction with both fields clear, or a stuck disable/trap bit under either partial profile falsifies the mapping. | RAX regression covers all three checks. |

## Scope and cost

The guard uses bounded operand inspection and fixed-size instruction
classification: O(1) time and O(1) space for the bounded decoded operand vector.
High-impact remaining work is the other profile/control fields and original
checkpoint/SMP/Intel findings; this register-bank correction does not close them.
Physical A32 execution is unverified. QEMU build identity beyond its version
string is unknown. No native lowering changes follow: the A32/T32 SMIR lifters
admit scalar integer forms and reject these FP families before native execution.

## Standalone profile with no FP or Advanced SIMD

With `MVFR0.SIMDReg=0`, CPACR.cp10 and CPACR.cp11 read zero and ignore
writes. HCPTR.TASE reads one and ignores writes. These are the absent
coprocessor and trap rules in Arm DDI0406C.d B4.1.40 and B4.1.64.
[Arm DDI0406C.d](../../../specifications/arm/aarch32-fp-profile/armv7ar-ddi0406cd.pdf)

The regression writes each field zero, one, then zero in ARM and Thumb.
It also checks that a VFP operation and an Advanced SIMD operation fail
before changing any registers. The baseline retained writes to CPACR
bits [23:20] and could clear HCPTR.TASE in both instruction sets.

QEMU 11.1.2 accepted Cortex-A15 with `vfp=off,neon=off,vfp-d32=off`.
CPACR read back zero after writes of both zero and `0x00f00000`. With
the default Cortex-A15 features, it read back `0x00f00000` after the
enable write. QEMU allowed HCPTR.TASE to be cleared in the synthetic
no-FP configuration. The HCPTR expectation follows the Arm manual.
Physical no-FP AArch32 hardware remains unverified.

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The zero register-bank field represents absence of CP10/CP11 FP and SIMD functionality. | High | Write all ones to the access fields and attempt ordinary scalar and SIMD additions. Nonzero readback or any retired FP instruction falsifies the mapping. |
| HCPTR.TASE is fixed with both extensions absent, independently of the NSACR clamp. | Medium | In Hyp, allow both coprocessors through NSACR and clear NSACR.NSASEDIS. Write TASE zero and one. Zero readback falsifies the trap view. |

The baseline at `35024d3e6` failed the paired regression. The baseline log
SHA-256 is `81499ad465a876aa5c37210e9f5e353f66ba835de4aa4c92084929367638ce79`.
The five unfiltered owning targets passed all 47,693 tests with zero failures
or skips. The corrected log SHA-256 is
`80a476c740f3f747af66cdc28fec4411263c0bd57b729a2b3c8c3f401640f459`.
The access masks use O(1) time and space.

### Imported profiles with a register bank

In the standalone ARM and Thumb views, `CPACR.cp10` and `CPACR.cp11`
read zero and ignore writes when the imported profile exposes neither scalar
FP nor Advanced SIMD. This also applies when the profile retains D16 or D32
register storage. The guest view preserves the backing permission bits. Either
scalar FP or an implemented Advanced SIMD instruction class keeps the fields
writable when the security controls permit access. Arm DDI0406C.d B4-1549
specifies read-as-zero, write-ignored fields for absent coprocessors.
[Arm DDI0406C.d](../../../specifications/arm/aarch32-fp-profile/armv7ar-ddi0406cd.pdf)

An imported scalar FP16 profile with neither FP32 nor FP64 can execute half
arithmetic and use VMRS and VMSR. FPSCR exposes FZ16 and the cumulative
exceptions. AHP requires an available half-format conversion and FZ applies to
FP32 and FP64. The mixed-width regression writes FPSCR, adds a subnormal to
zero, and checks the invalid-operation flag produced by adding opposite
infinities in ARM and Thumb. These imported profiles exercise RAX state views.
Physical hardware with these feature combinations is unverified.
[Arm DDI0487B.a G6.2.50 and G6.2.108](../../../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| Imported register storage can exist without an instruction class. | Medium | Grant both coprocessors through NSACR and seed nonzero backing permissions. A nonzero guest read or a backing value changed by a guest write falsifies the projection. |
| Imported scalar FP16 supports half arithmetic and its control state with FP32 and FP64 absent. | Medium | Execute VMSR, VADD.F16 and VMRS through the mixed-width interpreter. Failed execution, a retained subnormal with FZ16 set or a lost invalid-operation flag falsifies the view. |

At baseline `33e5c9eb6`, the CPACR test read `0x00500000` from a D32
bank-only profile and the pure FP16 test encountered an undefined VMSR.
All 47,727 tests in `a32_fp_controls`, `a32_fp_pairs`, `arm`, `arm_vfp_a32`
and `isa_oracle` passed on macOS Arm64 with `--no-default-features` after
the correction. The passing log SHA-256 is
`2dda84da975028143dd3323e8b33406ef2f8c5ee1341e99a8a4832d78536f507`.
