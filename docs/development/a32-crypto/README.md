[← Documentation home](../../../README.md)

# AArch32 Advanced SIMD crypto

The software executor implements AESE, AESD, AESMC, AESIMC, the six SHA-1
instructions, the four SHA-256 instructions, and VMULL.P64 in ARM and Thumb.
The operations share the AArch64 arithmetic helpers and read source operands
before updating the destination Q register. The four-lane rounds and the
64-bit polynomial multiply use bounded work and O(1) auxiliary storage.

A standalone AArch32 profile selects the extension fields with
`Cp15State.id_isar[5]`. A mixed-width CPU takes its selection from the
saved `ID_ISAR5_EL1` entry, bounded by `ID_AA64ISAR0_EL1` and AArch32
support at EL0. Both views require D32 and integer Advanced SIMD. The field
values are carried by the existing CPU state. A saved zero or missing
selection leaves the instruction group unavailable.

| ID_ISAR5 field | Value | Instructions admitted |
| --- | --- | --- |
| AES [7:4] | 0 / 1 / 2 | None / AES rounds and column transforms / AES plus VMULL.P64 |
| SHA1 [11:8] | 0 / 1 | None / SHA1C, SHA1P, SHA1M, SHA1H, SHA1SU0, SHA1SU1 |
| SHA2 [15:12] | 0 / 1 | None / SHA256H, SHA256H2, SHA256SU0, SHA256SU1 |

The reserved field values read as zero. Capability and register allocation
checks precede permission traps. For the constrained-unpredictable Thumb
IT combinations, RAX selects Undefined when the condition passes and the
permitted no-effect behavior when it fails. Ordinary VMULL.P8 follows the
existing integer Advanced SIMD policy.
[Arm DDI0597 ID032025, pp. 708–715, 722–741, and 1142–1144](../../specifications/arm/aarch32-isa-2025-03.pdf)
[Arm DDI0487B.a, D7.2.55 and G6.2.85](../../specifications/arm/aarch32-fp-profile/armv8a-ddi0487ba.pdf)
[Arm CheckCryptoEnabled32 pseudocode](../../specifications/arm/pauth/shared_pseudocode-2025-12.xml#L3074)

| Assumption | Impact | Falsification probe |
| --- | --- | --- |
| The 128-bit operands use the AArch32 D-register pairs in increasing index order. | High | Compare all 32 D registers and FPSCR with QEMU. Include high registers, both source/destination aliases, and odd D sources for VMULL.P64. |
| A32 readback and instruction admission use the same capability profile. | High | Vary absent, selected, reserved, insufficient A64 AES level, and missing integer SIMD after state import. Read the AArch64 alias and issue the CP15 read from ARM and Thumb. Then verify the instruction retires, is Undefined, or traps as selected. |
| Crypto instructions use the Advanced SIMD access class. | High | Arm TASE without TCP10 in AArch32 Hyp and TFP in mixed-width EL2. Verify the syndrome and unchanged destination before retirement. |
| The selected Thumb IT behavior requires the existing predicate order. | Medium | Exercise both passing and failing conditions with TASE armed. Require Undefined or no effects respectively before any permission trap. |

The regression against `837d54b74` observed Undefined for AESE with the
AES field set. The QEMU 11.1.2 `max` model supplied 268 ARM and Thumb
observations, including malformed registers and reserved selectors. The `cortex-a15`
model independently exercised the same inputs with the extensions absent.
The oracle checks all D registers, whether the Undefined handler was entered,
and the unchanged FPSCR for each case. It retains the independently
computed destination words in the in-tree regression fixture.
Its SHA-256 is `fc51500bb73a9d99844755d14ca10cf2d5304e7d74fce44b3c69ad3b22681121`.

```sh
python3 docs/development/a32-crypto/qemu.py --scratch "$scratch" \
  --out "$scratch/crypto-qemu.tsv"
cmp "$scratch/crypto-qemu.tsv" tests/suites/backend/a32_fp_controls/crypto-qemu.tsv
```

On Apple Silicon, the AArch64 interpreter matched 512 native SHA schedule
operations across SHA1SU0, SHA1SU1, SHA256SU0 and SHA256SU1. The comparison
included the destination, source registers, FPSR, and PSTATE.

The five owning integration binaries passed 47,743 tests on macOS arm64
with Rust 1.100.0. Library Clippy passed with warnings denied.

```sh
cargo +stable test --locked --no-default-features \
  --features all-guests,all-personalities,smir-jit,debug \
  --test a32_fp_controls --test a32_fp_pairs --test arm --test arm_vfp_a32 \
  --test isa_oracle -- --test-threads=2
```

The ARM and Thumb SMIR lifters each reported Unsupported for all 15
instruction forms. The execution path added here is the software interpreter.
Native [A32 and Thumb regions](../../architecture/smir.md#aarch32-and-thumb-regions)
now also have host code for all 15 forms if the host has the necessary
instructions, and otherwise call the interpreter through a helper. Physical
AArch32 execution remains unverified.
