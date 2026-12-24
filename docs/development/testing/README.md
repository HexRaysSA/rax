[← Documentation home](../../../README.md)

# Development and testing

The test tree is organized by the property under test, not by the historical way a test was created.

```text
tests/
├── fixtures/          # buildable or executable guest inputs
├── generated/         # checked-in generated Rust/data; not Cargo targets
├── support/           # shared test support
└── suites/
    ├── api/            # public API contracts
    ├── backend/        # KVM/HVF/emulator integration
    ├── concurrency/    # parallel scheduling, memory ordering, observability
    ├── coverage/       # source/specification inventories
    ├── devices/        # DMA, queue, register and interrupt contracts
    ├── differential/   # rax versus an external reference
    ├── isa/            # direct instruction semantics
    ├── machine/        # boot and platform integration
    ├── smir/           # lift, lower, JIT, and round trip
    ├── user/           # Linux, Darwin and Windows programs, ABI tables, CLI, recordings
    ├── vm/             # checkpoint, restore, storage and timing configuration
    └── tooling/        # repository/build invariants
```

Cargo automatic integration-test discovery is disabled. Every runnable integration target is explicitly declared in the root `Cargo.toml`. Files under `tests/generated/` run only where a suite runner or a crate unit test includes them. They are not standalone targets.

## Standard commands

```sh
# Release-mode local suite.
make test-quick

# Broad release-mode suite with the x86-64 instruction aggregate, its inventory
# and QEMU targets, and ignored cases.
make test

# Ordinary Cargo selection.
cargo test --release

# One explicit target.
cargo test --release --test arm_diff

# One test name with output.
cargo test --release --test differential case_name -- --exact --nocapture
```

`make test` and `make test-quick` have different coverage. Read the Makefile before treating either as a universal validation command.

## Target domains

[`tests/README.md`](../../../tests/README.md) lists every registered target and
its source. This table describes the domains of the main targets.

| Cargo target | Source | Domain |
|---|---|---|
| `aarch64_smir_native` | `tests/suites/smir/lower/aarch64_native.rs` | SMIR native lowering |
| `aarch64_smir_programs` | `tests/suites/smir/jit/aarch64_programs.rs` | A64 AdvSIMD, widening/narrowing, saturation/QC, scalar integer, comparison-zero, and scalar flag programs: direct, SMIR O0/O1/O2, native, and raw hardware. `FMOV`, `FCSEL`, literal loads, and `ADD`/`SUB` of constants: also lowered code on x86-64 hosts |
| `aarch64_x86_jit` | `tests/suites/smir/jit/aarch64_x86_64.rs` | AArch64 guest native x86-64 host JIT |
| `arm` | `tests/suites/isa/arm/main.rs` | Arm ISA aggregate |
| `arm_diff` | `tests/suites/differential/arm/aarch64.rs` | AArch64 differential |
| `arm_diff32` | `tests/suites/differential/arm/aarch32.rs` | AArch32 differential |
| `arm_vfp_a32` | `tests/suites/isa/arm/aarch32/vfp.rs` | AArch32 VFP |
| `aarch64_mmu` | `tests/suites/isa/arm/mmu_contract.rs` | Stage-1 translation and CPU MMU configuration contracts |
| `asm_instructions` | `tests/suites/isa/x86_64/assembly.rs` | x86 assembly/encoding semantics |
| `ci_actions_pinned` | `tests/suites/tooling/ci_actions_pinned.rs` | CI supply-chain invariant |
| `diff_fuzz` | `tests/suites/differential/x86_64/fuzz.rs` | randomized x86/KVM/SMIR differential |
| `differential` | `tests/suites/differential/x86_64/kvm.rs` | x86 KVM differential. Checks model-specific CPUID, SYSRET SS and zero-count REP results separately. AMD guests run the interpreter only for Intel m16:64 far transfers and long-mode SYSENTER/SYSEXIT. |
| `ebpf_diff` | `tests/suites/differential/ebpf/main.rs` | eBPF (RFC 9669) and Solana SBPF (V0–V4) reference and `llvm-mc` differential |
| `ebpf_smir_lift` | `tests/suites/smir/lift/ebpf.rs` | eBPF and Solana SBPF lift/IR interpretation (`O0`, `O1` and `O2`) |
| `hexagon_bare_metal` | `tests/suites/machine/hexagon_baremetal/boot.rs` | Hexagon machine boot |
| `hexagon_cf_diff` | `tests/suites/differential/hexagon/control_flow.rs` | Hexagon control flow |
| `hexagon_diff` | `tests/suites/differential/hexagon/scalar.rs` | Hexagon scalar differential |
| `hexagon_float_diff` | `tests/suites/differential/hexagon/float.rs` | Hexagon floating point |
| `hexagon_hvx_diff` | `tests/suites/differential/hexagon/hvx.rs` | Hexagon HVX register operations |
| `hexagon_hvx_mem_diff` | `tests/suites/differential/hexagon/hvx_memory.rs` | Hexagon HVX memory |
| `hexagon_mem_diff` | `tests/suites/differential/hexagon/memory.rs` | Hexagon scalar memory |
| `hexagon_smir_lift` | `tests/suites/smir/lift/hexagon.rs` | Hexagon lift/IR interpretation |
| `isa_oracle` | `tests/suites/api/isa_oracle.rs` | public static oracle API |
| `kvm_minimal` | `tests/suites/backend/kvm/minimal.rs` | minimal KVM backend integration |
| `microkernel_multiarch` | `tests/suites/machine/microkernel/multiarch.rs` | multi-architecture end-to-end harness |
| `pgo_build_script` | `tests/suites/tooling/pgo/build.rs` | PGO script/build invariant |
| `pgo_script_safe` | `tests/suites/tooling/pgo/safety.rs` | PGO script safety |
| `realmode_boot` | `tests/suites/machine/pc/real_mode_boot.rs` | x86 real-mode/ISO machine |
| `riscv_boot` | `tests/suites/machine/riscv_virt/boot.rs` | RISC-V bare-metal machine |
| `riscv_diff` | `tests/suites/differential/riscv/scalar.rs` | RISC-V scalar differential |
| `riscv_smir_lift` | `tests/suites/smir/lift/riscv.rs` | RISC-V lift/IR interpretation |
| `riscv_smir_aarch64_jit` | `tests/suites/smir/jit/riscv_aarch64.rs` | RISC-V native AArch64 host |
| `riscv_smir_x86_jit` | `tests/suites/smir/jit/riscv_x86_64.rs` | RISC-V native x86-64 host |
| `riscv_vector` | `tests/suites/differential/riscv/vector.rs` | RVV differential |
| `smir_avx10_roundtrip` | `tests/suites/smir/roundtrip/avx10.rs` | x86/AVX10 lift round trip |
| `smir_components` | `tests/suites/smir/components/main.rs` | Lifted, optimized and lowered SMIR compared with direct CPU execution |
| `smir_jit_evex_masking` | `tests/suites/smir/jit/x86_64_evex_masking.rs` | EVEX mask lowering/JIT |
| `smir_jit_vcpu` | `tests/suites/smir/jit/x86_64.rs` | x86 vCPU native x86-64 JIT |
| `smir_jit_x86_aarch64` | `tests/suites/smir/jit/x86_64_aarch64.rs` | x86 vCPU native AArch64 JIT |
| `smir_jit_aarch32_aarch64` | `tests/suites/smir/jit/aarch32_aarch64.rs` | AArch32 guest native AArch64-host JIT |
| `smir_jit_aarch32_x86_64` | `tests/suites/smir/jit/aarch32_x86_64.rs` | AArch32 guest native x86-64-host JIT |
| `smir_jit_thumb_aarch64` | `tests/suites/smir/jit/thumb_aarch64.rs` | Thumb guest native AArch64-host JIT |
| `smir_jit_thumb_x86_64` | `tests/suites/smir/jit/thumb_x86_64.rs` | Thumb guest native x86-64-host JIT |
| `user_linux` | `tests/suites/user/linux/main.rs` | Linux ABI tables (including i386), syscall fixtures (also i386, ARM and Thumb-2 subsets), morok whole programs, CLI, host signals, recorded-oracle provenance |
| `user_selection` | `tests/suites/user/selection.rs` | `rax-user` refusal of programs whose personality the build leaves out |
| `x86_64_paging` | `tests/suites/isa/x86_64/paging_contract.rs` | Four-level paging permissions, status bits, reserved descriptors, and CPU fetch faults |
| `x86_64` | `tests/suites/isa/x86_64/main.rs` | x86 direct ISA aggregate |
| `x86_64_apx_map4_qemu_diff` | `tests/suites/differential/x86_64/qemu_apx.rs` | APX staged QEMU differential |
| `x86_64_avx512_inventory` | `tests/suites/coverage/x86_64/avx512_inventory.rs` | AVX-512 coverage inventory |
| `x86_64_avx512_kvm_diff` | `tests/suites/differential/x86_64/kvm_avx512.rs` | AVX-512 KVM differential |
| `x86_64_evex_qemu_diff` | `tests/suites/differential/x86_64/qemu_evex.rs` | generated EVEX QEMU differential |
| `x86_64_unimplemented_manifests` | `tests/suites/coverage/x86_64/unimplemented_manifests.rs` | generated unimplemented manifest consistency |
| `x86_64_unimplemented_qemu_diff` | `tests/suites/differential/x86_64/qemu_unimplemented.rs` | rejection of unimplemented forms, and QEMU comparison of implemented VEX opmask, AVX load/broadcast and FP16 COMI forms |
| `x86_64_unimplemented_source_inventory` | `tests/suites/coverage/x86_64/unimplemented_source_inventory.rs` | source/manifest coverage invariant |

This table is an interface: changing a target name breaks CI and developer commands even when the underlying source merely moves.

## Reachability rules

- `tests/generated/` files run only where a registered target or a crate unit test includes them. No target includes the Arm `a32`, `t16`, `t32` and `sysreg` trees.
- `tests/suites/isa/arm/main.rs` preserves the active Arm module graph. Moving a dormant file does not make it execute.
- `tests/suites/isa/arm/legacy_aarch32_dormant/` remains dormant until explicitly included.
- A test source under `tests/` that lacks a `[[test]]` entry and is not included by another target is unreachable.
- Feature-gated modules can compile out while the target itself still succeeds.
- `#[ignore]`, name filters, host `cfg`, and runtime prerequisite checks can all reduce an apparent run to zero relevant cases.

## Test selection by change

| Change | Minimum focused tests | Additional validation |
|---|---|---|
| x86 decoder/semantics | `x86_64`, relevant inventory, `differential` | AVX-512/EVEX/APX target if affected; boot smoke test |
| Arm semantics | `arm`, `arm_diff` or `arm_diff32` | generated-suite regeneration check; AArch64 boot if system state changed; if AArch32 or Thumb lowering changed, `smir_jit_aarch32_x86_64` and `smir_jit_thumb_x86_64` on an x86-64 host, `smir_jit_aarch32_aarch64` and `smir_jit_thumb_aarch64` on an AArch64 host |
| Hexagon scalar/packet | matching `hexagon_*_diff` | `hexagon_bare_metal`; `hexagon_smir_lift` if lift affected |
| Hexagon HVX | `hexagon_hvx_diff` and/or `hexagon_hvx_mem_diff` | packet/SMIR tests |
| RISC-V scalar | `riscv_diff` | `riscv_boot`, `riscv_smir_lift`, host JIT target if admitted |
| RVV | `riscv_vector` | lift and both host-JIT targets where supported |
| eBPF / Solana SBPF | `ebpf_smir_lift`, `ebpf_diff` | `isa_oracle`, unit tests of `rax-model-ebpf` and of `rax-isa-ebpf` with `smir`, `ebpf::` tests of `rax-backend-emulator` |
| SMIR optimizer | `rax-smir`, `smir_components`, affected lift test plus native target | O0/O2 differential corpus and fallback counters |
| native x86 lowerer | `smir_jit_vcpu`, relevant EVEX test | runtime `RAX_JIT_VERIFY=1`, benchmark and SMC cases |
| native AArch64 lowerer | `smir_components`, `aarch64_smir_native` or cross-host target | run on actual AArch64 host; fallback/flags cases |
| AArch64 guest regions | `aarch64_x86_jit` on x86-64; `cargo test -p rax-isa-arm --features smir-jit --lib` on either host | `aarch64_x86_jit` and `bench_jit` with `RAX_JIT_VERIFY=1`, which turns the inline TLB off and so cannot check that path; the crate's unit tests need the variable unset; the [encoding sweep](#aarch64-encoding-sweep) with more words and several seeds; `python3 tools/vm/execution/aarch64_linux_boot.py --require-native`, with `--vcpus 1` and `--vcpus 4` |
| machine/device | matching machine target | guest integration, interrupt, checkpoint round trip |
| Linux process emulation | `rax-user-linux`, `rax-user-cpu` and `user_linux` | matching-layout and compatibility conversions; interpreter/JIT modes; opt-in Docker oracle. `user_linux` also replays recorded i386, ARM and Thumb-2 fixtures; the library tests cover the other 32-bit cases |
| CLI/config | unit/API tests plus representative launch | precedence and error-message tests |
| C API | `cargo test -p rax-capi` plus C/C++ examples | static/dynamic build, panic boundary, symbol/ABI check |
| generated tooling | tooling/inventory target | regenerate in clean tree and assert no unexplained diff |

The table is a floor, not a substitute for impact analysis.

### AArch64 encoding sweep

Two tests in `crates/isa/arm/src/aarch64/jit/tests/regions/encodings.rs`
run random words of every A64 encoding in Arm's ASL
(`docs/architecture/arm/asl/`) as native code and in the interpreter. They
compare the registers, the flags, the FP status and the data memory. Words that
native code leaves to the interpreter must change nothing.

- `native_code_matches_the_interpreter_for_every_encoding` compiles regions,
  which the software vCPU and `rax-user` run.
- `the_instruction_sized_tier_matches_the_interpreter_for_every_encoding`
  compiles single instructions, which `step_system` runs.

A normal test run tries a few words of each encoding. After a change to the
decoder, the lifter or a lowerer, try more words with several seeds, on x86-64
and on AArch64:

```sh
RAX_A64_JIT_SWEEP_WORDS=60 RAX_A64_JIT_SWEEP_SEED=1 \
  cargo test --locked -p rax-isa-arm --features smir-jit --lib for_every_encoding
```

| Variable | Meaning | Default |
|---|---|---|
| `RAX_A64_JIT_SWEEP_WORDS` | Words tried per encoding, in decimal | 6 |
| `RAX_A64_JIT_SWEEP_SEED` | Seed of the words and the register values, in decimal | 0 |

A failure names the encoding, the first word that differs and the differing
state. The same seed and word count repeat it. The tests set no FPCR controls
but `FZ` and `FZ16`, because the interpreter does not follow the others exactly.

## Linux process coverage

The [user-mode validation inventory](user-mode.md) contains subsystem-specific
unit and recorded-oracle evidence; the [architecture overview](../../architecture/user-mode.md)
links the corresponding runtime descriptions.

```sh
cargo test --locked -p rax-user-linux --lib
cargo test --locked -p rax-user-cpu --features smir-jit --lib
cargo test --release --locked --no-default-features \
  --features all-guests,all-personalities,smir-jit --test user_linux
```

The integration target includes binary-hash, source-provenance, oracle-override,
CLI, host-signal, fixture, and whole-program tests. The recorded fixtures cover
three 64-bit ISAs and a subset of the cases built for i386, ARM and Thumb-2. The
whole-program corpus covers only the 64-bit ISAs. The `programs` runner enforces
noise filters and the exact known-divergence list. Read the corpus metadata before treating a green
target as equivalence for all outputs or as host-native JIT evidence.

`.github/workflows/ci.yml` includes `user_linux` in the portable core slice;
`full-suite.yml` includes it in the serial unit shard. Their inclusion of
ignored tests does not opt into live Docker execution: the ignored test
reports `NOT RUN` without `RAX_USER_DOCKER_ORACLE`.

## External prerequisites

Potential prerequisites include:

- `/dev/kvm` plus permissions;
- host CPU instruction features;
- `qemu-x86_64`, `qemu-aarch64`, `qemu-arm`, `qemu-hexagon`, or `qemu-riscv64`;
- cross-compilers and assemblers;
- LLVM tools for generated encodings;
- Intel SDE for the optional microkernel comparison;
- AArch64 hardware for native EL0/lowerer cases;
- macOS HVF entitlement for hardware-assisted launch.

A test should either fail with an actionable missing-prerequisite message or print an explicit skip reason. Silent success with zero cases should be treated as a test bug.

### Hexagon differential checks

On Linux, use the same strict mode as the scheduled Hexagon job. Put
`qemu-hexagon`, `llvm-mc`, `llvm-nm`, `llvm-objcopy`, `ld.lld` and `python3` on
`PATH`. The HVX floating-point and Monitor cases need two pinned QEMU builds,
which [`build_qcom.sh`](../../../tools/differential/isa/hexagon/build_qcom.sh)
downloads and compiles. Without them, strict mode fails and the ordinary mode
skips these cases. Scalar floating-point cases, the scalar spec corpus and V66
cases use the upstream build when `RAX_HEXAGON_UPSTREAM_QEMU` names it. The
strict switch is enabled by its presence.

```bash
oracles=$PWD/target/hexagon-oracles
tools/differential/isa/hexagon/build_qcom.sh "$oracles/qcom"
tools/differential/isa/hexagon/build_qcom.sh "$oracles/upstream" upstream
export RAX_HEXAGON_QCOM_QEMU="$oracles/qcom/build/qemu-hexagon"
export RAX_HEXAGON_QCOM_SYSTEM="$oracles/qcom/build/qemu-system-hexagon"
export RAX_HEXAGON_UPSTREAM_QEMU="$oracles/upstream/build/qemu-hexagon"
export RAX_HEXAGON_UPSTREAM_SYSTEM="$oracles/upstream/build/qemu-system-hexagon"
RAX_HEXAGON_REQUIRE_ORACLE=1 cargo test --locked --no-default-features \
  --features all-guests,all-personalities,x86_64-suite,smir-jit --test hexagon_diff --test hexagon_cf_diff \
  --test hexagon_float_diff --test hexagon_mem_diff --test hexagon_hvx_diff \
  --test hexagon_hvx_mem_diff --test hexagon_smir_lift -- \
  --include-ignored --nocapture
```

The runners select V68 for scalar, flow and HVX memory cases and V69 for HVX
register cases. Scalar memory cases that behave the same on every revision run
on QEMU V66 through V69, and HVX floating-point cases on V68 and V69. The SMIR
comparison uses the same revision as the direct one. Each guest rewrites
its instruction slot. The harness limits QEMU to one packet per translation
block and checks every reply, including the trap and validity fields.
For scatter/gather, bounded cases run against QEMU and a byte model based on
the V69 HVX manual. The mixed batch includes out-of-region offsets and checks
the model independently because QEMU 11.0.3 can fault outside the guest arena.
With `smir-jit`, the runners also execute the flow, memory and HVX packets as
native code at `O0`, `O1` and `O2` on x86-64 and AArch64 hosts. They compare
native HVX register results with the oracle replies. They compare native flow,
scalar memory and HVX memory results with the direct CPU, whose results they
compare with the oracle. `hexagon_cf_diff` compares Monitor and guest-mode code
with `qemu-system-hexagon`. The other targets cover user-mode instructions and
flat memory. The comparisons do not establish hardware VTCM behavior.

## Reading Cargo output

Always check:

```text
running N tests
N passed; M failed; K ignored; F filtered out
```

Then inspect test-specific skip messages. A registered target compiling successfully establishes only that the selected code built.

## Adding a test

1. Choose the domain by the property being verified.
2. Put reusable artifacts in `fixtures/`, generated material in `generated/`, and shared code in `support/`.
3. Add a `[[test]]` entry if the new source is a standalone integration target.
4. Preserve historical target names when moving an existing test.
5. Make prerequisites and skips visible.
6. Record seeds and exact instruction bytes on failure.
7. Compare only architecturally defined state or mask undefined bits.
8. Add the target to CI/Makefile only when its prerequisites and runtime cost are understood.
9. Update the target list in `tests/README.md`, this map and the root documentation index.

## Generated material

Generated Rust/data is checked in when reproducibility, reviewability, or build independence requires it. The generator, source corpus, command, tool version, and expected diff must be documented. See [Generated suites](../generated-suites.md).

## Evidence discipline

The repository engineering guide explicitly warns that a successful command is not proof that a host-specific or external-oracle path ran. Test reports should follow [Verification model](../verification.md), especially for README/status claims.
