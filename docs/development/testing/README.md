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
    ├── vm/             # checkpoint, restore, storage, timing and recordings of machines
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
| eBPF / Solana SBPF | `ebpf_smir_lift`, `ebpf_diff` | `isa_oracle`, unit tests of `rax-model-ebpf` and of `rax-isa-ebpf` with `smir-jit`, which include native code, `ebpf::` tests of `rax-backend-emulator` |
| SMIR optimizer | `rax-smir`, `smir_components`, affected lift test plus native target | O0/O2 differential corpus and fallback counters |
| native x86 lowerer | `smir_jit_vcpu`, relevant EVEX test | runtime `RAX_JIT_VERIFY=1`, benchmark and SMC cases |
| x86 regions on AArch64 hosts | `cargo test -p rax-isa-x86_64 --features smir-jit --lib -- aarch64::` and `-- census`, `smir_jit_x86_aarch64` | the same tests, `user_linux`, `asm_instructions` and `x86_64_paging` with `RAX_JIT_VERIFY=1`; more [random programs](#x86-programs-on-aarch64-hosts) with several seeds |
| native AArch64 lowerer | `smir_components`, `aarch64_smir_native` or cross-host target | run on actual AArch64 host; fallback/flags cases |
| AArch64 guest regions | `aarch64_x86_jit` on x86-64; `cargo test -p rax-isa-arm --features smir-jit --lib` on either host | `aarch64_x86_jit` and `bench_jit` with `RAX_JIT_VERIFY=1`, which turns the inline TLB off and so cannot check that path; the crate's tests with `for_every_encoding` in their name with the variable as well, but not those that count native instructions or look for cached translations; the [encoding sweep and generated programs](#aarch64-encoding-sweep) with more words and several seeds; `cargo test -p rax-backend-emulator --features smir-jit --lib -- coherency_tests` for caches of a cluster; `python3 tools/vm/execution/aarch64_linux_boot.py --require-native`, with `--vcpus 1` and `--vcpus 4` |
| A32 and Thumb regions | `cargo test -p rax-isa-arm --features smir-jit,vcpu --lib -- aarch32` and `cargo test -p rax-smir --features jit --lib -- region` on either host. They compare native code with the interpreter for generated programs with fixed seeds | `rax-user-cpu` with `smir-jit`; `cargo test -p rax-backend-emulator --features smir-jit --lib -- arm::boards` for interrupts, timers, and random kernels that change their page tables, address spaces and code; `cargo test -p rax-user-linux --features rax-user-cpu/smir-jit -- arm::` with `RAX_JIT_VERIFY=1` |
| machine/device | matching machine target | guest integration, interrupt, checkpoint round trip |
| Linux process emulation | `rax-user-linux`, `rax-user-cpu` and `user_linux` | matching-layout and compatibility conversions; interpreter/JIT modes; opt-in Docker oracle. `user_linux` also replays recorded i386, ARM and Thumb-2 fixtures; the library tests cover the other 32-bit cases |
| CLI/config | unit/API tests plus representative launch | precedence and error-message tests |
| C API | `cargo test -p rax-capi` plus C/C++ examples | static/dynamic build, panic boundary, symbol/ABI check |
| generated tooling | tooling/inventory target | regenerate in clean tree and assert no unexplained diff |

The table is a floor, not a substitute for impact analysis.

### AArch64 encoding sweep

The tests in `crates/isa/arm/src/aarch64/jit/tests/regions/` run generated
A64 code as native code and in the interpreter. They compare the registers, the
flags, the FP status and the data memory. Words that native code leaves to the
interpreter must change nothing. The words cover every A64 encoding in Arm's
ASL (`docs/architecture/arm/asl/`) and those that only opcodesDB
(`docs/architecture/arm/opcodesDB/`) has, mainly SVE2.

- `native_code_matches_the_interpreter_for_every_encoding` compiles regions,
  which the software vCPU and `rax-user` run.
- `the_instruction_sized_tier_matches_the_interpreter_for_every_encoding`
  compiles single instructions, which `step_system` runs.
- Both sweeps repeat the words on CPUs with and without the optional extensions
  and with `SCTLR_ELx.A`, and with a misaligned SP.
- `ordinary_vector_operands_have_the_results_of_the_interpreter` repeats the
  native vector instructions with operands that need no special case.
- `generated_programs_match_the_interpreter` runs loops of random native
  instructions with direct and indirect branches, changes of SP, accesses of
  FPCR, FPSR and NZCV, memory accesses that fault, and short budgets.
- `programs_that_patch_themselves_match_the_interpreter` adds a store to the code
  of the loop and the cache maintenance after it.
- `programs_with_neighbouring_accesses_match_the_interpreter` adds accesses that
  lie close to each other, so that they share an address translation.
- `conditions.rs` repeats the random loops with code that names every
  general-purpose register, with tagged data and branch addresses, and with
  `SCTLR_ELx.A`.
- `programs_with_allocation_tags_match_the_interpreter` and
  `programs_that_compare_allocation_tags_match_the_interpreter` in `conditions.rs`
  repeat them with instructions for tags in a memory that stores tags, and that
  faults if the tag of an address differs. `page_ends.rs` repeats all accesses at the
  end of a page of such memories.
- `kernel_programs_match_the_interpreter` runs loops at EL1 that change page
  table entries, `TTBR0_EL1`, `TCR_EL1.TBI0`, `SCTLR_EL1.A`, `PSTATE.PAN`, `SPSel`
  and `DAIF`, and loops at EL0 whose handler makes such changes. `SVC`, faults and
  the generic timer interrupt them, and both sides must count the same time.
- `native_code_sees_every_change_of_the_tables` in `address_spaces.rs` changes
  pages, the process and the ASID in a random order, with the smallest `TLBI` that
  the architecture permits, and checks which page each access reaches.
- `integer_programs_match_the_interpreter` runs such loops of integer
  instructions whose operands come from chains that the SMIR optimizer combines.
- `programs_with_helped_instructions_match_the_interpreter` mixes in
  instructions that call the interpreter from native code.
- `every_implemented_instruction_runs_inside_a_region` counts how native code
  executes the encodings while FPCR has its reset value. With `--nocapture` it
  prints a `[census]` line. An encoding counts as `helper` if native code always
  calls a function of the CPU that needs no decoder, also if an x86-64 host only
  lacks the extension for it. It counts as `callout` if the interpreter decodes
  and executes it. The test fails if a region cannot contain an instruction, if
  it ends at one that is not on the list, or if there is a callout on a host with
  all extensions. `every_instruction_for_wide_vectors_has_native_code` does the
  same for the SVE instructions that have a form for vectors of 256 bits, and
  `every_instruction_of_streaming_mode_runs_inside_a_region` for the instructions
  of SVE, SME and Advanced SIMD that are legal while `PSTATE.SM` is set. Three
  other tests in `census.rs` print the lines for tag accesses, for the barriers
  and hints of a cluster, and for FPCR.{NEP, AH, FIZ}. A fourth one prints the
  last line for an AArch64 host without `FEAT_AFP` as well, with
  `aarch64-without-afp` as the host, and a fifth one the line of the atomic
  instructions for the host `aarch64-without-lse`.
- `no_instruction_needs_the_optimizer` and
  `unoptimized_native_code_matches_the_interpreter_for_every_encoding` in
  `census.rs` and `encodings.rs` compile regions without the SMIR optimizer. The
  first one fails if a lowerer accepts an instruction only after optimization.

Two ignored tests in `listing.rs` print the native code of a program and run a loop
for a measurement. The comment at the start of the file describes their variables.

`exceptions.rs` compares bursts that contain exceptions with the interpreter, and
`levels.rs` those in which native code executes `SVC` and `ERET` itself. They count
how many it executes, and list what makes the runtime execute one. `calls.rs` does the
same for the calls, breakpoints and returns between all exception levels that the
runtime executes for a region, and for the calls that the embedder answers. A test that
needs an instruction at which native code always ends uses `UDF`. `level_programs.rs`
generates programs with handlers at EL1, EL2 and EL3 that change the state to which they
return and the registers that route exceptions.

`tags.rs` checks the faults of accesses with allocation tags in the interpreter, through
the callbacks of native code and through its inline lookup. `shared_tags.rs` runs two
CPUs that share such a memory, one of which stores tags while the other one compares
them.

`streaming.rs` checks which instructions trap in streaming mode, and runs regions of
both modes and of two exception levels that branch to each other.

`host_instructions.rs` compares the interpreter with the CPU of the host, which can find
an error that native code and the interpreter share. It executes the vector instructions
that access no memory with random operands and `FPCR`, those of SVE in streaming mode.
This needs an Apple M4 or newer, and the test does nothing on other hosts. Vectors are
longer there than in `rax`, so it leaves out the instructions whose results depend on the
length. `RAX_A64_JIT_SWEEP_WORDS` (12 by default) and `RAX_A64_JIT_SWEEP_SEED` work as in
the sweeps below.

`functions.rs` compares conversions, estimates, BF16 arithmetic and the other instructions
that a host computes in several steps. Its operands are close to the limits at which the
result rounds the other way or at which native code gives the operands to the runtime.
Each instruction also has to run at least once without the runtime. `exclusives.rs` does
the same for exclusive accesses and stores of other threads between them. It also runs
the atomic instructions of two threads with the code for an AArch64 host without
`FEAT_LSE`, which `a_host_without_atomic_instructions_matches_the_interpreter` in
`encodings.rs` compares with the interpreter. `open_granules.rs` exists for x86-64 hosts and
has the sequences that access memory between a load-exclusive and its store-exclusive. A
second CPU stores at chosen points between them. With `RAX_A64_EXCLUSIVE_ROUNDS=2000000`,
`--release` and `--nocapture`, `nanoseconds_for_a_sequence` prints what a sequence costs.
`an_element_of_a_list_has_one_owner` in `coherency_tests.rs` and in `aarch64_threads.rs` of
`crates/user/cpu/src/tests/` has several CPUs and threads that take elements from one list.

`aarch64_pairs.rs` in `crates/user/cpu/src/tests/` has a thread that stores two equal
registers and another one that loads them. It checks for the interpreter and for native
code that no load sees registers of different stores.

`digests.rs` computes published digests with the instructions for SHA-1 and SHA-256.
On an x86-64 host, their native code has to call no function.
`RAX_JIT_HOST_BASELINE=1` selects the code for a host without the SHA extensions.

`links.rs` in the same directory tests regions that branch to each other, and
`cached_translations.rs` the inline TLB. `causes.rs` counts what leaves native code for
the interpreter, by cause, and fails if an access does so that only needed its page.
`device_pages.rs` checks the translations of device pages that the CPU keeps for the
interpreter. The threaded tests in
`crates/backend/emulator/src/arm/aarch64/cluster/coherency_tests.rs` check that
CPUs of a cluster see new mappings, new code and each other's exclusive accesses.

The tests in `regions/compat/` run 32-bit programs at EL0 below a kernel in AArch64
state. Those of `programs.rs` are random, contain A32 and T32 code, and take exceptions,
timer interrupts, new mappings and new code. `borders.rs` has the changes between both
states that a random program seldom reaches. `compat_tests.rs` beside `coherency_tests.rs`
runs such programs on two CPUs. With `RAX_A64_COMPAT_INSTRUCTIONS=20000000`,
`measurements.rs` prints the host time for an instruction of four loops, for which it
needs `--release` and `--nocapture`.

A normal test run tries a few words of each encoding. After a change to the
decoder, the lifter or a lowerer, try more words with several seeds, on x86-64
and on AArch64:

```sh
RAX_A64_JIT_SWEEP_WORDS=60 RAX_A64_JIT_SWEEP_SEED=1 \
  cargo test --locked -p rax-isa-arm --features smir-jit --lib for_every_encoding
RAX_A64_JIT_PROGRAMS=20000 RAX_A64_JIT_SWEEP_SEED=100000 \
  cargo test --locked -p rax-isa-arm --features smir-jit --lib match_the_interpreter
```

| Variable | Meaning | Default |
|---|---|---|
| `RAX_A64_JIT_SWEEP_WORDS` | Words tried per encoding, in decimal | 10 |
| `RAX_A64_JIT_SWEEP_NAMES` | Parts of names, separated by commas, one of which the encodings to try have: `.,_z_,_p_` for SVE | All encodings |
| `RAX_A64_JIT_VECTOR_WORDS` | Words tried per native vector encoding with ordinary operands. SVE encodings get a quarter of them. | 48 |
| `RAX_A64_JIT_PROGRAMS` | Generated programs of each program test | 1500, 300 with helped instructions, 3000 integer, 400 kernel, 400 with handlers at each exception level and 240 in AArch32 state |
| `RAX_A64_JIT_SWEEP_SEED` | Seed of the words and the register values, or of the first program, in decimal | 0 |
| `RAX_A64_CENSUS` | If it is set, the census lists the encodings that are not native | |
| `RAX_A64_JIT_VECTOR_LIST` | If it is set, the test with ordinary operands prints with `--nocapture` how often each encoding needed the interpreter | |

Native code depends on the extensions of the host. Repeat the tests of a guest with
[`RAX_JIT_HOST_BASELINE`](../../reference/environment-variables.md#rax_jit_host_baseline)
set to `nehalem` and to `1` on x86-64, and to `apple-m1` and to `1` on AArch64, where every
assembler then panics if it emits an instruction of a hidden extension. With `1` on
x86-64, tests that expect native A32 or T32 code fail, because that code needs SSE4.2:
most of `aarch32::jit` and those of `regions/compat/` that count native instructions.
The macOS runners of the CI have an M1. A test for one extension calls `without` of
`rax_core::extensions::aarch64` or `x86_64`. A test that compares A64 words of newer
hosts with those of another assembler calls `with_all`. The two modules
`older_hosts::tests` in `rax-smir` compare each replacement for a newer A64, a VEX, an
AES-NI or a PCLMULQDQ instruction with the instruction of the host. A number in
`RAX_REPLACEMENT_SEED` chooses other operands for them.
`jit::tests::baseline` of `rax-isa-arm` and `rax-isa-riscv` runs a part of the tests
with the variable. No test executes the code for processors with the SHA
extension if an x86-64 host lacks it. `emitted_x86_64` in `smir_components` then
checks the emitted instructions with the x86-64 interpreter.

A failure names the encoding, the first word that differs and the differing
state, or the instructions that a failing program needs. The same seed and count
repeat it. The tests set the FPCR controls `FZ`, `FZ16`, `RMode`, `DN` and
`AHP`. They also set the `FEAT_AFP` controls `AH`, `FIZ` and `NEP`, which a guest
cannot do on a CPU without that feature. An AArch64 host that has the feature,
such as a Mac with an M4, executes most instructions itself, so the sweeps
compare the interpreter with its CPU there. The tests in `alternate_floats.rs`
compare operands next to the limits at which these controls matter. On such a
host, they and one of the sweeps also run the native code for a host without the
feature.
`a_host_without_alternate_handling_matches_the_interpreter_for_every_encoding`
runs the code for the other AArch64 hosts, and
`a_cpu_without_feat_afp_ignores_its_controls` checks that `MSR FPCR` leaves the
three bits clear.

`integer_chains_match_direct_execution` of `rax-isa-riscv` is the counterpart
for RV64 and RV32, and `near_accesses_match_direct_execution` the one for
accesses that share an address translation. The programs of
`jit::tests::programs::mixtures` pass FP, vector and atomic results between
instructions through a few registers. For all tests in `jit::tests::programs`,
`RAX_RISCV_JIT_PROGRAMS` replaces the number of programs per configuration (40
and 10 for the two tests above, 6 for the mixtures) and `RAX_RISCV_JIT_SEED` the
seed, both in decimal. The seed also chooses the encodings and the states of
`jit::tests::differential`, which runs every instruction, the states of
`jit::tests::inline` and the programs of `calls`, `csrs` and `reservations`.

Three more tests compare random RISC-V programs after every budget and use the
same variables, with 120, 60 and 60 programs by default:

- `programs_that_change_the_system_match_direct_execution` of `rax-isa-riscv`
  changes page tables, address spaces, privileges, interrupts, trap delegation,
  the rounding mode, the exception flags and code;
- `random_machines_match_direct_execution` of `rax-backend-emulator` uses the
  timer, software interrupts and the UART of the machine, runs the harts in
  batches with stop addresses too, and sometimes continues from a checkpoint;
- `random_processes_match_direct_execution` of `rax-user-cpu` changes mappings,
  permissions and code between the runs of one or two threads.

The target `native_lowering` of `rax-isa-riscv` compares single instructions and
short sequences. `RAX_RISCV_NATIVE_CASES` multiplies the number of its cases, and
`RAX_RISCV_NATIVE_SEED` chooses other random operands for all of its tests.

`jit::tests::special_numbers` of `rax-isa-riscv` compares results at the ends of
the number ranges in each rounding mode and fails if native code calls the
runtime for one. `jit::tests::baseline` runs it and the tests of the scalar
instructions in another process with `RAX_JIT_HOST_BASELINE=1`, which selects
the code for x86-64 hosts with SSE2 only and for AArch64 hosts of Armv8.0. On the
latter, and with `sse4.2` and `nehalem` on x86-64, it also runs the tests of vector and
atomic instructions.

All tests of `rax-isa-riscv` also run with `RAX_JIT_VERIFY=1`. Every region then
runs alone and calls the runtime for its memory accesses, so the tests skip the
checks of how often native code starts or calls the runtime. They keep all
others.

For A32 and Thumb, `RAX_A32_JIT_SEED` chooses other random numbers for the tests
in `aarch32::jit::tests` of `rax-isa-arm` and for those of Cortex-M, except the
census of each. `random_transfers_at_page_ends_match_the_interpreter` in
`aarch32::adapter::tests` uses it too, and `RAX_A32_JIT_PROGRAMS` replaces its
number of programs (250). They load and store registers at the ends of pages with
different permissions, on one CPU or on two with the same memory, and go on after
each fault.

The tests named `random_kernels_match_the_interpreter` of `rax-backend-emulator`
use both variables, too. They run 40 programs on the ARM926 board and 24 each on
the S3C64xx and the S5L8900. The programs change mappings, domains, address spaces
and code, access devices and addresses behind which there is nothing, and run
undefined instructions. A timer interrupts them on all boards but the ARM926.

### X86 programs on AArch64 hosts

The tests in `crates/isa/x86_64/src/cpu/jit/tests/aarch64/` run the same guest
code in two CPUs, one with native regions and one with the interpreter. They
compare all registers, the complete memory and the number of retired
instructions.

- `programs.rs` generates programs of random instructions with branches, strings
  and faults in 64-bit, 32-bit and 16-bit mode. The scalar programs also compare
  the flags that the architecture leaves undefined.
- `memory.rs` and `control.rs` cover translations and faults, region ends and
  links between regions.
- `ordering.rs` runs two CPUs at the same time. Plain, locked, string, x87 and
  vector instructions pass messages in program order, and stay on their side of a
  fence. The interpreter runs the same programs.
- `stress.rs` runs random loops with calls in slices, with segment bases,
  alignment checks and stores to the running code.
- `source_changes.rs` changes compiled code from outside of the CPU: stores that
  nobody reports, a debugger, and another CPU that stores beside a compilation or
  while the code runs. The guest has to execute the new code behind CPUID, IRETQ
  or another serializing instruction, also as a program whose kernel returns with
  IRETQ. It also runs on x86-64 hosts.
- `returns.rs` runs recursions that are deeper than the return table, returns to
  changed addresses and returns to code that is gone. It also calls between code
  with and without vector instructions.
- `decoded.rs` runs the instructions whose functions native code calls with decoded
  operands, and their faults. It fails if one of them needs the interpreter.
  `system_registers.rs` compares the stores of system registers, the other system
  instructions with host code, and loads of segments. `../../../operation/tests.rs`
  runs each encoding of the one-byte and two-byte maps with operands that are
  already decoded and as the interpreter does. It also runs on x86-64 hosts.
- `long_strings.rs` runs `REP MOVS` and `REP STOS` of every length across pages, over
  their own source and up to a page that faults. `missed_operands.rs` runs
  read-modify-write instructions whose page misses the inline TLB, and `time_stamps.rs`
  runs `RDTSC` and `RDTSCP` with each kind of guest clock. All three count what native
  code calls.
- `../components_in_use.rs` checks the state components that `XGETBV` with ECX = 1
  reports, wherever native code has the registers. It also runs on x86-64 hosts.
- `../batches.rs` compares batches of instructions with single steps, and
  `../replaced_functions.rs` replaces functions on one CPU while another one
  compiles and calls them. Both also run on x86-64 hosts.
- `operand_lengths.rs` moves the memory operand of the encodings across the end of
  memory. Native code and the interpreter have to access the same bytes.
- `../census/undefined.rs` checks that native code never executes an encoding that
  raises `#UD`. It also runs on x86-64 hosts.
- `supervisor_programs.rs` runs random programs that change control registers,
  MSRs, segments, MXCSR and the extended state, and that enter and leave CPL 3.
  Every exception continues at the next part of the program, and the run loop
  decides what runs natively. `../random_kernel/` runs random user programs under
  a kernel that changes their pages. It also runs on
  [x86-64 hosts](#x86-instructions-on-x86-64-hosts).
- `vectors.rs` runs single vector, floating-point, MMX and x87 instructions with
  arbitrary registers, control words and enable bits, and also as native code for
  a host without `FEAT_AFP`.
- `vector_programs.rs`, `vector_loops.rs` and `vector_zero.rs` run programs and
  loops of these instructions. The loops contain faults in later iterations,
  stores to their own code, and changes of CR0, CR4, XCR0, MXCSR and the x87
  control word.
- `census.rs` counts how native code executes the encodings, together with the
  tests in `crates/isa/x86_64/src/cpu/jit/tests/census/`. With `--nocapture` it
  prints `[census]` lines. A `helper` is a function that native code calls for the
  instruction, with its operands. A separate line counts the instructions whose
  handler in the interpreter has to decode them. The tests fail if there is one,
  or if a region cannot contain an instruction.

After a change to the lifter, the lowerer or the interpreter, run more programs
with several seeds, all undefined encodings and all vector encodings:

```sh
RAX_PROGRAM_COUNT=3000 RAX_PROGRAM_SEED=1 \
  cargo test --locked -p rax-isa-x86_64 --features smir-jit --lib aarch64::programs
RAX_UNDEFINED_STRIDE=1 \
  cargo test --locked -p rax-isa-x86_64 --features smir-jit --lib census::undefined
RAX_VECTOR_STRIDE=1 RAX_VECTOR_PROGRAMS=3000 RAX_VECTOR_SEED=1 \
  cargo test --locked -p rax-isa-x86_64 --features smir-jit --lib aarch64::vector
RAX_STRESS_COUNT=2000 RAX_STRESS_SEED=1 \
  cargo test --locked -p rax-isa-x86_64 --features smir-jit --lib aarch64::stress
RAX_SUPERVISOR_COUNT=2000 RAX_SUPERVISOR_SEED=1 \
  cargo test --locked -p rax-isa-x86_64 --features smir-jit --lib aarch64::supervisor
RAX_OPERAND_STRIDE=1 \
  cargo test --locked -p rax-isa-x86_64 --features smir-jit --lib aarch64::operand_lengths
```

| Variable | Meaning | Default |
|---|---|---|
| `RAX_PROGRAM_COUNT` | Generated programs of each program test | 1000 scalar and 500 mixed |
| `RAX_PROGRAM_SEED` | Seed of the programs, in decimal | 1592598566 |
| `RAX_STRESS_COUNT` | Programs of each test in `stress.rs` | 150 |
| `RAX_STRESS_SEED` | Seed of these programs, in decimal | 2908626982 |
| `RAX_SUPERVISOR_COUNT` | Programs of `supervisor_programs.rs` | 60 |
| `RAX_SUPERVISOR_SEED` | Seed of these programs, in decimal | 1526603814 |
| `RAX_SUPERVISOR_FIRST` | Number of the first program, to repeat one of them | 0 |
| `RAX_REPLACED_FUNCTIONS` | Functions that `replaced_functions.rs` replaces, rounded up to a multiple of 448 | 448 |
| `RAX_OPERAND_STRIDE` | Distance between the encodings that `operand_lengths.rs` runs | 61 |
| `RAX_UNDEFINED_STRIDE` | Distance between the encodings that `undefined.rs` checks | 13 |
| `RAX_VECTOR_STRIDE` | Distance between the encodings that `vectors.rs` runs | 23 |
| `RAX_VECTOR_PROGRAMS` | Programs of each test in `vector_programs.rs` and `vector_loops.rs` | 400 programs and 300 loops |
| `RAX_VECTOR_SEED` | Seed of the vector tests, in decimal | 130177832349554 |
| `RAX_VECTOR_MAP` | The only opcode map of the vector tests, for example `evex` | All |

A failure prints the program, its initial state and the shortest program that
still differs.

### X86 vector instructions in the interpreter

The tests in `crates/isa/x86_64/src/execute/simd/` run on both hosts and need no
native code:

- `lifted/reference/mod.rs` compares `VGETEXP`, `VGETMANT`, `VRANGE`, `VFIXUPIMM`,
  `VSCALEF`, `VRNDSCALE`, `VREDUCE` and the FP16 complex products with models that
  follow the pseudocode of the Intel SDM. It covers every rounding, DAZ and FTZ
  mode, static rounding and the exception flags. It also checks that forms that
  suppress all exceptions ignore the masks of MXCSR. `lifted/reference/bfloat.rs`
  does the same for `VDPBF16PS`, `VCVTNEPS2BF16` and `VCVTNE2PS2BF16`, and
  `lifted/reference/conversions.rs` for all EVEX conversions between FP16, single
  precision, double precision and integers.
- `mask_class_tests.rs` finds the bytes that every masked EVEX memory encoding
  accesses, and compares them with the exception class, the tuple type and the
  factor of the compressed displacement. With paging it checks the address and
  the error code of the page fault.
- `lifted/tests.rs` checks which elements of a masked memory operand an
  instruction accesses, that a store marks only written pages as dirty, that
  elements without a mask bit raise no exception, and that an unmasked exception
  leaves the registers unchanged.
- `ordinary/tests.rs` compares host arithmetic with the exact evaluation for all
  its instructions and random operands. The tests of the model in
  `crates/isa/x86_64/model/src/simd/ordinary/` check the conditions that it needs,
  and that rounding FP16 results through binary32 gives the correct element.
- `fault_tests.rs` moves the memory operand of every vector encoding across the
  end of the mapped memory and checks that a fault changes neither a register nor
  the memory. It leaves out instructions that may complete in part.

`measure_vector_throughput` prints the time per instruction for host arithmetic, for
SMIR operations and for the direct handlers, of single instructions and of two loops.
Run it alone, with optimized code:

```sh
CARGO_PROFILE_DEV_OPT_LEVEL=3 CARGO_PROFILE_TEST_OPT_LEVEL=3 \
  cargo test --locked -p rax-isa-x86_64 --lib -- --ignored --nocapture measure_vector_throughput
```

### X86 instructions on x86-64 hosts

The tests in `crates/isa/x86_64/src/cpu/jit/tests/census/` compile each encoding
of the interpreter's opcode maps in a region of its own:

- `mode64`, `mode32` and `mode16_instruction_classes` count the encodings with
  host code, a helper, an interpreter call and an exit. An instruction that the
  runtime executes behind the region is a helper as well. `limits.rs` permits no
  interpreter call, no exit except for `HLT`, no region that cannot follow another
  one, and no helper that is a handler of the interpreter. The list of the class
  `helper` marks them.
- `mode64`, `mode32` and `mode16_instruction_classes_without_avx`,
  `mode64_vex_instruction_classes_without_avx2` and
  `mode64_instruction_classes_with_avx512` examine the code for processors with
  SSE4.2 only, with AVX but without AVX2, and with AVX-512. They have the same
  limits and do not execute the code.
- `differential.rs` executes every encoding natively and in the interpreter from
  several operand states and compares the registers, the flags that the
  architecture defines and the memory. It also reports native code that stops in
  front of an instruction which completes with valid pointers and a half full x87
  stack, because the classes above cannot show a guard that always fails.
  Vector instructions that the interpreter runs with
  [lifted operations](../../architecture/x86_64/README.md#floating-point-and-vector-execution)
  are compared a second time with their direct handlers, which share no code
  with SMIR. The second comparison leaves out the exception flags of MXCSR, the
  EVEX forms with a rounding mode of their own and the AVX10.2 dot products and
  `VMINMAX`, which the handlers do not execute exactly.
- `alignment.rs` compares the legacy SSE instructions that raise `#GP(0)` for a
  misaligned 16-byte operand with the exception classes of the Intel SDM, in the
  interpreter and in the SMIR of the lifter.
- `undefined.rs`, which the section above describes, also runs on x86-64 hosts.
- `wrapping.rs` places the memory operands across the end of the linear address
  space, and `natural_alignment.rs` at misaligned addresses with alignment checks.
  Their guest RAM ends in front of a host page without access. Code that reads
  behind an operand at the end of guest RAM therefore stops the test program with
  `SIGBUS` or `SIGSEGV`. Both run on both hosts.
- `decode_cache.rs` executes every encoding twice in the interpreter, the second
  time from the decode cache, and compares the results. It runs on both hosts.

| Variable | Meaning | Default |
|---|---|---|
| `RAX_CENSUS_MAPS` | Opcode maps, for example `legacy,vex`. `lock` has the memory forms of the one-byte and two-byte maps behind a `LOCK` prefix | All |
| `RAX_CENSUS_BYTES` | First bytes of the encodings, for example `660f58,98` | All |
| `RAX_CENSUS_PREFIX` | Bytes in front of every encoding | None |
| `RAX_CENSUS_LIST` | Classes whose opcodes and reasons are printed, for example `callout,exit`. `missing` prints the encodings that stop the interpreter with an error, and `unchained` those whose region cannot follow another one | None |
| `RAX_CENSUS_OPS` | If set, the list also names the SMIR operations of an instruction | Unset |

Two more tests in `crates/isa/x86_64/src/cpu/jit/tests/` keep state in registers
of the host while an instruction runs, and compare with the interpreter:

- `random_operands.rs` places an instruction behind instructions that load
  vector, MMX and x87 registers or change the base register of the operand. It
  draws the contents of the registers, special floating-point values, the
  rounding mode, the exception masks and the segment bases, and checks the
  results of lifted operations with the direct handlers as well. Its
  `random_prefixes` tests put prefixes that the census does not contain in front
  of the instruction: segment overrides, an address size, repeated prefixes and
  REX prefixes without effect. In 16-bit and 32-bit code it also compares the
  memory that 16-bit addresses reach.
- `random_programs.rs` runs loops of random instructions with calls, faults and
  small instruction budgets in all three code sizes and in compatibility mode.
  The programs also use SMAP and alignment checks, change the system flags and
  exchange the bases of GS.

In 64-bit mode, both also execute the code for a processor with fewer
instructions: SSE4.2 only on x86-64 hosts (`without_avx`), and Armv8.0 on
AArch64 hosts (`on_armv8`).

`conversions.rs` converts floating-point numbers next to the limits of 32-bit and
64-bit integers in every rounding mode, and compares the interpreter and the code
for both processors with results from exact integer arithmetic.

`refused_accesses.rs` runs every encoding whose memory operand native code has to
leave to the interpreter: a store to the code behind it, also across a page or
through another mapping of the page, and an access to memory that an embedder
watches. It checks that the CPU continues with the new code and that the run ends
behind a watched access, in all three code sizes and in virtual-8086 mode.

`page_crossings.rs` loads and stores XMM and YMM registers that start in one page and
end in the next one, with every number of bytes in each. It also runs scalar, stack and
string instructions whose operands end with the address space or continue at address 0.

`split_blocks.rs` compares the EVEX instructions that a host without AVX-512
executes as several AVX2 instructions, with random masks, registers and values at
the boundaries of each format. It also compares the code for SHA and GFNI
instructions. Each test runs a second time with the code for a host that has only
SSE4.2. `sse_sequences.rs` has further tests of this code and an ignored
measurement, `fused_and_half.rs` compares FMA3 and F16C instructions and their
exceptions on both hosts, and `random_operands.rs` and `random_programs.rs` have tests whose
names end in `_without_avx`. To run another test with this code, set
[`RAX_JIT_HOST_BASELINE=sse4.2`](../../reference/environment-variables.md#rax_jit_host_baseline).

`quadratic_estimates.rs` compares `VEXP2`, `VRCP28` and `VRSQRT28` in every
segment of their tables and with every exponent. With `RAX_ALL_ESTIMATES=1`, the
ignored test `all_operands_match_the_interpreter` compares all 2^32
single-precision operands of each function, and all arguments that the
double-precision functions distinguish. It takes about 15 minutes. With
`RAX_ESTIMATE_PASSES=<count>`, `time_of_a_pass` prints the time of a loop with
each instruction.

Two tests compare the page tables as well:

- `page_rights.rs` runs every encoding with operands on pages that are clean,
  read-only or absent, and with operands that cross into such a page. The native
  code and the interpreter must raise the same fault and mark the same pages as
  accessed and dirty. A masked access may mark a page of which it selects no
  element as accessed. The operands of `VMASKMOV` and `VPMASKMOV` stores that
  cross a page are not compared, because a fault may leave such a store partly
  complete.
- `random_kernel/` runs random user programs under a small kernel with its own
  IDT, TSS and two address spaces. The kernel takes pages away, changes their
  rights and stores to the code of the program, and repairs the pages in its
  fault handler. The run loop executes each program once as a whole, while
  another thread raises requests, and once in slices that end at random
  instructions, at a stop address or at an interrupt window, where the complete
  state must agree.

`chain.rs` counts how often native code returns to the run loop while calls,
system calls and changes of the address space lead from one region to the next.
It compares the state of the CPU behind every number of instructions.
`far_transfers.rs` does the same for programs in 16-bit and 32-bit code that change
their code segment, and `mode_changes.rs` for software interrupts, `SYSCALL`,
`SYSENTER`, `IRET` and far transfers between code of different sizes and privilege
levels. In `level_changes.rs`, a 64-bit kernel changes flags, segments, descriptors,
system registers or code in front of a `SYSRET` or `IRET`, once or in every pass.
Random vector, opmask, MMX, x87 and APX code of the program and the kernel has to
find the registers that the other one has left.
`chained_instructions.rs` puts each instruction with registers of its own (MMX, x87,
vector and opmask registers), a gather or scatter, and each one that changes a
control register, the features or the translations between two regions, in 64-bit and
32-bit code. One chain has to execute the whole program, and it is also ended at every
instruction. `fault_delivery.rs` raises each kind of exception in every pass of a loop.
The run loop must not execute an instruction for it on either host.
`fault_slices.rs` runs such loops in slices of 1 to 333 steps, also in 32-bit code
with a kernel and paging, in virtual-8086 mode and in real mode. A step is an
instruction or an exception, and the interpreter has to reach the same state with as
many of them.
`address_spaces.rs` changes a page table entry of the current or the other address
space in front of a load of CR3, and compares the pages that the code behind it
reaches with a model. The tests in `crates/isa/x86_64/src/memory/address_spaces.rs`
change every bit of every level and compare random changes with a fresh page walk.
`state_transfers.rs` runs loops of `XSAVES` and `XRSTORS` with different registers in
use. Its ignored test `measure_state_transfers` prints the time of each.
`repeated_strings.rs` runs `REP MOVS` and `REP STOS` with every address size, segment
base and direction, over their own source, through pages that fault and through the
wrap of the index, and counts the blocks of long strings. Its ignored test
`measure_repeated_strings` prints the times. `repeated_comparisons.rs` runs `REP LODS`,
`REP CMPS` and `REP SCAS` that end at each element of a block, in front of a page that
faults and in front of memory that the host cannot read, with one CPU and with several.
It measures that long strings are faster than their elements, and that comparisons are
not if the order of their reads counts. `measure_repeated_comparisons` prints the
times. `string_operands.rs` checks on x86-64 hosts which strings need no helper. The
tests in `crates/isa/x86_64/src/execute/string/blocks.rs` and
`crates/isa/x86_64/src/memory/elements.rs` compare the blocks with a model of their
elements.
`interrupt_window.rs` compares the instruction in front of which the CPU reports an
interrupt window, and counts the instructions that the run loop executes while the
window is closed and in interrupt shadows.
`port_loops.rs` checks that a loop with `IN`, `OUT`, `INS` or `OUTS` stays in
native code, and `flag_images.rs` that `LOOP`, `PTEST`, `CCMP` and the other
instructions that write an image of RFLAGS keep the access rights of the CPU. The
loops of `hot_loops.rs` change their own mapping, fault in each pass or consist of one
branch to itself. The end of a time slice and an interrupt have to end them. Of these
files, only `chain.rs`, `far_transfers.rs`, `chained_instructions.rs` and
`string_operands.rs` need an x86-64 host.
`extended_registers.rs` runs chains of regions with and without R16 to R31. It also compiles the instructions of APX and checks that their
regions can follow others; `RAX_APX_STRIDE=1` selects all of them instead of every
13th. `random_segments/` runs random programs of eight code segments
at different privilege levels, in virtual-8086 mode and in real mode. They enter each
other with far calls, call gates, `SYSENTER`, interrupts and `IRET`, transfer data
through ports, change their descriptors, their stack and their own code, and are
compared in slices like the programs of `random_kernel/`. `system_sequences.rs` does
this for a 64-bit kernel, whose loop mixes `INT`, `SYSCALL`, `SYSENTER`, far
transfers, user code, ports and interrupt shadows with changes of flags, segments,
descriptor tables, model-specific registers, CR4, vector registers and the bases of
FS and GS. `refused_instructions.rs` puts an instruction that writes a vector, MMX or
x87 register in front of each system instruction that raises an exception, and
checks that its result stays. `user_page_access.rs` counts the page faults of kernel
code with SMAP behind every instruction that changes RFLAGS.AC. `masked_bytes.rs` runs
`MASKMOVQ`, `MASKMOVDQU` and `VMASKMOVDQU` in every code size with each segment and
address size. Their operands end at, cross or leave a page, reach behind the end of
RAM, or continue at offset 0 of the segment.

`x87_data.rs` runs every x87 instruction that has host code with values at the
boundaries of each format, with all rounding modes and precisions and with empty
and full stacks. Native code uses the FPU of the host, so a difference can also be
a defect of the software implementation in
`crates/smir/interpreter/src/interpret/x87/`.

After a change to the lifter or the lowerer, run them with other seeds and more
cases:

```sh
RAX_OPERAND_SEED=1 RAX_OPERAND_STRIDE=3 \
  cargo test --locked -p rax-isa-x86_64 --features smir-jit --lib jit::tests::random_operands
RAX_MIX_SEED=1 RAX_MIX_COUNT=3000 \
  cargo test --locked -p rax-isa-x86_64 --features smir-jit --lib jit::tests::random_programs
RAX_PAGE_SEED=1 RAX_PAGE_STRIDE=5 \
  cargo test --locked -p rax-isa-x86_64 --features smir-jit --lib jit::tests::page_rights
RAX_KERNEL_SEED=1 RAX_KERNEL_COUNT=250 \
  cargo test --locked -p rax-isa-x86_64 --features smir-jit --lib jit::tests::random_kernel
RAX_SEGMENT_SEED=1 RAX_SEGMENT_COUNT=250 \
  cargo test --locked -p rax-isa-x86_64 --features smir-jit --lib jit::tests::random_segments
RAX_SEQUENCE_SEED=1 RAX_SEQUENCE_COUNT=600 \
  cargo test --locked -p rax-isa-x86_64 --features smir-jit --lib jit::tests::system_sequences
RAX_REFUSED_SEED=1 RAX_REFUSED_STRIDE=3 \
  cargo test --locked -p rax-isa-x86_64 --features smir-jit --lib jit::tests::refused_accesses
RAX_SPLIT_SEED=1 \
  cargo test --locked -p rax-isa-x86_64 --features smir-jit --lib jit::tests::split_blocks
```

With `RAX_JIT_VERIFY=1`, the interpreter also repeats every region of these tests. On
x86-64 hosts, the variable turns chains off, so the tests that count what a chain
executes fail with it, such as those of `chain.rs`.

| Variable | Meaning | Default |
|---|---|---|
| `RAX_OPERAND_SEED` | Seed of the operands, in decimal, also for `execute/simd/ordinary/tests.rs` on both hosts | 266511061 (219815974 there) |
| `RAX_OPERAND_STRIDE` | Distance between the encodings that `random_operands.rs` runs | 16 |
| `RAX_MIX_SEED` | Seed of the programs, in decimal | 829497382 |
| `RAX_MIX_COUNT` | Programs of each test | 250 |
| `RAX_PAGE_SEED` | Seed of the operands of `page_rights.rs`, in decimal | 2590903063 |
| `RAX_PAGE_STRIDE` | Distance between the encodings that `page_rights.rs` runs | 48 |
| `RAX_REFUSED_SEED` | Seed of the operands of `refused_accesses.rs`, in decimal | 202237296 |
| `RAX_REFUSED_STRIDE` | Distance between the encodings that `refused_accesses.rs` runs | 24 |
| `RAX_KERNEL_SEED` | Seed of the programs of `random_kernel/`, in decimal | 638722086 |
| `RAX_KERNEL_COUNT` | Programs of each test | 60 |
| `RAX_KERNEL_FIRST` | Number of the first program, to repeat one of them | 0 |
| `RAX_SEGMENT_SEED` | Seed of the programs of `random_segments/`, in decimal | 1583816742 |
| `RAX_SEGMENT_COUNT` | Programs of each test | 24 |
| `RAX_SEGMENT_FIRST` | Number of the first program, to repeat one of them | 0 |
| `RAX_SEQUENCE_SEED` | Seed of the programs of `system_sequences.rs`, in decimal | 1586503718 |
| `RAX_SEQUENCE_COUNT` | Programs of the test | 60 |
| `RAX_SEQUENCE_FIRST` | Number of the first program, to repeat one of them | 0 |
| `RAX_SPLIT_SEED` | Seed of the operands of `split_blocks.rs`, in decimal | 1527872272 |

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

Tests of one process run in parallel, and some of them start host processes. A new
process has copies of all descriptors of the test process, also of those that are
close-on-exec, until it runs its program or exits. So closing the last descriptor of a
pipe, a socket or a locked file has no effect for a while. Tests in `rax-user-linux` that
depend on such an effect have three ways to wait for it or to avoid the copies:

- `Harness::hang_up` closes one end of a pipe and waits until the other end has hung up.
- `Link::end` shuts the socket of a process link down, which affects copies as well.
- `rax_user_core::test_support::fork::isolated` runs the test in a process of its own.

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

### x86-64 test programs on macOS

An x86-64 program with many threads can end in `malloc` or `free` on macOS, also
below Rosetta, without a fault of its own. libmalloc then prints
`Heap corruption detected, free list is damaged` or
`pointer being freed was not allocated`. A program without code of RAX, whose threads
preempt each other while they allocate blocks of 32 bytes, ends with these messages
within seconds on macOS 27.3. It does so when the threads change a free list about 512
times while another one is stopped, which fits a list without a lock whose generation
number repeats. With `MallocNanoZone=0`, which selects another zone for small blocks,
the program runs without a fault. Repeat such a run with this setting:

```bash
MallocNanoZone=0 cargo test --target x86_64-apple-darwin ...
```

An error that remains with this setting is an error of the program. AArch64 programs
use another allocator on this version of macOS, and the same test finds nothing there.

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
