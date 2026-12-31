[← Documentation home](../../README.md)

# Capability review (23 December 2026)

This review compared every claim in the user documentation with the source, the
manifests, the `--help` output, local runs and CI results at commit
`efe7c845c`. It corrected the text and changed no code. Defects found in the
code are listed below and are still open.

It follows the [review of 26 September 2026](capability-review-2026-09-26.md).

## Scope

The review covers:

- every page that the root README links to, directly or through another page;
- user pages that the README does not reach, such as tool and fixture READMEs;
- the help text of `rax`, `rax-user`, `rax-isa-oracle` and `rax-trace-map`;
- the comments in the C and C++ headers, the examples, the `Makefile` and
  `Cargo.toml`.

It excludes imported specifications, vendored copies, generated data,
`docs/research`, `docs/hardware` and 168 pages under `docs/development` that no
page in scope links to.

## Result

The readers recorded 10,574 claims in 208 Markdown pages and 46 other files.

| Verdict | Claims |
|---|---|
| Confirmed | 8,157 |
| Dated result in a record, left as it is | 1,159 |
| Not confirmed | 1,120 |
| Not verifiable on the review host | 138 |

A second reader tried to refute each finding. A comparison of facts that several
pages repeat, and a search for claims without a verdict, added more. This left
1,229 corrections in 199 files:

| Kind | Corrections |
|---|---|
| Stale: true once, not now | 649 |
| Incomplete: leaves out a limit or requirement that the reader needs | 285 |
| False | 166 |
| Overstated | 129 |

These counts leave out further copies of the same claims that were found and
corrected while editing.

Dated records keep their results. Where a record would mislead a reader today,
it has a short dated note. Five Windows CRT fixture pages that need corrections
are pinned by a hash in their manifests, so [the page above them](../../tests/fixtures/user/windows/README.md#notes-on-the-pinned-crt-fixture-pages)
carries their 12 corrections. Four corrections to the two
`THIRD_PARTY_NOTICES.md` files were not applied and are left to the owner.

## Code defects

These are differences between intended and actual behavior. The documentation
now describes the actual behavior. "Run" means that a local run or a CI job
showed the defect. "Source" means that it was found by reading the code and was
not reproduced.

### Command line and configuration

| Defect | Where | Basis |
|---|---|---|
| TOML integers are rejected for memory sizes, storage limits and addresses, although the error text says they are accepted. | `crates/vm/src/config/values.rs` implements `visit_u64`, but the parser calls `visit_i64` | Run |
| `--tso-policy`, `tso_policy` and `RAX_TSO_POLICY` have no effect. Native code for x86 guests on AArch64 hosts never emits ordering barriers, also with several vCPUs. (Fixed on 24 December 2026: the policy [selects the order](multithreading-architecture.md#31-cross-isa-memory-ordering--adaptive-tso) of all accesses.) | `crates/vm/src/runtime/construction.rs`, `crates/vm/src/tso.rs`, `src/bin/rax_user.rs` | Source |
| `aarch64_isa`, `cortexm_isa` and `cortexr_isa` never reach a CPU. | `crates/vm/src/backend.rs` | Source |
| `--arch armv8a32` and `--arch cortex-r` can be selected, but no backend creates these CPUs. | `crates/backend/src/emulator/arm.rs` | Run |
| x86-64 guests on Linux default to KVM even in builds without the `kvm` feature and on other host architectures, so a launch without `--backend` fails there. | `crates/config/src/kinds.rs` | Run |
| `--checkpoint` ignores `--config`, `--clock-mode`, `--kernel`, `--initrd` and `--cmdline` without a message. | `src/cli/mod.rs` | Run |
| The serial scheduler ignores `--quantum`. The parallel scheduler replaces an explicit 1,000 with 32,768. | `crates/vm/src/runtime/coordinator.rs`, `parallel.rs` | Source |
| `--threading-mode deterministic` does not serialize KVM guests with several vCPUs. | `crates/vm/src/runtime/execution.rs` | Run |
| `--arm-load-addr` and `--arm-entry` are ignored without a message outside the ARM926 boards. | `crates/vm/src/machine/arm/` | Source |
| `rax-isa-oracle --bytes-file` still requires the positional bytes that it replaces. | `src/bin/rax_isa_oracle.rs` | Run |
| `rax-user --riscv-jit` has no effect, because the RV64 JIT is already on. | `src/bin/rax_user.rs` | Source |

### Machines, tracing and checkpoints

| Defect | Where | Basis |
|---|---|---|
| TempleOS V5.03 stops with a triple fault after "Loading TempleOS..." on the software x86-64 CPU, with and without the JIT. | Not investigated | Run |
| `--trace` and `--profile` report that they are enabled and record nothing, except for x86-64 guests on the software CPU. | `crates/vm/src/runtime/construction.rs` | Run |
| The machine trace never contains memory accesses or disassembly. The functions that would write them have no callers. | `crates/observability/src/trace.rs` | Run |
| `RAX_TRACE_REG` logs nothing in `rax`. Only `VCpu::run` writes the register trace, and the schedulers run AArch64 CPUs through `run_retirement_budget`. For the same reason, `RAX_WATCH` never logs the program counter of a store. | `crates/backend/emulator/src/arm/aarch64/vcpu.rs` | Run |
| `--snapshot-at` and `--snapshot-interval` are accepted on KVM and HVF and never write a file. | `crates/vm/src/runtime/coordinator.rs` | Run (KVM) |
| `RAX_JIT_NO_MEM=1` has no effect unless `RAX_JIT_NO_CALL=1` is set too. (Fixed on 24 December 2026: each variable [works alone](../reference/environment-variables.md#rax_jit_no_mem).) | `crates/isa/x86_64/src/cpu/initialization.rs` | Run |
| The HPET is neither saved in a checkpoint nor refused at capture, so a restored guest finds it in its reset state. | `crates/vm/src/runtime/checkpoint/` | Source |
| A complete RV64 checkpoint does not carry the SBI state of a stopped or suspended hart. In the default profile with a wall clock, capture fails while such a hart is parked. | `crates/backend/emulator/src/riscv/platform/mod.rs`, `cpu/mod.rs` | Source |
| The checkpoint summary prints "0MB compressed" for a 15.7 MB file. | `crates/vm/src/snapshot/mod.rs` | Run |
| On Intel HVF, the default engine for several vCPUs drops requests for an interrupt window or NMI window, so the event waits for another exit. | `crates/vm/src/runtime/parallel.rs` | Source |
| Two tests of the hosted Intel HVF checkpoint workflow fail: `gdb_resume_keeps_native_mmio_pending_after_a_saved_triple_fault` and `saved_init_waits_for_the_native_mmio_owner`. They passed on 29 November. The cause was not investigated. | `crates/vm/src/runtime/tests/native_intel_checkpoint.rs`, [run 51192067352](https://github.com/HexRaysSA/rax/actions/runs/51192067352) | Run (CI) |

### CPU behavior

| Defect | Where | Basis |
|---|---|---|
| In 16-bit code, FLDENV, FNSTENV, FRSTOR and FNSAVE use the 32-bit layout by default and the 16-bit layout with prefix 66h. The architecture defines the reverse. (Fixed on 24 December 2026.) | `crates/isa/x86_64/src/execute/fpu/mod.rs`, `crates/smir/src/lift/x86_64/scalar/x87.rs` | Run |
| Native x86 code accepts a direct change from x2APIC to xAPIC mode, which the interpreter rejects with #GP(0). (Fixed on 24 December 2026: both use the same check.) | `crates/isa/x86_64/src/cpu/jit/system/msr.rs` | Source |
| LSS blocks interrupts for one instruction. The Intel manual gives this effect only to MOV SS and POP SS. (Fixed on 24 December 2026.) | `crates/isa/x86_64/src/execute/system/descriptor.rs` | Source |

### C API

| Defect | Where | Basis |
|---|---|---|
| Reading a Hexagon V register panics inside the library and returns `RAX_ERR_INTERNAL`, because the buffer has 64 bytes and the register 128. | `capi/src/reg/mod.rs`, `capi/src/vm.rs` | Run |
| `rax_decode_batch` and `rax_analyze_batch` use one thread for `threads = 0`, because two arguments are swapped. The C++ wrapper passes 0 by default. | `capi/src/oracle_batch.rs`, `crates/oracle/src/batch.rs` | Run |
| `rax_smir_lift_arm` accepts every architecture value together with `RAX_MODE_THUMB`. | `capi/src/smir/arm/mod.rs` | Run |
| `rax_instruction_info` does not reduce the displacement to the address size in 16-bit and 32-bit code. | `crates/isa/x86_64/src/decode/metadata/mod.rs` | Run |
| The decoder does not truncate the target of LOOP, LOOPcc and JCXZ to 16 bits with prefix 66h in 32-bit code. | `crates/isa/x86_64/src/decode/metadata/mod.rs` | Run |
| The RISC-V CSRs `stvec`, `sscratch`, `scause`, `stval` and `satp` return `RAX_ERR_REG` until the guest has written them. (Partly fixed on 26 December 2026: only `satp` still does this, and only while it does not select Sv39.) | `capi/src/reg/mod.rs`, `crates/isa/riscv/src/execute/csr.rs` | Run |
| `rax_nmi` returns `RAX_OK` on Arm and RISC-V engines and delivers nothing. | `capi/src/run.rs` | Run (AArch64) |
| `rax_mem_translate` and the `_virt` accessors ignore the guest MMU on AArch64 and RV64. | `crates/backend/emulator/src/arm/aarch64/vcpu.rs`, `riscv/cpu/mod.rs` | Source |
| Block hooks miss blocks entered through a short forward jump, an untaken branch or a jump to the same address. | `capi/src/run.rs` | Run |
| `rax_vm_vcpu_kick` cannot wake a halted vCPU. | `capi/src/vm.rs` | Source |
| `rax_process_open_image` accepts the parallel threading modes and still runs one guest thread at a time. | `capi/src/process/` | Source |

### User mode

| Defect | Where | Basis |
|---|---|---|
| A POSIX message queue notification with a real-time signal never reaches another process. | `crates/user/linux/src/host/unix.rs` | Run |
| Opening a memfd through `/proc/self/fd/N` fails with `ENOENT` when the runner uses host files. | `crates/user/linux/src/procfs/mod.rs` | Run |
| Windows guests see different processor counts: the PEB reports all virtual CPUs, and the topology queries report one. An I/O completion port created with concurrency 0 allows one thread instead of one for each processor. | `crates/user/windows/src/dll/native/` | Source |

### Build, tests and tools

| Defect | Where | Basis |
|---|---|---|
| `tools/capi/package.py` cannot build an SDK, because it refuses ignored tests and the C API suite has some. The C API release workflow fails for this reason. | `tools/capi/package.py` | Run |
| `make run-microkernel` and `examples/run_microkernel.rs` load the image at 1 MiB, but it is linked at 16 MiB. The PGO training step has the same problem and hides it. | `examples/run_microkernel.rs`, `tools/build/pgo-build.sh` | Source |
| `make clean` leaves the microkernel images, and `make test-microkernel` then boots the old ones. | `Makefile`, `guests/microkernel/run-all.sh` | Source |
| `make linux` sets no architecture, so an Arm host builds an Arm kernel that `run.sh` starts as x86-64. | `Makefile` | Source |
| The `CI success` job does not depend on `macos-library` and `test-smp-debugger`, so their failures do not block it. | `.github/workflows/ci.yml` | Source |
| 23 oracle scripts under `tools/vm` look for dependencies in `target/debug/deps`, which Cargo 1.100 does not create. | `tools/vm/` | Source |
| The Intel HVF probes hash only `src/`, although the engine moved to `crates/`. A change of the engine does not change their digest. | `tools/backend/hvf/intel_mmio_prepared.py` | Source |
| The AVX-512 cases of `differential` fail on a host without AVX-512 instead of skipping. | `tests/suites/differential/x86_64/` | Run |
| The EVEX comparison with QEMU skips itself where the compiler does not know `-mvp2intersect`. | `tests/suites/differential/x86_64/qemu_evex.rs` | Run |
| Two ignored C API tests fail in their native half, before RAX runs. The System V IPC test needs a host or IPC namespace without any other System V IPC objects, and the resource usage test failed in 7 of 12 native runs on Linux 7.3. | `tests/fixtures/user/linux/src/closed_linux_sysvipc.c`, `closed_linux_resource_usage.c` | Run |
| `ebpf_diff` omits the `llvm-mc` comparison without a message when the tool is missing. | `tests/suites/differential/ebpf/main.rs` | Source |
| The hosted microkernel for Intel SDE runs none of the x86-64 instruction probes. | `guests/microkernel/src/arch.rs` | Source |
| No mode of the whole-program Linux tests runs RV64 code in the interpreter. Both RV64 modes use the JIT. | `tests/suites/user/linux/programs.rs` | Source |
| The name of the microkernel CI job lists three architectures. The job builds images for four. | `.github/workflows/microkernel.yml` | Source |
| `LICENSES/MIT-arm-js.txt` has no source record. | `docs/development/licensing/sources.json` | Source |

## Runs on the review host

The host was Linux x86-64 (kernel 7.3.0-15, Core i9-13900KF without AVX-512,
KVM available) with Rust 1.100.1. The commands on the user pages were run once
where the host allowed it.

These targets had failures:

| Target | Passed | Failed | Reason |
|---|---|---|---|
| `arm_diff` | 528 | 370 | Known; matches the [migration record](repository-migration.md) |
| `differential` | 1,440 | 629 | 628 are AVX-512 cases on a host without AVX-512. `str_addr32_rep_zero_count_forms` fails only on the efficiency cores. |
| `riscv_diff` | 29 | 1 | Known: `diff_vsetvl` |
| `riscv_vector` | 32 | 1 | Known: `diff_v_reserved_encoding_validation` |
| `kvm_minimal` | 2 | 1 | `source_free_pc_checkpoint_keeps_native_profile_and_uart` fails when its threads move between performance and efficiency cores. It passes when pinned to either kind. |

These targets passed without comparing what their names suggest:

- `x86_64_avx512_kvm_diff`: 228 of 271 tests skipped, because the host has no
  AVX-512.
- `x86_64_apx_map4_qemu_diff`: QEMU rejected all 93 generated cases.
- `x86_64_evex_qemu_diff`: the oracle did not compile.
- `x86_64_unimplemented_qemu_diff`: `llvm-mc` could not assemble the cases taken
  from the manifest.
- `hexagon_cf_diff` and `hexagon_hvx_diff`: the cases that need the pinned
  Qualcomm and upstream QEMU builds skipped.

Not run: `make test`, PGO, benchmarks, and anything that needs a macOS, Windows
or AArch64 host. Claims about those hosts rest on source and on CI.

## Claims that could not be verified

Most of the 138 claims need hardware, an operating system build or an external
document that was not available. The ones a reader is most likely to rely on:

- the use of RAX in Hex-Rays IDA Assist, which nothing in the repository shows;
- booting Linux through Hypervisor.framework, and signing `rax` for it. No CI
  job does either.
- the PGO gain of about 20 percent in the `Makefile`, which has no recorded host
  or workload;
- comparisons with native Windows build 29708. The CI runners use other builds.

## Open licensing question

Two parts of the source name another project as their origin, and
`THIRD_PARTY_NOTICES.md` does not list them:

- `crates/isa/arm/src/aarch32/cpu/mod.rs` says that its semantics are derived
  from arm-js-py. The notices list the reference copy of arm-js-py under
  `docs/` as GPL-2.0-or-later, but not this CPU. RAX is under the MIT license.
- `crates/devices/src/soc/s5l8900/mod.rs` says that its models are ported from
  the QEMU iPod Touch machine.

The owner has to decide whether the notices need these entries or the comments
are inaccurate. This review changed neither.

The list of test material in the notices also leaves out the morok programs in
`tests/fixtures/user/linux/programs/`, which have their own MIT license, and the
musl code in the Linux fixture binaries.
