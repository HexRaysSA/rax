# Test tree

The test tree is organized by what is being verified, rather than by how a
test happened to be created.

```text
tests/
├── fixtures/       # Buildable or executable guest inputs
├── generated/      # Checked-in generated Rust/data; never Cargo targets
├── support/        # Shared test support modules
└── suites/
    ├── api/        # Public API contracts
    ├── backend/    # Execution-backend integration
    ├── concurrency/ # Parallel scheduling, memory ordering and observability
    ├── devices/    # Device DMA, queue, register and interrupt contracts
    ├── coverage/   # Source/specification inventory assertions
    ├── differential/ # RAX state compared with an external oracle
    ├── isa/        # Direct instruction-semantics tests
    ├── machine/    # Boot and platform integration
    ├── smir/       # Component, lift, lower, JIT, and round-trip validation
    ├── user/       # Linux, Darwin and Windows program, ABI, memory, and process checks
    ├── vm/         # Checkpoint, restore, storage, timing and recordings of machines
    └── tooling/    # Repository and build-tool invariants
```

Cargo automatic integration-test discovery must remain disabled. Each file
listed below is declared explicitly with a `[[test]]` entry in the root
`Cargo.toml`. Keeping the historical target names preserves existing
`cargo test --test <name>` and CI interfaces.

Each entry lists the guests or personalities it needs in `required-features`.
Cargo skips a target when a feature is missing, and reports an error if you name
that target with `--test`.

The `isa_oracle` binary also compiles [public import checks](suites/api/public_imports.rs)
as a downstream consumer. Name each new re-export of the root package there, unless
another test uses it. The checks for `rax::gdb`, `rax::profiling` and `rax::trace` need
the `debug`, `profiling` and `trace` features. Compare
[test inventories](../docs/development/repository-migration.md) when moving modules
between crates.

| Cargo target | Source |
|---|---|
| `aarch64_smir_programs` | `suites/smir/jit/aarch64_programs.rs` |
| `aarch64_smir_native` | `suites/smir/lower/aarch64_native.rs` |
| `aarch64_x86_jit` | `suites/smir/jit/aarch64_x86_64.rs` |
| `arm` | `suites/isa/arm/main.rs` |
| `arm926_boards` | `suites/machine/arm926/boot.rs` |
| `arm_diff` | `suites/differential/arm/aarch64.rs` |
| `arm_diff32` | `suites/differential/arm/aarch32.rs` |
| `arm_vfp_a32` | `suites/isa/arm/aarch32/vfp.rs` |
| `aarch64_mmu` | `suites/isa/arm/mmu_contract.rs` |
| `asm_instructions` | `suites/isa/x86_64/assembly.rs` |
| `ci_actions_pinned` | `suites/tooling/ci_actions_pinned.rs` |
| `concurrency_gdb_parallel` | `suites/concurrency/gdb_parallel.rs` |
| `concurrency_memory_model` | `suites/concurrency/memory_model.rs` |
| `concurrency_observability_oracle` | `suites/concurrency/observability_oracle.rs` |
| `concurrency_smp_vm` | `suites/concurrency/smp_vm.rs` |
| `concurrency_user_parallel` | `suites/concurrency/user_parallel.rs` |
| `diff_fuzz` | `suites/differential/x86_64/fuzz.rs` |
| `differential` | `suites/differential/x86_64/kvm.rs` |
| `ebpf_diff` | `suites/differential/ebpf/main.rs` |
| `ebpf_smir_lift` | `suites/smir/lift/ebpf.rs` |
| `hexagon_bare_metal` | `suites/machine/hexagon_baremetal/boot.rs` |
| `hexagon_cf_diff` | `suites/differential/hexagon/control_flow.rs` |
| `hexagon_diff` | `suites/differential/hexagon/scalar.rs` |
| `hexagon_float_diff` | `suites/differential/hexagon/float.rs` |
| `hexagon_hvx_diff` | `suites/differential/hexagon/hvx.rs` |
| `hexagon_hvx_mem_diff` | `suites/differential/hexagon/hvx_memory.rs` |
| `hexagon_mem_diff` | `suites/differential/hexagon/memory.rs` |
| `hexagon_smir_lift` | `suites/smir/lift/hexagon.rs` |
| `isa_oracle` | `suites/api/isa_oracle.rs` |
| `kvm_minimal` | `suites/backend/kvm/minimal.rs` |
| `kvm_host_slices` | `suites/backend/kvm/host_slices.rs` |
| `kvm_smp` | `suites/backend/kvm/smp.rs` |
| `microkernel_multiarch` | `suites/machine/microkernel/multiarch.rs` |
| `pgo_build_script` | `suites/tooling/pgo/build.rs` |
| `pgo_script_safe` | `suites/tooling/pgo/safety.rs` |
| `pc_seabios_boot` | `suites/machine/pc/seabios_boot.rs` |
| `realmode_boot` | `suites/machine/pc/real_mode_boot.rs` |
| `riscv_boot` | `suites/machine/riscv_virt/boot.rs` |
| `riscv_diff` | `suites/differential/riscv/scalar.rs` |
| `riscv_smir_lift` | `suites/smir/lift/riscv.rs` |
| `riscv_smir_aarch64_jit` | `suites/smir/jit/riscv_aarch64.rs` |
| `riscv_smir_x86_jit` | `suites/smir/jit/riscv_x86_64.rs` |
| `riscv_vector` | `suites/differential/riscv/vector.rs` |
| `smir_avx10_roundtrip` | `suites/smir/roundtrip/avx10.rs` |
| `smir_components` | `suites/smir/components/main.rs` |
| `smir_jit_evex_masking` | `suites/smir/jit/x86_64_evex_masking.rs` |
| `smir_jit_vcpu` | `suites/smir/jit/x86_64.rs` |
| `smir_jit_x86_aarch64` | `suites/smir/jit/x86_64_aarch64.rs` |
| `smir_jit_aarch32_aarch64` | `suites/smir/jit/aarch32_aarch64.rs` |
| `smir_jit_aarch32_x86_64` | `suites/smir/jit/aarch32_x86_64.rs` |
| `smir_jit_thumb_aarch64` | `suites/smir/jit/thumb_aarch64.rs` |
| `smir_jit_thumb_x86_64` | `suites/smir/jit/thumb_x86_64.rs` |
| `user_darwin` | `suites/user/darwin/main.rs` |
| `user_linux` | `suites/user/linux/main.rs` |
| `user_selection` | `suites/user/selection.rs` |
| `user_windows_cli` | `suites/user/windows/cli.rs` |
| `user_windows` | `suites/user/windows/main.rs` |
| `windows_directory_events` | `suites/user/windows/directory_events.rs` |
| `user_windows_memory` | `suites/user/windows_memory.rs` |
| `x86_64_paging` | `suites/isa/x86_64/paging_contract.rs` |
| `x86_64` | `suites/isa/x86_64/main.rs` |
| `x86_64_apx_map4_qemu_diff` | `suites/differential/x86_64/qemu_apx.rs` |
| `x86_64_avx512_inventory` | `suites/coverage/x86_64/avx512_inventory.rs` |
| `x86_64_avx512_kvm_diff` | `suites/differential/x86_64/kvm_avx512.rs` |
| `x86_64_evex_qemu_diff` | `suites/differential/x86_64/qemu_evex.rs` |
| `x86_64_unimplemented_manifests` | `suites/coverage/x86_64/unimplemented_manifests.rs` |
| `x86_64_unimplemented_qemu_diff` | `suites/differential/x86_64/qemu_unimplemented.rs` |
| `x86_64_unimplemented_source_inventory` | `suites/coverage/x86_64/unimplemented_source_inventory.rs` |
| `hvf_sdk_abi` | `suites/backend/hvf_sdk_abi.rs` |
| `hvf_xsetbv` | `suites/backend/hvf_xsetbv.rs` |
| `hvf_run_loop` | `suites/backend/hvf_run_loop.rs` |
| `hvf_native_debug` | `suites/backend/hvf_native_debug.rs` |
| `hvf_owner` | `suites/backend/hvf_owner.rs` |
| `hvf_intel_owner` | `suites/backend/hvf_intel_owner.rs` |
| `hvf_cr8` | `suites/backend/hvf_cr8.rs` |
| `hvf_apic_identity` | `suites/backend/hvf_apic_identity.rs` |
| `hvf_sync_exits` | `suites/backend/hvf_sync_exits.rs` |
| `hvf_event_injection` | `suites/backend/hvf_event_injection.rs` |
| `hvf_interrupt_shadow` | `suites/backend/hvf_interrupt_shadow.rs` |
| `hvf_port_io` | `suites/backend/hvf_port_io.rs` |
| `hvf_guest_translation` | `suites/backend/hvf_guest_translation.rs` |
| `hvf_mmio` | `suites/backend/hvf_mmio.rs` |
| `hvf_memory` | `suites/backend/hvf_memory.rs` |
| `controller_irq` | `suites/backend/controller_irq.rs` |
| `hvf_controls` | `suites/backend/hvf_controls.rs` |
| `nvme_prp` | `suites/devices/nvme_prp.rs` |
| `nvme_sgl` | `suites/devices/nvme_sgl.rs` |
| `nvme_queues` | `suites/devices/nvme_queues.rs` |
| `nvme_admission` | `suites/devices/nvme_admission.rs` |
| `nvme_commands` | `suites/devices/nvme_commands.rs` |
| `virtio_indirect` | `suites/devices/virtio_indirect.rs` |
| `virtio_ranges` | `suites/devices/virtio_ranges.rs` |
| `checkpoint_config` | `suites/vm/checkpoint_config.rs` |
| `ahci_dma` | `suites/devices/ahci_dma.rs` |
| `storage_images` | `suites/devices/storage_images.rs` |
| `storage_config` | `suites/vm/storage_config.rs` |
| `controller_checkpoint` | `suites/devices/controller_checkpoint.rs` |

The remaining targets, with what they check:

| Cargo target | Source | Checks |
|---|---|---|
| `pci_checkpoint` | `suites/devices/pci_checkpoint.rs` | Host-bridge latch, config, BAR routing, topology and malformed checkpoint restore |
| `pci_endpoint_checkpoint` | `suites/devices/pci_endpoint_checkpoint.rs` | Network/USB/audio private checkpoint state, bounded queues and continuation |
| `runtime_pci_checkpoint` | `suites/vm/runtime_pci_checkpoint.rs` | Actual PCI typed ownership, atomic whole-device-set restore, media and DMA continuation |
| `checkpoint_pci` | `suites/vm/checkpoint_pci.rs` | Additive bundle framing, media digests, aggregate bounds and old/base reader compatibility |
| `restore_admission` | `suites/vm/restore_admission.rs` | Exact reported RAM, pre-mutation VM/backend admission and valid-state domain controls |
| `checkpoint_physical_memory` | `suites/vm/checkpoint_physical_memory.rs` | Complete mapped-region checkpoint capture, framing, bounds and explicit physical restore. |
| `runtime_checkpoint_bundle` | `suites/vm/runtime_checkpoint_bundle.rs` | Coordinated represented CPU/device/physical memory admission and restore. |
| `checkpoint_resume` | `suites/vm/checkpoint_resume.rs` | Typed detached file resume, page rounding and actual CLI UART/shutdown execution. |
| `checkpoint_cpus` | `suites/vm/checkpoint_cpus.rs` | Every represented CPU context, full count domain and early all-context admission. |
| `retirement_budget` | `suites/backend/retirement_budget.rs` | Bounded retirement, distinct exits, faults, zero-retirement transitions and private-state-preserving register/PC updates |
| `vm_timing` | `suites/vm/vm_timing.rs` | VM timing isolation, scoped binding and repeated restore |
| `vm_recording` | `suites/vm/recording/main.rs` | Execution recordings of one small guest per kind of CPU against hand-written paths, unchanged machine state, windows, CPU filters and lanes |
| `retired_clock` | `suites/vm/retired_clock.rs` | Exact retirement clock phase, wrap and state restoration |
| `checkpoint_clock` | `suites/vm/checkpoint_clock.rs` | Required timing state, phase and restore admission |
| `cortexm_dispatch` | `suites/backend/cortexm_dispatch.rs` | Cortex-M factory selection, Thumb execution and boot-state wiring |
| `retirement_clock` | `suites/backend/retirement_clock.rs` | Per-step retirement clock publication and bounded execution |
| `x86_retired_tsc` | `suites/backend/x86_retired_tsc.rs` | Selected exact retirement TSC and existing timestamp helper |
| `aarch64_step_jit` | `suites/backend/aarch64_step_jit.rs` | Exact cold, hot and cached instruction boundaries |
| `counter_ticks` | `suites/vm/counter_ticks.rs` | Exact platform-frequency scaling with fractional clock phase |
| `hvf_arm64_state` | `suites/backend/hvf_arm64_state.rs` | Native ARM canonical-SP projection and bank preservation |
| `hvf_arm64_mmio` | `suites/backend/hvf_arm64_mmio.rs` | Complete ARM64 scalar MMIO replies, destination publication, and short/failed completion handling. |
| `riscv_hartid` | `suites/backend/riscv_hartid.rs` | Configured hardware-thread identity and readonly CSR persistence |
| `aarch64_affinity` | `suites/backend/aarch64_affinity.rs` | Configured PE affinity and readonly identity persistence |
| `aarch64_cluster` | `suites/backend/aarch64_cluster.rs` | Shared GIC/PSCI startup, per-PE interrupts, power-off/restart and ARM/Thumb firmware admission. |
| `a32_fp_controls` | `suites/backend/a32_fp_controls.rs` | A32/T32 FP controls, trap priority, CP15 clamps, mixed-width ownership and precise exception boundaries |
| `a32_fp_pairs` | `suites/backend/a32_fp_pairs.rs` | VMOV single/double register-pair fields, aliases, admission, predicates and mixed-width projection |
| `x86_fault_retirement` | `suites/backend/x86_fault_retirement.rs` | Protected-mode delivered faults and traps retain exact retired-unit counts. |

## Reachability rules

- Files below `generated/` run only where a suite runner or a crate unit test
  includes them. They are not standalone integration-test targets.
- `suites/isa/arm/main.rs` preserves the previous ARM reachability: one
  handwritten AArch64 leaf and the generated AArch64 suite are active.
- The handwritten ARM module graph and
  `suites/isa/arm/legacy_aarch32_dormant/` remain dormant. Moving them did not
  activate or delete any tests.
- `suites/isa/x86_64/main.rs` is the canonical x86-64 aggregate. It registers
  each semantic leaf directly; redundant nested `mod.rs` graphs are absent.
- `suites/smir/components/main.rs` compares lifted, optimized and native SMIR
  with a direct CPU. Its modules follow the SMIR stages. Tests that need one
  engine crate belong in that crate.
- A module with children is `<module>/mod.rs`. Only the root source of a target
  in the tables above may sit beside the directory of its modules, such as
  `suites/backend/hvf_mmio.rs`, because `Cargo.toml` names it by path.
- External-oracle suites self-gate according to their existing host/tool
  checks; directory placement does not imply that an oracle is installed.

## Adding tests

`user_linux` reaches its ABI-table, CLI, host-signal, syscall-fixture, and
whole-program modules through `suites/user/linux/main.rs`. Its execution
matrices cover x86-64, AArch64, and RV64. The syscall fixtures also cover an
i386 subset recorded on an x86-64 Linux kernel under `qemu-system-x86_64`, and
ARM EABI subsets in A32 and Thumb-2 code recorded on an arm64 Linux kernel under
`qemu-system-aarch64` (`fixtures/user/linux/oracle/`). The target also checks
i386 numbering, and the compatibility conversions have library tests under
`crates/user/linux/src/tests/i386/` and `crates/user/linux/src/tests/arm/`. The
ignored live Docker comparison requires
`RAX_USER_DOCKER_ORACLE=1`; checked-in recordings need no live oracle.

`user_darwin` compares `rax-user` runs of the C fixtures in
`fixtures/user/darwin/src` and of system programs with their native runs on
a macOS host (x86_64 through Rosetta), checks the generated Darwin tables
with their generators' `--check` mode, and checks the signal-frame layouts
against a probe compiled with the SDK. The native runs are an oracle only on
the macOS release the personality reproduces (macOS 27); without a macOS host,
or on another release, the comparisons report themselves skipped, and
`RAX_USER_DARWIN_REQUIRE_ORACLE=1` turns every such skip into a failure.

Add behavioral cases beneath the matching suite domain. Add generated material
under `generated/` and record its provenance in `generated/manifest.toml`.
If a new executable runner is needed, add one explicit Cargo target and update
the tables above.

`user_windows` reaches freestanding PE32 x86 and PE32+ x64/ARM64 programs
through `suites/user/windows/main.rs`. It validates process startup, TEB/PEB
state, calling conventions, heap behavior, virtual memory transitions, fixture
hashes and imports, CLI personality selection, supplied-byte process loading,
and rejection of malformed or unsupported process images and startup sizes.
Rebuild the smoke fixture with `bash tests/fixtures/user/windows/build.sh` and
the guest services fixture with
`bash tests/fixtures/user/windows/build-services.sh`. They require no Windows
SDK or CRT. Expectations derive from Microsoft
specifications; no native Windows oracle recording is available. Run with
`cargo +stable test --locked --no-default-features --features all-guests,all-personalities --test user_windows -- --test-threads=1`.

The same target reaches `suites/user/windows/lifecycle.rs`, whose separate
`fixtures/user/windows/lifecycle/build.sh` graph tests dynamic/static DLL
notifications, TLS installation/isolation, forwarding and missing-export
rollback, failed-attach retry, reference ownership, unload and EXE data mapping
on all three guest ABIs. Controlled CLI runs use scheduling slices of 1 and
4,096 instructions and an external 30 s watchdog. Public-contract checks and
labeled personality policies are not recorded native differential results.

The same target reaches `suites/user/windows/fibers.rs`. Its independent
`fixtures/user/windows/fibers/build.sh` produces eight CRT/SDK-free PE programs
for each of x86, x64 and ARM64, checking conversion, FLS/TLS isolation,
synchronized migration, call-preserved/FP state, normal/forced exits and demand
stack growth. Every program runs at slices of 1 and 4,096 instructions with a
30 s external watchdog. Source/artifact hashes and explicitly retained profiles
are in that fixture directory; no native Windows oracle is claimed.

The same target reaches `suites/user/windows/crt.rs`. Its separate
`fixtures/user/windows/crt/build.sh` graph checks named MSVCRT, UCRTBASE and
UCRT heap/string/runtime API-set and VCRUNTIME140 imports for x86, x64 and ARM64.
Custom-entry programs exercise CRT allocations, checked byte/UTF-16 memory/string routines,
thread-local error state and real invalid-parameter callbacks. They run at
slices of 1 and 4,096 instructions under a 30 s external watchdog. These
programs do not replace or establish ordinary compiler CRT startup or stdio;
native Windows differential execution remains unknown.

The same target reaches `suites/user/windows/crt_init.rs`. The separate
`fixtures/user/windows/crt_init/build.sh` graph exercises compiler-produced
constructor tables, NULL holes, lazy future-entry mutation, nested guest calls,
first-error termination and nonreturning callbacks on x86, x64 and ARM64.
Custom-entry PE probes preserve the distinction from ordinary compiler startup.
Both scheduling slices and the preserved pre-change CLI use identical hashed
inputs; native Windows execution remains unknown.

The same target reaches `suites/user/windows/crt_startup.rs`. Its independently
compiled `fixtures/user/windows/crt_startup/` probes exercise genuine per-ABI
legacy data/functions and UCRT startup leaves, including the unmodified static
MinGW UCRT getter wrappers, CP1252-before-parse conversion, narrow/wide argument
transitions, environment snapshots, new-mode state and actual wildcard
enumeration. All 45 images execute on the matching x86/x64/ARM64 guest at both
slice sizes; environment images also run with an empty environment. These are
custom-entry probes, not ordinary linked CRT startup or a native Windows oracle.

The same target reaches `suites/user/windows/crt_onexit.rs`. Its separate
`fixtures/user/windows/crt_onexit/` graph exercises genuine UCRTBASE/runtime
API-set explicit table imports on x86, x64 and ARM64, including reverse callback
order, nested generations, lazy slot mutation, actual pending-slot VEH repair,
OOM-preserving registration and nonreturning callbacks. Companion DLLs execute
tables during actual DLL_PROCESS_DETACH. The terminal witness deliberately
overrides requested status 88 with forced status 0 only after a successful
detach-time drain; missing notification remains observable. Both slice sizes,
hashed prechange inputs and explicitly retained private profiles are distinct
from a native Windows oracle or complete CRT termination/stdio.

The same target reaches `suites/user/windows/crt_stdio.rs`. Its independently
compiled `fixtures/user/windows/crt_stdio/` programs exercise real CRT FILE
storage, descriptor/HANDLE ownership, actual caller/automatic buffers, bounded
binary/ANSI-text byte I/O, flush/close, sticky status and captured VEH repair
across x86, x64 and ARM64. MSVCRT, UCRTBASE and the stdio API-set retain their
genuine producer binding differences. Sixty semantic PEs run at both scheduling
slices; this suite keeps six unmodified ordinary main/wmain PEs as observations
of the startup import graph. `suites/user/windows/crt_normal_exit.rs` runs the
same six files at both slices and requires exit status 0 with empty output.
Native Windows differential behavior and complete CRT termination/Unicode
stdio remain unproven. Primary provenance and exact private profiles are
recorded in `docs/architecture/user-mode/windows-crt-stdio.md`.

The same target reaches `suites/user/windows/crt_termination.rs`. Its separate
`fixtures/user/windows/crt_termination/` graph tests the genuine UCRT/runtime
API-set `_crt_atexit` and `_crt_at_quick_exit` registrars for x86, x64 and ARM64,
including NULL/duplicate callbacks, growth beyond 1024 pointers, registration
inside explicit callbacks, and another thread waiting on the shared exit lock.
Raw `ExitProcess` must not execute the executable's global CRT callbacks.
The 30 custom-entry programs run at slices of 1 and 4096 guest instructions;
they do not establish ordinary CRT startup or admit CRT termination/TLS APIs.
Source, IAT, binary, and retained baseline receipts are checked by the same
test binary. Native Windows differential execution remains unknown. See
`docs/architecture/user-mode/windows-crt-global-registration.md`.

The same target reaches `suites/user/windows/crt_exit.rs`. Its independently
compiled `fixtures/user/windows/crt_exit/` corpus has 12 physical PEs and 126
individual cases (three ABIs, two bindings, 21 modes), each run at slices 1
and 4096. It checks dynamic UCRT full/quick/minimal and returning cleanup,
executable TLS callbacks, terminate/abort and software SIGABRT/SIGTERM,
guest search/unwind ordering across synthetic HLE filters, and normal DLL
detach flushing versus forced termination. Exact stdout, full 32-bit terminal
status, pending file bytes, source/IAT/PE hashes and 252 preserved-CLI
observations are checked. Forced-exit baseline passes remain negative controls;
normal raw ExitProcess exposes the pre-feature flush defect. These custom-entry
probes do not establish ordinary compiler startup, complete C++ exception
personality or native Windows equivalence. See
`docs/architecture/user-mode/windows-crt-exit.md`.

The same target reaches `suites/user/windows/dynamic_unwind_x64.rs` and
`suites/user/windows/arm64_dynamic_unwind.rs`. Their independent freestanding
PE32+ fixtures import the public fixed-table APIs, allocate guest-owned
executable code and a separate function table, raise a continuable exception
inside a nonleaf frame, check that a language handler ran, resume, and remove
the registration by its original pointer. They import `RtlLookupFunctionEntry`
and check a NULL result before registration and after deletion, plus exact
guest record-pointer and image-base outputs while the table is active. The
NULL-history-table and unchanged-base-on-miss conditions are the documented
RAX profile, not native Windows differential evidence. The ARM64 fixture also
separates `.xdata` into its own mapping. Each executes at scheduling slices of
1 and 4,096 instructions; source, binary, PE imports and unwind metadata have
provenance checks. Native Windows differential results and undocumented
overlap or mutation behavior remain unknown.

`user_windows_memory` tests native Windows external-mapping ownership through
`GuestMemoryMmap`: retained snapshots, cross-thread destruction, multiple views,
rejected ranges, and access rejection for unavailable memory. Its four tests
run in the Windows C API CI lane. Other hosts compile an empty target; that
result is not Windows runtime coverage.

`windows_directory_events` checks the independently captured ARM64/x64 native
directory-query event profiles through public HLE contexts for x86, x64 and
ARM64 guests. Its complete test runs 72 calls on each host, checking status,
IOSB publication, event reset/signaling and untouched output tails. It runs in
Unix core/scheduled CI and dedicated native Windows x64/ARM64 jobs. Native
Windows expectations come from direct calls on the current kernel; Unix
mapped-volume expectations retain the frozen profiles. Native
profiles and their kernel/architecture limits are recorded in
[`native-directory-enumeration`](../docs/specifications/windows/native-directory-enumeration/README.md).

The native C API CI job also runs the `rax-user-core` and `rax-user-cpu`
libraries on all three operating systems. The Windows-only `windows_arena::tests`
in `rax-user-core` cover shared partial views, read-only upgrades, extent reuse,
memory-owner lifetime, rollback, and revocation of checked access after a failed
rollback. The `rax-user-cpu` test
`failed_rollback_blocks_checked_access_and_every_cpu_entry` covers the CPU entry
points after the same failure. See `docs/development/windows-user-memory.md` for
ownership and platform limits.

## Backend and storage remediation targets

The backend, device and VM targets from `hvf_sdk_abi` to `x86_fault_retirement`
in the tables above execute in the core CI matrix's
`backend and storage regressions` step. The scheduled suite's `backend-devices`
shard runs them too, except `hvf_native_debug`, `hvf_owner` and
`hvf_intel_owner`. Both enable `hvf`, compiling the native adapter on
macOS, and execute every selected owning binary without a test-name filter.
The device drivers compile current production sources, including their existing
unit tests. `nvme_sgl`, `nvme_queues`, `nvme_admission` and `nvme_commands` also include the PRP
owner as a shared driver/control corpus.

The HVF targets exercise host boundary fixtures. `hvf_intel_owner` also constructs
the production Intel backend and VMM with SDK storage supplied by the test executable,
including native-record `.rxc` round trips and partial-publication rollback. These
fixtures create no Hypervisor VM and establish no hardware guest execution. See
[Intel checkpoint qualification](../docs/development/hvf-native-context.md). `hvf_sdk_abi` runs one SDK parity test on
macOS and is explicitly cfg-empty elsewhere. Actual Intel VMX, Apple Silicon
HVF guest execution and Linux KVM remain separate platform requirements.
Independent QEMU/LLVM tools under `tools/backend/hvf/` and `tools/differential/devices/nvme/` are separate
from this self-contained CI selection and retain their own raw evidence and
reference-profile limits.

The `virtio_indirect` binary compiles the owning split-ring transport and block
implementation, retaining their unit tests alongside negotiated indirect-table,
request-stream framing, DMA failure, publication ordering and reset regressions.
It runs in both the core backend/device selection and the scheduled shard.

`virtio_ranges` retains the split queue/stream controls and exercises negotiated
Discard and Write Zeroes, range limits, invalid flags, full staging, read-only
media and checked logical-block extents.

`checkpoint_config` checks the public config capture, binary metadata and resume
boundary. Checkpoint framing, legacy compatibility, keyed state, truncation,
allocation bounds, decompression and atomic-publication tests live in the `rax-vm`
library under `snapshot::`; complete library gates retain those tests.


`ahci_dma` executes the current AHCI controller and its checked DMA/completion,
interrupt, error and recovery paths. The complete binary includes its existing
unit controls and the fault/bounds regressions. Its independent bare-metal QEMU
transport, raw profile differences and evidence limits are documented in
[`docs/development/ahci-dma.md`](../docs/development/ahci-dma.md).


`storage_images` covers raw-image budgets, read-only and COW isolation,
write-through persistence, locking, host-capacity failures, and actual NVMe,
AHCI and virtio command paths. Shared host-write fault controls also execute
with the library and both owning virtio binaries. See
[`docs/development/storage-images.md`](../docs/development/storage-images.md).


`storage_config` checks image-source precedence, size/content identity, relative
TOML paths, admission, recorded metadata and the original tagged-v8 fixture.
The `rax` binary owns CLI parser checks; the `rax-vm` module `runtime::tests::storage`
checks the actual PCI bridge/guest-memory DMA attachment, and snapshot tests
cover section schemas and bounded metadata. Full library inventories remain
required in addition to any filtered iteration runs.


`controller_checkpoint` exercises complete NVMe/AHCI private-state and media APIs,
no-DMA restore, pending commands/completions, interrupt state, readonly media and
transactional malformed-input rejection. The independent controller-state parser
checks the published bytes and controlled continuation events. Admin queues have
a separate 4096-entry bound from I/O MQES; the admission owner covers all AQA sizes.

`user_selection` checks that `rax-user` exits with 126 and names the missing
feature for a PE, Mach-O or ELF program whose personality the build leaves out.
Run it with a single `user-*` feature to reach the refusals.

`user_windows_cli` runs the actual Cargo-built CLI on Unix and Windows. It
covers built-in PE execution for x86, x64, and ARM64, missing/invalid images,
unavailable native DLL mode on Unix, and native system-DLL selection on Windows.
The Windows cases compare stdout and all 32 exit-status bits with native
execution of the same freestanding fixture. The fixture records the loaded
KERNEL32 timestamp and image size, so built-in DLLs cannot satisfy that oracle.

On Windows ARM64, the existing x86 profile selects pure x86 SysWOW64 DLLs;
the native x86 control may load CHPE modules with different PE metadata.
That case compares status and the output marker with native execution, and
checks the DLL signature against the installed pure x86 KERNEL32 file.
Host-ABI cases compare the complete output with native execution. CHPE execution
remains a separate, incomplete capability.

### Software SMP debugger

The `debug` feature adds actual TCP/RSP multi-CPU regressions under the `rax-vm`
filter `runtime::tests::gdb_smp::`. The dedicated CI debugger job installs GDB
and explicitly includes its otherwise ignored external-client cases:

```sh
RAX_GDB=gdb cargo test --locked -p rax-vm \
  --features smir-jit,debug --lib runtime::tests::gdb_smp:: \
  -- --include-ignored --test-threads=1 --nocapture
```

A missing client fails that explicit run. Its success marker follows one Python
assertion block, and target-description rejection or Python errors fail the test.
The wire cases use checksum-checked real TCP responses and the actual VMM loop.
Native hardware debugger entry is a separate, unqualified execution profile.

The same job runs `runtime::tests::gdb_lifecycle::` for production listener
shutdown with no client, a blocked attach, an idle client and a pending continue;
malformed Unicode packets; controller loss; terminal-owner retries; and current
session binding during checkpoint import. A bounded parent explicitly executes
the otherwise ignored disconnected-owner subprocess and checks its marker. It
terminates only its own child if the regression hangs. Do not use
`--include-ignored` for the lifecycle filter: that would independently run the
deliberately bounded child without its supervising parent.

The memory cases cover distinct CR3 roots, read-only guest mappings, unchanged
A/D bits, discontiguous pages, rejected late spans and malformed packets, live
MMIO exclusions, reconnect mode reset and peer code-cache aliases. A second
installed-GDB case exercises normal client memory reads and writes. The same CI
job runs `rax-memory`'s `reservations::` tests with `debug` enabled,
`hvf_guest_translation` and `hvf_mmio`, then
executes the two-CPU QEMU reference in
`tools/vm/execution/x86_debug_memory_oracle.py`. The oracle records raw packets and
actual guest loads; it does not qualify physical Intel HVF.
