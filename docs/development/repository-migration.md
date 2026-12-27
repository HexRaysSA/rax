[← Documentation home](../../README.md)

# Repository migration record

The initial reference is Git commit `2fb910cee326b180f34e2a981c46cd85bb6a9bd9`.
The first change makes workspace defaults explicit and adds compatibility
checks. No source or guest paths move in this step.

In `src`, `crates` and `capi/src`, a module with children is always
`<module>/mod.rs`. The initial tree also stored such modules as `<module>.rs`
beside `<module>/`, so a file named that way in a table below may now be the
`mod.rs` of its directory. Rust module paths are the same for both layouts.

## Guest and build paths

| Original | Current |
|---|---|
| `linux-{aarch64,armv6,x86_64}/` | `guests/linux/<architecture>/` |
| `initrd_root/`, `initrd.cpio.gz` | `guests/initrd/root/`, `guests/initrd/initrd.cpio.gz` |
| `microkernel/` | `guests/microkernel/` |
| `assets/ida.png` | `docs/assets/ida.png` |
| `scripts/pgo-build.sh`, `tools/build-busybox-initrd.sh` | `tools/build/` |
| `tools/backend/hvf/cargo_artifacts.py` | `tools/build/cargo_artifacts.py` for HVF and Arm comparison runners |
| `rax.entitlements` | `tools/build/macos/rax.entitlements` |

## Developer tools

Paths in this table are relative to [tools](../../tools/). Existing generated
file headers, recorded command transcripts and source hashes identify the
original inputs. Use this table to locate the corresponding generator today.
The [corpus manifest](../../tests/generated/manifest.toml) lists current commands.

| Original | Current |
|---|---|
| `ahci-diff/` | `differential/devices/ahci/` |
| `arm-diff/` | `differential/isa/arm/` |
| `asl-parser/` | `generators/arm/asl-parser/` |
| `checkpoint/` | `vm/checkpoint/` |
| `cortex-m-diff/` | `differential/isa/arm/cortex_m/` |
| `darwin/` | `user/darwin/` |
| `ebpf-conformance/` | `verification/ebpf/conformance/` |
| `ebpf-formal/` | `verification/ebpf/formal/` |
| `ebpf-reference/` | `verification/ebpf/reference/` |
| `evidence/` | `vm/evidence/` |
| `execution/` | `vm/execution/` |
| `gt_b2710/` | `machine/gt_b2710/` |
| `hexagon/` | `generators/hexagon/` |
| `hexagon-diff/` | `differential/isa/hexagon/` |
| `hvf/` | `backend/hvf/` |
| `kvm/` | `backend/kvm/` |
| `linux/` | `user/linux/` |
| `nvme-diff/` | `differential/devices/nvme/` |
| `pauth-reference/` | `verification/arm/pauth/` |
| `riscv-diff/` | `differential/isa/riscv/` |
| `storage/` | `vm/storage/` |
| `testgen/` | `generators/testgen/` |
| `virtio-diff/` | `differential/devices/virtio/` |
| `windows/` | `user/windows/` |
| `x86-paging/` | `verification/x86_64/paging/` |
| `x86_64-apx-map4-diff/` | `differential/isa/x86_64/apx_map4/` |
| `x86_64-evex-diff/` | `differential/isa/x86_64/evex/` |

The AArch32 generator now targets
[`tests/generated/arm/oracle_cases/aarch32_sweep.rs`](../../tests/generated/arm/oracle_cases/aarch32_sweep.rs).
Use `python3 -B tools/differential/isa/arm/gen_a32.py --check` to compare
the 1,666 integer and 396 memory entries used by `arm_diff32`.

## Shared engine primitives

| Original | Current |
|---|---|
| `src/codec.rs` | `crates/core/src/codec.rs` |
| `src/error.rs`, `src/error_memory.rs` | `crates/core/src/error/{mod,memory}.rs` |
| `src/host/{console,terminal}.rs` | `crates/host/src/` under the same filenames. `rax::host` re-exports both modules. |
| `src/host/time.rs` | `crates/core/src/time.rs` |
| `src/vm/sync/` | `crates/core/src/sync/` |
| `src/vm/memory/{atomic_ram,code_pages}.rs` | `crates/memory/src/{atomic_ram,code_pages}.rs` |
| `src/vm/memory/reservation*.rs` and `write_watch*.rs` | `crates/memory/src/reservations/` with the publication test in `crates/checkpoint/src/publication/tests.rs` |
| `src/vm/memory/windows_backing.rs` and its tests | `crates/memory/src/windows_backing/` with the wrapper size test in `crates/memory/src/guest.rs` |
| `GuestMemoryWrapper` in `src/vm/memory.rs` | `crates/memory/src/guest.rs`. `rax::vm::memory` re-exports it with the original constants and functions. |
| `src/devices/bus/{rmw,shift,double_shift}.rs` | `crates/memory/src/mmio/` with tests in `crates/devices/core/src/bus/rmw_tests.rs` |
| AArch64 address windows and redistributor placement in `src/machine/arm_virt.rs`, then `crates/memory/src/arm_virt.rs` | `crates/platform/src/arm_virt.rs` with public constants re-exported by the machine |
| `src/machine/pc/ram.rs` and guest sizing in `src/vm/memory.rs` | `crates/memory/src/{pc,layout}.rs` |
| `src/vm/snapshot/resources.rs`, `resources/tests.rs` and `stream.rs` | `crates/checkpoint/src/resources/` for bindings, `resources/wire/` for encoding and tests, and `crates/checkpoint/src/stream.rs` for bounded output |
| `src/vm/memory/checkpoint.rs` and `checkpoint_s3c_tests.rs` | `crates/checkpoint/src/publication/{mod,tests,s3c_tests}.rs`. The crate root re-exports the types. |
| `crates/contracts/src/scheduling.rs` | `crates/core/src/scheduling.rs` with the original `rax_contracts` exports |
| `crates/devices/src/soc/s3c64xx.rs` | `crates/devices/arm/src/s3c64xx.rs` |
| `src/isa/arm/aarch64/gic.rs` and `gic/` | `crates/devices/arm/src/gic/` via `crates/devices/src/interrupt/gic/`. Both the Arm and device imports remain available |
| `src/devices/` | `crates/devices/src/<group>/` by [device category](../architecture/devices.md). Models with children use `<model>/mod.rs`. The original module re-exports the existing names. |
| `src/isa/riscv/memory/atomic.rs` and memory result types | `crates/memory/src/riscv/` |
| `src/vm/timing.rs`, `src/vm/timing/` | `crates/core/src/timing/` with tests under each owning module |
| `src/isa/x86_64/inspection.rs` | `crates/isa/x86_64/model/src/inspection.rs` |
| `Vm` in `src/backend/mod.rs` and `VCpu` in `src/vm/vcpu/mod.rs` | `crates/contracts/src/{vm,vcpu}.rs`. Both original modules re-export the traits. |
| `Command` in `src/host/board.rs` | `crates/contracts/src/board.rs` |
| `X86_64Config` in `src/isa/x86_64/cpu/checkpoint/mod.rs` | `crates/state/src/x86_64.rs` |
| `src/backend/checkpoint.rs` | `crates/contracts/src/boundary.rs` |
| `src/vm/vcpu/{exit,checkpoint_io,debugger,debug_memory,power}.rs` | `crates/contracts/src/` under the same filenames |
| Scheduling and memory types in `src/vm/vcpu/mod.rs` | `crates/core/src/scheduling.rs` and `crates/memory/src/access.rs`, both re-exported by `rax_contracts` |
| Retirement loop in `src/vm/vcpu/budget.rs` | `crates/contracts/src/retirement.rs`. The adapter and error tests live under `crates/contracts/src/budget/`. |
| Backend payload and producer identifiers in `src/vm/snapshot/backend_context.rs` | `crates/contracts/src/backend_context.rs`. The ordered table and framing checks live in `crates/contracts/src/backend_context/table.rs`. |
| `EmulatorState`, `FpuSnapshot` and `LazyFlagsSnapshot` in `src/vm/snapshot.rs` | `crates/state/src/x86_64/emulator.rs` with the reset constants formerly in `crates/isa/x86_64/model/src/system/msr.rs` |
| `CpuSnapshot` in `src/vm/snapshot/cpus.rs` | `crates/state/src/snapshot.rs`. The ordered set remains in the VM. |
| `src/vm/vcpu/checkpoint_capture.rs` | `crates/checkpoint/src/capture.rs` |
| `src/vm/vcpu/state.rs` | `crates/state/src/snapshot.rs` combines the family register files, with separate Arm profiles in `crates/state/src/arm/` |
| Backend, board and Arm ISA selectors in `src/config/kinds.rs` | `crates/config/src/kinds.rs`, including `TsoPolicy` |
| `src/machine/fdt.rs`, `fdt_set_initrd` in `machine/arm/virt.rs` | `crates/platform/src/fdt.rs` |
| `src/machine/x86_64/pc/{acpi.rs,multiprocessor/}` | Same names under `crates/platform/src/pc/`. `rax::machine::fdt` and `rax::machine::pc::acpi` remain available. |
| `CheckpointConfig` in `src/config/runtime.rs` | `crates/config/src/checkpoint.rs` |
| Image identity, attachment and storage types in `src/config/storage.rs` | `crates/config/src/storage.rs`. TOML input and override resolution moved to `crates/vm/src/config/storage.rs`. |
| `src/config/kinds.rs` selectors `ArchKind` and `Aarch32Isa` | `crates/core/src/guest.rs` |
| Arithmetic, shifts and immediate expansion in `src/isa/arm/aarch32/cpu.rs` | `crates/isa/arm/model/src/aarch32/arithmetic.rs` |
| `src/isa/arm/aarch64/{aarch32_state,exception_return,pauth_execution,pauth_instruction,pauth_state}.rs` | Same filenames in `crates/isa/arm/model/src/aarch64/` |
| PSTATE validation in `src/isa/arm/aarch64/cpu/state.rs` | `crates/isa/arm/model/src/aarch64/pstate.rs`. The CPU retains its public methods. |
| Jazelle and XScale register state in `src/isa/arm/aarch32/{jazelle,xscale}/mod.rs` | `crates/isa/arm/model/src/aarch32/{jazelle,xscale}.rs`. Execution remains in the CPU modules. |
| `src/isa/arm/{common/,decoder/,aarch32/profile.rs}` | `crates/isa/arm/model/src/` with the same subpaths |
| `src/isa/arm/decoder/{aarch64.rs,aarch64_simd*.rs}` | `crates/isa/arm/model/src/decoder/aarch64/` groups branch, immediate, register, load/store, floating-point, SIMD and SVE decoding |
| `src/isa/arm/aarch64/{pauth.rs,pauth/,pauth_serde.rs,sysregs.rs}` | `crates/state/src/arm/aarch64/{pauth/,pauth_serde.rs,sysregs.rs}` |
| `src/isa/arm/common/sysreg.rs` and shared CP15 and floating-point identification fields | `crates/state/src/arm/{sysreg,identification}.rs` |
| eBPF register file, snapshot and address constants from `src/isa/ebpf/` and `src/vm/vcpu/state.rs` | `crates/state/src/ebpf.rs` |

The unit-test prefixes `vm::sync::`, `vm::timing::` and `host::time::` become
`sync::`, `timing::` and `time::` under `cargo test -p rax-core`. The codec tests retain their
module prefix. The public Rust paths remain available from the root package.

The VM clock oracles hash the sources in `crates/core/src/timing/`.
The programs `tools/backend/hvf/mmio_{alu,bt,rmw,shift}_compare.rs` call the MMIO
planner in the linked library. Rebuild it before running them with
`cargo +stable build --locked -p rax-backend -p rax-model-x86_64 --features rax-backend/guest-x86_64 --lib`.
Pass both rlibs as `rustc --extern rax_backend= --extern rax_model_x86_64=`, and
the search directories that `library_dependency_flags` in
[`cargo_artifacts.py`](../../tools/build/cargo_artifacts.py) lists.

## Platform devices

| Former path under `crates/devices/src/` | Current path under `crates/devices/` |
|---|---|
| `interrupt/lapic/` | `pc/src/lapic/` |
| `interrupt/ioapic/` | `pc/src/ioapic/` |
| `timer/hpet.rs` | `pc/src/hpet.rs` |
| `peripheral/pl011.rs` | `arm/src/pl011.rs` |

## Shared device interfaces

| Former path under `crates/devices/src/` | Current path under `crates/devices/core/src/` |
|---|---|
| `interconnect/bus/` | `bus/` |
| `interconnect/pci/` | `pci/` |
| `interconnect/virtio/block_image.rs` | `block_image/mod.rs` |
| `support/checkpoint_wire.rs` | `checkpoint_wire.rs` |

The previous public paths remain available through re-exports. Run
`cargo test -p rax-devices-core` for bus, PCI and raw media tests.

## Device modules

Modules of `rax-devices` are named after the function a device serves.
Paths are relative to `crates/devices/src/`.

| Former path | Current path |
|---|---|
| `interconnect/dma/` | `dma/` |
| `interconnect/virtio/` | `virtio/` |
| `interconnect/map.rs` | `serial/debug.rs` for the PC debug port |
| `interrupt/pl190_vic.rs` | `interrupt/vic.rs` |
| `peripheral/ac97/` | `audio/ac97/` |
| `peripheral/debug.rs` | `serial/debug.rs` |
| `peripheral/e1000/` | `network/e1000/` |
| `peripheral/fw_cfg/` | `firmware/fw_cfg/` |
| `peripheral/i8042/` | `input/i8042/` |
| `peripheral/serial.rs` | `serial/uart16550.rs` |
| `peripheral/uhci/` | `usb/uhci/` |
| `peripheral/vga.rs` | `display/vga.rs` |
| `support/crypto.rs` | `soc/crypto.rs` |
| `support/io_pool.rs` | `storage/io_pool.rs` |

`interrupt/plic.rs` moved from `crates/backend/emulator/src/riscv/platform/`.
`timer/clint.rs` contains the CLINT registers that were part of the
neighboring `platform.rs`. Checkpoint records are unchanged, and
`rax::devices` keeps its former module names.

`soc/qsc6270/` contains the GPIO, panel and interrupt models from
`crates/vm/src/machine/arm/gt_b2710/`. `soc/s5l8900/nor.rs` contains the NOR
command state from `crates/backend/emulator/src/arm/boards/s5l8900/mod.rs`.
The boards keep their address windows, and the S5L8900 board keeps the NOR
array in guest RAM. Checkpoint records are unchanged.

## Tracing and profiling

| Former path | Current path |
|---|---|
| `crates/contracts/src/memory.rs` | `crates/memory/src/access.rs` |
| `src/observability/{trace.rs,profiling/,memtrace/}` | `crates/observability/src/` under the same names |
| `src/observability/memtrace/analysis.rs` | `crates/observability/src/memtrace/analysis/{mod,render,tests}.rs` |

The `rax::observability` imports and the root `trace` and `profiling`
features remain available. Run `cargo test -p rax-observability --all-features`
to include both optional modules.

## eBPF and Solana SBPF

The public modules under `rax::isa::ebpf` and `rax::backend::emulator::ebpf`
remain available. The following source paths were relative to `src/isa/ebpf/`.

| Original | Current |
|---|---|
| `decode.rs`, `validation.rs` | `crates/isa/ebpf/model/src/decode/{mod,validation}.rs`, with `EbpfDialect` and `SbpfVersion` in `dialect.rs` |
| `disasm.rs`, `platform.rs`, `verifier.rs`, `calls.rs` | Same filenames in `crates/isa/ebpf/model/src/` |
| Config, traps and call frames from `cpu.rs`, faults from `memory.rs` | `crates/isa/ebpf/model/src/{config,fault,calls}.rs` |
| Direct CPU in `cpu.rs` and arithmetic in `arith.rs` | `crates/isa/ebpf/src/{cpu,arith}.rs` |
| `EbpfVcpu` in `cpu.rs` | `crates/backend/emulator/src/ebpf.rs` |
| `src/backend/emulator/riscv/` | `crates/backend/emulator/src/riscv/` with CPU and platform tests alongside their modules |
| `FlatTranslation` in `src/vm/memory.rs` | `crates/memory/src/translation.rs` |
| `src/backend/emulator/aarch64*.rs` and `aarch64*/` | `crates/backend/emulator/src/arm/aarch64/` with `checkpoint/`, `stepping/` and `user_tests/` subtrees. `rax::backend::emulator::aarch64` re-exports `Aarch64Vcpu`, `A64UserTrap` and all three `A64_EC_*` constants. |
| `src/backend/emulator/aarch32*.rs` and `aarch32/` | `crates/isa/arm/src/aarch32/adapter/`. `rax_backend_emulator::arm::aarch32` re-exports it. |
| `src/backend/emulator/cortex_m*.rs` and `cortex_m/` | `crates/isa/arm/src/cortex_m/adapter/`. `rax_backend_emulator::arm::cortex_m` re-exports it. |
| `src/backend/emulator/{mod,hexagon,checkpoint_machine}.rs` | `crates/backend/src/emulator/`, with CPU creation split into `arm.rs`, `riscv.rs` and `hexagon.rs` |
| `src/backend/software_irq.rs` and the `Backend` trait | `crates/backend/src/{software_irq,lib}.rs` |
| Shared RAM access from `memory.rs` and `atomics.rs` | `crates/isa/ebpf/src/memory/{mod,atomic}.rs` |
| SBPF mapping, layout and SMIR memory implementations | `crates/isa/ebpf/src/memory/smir/` |

The shared `Endian` type moved from `src/smir/ir/types.rs` to `crates/state/src/lib.rs`.

The tests from `src/isa/ebpf/mod.rs` run in the package that owns the code
instead of the filter `isa::ebpf::tests::`.

| Test | Current filter |
|---|---|
| Instruction encoding in both byte orders | `-p rax-model-ebpf decode::tests::` |
| Division edge cases and SBPF dialect differences | `-p rax-isa-ebpf cpu::tests::` |
| SBPF regions and permissions | `-p rax-isa-ebpf --features smir memory::smir::tests::` |
| `EbpfVcpu` exits, resumption, traps and state | `-p rax-backend-emulator --features guest-ebpf ebpf::tests::` |

## Arm execution

The Cortex-M CPU moved from `src/isa/arm/cortex_m/` to
`crates/isa/arm/src/cortex_m/`. Its checkpoint and tests now live under
`cpu/`, NVIC checkpoints under `exception/nvic/` and instruction tests under
`execute/tests.rs` and `execute/alu/tests.rs`.

AArch64 `exceptions.rs` and `mmu.rs` moved from `src/isa/arm/aarch64/` to
`crates/isa/arm/src/aarch64/`. The control bits and vector offsets in `mod.rs`
are in `crates/isa/arm/model/src/aarch64/control.rs`, because the model's
exception return and floating-point access rules use them. Both former modules
re-export these definitions alongside the CPU and GIC.
The same move covers `cpu/` and `smir_memory.rs`. Linux EL0 register emulation
tests are in `crates/user/linux/src/tests/el0_id.rs`. Architectural fault tests
run in the Arm crate, including native admission with
`cargo test --locked -p rax-isa-arm --features smir-jit`.

Inside the crate, sources are grouped by responsibility. The former module
paths remain available as re-exports.

| Former path under `crates/isa/arm/src/` | Current path |
|---|---|
| `aarch64/{mmu,smir_memory}.rs` and `aarch64/cpu/memory/` | `aarch64/memory/`, with load and store instructions in `aarch64/execute/load_store.rs` |
| `aarch64/exceptions.rs`, `aarch64/cpu/system/` and `aarch64/cpu/registers.rs` | `aarch64/system/{exceptions,instructions,registers}.rs` |
| `aarch64/cpu/{system_step/,system_counter.rs}` | `aarch64/system/{step/,counter.rs}` |
| `aarch64/cpu/{aarch32,fp_profile,math,simd,sve}/`, `branch.rs`, `pauth.rs`, `fp_access.rs` and `fp_traps.rs` | Same names in `aarch64/execute/` |
| `aarch64/cpu/exec.rs` | `aarch64/execute/integer.rs` |
| `aarch64/cpu/jit/` and `aarch64/cpu/tests/jit_*.rs` | `aarch64/jit/` and `aarch64/jit/tests/` |
| `aarch32/{cpu,events}.rs` and `aarch32/checkpoint/` | `aarch32/cpu/` |
| `aarch32/{instructions,vfp,jazelle,xscale,fp_admission,fp_traps}/`, `fp_controls.rs` and `short_vectors.rs` | Same names in `aarch32/execute/` |
| `aarch32/{mmu_v5,mmu_v6,tcm}.rs` | `aarch32/memory/` |
| `aarch32/{cp15,dcc}.rs` | `aarch32/system/` |
| `cortex_m/state.rs`, `exec/`, `exception.rs`, `nvic/` and `{scb,systick}.rs` | `cortex_m/cpu/state.rs`, `execute/`, `exception/mod.rs`, `exception/nvic/` and `system/` |

Operations that AArch32 and AArch64 share stay in `simd/`, because
`rax::isa::arm::common` already names the model's shared definitions. Arm and
Thumb share one executor, so there is no separate Thumb directory.

Native execution is grouped in `aarch64/jit/`. The former `cpu/jit_*.rs` files
lost their prefix there. `slice_jit.rs`, `pauth_jit.rs` and `pauth_user_jit.rs`
are `jit/{slice,pauth,pauth_user}.rs`, `native_admission.rs` and
`native_execution.rs` are `jit/{admission,execution}.rs`, and `bounded_jit.rs`
is `jit/bounded/mod.rs`. A filter such as `cpu::bounded_jit::` is now
`aarch64::jit::bounded::`.

The AArch32 CPU, CP15, MMUs, Jazelle, XScale and instruction handlers
moved from `src/isa/arm/aarch32/` to `crates/isa/arm/src/aarch32/`.
Floating-point access checks live in `execute/fp_admission/` and trap handling in
`execute/fp_traps/`. The former `instructions/misc.rs` is now
`execute/instructions/execution.rs`. The ARM926, Jazelle and XScale tests that
use `Aarch32Vcpu` moved from `src/isa/arm/aarch32/` to
`crates/isa/arm/src/aarch32/adapter/tests/`. The two Jazelle tests of the
user-mode CPU are in `crates/user/cpu/src/aarch32/tests.rs`.

The AArch32 and Cortex-M `VCpu` adapters were in
`crates/backend/emulator/src/arm/{aarch32,cortex_m}/` between those moves. The
default `vcpu` feature of `rax-isa-arm` includes them. A test filter such as
`-p rax-backend-emulator --lib arm::cortex_m` is now
`-p rax-isa-arm --lib cortex_m::adapter`.

The AArch32 VFP implementation moved from `src/isa/arm/aarch32/vfp.rs`
and its sibling `vfp/` directory to `crates/isa/arm/src/aarch32/execute/vfp/`.
The register state in the former crate file `vfp.rs` is now
`crates/isa/arm/model/src/common/vfp.rs`, because Cortex-M shares it. Integer NEON helpers
live in `vfp/neon.rs`, with register and arithmetic tests in `vfp/tests.rs`.
The original Rust module re-exports the complete VFP interface.
Run `cargo test --locked -p rax-isa-arm` for the standalone CPU tests.

The following paths were relative to `src/isa/arm/aarch64/cpu/math/`.
Their destinations are relative to `crates/isa/arm/src/aarch64/execute/math/`.

| Old path | New path |
|---|---|
| `crypto.rs`, S-boxes in `mod.rs` and polynomial multiplication in `misc.rs` | `crates/isa/arm/src/simd/crypto.rs` |
| BF16 conversion and dot-product helpers in `bf16.rs` and `fp.rs` | `crates/isa/arm/src/simd/bfloat16.rs` |
| Remaining `fp.rs` operations | `fp/{conversion,classification,status,arithmetic,estimates,scaling,half}.rs` |
| `fp_trap_status.rs` | `fp/trap_status.rs` |
| Remaining `misc.rs` helpers | `integer.rs` |

Historical qualification records retain the original paths and source hashes.

## RISC-V

Model paths below are relative to `crates/isa/riscv/model/src/`. The hart
moved from `src/isa/riscv/cpu/` to `crates/isa/riscv/src/cpu/`, with
`state_transfer_tests.rs` now in `state_transfer/tests.rs`. The public
imports under `rax::isa::riscv` are unchanged.

The native entry point moved from `src/smir/lower/runtime/mod.rs` to
`crates/smir/src/runtime/riscv.rs`. `ExecMem` delegates to it.
The bounded checkpoint decoders moved from
`crates/devices/src/support/checkpoint_serde.rs` to
`crates/core/src/checkpoint_serde.rs`.

| Former path under `src/isa/riscv/` | Current location |
|---|---|
| `mod.rs` ISA and register definitions | Model `isa.rs`, re-exported by the crate root |
| `cpu.rs` configuration, privileges, traps and exit reasons | Model `config.rs` and `privilege.rs` |
| `decode.rs` and `decode/` | Model `decode/` with instruction types in `instruction.rs` and unit tests in `word/tests.rs` |
| `float.rs`, `memory.rs` and children | Model `float/` and `memory/`, with scalar FP evaluation in `float/scalar.rs` |
| `compressed.rs`, `crypto.rs`, `csr.rs`, `disasm.rs` | Same filenames in the model |
| `cpu/vector.rs` and `cpu/vector_*.rs` | Model `vector/` by operation family, with hart integration in `execute/vector/mod.rs` and tests in `execute/vector/tests/` |
| Other `cpu.rs` code | `cpu/mod.rs` and the modules below |

Inside the CPU crate, sources are grouped by responsibility. The public paths
`cpu`, `cpu::checkpoint` and `memory` keep their items.

| Former path under `crates/isa/riscv/src/cpu/` | Current path under `crates/isa/riscv/src/` |
|---|---|
| `execution.rs` | `cpu/stepping.rs` |
| `dispatch.rs` | `execute/mod.rs`, with Andes and T-Head instructions in `execute/vendor.rs` and privileged ones in `exception/privileged/` |
| `{integer,floating_point,fp_moves}.rs` and `atomics/` | Same names in `execute/` |
| `csr_ops.rs` | `execute/csr.rs` |
| `vector.rs` and `vector_tests/` | `execute/vector/{mod.rs,tests/}` |
| `sv39.rs`, `translated_access.rs` and `sv39_tests.rs` | `memory/{sv39,access,tests}.rs` |
| Trap entry in `mod.rs` and `interrupts.rs` | `exception/{mod,interrupts}.rs` |
| `privileged_admission_tests.rs` | `exception/privileged/tests.rs`, which also takes the privileged tests from `csr_ops.rs` and `tests.rs` |
| `tests.rs` | `execute/tests.rs`, with the trap tests in `exception/mod.rs` and the warm reset in `cpu/mod.rs` |
| `jit/` | `jit/` |

Test filters follow the paths, so `cpu::jit::` is now `jit::` and most of
`cpu::tests::` is `execute::tests::`.

The SMIR adapter moved from `src/smir/interpret/mod.rs` to `crates/smir/interpreter/src/interpret/riscv_vector.rs`.

## Hexagon

The Comet timer moved from `crates/devices/src/timer/comet_timer.rs` to
`crates/devices/hexagon/src/comet_timer.rs`. The former `soc/hexagon/` modules
now live under `crates/devices/hexagon/src/subsystem/`. The UART and debug
MMIO constants moved from `interconnect/map.rs` to the new crate root.
The original device imports remain available.

The following paths were relative to `src/isa/hexagon/`. Model paths are
relative to `crates/isa/hexagon/model/src/`.

| Former path | Model path |
|---|---|
| `decode.rs`, `decode/packet.rs`, `opcode.rs` | `decode/mod.rs`, `decode/packet/mod.rs`, `opcode/mod.rs` |
| `hardware.rs`, `hardware/{icache,tlb}.rs`, `dma.rs` | `hardware/mod.rs`, `hardware/{icache,tlb}/mod.rs`, `dma/mod.rs` |
| Other files in `decode/`, `opcode/`, `dma/`, `hardware/`, `hvm/`, `fp/` and `generated/` | Same relative paths |
| `clocks.rs`, `counters.rs`, `indexed.rs`, `memory_access.rs`, `status.rs`, `trace.rs` | Same filenames |

Direct instruction handlers moved from `src/isa/hexagon/semantics/` to
`crates/isa/hexagon/src/execute/semantics/`. Scalar filenames are unchanged except
for `extra.rs` and `extra2.rs`. Their handlers moved to `alu.rs`, `alu_pred.rs`,
`compare.rs` and `vecalu.rs`, and CABAC decoding is in `cabac.rs`.
The HVX dispatcher lives in `hvx/mod.rs` and former `hvx_<group>.rs` files
are now `hvx/<group>.rs`. The former `hvx_misc.rs` is `hvx/transfers.rs`.

The CPU moved to `crates/isa/hexagon/src/cpu/`. Paths below are relative
to the old Hexagon directory and the new CPU directory respectively.

| Old path | New path |
|---|---|
| `cpu.rs` | `mod.rs` |
| `cpu_vcpu.rs`, `cpu_vcpu_tests.rs` | `vcpu/mod.rs`, `vcpu/tests.rs` |
| `cpu/transaction.rs` | `transaction/mod.rs` |
| `cpu/checkpoint.rs` | `transaction/checkpoint/mod.rs` |
| `cpu/checkpoint_{bus,dma,hardware,tests}.rs` | `transaction/checkpoint/{bus,dma_envelope,monitor,tests}.rs` |
| `cpu/{cluster,debugger,dma,hardware}.rs` | Same filenames |

The other sources of the crate are grouped by responsibility. The semantics
handlers were in `crates/isa/hexagon/src/semantics/` before that, and
`rax_isa_hexagon::semantics` still names them. A test filter such as
`semantics::hvx::` matches both layouts.

| Former path under `crates/isa/hexagon/src/cpu/` | Current path under `crates/isa/hexagon/src/` |
|---|---|
| `execute.rs` | `execute/mod.rs` |
| `{copy,destinations,predicates}.rs` | Same names in `execute/` |
| `{mapping,alignment,atomic,indexed}.rs` | Same names in `memory/` |
| Guest memory access and addressing modes in `mod.rs` | `memory/{mod,addressing}.rs` |
| `events.rs` | `exception/mod.rs` |
| `jit/` | `jit/` |

Run `cargo test -p rax-isa-hexagon` for interpreter and checkpoint tests.
Add `--features debug,smir-jit` to exercise the optional configuration.
The public
configuration imports for `Endianness` and `HexagonIsa` now refer to
`crates/core/src/guest.rs`.

## x86-64 instruction model

Paths in the right column are relative to `crates/isa/x86_64/model/src/`.

| Original under `src/isa/x86_64/` | Current |
|---|---|
| `apx.rs`, `flags.rs`, `identity.rs` | Same filenames in the model |
| MXCSR constraints in `mod.rs` | `lib.rs` |
| `execute/crypto/` and `execute/simd/pcmpxstrx.rs` | `crypto/` and `simd/pcmpxstrx.rs`. SHA operand reads stay in the CPU. |
| Register and descriptor validation in `execute/system/` and `execute/control/far.rs` | `system/` and `control/far.rs` with direct CPU effects left in the original modules |

`OpWidth` and `MemWidth` moved from `src/smir/ir/types.rs` to
`crates/core/src/width.rs`. Their original SMIR imports remain available.

The host control code in `src/host/x86_estimate.rs` and duplicated SSE and VEX
helpers moved to `crates/isa/x86_64/model/src/simd/estimate.rs`. Within
`crates/isa/x86_64/src/decode/dispatch/vex/`, the former `misc.rs` handlers now
live in `mask_moves.rs`, `estimate.rs`, `state.rs`, `horizontal.rs`,
`compare.rs` and `opmask.rs`.

## x86-64 decoding

| Former location under `src/isa/x86_64/` | Current location under `crates/isa/x86_64/src/decode/` |
|---|---|
| Prefix parsing and LOCK validation in `decode/mod.rs` | `mod.rs` |
| Instruction context in `cpu/mod.rs` and deferred faults in `cpu/fetch.rs` | `context.rs` |
| `decode/metadata.rs`, `decode/metadata_legacy.rs`, `decode/metadata_vex.rs` | `metadata/{mod,legacy,vex}.rs` |

The packed register operations formerly in `src/isa/x86_64/simd_native.rs`
now live in `crates/isa/x86_64/src/simd/`. Each operation family keeps
its host implementations and scalar fallback together. The test modules
cover dispatch, NEON comparisons and 256-bit registers.

The CPU and HVF share BMI1, BMI2, CRC32 and IMUL through
`crates/isa/x86_64/model/src/integer/` and half-precision conversions
through `crates/isa/x86_64/model/src/simd/f16c.rs`. These helpers previously
lived in `src/isa/x86_64/execute/`.

The x86-64 execution tree moved from `src/isa/x86_64/` to
`crates/isa/x86_64/src/`. The root module re-exports the CPU and public types.
Effective address decoding lives in `decode/address/`, virtual reads and writes
in `memory/access.rs`, and page faults in `memory/fault.rs`. Linear addresses,
the user GDT and extended state each have a module directory with tests.
The `execute/simd/avx512_*.rs` files are in `execute/simd/avx512/` without the
prefix. Operand and opmask access is in `avx512/operands.rs`, and VCOMPRESS and
VEXPAND are in `avx512/compress.rs`. The
`decode/dispatch/evex/apx_*.rs` files are in `decode/dispatch/evex/apx/` in the
same way, and `apx.rs` is its `mod.rs`. A test filter such as
`evex::apx_count_tests::` is now `evex::apx::count_tests::`.

Run `cargo test -p rax-isa-x86_64` for direct execution and add
`--features smir-jit,debug` for JIT and debugger coverage. The public
`rax::isa::x86_64::instruction_metadata` path remains available.

## VM execution and snapshots

The VM moved from the root package to `rax-vm`. All public `rax::vm`,
`rax::config`, `rax::machine` and `rax::debug` paths remain available.

| Former path under `src/` | Current path under `crates/vm/src/` |
|---|---|
| `vm/runtime/`, `vm/snapshot/`, `vm/memory.rs` | Same names without `vm/` |
| `vm/vcpu/mod.rs` | `vcpu.rs` |
| `config/`, `debug/`, `machine/` | Same names |
| `host/board.rs`, `host/board/ipc.rs` | Same names |
| `create` in `backend/mod.rs` | `backend.rs` |
| Host thread policy in `smir/lower/aarch64/tso.rs` | `tso.rs` |
| `machine/arm/atags.rs` | `machine/common/atags.rs` |
| `machine/arm/{integratorcp,versatilepb}/` | `machine/arm/{integrator_cp,versatile_pb}/` with the old module names re-exported |

Run its tests with `cargo test -p rax-vm --features smir-jit,debug --lib` and
drop the `vm::` prefix from old test filters. Add the `kvm` or `hvf` feature
for native cases.

Paths below are relative to `crates/vm/src/`. Each directory follows its Rust
module name.

| Former path | Current path |
|---|---|
| `runtime.rs`, `snapshot.rs` | `runtime/mod.rs`, `snapshot/mod.rs` |
| Machine construction in `runtime.rs` | `runtime/construction.rs` |
| Console, PIT, PIC, local APIC and PCI bridge creation in `runtime.rs` | `machine/devices.rs` and the [`Machine` implementations](../architecture/machines.md#board-devices) |
| `runtime/clock.rs` | `runtime/timing.rs` |
| CPU starts, stops and platform power-off | `runtime/power.rs` |
| `runtime/{riscv_startup,pc_firmware}.rs` | `runtime/startup/{riscv,pc_firmware}.rs` |
| `runtime/{bus_owner,mmio,port_io,pci_state}.rs` | `runtime/devices/{bus_owner,mmio,port_io,pci}`; `runtime::pci_state` still resolves |
| Slots, BARs, ports, interrupt lines and BAR adapters of the optional PCI endpoints in `runtime/devices/` | `machine/x86_64/pc/pci/` |
| `PciDeviceCheckpoint` and `PciEndpointCheckpoint` in `runtime/devices/pci/mod.rs` | `snapshot/pci/mod.rs`, re-exported at the old path |
| `runtime/{lapic,pc_interrupts}.rs`, serial interrupts and interprocessor requests | `runtime/interrupts/{lapic,pc,serial,ipi}` |
| `runtime/checkpoint_{capture,restore,io}.rs`, `runtime/backend_transaction.rs` | `runtime/checkpoint/{capture,restore,io,publication}` |
| Base snapshot capture in `runtime.rs` | `runtime/checkpoint/base.rs` |
| `runtime/{debugger,debugger_control,debugger_memory}.rs` | `runtime/debugger/{mod,control,memory}` |
| `runtime/*_tests.rs`, `runtime/aarch64_*.rs`, `runtime/a32_*.rs` | `runtime/tests/`, one module per behavior or guest |
| Shared x86 test VM in `runtime/execution_tests.rs` | `runtime/tests/fixture.rs` |
| `tests/support/riscv_{startup,clint,plic_uart,supervisor_irq}.rs` | `machine/riscv/virt/programs/` |
| `snapshot/execution*.rs` | `snapshot/execution/` with deadline, EOI and IPI records |
| CPU coherence, Intel file owner and physical cache tests | `snapshot/{cpus,intel_bundle_tests,physical_memory}/` |

`rax_vm::{codec, error, sync, timing}` remain available as re-exports of
`rax-core`. Sources of `rax-vm` import the crates that define an item.

## Guest machines

The following paths are relative to `crates/vm/src/machine/`. The family modules
re-export their previous default boards. Existing board imports remain valid.

| Former path | Current path |
|---|---|
| `arm_virt.rs`, `atags.rs` | `arm/virt/mod.rs`, `common/atags.rs` |
| `arm926_boot.rs`, `arm926_platform.rs` | `arm/arm926/{boot,platform}.rs`. The ARM926 vCPU from `versatilepb/` and the platform traits moved again, to `crates/backend/emulator/src/arm/boards/arm926/`. Image loading, `Handoff` and reset state stay with the machine. |
| `gt_b2710.rs` and panel and GPIO modules | `arm/gt_b2710/`. The panel, GPIO and interrupt models moved again, to `crates/devices/src/soc/qsc6270/`. |
| `integratorcp/`, `versatilepb/`, `s3c64xx/`, `s5l8900/` | Same board names under `arm/`. S3C64xx and S5L8900 execution moved again, to `crates/backend/emulator/src/arm/boards/`, and each board's `runtime` path re-exports it. |
| `Armv7aVirtMachine` and `ARMV7A_*` in `arm_virt.rs` | `S3c64xxMachine` in `arm/s3c64xx/` and `S5l8900Machine` in `arm/s5l8900/`. `arm/virt/mod.rs` re-exports the S3C64xx board under the old names. |
| `RAX_MACHINE=gsc` image loading in `riscv/virt/mod.rs` | `GscMachine` in `riscv/gsc/` |
| `hexagon_baremetal.rs`, `hexagon_comet.rs` | `hexagon/baremetal/mod.rs`, `hexagon/comet.rs` |
| `gsc/`, `riscv_virt.rs` and `riscv_virt/` | `riscv/gsc/` and `riscv/virt/`. GSC execution moved again, to `crates/backend/emulator/src/riscv/boards/gsc/`, and `rax::machine::gsc::runtime` re-exports it. |
| `pc/` | `x86_64/pc/` |

## Linux KVM

The implementation moved from `src/backend/kvm/` to
`crates/backend/src/kvm/x86_64/`. `rax::backend::kvm` re-exports the VM,
backend, vCPU and file descriptor types. CPUID, APIC identity, I/O and
terminal state tests live beside their modules. Checkpoint ownership, wire
encoding and native device tests live under `checkpoint/owner/`. Pending I/O
and the open checkpoint cases are in `checkpoint/{io,backlog_tests}.rs`. The XSAVE
layout shared with HVF moved from `src/backend/hvf/x86_64/xsave/` to
`crates/backend/src/checkpoint/xsave/`.

`SnapshotBundle::kvm_image` replaces `CheckpointImage::from_checkpoint_bundle`.
It passes the saved records to `CheckpointImage::from_checkpoint_records`.

Run native tests with `cargo test -p rax-backend --features kvm --lib kvm:: --
--include-ignored --test-threads=1`. The KVM workflow selects native state and
checkpoint cases on a Linux host with `/dev/kvm`. On a CPU with different core
types, pin the run to one type, for example with `taskset`. CPUID leaf 4 varies
between core types and a checkpoint rejects the difference.

## Intel HVF

Intel VMX code moved from `src/backend/hvf/` to
`crates/backend/src/hvf/x86_64/`. The public `HvfBackend`, `HvfVm` and
`HvfVcpu` names remain available through `rax::backend::hvf`. Modules outside
`native/` build on every host without the macOS SDK.

| Former file under `src/backend/hvf/` | Current location under `crates/backend/src/hvf/` |
|---|---|
| Intel execution in `mod.rs` | `x86_64/native/mod.rs` and the groups below |
| `bindings.rs` | `x86_64/native/bindings.rs`, with status codes shared by both hosts in `common/status.rs` |
| `rosetta.rs`, `native_deadline.rs` | `common/{rosetta,deadline}.rs` |
| `intel_context_format.rs` and context tests | `x86_64/context/mod.rs` and `x86_64/context/tests/` |
| `intel_fp.rs`, `intel_cpuid_profile.rs`, `intel_mask_policy.rs` | `x86_64/native/registers/fp/{mod,fingerprint,mask_policy}.rs` |
| `intel_xsave.rs` and its tests | `crates/backend/src/checkpoint/xsave/` |
| `intel_io.rs`, `port_io.rs` | `x86_64/io/{mod,port_io}.rs` |
| `guest_translation.rs` | `rax_model_x86_64::inspection` in `crates/isa/x86_64/model/src/inspection.rs`. The old module was private to the crate and has no public alias. |
| `mmio.rs` and `mmio/` | `x86_64/io/mmio/`, including `rmw/{mod,shift,double_shift}.rs` |
| Register identifiers and the public state projection | `x86_64/{registers,projection}.rs` |
| Other `intel_*.rs` files and VMX helpers | One of the `x86_64/native/` groups below, without `intel_` |

`native/mod.rs` declares `HvfBackend`, `HvfVm` and `HvfVcpu`. `bindings.rs`,
`clock.rs`, `topology.rs` and `vm.rs` stay beside it. The groups are:

| Group in `x86_64/native/` | Files |
|---|---|
| `execution/` | Entry, exit dispatch, retirement, stepping, breakpoints, the CPU worker and its owner. `device_io.rs` completes port I/O and MMIO and `advance.rs` moves the guest IP. |
| `registers/` | State conversion, VMX controls, intercepts, MSRs, XSETBV, APIC identity and `fp/` |
| `memory/` | `layout.rs` (was `memory_layout.rs`), `registration.rs` (`native_memory.rs`), `debug.rs` (`debug_memory.rs`) and MMIO planning in `mmio.rs` |
| `interrupts/` | Delivery, event injection, interrupt shadow and window, CR8 and task priority |
| `checkpoint/` | `cpu.rs` (was `checkpoint.rs`) and `vm.rs` (`vm_checkpoint.rs`) |

Run the portable checkpoint, power and deadline tests with
`cargo test -p rax-backend --features guest-x86_64,guest-arm --lib hvf::`. The
`hvf_*` integration tests call `rax_backend::hvf::x86_64::io` and compile the
native policy files against a substitute SDK.

## Apple Silicon HVF

`src/backend/hvf/arm64.rs` moved to
`crates/backend/src/hvf/aarch64/native/mod.rs`. Sibling `arm64_*.rs` files
moved below it without the prefix: `run`, `worker`, `slice` and `psci` into
`execution/`, `state` and `stack` into `registers/`, `mmio` into `memory/`, and
`checkpoint`, `checkpoint_api`, `restore` and `vm_checkpoint` into
`checkpoint/{capture,api,restore,vm}.rs`. RAM registration, data aborts and
register access from the old `arm64.rs` are in `memory/{registration,data_abort}.rs`
and `registers/access.rs`. The portable checkpoint format, legacy
decoder and pending output live in `aarch64/context/`. PSCI power state and its
tests live in `aarch64/power/`. Both remain available on hosts without HVF. The Rust path `rax::backend::hvf::arm64` remains an alias.

## x86-64 CPU

Paths below are relative to `crates/isa/x86_64/src/`. The public CPU type remains
`rax::isa::x86_64::X86_64Vcpu`.

| Original | Current |
|---|---|
| `cpu.rs` | `cpu/mod.rs` for state, with dispatch, lazy flags, registers, memory access, stack, port I/O and segments in sibling modules |
| `cpu_fetch.rs`, `cpu_step.rs`, `cpu_run.rs` | `cpu/fetch.rs`, `cpu/stepping.rs`, `cpu/run_loop.rs` |
| `cpu_context.rs` and `cpu_context/` | `cpu/checkpoint/` |
| `cpu_vcpu.rs`, `cpu_startup.rs`, `cpu_vcpu_tests.rs` | `cpu/vcpu_impl/{mod,startup,tests}.rs` |
| `cpu_jit_*.rs` | `cpu/jit/` with sampling and admission in `admission.rs`, region exits in `frontier.rs`, compilation in `compile.rs`, native entry in `execution.rs`, interpreter fallback in `fallback.rs`, bail logs, crash reports and dumps in `diagnostics.rs`, region state in `state/` and verification in `verify/` |
| `cpu_jit_*.rs` callbacks | `cpu/jit/memory/` for loads, stores, atomics, vectors, strings and other memory operands, `cpu/jit/control_transfer/` for calls and far transfers, and `cpu/jit/system/` for system instructions |
| `cpu_invlpg.rs`, `cpu_descriptor_table.rs` | Native callbacks in `cpu/jit/system/`, direct operand access in `execute/system/{invpcid,descriptor_table}.rs` |
| Code cache invalidation in `cpu.rs` and `cpu_invlpg.rs` | `cpu/invalidation.rs`, which also builds without `smir-jit` |
| `cpu_jit_*_tests.rs` | `cpu/jit/tests/` except paging, verification and segment-load faults, which stay with their owning modules |
| Other `cpu_*.rs` | `cpu/` without the repeated prefix |

Run `cargo test -p rax-isa-x86_64 --features smir-jit --lib cpu:: -- --test-threads=1`
for both tiers. Use the filter `cpu::jit::` for native execution alone.

## SMIR representation

| Previous location | Current location |
|---|---|
| `src/smir/ir/mod.rs` | `crates/smir/src/ir/{function,block,tests}.rs`. The execution context is in `crates/smir/interpreter/src/context/`. Compatibility exports stay in the root. |
| `src/smir/ir/{arm_instruction,x86_retirement}.rs` | `crates/smir/src/ir/`. Tests that use native lowerers are in `tests/suites/smir/components/ir/x86_retirement.rs`. |
| `src/smir/ir/x86_native_replay{.rs,/}` | `crates/smir/src/ir/x86_native_replay/`, with `classifiers/` and `tests/` divided into `evex/`, `vex/`, `legacy/` and `multi_encoding/` |
| `src/smir/ir/{call,flags,trap,types}.rs` | `crates/smir/src/ir/` |
| `src/smir/ir/ops.rs` | `crates/smir/src/ir/ops/mod.rs` for `SmirOp`, `kind.rs` for `OpKind` and `tests.rs` for operation tests |
| `src/smir/ir/ops/` | `crates/smir/src/ir/ops/` |
| `src/smir/optimize/{hexagon_packets,scalar_metadata,sources,vector_sources}.rs` | `crates/smir/src/ir/ops/` |

The root re-exports these types through `rax::smir` and `rax::smir::ir`.
Run `cargo test -p rax-smir` for operation metadata and flag tests.

The existing `OpKind` declaration still exceeds the file size limit in
`kind.rs`. Its variants and their order remain intact for downstream pattern
matches. The tests, source analysis and operation helpers live in sibling files.

## SMIR memory and lifting

| Previous location | Current location |
|---|---|
| `src/smir/ir/{memory,endian_atomic,packet_memory,shared_ram}.rs` | `crates/smir/src/ir/memory/` |
| Register files and execution exits in `src/smir/ir/context.rs` | `crates/smir/src/ir/context/` |
| `src/smir/interpret/` | `crates/smir/interpreter/src/interpret/`, with CPU and native comparisons in `tests/suites/smir/components/interpret/` |
| Interpreter `x87.rs`, `simd.rs`, `hexagon_packets.rs` | `x87/`, `simd/`, `hexagon_packets/` |
| Interpreter `ops/fp.rs`, `ops/simd.rs` | `ops/fp/`, `ops/simd/` |
| Execution context and architecture dispatch in `src/smir/ir/context.rs` | `crates/smir/interpreter/src/context/mod.rs` and `hexagon.rs` |
| `src/smir/ir/aarch64_state.rs` | `crates/smir/src/ir/context/aarch64.rs` |
| Shared interfaces in `src/smir/lift/mod.rs` | `crates/smir/src/lift/mod.rs` |

The old `misc.rs` and numbered test files under `interpret/tests/` are now
grouped by operation within the existing scalar, SIMD, EVEX and x87 suites.
Run `cargo test -p rax-smir-interpreter` for the portable tests and
`cargo test --test smir_components interpret::` for CPU and native comparisons.
The public imports under `rax::smir::interpret` are unchanged.

The interpreter does not link any CPU crate. One public field changed its type
to allow that. `HexagonRegState::core` holds `rax_model_hexagon::HexagonCore`,
the processor state that both execution paths share. The handle that creates
CPUs, `rax::isa::hexagon::HexagonCore`, converts into it. Replace
`thread.core = Some(core)` with `thread.core = Some(core.into())`.

## SMIR optimizer

Optimization passes and unit tests moved from `src/smir/optimize/` to
`crates/smir/src/optimize/`. The shared map and set types now live in
`crates/smir/src/hash.rs`. Both `rax::smir::optimize` and `rax::smir::opt`
retain their public paths. Run `cargo test -p rax-smir optimize::` for pass
tests and `cargo test --test smir_components optimize::` for execution parity.

## SMIR component tests

Tests that compare lifted, optimized or native code with a direct CPU build one
root target, `smir_components`, from
[`tests/suites/smir/components/`](../../tests/suites/smir/components/main.rs).
Tests that need only one engine crate live beside it.

| Former module in the root library | Current target and filter |
|---|---|
| `smir::ir::x86_native_replay_tests::` | `rax-smir`, `ir::x86_native_replay::tests::` |
| `smir::ir::aarch64_state_tests::`, `smir::ir::x86_retirement_tests::` | `smir_components`, `ir::aarch64_state::` and `ir::x86_retirement::` |
| `smir::interpret::tests::` | `smir_components`, `interpret::` |
| `smir::lift::x86_64::tests::` | `smir_components`, `lift::x86_64::` |
| `smir::lift::{armv5,riscv,hexagon}_tests::` | `smir_components`, `lift::armv5::`, `lift::riscv::` and `lift::hexagon::` |
| `smir::optimize::tests::conditional_liveness::` | `smir_components`, `optimize::` |
| Other `smir::optimize::tests::` | `rax-smir`, `optimize::tests::x86_64::` |
| `smir::lower::aarch64::tests::`, `smir::lower::validation::tests::` | `smir_components`, `lower::aarch64::` and `lower::validation::tests::` |
| `smir::lower::cross::aarch64_guest_to_x86_64_host::tests::` | `smir_components`, `lower::cross::aarch64_to_x86_64::` |
| `smir::lower::cross::aarch32_guest_to_x86_64_host::tests::` | `rax-smir`, `lower::cross::arm::aarch32::x86_64::tests::native_execution::` |

The target needs the `vm` feature. Each module selects the guests it uses, and
native execution needs `smir-jit`.

## Compare inventories

Run these commands at both revisions using the same Rust toolchain, host
and features. The inventory tool emits sorted JSON on standard output.

```sh
python3 tools/ci/structure/inventory.py targets
python3 tools/ci/structure/inventory.py interfaces
python3 tools/ci/structure/inventory.py interfaces HEAD
python3 tools/ci/structure/inventory.py sources
python3 tools/ci/structure/inventory.py sources HEAD
python3 tools/ci/structure/inventory.py tests
python3 tools/ci/structure/inventory.py tests --features all-guests,all-personalities,x86_64-suite,smir-jit
cargo test --locked --test isa_oracle
```

At `864f6013`, all 89 C declarations and 19 Make targets with their
prerequisites matched the initial reference. The root retained all 120
integration target names, four binaries and eight examples. The default
member set contained `rax` and 32 engine packages. Only `rax-capi`
required separate selection.

The source inventory reads committed Git blobs in the directories named under
[structural checks](#structural-checks), including generated implementations.
The initial 5,444 Rust files in `src`, `crates` and `capi/src` include 476
candidates for review, of which 87 reach 2,000 lines or 150,000 bytes. Counts
include path overrides and fragment names. Review generated input provenance
before classifying a file as handwritten debt.

Compare package features and required features
alongside the targets. The test inventory builds the default members and
lists all and ignored libtest names per binary. An explicit feature list
disables defaults. Run doctests separately. Listing a case cannot establish
runtime coverage. Check execution and skip counts in the owning
[workflow](../../.github/workflows/README.md).

## Compatibility evidence

| Surface | Baseline and comparison |
|---|---|
| Rust | Compare public rustdoc JSON from the same nightly toolchain and compile the [import fixture](../../tests/suites/api/public_imports.rs). |
| SDK | Compare exported symbols against [rax.h](../../capi/include/rax.h), run the ABI consumers and examples with `make -C capi test`, and test the SDK package separately. |
| CLI and Make | Compare each binary's help and exit behavior and retain the targets and prerequisites of the [Makefile](../../Makefile). |
| Checkpoints | Preserve the order of the seven `CpuState` variants, context tags and [wire formats](checkpoint-format.md). Exercise old captures and rejected imports. |
| Fixtures | Compare Git blob IDs and modes across moves. Keep [generated corpus provenance](../../tests/generated/manifest.toml) with the consuming target. |

Build public Rust inventories from separate baseline and current checkouts
using the same nightly toolchain and target. Set `BASELINE` to the absolute
path of the clean baseline checkout. Use separate output directories so the
two sets of crate-local rustdoc IDs cannot mix.

```sh
flags="-Z unstable-options --output-format json"
RUSTDOCFLAGS="$flags" cargo +nightly doc --locked --lib --all-features --no-deps \
    --manifest-path "$BASELINE/Cargo.toml" --target-dir target/rax-api-before
RUSTDOCFLAGS="$flags" cargo +nightly doc --locked --lib --all-features --no-deps \
    --target-dir target/rax-api-after
python3 -B tools/ci/structure/public_api.py target/rax-api-after/doc \
    --baseline target/rax-api-before/doc
```

The comparison follows public aliases and glob imports into engine crates.
It reports removed names and changes to function signatures, fields and
trait implementations. Omit `--baseline` for the sorted inventory.
The inventory is target-specific. It cannot establish runtime behavior,
constant values or wire layout. Keep the executable compatibility tests.

Run `python3 -B tools/ci/structure/inventory.py cli target/debug` after
`cargo build --locked -p rax --bins`. Compare the JSON from both sets of
binaries for help, version and invalid-option output, including exit codes.

### Guest lifters

| Former path under `src/smir/lift/` | Current path under `crates/smir/src/lift/` |
|---|---|
| `x86_64/` implementation | `x86_64/` |
| `avx10.rs`, `avx10/` | `x86_64/avx10/` |
| `x86_64/simd/evex/fp.rs` | `x86_64/simd/evex/{fp,fp16}.rs` |
| `aarch32/`, `aarch64/`, `thumb.rs`, `thumb/` | `arm/{aarch32,aarch64,thumb}/` |
| `aarch64/misc.rs` | `arm/aarch64/{operands,flags,atomics}.rs` |
| `riscv/`, `ebpf/`, `hexagon/` | `riscv/`, `ebpf/`, `hexagon/` |
| `riscv/misc.rs` | `riscv/{decode,integer,floating_point,multiply_divide,compressed_dispatch}.rs` |

The public `rax::smir::lift` imports remain available. Run
`cargo test -p rax-smir lift::` for standalone tests. Armv5 and RISC-V
comparisons with direct execution are in
`tests/suites/smir/components/lift/{armv5,riscv}.rs` and run with
`cargo test --test smir_components lift::`.

Hexagon packet construction for scalar coverage lives in
`crates/smir/src/lift/hexagon/audit.rs`. The native audits moved from
`src/smir/lift/hexagon/audit/native.rs` and its submodules to
`tests/suites/smir/components/lift/hexagon/native/`. Run
`cargo test --test smir_components lift::hexagon:: -- --test-threads=1`
on an AArch64 or x86-64 host with `smir-jit` enabled.

The x86-64 decoder and snapshot tests live in
`crates/smir/src/lift/x86_64/decode_tests.rs`. Execution comparisons are in
`tests/suites/smir/components/lift/x86_64/`, grouped in `apx/`, `decode/`,
`evex/`, `legacy/`, `scalar/`, `system/`, `vex/`, `x87/` and `xop/`. The EVEX
mask tests are grouped by instruction family in place of `part1.rs` and
`part2.rs`. Both
`rax::smir::lift::avx10` and `rax::smir::lift::x86_64` remain available.

### Shared lowering contracts

| Former path under `src/smir/lower/` | Current path under `crates/smir/src/` |
|---|---|
| `aarch64_guest_regs.rs` | `abi/aarch64.rs` |
| RISC-V fast TLB and x86-64 offsets in `mod.rs` | `abi/riscv/mod.rs`, `abi/x86_64.rs` |
| Lowering interface, relocations and buffers in `mod.rs` | `lower/common.rs` |
| `regalloc.rs` | `lower/regalloc.rs` |

The root re-exports these types at `rax::smir::lower`. Run
`cargo test -p rax-smir` for layout, buffer and allocation checks.

### x86-64 emission

The instruction encoder moved from `src/smir/lower/x86_64/emitter.rs` to
`crates/smir/src/lower/x86_64/`. Address encoding, moves, arithmetic, shifts,
vector instructions and control flow have separate modules. The former
`emitter_ext.rs` is now `extensions.rs` in the same directory.
`rax::smir::lower::x86_64` continues to export `X86Emitter`, `X86Cond`
and `X86SegPrefix`. Run `cargo test -p rax-smir lower::x86_64` to check
instruction bytes without executing them.

The x86-64 host lowerer moved from `src/smir/lower/x86_64/` to
`crates/smir/x86_64/src/lower/`. The host admission checks from
`src/smir/lower/runtime/trampolines/` now live in
`crates/smir/x86_64/src/admission/`. The `jit_gate_tests/` suite moved with
them to `admission/tests/`. The checks are grouped by encoding in `evex/`,
`vex/` and `legacy/`, with `scalar/`, `vector/`, `clobber/` and `replay/`
beside them. `evex_alignr_memory_source.rs` is now `evex/alignr.rs`, and
the `vector_replay_features*` files are in `replay/`. The
`vector_memory_source/vex_*.rs` files are in `vector/memory_source/` without
the prefix. The tests use the same groups plus `gate/`, `flags/`, `memory/`
and `system/`, and split `evex/` and `vex/` into `memory/` and `replay/`. A
subprocess filter such as
`admission::tests::vex_fma3_replay::` is now
`admission::tests::vex::replay::fma3::`. The CPU dispatch diagnostic from
`src/isa/x86_64/cpu/jit/mod.rs` now lives beside the checks it describes
in `crates/smir/x86_64/src/admission/diagnostics.rs`. Run
`cargo test -p rax-smir-x86_64 --features smir-jit -- --test-threads=1`
for the standalone tests.

The x86-64 lowering methods from `src/smir/lower/x86_64/jit.rs` are now in
[`jit/`](../../crates/smir/x86_64/src/lower/jit/). Exits, vector memory operations,
read-modify-write sequences, conditional loads, division, bit operations
and stack transfers each have a module. The former `jit_*.rs` siblings moved
into the same directory without the repeated prefix.

The remaining lowering files use the same groups as the admission checks:
`evex/`, `vex/`, `legacy/`, `scalar/`, `vector/`, `system/` and
`state_backed/`. Shared emission, control flow and memory addressing stay in
`lower/`. The file names lose the group prefix and the `_memory_source` or
`_memory_destination` suffix, so `evex_expand_memory_source.rs` is
`evex/expand.rs` and `state_lea.rs` is `state_backed/lea.rs`. The VSIB lane
helpers used by both encodings are in `vector/vsib.rs`, and `misc.rs` is
`lowerer.rs`. The tests follow the same layout. `tests/misc.rs` is
`tests/encoding.rs`, and the numbered `tests/state/` files are `moves.rs`,
`shifts.rs` and `bits.rs` in `tests/state_backed/`.

### Native register state and caches

| Former path under `src/smir/lower/runtime/` | Current path under `crates/smir/src/` |
|---|---|
| AArch32 register and exit conversion in `mod.rs` | `abi/aarch32/mod.rs` |
| `x86_guest_regs.rs` | `abi/x86_64/registers.rs` |
| `x86_atomic_rmw.rs` | `abi/x86_64/atomic.rs` |
| `code_cache.rs` | `runtime/cache.rs` |
| x86-64 entry in `mod.rs` | `runtime/x86_64/mod.rs` |
| `x86_xmm_trampoline.rs` and `x86_ymm_trampoline.rs` | `runtime/x86_64/{xmm,ymm}.rs` |

The root runtime re-exports these types and preserves the `code_cache` module.

The register layout tests run with `cargo test -p rax-smir abi::`, which does
not need `jit` or an x86-64 or AArch64 host.

| Former test in `jit_gate_tests/` | Current module |
|---|---|
| `aarch64_guest_state_layout_matches_native_exit_offsets` | `abi::aarch64::tests::` |
| `x86_vector_guest_state_layout_matches_trampoline_offsets` | `abi::x86_64::tests::` |
| Offsets in `sse4a_state_detection_layout_and_o2_retention_are_exact` | `abi::x86_64::tests::x86_appended_state_layout_is_exact_and_zero_initialized` |

The x86-64 tests compare every field with a fixed byte offset. Admission tests
that check the slot of a single helper stay with the instruction that calls it.

### Executable memory

| Former path under `src/smir/lower/runtime/` | Current path under `crates/smir/src/runtime/executable_memory/` |
|---|---|
| `exec_mem.rs` | `mod.rs` |
| `exec_mem/windows.rs`, `exec_mem/windows/tests.rs` | `windows.rs`, `windows/tests.rs` |
| `exec_slab.rs` | `slab.rs` |

`ExecMem` moved from `src/smir/lower/runtime/mod.rs` to
`crates/smir/src/runtime/entry/mod.rs`. The re-export at
`rax::smir::lower::runtime::ExecMem` retains its public guest entry points
and explicit `Drop` implementation. Its `ExecutableMemory` field performs
the release once, after the outer destructor. Test the allocator separately with
`cargo test -p rax-smir --features jit executable_memory`.

### AArch64 host lowering

The host emitter moved to `crates/smir/src/lower/aarch64/`. The original
Rust imports stay available. Memory helper address encoding tests now run
in `rax-smir`. CPU comparisons are in
`tests/suites/smir/components/lower/aarch64/`, with arithmetic and logic tests
grouped by operation under `arithmetic/` and `logic/`.

| Former file under `src/smir/lower/aarch64/` | Current location under `crates/smir/src/lower/aarch64/` |
|---|---|
| `arithmetic.rs` | `integer/` groups addition, subtraction, multiplication, division and subword operations |
| `fp.rs` | Floating-point emission stays in `fp.rs`. Double shifts moved to `integer/double_shift.rs` and fused patterns to `fusion/sequences.rs` |
| `misc.rs` | `encoding/` holds construction, operands, addresses and condition flags. Operation handlers live under `integer/`, `memory/` and `simd/` |
| `vector_extra.rs` | `permute.rs`, with saturating arithmetic in `saturating.rs` and horizontal operations in `arithmetic_simd.rs` |

### Native admission

The original `trampolines/aarch64.rs` and `trampolines/aarch32_x86_64.rs`
checks now live in `crates/smir/src/runtime/admission/`. Cross-target
filenames list the guest first and host second. The same directory owns
`x86_64_to_aarch64/`, whose `nzcv.rs` holds the flag conversions. The `x86_64/`
subtree contains flag liveness and scalar admission rules previously in
`trampolines/{jit,misc,xchg}.rs`. Stack sequences live in
`crates/smir/x86_64/src/admission/scalar/stack.rs` alongside x86-64 host checks.

The admission tests for AArch64 hosts stay in
`crates/smir/x86_64/src/admission/tests/`. They call checks from `rax-smir`,
but use the same operand and gate helpers as the x86-64 tests in that crate.
The former `aarch64.rs` is split by guest and host, so its
`admission::tests::aarch64::` filter has three replacements.

| Tests | Current filter |
|---|---|
| AArch32 guests on AArch64 | `admission::tests::arm::aarch32_to_aarch64::` |
| AArch64 guests on AArch64 | `admission::tests::arm::aarch64::` |
| x86-64 guests on AArch64 | `admission::tests::x86_64_to_aarch64::` |

The AArch64 entry trampolines moved from `src/smir/lower/runtime/mod.rs`
to `crates/smir/src/runtime/aarch64/mod.rs`. The interpreter crate owns the
callbacks previously in `aarch64_pauth.rs` and `aarch64_x86_helpers.rs`
under `crates/smir/interpreter/src/runtime/{pauth,x86_64}.rs`.

The APX and TBM checks from `src/smir/lower/x86_64/require_{apx,tbm}.rs`
are now methods of `SmirOp` in `crates/smir/src/ir/ops/x86_feature_guards.rs`.

### Hexagon packet lowering

The packet compiler and its tests moved from `src/smir/lower/cross/hexagon/`
to `crates/smir/src/lower/cross/hexagon/`. The shared DECbin tables now live in
`crates/isa/hexagon/model/src/cabac.rs`.

| Contents of the former directory | Current path under `crates/smir/src/` |
|---|---|
| Fixed frame cells in `mod.rs` and `memory.rs` | `abi/hexagon/frame.rs` |
| Register transfer in `mod.rs` and `vectors.rs` | `abi/hexagon/{registers,vectors}.rs` |
| `controls.rs` with `PacketState` | `abi/hexagon/controls.rs` |
| Packet entry point in `mod.rs` | `runtime/hexagon.rs` |

Temporaries and vector spans are allocated for each packet and stay in the
lowerer, which re-exports `PacketState`. Run
`cargo test -p rax-smir --features jit lower::cross::hexagon` on AArch64 or
x86-64 to exercise the packet compiler. The frame and transfer tests run on any
host with `cargo test -p rax-smir abi::hexagon`.

### RISC-V cross-lowering

| Former path under `src/smir/lower/` | Current path under `crates/smir/src/` |
|---|---|
| `cross/riscv_guest_to_aarch64_host.rs` | `lower/cross/riscv/aarch64/` |
| `cross/riscv_guest_to_x86_64_host.rs` | `lower/cross/riscv/x86_64/` |
| `cross/riscv_x86_64_abi.rs` | `abi/riscv/helpers.rs` |
| RISC-V registers and callback results in `runtime/mod.rs` | `abi/riscv/registers.rs` |

The previous Rust modules remain available through `rax::smir::lower`.
Both targets use the region compiler in `lower/cross/riscv/engine/`, and
their directories hold the host assemblers. Run `cargo test -p rax-smir abi::riscv` for
layout checks. Use `--test riscv_smir_aarch64_jit` on AArch64 or
`--test riscv_smir_x86_jit` on x86-64 with `cargo test -p rax` for
native execution.

### Arm guest lowering for x86-64

| Former path under `src/smir/lower/` | Current path under `crates/smir/src/` |
|---|---|
| `cross/aarch32_guest_to_x86_64_host/` | `lower/cross/arm/aarch32/x86_64/` |
| `cross/aarch64_guest_to_x86_64_host/` | `lower/cross/arm/aarch64/x86_64/` |
| `cross/aarch64_x86_abi.rs` | `abi/aarch64/x86_64.rs` |
| `Aarch32NativeSlice` and `Aarch64NativeSlice` in the lowerers' `slice.rs` | `abi/aarch32/mod.rs` and `abi/aarch64/slice.rs`, re-exported by the lowerers |
| Host call emission in `x86_64/helper_abi.rs` | `lower/x86_64/helper_abi.rs` |

The root modules retain their Rust exports and tests that call the runtime.
The host callback emitter handles both System V and Windows calling conventions.
Linux x86-64 builds with JIT support propagate errors from both branch targets
when lowering an AArch64 instruction slice.

## Shared user-mode services

| Former path under `src/` | Current path |
|---|---|
| `user/linux/` | `crates/user/linux/src/`. Run `cargo test -p rax-user-linux` for library tests. Tests from `src/tests/` are grouped in `embedding/`, `filesystem/`, `io/`, `ipc/`, `memory/`, `network/`, `processes/`, `scheduling/` and `tracing/`. The `user_linux` integration target stays in the root package. |
| `user/linux/fs/`, `user/linux/sched.rs`, `user/linux/gdb.rs` | `crates/user/linux/src/{filesystem/,scheduling.rs,debug.rs}` |
| `user/linux/process/mm/` | `crates/user/linux/src/memory/` |
| `user/linux/{timers,posix_timers}.rs` | `crates/user/linux/src/time/{interval_timers,posix_timers}.rs` |
| `user/mm/process_lease*`, `user/mm/process_owner*` | `crates/user/linux/src/memory/{lease,owner}/` |
| `user/darwin/` | `crates/user/darwin/src/` including process control and GDB. The `remote_mach_*.rs` files are grouped in `syscall/bsd/ptrace/remote_mach/`, with callback installation, receipt and replies in `callback/`. The test modules of `process/` are grouped in `src/tests/` under `filesystem/`, `io/`, `memory/`, `processes/`, `scheduling/` and `tracing/`, with the shared fixtures in `harness.rs`. Run `cargo test -p rax-user-darwin` for the library and `cargo test -p rax --test user_darwin` for integration. |
| `user/darwin/{vfs,vm,gdb}.rs` | `crates/user/darwin/src/{filesystem,memory,debug}.rs` |
| `user/darwin/process/embedding.rs` and the thread scheduler in `user/darwin/process/mod.rs` | `crates/user/darwin/src/embedding.rs` and `crates/user/darwin/src/scheduling/` |
| `user/{darwin,linux}/abi/` | `crates/user/{darwin,linux}/src/abi/`, with Linux compatibility tests in `compat/tests.rs` |
| `user/windows/` | `crates/user/windows/src/`. Module roots use `mod.rs` when they have children. Run `cargo test -p rax-user-windows --lib` and omit `user::windows::` from test filters. The native service tests are grouped under `scheduling/tests/` in `configuration/`, `files/`, `graphics/`, `machine/`, `notifications/`, `object_manager/`, `ports/`, `processes/`, `security/`, `synchronization/`, `threads/`, `timers/` and `virtual_memory/`. The shared fixtures stay in `services_tests/`. Archived evidence uses the paths and names at capture time. |
| `user/windows/layout.rs`, `WinArch` in `user/windows/arch.rs` | `crates/user/windows/src/abi/{layout,arch}.rs` |
| `user/windows/fs/`, `user/windows/gdb.rs` | `crates/user/windows/src/{filesystem/,debug.rs}` |
| `user/windows/process/{sched/,parallel.rs}` | `crates/user/windows/src/scheduling/`. Test filters start with `scheduling::tests::`. |
| `user/windows/system_time.rs`, `user/windows/performance_clock/` | `crates/user/windows/src/time/{system.rs,performance/}` |
| `WindowsConfig::embedded` in `user/windows/process/mod.rs` | `crates/user/windows/src/embedding/` |
| `Isa` in `user/cpu/mod.rs` | `crates/user/core/src/isa.rs` |
| `user/cpu/` adapters | `crates/user/cpu/src/` with `arm/` renamed to `aarch32/` and cross-adapter tests in `tests/`. Public aliases stay in the root package. The rebinding tests that need a Linux process are in `crates/user/linux/src/tests/processes/cpu_rebinding.rs`. |
| `user/debug/gdb.rs` | Server in `crates/user/cpu/src/debug/server.rs` and target XML in `target_description.rs`, beside the register packets and the target trait. Process control is in each personality's `debug.rs`. |
| Page sources in `user/mm/backing.rs` | `crates/user/core/src/mm/source.rs` |
| `user/mm/{mapped_file,windows_file,windows_identity}.rs` | Same filenames in `crates/user/core/src/mm/`. |
| `user/mm/` address spaces, frame arenas, page tables and shared mappings | `crates/user/core/src/mm/`. Tests that run a CPU on them are in `crates/user/cpu/src/tests/address_space.rs`. |
| `user/test_fork.rs`, `user/supplied_fs/test_backing.rs` | `crates/user/core/src/test_support/{fork,backing}.rs` |
| `user/supplied_fs.rs`, `user/supplied_fs/` | `crates/user/core/src/supplied_fs/` with filesystem errors in `error.rs` and quota tests in `workspace/tests.rs`. The root module preserves existing imports. |
| `user/image/{elf,macho,pe}/` | `crates/user/core/src/image/{elf,macho,pe}/`. ELF types and field decoding are in `crates/elf/src/`, which the machine loaders share. The Linux admission rules stay in `image/elf/`, and existing imports remain available. |
| `user/readiness.rs`, `user/readiness/darwin_poll.rs` | `crates/user/core/src/readiness/` with Unix, Windows and unsupported-host modules |
| `user/clock.rs`, `user/clock/darwin.rs` | `crates/user/core/src/clock/{mod,darwin}.rs` |
| `user/{console,entropy,sched,trace}.rs` | Same filenames in `crates/user/core/src/` |
| Worker count and guard in `user/linux/syscall/child/fork_server.rs` | `crates/user/core/src/fork.rs` |
| `ThreadingMode` in `config/kinds.rs` | `crates/core/src/guest.rs` |

The readiness tests are in `crates/user/core/src/readiness/tests.rs`. Run
`cargo test -p rax-user-core readiness::`. The former root filters
`user::cpu::tests::` and `user::mm::cpu_tests::` are now `tests::` and
`tests::address_space::` in `rax-user-cpu`. The former `process_space::` tests
are `tests::processes::cpu_rebinding::` in `rax-user-linux`.

PE tests now live under `image/pe/tests/`. The `audit_tests.rs`,
`hybrid_tests.rs` and `mapped_tests.rs` files became `audit.rs`, `hybrid.rs`
and `mapped.rs` beside `mod.rs`.

Existing Rust imports remain available, including `fs`, `sched`, `timers`,
`posix_timers`, `vfs` and `vm` for the renamed personality modules and
`rax::user::debug` for the GDB server. Run `cargo test -p rax-user-core`
for shared service tests and `cargo test -p rax --test concurrency_user_parallel`
for scheduling with guest address spaces.

The [Windows library workflow](../../.github/workflows/windows-userland-library.yml)
records the entire `rax-user-windows` test binary independently of the VM.
The file-section adapter imports `CompareObjectHandles` directly from
`api-ms-win-core-handle-l1-1-0.dll`. The isolated Windows test binary
must link and run without relying on libraries pulled in by the root.

## Static oracle

`src/oracle/` moved to [`crates/oracle/src/`](../../crates/oracle/src/), with
`mod.rs` as `lib.rs` and `x86_legacy_tests.rs` as `x86_legacy/tests.rs`.
`rax::oracle` and `rax::isa_oracle` remain available. Run
`cargo test -p rax-oracle` and `cargo test -p rax --test isa_oracle`.

The guest decoders are optional within the model crates, SMIR and the oracle.
These files moved so each guest can be compiled out as a unit.

| Previous path | Current path |
|---|---|
| `crates/isa/riscv/model/src/decode/{atomic,hypervisor,op_imm,zfa_moves,tests}.rs` | `decode/word/` |
| 32-bit decoder in `crates/isa/riscv/model/src/decode/mod.rs` | `decode/word/mod.rs` |
| Instruction types in `crates/isa/hexagon/model/src/decode/mod.rs` | `decode/instruction.rs` |
| x86 decoding in `crates/oracle/src/lib.rs` | `x86.rs` |
| RISC-V decoding in `crates/oracle/src/lib.rs` | `riscv.rs` |
| Hexagon IR output in `crates/oracle/src/hexagon.rs` | `hexagon_ir.rs` |

Public imports are unchanged.

## Build selection

The [feature reference](../reference/build-features.md) lists the guest and OS
selectors. Existing portable commands now request `all-guests,all-personalities`.
With defaults disabled, use `-p rax` to build only selected guests.
The VM, backends, SMIR, oracle, executables and C library follow the same
selectors. These files moved so a guest can be compiled out.

| Previous path | Current path |
|---|---|
| `crates/vm/src/snapshot/producer.rs` | `crates/vm/src/snapshot/producer/{mod,arm64,intel}.rs` |
| `crates/vm/src/machine/x86_64/pc/{mod,owned_setup}.rs` | `crates/vm/src/machine/x86_64/pc/machine/` |
| `ArmUserVcpu` in `capi/src/arm_user.rs` | `capi/src/arm_user/cpu.rs` |
| `X86LiftMode` in `crates/smir/src/lift/x86_64/mod.rs` | `crates/smir/src/ir/x86_mode.rs` |

The C ABI keeps every symbol and checks capabilities on entry. The Mach-O
fixture shared by process tests moved from `capi/src/tests/macho_fixture.rs`
to `capi/src/process/macho_fixture.rs` so standalone Darwin tests can use it.

## Performance comparison

Baseline `2fb910cee` and the current layout were built with Rust 1.100.1
(LLVM 23.1.5), the same features and the release profile. Both ran on one
performance core of an i9-13900KF under Linux 7.3. Runs alternated between the
builds, ten each, on a machine with other load. Values are medians with the
standard deviation. Final registers, checksums and program output were equal.

| Workload | Baseline | Current |
|---|---|---|
| `bench_loop`, x86-64 `step` | 26.0 ± 0.9 MIPS | 26.0 ± 0.3 MIPS |
| `bench_mem`, x86-64 `step` | 23.6 ± 2.7 MIPS | 23.9 ± 1.3 MIPS |
| Register loop, x86-64 `run`, interpreter | 20.4 ± 0.9 MIPS | 20.6 ± 0.4 MIPS |
| Memory loop, x86-64 `run`, interpreter | 18.5 ± 0.5 MIPS | 18.1 ± 0.7 MIPS |
| Register loop, x86-64 `run`, native | 1,939 ± 153 MIPS | 1,946 ± 102 MIPS |
| Memory loop, x86-64 `run`, native | 865 ± 91 MIPS | 869 ± 105 MIPS |
| JIT compilation, 641 x86-64 instructions | 2.77 ± 0.21 ms | 2.56 ± 0.19 ms |
| Microkernel boot, x86-64 | 119 ± 12 ms | 112 ± 13 ms |
| Microkernel boot, Armv6 | 8.1 ± 0.4 s | 7.8 ± 0.5 s |
| Microkernel boot, AArch64 | 3,932 ± 102 ms | 121 ± 6 ms |

The AArch64 gain comes from `085ea382`, which clears a pending notification
that ended each turn after one instruction. Its parent still needs 5 s.

Elapsed time of short processes varied by up to 9% with the other load. User
instructions counted by `perf stat` over five runs differ by at most 1.2%.

| `rax-user` program | Baseline | Current |
|---|---|---|
| `hello`, x86-64 | 120.3 million | 120.4 million |
| `memory`, x86-64 | 445.1 million | 445.1 million |
| `hello`, AArch64 | 40.7 million | 40.2 million |
| `hello`, RV64 | 21.9 million | 21.8 million |

The bundled examples call `step`, which never enters native code. The `run` and
compilation rows use small drivers without link-time optimization, so they would
also show inlining lost at crate boundaries. Compilation lifts, optimizes at O2
and lowers one guest function without running it. Both builds produce 1,080
operations and 5,930 bytes. Lifting takes 11% of the time, optimization 50% and
lowering 39%.

## Structural checks

Run `python3 -B tools/ci/structure/selection.py` to compare every combination
of the eight selectors with the CPUs, decoders and personalities Cargo resolves
for `rax` and `rax-capi`. It also checks that each selector reaches the VM,
backend, SMIR and oracle, and that JIT, tracing and debugging add no guest. It
uses normal dependencies so test instrumentation and other default workspace
members cannot supply missing features. CI then compiles isolated guest and
personality builds.

Run `python3 -B tools/ci/structure/standalone.py` after changing an engine
crate's dependencies. The eBPF verification tools and the ASL parser keep their
own lockfiles, which go stale when the engine's package graph changes. For each
one reported, run `cargo update --workspace --manifest-path <manifest>`. That
updates the engine packages and leaves locked third-party versions alone.

Run `python3 -B tools/ci/structure/check.py HEAD^` to compare committed Rust
sources with the parent and check Cargo metadata in the current checkout.
CI compares the whole push with its previous tip or the pull request merge
with its first parent. Git-detected renames retain their previous allowance.
A reduction in another file cannot offset a new violation.

At `0991611b`, the inventory listed 403 candidates among 5,596 Rust files.
Of the 77 files at or above the size limits, five are generator-owned tables.
At `0cac9d20`, 79 of 5,838 files still needed review. The inventory included
42 oversized files (five generated), 23 files with path overrides and 21
fragment names. These groups overlap. Both counts cover `src`, `crates` and
`capi/src`. With the scope below and the wider name rules, `0c755328` has 126
candidates among 8,291 files.
Use `python3 tools/ci/structure/inventory.py sources HEAD` for current paths,
line counts, byte sizes, path overrides and fragment names.

The check covers Rust sources in `src`, `crates`, `capi`, `examples`, `guests`,
`tests` and `tools`, except the corpora in `tests/generated`. It rejects new
`misc`, `miscellaneous` and `extra` names, numbered `part`, `chunk`, `split` and
`section` names, and siblings that differ only in a trailing number, such as
`ops2.rs` beside `ops.rs` or `ops_1.rs`. Register widths, numbers of 100 or more
and the ISA and version names listed in `NUMBERED_NAMES` of
[`inventory.py`](../../tools/ci/structure/inventory.py) may tell siblings apart.
The check also rejects growth that reaches or exceeds 2,000 lines or 150,000
bytes. Files that a source includes are measured whatever their suffix.

In `src`, `crates` and `capi/src` the check rejects additional `#[path]`
overrides, including those in `cfg_attr`. Test suites and tools use them to
share fixtures. A handwritten source that a change takes past 1,500 lines prints
a warning, which does not fail the check.

Three files record what the check accepts:

- [`dependencies.toml`](../../tools/ci/structure/dependencies.toml) lists the
  engine crates each package may use as required, optional and test-only
  dependencies. Both new and removed edges need an update.
- [`aliases.toml`](../../tools/ci/structure/aliases.toml) lists the re-exports
  kept for users of the crates. A source below `crates/` that names one of them
  fails, and the error gives the path to import instead. The check follows
  renamed and glob imports, but no macros and no ordinary re-export of the crate
  or parent module. When a move leaves its old path as a re-export, add the path
  here. Remove it with the re-export.
- [`debt.toml`](../../tools/ci/structure/debt.toml) records the exact size or
  count, owner and reason for each remaining violation. It also names the
  generator and owner of every generated source in that scope. Only those
  sources are exempt from the size check. A source whose opening comment says
  that it is generated or must not be edited needs such an entry, and the comment
  has to name the script. Lower or remove an entry when its source shrinks.
  Each `unreachable` group records the number of its files and a digest of their
  sorted paths. The check prints both values when the paths change.

`debt.toml` describes committed sources, so run the check after committing.
The same command also checks that:

- the repository root contains only its listed files and directories;
- `src`, `crates` and `capi/src` hold only Rust sources, manifests and Markdown.
  A JSON or XML table may stay beside the source that embeds it. Images,
  fixtures and scripts belong in `guests/`, `tests/fixtures/` and `tools/`;
- no `<module>.rs` in `src`, `crates`, `capi/src` or `tests` sits beside a
  `<module>/` directory of Rust sources. The root source of an integration test
  may, because the manifest names it by path;
- fewer than three files beside a directory repeat its name as a prefix, such
  as `jit_cache.rs` beside `jit/`. This rule and the next one leave out `tests`;
- fewer than 12 files in a directory share a prefix that has no directory yet.
  The largest group is the 11 `packed_*.rs` files of the EVEX admission, one for
  each instruction family;
- a Cargo target reaches every Rust source, apart from the dormant Arm suites
  and one undeclared decoder in the register;
- engine sources include only registered generated files and corpora;
- `tests/generated/manifest.toml` lists every file beside it, and each of its
  outputs exists;
- local links in maintained Markdown resolve, including titled and reference
  links, HTML `src` and `href` attributes and the heading that a link into a
  Markdown page names;
- code spans and fenced blocks in maintained Markdown name existing paths. This
  covers each path that starts with a directory of the repository root, and every
  alternative of a `{a,b}` list. The path may also start at a directory above the
  page, such as `src/` in the README of a crate. A wildcard or placeholder leaves
  only the directory above it to check. This record may name former paths;
- maintained Markdown names no former root path such as `linux-aarch64/` or
  `rax.entitlements`;
- each source below `crates/` or `capi/` named by a script in `tools/` exists,
  since the oracles there hash the files they exercise;
- each test name in a workflow or in
  [`process_embedding.py`](../../tools/ci/process_embedding.py) selects a test
  declared by the chosen libraries or `--test` targets, including names from
  variables with known values. With `--exact` it must be a full name;
- a workflow step that takes test names from a variable checks the number of
  tests it ran;
- a test command of the root package runs every integration target in its
  manifest, unless `MANUAL_TARGETS` in
  [`repository.py`](../../tools/ci/structure/repository.py) gives a reason;
- every workflow path filter matches a tracked file, and a filter on `src/**`
  also names `crates/**`;
- engine manifests stay private and package their sources and notices.

Links are not checked below `vendor/`, `docs/specifications/`, `docs/research/`
and `docs/hardware/`, or in dated reports. `REFERENCE_PAGES` in
[`documents.py`](../../tools/ci/structure/documents.py) lists the few pages
elsewhere that name paths of another source tree. A page must leave that list
once its own paths resolve. The Windows CRT validation records may name the
root, `src/` and `tests/` paths of their baseline commit. The module and alias
scans do not expand macros or evaluate `cfg`.

After each command that takes test names from a variable, a workflow step must
fail when no test ran, for example with
`grep -E '^test result: ok\. [1-9][0-9]* passed'`. Comments and `echo` do not
count. An integration target counts as run when a `cargo test` command that
selects `rax` names it with `--test`, or enables its required features without
choosing a target or test. Variables are followed through `env`, the job matrix,
step outputs, arrays, assignments and loops.

To compare test names with the baseline, list both checkouts using the feature
sets that select the same guests, then compare the results:

```sh
python3 -B tools/ci/structure/inventory.py tests --checkout "$BASELINE" \
    --features x86_64-suite,smir-jit > before.json
python3 -B tools/ci/structure/inventory.py tests \
    --features all-guests,all-personalities,x86_64-suite,smir-jit > after.json
python3 -B tools/ci/structure/inventory.py compare-tests before.json after.json
```

The comparison counts function names across all test binaries because module
paths and packages changed. It fails when a baseline test has no counterpart or
when its ignored status differs. `inventory.py` lists one reviewed replacement
and ten tests that integration binaries no longer compile a second time.

To compare CI jobs and requirements with the same baseline checkout, run:

```sh
python3 -B tools/ci/structure/ownership.py "$BASELINE"
```

[`ownership.py`](../../tools/ci/structure/ownership.py) reads manifests, sources
and workflows without building. It fails when a root integration target is gone,
or when a job no longer runs all tests of a target or package library that it
ran before. Engine crates inherit the jobs that ran the `rax` library, which
held their tests before. Test names, `--skip` and `--ignored` make a run
partial. Changed skips, `required-features`, crate-level `#![cfg]` gates and
ended partial library runs are listed for review. Workflow triggers and `cfg`
gates inside a target are not compared.

## Native coverage

These results are for `3ba61cdb6` on 2026-12-22, unless a row names another
commit. Test counts come from the job logs. A cross-build only proves that the
code compiles.

| Environment | Executed | Skipped or unavailable |
|---|---|---|
| Linux x86-64 | [Core lane](https://github.com/HexRaysSA/rax/actions/runs/51151334270) with 94,201 tests and the C API. [Sanitizers and three toolchains](https://github.com/HexRaysSA/rax/actions/runs/51151334218). [KVM](https://github.com/HexRaysSA/rax/actions/runs/51151341636) with 2,069 comparisons, 42 fuzzer tests and 271 AVX-512 tests on hardware. [Microkernel boots](https://github.com/HexRaysSA/rax/actions/runs/51151334349), [installed processes](https://github.com/HexRaysSA/rax/actions/runs/51151334200) and [eBPF oracles](https://github.com/HexRaysSA/rax/actions/runs/51151334608) | See the differential oracles below |
| Linux AArch64 | On `4ba4d0313` merged with a Linux-only pull request: [core lane with 92,835 tests](https://github.com/HexRaysSA/rax/actions/runs/51078430418), including the four suites that run generated Arm code | The core lane of `3ba61cdb6` takes four to five hours and was not finished. No KVM backend exists for this host |
| Windows x64 | [Personality library](https://github.com/HexRaysSA/rax/actions/runs/51151334242) with 11,055 tests on Server 2022 and 2025. [C API](https://github.com/HexRaysSA/rax/actions/runs/51151334270) with 4,359 tests. [Installed processes](https://github.com/HexRaysSA/rax/actions/runs/51151334259), [exception entry](https://github.com/HexRaysSA/rax/actions/runs/51151334241) and [directory events](https://github.com/HexRaysSA/rax/actions/runs/51151334180) | The core lane does not run on Windows |
| Windows ARM64 | [Installed processes](https://github.com/HexRaysSA/rax/actions/runs/51151334259) and [directory events](https://github.com/HexRaysSA/rax/actions/runs/51151334180) | Library and C API lanes |
| Intel macOS | On `4ba4d0313` merged with a Linux-only pull request: [build, 78,674 core tests and 11,677 library tests](https://github.com/HexRaysSA/rax/actions/runs/51078430418), and [168 checkpoint tests](https://github.com/HexRaysSA/rax/actions/runs/51078433036) | The jobs of `3ba61cdb6` did not get a runner. The lane has no JIT |
| Apple Silicon | On the same kind of merge: [build, 170 checkpoint tests and 425 process tests on macOS 27](https://github.com/HexRaysSA/rax/actions/runs/51078430418), and [5,050 C API tests](https://github.com/HexRaysSA/rax/actions/runs/51078433780). On `0d6670a67`: [core lane with 78,667 tests](https://github.com/HexRaysSA/rax/actions/runs/50984167864) | The remaining library tests failed on `0d6670a67` in three tests of the Darwin `ptrace` transport. `4ba4d0313` corrects these tests, and no runner has repeated them since. No local Apple Silicon host was available |
| Cross targets and wasm | [Ten Linux targets and two wasm targets](https://github.com/HexRaysSA/rax/actions/runs/51151334438) build | The two Darwin builds did not get a runner. Local type checks pass for both |

The push and nightly lanes cover the HVF adapters without creating a virtual
machine. Two manual workflows run native guests on a hosted Intel Mac.
[`native-intel-hvf-mmio.yml`](../../.github/workflows/native-intel-hvf-mmio.yml)
last passed on [`01bcb515b`](https://github.com/HexRaysSA/rax/actions/runs/51192071974),
after the baseline.
[`native-intel-hvf-checkpoint.yml`](../../.github/workflows/native-intel-hvf-checkpoint.yml)
last passed on [`fea2473f1`](https://github.com/HexRaysSA/rax/actions/runs/46275703753),
before the baseline, and [failed on `01bcb515b`](https://github.com/HexRaysSA/rax/actions/runs/51192067352).
No workflow runs the Apple Silicon
adapter natively. Its results come from a
[local machine](native-arm64-checkpoints/README.md).

The [differential workflow](https://github.com/HexRaysSA/rax/actions/runs/51151347121)
passes, but not every oracle runs there:

| Oracle | In CI | On a Linux x86-64 host with QEMU 11.0.3 and LLVM 22 |
|---|---|---|
| AArch64, `arm_diff` | All comparisons skip, since the runner has no `aarch64-linux-gnu-gcc` | 528 tests pass and 370 fail |
| RISC-V, `riscv_diff` and `riscv_vector` | All comparisons skip, since the runner has no `libc6-dev-riscv64-cross` to build the oracles | 61 of 63 tests pass. `diff_vsetvl` and `diff_v_reserved_encoding_validation` fail |
| AArch32, `arm_diff32` | Runs, and must find its oracles | Passes |
| Hexagon | Runs, and must find its oracles | Passes, but skips 35 control-flow cases that need `qemu-system-hexagon` and eight HVX floating-point comparisons that need the Qualcomm `qemu-hexagon` named by `RAX_HEXAGON_QCOM_QEMU` |
| x86-64 APX Map 4 and generated EVEX forms | Skipped, since the LLVM of the runner can't assemble them | The test targets pass, but no case is compared. QEMU 11.0.3 rejects all 93 APX Map 4 cases, and the EVEX oracle does not build, because the compilers reject the `-mvp2intersect` option that the test passes |

The baseline `2fb910cee` fails the same tests by name on that host. The workflow
skipped as many comparisons at `ba7c9eaff`, before the baseline.
