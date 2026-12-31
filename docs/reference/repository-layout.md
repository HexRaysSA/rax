[← Documentation home](../../README.md)

# Repository layout and ownership

The repository is organized by responsibility, but it also contains generated inputs, independent build systems, reference material, guest images, and compatibility paths. This page explains where truth lives and where a change should go.

## Root map

| Path | Responsibility |
|---|---|
| `Cargo.toml` | root package, workspace membership, features, explicit integration-test targets, dependencies, release profile |
| `.cargo/` | checked-in Cargo/compiler configuration, including host CPU baseline flags |
| `.github/workflows/` | actual CI build/test/tool matrix |
| `src/` | Public Rust imports, executables and CLI |
| `tests/` | integration suites, fixtures, generated test data, and shared support |
| `capi/` | workspace member exporting the C ABI and C++17 wrapper |
| `crates/checkpoint/` | source-bound capture tokens, checkpoint resource bindings, compression and coordinated publication of memory, controller and CPU state |
| `crates/config/` | machine profiles, saved configuration and storage image identity checks |
| `crates/contracts/` | VM and vCPU interfaces, board commands, exits, memory and checkpoint records, backend exclusion, scheduling and retirement accounting |
| `crates/core/` | engine errors, wire codec, synchronization, host time and guest clocks |
| `crates/state/` | guest register files, CPU snapshots and software emulator state |
| `crates/isa/` | Five CPU families, each with a shared instruction model under `model/` |
| `crates/vm/` | Configuration, boards, VM runtime, checkpoint files and machine debugger |
| `crates/backend/` | Software, KVM and HVF virtual machines, with software vCPU adapters under `emulator/` |
| `crates/devices/` | Buses, device models and platform-specific controllers |
| `crates/smir/` | IR, lifting, interpretation, optimization and native execution |
| `crates/oracle/` | Stateless instruction analysis over the guest models and SMIR |
| `crates/platform/` | AArch64 virt address map, device tree writer, PC ACPI and MP tables |
| `crates/user/` | Shared process services, CPU adapters and separate Darwin, Linux and Windows personalities |
| `crates/digest/`, `crates/elf/` | SHA-256 and ELF decoding, without dependencies |
| `crates/record/` | Reading and writing of [execution recordings](../specifications/rxt/README.md) |
| `crates/host/`, `crates/observability/` | Host console, terminal, Ctrl+C handling, tracing and profiling |
| `crates/memory/` | PC RAM layout, process address translation interface, atomic RAM, code page tracking, reservations and Windows backing allocation |
| `docs/` | architecture, development, hardware, research, specifications, and this breakout documentation |
| `examples/` | runnable examples and benchmarks; not automatically conformance tests |
| `guests/microkernel/` | independent freestanding multi-architecture workload and build system |
| `tools/build/` | PGO, BusyBox archive construction and macOS entitlements |
| `tools/` | [Developer tools by subsystem](../development/repository-migration.md#developer-tools), including generators, differential runners and verification packages |
| `guests/linux/aarch64/` | checked-in AArch64 Linux image and initramfs used by the clean-checkout path |
| `guests/linux/`, `guests/initrd/` | [Guest images and initramfs inputs](../../guests/README.md) |
| `linux/` | local output from `make linux` |
| `docs/assets/` | README and documentation media |
| `vendor/vm-memory/` | [patched](../../vendor/vm-memory/RAX-PATCHES.md) copy of the `vm-memory` crate |
| `Makefile`, `run.sh` | common build/test/benchmark/Linux helper entrypoints |
| `AGENTS.md` | engineering contract, truth hierarchy, validation discipline, and repository workflow guidance |
| `CONTRIBUTING.md`, `SECURITY.md` | contribution steps and vulnerability reports |
| `LICENSE`, `LICENSES/`, `THIRD_PARTY_NOTICES.md` | project license, third-party license texts and notices |

Not every directory is part of the root Cargo workspace. `capi` is a member. `guests/microkernel` and `tools/generators/arm/asl-parser/asl-parser-rs` are excluded and have independent builds. `vendor/vm-memory` is excluded too, and the root manifest uses it as a patched dependency. `Cargo.toml` also excludes `_ref`, an optional local directory that is not in the repository.

## Production source ownership

The canonical source responsibility map is maintained in [`src/README.md`](../../src/README.md):

| Directory | Owns |
|---|---|
| `crates/vm/src/machine/` | platform selection, loaders, boot state, address maps, and device wiring |
| `crates/backend/emulator/` | AArch64, RISC-V and eBPF/SBPF software vCPU adapters, and the Arm and GSC board runtimes |
| `crates/isa/arm/src/{aarch32,cortex_m}/adapter/` | AArch32 and Cortex-M software vCPU adapters |
| `crates/isa/arm/src/aarch32/jit/` | Native execution of A32 and Thumb regions for `rax-user`, the 32-bit Arm boards and the AArch32 adapter |
| `crates/backend/src/` | Software, KVM and HVF virtual machines |
| `crates/devices/core/src/` | I/O buses, PCI routing, block images and checkpoint encoding |
| `crates/devices/src/` | Device models and interrupt controllers |
| `crates/devices/arm/src/` | Arm GICv3, its checkpoint format, PL011 and Samsung S3C64xx devices |
| `crates/devices/pc/src/` | Local APIC, I/O APIC and HPET |
| `crates/devices/hexagon/src/` | Hexagon Comet timer, interrupt and timer subsystem, board addresses |
| `crates/vm/src/runtime/` | Machine construction, vCPU coordination, power and virtual time, with `startup/`, `devices/`, `interrupts/`, `checkpoint/` and `debugger/` for each service |
| `crates/vm/src/snapshot/` | Checkpoint file framing, validation and section records |
| `crates/memory/src/ordering.rs`, `crates/vm/src/tso.rs` | Host memory ordering for the threads that run x86 guests, selected by [`--tso-policy`](command-line.md#scheduling-and-time), and its name in the AArch64 lowerer |
| `crates/smir/src/ir/` | SMIR functions, blocks, operations, register files, memory interfaces, instruction boundaries and x86 replay metadata |
| `crates/smir/src/lift/` | Shared interfaces, builder state and lifters for all five guest families |
| `crates/smir/src/optimize/` | Control flow, liveness, optimization passes and tests |
| `crates/smir/src/abi/` | Guest state layouts shared by native backends |
| `crates/smir/src/lower/` | Lowerer interface, code buffers, relocations, register allocation and x86-64 emission |
| `crates/smir/src/lower/cross/arm/` | AArch32, Thumb and AArch64 lowering for x86-64, and in `aarch32/region/` the compiler of A32 and Thumb regions for AArch64 and x86-64 |
| `crates/smir/src/lower/cross/riscv/` | RISC-V guest lowering for AArch64 and x86-64 |
| `crates/smir/src/lower/cross/hexagon/` | Native Hexagon packets and regions of packets on AArch64 and x86-64 |
| `crates/smir/src/lower/cross/ebpf/` | Whole eBPF and SBPF programs on AArch64 and x86-64 |
| `crates/smir/src/runtime/entry/` | `ExecMem` guest register transfer and native entry points |
| `crates/smir/src/runtime/executable_memory/` | Executable mappings, cache maintenance and slab allocation |
| `crates/smir/interpreter/src/context/` | Execution state, Hexagon threads and guest register dispatch |
| `crates/smir/interpreter/src/interpret/` | SMIR interpreter and arithmetic helpers |
| `crates/smir/x86_64/src/lower/` | x86-64 host instruction selection and emission, grouped by encoding and instruction category |
| `crates/smir/x86_64/src/admission/` | x86-64 native block validation, grouped by encoding and purpose |
| `crates/smir/x86_64/src/lower/jit/` | x86-64 exits, memory helpers, fast TLB and native lowering by operation |
| `crates/smir/src/lower/aarch64/` | AArch64 host encoding, integer, floating-point, SIMD and memory operations, instruction fusion |
| `crates/smir/src/abi/aarch32/` | AArch32 native register conversion, bounded slice state, memory callbacks and exits |
| `crates/smir/src/abi/aarch32/region.rs` | State of A32 and Thumb regions with their translation and jump tables |
| `crates/smir/src/abi/hexagon/` | Fixed Hexagon packet frame cells and guest register transfer |
| `crates/smir/src/abi/x86_64/` | x86-64 register file, port I/O and atomic helper contracts |
| `crates/smir/src/runtime/x86_64/` | x86-64 entry assembly and XMM/YMM state transfer |
| `crates/smir/src/runtime/cache.rs` | Shared and local code caches |
| `crates/smir/src/runtime/admission/` | Arm guest admission on both hosts, x86-64 admission on AArch64 and shared scalar checks |
| `crates/smir/interpreter/src/runtime/` | Interpreter-backed AArch64 callbacks |
| `crates/oracle/src/` | Stateless instruction decoding and SMIR analysis with JSON output |
| `crates/user/core/` | ELF, Mach-O and PE parsing, guest address spaces, frame arenas, mapping sources and supplied filesystems, descriptor readiness, scheduling, worker tracking, clocks, consoles, entropy and instruction tracing |
| `crates/user/cpu/src/` | AArch32, AArch64, RV64 and x86 user-mode CPU adapters, storage interfaces, GDB server and register codecs |
| `crates/user/darwin/src/` | Darwin process loading, BSD and Mach calls, scheduling and GDB |
| `crates/user/linux/src/` | Linux process loading, syscalls, memory ownership, scheduling and GDB |
| `crates/user/{darwin,linux,windows}/src/abi/` | Darwin and Linux syscall tables, error numbers and type layouts, Windows architecture identifiers and process layouts |
| `crates/user/windows/src/` | Windows process loading, DLL services, registry, scheduling and exception handling |
| `crates/vm/src/debug/` | interactive debugger protocols |
| `crates/observability/src/` | trace and profiling implementation |
| `crates/digest/src/` | SHA-256 with x86 SHA, AVX2, AArch64 and portable compression functions, and a second thread for large messages |
| `crates/record/src/` | Forms, rules, chunks, indexes and files of execution recordings |
| `tests/fixtures/record/` | Recordings with a list of what a reader has to find in them, also after they were damaged |
| `crates/elf/src/` | ELF headers, program headers, sections, symbols and damage reports |
| `crates/host/src/` | Console input, terminal settings, the Ctrl+C callback and signal handlers |
| `crates/vm/src/host/` | Board commands and the local control socket |
| `src/{backend,devices,host,isa,observability,smir,user,vm}/` | Compatibility exports |
| `crates/vm/src/config/` | public configuration imports, file schema, defaults, detection, validation, and precedence |
| `src/cli/` | command-line parsing and CLI-to-runtime wiring |
| `src/bin/` | `rax-isa-oracle`, `rax-recording`, `rax-trace-map` and `rax-user` |

The collaboration graph is approximately:

```text
cli -> config -> vm/runtime -> machine -> devices
                         \-> backend -> isa
                                    \-> smir
oracle ----------------------------> guest models + smir
rax-user -> user::{linux,darwin,windows} -> user::{image,mm,cpu} -> isa
host/debug/observability ----------> runtime execution surfaces
```

Cargo prevents dependency cycles between the engine crates. Machines may use a backend during initialization, but backends cannot import machines or the VM runtime. Both share the PC RAM layout in `crates/memory/` and the AArch64 virt map and firmware tables in `crates/platform/`. That does not move instruction semantics into machine code or device ownership into the backend.

## Compatibility and canonical paths

Compatibility re-exports in `lib.rs` and thin files under older backend paths may preserve previous public names. They do not own new implementation.

When moving code:

1. Put the implementation in the canonical owner directory.
2. Keep a thin compatibility export only where an API transition requires it.
3. Update direct callers to use the canonical path.
4. Update generated inventories and test imports.
5. Remove compatibility code only under an explicit compatibility decision.

Do not create a second implementation under a compatibility path.

## ISA change routing

A new or corrected instruction usually affects more than one file:

```text
encoding/decode
architectural state representation
semantic execution
exceptions/flags/memory behavior
SMIR lift
native lowerer or admission gate
formatter/disassembler/oracle output
unit tests
differential tests
generated inventory
architecture documentation
```

Not every instruction requires every layer, but the change author should explicitly mark each layer as changed, unaffected, unsupported, or deferred. Silent omission is how interpreter/JIT/oracle drift enters the tree.

Architecture homes:

- `crates/isa/x86_64/src/`
- Arm profiles under `crates/isa/arm/src/{aarch32,aarch64,cortex_m}/`
- Hexagon decoding and processor state under `crates/isa/hexagon/model/src/`, direct instructions under `crates/isa/hexagon/src/execute/` and packet stepping and commit under `crates/isa/hexagon/src/cpu/`
- RISC-V instruction and memory models under `crates/isa/riscv/model/src/`, with hart state under `crates/isa/riscv/src/cpu/`, instructions under `execute/` and traps under `exception/`
- `crates/isa/ebpf/src/` for eBPF and Solana SBPF, with native execution under `jit/`

Use the owning architecture’s existing category structure rather than creating a cross-ISA “miscellaneous instructions” directory.

## Machine change routing

Select the guest family under `crates/vm/src/machine/` first. The Arm directory contains
the virtual boards, ARM926 platforms, S3C64xx and S5L8900. RISC-V owns the
virtual machine and GSC. Hexagon owns bare-metal and Comet boards, and
x86-64 owns the PC, including the slots and addresses of its optional PCI
endpoints. Shared selection stays at the top level. The AArch64 virt address
map, the device tree writer and the PC firmware tables live in
`crates/platform/src/`.

Machine work belongs under `crates/vm/src/machine/` when it defines:

- image loading;
- reset/entry state;
- guest physical address map;
- kernel boot protocol;
- DTB construction;
- device attachment;
- interrupt topology;
- machine-specific configuration interpretation.

The current directories are
`x86_64/pc/`, `arm/{virt,versatile_pb,integrator_cp,arm926,s3c64xx,s5l8900,gt_b2710}/`,
`riscv/{virt,gsc}/`, and `hexagon/baremetal/` with the Comet board in
`hexagon/comet.rs`. `arm/reset.rs` holds the entry registers of 32-bit Arm images,
and `common/` the ELF loader and the ATAG list.

If a change modifies a generic device’s internal behavior, implement it under `crates/devices/src/` and wire it from the machine. Shared guest memory lives in `crates/memory/`, restore publication in `crates/checkpoint/` and snapshot framing in `crates/vm/src/snapshot/`.

## Backend change routing

Backend code owns how guest execution is driven:

- software vCPU adapters;
- KVM setup/exits/state transfer;
- HVF setup/exits/state transfer;
- conversion between backend-specific registers and architecture-neutral contracts;
- run-loop mechanisms that are not architecture semantics.

A KVM quirk is not evidence that software ISA semantics belong in the KVM backend. A software decoder fix is not automatically a machine fix.

## SMIR change routing

A SMIR change can alter:

- IR data model and serialization/debug form;
- architecture lifters;
- SMIR interpreter;
- optimizer transforms;
- native lowerers;
- helper ABI;
- executable-memory runtime;
- cache identity/invalidation;
- hot-region admission;
- interpreter/JIT equivalence tests;
- architecture specifications under `docs/specifications/smir/`.

The implementation is authoritative when a derived specification lags. Update both in the same change when the contract itself changes.

## Device change routing

`crates/devices/src/` owns reusable models. `crates/devices/core/src/` owns bus behavior. A device status claim should identify separately:

- model exists;
- bus exposes it;
- machine attaches it;
- default or opt-in state;
- guest enumerates it;
- guest driver operates it;
- interrupts/DMA work;
- checkpoint state is complete;
- tests cover reset and error paths.

A source file alone is not a platform-support claim.

## Test tree

The test tree is organized by evidence domain, as documented in [`tests/README.md`](../../tests/README.md):

```text
tests/
├── fixtures/         buildable or executable guest inputs
├── generated/        checked-in generated Rust/data; never Cargo targets
├── support/          shared harness code
└── suites/
    ├── api/          public API contracts
    ├── backend/      backend integration
    ├── concurrency/  parallel scheduling, memory ordering, and observability
    ├── coverage/     source/specification inventory assertions
    ├── devices/      device DMA, queue, register, and interrupt contracts
    ├── differential/ state comparison with external references
    ├── isa/          direct instruction semantics
    ├── machine/      boot and platform integration
    ├── smir/         lift, interpreter, round-trip, and native/JIT tests
    ├── user/         Linux, Darwin, and Windows process tests
    ├── vm/           checkpoint, restore, storage, and timing configuration
    └── tooling/      CI, scripts, PGO, generation, and repository invariants
```

Because `autotests = false`, the runnable target name comes from `Cargo.toml`, not from the filename alone. Keep three objects in sync:

1. source under `tests/suites/`;
2. explicit `[[test]]` registration;
3. target mapping in `tests/README.md` and [the breakout test map](../development/testing/README.md).

Generated files belong under `tests/generated/` and are included by registered targets. Do not turn each generated shard into an accidental Cargo binary.

## Documentation tree

`docs/` deliberately has no `README.md` of its own. The root [`README.md`](../../README.md) is the entry point and links the main guides. It does not list every page under `docs/development/` and `docs/architecture/`. Search those directories for specialist pages.

Breakout ownership:

```text
docs/getting-started/    build and run procedures
docs/architecture/       execution, machines, devices, ISAs, SMIR
docs/development/        verification, target map, generators, microkernel
docs/operations/         observability, checkpoints, performance
docs/reference/          exact CLI/config/features/env/status/layout
docs/embedding.md        C/C++ integration map
docs/documentation-policy.md
```

Existing specialist material remains under:

```text
docs/hardware/
docs/research/
docs/specifications/
docs/development/... specialist reports
docs/architecture/... architecture-specific references
```

A specialist report should not become the current status page merely because it is detailed. Date it, identify its source revision, and link it from the owning current page.

## Source-of-truth order

For repository claims, use:

1. architecture/vendor specification for architectural behavior;
2. public parser/config/build definitions for accepted repository interfaces;
3. current source for implementation;
4. executable tests for exercised behavior;
5. CI workflows for automated host/tool coverage;
6. maintained documentation for explanation;
7. historical reports, comments, issue text, and old README prose for context.

When two levels conflict, record the conflict. Do not silently choose the more impressive claim.

Examples:

- `crates/core/src/guest.rs` defines the public Hexagon selector through `v69`.
- A green external-oracle test that printed a skip message is not evidence that comparison cases executed.
- A file under `crates/devices/src/` is not proof that the default machine attaches or validates the device.
- An architecture selector for Armv9.4 is not an exhaustive implementation certificate.

## Change checklist

Before merging a repository change:

```text
[ ] canonical source owner selected
[ ] public API/CLI/config impact reviewed
[ ] machine/backend/device boundary reviewed
[ ] interpreter semantics tested
[ ] SMIR lift/interpreter/lowerer impact reviewed
[ ] external oracle prerequisites and case count recorded
[ ] generated material regenerated and clean
[ ] explicit Cargo target registration updated if needed
[ ] tests/README.md mapping updated if needed
[ ] root README changed only if project-level navigation/status changed
[ ] owning breakout documentation updated
[ ] volatile inventory kept out of the root README
[ ] benchmark claims include environment and workload
[ ] known limitation recorded rather than hidden
```

## Related pages

- [Documentation policy](../documentation-policy.md)
- [Architecture overview](../architecture/overview.md)
- [Testing target map](../development/testing/README.md)
- [Generated suites](../development/generated-suites.md)
- [Status and limitations](status-and-limitations.md)
