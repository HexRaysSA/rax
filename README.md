<h1 align="center">
  <img width="128" src="./assets/ida.png" alt="rax" /><br>
  rax
</h1>

<p align="center">
  A Rust CPU emulator and virtual-machine monitor for inspecting guest execution across x86-64, Arm, Qualcomm Hexagon, RISC-V, and eBPF / Solana SBPF.
</p>

`rax` contains software execution engines for x86-64, AArch64/AArch32, Qualcomm Hexagon, RV64, and eBPF / Solana SBPF (`V0`–`V4`). Its x86-64, AArch64 and Hexagon Comet machines have Linux boot paths. Hexagon and RISC-V also run bare-metal programs. eBPF and Solana SBPF programs execute in direct and SMIR-lifted VM/contract contexts. Supported regions can be lifted into SMIR and, when an exact host-specific admission contract is satisfied, executed as native code on x86-64 or AArch64 hosts.

`rax-user` runs Linux user-space ELF programs on Linux or macOS without booting a guest kernel. The Linux personality implements process and thread creation, signals, file and socket I/O, IPC, memory controls, and guest process tracing for x86-64, AArch64, and RV64. ELF32 i386 compatibility tasks use the x86 core in compatibility mode with a partial 32-bit syscall table. This process execution path is independent of the machine boot paths.

Windows and Unix hosts can run PE programs through `rax-user`. Windows hosts
select installed system DLLs by default; `--windows-libraries builtin` selects
the portable built-in DLL services. The native backend remains bounded by its
implemented kernel services.

The native Windows kernel model supports
[opening retained guest thread objects](docs/specifications/windows/native-open-thread/README.md)
with captured access grants and separate native64/WoW64 caller-buffer handling.
It also implements [native memory prefetch](docs/specifications/windows/native-memory-prefetch/README.md)
with guest working-set population, preserved target guards, and measured
native64/WoW64 buffer validation.

Windows PE programs select an additional [Windows personality](docs/architecture/user-mode/windows.md)
for x86, x64, and ARM64 guests on Unix hosts. The current surface covers PE
loading, process startup, calling conventions, and core DLL/memory services;
complete Windows application compatibility remains in development.

The project uses differential testing extensively. A harness initializes `rax` and a reference engine or host CPU from corresponding state, executes selected instructions or sequences, and compares the state that each side exposes. That is strong evidence for the cases, states, tools, and projections that actually run. It is not formal verification, exhaustive ISA conformance, or proof that the reference has no defect.

`rax` is a research project. It is not an official Hex-Rays product and it is not a production hypervisor or hardened security sandbox.

## Start with a checked-in guest

The shortest clean-checkout path uses the AArch64 kernel and initramfs already stored in the repository. On a supported 64-bit Linux or macOS host:

```sh
cargo build --release --no-default-features

./target/release/rax \
    --arch aarch64 \
    --backend emulator \
    --kernel linux-aarch64/Image \
    --initrd linux-aarch64/initramfs.cpio
```

The guest serial console is attached to the terminal. Press `Ctrl-A`, then `h`, for host-console help; press `Ctrl-A`, then `x`, to stop the machine.

This baseline deliberately excludes KVM, Hypervisor.framework, and the native JIT. It establishes the command-line binary, checked-in guest artifacts, software execution path, AArch64 machine, generated platform description, and serial console before optional host facilities are introduced.

Continue with [Getting started](docs/getting-started/overview.md) for host prerequisites and the path appropriate to your guest.

## Boot the K300i main image and filesystem

The [K300i example](examples/k300i.rs) accepts a local Sony Ericsson R2AE033 raw main image. It checks the SHA-256 digest before running. The firmware is not distributed with RAX.

```sh
cargo run --locked --no-default-features --example k300i -- /path/to/K300i_GENERIC_SW_EU1_R2AE033_CID29.raw --fbn /path/to/K300_R2BA010_FS_EMEA_6_RED36.fbn
cargo run --locked --no-default-features --example k300i -- /path/to/K300i_GENERIC_SW_EU1_R2AE033_CID29.raw --synthetic-fs
cargo test --locked --no-default-features --example k300i
```

The example starts at the low reset vector, executes ARMv5TEJ and Thumb code, and prints the guest RAM log on stdout. Progress and the stop reason go to stderr.

With `--fbn`, the [loader](examples/k300i/fbn.rs) checks the exact R2BA010 EMEA 6 RED36 image digest and maps 76 sectors of 64 KiB plus the final four bytes at `0x452C0000`. It initializes seven empty GDFS blocks and an erased spare in the gap between filesystem segments. It supplies no factory identity or calibration records. The example uses a synthetic delay counter, acknowledges I2C transactions and delivers unmasked controller interrupts. Reads retain the last data byte. Peripheral register contents and timing are approximate.

The [RTC model](examples/k300i/rtc.rs) starts at the Unix epoch with valid calendar and alarm registers. Each OSE tick advances the clock by 4 ms of simulated time. Fractional counts carry into seconds and the calendar. The guest clock check observes one second of progress during its 276-tick wait. Alarm interrupts and battery-backed persistence are unmodeled.

The run allows 100 million steps. After the mount and OSE startup it checks for GDFS open, first application startup, AT service, persistent data initialization, system startup, two WAP tasks and print server startup in order. **The tested pairing exits with status 1 at the print server checkpoint.** The guest requests filesystem version P5S, reports missing GDFS data and enters `FAILURE` mode even though it prints `System Start-Up is complete`. The display driver also reports an assertion. A working handset UI and Java execution remain unverified.

With `--synthetic-fs`, RAX builds an empty SEMC root in memory. The guest scans the mapping, mounts the partition, starts services and prints `OS: core startup complete!`. Success requires both the mount return and that guest message. The synthetic volume contains no vendor files or device-specific GDFS data. Product configuration, DRM and messaging errors can appear even after a successful mount.

Omit the flag for the earlier checkpoint. This requires the guest to report `FS: Server processes started.` and reach the expected wait for interrupt within 20 million steps.

Append `--continue` after the raw image path to deliver synthetic OSE ticks at interrupt waits and run the NOR filesystem probe. With the main image alone, the guest reports 72 available flash blocks and an unconfigured filesystem. This returns a nonzero exit status. To provide filesystem contents, append a dump path after `--continue`. The loader accepts either a 32 MiB raw flash dump or an 18 MiB file containing the following segments in order.

| Guest address range (inclusive) | Size |
|---|---|
| `0x44D00000..0x44EFFFFF` | 2 MiB |
| `0x45000000..0x45FFFFFF` | 16 MiB |

Only those two segments are imported. The model uses flat addresses, writable low vectors, synthetic CFI geometry and immediate device readiness. Flash programming and erasure stay in memory. Unimplemented addresses retain writes and initially read as zero. Continuation stops at OSE core startup or reports an unconfigured filesystem, unsupported execution or the step limit.

## Current project shape

| Guest family / interface | Runnable paths | Machine or process use | Principal evidence | Important boundary |
|---|---|---|---|---|
| **x86-64** | software emulator; KVM on Linux x86-64; HVF on an appropriate macOS host; admitted SMIR native regions | direct Linux loading, serial PC platform, legacy real-mode/El Torito ISO route | direct ISA tests, KVM/QEMU differential suites, generated inventories, SMIR/JIT comparisons, machine tests | software Linux and JIT coverage are narrower than the architecture as a whole |
| **AArch64 / AArch32 / ARMv4–ARMv5TEJ / Thumb / Cortex-M/R** | software Arm cores (`ARMv4`..=`ARMv8-A32`, ARM926EJ-S Jazelle DBX, Intel XScale `acc0`, Wireless MMX `iwMMXt`/`iwMMXt2`, AArch64); AArch64 HVF on Apple Silicon; selected AArch64- and x86-64-host native lowerers | AArch64 Linux virtual machine, RealView Versatile/PB and Integrator/CP ARM926EJ-S boards (128 MiB RAM by default, 256 MiB maximum), DT-based and profile-specific 32-bit paths, SoC and microcontroller work | native AArch64 EL0 or QEMU comparisons (`arm_diff`, `arm_diff32`, `arm926_boards`), generated Arm cases, machine tests, microkernel (`aarch64`, `armv6`, `armv5tej`), SMIR tests | AArch64 Linux is established; 32-bit Arm system boards (`versatilepb`, `integratorcp`, `smdk6410`) are verified with bare-metal, ELF, and ATAG/DTB kernel workloads rather than a bundled interactive Linux rootfs |
| **Qualcomm Hexagon** | packet-aware software emulator | bare-metal ELF and [Comet HVM Linux](docs/architecture/hexagon/README.md#booting-comet-linux) with a 16550A console | scalar, control-flow, floating-point, memory, HVX, HVX-memory, bare-metal, and lift targets | public selector ends at `v69`, Comet supports one virtual processor |
| **RISC-V RV64** | software emulator; selected state-backed SMIR/native paths | bare-metal ELF machine with UART/halt integration | scalar and vector QEMU comparisons, boot test, lift tests, x86-64/AArch64-host native tests | no complete privileged architecture or Sv39 Linux-capable machine |
| **eBPF / Solana SBPF (`V0`–`V4`)** | software emulator (`EbpfCpu`, `EbpfVcpu`); SMIR lift and `O0`/`O1`/`O2` interpretation (`EbpfLifter`) | RFC 9669 (LE/BE) and Solana `SBPF` (`V0`–`V4`) programs with 4 GiB segmented memory (`SbpfMemoryMapping`) and static oracle analysis | `ebpf_diff` replays the eBPF Foundation `bpf_conformance` suite, Linux kernel results (arm64 JIT and big-endian s390x interpreter) and verifier admission for every RFC 9669 form, and pinned Anza `solana-sbpf` outcomes for V0–V4; `ebpf_smir_lift`, `isa_oracle`, library tests; live oracles in `tools/ebpf-conformance` and `tools/ebpf-reference`; SBPF admission via `verify_sbpf` | RFC 9669 legacy packet group and post-RFC Linux extensions are rejected; maps, platform variables, and helpers (static and BTF IDs) are bound by the embedder; native host JIT lowering is not enabled for `SourceArch::Ebpf` |
| **Linux programs (`rax-user`)** | x86-64, AArch64, RV64, and 32-bit ARM (`ARMv4`..=`ARMv8-A32`, EABI and pre-v6 OABI) software CPUs; partial i386 compatibility; admitted x86-64/AArch32 regions and optional RV64 JIT | static and dynamic ELF programs, `.ARM.attributes` pre-v6 auto-detection with `--arm-cpu auto` or an explicit profile such as `--arm-cpu arm926ej-s`, threads and child processes, guest `ptrace` | Linux-source-derived unit tests, `qemu-arm -cpu arm926` comparisons, recorded syscall fixtures and whole-program comparisons, CLI and host-signal tests | Linux/macOS hosts; one emulated CPU per process; per-ABI syscall and host-resource limits |

The source and executable tests define current implementation state. The detailed pages below explain what is present, what is publicly selectable, what has a registered test, what can self-skip, and what remains unsupported.

## Documentation

The [GT-B2710 bring-up guide](docs/development/gt-b2710.md) covers external
ARM926 boards, DCC, local display and control, and file-backed overlays.
The experimental handset reaches early OKL4 startup. Its stock UI is incomplete.

This root `README.md` is the **single complete documentation entrypoint**. There is deliberately no `docs/README.md`. Every maintained breakout page links back here; no breakout page is intended to become a competing front page.

### Build and run

- [Getting started](docs/getting-started/overview.md) — choose the smallest path for a Linux guest, bare-metal program, bootable ISO, hardware backend, or development task.
- [Building](docs/getting-started/building.md) — prerequisites, supported build shapes, host tuning, Make targets, PGO, C API build, release-profile consequences, and common failures.
- [Linux guests](docs/getting-started/linux-guests.md) — checked-in AArch64 boot, AArch64 HVF, x86 software Linux, x86 KVM, image-format distinctions, serial milestones, and reproducibility records.
- [Linux programs (`rax-user`)](docs/getting-started/linux-programs.md) — run Linux x86-64, AArch64, RV64, or partial i386 and ARM EABI ELF programs: options, sysroot, exit statuses, processes, tracing, IPC, and ABI/host limitations.
- [Bare-metal programs and bootable ISOs](docs/getting-started/bare-metal-and-iso.md) — RV64, Hexagon, microkernel, x86 real-mode/El Torito, machine-specific Arm images, stop conditions, and evidence requirements.
- [Troubleshooting](docs/troubleshooting.md) — known baselines and targeted checks for builds, image loading, consoles, hypervisors, external oracles, JIT admission, and checkpoints.

### Runtime architecture

- [Architecture overview](docs/architecture/overview.md) — CLI/configuration resolution, machine/backend/ISA separation, guest state, retirement, backend observability, and status vocabulary.
- [x86-64 architecture](docs/architecture/x86_64/README.md) — decode families, architectural categories, faults/system state, software/KVM/HVF paths, generated coverage, differential evidence, JIT routes, and gaps.
- [Arm architecture](docs/architecture/arm/README.md) — public profiles, AArch64, AArch32, Thumb, Cortex-M/R, AdvSIMD/VFP, SVE-family work, machines, differential tests, and limitations.
- [Hexagon architecture](docs/architecture/hexagon/README.md) — public revisions, packet commit, `.new` forwarding, predicates/loops, scalar and HVX state, bare-metal loading, oracle targets, and SMIR.
- [RISC-V architecture](docs/architecture/riscv/README.md) — scalar, compressed, atomic, floating-point, bit-manipulation, crypto, RVV, bare-metal machine, QEMU comparisons, SMIR/native paths, and privileged boundary.
- [eBPF and Solana SBPF architecture](docs/architecture/ebpf/README.md) — RFC 9669 (LE/BE) and Solana `SBPF` (`V0`–`V4`) dialects, segmented memory mapping, SMIR lifting, oracle modes, and differential testing.
- [User-mode emulation](docs/architecture/user-mode.md) — concise execution overview and focused references for memory, ABI/loading, processes, signals, files, I/O, networking/IPC, tracing, and memory-access traces.
- [Machines and boot](docs/architecture/machines.md) — image detection, x86 direct/legacy boot, AArch64 virtual platform, 32-bit Arm and SoC selection, Hexagon/RISC-V machines, memory, command lines, and restore construction.
- [Devices and platform wiring](docs/architecture/devices.md) — baseline PC devices, optional PCI attachment, interrupts, serial/VGA boundary, AArch64 and 32-bit Arm devices, bare-metal peripherals, checkpoints, and validation stages.
- [SMIR and native execution](docs/architecture/smir.md) — IR, lifters, interpreter, optimizer, lowerers, hot-region policy, per-host admission, helper/memory contracts, invalidation, runtime controls, and equivalence evidence.

### Verification and development

- [Verification model](docs/development/verification.md) — claim scope, oracle hierarchy, state projection, undefined behavior, corpus design, external prerequisites, false-green hazards, and defensible result language.
- [Test target map](docs/development/testing/README.md) — the explicit Cargo integration targets grouped by API, backend, coverage, differential, ISA, machine, SMIR, and tooling responsibility.
- [Generated suites](docs/development/generated-suites.md) — checked-in generated data, source/spec inventories, reproducibility, generator provenance, stale-output detection, and limits of inventory evidence.
- [Microkernel harness](docs/development/microkernel.md) — independent nightly build, x86-64/AArch64/ARMv6/ARMv5TEJ payloads, result markers, cross-architecture checksum, SDE comparison, and interpretation.
- [Repository layout and ownership](docs/reference/repository-layout.md) — root map, source collaboration graph, canonical owners, change routing, test structure, truth hierarchy, and merge checklist.
- [Documentation policy](docs/documentation-policy.md) — one-entrypoint rule, claim classes, evidence qualifiers, ownership, update procedure, and style rules that prevent a return to synthetic completeness.
- [Capability review (26 September 2026)](docs/development/capability-review-2026-09-26.md) — source evidence, documentation reconciliation, assumptions, validation results, and remaining boundaries for this update.

### Operate and measure

- [Observability and debugging](docs/operations/observability.md) — console multiplexer, instruction trace, GDB RSP and IDA attachment, packet logs, profiling, logging, checkpoint-assisted diagnosis, and backend capability boundaries.
- [Checkpoints and restore](docs/operations/checkpoints.md) — whole-machine `.rxc`, legacy `--resume`, interactive/signal/count triggers, output selection, safe points, device state, compatibility, and failure diagnosis.
- [Performance and benchmarking](docs/operations/performance.md) — repository benchmarks, interpretation of historical throughput claims, build normalization, interpreter/JIT/backend measurement, PGO, fallback accounting, and result templates.

### Exact reference

- [Command-line reference](docs/reference/command-line.md) — every current CLI option, accepted values, precedence, feature dependencies, checkpoint semantics, and complete examples.
- [TOML configuration reference](docs/reference/configuration.md) — file schema, exact enum spellings, defaults, profile selectors, load/entry fields, validation, and CLI precedence.
- [Cargo features and build profiles](docs/reference/build-features.md) — root feature table, recommended combinations, host gating, release profile, compiler baseline, workspace relationship, and C API feature-name differences.
- [Environment variables](docs/reference/environment-variables.md) — logging, JIT diagnostics, machine selection, `run.sh`, compiler/PGO controls, microkernel tooling, and reproduction records.
- [Status and limitations](docs/reference/status-and-limitations.md) — consolidated execution matrix, architecture-specific qualifications, machine/device/JIT/testing boundaries, security posture, embedding scope, and licensing scope.
- [Embedding through C and C++](docs/embedding.md) — library versus full-machine scope, builds, CMake/pkg-config, lifecycle, ABI, memory/register/exit contracts, hooks, stateless analysis, threading, and downstream validation.

## Common build profiles

The root package uses Rust edition 2024. Its default features are `kvm` and `smir-jit`.

```sh
# Portable software engines only.
cargo build --release --no-default-features

# Software engines plus admitted native SMIR execution.
cargo build --release --no-default-features --features smir-jit

# Root defaults: KVM plus SMIR JIT where target-gated code applies.
cargo build --release

# Add interpreter observability surfaces.
cargo build --release --features trace,debug,profiling
```

A compiled feature is not proof that the host facility initialized or that the desired path executed. KVM still requires a compatible Linux x86-64 host and usable `/dev/kvm`; HVF requires macOS, a valid host/guest pair, and entitlement signing; native regions must pass operation, register, flag, memory, helper, control-flow, and host-feature gates.

The SMDK6410 ARMv6 machine (`--arch armv7a`) uses bounded ARM and Thumb native code on Linux x86-64 with `smir-jit`. Instructions that need device or architectural state use the board's decoded-instruction helpers. Set `RAX_NO_JIT=1` to run the interpreter for comparison.

## Testing without false confidence

```sh
# Fast local release-mode suite.
make test-quick

# Broad release suite, including the generated x86 aggregate and ignored tests.
make test

# Representative differential targets.
cargo test --release --test differential
cargo test --release --test arm_diff
cargo test --release --test hexagon_hvx_diff
cargo test --release --test riscv_diff
cargo test --release --test ebpf_diff

# Linux process emulation against checked-in Linux recordings.
cargo test --release --locked --no-default-features --features smir-jit --test user_linux
```

External-reference and host-specific tests can self-skip when `/dev/kvm`, a required host architecture or CPU feature, QEMU user-mode binary, cross-toolchain, LLVM facility, or other prerequisite is absent. Record the target, features, host/tool versions, `running N tests`, and skip output. A zero exit status alone does not establish that a comparison ran.

## Boundaries to understand before adoption

- [VM SMP](docs/reference/status-and-limitations.md#vm-smp) depends on the selected machine and backend. The VM runtime schedules online vCPUs.
- The software x86 Linux path is deliberately constrained and is not interchangeable with arbitrary KVM boot.
- AArch64 Linux is the established Arm Linux machine; the 32-bit Arm work does not currently justify a general Linux-to-shell claim.
- RISC-V and the default Hexagon machine run bare-metal programs. Hexagon Comet requires an HVM guest image with board-specific UART support.
- `rax-user` runs RV64 Linux programs without a privileged RISC-V machine. Its i386 and ARM EABI compatibility tables are partial; their fixture subsets are recorded on Linux kernels (x86-64 and arm64) under QEMU.
- Guest threads share one emulated CPU per process; child processes are host processes. The sysroot is a path overlay, and file/network operations can reach host resources.
- The public Hexagon ISA selector currently reaches `v69`, despite broader historical prose.
- Native JIT coverage is partial, host-specific, and designed to fall back to interpretation.
- A device model’s source file does not imply default attachment, guest enumeration, working interrupts/DMA, or checkpoint completeness.
- Trace, instruction profiling, code hooks, and software instruction-count triggers do not become equivalent on KVM/HVF.
- Differential agreement is not a formal proof, security certification, or exhaustive conformance result.
- The repository should not be treated as a hardened boundary for untrusted guest code without an independent threat model and review.

## Canonical repository references

- [`src/README.md`](src/README.md) — current production-source ownership map.
- [`tests/README.md`](tests/README.md) — current test-tree responsibility and target mapping.
- [`capi/README.md`](capi/README.md) — normative C/C++ API reference.
- [`docs/specifications/smir/`](docs/specifications/smir/) — derived SMIR design material; implementation remains authoritative when it lags.
- [`microkernel/`](microkernel/) — independent freestanding integration workload.
- [`.github/workflows/`](.github/workflows/) — automation that defines the actually attempted host/tool matrix.
- [`AGENTS.md`](AGENTS.md) — engineering truth hierarchy, validation rules, and false-green safeguards.

## Name

`RAX` is the x86-64 accumulator register. The project began with an x86-64 focus and retained the name as additional guest architectures were added.

## License

RAX is licensed under the [MIT License](LICENSE).
Third-party components are covered by their respective licenses; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution terms and
[SECURITY.md](SECURITY.md) for vulnerability reporting.
