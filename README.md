<h1 align="center">
  <img width="128" src="./docs/assets/ida.png" alt="rax" /><br>
  rax
</h1>

<p align="center">
  RAX is a multi-architecture emulation, virtualization, and binary analysis framework written in Rust.
  It combines instruction lifting, a shared intermediate representation, optimizing JIT compilation,
  and hardware-assisted virtualization to support execution from individual instructions to complete
  operating systems.
</p>

Use `rax` to boot a guest OS or run a bare-metal image. Use `rax-user` to run
Linux ELF, macOS Mach-O or Windows PE programs without booting a guest kernel.
The [C and C++ API](docs/embedding.md) supports embedding and instruction analysis.

RAX powers CPU emulation in Hex-Rays IDA Assist. Programs run with `rax-user` can access host files and networks. Do not rely on emulation for isolation.

## Start with a checked-in guest

On Arm64 or x86-64 Linux and macOS hosts, boot the bundled AArch64 Linux image
in the software emulator. The [x86-64 build](.cargo/config.toml) targets x86-64-v3.

```sh
cargo build --release --no-default-features --features all-guests,all-personalities

./target/release/rax \
    --arch aarch64 \
    --backend emulator \
    --kernel guests/linux/aarch64/Image \
    --initrd guests/linux/aarch64/initramfs.cpio
```

The guest prints `booted to userspace` on your terminal when it reaches
the bundled init program. Press `Ctrl-A`, then `h`, for help or
`Ctrl-A`, then `x`, to stop. See [Getting started](docs/getting-started/overview.md)
for prerequisites and other guests.

## Supported guests

| Guest | What you can run |
| --- | --- |
| [x86-64](docs/architecture/x86_64/README.md) | Linux kernels, El Torito boot images, and real-firmware PC guests (`--bios`, e.g. SeaBIOS) |
| [Arm](docs/architecture/arm/README.md) | AArch64 Linux and 32-bit Arm board images |
| [Hexagon](docs/architecture/hexagon/README.md) | Bare-metal ELF and [Comet HVM Linux](docs/architecture/hexagon/README.md#booting-comet-linux) |
| [RISC-V RV64](docs/architecture/riscv/README.md) | Bare-metal ELF and [SMP Linux via OpenSBI](docs/architecture/riscv/README.md#linux-through-opensbi) |
| [eBPF and Solana SBPF](docs/architecture/ebpf/README.md) | RFC 9669 bytecode and SBPF V0-V4 programs, through the Rust library only |

eBPF and SBPF programs run through the Rust module `rax::isa::ebpf`. The `rax`
and `rax-user` commands and the C API cannot start them. The `rax-isa-oracle`
command analyzes eBPF and SBPF instruction bytes, but it does not load programs.

### User-mode programs

- [Linux ELF](docs/getting-started/linux-programs.md) on Linux and macOS supports x86-64, AArch64 and RV64, with partial i386 and Arm EABI compatibility. Guest threads can run in parallel or use `--threading-mode deterministic` for single-threaded execution.
- [macOS Mach-O](docs/architecture/user-mode/darwin.md) supports x86-64 and arm64 guests using macOS system libraries. On Linux hosts, arm64 programs run from a [guest root made from a Mac](docs/architecture/user-mode/darwin.md#linux-hosts), without sockets, IOKit or system services.
- [Windows PE](docs/architecture/user-mode/windows.md) runs on Windows and Unix hosts. Windows uses installed system DLLs by default. Select `--windows-libraries builtin` for portable DLL services.

## Documentation

### Build and run

- [Getting started](docs/getting-started/overview.md)
- [Building](docs/getting-started/building.md)
- [Linux guests](docs/getting-started/linux-guests.md)
- [Bare-metal programs and bootable ISOs](docs/getting-started/bare-metal-and-iso.md)
- [Troubleshooting](docs/troubleshooting.md)

### Handset examples

- [Sony Ericsson K300i](docs/development/k300i.md)
- [Samsung GT-B2710](docs/development/gt-b2710.md)

### Runtime architecture

- [Architecture overview](docs/architecture/overview.md)
- [User-mode emulation](docs/architecture/user-mode.md)
- [Machines and boot](docs/architecture/machines.md)
- [Devices and platform wiring](docs/architecture/devices.md)
- [SMIR and native execution](docs/architecture/smir.md)

### Verification and development

- [Verification model](docs/development/verification.md)
- [Test target map](docs/development/testing/README.md)
- [Generated suites](docs/development/generated-suites.md)
- [Microkernel harness](docs/development/microkernel.md)
- [Repository layout and ownership](docs/reference/repository-layout.md)
- [Documentation policy](docs/documentation-policy.md)
- [Capability review (23 December 2026)](docs/development/capability-review-2026-12-23.md)
- [Capability review (26 September 2026)](docs/development/capability-review-2026-09-26.md)

### Operate and measure

- [Observability and debugging](docs/operations/observability.md)
- [Checkpoints and restore](docs/operations/checkpoints.md)
- [Performance and benchmarking](docs/operations/performance.md)

### Exact reference

- [Command-line reference](docs/reference/command-line.md)
- [TOML configuration reference](docs/reference/configuration.md)
- [Cargo features and build profiles](docs/reference/build-features.md)
- [Environment variables](docs/reference/environment-variables.md)
- [Status and limitations](docs/reference/status-and-limitations.md)
- [Embedding through C and C++](docs/embedding.md)

## Common build profiles

The root package uses Rust edition 2024. Its default features are `all-guests`, `all-personalities`, `kvm` and `smir-jit`.

```sh
# Portable software engines only.
cargo build --release --no-default-features --features all-guests,all-personalities

# Software engines plus admitted native SMIR execution.
cargo build --release --no-default-features --features all-guests,all-personalities,smir-jit

# Root defaults: KVM plus SMIR JIT where target-gated code applies.
cargo build --release

# Enable tracing, GDB support and profiling.
cargo build --release --features trace,debug,profiling
```

The RAX KVM backend requires Linux x86-64 and access to `/dev/kvm`.
On macOS, Hypervisor.framework requires the `hvf` feature, a supported
host and guest combination, and the hypervisor entitlement.
The SMIR JIT compiles supported regions on x86-64 and AArch64 hosts and falls
back to interpretation elsewhere.

## Testing

```sh
# Default release-mode suite.
make test-quick

# Broad release suite, including the x86-64 instruction aggregate and ignored tests.
make test

# x86-64 comparison against KVM on Linux.
cargo test --release --test differential

# Linux hosts with the corresponding reference tools.
cargo test --release --test arm_diff
cargo test --release --test hexagon_hvx_diff
cargo test --release --test riscv_diff

# eBPF and SBPF comparisons, including checked-in reference results.
cargo test --release --test ebpf_diff

# Linux process emulation against checked-in Linux recordings.
cargo test --release --locked --no-default-features --features all-guests,all-personalities,smir-jit --test user_linux
```

Differential tests compare guest results with a reference implementation,
hardware or recorded outputs.
Check test counts and skip messages. Missing tools or host features can leave
a passing suite with no reference comparisons.

## Limitations

- [VM SMP](docs/reference/status-and-limitations.md#vm-smp) depends on the machine and backend.
- Device support, tracing and checkpoint coverage vary by backend. See [Status and limitations](docs/reference/status-and-limitations.md) for details.

## Canonical repository references

- [`src/README.md`](src/README.md) — source layout and module ownership.
- [Workspace boundaries](docs/architecture/workspace.md) and [migration checks](docs/development/repository-migration.md).
- [`tests/README.md`](tests/README.md) — test layout and target mapping.
- [`capi/README.md`](capi/README.md) — C and C++ API guide. [`rax.h`](capi/include/rax.h) defines the C ABI.
- [`docs/specifications/smir/`](docs/specifications/smir/) — SMIR design notes. [`crates/smir/`](crates/smir/) defines current behavior.
- [`docs/specifications/rxt/`](docs/specifications/rxt/README.md) — draft format of execution recordings, implemented in [`crates/record/`](crates/record/).
- [`guests/microkernel/`](guests/microkernel/) — independent freestanding integration workload.
- [`.github/workflows/`](.github/workflows/) — CI configurations and host matrices.
- [`AGENTS.md`](AGENTS.md) — engineering truth hierarchy, validation rules, and false-green safeguards.

## Name

`RAX` is the x86-64 accumulator register. The project began with an x86-64 focus and retained the name as additional guest architectures were added.

## License

RAX is licensed under the [MIT License](LICENSE).
Third-party components are covered by their respective licenses; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution terms and
[SECURITY.md](SECURITY.md) for vulnerability reporting.
