<h1 align="center">
  <img width="128" src="./assets/ida.png" alt="rax" /><br>
  rax
</h1>

<p align="center">
  RAX is a multi-architecture emulation, virtualization, and binary analysis framework written in Rust.
  It combines instruction lifting, a shared intermediate representation, optimizing JIT compilation,
  and hardware-assisted virtualization to support execution from individual instructions to complete
  operating systems.
</p>

Use `rax` to boot a guest OS or run a bare-metal image. Use `rax-user` to run
Linux ELF or Windows PE programs without booting a guest kernel.
The [C and C++ API](docs/embedding.md) supports embedding and instruction analysis.

RAX powers CPU emulation in Hex-Rays IDA Assist. Guest programs can access host files and networks. Do not rely on emulation for isolation.

## Start with a checked-in guest

On 64-bit Linux or macOS, boot the bundled AArch64 Linux image in the software emulator.

```sh
cargo build --release --no-default-features

./target/release/rax \
    --arch aarch64 \
    --backend emulator \
    --kernel linux-aarch64/Image \
    --initrd linux-aarch64/initramfs.cpio
```

The serial console uses your terminal. Press `Ctrl-A`, then `h`, for help or
`Ctrl-A`, then `x`, to stop. See [Getting started](docs/getting-started/overview.md)
for prerequisites and other guests.

## Supported guests

| Guest | What you can run |
| --- | --- |
| [x86-64](docs/architecture/x86_64/README.md) | Linux kernels and legacy bootable ISOs |
| [Arm](docs/architecture/arm/README.md) | AArch64 Linux and 32-bit Arm board images |
| [Hexagon](docs/architecture/hexagon/README.md) | Bare-metal ELF and [Comet HVM Linux](docs/architecture/hexagon/README.md#booting-comet-linux) |
| [RISC-V RV64](docs/architecture/riscv/README.md) | Bare-metal ELF with a serial console |
| [eBPF and Solana SBPF](docs/architecture/ebpf/README.md) | RFC 9669 programs and SBPF V0-V4 contracts |

### User-mode programs

- [Linux ELF](docs/getting-started/linux-programs.md) on Linux and macOS supports x86-64, AArch64 and RV64, with partial i386 and 32-bit Arm compatibility.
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

KVM requires Linux x86-64 and access to `/dev/kvm`. Hypervisor.framework
requires macOS, a supported host and guest combination, and entitlement signing.
The SMIR JIT compiles supported regions on x86-64 and AArch64 hosts and falls
back to interpretation elsewhere.

## Testing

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

Differential tests compare guest state against a reference engine or CPU.
Check test counts and skip messages. Missing tools or host features can leave
a passing suite with no reference comparisons.

## Limitations

- RV64 supports Linux programs through `rax-user`. The RV64 machine cannot boot Linux.
- [VM SMP](docs/reference/status-and-limitations.md#vm-smp) depends on the machine and backend. Linux user-mode threads share one emulated CPU per process.
- Device support, tracing and checkpoint coverage vary by backend. See [Status and limitations](docs/reference/status-and-limitations.md) for details.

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
