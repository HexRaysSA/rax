[← Documentation home](../../README.md)

# Command-line reference

This page describes the public options exposed by the current `rax` command-line parser. The executable’s `--help` output and `src/cli/mod.rs` remain authoritative when this page lags.

`rax-user` has a separate parser in `src/bin/rax_user.rs`. Its ELF-selected
ABI, sysroot, syscall logging, environment, scheduling-slice, and host-signal
options are documented in [Linux programs](../getting-started/linux-programs.md).
It has no `--backend` or checkpoint options. Its own `--gdb PORT` waits at the
program entry and needs no Cargo feature. Its own `--arch` selects the
architecture of a universal Mach-O file.

## Invocation model

Use `--help` to list options and `--version` to print the version.

```sh
rax [OPTIONS]
```

A normal launch constructs configuration from defaults, an optional TOML file, detected image metadata, and explicit command-line values. A whole-machine checkpoint launch first reads the checkpoint’s embedded configuration and then applies explicit CLI overrides.

In ordinary launches, the practical precedence is:

```text
explicit CLI value
    > TOML configuration value
    > image detection / host-aware selection
    > built-in default
```

Do not assume that every CLI option has a TOML equivalent. Debugging, tracing, profiling, and checkpoint-trigger controls are currently CLI-only.

## Configuration input

### `--config <FILE>`

Load a TOML configuration file.

```sh
./target/release/rax --config vm.toml
```

Explicit command-line values override values loaded from the file. See [TOML configuration reference](configuration.md).

### `--arch <ARCH>`

Select the guest architecture instead of relying on image detection or the x86-64 default.

Current command-line architecture families are:

```text
x86-64
hexagon
aarch64
armv7a
armv8a32
armv5tej
cortex-m
cortex-r
riscv64
```

Clap renders enum values in kebab-case on the CLI. TOML uses the snake-case spellings documented in [TOML configuration reference](configuration.md).

The parser accepts `armv8a32` and `cortex-r`, but no backend can start them. The
launch ends with an error: without a device tree because
`--dtb` is missing, otherwise with `Unsupported architecture`.

By default, `--arch riscv64` runs bare-metal images. For
[Linux through OpenSBI](../architecture/riscv/README.md#linux-through-opensbi),
set `RAX_MACHINE=riscv-virt` and supply the firmware ELF with its Linux payload.

### `--backend <BACKEND>`

Select the execution backend:

```text
emulator
kvm
hvf
```

- `emulator` executes guest instructions through the software CPU and is the path for instruction-level tracing and software semantic work.
- `kvm` is the Linux hardware-virtualization backend. It is meaningful only on compatible hosts and guest paths.
- `hvf` selects Hypervisor.framework on supported macOS host/guest combinations and requires the `hvf` Cargo feature.

Without this option, x86-64 guests use `kvm` on Linux hosts, `hvf` on Intel macOS hosts and `emulator` elsewhere. This choice does not depend on the features in the build. All other guests use `emulator`. If the build or the host does not have the default backend, pass `--backend emulator`.

Compiling a backend and selecting its name does not guarantee host availability. Runtime initialization still depends on host architecture, operating system, permissions, entitlements, and guest combination.

### `--memory <SIZE>`

Set guest RAM. The parser accepts a byte count or a binary suffix such as `K`, `M`, `G`, `T`, `P`, or `E`, case-insensitively.

```sh
--memory 536870912
--memory 512M
--memory 2G
```

The default is 512 MiB, or 128 MiB for `--arch armv5tej` and `--hexagon-board comet`.

The minimum is 128 MiB and the maximum is 64 GiB. The maximum is lower for some guests: 256 MiB for `armv5tej` and 4 GiB for Hexagon. Comet RAM must also end at or below `0xab000000`.

### `--vcpus <COUNT>`

Set the configured vCPU count.

```sh
--vcpus 1
```

At least one vCPU is required. The runtime schedules online vCPUs. The machine and backend determine how secondary CPUs start and receive interrupts. See [VM SMP](status-and-limitations.md#vm-smp).

### Scheduling and time

Each vCPU runs on its own host thread when the machine has several vCPUs, a
wall clock and no snapshot triggers (`--snapshot-interval` or `--snapshot-at`).
In all other cases a round-robin scheduler gives each vCPU short turns. KVM
vCPUs still run at the same time during these turns.

Both retirement clocks require the software backend and reject
`--threading-mode parallel`. Only `aarch64`, `armv5tej` and `riscv64` support
`retired-with-idle`.

| Option | Behavior |
|---|---|
| `--threading-mode` | `auto` (default) and `parallel` behave the same: one host thread per vCPU when the conditions above are met. `deterministic` always uses the round-robin scheduler. Software vCPUs then run one at a time, but KVM vCPUs still run at the same time. |
| `--clock-mode` | `wall` uses host time. `retired` advances with retired instructions or packets. `retired-with-idle` also advances to timer events while idle. |
| `--quantum` | The most instructions or Hexagon packets in one slice of a software vCPU that has its own host thread. The default is 32,768, and a value of 1,000 also selects 32,768. The round-robin scheduler ignores this option. Its software vCPUs get turns of at most 1,000 instructions or packets. The exception is a machine with one x86-64 vCPU, a wall clock, no snapshot triggers and no debugger. That vCPU runs in slices of about 1 ms. Under the same conditions, the only vCPU of an AArch64, RISC-V or Hexagon machine or of a 32-bit Arm board with native code gets turns of 32,768 instructions or packets. |
| `--hvf-parallel-vcpus` | Run HVF vCPUs at the same time during round-robin turns. This matters only with `--threading-mode deterministic` or with snapshot triggers, because HVF vCPUs otherwise have their own host threads. Repeat on checkpoint resume. Use `=false` to override a file setting. |
| `--io-threads` | Host workers for the NVMe and AHCI controllers of the [optional PCI devices](#--pci-devices) (default 2). No other device uses them. I/O runs inline with a value of zero, with `--threading-mode deterministic` or with a retirement clock. |
| `--tso-policy` | Memory ordering of x86-64 guests on AArch64 hosts. `auto` (default) keeps the order that x86 guarantees while vCPUs run on several host threads, and costs nothing otherwise. `strict` always orders accesses in software. `relaxed` never does, so a guest with several vCPUs can fail. Other guests and hosts ignore the option. |

## Guest image and boot input

### `--kernel <PATH>`

Select the guest image. Depending on architecture and machine this may be:

- an uncompressed Linux ELF `vmlinux`;
- a Linux bzImage for the appropriate x86 path;
- an AArch64 Linux `Image`;
- a bare-metal ELF;
- a bootable x86 ISO, which needs `--backend emulator`;
- a machine-specific firmware or flat-binary input where that path explicitly supports it.

Only the software x86-64 CPU provides the BIOS services that an ISO's boot loader calls. On Linux the default backend for x86-64 guests is KVM, where the ISO loads but does not boot.

A kernel/image is required for an ordinary launch. It is not required when `--checkpoint` restores a self-contained whole-machine snapshot or when `--bios` boots an x86-64 PC firmware ROM.

```sh
--kernel linux/vmlinux
--kernel guests/linux/aarch64/Image
--kernel program.elf
--kernel /path/to/bootable.iso --backend emulator
```

### `--initrd <PATH>`

Select an initial ramdisk:

```sh
--initrd guests/initrd/initrd.cpio.gz
--initrd guests/linux/aarch64/initramfs.cpio
```

The path is validated during ordinary configuration. Its format must match what the selected guest kernel expects.

### `--dtb <PATH>`

Provide a device tree blob for a 32-bit Arm Linux board. The S3C64xx board of `--arch armv7a` needs one, and the boards of `--arch armv5tej` accept one.

```sh
--dtb guests/microkernel/dtb/s3c6410-smdk6410.dtb
```

The AArch64 virtual machine always generates its device tree. It ignores `--dtb` without a message.

### `--cmdline <STRING>`

Override the guest kernel command line.

```sh
--cmdline 'console=ttyS0 earlyprintk=serial,ttyS0,115200 nokaslr'
```

Built-in defaults are architecture-specific:

- x86-64: `console=ttyS0 earlyprintk=serial,ttyS0,115200 nokaslr tsc=reliable nohz=off clocksource=tsc`
- AArch64: `console=ttyAMA0 earlycon=pl011,mmio32,0x09000000`
- `armv5tej`: `console=ttyAMA0,115200`
- Hexagon Comet board: an empty line
- all other guests: the x86-64 line, which their machines do not pass to the guest

On x86-64, `rax` removes white space around the command line. The rest must be
printable ASCII and at most 4095 bytes long, or the kernel is not loaded. The
kernel can have a lower limit, which `rax` does not check: x86-64 Linux takes
2047 bytes and can crash early in the boot with a longer line.

A helper script may use a more restrictive x86 command line for the known software-boot path.

## 32-bit Arm controls

Select `--arm-board` from `versatile-pb`, `integrator-cp`, `s3c64xx` or `s5l8900`.
It has priority over [`RAX_MACHINE`](environment-variables.md#rax_machine).
With `--arch armv5tej`, use `--arm-load-addr` for a raw image's load address
and `--arm-entry` for the bare-metal entry point. The other Arm machines
ignore both options.

`--aarch32-isa` accepts these CLI spellings.

```text
v4, v4t, v5t, v5te, v5tej, xscale, iwmmxt, iwmmxt2,
v6, v6t2, v6k, v7a, v7a-virt, v7a-lpae, v8a32
```

## Hexagon controls

### `--hexagon-board <BOARD>`

Select `baremetal` (default), `monitor` for firmware or `comet` for HVM guests.

### `--hexagon-isa <VERSION>`

Select the exposed Hexagon ISA profile:

```text
v4, v5, v55, v60, v62, v65, v66, v67, v68, v69
```

The current default is `v68`.

This selector is a public configuration surface. A source file or README claim about later instructions does not automatically extend the accepted selector values.

### `--hexagon-endian <ENDIAN>`

Select:

```text
little
big
```

The default is little-endian.

### `--hexagon-entry <ADDRESS>`

Override the program entry address. Addresses accept conventional numeric notation, including hexadecimal forms such as:

```sh
--hexagon-entry 0x10000
```

Prefer ELF entry metadata unless the selected image and machine intentionally require an override.

### `--hexagon-load-addr <ADDRESS>`

Override the address at which a flat image is loaded:

```sh
--hexagon-load-addr 0x10000
```

An ELF image is loaded at the addresses in its program headers. It ignores this option without a message. The Comet board (`--hexagon-board comet`) accepts only raw images and rejects an ELF file.

Entry and load addresses are independent. Setting one does not necessarily set the other.

## Tracing and debugging

### `--trace <FILE>`

Write an instruction trace of an x86-64 guest on the software emulator. For other guests and backends the file stays empty.

```sh
cargo build --release --features trace
./target/release/rax ... --backend emulator --trace boot.trace
```

The `trace` Cargo feature is required. A build without it rejects the option.

### `--record <FILE>`

Record the executed instructions of a guest in FILE, in the `.rxt` format. An existing file is replaced.

```sh
./target/release/rax ... --backend emulator --record boot.rxt --record-limit 1000000
```

This works for every guest on the software emulator and needs no Cargo feature. Other backends are rejected. With `--threading-mode auto`, several vCPUs take turns while they are recorded. The other `--record-*` options select what to record. `rax-recording info boot.rxt` describes the file. See [Execution recordings](../operations/observability.md#execution-recordings).

### `--gdb <PORT>`

Start a GDB Remote Serial Protocol server:

```sh
cargo build --release --features debug
./target/release/rax ... --backend emulator --gdb 1234
```

The `debug` feature is required.

A debugger can stop and continue every guest and read its registers and memory. Single-step and breakpoints work only for x86-64 and Hexagon guests on the software backend. Intel HVF supports single-step without breakpoints, and KVM supports neither. See the [backend capability matrix](../operations/observability.md#backend-capability-matrix).

### `--wait-gdb`

Wait for a debugger connection before starting guest execution. This is normally paired with `--gdb`:

```sh
--gdb 1234 --wait-gdb
```

### `--gdb-trace`

Enable packet-level logging for the GDB RSP path. Internally, this augments the tracing filter for the debugger module. Use it only with `--gdb`; packet logs can be verbose and can contain guest addresses or data.

General logging is also controlled with `RUST_LOG`:

```sh
RUST_LOG=debug ./target/release/rax ...
RUST_LOG=rax_vm::debug::gdb=trace ./target/release/rax ... --gdb 1234
```

## Snapshots and restore

### `--snapshot-interval <N>`

Request a checkpoint `N` software retirements after the last automatic
capture. An exact-count capture restarts the interval. `0` disables interval
checkpoints.

```sh
--snapshot-interval 10000000
```

This facility belongs to the software execution/VM control path. Do not assume hardware virtualization exposes the same retirement count or trigger semantics.

### `--snapshot-at <N,N,...>`

Request checkpoints at exact instruction counts:

```sh
--snapshot-at 1000000,5000000,10000000
```

The values are a comma-separated list of positive software retirement counts
across all guest CPUs. A trigger can end the current CPU's scheduling turn
early. The checkpoint records the next CPU in that schedule.

### `--snapshot-dir <DIR>`

Select the directory for interval and exact-count snapshots:

```sh
mkdir -p snapshots
./target/release/rax ... --snapshot-interval 10000000 --snapshot-dir snapshots
```

The current default is the working directory. `rax` does not create the directory. If it is missing, the run ends with an error at the first snapshot.

### `--snapshot-out <FILE>`

Select the destination used by interactive or signal-triggered checkpoints:

```sh
--snapshot-out checkpoint.rxc
```

This is the target for `Ctrl-A s` and the supported signal-triggered save path.

### `--checkpoint <FILE>`

Restore a self-contained whole-machine `.rxc` checkpoint:

```sh
./target/release/rax --checkpoint machine.rxc
```

The checkpoint carries embedded machine configuration and state, so `--kernel` is not needed. A `--config` file is parsed, but its settings are ignored.

Command-line values have different effects on restore:

- Host settings such as `--threading-mode`, `--io-threads` and the snapshot options apply. The threading mode, quantum, I/O threads and HVF scheduling are not saved in the checkpoint. They return to their defaults unless you repeat them.
- `--kernel`, `--initrd`, `--cmdline` and `--clock-mode` have no effect.
- The backend must be the one that wrote the checkpoint. A different architecture, RAM size, vCPU count or device set is also rejected.

See [Checkpoints and restore](../operations/checkpoints.md).

### `--resume <FILE>`

Restore only the state of a `.rxc` checkpoint, into a machine that you describe with the ordinary options:

```sh
./target/release/rax \
    --kernel linux/vmlinux \
    --initrd guests/initrd/initrd.cpio.gz \
    --resume checkpoint.rxc
```

Unlike `--checkpoint`, this path rebuilds a machine from ordinary configuration and then restores state into it. Do not use the names interchangeably.

## Optional platform devices

### `--pci-devices`

Attach the current aggregate set of optional PC PCI devices.

```sh
./target/release/rax ... --pci-devices
```

The switch currently covers the repository’s optional e1000, AHCI, NVMe, AC'97, and UHCI attachment path. It is not a per-device list and does not imply that every model in `crates/devices/src/` is attached or guest-validated. See [Device architecture](../architecture/devices.md).

### Raw disk images

Attach a nonempty raw file whose size is a multiple of 512 bytes. Each
x86 storage controller accepts its own image, write policy and size limit.

| Controller | Path | Write policy | Size limit |
|---|---|---|---|
| NVMe | `--nvme-image` | `--nvme-image-mode` | `--nvme-image-limit` |
| AHCI | `--ahci-image` | `--ahci-image-mode` | `--ahci-image-limit` |
| IDE primary master (`--bios`) | `--ide-image` | `--ide-image-mode` | `--ide-image-limit` |

The default is `copy-on-write` with a 4 GiB limit per image. The other
modes are `read-only` and `read-write`.

## Real-firmware PC boot

These options select the real-firmware PC platform (`i440FX` + `PIIX3`/`PIIX4` + headless `StdVGA`) and require `--arch x86-64 --backend emulator`. `--bios` is rejected on `kvm` and `hvf`.

| Option | Behavior |
|---|---|
| `--bios <PATH>` | System BIOS ROM image (power of two, 64 KiB–4 MiB, e.g. SeaBIOS `bios-256k.bin`) mapped at `0xFFFF_FFF0` and shadowed via i440FX PAM0–PAM6. |
| `--vga-bios <PATH>` | Optional PCI Expansion ROM for `00:02.0` StdVGA (e.g. `vgabios-stdvga.bin`). |
| `--ide-image <PATH>` | Raw disk image attached to Primary IDE Master (`ide0-hd0`), paired with `--ide-image-mode` and `--ide-image-limit`. |
| `--cdrom <PATH>` | Read-only ISO-9660/UDF CD-ROM image attached to Secondary IDE Master (`ide1-cd0`). |
| `--boot-order <ORDER>` | SeaBIOS OpenFirmware boot priority (`c` = HDD first, `d` = CD-ROM first, `cd`, `dc`). |
| `--no-reboot` | Exit cleanly (status 0) on a guest OS reboot (`0xCF9`/`0x92`/i8042 `0xFE`/triple fault with `CMOS[0x0F] == 0`) instead of resetting to `0xFFFF_FFF0`. |
| `--debugcon <PATH>` | Write debug console port bytes to a host file instead of stderr. |
| `--debugcon-port <PORT>` | I/O port for the debug console (decimal or `0x`-prefixed hex; default `0xE9`, use `0x402` for SeaBIOS debug output). |

Without `--bios`, an x86-64 machine checks the files of `--ide-image` and
`--cdrom` but does not attach them, and it prints no message. `--vga-bios` without
`--bios` is an error.

## Profiling

### `--profile`

Count the instructions of an x86-64 guest on the software emulator. Other guests and backends produce an empty report.

```sh
cargo build --release --features profiling
./target/release/rax ... --backend emulator --profile
```

The executable reports an error if profiling was not compiled. Interrupting the
run with `SIGINT` [keeps the profile](../operations/observability.md#profiling)
and exits with code 0.

### `--profile-output <FILE>`

Write machine-readable profile output, currently JSON:

```sh
--profile --profile-output profile.json
```

### `--profile-interval <N>`

Control periodic live profile reporting by instruction count:

```sh
--profile --profile-interval 10000000
```

Use `0` to disable periodic reporting while retaining end-of-run profiling, where supported by the implementation.

## Architecture detection and defaults

When neither `--arch` nor the `arch` field is given, `--hexagon-board` or the `hexagon_board` field selects a Hexagon guest. Without a Hexagon board, the configuration layer examines known image metadata:

- AArch64 Linux `Image` magic;
- ELF `e_machine` values for x86-64, Arm/AArch64, Hexagon, and RISC-V.

Unknown images fall back to x86-64. A raw image or ISO may therefore need an explicit architecture even when the operator considers it obvious.

The guest architecture and the host then select the [default backend](#--backend-backend). A default launch of an x86-64 guest on Linux fails with `KVM backend not available` in a build without `kvm`. Pass `--backend emulator` in that case.

## Complete examples

### Portable bundled AArch64 guest

```sh
./target/release/rax \
    --arch aarch64 \
    --backend emulator \
    --memory 512M \
    --kernel guests/linux/aarch64/Image \
    --initrd guests/linux/aarch64/initramfs.cpio
```

### Software x86 with trace and snapshots

This example needs a build with the `trace` feature.

```sh
mkdir -p snapshots
./target/release/rax \
    --arch x86-64 \
    --backend emulator \
    --memory 1G \
    --kernel linux/vmlinux \
    --initrd guests/initrd/initrd.cpio.gz \
    --trace boot.trace \
    --snapshot-at 1000000,10000000 \
    --snapshot-dir snapshots \
    --snapshot-out manual.rxc
```

### Whole-machine restore with an intentional output override

```sh
./target/release/rax \
    --checkpoint manual.rxc \
    --snapshot-out resumed.rxc
```

### Real-firmware PC boot with SeaBIOS

```sh
./target/release/rax \
    --arch x86-64 \
    --backend emulator \
    --memory 2G \
    --vcpus 2 \
    --bios /usr/share/seabios/bios-256k.bin \
    --vga-bios /usr/share/seabios/vgabios-stdvga.bin \
    --cdrom /path/to/boot.iso \
    --ide-image /path/to/disk.raw \
    --ide-image-mode read-write \
    --boot-order dc \
    --no-reboot \
    --debugcon seabios.log \
    --debugcon-port 0x402
```

### Hexagon bare-metal

```sh
./target/release/rax \
    --arch hexagon \
    --backend emulator \
    --kernel program.elf \
    --hexagon-isa v68 \
    --hexagon-endian little
```

## CLI-only versus TOML

The current TOML schema covers guest/machine construction fields. These notable options are CLI-only:

- trace output;
- GDB port, wait mode, and packet tracing;
- checkpoint trigger/output controls;
- whole-machine checkpoint and legacy resume input;
- profiling enablement and output controls.

Keep operational/debugging state outside persistent machine configuration unless the implementation schema is deliberately extended.

## Instruction oracle (`rax-isa-oracle`)

`rax-isa-oracle ISA BYTES` decodes an instruction or a packet and prints a JSON
record. It starts no guest. `ISA` is `x86-64`, `x86`, `arm`, `hexagon`, `riscv`,
`ebpf`, `sbpf` or `smir`. `BYTES` is hexadecimal, in the order in memory.

```sh
./target/release/rax-isa-oracle x86-64 4801d8c3 --pretty
./target/release/rax-isa-oracle arm 0100a0e3 --arm-state aarch32 --arm-isa v5te
./target/release/rax-isa-oracle riscv 13050500 --riscv-xlen rv32 --riscv-isa rv64i
```

| Option | Default | Meaning |
|---|---|---|
| `--pc <PC>` | `0x1000` | Address of the first byte, from which branch targets are computed |
| `--bytes-file <FILE>` | none | Reads the bytes from a file. `BYTES` is still required, but ignored |
| `--x86-code-size <BITS>` | `64` | `64`, `32` or `16`. Code of 32 and 16 bits is decoded only for its length and control flow |
| `--arm-state <STATE>` | `aarch64` | `aarch64`, `aarch32` or `thumb` |
| `--arm-isa <ISA>` | none | Revision or core for 32-bit Arm code, for example `v5te` |
| `--hexagon-isa <VERSION>` | `v68` | `v4` to `v69`, as for [`rax`](#--hexagon-isa-version) |
| `--hexagon-endian <ENDIAN>` | `little` | `little` or `big` |
| `--riscv-xlen <XLEN>` | `rv64` | `rv32` or `rv64` |
| `--riscv-isa <PROFILE>` | `rv64gc` | `rv64gc`, `rv64imac` or `rv64i` |
| `--ebpf-dialect <DIALECT>`, `--ebpf-endian <ENDIAN>` | see [eBPF](../architecture/ebpf/README.md#stateless-oracle-rax-isa-oracle) | Dialect and byte order of eBPF code |
| `--smir-source <ARCH>` | `x86-64` | Architecture of the bytes for the `smir` ISA |
| `--no-smir` | off | Leaves the lifted SMIR out of the record |
| `--seed-json <FILE>` | none | Executes the instruction with registers and memory from this file and adds the effects |
| `--pretty` | off | Indents the JSON |

A build contains only the guests of its [Cargo features](build-features.md). For
another ISA, the program ends with an error that names the missing feature.

## Related pages

- Build the required feature: [Building](../getting-started/building.md)
- Persistent fields: [TOML configuration reference](configuration.md)
- Tools and snapshot semantics: [Observability and debugging](../operations/observability.md)
- Machine compatibility: [Status and limitations](status-and-limitations.md)
