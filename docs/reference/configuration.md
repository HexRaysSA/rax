[← Documentation home](../../README.md)

# TOML configuration reference

Use `--config` to load machine, scheduling, boot and storage settings from TOML.
Debugging, tracing, profiling and checkpoint triggers are CLI options.

## Precedence

For an ordinary launch:

```text
CLI override > TOML value > image/host detection > built-in default
```

For `--checkpoint`, the checkpoint’s embedded configuration is the starting point, followed by explicit CLI overrides. A TOML file given together with `--checkpoint` is parsed, but its settings are ignored. Host settings such as the threading mode, quantum and I/O threads are not in the checkpoint. Set them [on the command line](command-line.md#--checkpoint-file).

A configuration file does not prevent image detection from filling an omitted architecture. To eliminate ambiguity in reproducible scripts, specify both `arch` and `backend`.

## Minimal examples

### Software x86-64

```toml
arch = "x86_64"
backend = "emulator"
memory = "512M"
vcpus = 1
kernel = "linux/vmlinux"
initrd = "guests/initrd/initrd.cpio.gz"
cmdline = "console=ttyS0 earlyprintk=serial,ttyS0,115200 nokaslr tsc=reliable nohz=off clocksource=tsc"
```

```sh
./target/release/rax --config x86.toml
```

### Bundled AArch64 Linux

```toml
arch = "aarch64"
backend = "emulator"
memory = "512M"
kernel = "guests/linux/aarch64/Image"
initrd = "guests/linux/aarch64/initramfs.cpio"
cmdline = "console=ttyAMA0 earlycon=pl011,mmio32,0x09000000"
```

### RISC-V bare-metal

```toml
arch = "riscv64"
backend = "emulator"
memory = "512M"
kernel = "program.elf"
```

### Hexagon bare-metal

```toml
arch = "hexagon"
backend = "emulator"
memory = "512M"
kernel = "program.elf"
hexagon_isa = "v68"
hexagon_endian = "little"
```

## Core fields

### `arch`

Guest architecture. TOML uses snake-case values:

```text
x86_64
hexagon
aarch64
armv7a
armv8a32
armv5tej
cortex_m
cortex_r
riscv64
```

The architecture chooses a CPU family and influences machine selection. It does not promise that every architecture has a Linux-capable board. The file accepts `armv8a32` and `cortex_r`, but no backend can start them.

### `backend`

Execution backend:

```text
kvm
emulator
hvf
```

The [default](command-line.md#--backend-backend) depends on the host and the guest architecture, so explicit configuration is preferable for reproducible use. Unsupported host/guest combinations fail validation or initialization rather than silently becoming equivalent to the requested backend.

### `memory`

Guest RAM as a quoted string with a byte count or a suffixed size:

```toml
memory = "512M"  # Equivalent to "536870912"
```

A bare TOML integer is rejected.

The default is 512 MiB, or 128 MiB for `arch = "armv5tej"` and `hexagon_board = "comet"`. Values must be between 128 MiB and 64 GiB. `armv5tej` allows at most 256 MiB and Hexagon at most 4 GiB. Comet RAM must also end at or below `0xab000000`.

### `vcpus`

Configured virtual-CPU count:

```toml
vcpus = 1
```

The minimum is one, and Comet requires exactly one. The runtime schedules online vCPUs. The machine and backend determine how secondary CPUs start and receive interrupts. See [VM SMP](status-and-limitations.md#vm-smp).

### `kernel`

Path to the primary guest image:

```toml
kernel = "linux/vmlinux"
```

The file is required and validated for an ordinary launch. Whole-machine checkpoint restore is the exception because RAM and machine state are loaded from the checkpoint.

### `initrd`

Optional initial ramdisk:

```toml
initrd = "guests/initrd/initrd.cpio.gz"
```

### `cmdline`

Guest kernel command line:

```toml
cmdline = "console=ttyS0 earlyprintk=serial,ttyS0,115200 nokaslr"
```

Architecture-specific built-in defaults are used when this field is absent.

### `pci_devices`

Attach the aggregate optional PCI set on the supported PC path:

```toml
pci_devices = true
```

This is equivalent to `--pci-devices`. Attaching a raw disk image also enables
the PCI devices. An explicit `pci_devices = false` conflicts with the image
unless overridden on the CLI.

## Hexagon fields

### `hexagon_isa`

Accepted profiles:

```text
v4
v5
v55
v60
v62
v65
v66
v67
v68
v69
```

Default:

```toml
hexagon_isa = "v68"
```

The public selector’s upper bound is an interface fact. If source contains semantics associated with a later manual revision, document that separately rather than inventing a configuration value.

### `hexagon_endian`

```text
little
big
```

Default: `little`.

### `hexagon_entry`

Optional explicit entry address:

```toml
hexagon_entry = "0x10000"  # Equivalent to "65536"
```

Every address field takes a quoted string with a decimal or `0x` value. A bare TOML integer is rejected.

### `hexagon_load_addr`

Optional explicit load address:

```toml
hexagon_load_addr = "0x10000"
```

Do not override ELF metadata without a machine-specific reason.

## Arm ISA selectors

Only `aarch32_isa` changes the emulated CPU. `aarch64_isa`, `cortexm_isa` and `cortexr_isa` are accepted and saved in checkpoints, but currently have no effect. A profile name is not a blanket statement that every optional extension associated with that architecture revision is implemented.

### `aarch64_isa`

Accepted values:

```text
v8_0
v8_1
v8_2
v8_3
v8_4
v8_5
v8_6
v8_7
v8_8
v9_0
v9_1
v9_2
v9_3
v9_4
```

Default: `v8_0`.

### `aarch32_isa`

Accepted values:

```text
v4
v4_t
v5_t
v5_t_e
v5_t_e_j
xscale
iwmmxt
iwmmxt2
v6
v6_t2
v6_k
v7_a
v7_a_virt
v7_a_lpae
v8_a32
```

The default is `v7_a`. Selecting `arch = "armv5tej"` changes it to `v5_t_e_j`.

On the software S3C64xx and S5L8900 machines, `v6` and `v6_k` select
ARM1176-style D16 VFPv2 capabilities and A32 FP instruction rules.
`v6_t2` selects D16 VFPv2 with A32 and T32 FP instruction rules.
Guest initialization enables CP10 and CP11 in CPACR before using VFP
system registers, then sets `FPEXC.EN` to enable FP data instructions.
The three Armv7-A settings select D32 VFPv4 and Advanced SIMD, including
half-precision conversion. The `v8_a32` setting also exposes half-precision
arithmetic and the Armv8 FP and Advanced SIMD encodings implemented by RAX.
`v7_a_virt`, `v7_a_lpae` and `v8_a32` include the EL2 FP control registers.
The VFPv2 settings use RAX's synchronous floating-point exception interface.
[AArch32 FP profile details](../development/a32-fp-controls.md#arm1176-style-vfpv2-selection)
[EL2 FP controls](../development/a32-fp-controls.md#configured-armv7-a-el2-and-platform-hstr)

### `cortexm_isa`

Accepted values:

```text
v6_m
v7_m
v7_e_m
v8_m_baseline
v8_m_mainline
v8_1_m
```

Default: `v7_m`.

### `cortexr_isa`

Accepted values:

```text
v7_r
v8_r
v8_r64
```

Default: `v7_r`.

## Arm load and platform fields

`arm_entry` and `arm_load_addr` apply only to `arch = "armv5tej"`. The other Arm machines ignore them.

### `arm_entry`

Optional Arm entry address:

```toml
arm_entry = "0x80000"
```

### `arm_load_addr`

Optional Arm load address:

```toml
arm_load_addr = "0x80000"
```

### `arm_dtb`

Path to a device tree blob for a 32-bit Arm Linux board:

```toml
arm_dtb = "guests/microkernel/dtb/s3c6410-smdk6410.dtb"
```

This is the TOML equivalent of the CLI `--dtb` input. The S3C64xx board needs a device tree, either from this field or from `dtbs/s3c6410-smdk6410.dtb` next to the kernel. The ARMv5TEJ boards accept one. The AArch64 virtual machine generates its device tree and ignores the field.

## Storage and PC firmware

Use `[storage.nvme]`, `[storage.ahci]`, `[storage.ide_primary]`, or `[storage.cdrom]` for x86 disk and ISO images.
Paths are relative to the configuration file. Each table requires `path`.
The optional `mode` accepts `read_only`, `read_write` or `copy_on_write`.
The optional `max_bytes` takes a quoted size like `memory`. The example shows the default mode and size limit.

```toml
[storage.nvme]
path = "disk.raw"
mode = "copy_on_write"
max_bytes = "4G"
```

Top-level PC firmware fields (`bios`, `vga_bios`, `cdrom`, `boot_order`, `no_reboot`, `debugcon`, `debugcon_port`) configure the `--bios` real-firmware PC platform on `arch = "x86_64"` and `backend = "emulator"`. Relative `bios`, `vga_bios`, `cdrom`, and `debugcon` paths are resolved relative to the TOML file.

## Full schema table

| Field | Type | Built-in behavior | CLI equivalent |
|---|---|---|---|
| `arch` | architecture enum | detected from known image metadata, otherwise x86-64 | `--arch` |
| `backend` | backend enum | selected by [host and guest architecture](command-line.md#--backend-backend) | `--backend` |
| `memory` | quoted size | 512 MiB, or 128 MiB for ARMv5TEJ and Comet. See [limits](#memory). | `--memory` |
| `vcpus` | integer | 1 | `--vcpus` |
| `threading_mode` | enum | `auto`, also accepts `parallel` and `deterministic` | `--threading-mode` |
| `clock_mode` | enum | `wall` by default. See [scheduling restrictions](command-line.md#scheduling-and-time) for `retired` and `retired_with_idle`. | `--clock-mode` |
| `quantum` | integer | At most 32,768 instructions or packets in a slice of software vCPUs with their own host threads. A value of 1,000 also selects 32,768. The [round-robin scheduler](command-line.md#scheduling-and-time) ignores this value. | `--quantum` |
| `hvf_parallel_vcpus` | boolean | false | `--hvf-parallel-vcpus` |
| `io_threads` | integer | 2 workers for the NVMe and AHCI controllers. I/O runs inline with zero, with `deterministic` threading or with a retirement clock. | `--io-threads` |
| `tso_policy` | enum | `auto`, also accepts `strict` and `relaxed`. See [memory ordering](command-line.md#scheduling-and-time) of x86-64 guests on AArch64 hosts. | `--tso-policy` |
| `kernel` | path | required for ordinary launch unless `bios` is set | `--kernel` |
| `initrd` | path | optional | `--initrd` |
| `cmdline` | string | architecture-specific default | `--cmdline` |
| `hexagon_board` | enum | `baremetal`, also accepts `comet` and `monitor` | `--hexagon-board` |
| `hexagon_isa` | enum | V68 | `--hexagon-isa` |
| `hexagon_endian` | enum | little | `--hexagon-endian` |
| `hexagon_entry` | address | image/machine-derived | `--hexagon-entry` |
| `hexagon_load_addr` | address | image/machine-derived | `--hexagon-load-addr` |
| `aarch64_isa` | enum | V8.0, no effect | no direct CLI selector |
| `aarch32_isa` | enum | `v7_a` or `v5_t_e_j` for ARMv5TEJ | `--aarch32-isa` |
| `arm_board` | enum | `versatile_pb`, `integrator_cp`, `s3c64xx` or `s5l8900` | `--arm-board` |
| `cortexm_isa` | enum | V7-M, no effect | no direct CLI selector |
| `cortexr_isa` | enum | V7-R, no effect | no direct CLI selector |
| `arm_entry` | address | image/machine-derived, ARMv5TEJ only | `--arm-entry` |
| `arm_load_addr` | address | image/machine-derived, ARMv5TEJ only | `--arm-load-addr` |
| `arm_dtb` | path | [needed by S3C64xx](#arm_dtb), optional for ARMv5TEJ, ignored by AArch64 | `--dtb` |
| `pci_devices` | boolean | enabled by an NVMe/AHCI image attachment, otherwise false | `--pci-devices` |
| `storage` | table | no images attached (`nvme`, `ahci`, `ide_primary`, `cdrom`) | [Raw disk images](command-line.md#raw-disk-images) |
| `bios` | path | absent (direct-kernel/ISO path); enables real-firmware PC mode when set | `--bios` |
| `vga_bios` | path | absent; PCI Expansion ROM for `00:02.0` StdVGA | `--vga-bios` |
| `cdrom` | path | absent; read-only ISO on Secondary IDE Master | `--cdrom` |
| `boot_order` | string | firmware default (`c`, `d`, `cd`, `dc`) | `--boot-order` |
| `no_reboot` | boolean | false | `--no-reboot` |
| `debugcon` | path | stderr | `--debugcon` |
| `debugcon_port` | integer | `0xE9` (233) | `--debugcon-port` |

## Validation behavior

Before an ordinary machine starts, configuration validates at least:

- vCPU count is nonzero;
- memory meets the minimum;
- required kernel input exists;
- optional initrd exists when supplied;
- selected backend and guest architecture are not an explicitly unsupported combination;
- architecture-specific values parse and belong to the exposed enum.

Unknown top-level keys are ignored without a message, so a misspelled field keeps its default. Unknown keys in the `[storage]` tables are errors.

The source currently constrains important combinations:

- Hexagon and `riscv64` use the software emulator, and any other backend is rejected;
- `armv7a`, `armv5tej` and `cortex_m` use the software emulator, and any other backend is rejected;
- `armv8a32` and `cortex_r` have no working backend;
- AArch64 with KVM is rejected;
- `bios` requires `arch = "x86_64"` and `backend = "emulator"` (rejected on KVM and HVF);
- HVF runs x86-64 guests on Intel macOS and AArch64 guests on Apple Silicon, in a build with the `hvf` feature.

When a configuration fails, do not “fix” it by silently substituting another backend in documentation. State the supported combination.

## Values not stored in TOML

The following operational controls are absent from the current file schema:

- trace output path;
- GDB port, wait mode, and packet tracing;
- snapshot interval, exact counts, directories, and output path;
- whole-machine checkpoint input;
- legacy resume input;
- profiler enablement, output path, and reporting interval.

Apply them on the command line:

```sh
./target/release/rax \
    --config x86.toml \
    --trace boot.trace \
    --gdb 1234 \
    --wait-gdb \
    --snapshot-out checkpoint.rxc \
    --profile \
    --profile-output profile.json
```

The corresponding Cargo features must still be compiled.

## Reproducible configuration practices

- Use repository-relative paths only when the working directory is controlled.
- Pin `arch` and `backend` rather than relying on host-aware defaults in automation.
- Record the exact guest image hash; a filename is not provenance.
- Keep architecture profile and machine model coherent.
- Check the [VM SMP](status-and-limitations.md#vm-smp) list before you set `vcpus` above 1. Only the machines in that list give the guest more than one running CPU.
- Treat checkpoint-embedded configuration as revision-sensitive state.
- Keep debugging and measurement switches in the invocation or test harness so persistent machine configuration remains reusable.

## Related pages

- Public flags: [Command-line reference](command-line.md)
- Supported combinations: [Status and limitations](status-and-limitations.md)
- Machine interpretation of fields: [Machines and boot](../architecture/machines.md)
- Build feature requirements: [Building](../getting-started/building.md)
