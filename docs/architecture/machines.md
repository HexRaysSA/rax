[← Documentation home](../../README.md)

# Machines and boot

A CPU core can execute instructions without being a useful virtual machine. A machine supplies the reset state, image loader, physical address map, interrupt routing, timers, consoles, storage/network controllers, firmware interfaces, and shutdown behavior that turn a CPU into a runnable system.

## Selection flow

Ordinary launch configuration is resolved from:

```text
explicit CLI → TOML → image detection / host default → built-in default
```

Whole-machine checkpoint restore starts from the configuration embedded in the checkpoint and then applies the explicitly permitted CLI overrides.

The public architecture selector chooses a CPU family; the image type and architecture-specific configuration choose the machine path. Reproducible commands should provide `--arch` and `--backend` even when image detection works.

## Board devices

A board implements the [`Machine`](../../crates/vm/src/machine/mod.rs) trait. The VM calls these methods in this order before it creates the CPUs:

| Method | Devices |
|---|---|
| `setup_owned_devices` | The remaining devices of the board, such as the RTC, I/O APIC and HPET of the PC |
| `setup_pci_bridge` | The PCI host bridge of the PC. The VM then attaches the optional PCI models to it at the slots, BARs, ports and interrupt lines that the [PC board](../../crates/vm/src/machine/x86_64/pc/pci/mod.rs) assigns. |
| `setup_board_devices` | The console, the timer and the interrupt controllers |

Every board creates a 16550, a PIT, a PIC pair and the local APIC of CPU 0 through [`devices.rs`](../../crates/vm/src/machine/devices.rs), and registers the PIT, PIC and local APIC at their PC addresses. Base checkpoints store these four devices for every guest, so boards whose hardware has none of them keep them too. The AArch64, S3C64xx, S5L8900 and ARM926 boards use their own console, and their 16550 has no MMIO window.

The VM attaches the CPUs to these devices, gives each PC CPU its own local APIC and delivers interrupts. It also gives the PCI storage controllers their I/O workers and interrupt sink.

## x86-64 direct Linux machine

The direct Linux path bypasses legacy firmware and constructs the machine state expected by the 64-bit kernel entry path. The documented layout includes:

- kernel loaded near physical `0x01000000`;
- initrd placed below the top of RAM, with the Linux image limit honored where available;
- initial page tables covering early identity access and the expected high-half/direct-map regions;
- a minimal GDT;
- paging, PAE, and long-mode enable state;
- serial-console oriented kernel command line;
- legacy PC interrupt/timer/console devices;
- optional PCI controllers when requested.

The software and KVM paths share one loader, which accepts a `bzImage` or an uncompressed ELF `vmlinux`. The maintained workflow uses the `vmlinux`: `make linux` builds the configured Linux release, and `make run-linux` starts it through `run.sh` with the repository’s tested command line.

The KVM path shares the machine and devices of the VM platform where wired, but guest execution happens in hardware until an exit.

## x86 legacy firmware and ISO path

The legacy path starts in 16-bit real mode and supplies a small BIOS-like service surface rather than direct long-mode kernel state. The implementation includes selected interrupt services, an El Torito parser, and an ATAPI CD path. A boot image is placed at `0x7c00`, after which the guest is responsible for its own mode transitions.

TempleOS V5.03 was the end-to-end workload when this path was added in June 2026. That milestone demonstrated:

- El Torito boot-image selection;
- real-mode entry;
- transition through protected and long mode;
- the guest’s CD/filesystem use;
- execution of its 64-bit environment.

TempleOS V5.03 does not start in the current version. In December 2026 the software backend loaded its boot image and then stopped with a triple fault right after `Loading TempleOS...`, with and without native code. A short KVM run showed no guest output. The `realmode_boot` test target checks real-mode segmentation and the BIOS disk services of this path.

The milestone does not imply broad BIOS compatibility with arbitrary operating systems, VGA firmware, option ROMs, or all optical-media modes.

## x86 real-firmware PC machine (`--bios`)

Passing `--bios <BIOS_ROM>` with `--arch x86-64 --backend emulator` bypasses direct kernel loading and the built-in real-mode mini-BIOS, booting unmodified PC firmware from the architectural x86 reset vector (`CS=0xF000`, `CS.base=0xFFFF_0000`, `RIP=0xFFF0`, physical `0xFFFF_FFF0`). `--bios` is currently supported only on `--backend emulator` and is rejected on `kvm` and `hvf`.

The real-firmware machine provides:

- power-of-two BIOS ROM mapping (64 KiB–4 MiB) at top of 4 GiB (`0x1_0000_0000 - rom_len .. 0x1_0000_0000`) plus the low-1 MiB alias under i440FX PAM0–PAM6 shadowing (`0xC0000..0xFFFFF`);
- A20 address masking controlled by the logical OR of port `0x92` bit 1 and the i8042 output port bit 1;
- split physical RAM layout (`[0, min(ram, 3 GiB))` below the PCI MMIO hole and `[4 GiB, 4 GiB + (ram - 3 GiB))` above 4 GiB when RAM exceeds 3 GiB);
- canonical Bus 0 chipset functions (`00:00.0` i440FX PMC, `00:01.0` PIIX3 ISA + ELCR, `00:01.1` PIIX3 IDE with BAR4 BMDMA, `00:01.3` PIIX4 PM, and `00:02.0` StdVGA with optional `--vga-bios` Expansion ROM);
- QEMU `fw_cfg` with DMA (`0x514..0x51B`) exposing `etc/e820`, `etc/acpi/tables`, `etc/acpi/rsdp`, `etc/table-loader` (FADT, DSDT with `_S5_`, MADT, HPET, PCI0), `etc/irq0-override`, and `bootorder`;
- ATA raw disk attachment on Primary IDE Master (`--ide-image`) and ATAPI ISO attachment on Secondary IDE Master (`--cdrom`), selectable via `--boot-order`;
- `0xCF9` / `0x92` / `i8042` `0xFE` / triple-fault warm and hard reset handling, with `--no-reboot` converting an OS reboot into a clean exit (status 0);
- configurable debug console (`--debugcon <FILE>`, `--debugcon-port <PORT>`, default `0xE9`; `0x402` for SeaBIOS logs).

Observed milestones on this path:

- `pc_seabios_boot` verifies synthetic reset-vector ROMs (PAM shadowing, A20 masking, `0xCF9` reset / `--no-reboot`, ACPI `_S5_` poweroff, and self-contained firmware checkpoints) plus real SeaBIOS `1.17.0` + `vgabios-stdvga.bin` POST, SMP AP discovery (`--vcpus 1` and `--vcpus 2`), IDE MBR boot, and clean `_S5_` shutdown;
- unmodified Windows 10 PE `10.0.19041.1` x64 ISO booted through SeaBIOS `rel-1.17.0` + `vgabios-stdvga.bin` on `--backend emulator`, mounted a persistent writable raw FAT16 disk on Primary IDE Master, ran guest drivers and payloads, persisted results back to host storage, and powered off cleanly via `wpeutil shutdown` (ACPI `_S5_`, exit status 0).

## AArch64 virtual machine

The AArch64 Linux path generates a DTB containing the implemented platform rather than requiring a checked-in board DTB. The documented platform includes:

- RAM;
- GICv3 distributor/redistributor and CPU interface;
- PL011 UART;
- Arm generic timer;
- PSCI;
- Linux `Image` entry state.

On the software backend, EL0/EL1, stage-1 translation, exception routing, interrupt controller, timer, and UART execute in the emulator. On Apple Silicon, Hypervisor.framework runs eligible guest execution with the machine’s platform interfaces integrated through the HVF path.

Both paths must agree on the guest-visible DTB and machine contract, but their observation and timing behavior are different.

## 32-bit Arm paths

The repository includes an Armv7 DT-oriented path and selected Armv6/SoC/Cortex machine work. The paths that consume a DTB take it from `--dtb` or the TOML `arm_dtb` field.

`--arch armv7a` starts the [S3C64xx board](../../crates/vm/src/machine/arm/s3c64xx/mod.rs) unless the [S5L8900](#s5l8900-machine-selection) is selected. It loads a Linux image at `0x50008000`, the DTB at `0x53000000` and an initrd at `0x54000000`.

This board needs a device tree. Pass one with `--dtb`, or place `dtbs/s3c6410-smdk6410.dtb` next to the kernel. Startup fails without it.

The bundled ARMv6 Linux image reaches a BusyBox shell on the S3C64xx board:

```sh
./target/release/rax --arch armv7a --arm-board s3c64xx --aarch32-isa v6k \
    --backend emulator --memory 256M \
    --kernel guests/linux/armv6/Image \
    --dtb guests/linux/armv6/dtbs/s3c6410-smdk6410-initramfs.dtb \
    --initrd guests/linux/armv6/initramfs.cpio
```

No shell boot is recorded for other 32-bit Linux images and boards. A successful generated AArch32 differential suite is not machine-boot evidence.

## S5L8900 machine selection

The Apple [S5L8900](../../crates/vm/src/machine/arm/s5l8900/mod.rs) research machine is selected with `--arm-board s5l8900` or its TOML field `arm_board`:

```sh
./target/release/rax --arch armv7a --arm-board s5l8900 ...
```

`RAX_MACHINE=s5l8900` selects it if the configuration names no board. A configured board has priority over the variable.

It models a collection of SoC-specific devices and firmware storage sufficient for named early-boot experiments. It is not selected by the general `--arch` value alone, and it should not be described as a complete iPhone emulator.

## RISC-V bare-metal machine

The software RISC-V machine loads a bare-metal RV64 ELF and provides RAM,
a 16550-compatible MMIO UART, CLINT and PLIC. By default it uses the guest
`ECALL` convention for host shutdown and reports `EBREAK` as a debugger exit.
Select `RAX_MACHINE=riscv-virt` to run firmware with architectural synchronous
trap delivery. Firmware can shut down the VM by storing 1 at its ELF `tohost`
symbol, or by storing `0x5555` in the SiFive test device at `0x10_0000`, as
OpenSBI does. A reset command to this device raises an access fault.
The machine supports bare-metal firmware within its implemented privileged
and device profiles. [Platform and checkpoint details](../development/riscv-clint/README.md#synchronous-traps-in-the-virt-firmware-profile)

`RAX_MACHINE=gsc` starts the [Google Security Chip board](../../crates/vm/src/machine/riscv/gsc/mod.rs)
instead. It maps a signed firmware image at the base address in its header and
enters the slot that the image selects.

## Hexagon machines

The default Hexagon machine loads a bare-metal ELF or raw program with flat memory and UART/halt integration. Use `--hexagon-board comet` to select the [single-processor HVM board](hexagon/README.md#booting-comet-linux). Its raw boot image starts at logical address zero by default. RAM ends before the timer at `0xab00_0000`. The 16550A UART starts at `0xf000_0000`. A full checkpoint identifies the board by its private Hexagon CPU record.

Use `--hexagon-board monitor` to run firmware in [Monitor mode](hexagon/monitor.md). It accepts several hardware threads through `--vcpus`: 1 to 6 for V68 and V69, and 1 to 4 for earlier revisions.

## Image detection

Recognized inputs include:

- ELF machine values for x86-64, AArch64, RISC-V, Hexagon, and 32-bit Arm;
- AArch64 Linux `Image` header magic;
- x86 Linux image forms handled by the selected boot path;
- x86 bootable ISO for the legacy path.

Detection is convenience, not a substitute for machine compatibility. An ELF machine field can select the CPU family while still containing a program linked for a different memory map or runtime environment.

## Memory configuration

`--memory` accepts a byte count or a suffixed value such as `512M` or `2G`. In a TOML file the value must be a string, for example `memory = "512M"` or `memory = "536870912"`. The built-in default is 512 MiB, or 128 MiB for the Hexagon Comet board and `armv5tej` guests. Values below 128 MiB are rejected. See [`--memory`](../reference/command-line.md#--memory-size) for the maximum of each guest.

Memory size affects:

- RAM address ranges;
- initrd placement;
- generated DTB memory nodes;
- checkpoint size;
- guest workload viability;
- some direct-map assumptions.

It does not add devices or vCPUs.

## Kernel command lines

Built-in defaults are architecture-specific. The x86 default is serial oriented, turns off KASLR and tickless mode, and selects the TSC as a reliable clock source. It does not turn off CPU mitigations; the command line of `run.sh` does. The AArch64 default selects PL011 and earlycon at the implemented UART address.

`run.sh` provides its own maintained x86 command line. If a custom kernel stalls, first reproduce with the helper’s default before removing or adding options.

## Checkpoint restore and machine construction

A whole-machine `.rxc` checkpoint contains the machine configuration, CPU state, compressed RAM, device state, and timing anchor required to reconstruct the saved VM. `--checkpoint` therefore does not require `--kernel` or `--config`.

Legacy `--resume` has a different contract: it restores into a machine reconstructed from current kernel/configuration inputs. Do not treat the two mechanisms as interchangeable.

See [Checkpoints](../operations/checkpoints.md).

## Support language

For machine-level status, document the exact milestone:

- “loads the ELF and writes to UART”;
- “reaches Linux early console”;
- “mounts initramfs and reaches BusyBox shell”;
- “enumerates e1000 and creates `eth0`”;
- “prints `Loading TempleOS...` and stops with a triple fault.”

Avoid the unqualified word “boots” when the stopping point matters.
