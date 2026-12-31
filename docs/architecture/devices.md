[← Documentation home](../../README.md)

# Devices and platform wiring

The [device crate](../../crates/devices/src/lib.rs) contains models shared by
machines and backends. Machine code supplies concrete addresses, interrupt
routes and callbacks. The root package preserves `rax::devices` imports.
The [device core](../../crates/devices/core/src/) supplies I/O buses, PCI
routing, the block image shared by VirtIO, NVMe and AHCI, and the checkpoint
reader and writer used by controllers.

| Module | Models |
|---|---|
| `audio` | AC'97 |
| `bus`, `pc_firmware`, `pci` | Re-exports of the [device core](../../crates/devices/core/src/) |
| `checkpoint` | Bounded decoding for saved device state |
| `display` | VGA registers, palette, VBE DISPI, and 16 MiB linear framebuffer (wired as `00:02.0` StdVGA in `--bios` mode, without a host window) |
| `dma` | 8237 DMA controllers |
| `firmware` | QEMU firmware configuration |
| `input` | 8042 keyboard and mouse controller |
| `interrupt` | PIC, PLIC, PL190 VIC, and re-exports of the APICs and the [Arm GICv3](../../crates/devices/arm/src/gic/) |
| `network` | E1000 |
| `power` | Re-export of the PIIX4 ACPI power-management controller |
| `register` | Access faults and address checks of the CLINT and PLIC |
| `serial` | 16550 UART, debug port, Hexagon console addresses and the PL011 re-export |
| `soc` | Integrator, Versatile, S5L8900, QSC6270 and PC system control, and re-exports of the [S3C64xx](../../crates/devices/arm/src/s3c64xx.rs) and Hexagon subsystem |
| `storage` | Block images, AHCI, floppy, IDE, NVMe, OneNAND and the asynchronous I/O pool |
| `timer` | CLINT, PIT, HPET, SP804 and Comet timers, and real-time clocks |
| `usb` | UHCI |
| `virtio` | VirtIO MMIO transport, queues and block device |

The CLINT and PLIC models hold registers only. The RISC-V
[platform](../../crates/backend/emulator/src/riscv/platform/mod.rs) supplies their
clock and lock, routes their outputs to harts and saves them in one record.
The Cortex-M NVIC is part of the CPU and stays in
[rax-isa-arm](../../crates/isa/arm/src/).
The S5L8900 [NOR model](../../crates/devices/src/soc/s5l8900/nor.rs) holds the
flash command state. Its board keeps the array contents in guest RAM.

[PC devices](../../crates/devices/pc/src/) supply the local APIC, I/O APIC,
HPET and PIIX4 ACPI power-management controller (`Piix4Pm`). The [PL011](../../crates/devices/arm/src/pl011.rs) is shared by
Arm machines and the vCPU interface.

`rax-devices-arm` owns distributor, redistributor and CPU interface state. The AArch64
backend wires the controller into the cluster and restores its checkpoint.
Root tests enable `rax-devices/checkpoint-test-support` to construct older
GIC records for compatibility checks.

Run `cargo test --locked -p rax-devices -p rax-devices-arm -p rax-devices-pc` for the models in isolation. Bus and
machine integration tests also run through the root package.

`cargo test --locked -p rax-backend-emulator arm926::` includes
[guest programs](../../crates/backend/emulator/src/arm/boards/arm926/interrupt_tests.rs)
that take SIC, SP804 and PL031 interrupts through the Versatile VIC and a timer
interrupt through the Integrator PIC.
The root target `arm926_boards` compares both boards with `qemu-system-arm`. It
also needs `arm-none-eabi-gcc`, so CI does not run it.

Both timer models differ from their manuals. An SP804 period lasts one count more
than `TimerXLoad`, and the raw interrupt status is set again on the count that
leaves zero. A write can stop the PL031 clock, which should run until a reset, and
only an increment of the clock is compared with `RTCMR`.

Device documentation in `rax` must distinguish four levels:

1. **Model present:** source code implements registers or behavior.
2. **Bus reachable:** an I/O or MMIO bus can route accesses to it.
3. **Machine wired:** a selected machine instantiates it at a guest-visible address/IRQ.
4. **Guest exercised:** a named workload or test enumerates, binds, or performs I/O through it.

A source file alone establishes only the first level.

## x86 baseline platform

The maintained PC machine includes the conventional serial-oriented platform needed by the project’s direct Linux and legacy boot work. The high-level inventory includes:

- 16550-compatible serial controller;
- 8254 PIT;
- 8259 PIC;
- local APIC and I/O APIC;
- RTC/CMOS;
- 8237 DMA controller;
- i8042 keyboard controller;
- primary and secondary IDE paths;
- floppy controller work;
- system-control ports;
- QEMU-style `fw_cfg` (I/O and DMA interface at `0x514..0x51B` in real-firmware mode);
- Bochs-style debug port (`0xE9` by default, configurable via `--debugcon-port`, e.g. `0x402` for SeaBIOS);
- ATAPI CD support for the ISO path and IDE Primary/Secondary channels;
- HPET at `0xFED0_0000` (routed through the software x86 MMU as well as the VMM MMIO bus).

### Real-firmware PC chipset (`--bios`)

When launched with `--arch x86-64 --backend emulator --bios <ROM>`, the PC machine switches to a canonical QEMU `-machine pc` Bus 0 chipset topology:

- `00:00.0` Intel i440FX PMC (`8086:1237`) with PAM0–PAM6 (`0x59..0x5F`) ROM/shadow-RAM routing and `0xA0000..0xBFFFF` VGA aperture arbitration;
- `00:01.0` Intel PIIX3 ISA bridge (`8086:7000`) with `PIRQRC[A..D]` (`0x60..0x63`) and per-pin PIC ELCR (`0x4D0`/`0x4D1`);
- `00:01.1` Intel PIIX3 IDE (`8086:7010`) with BAR4 16-byte Bus Master DMA (`Piix3IdeBmdma`) for ATA (`--ide-image`) and ATAPI (`--cdrom`);
- `00:01.3` Intel PIIX4 PM (`8086:7113`) with ACPI `PM1a_EVT`/`PM1a_CNT`/`PM_TMR`/`GPE0` (`PMBA=0x0600`), SCI on IRQ 9, and ACPI `_S5_` shutdown;
- `00:02.0` QEMU/Bochs Standard VGA (`1234:1111`) with 16 MiB BAR0 linear framebuffer, 4 KiB BAR2 MMIO register space, VBE DISPI (`0x01CE`/`0x01CF`), legacy `0xA0000..0xBFFFF` aperture, and optional `--vga-bios` PCI Expansion ROM.

When `--pci-devices` is combined with `--bios`, optional PCI endpoints begin at slot `00:03.0` so they do not collide with the chipset functions. Legacy direct-kernel and El Torito launches keep the original slot layout unchanged.

The serial console is interrupt-driven in the documented path so host keyboard input can reach the guest. The terminal front end uses a QEMU-style `Ctrl-A` multiplexer and restores host termios state on ordinary and guarded failure paths.

## PCI host bridge and optional devices

The source contains a PCI host bridge with configuration access, BAR assignment/routing, and an MMIO aperture. The aggregate `--pci-devices` option (or `pci_devices = true`) attaches the optional device set for the supported PC path. `--nvme-image` and `--ahci-image` attach a raw disk image and turn the same set on.

A Linux guest needs a kernel with
`CONFIG_PCI` to use these devices. The bundled x86-64 image has no PCI support.
The ACPI tables for a directly loaded kernel do not describe a PCI root bridge, so
a kernel with ACPI finds the devices only with `pci=noacpi` on its command line.
The tables of `--bios` mode describe the bridge.

| Class | Model | Current documented milestone |
|---|---|---|
| Network | Intel e1000 / 82540EM-oriented model | Linux enumeration and `eth0` bring-up; Microwire EEPROM interaction through EECD is represented |
| Storage | AHCI | controller enumeration and binding, SATA link state; [tests](../../crates/vm/src/runtime/tests/storage.rs) complete DMA reads and writes of an attached image |
| Storage | NVMe | controller enumeration; the same tests complete DMA reads and writes of an attached image |
| Storage | IDE | baseline IDE path, also used by legacy machine work |
| USB | UHCI | PCI endpoint/controller enumeration represented |
| Audio | AC97 | PCI endpoint enumeration represented |

No recorded run shows a guest operating system reading or writing an AHCI or NVMe disk.

“Enumerates” is not the same as sustained data-path validation. A documentation claim about networking, disk I/O, USB transfers, or audio playback should name the workload and result.

## Opt-in behavior

The optional PCI set is not attached by default. This preserves the baseline machine layout and avoids routing every memory access through a populated MMIO bridge when the device set is irrelevant.

A run using `--pci-devices` should record that flag in bug reports and benchmarks. The flag sends accesses to the PCI address window to the device models and connects NVMe and AHCI to interrupt lines 11 and 10.

## Interrupts

The legacy and APIC interrupt models route timer, serial, and device events to the guest. Of the optional PCI devices, NVMe raises INTx line 11 and AHCI raises line 10 through these interrupt controllers. The e1000, UHCI and AC97 models do not deliver interrupts, so a driver can only poll their registers. No device sends MSI.

When debugging a device, separate:

- register model correctness;
- IRQ line assertion/deassertion;
- PIC/IOAPIC/LAPIC routing;
- guest mask/acknowledgment behavior;
- backend injection behavior;
- VM polling cadence.

A device can have correct registers and still fail because the interrupt path is wrong.

## VGA boundary

In direct-kernel and legacy El Torito modes, VGA is not wired into the PC machine; serial is the primary console. In real-firmware (`--bios`) mode, `00:02.0` StdVGA is wired with legacy `0xA0000..0xBFFFF` memory decoding, VGA/VBE DISPI ports, a 16 MiB BAR0 linear framebuffer, a 4 KiB BAR2 MMIO window, and an optional `--vga-bios` Expansion ROM so real firmware (such as SeaBIOS + `vgabios-stdvga.bin`) and guest display drivers can initialize cleanly. StdVGA renders only into guest-accessible VRAM/LFB memory and does not open a host graphical window.

## AArch64 virtual platform devices

The generated-DTB AArch64 Linux machine exposes:

- PL011 UART;
- GICv3 distributor and redistributor;
- ICC system-register interface;
- Arm generic timer;
- PSCI;
- RAM description.

The DTB is part of the guest-visible device contract. Changes to addresses, interrupt specifiers, compatible strings, or CPU topology must be validated against both software and HVF machine paths.

## 32-bit Arm and SoC devices

Selected Arm machine work includes platform-specific interrupt, timer, GPIO, storage, DMA, display, touch, and serial models. The S5L8900 research path is the broadest named SoC example, with models for:

- dual PL192-style interrupt controllers;
- system controller/GPIO;
- timers;
- I²C and attached PMU/RTC/accelerometer-like devices;
- UART;
- AES engine;
- NAND plus ECC;
- PL080-style DMA and Apple data-mover work;
- SPI-attached panel/touch devices;
- LCD controller;
- USB OTG;
- NOR flash.

These devices belong to that machine’s research path. They are not implied by `--arch armv7a`, `cortex-m`, or `cortex-r`.

## RISC-V and Hexagon bare-metal devices

The [Hexagon device crate](../../crates/devices/hexagon/src/lib.rs) contains
the Comet timer, the L2 interrupt controller and QTimer subsystem, and the UART
and debug MMIO addresses. The device library re-exports these modules for
machine wiring. Run `cargo test --locked -p rax-devices-hexagon` for the
standalone models.

The bare-metal machines intentionally provide a small platform:

- RAM and ELF loading;
- UART output/input appropriate to the machine;
- halt/environment control;
- a CLINT and a PLIC on the RISC-V machine;
- a timer and an L2 interrupt controller on the Hexagon Comet board.

They do not claim a full standard board, PCI subsystem, storage stack, or production interrupt environment.

## Access to guest memory

A device model that writes to guest RAM, such as a DMA engine or a bus master, must use [`DeviceMemory`](../../crates/memory/src/reservations/device.rs) or, for a few stores, `rax_memory::reservations::write`, which looks up the monitors of the memory each time. The memory must have the same regions as that of the CPUs. The Hexagon Comet board adds its VTCM to the memory of the CPUs, so a new device there needs that wider memory. Both functions check the whole range before they store. They end exclusive reservations of the CPUs and report replaced code to native execution. A direct write to the `GuestMemoryMmap` does neither, so a guest could continue to run old code. Only loaders that run before the first instruction write directly.

`DeviceMemory` implements the memory interfaces of the VirtIO, e1000, UHCI and AC97 models in [`dma/guest.rs`](../../crates/devices/src/dma/guest.rs). A new device that transfers data needs a test in which it replaces code that the guest has executed natively.

## Device state and checkpoints

A whole-machine checkpoint must serialize every instantiated device’s mutable guest-visible state, including enough timing and queue state to resume consistently. Adding a device requires:

- stable serialization/version handling;
- restore-time reconstruction;
- address/IRQ reattachment;
- tests that mutate state before save and verify behavior after restore;
- failure behavior for incompatible snapshots.

A model that cannot be serialized either prevents complete checkpoints or must be explicitly excluded from the supported checkpoint configuration.

## Device validation ladder

Use the narrowest claim supported by the highest completed rung:

1. register unit tests;
2. bus/address-routing tests;
3. IRQ assertion and routing tests;
4. machine construction tests;
5. guest driver enumeration;
6. functional guest I/O;
7. save/restore during active use;
8. comparison with hardware/specification traces where practical.

The root README should normally mention only guest-visible milestones. Register inventories and implementation notes belong here or in device-specific development reports.
