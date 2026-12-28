//! Real-firmware PC machine initialization (SeaBIOS on i440FX + PIIX3/PIIX4).

use std::fs::File;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use rax_core::error::{Error, Result};
use rax_core::sync::kick::{VcpuKick, kick_bits};
use rax_devices::bus::{IoBus, IoRange, MmioDevice, SharedIoDevice};
use rax_devices::display::vga::{
    StdVgaLfbMmio, StdVgaRegMmio, VGA_IO_BASE, VGA_IO_LEN, VGA_MONO_IO_BASE, VGA_MONO_IO_LEN, Vga,
    stdvga_config_space,
};
use rax_devices::firmware::fw_cfg::{
    FW_CFG_MAX_CPUS, FW_CFG_NB_CPUS, FW_CFG_NOGRAPHIC, FW_CFG_PORT_DMA_HI, FW_CFG_RAM_SIZE,
};
use rax_devices::pc_firmware::PcFirmwareMap;
use rax_devices::pci::{Bar, ConfigSpace, PciStub};
use rax_devices::power::pm::Piix4Pm;
use rax_devices::storage::ide::Piix3IdeBmdma;
use rax_memory::pc::Layout as PcRamLayout;
use rax_memory::reservations::DeviceMemory;
use rax_state::snapshot::{
    CpuState, DescriptorTable, Registers, Segment, SystemRegisters, X86_64CpuState,
};
use vm_memory::GuestMemoryMmap;

use super::super::PcDevices;
use crate::config::VmConfig;

/// Architectural Intel SDM Vol. 3A Table 11-1 power-on reset state entering
/// real-mode firmware at `CS:IP = 0xF000:0xFFF0` (`CS.base = 0xFFFF_0000`,
/// physical `0xFFFF_FFF0`).
pub(crate) fn firmware_reset_cpu_state() -> CpuState {
    let signature = rax_model_x86_64::system::evaluate_cpuid(
        1,
        0,
        rax_model_x86_64::system::X86CpuidState::default(),
    )
    .0;
    let regs = Registers {
        rip: 0xFFF0,
        rflags: 0x2,
        rdx: u64::from(signature),
        ..Default::default()
    };
    let data = Segment {
        limit: 0xFFFF,
        type_: 3,
        present: true,
        s: true,
        ..Default::default()
    };
    let sregs = SystemRegisters {
        cr0: 0x6000_0010,
        cs: Segment {
            selector: 0xF000,
            base: 0xFFFF_0000,
            type_: 0x0B,
            ..data.clone()
        },
        ds: data.clone(),
        es: data.clone(),
        ss: data.clone(),
        fs: data.clone(),
        gs: data.clone(),
        tr: Segment {
            s: false,
            type_: 0x0B,
            ..data.clone()
        },
        ldt: Segment {
            s: false,
            type_: 2,
            ..data
        },
        gdt: DescriptorTable {
            base: 0,
            limit: 0xFFFF,
        },
        idt: DescriptorTable {
            base: 0,
            limit: 0xFFFF,
        },
        dr6: 0xFFFF_0FF0,
        dr7: 0x0400,
        ..Default::default()
    };
    CpuState::X86_64(X86_64CpuState { regs, sregs })
}

/// Build QEMU `etc/e820` RAM descriptors (`N * 20 B` LE: `addr: u64, len: u64, type: u32`).
pub(crate) fn build_fw_cfg_e820(layout: PcRamLayout) -> Vec<u8> {
    const E820_RAM: u32 = 1;
    let mut out = Vec::with_capacity(40);
    // Low RAM below 4 GiB: SeaBIOS carves BDA/EBDA/VGA/BIOS/High BIOS itself.
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&layout.low_end.to_le_bytes());
    out.extend_from_slice(&E820_RAM.to_le_bytes());
    // High RAM above 4 GiB if configured memory exceeds 3 GiB.
    if let Some(high) = layout.high() {
        out.extend_from_slice(&high.start.to_le_bytes());
        out.extend_from_slice(&(high.end - high.start).to_le_bytes());
        out.extend_from_slice(&E820_RAM.to_le_bytes());
    }
    out
}

/// Build OpenFirmware `bootorder` string for SeaBIOS (`ide@1,1/drive@{0,1}/disk@0`).
pub(crate) fn build_bootorder(boot_cd_first: bool) -> Vec<u8> {
    let text = if boot_cd_first {
        "/pci@i0cf8/ide@1,1/drive@1/disk@0\n/pci@i0cf8/ide@1,1/drive@0/disk@0\n\0"
    } else {
        "/pci@i0cf8/ide@1,1/drive@0/disk@0\n/pci@i0cf8/ide@1,1/drive@1/disk@0\n\0"
    };
    text.as_bytes().to_vec()
}

/// Determine whether CD-ROM should boot before HDD based on `--boot-order` and attached media.
pub(crate) fn prefers_cd_boot(config: &VmConfig) -> bool {
    match config.boot_order.as_deref() {
        Some(order) => order.starts_with('d'),
        None => config.cdrom.is_some() && config.ide_primary.is_none(),
    }
}

/// Configure `PcDevices`, `IoBus`, and `PciStub` for real-firmware (`--bios`) mode.
/// Called before `PciDevices::bridge_only`/`attach` so the PCI checkpoint topology
/// captures the canonical QEMU `pc` chipset functions (`00:00.0`, `00:01.0/.1/.3`).
pub(crate) fn configure_pc_firmware(
    pc: &mut PcDevices,
    pci_bridge: &Arc<Mutex<PciStub>>,
    io_bus: &mut IoBus,
    memory: &Arc<GuestMemoryMmap>,
    config: &VmConfig,
) -> Result<Arc<PcFirmwareMap>> {
    let bios_path = config
        .bios
        .as_ref()
        .ok_or_else(|| Error::InvalidConfig("missing --bios path".into()))?;
    let bios_rom = Arc::new(std::fs::read(bios_path)?);
    let vga_rom = config
        .vga_bios
        .as_ref()
        .map(std::fs::read)
        .transpose()?
        .map(Arc::new);
    let ram_layout = PcRamLayout::new(config.memory.bytes())?;
    let boot_cd_first = prefers_cd_boot(config);

    let firmware = configure_pc_firmware_topology(
        pc, pci_bridge, io_bus, memory, config, bios_rom, vga_rom, ram_layout,
    )?;

    // Attach IDE primary master disk (`--ide-image`) and secondary master CD-ROM (`--cdrom`).
    if let Some(ref ide_img) = config.ide_primary {
        let image = ide_img.open()?;
        pc.ide_primary
            .lock()
            .map_err(|_| Error::Emulator("IDE primary lock poisoned".into()))?
            .attach_disk_image(image);
    }
    if let Some(ref cdrom_img) = config.cdrom {
        let (iso_bytes, _, _) = cdrom_img.open()?.into_ide_backing();
        pc.ide_secondary
            .lock()
            .map_err(|_| Error::Emulator("IDE secondary lock poisoned".into()))?
            .attach_cdrom(Arc::new(iso_bytes));
    }

    // Populate fw_cfg standard SeaBIOS items.
    {
        let mut fw_cfg = pc
            .fw_cfg
            .lock()
            .map_err(|_| Error::Emulator("fw_cfg lock poisoned".into()))?;
        fw_cfg.add_bytes(FW_CFG_RAM_SIZE, ram_layout.low_end.to_le_bytes().to_vec());
        fw_cfg.add_bytes(FW_CFG_NOGRAPHIC, 1u16.to_le_bytes().to_vec());
        fw_cfg.add_bytes(
            FW_CFG_NB_CPUS,
            u16::from(config.vcpus).to_le_bytes().to_vec(),
        );
        fw_cfg.add_bytes(
            FW_CFG_MAX_CPUS,
            u16::from(config.vcpus).to_le_bytes().to_vec(),
        );
        fw_cfg.add_file("etc/e820", build_fw_cfg_e820(ram_layout));
        fw_cfg.add_file("etc/irq0-override", vec![1u8]);
        fw_cfg.add_file("etc/boot-fail-wait", 0u32.to_le_bytes().to_vec());
        fw_cfg.add_file("etc/show-boot-menu", 0u16.to_le_bytes().to_vec());
        let acpi = rax_platform::pc::acpi::build_pc_firmware_acpi(
            u32::from(config.vcpus),
            ram_layout.low_end,
        );
        fw_cfg.add_file("etc/acpi/tables", acpi.tables);
        fw_cfg.add_file("etc/acpi/rsdp", acpi.rsdp);
        fw_cfg.add_file("etc/table-loader", acpi.table_loader);
        fw_cfg.add_file("bootorder", build_bootorder(boot_cd_first));
    }

    // Populate PC CMOS memory geometry, SMP processor count, and boot order.
    {
        let mut rtc = pc
            .rtc
            .lock()
            .map_err(|_| Error::Emulator("RTC lock poisoned".into()))?;
        rtc.configure_pc(
            ram_layout,
            config.vcpus,
            boot_cd_first,
            config.ide_primary.is_some(),
        );
    }

    Ok(firmware)
}

/// Reconstruct the real-firmware PC chipset/device topology for checkpoint
/// resume using ROM bytes extracted from the checkpoint resources without
/// touching host BIOS/VGA/IDE files.
pub(crate) fn configure_pc_firmware_detached(
    pc: &mut PcDevices,
    pci_bridge: &Arc<Mutex<PciStub>>,
    io_bus: &mut IoBus,
    memory: &Arc<GuestMemoryMmap>,
    config: &VmConfig,
    bios_rom: Arc<Vec<u8>>,
    vga_rom: Option<Arc<Vec<u8>>>,
) -> Result<Arc<PcFirmwareMap>> {
    let ram_layout = PcRamLayout::new(config.memory.bytes())?;
    configure_pc_firmware_topology(
        pc, pci_bridge, io_bus, memory, config, bios_rom, vga_rom, ram_layout,
    )
}

#[allow(clippy::too_many_arguments)]
fn configure_pc_firmware_topology(
    pc: &mut PcDevices,
    pci_bridge: &Arc<Mutex<PciStub>>,
    io_bus: &mut IoBus,
    memory: &Arc<GuestMemoryMmap>,
    config: &VmConfig,
    bios_rom: Arc<Vec<u8>>,
    vga_rom: Option<Arc<Vec<u8>>>,
    ram_layout: PcRamLayout,
) -> Result<Arc<PcFirmwareMap>> {
    // Create 16 MiB StdVGA (`00:02.0`), wire legacy 0xA0000..0xBFFFF aperture
    // into `PcFirmwareMap`, and register monochrome + color VGA PIO ports.
    let stdvga = Arc::new(Mutex::new(Vga::new_stdvga()));
    let vga_aperture: Arc<Mutex<dyn MmioDevice>> = stdvga.clone();
    let firmware = Arc::new(PcFirmwareMap::new(bios_rom, ram_layout, Some(vga_aperture)));
    pc.attach_firmware(firmware.clone());
    pc.stdvga = Some(stdvga.clone());
    pc.vga_rom = vga_rom.clone();

    io_bus.register(
        IoRange {
            base: VGA_MONO_IO_BASE,
            len: VGA_MONO_IO_LEN,
        },
        Box::new(SharedIoDevice::new(stdvga.clone())),
    )?;
    io_bus.register(
        IoRange {
            base: VGA_IO_BASE,
            len: VGA_IO_LEN,
        },
        Box::new(SharedIoDevice::new(stdvga.clone())),
    )?;

    let ide_bmdma = Arc::new(Mutex::new(Piix3IdeBmdma::new(
        DeviceMemory::new(memory.clone()),
        pc.ide_primary.clone(),
        pc.ide_secondary.clone(),
    )));
    pc.ide_bmdma = Some(ide_bmdma.clone());

    let piix4_pm = Arc::new(Mutex::new(Piix4Pm::new()));
    pc.piix4_pm = Some(piix4_pm.clone());

    // Configure debugcon output sink/port if requested.
    if config.debugcon.is_some() || config.debugcon_port != rax_devices::serial::debug::PORT_BASE {
        let file = config.debugcon.as_ref().map(File::create).transpose()?;
        pc.configure_debugcon(config.debugcon_port, file);
    }

    // Wire fw_cfg DMA ports (0x514..=0x51B) and attach guest memory.
    io_bus.register(
        IoRange {
            base: FW_CFG_PORT_DMA_HI,
            len: 8,
        },
        Box::new(SharedIoDevice::new(pc.fw_cfg.clone())),
    )?;
    {
        let mut fw_cfg = pc
            .fw_cfg
            .lock()
            .map_err(|_| Error::Emulator("fw_cfg lock poisoned".into()))?;
        fw_cfg.attach_memory(DeviceMemory::new(memory.clone()));
    }

    // Configure canonical QEMU `-machine pc` Bus 0 chipset functions:
    // 00:00.0 i440FX PMC, 00:01.0 PIIX3 ISA, 00:01.1 PIIX3 IDE, 00:01.3 PIIX4 PM.
    {
        let mut bridge = pci_bridge
            .lock()
            .map_err(|_| Error::Emulator("PCI bridge lock poisoned".into()))?;

        // 00:00.0: Intel 82441FX PMC (i440FX).
        if let Some(i440fx) = bridge.function_config_mut(0, 0, 0) {
            i440fx.set_u8(0x08, 0x02); // Revision 0x02
            i440fx.set_u16(0x2C, 0x1AF4); // Subsys Vendor
            i440fx.set_u16(0x2E, 0x1100); // Subsys ID
            // PAM0 (0x59) uses high nibble bits [5:4] only; PAM1..PAM6 use [5:4] and [1:0].
            i440fx.set_write_mask(0x59, 0x30);
            for off in 0x5A..=0x5F {
                i440fx.set_write_mask(off, 0x33);
            }
            // SMRAM (0x72) default 0x02 (compatible SMRAM at 0xA0000, closed).
            i440fx.set_u8(0x72, 0x02);
            // MCHBAR (0x48..0x4F): defaults to 0 and stays byte-writable (wmask 0xFF).
            i440fx.set_u32(0x48, 0);
            i440fx.set_u32(0x4C, 0);
        }

        // 00:01.0: Intel 82371SB PIIX3 ISA Bridge (multifunction header_type = 0x80).
        let mut piix3_isa = ConfigSpace::device(0x8086, 0x7000, 0x06_01_00, 0x80);
        piix3_isa.set_u16(0x2C, 0x1AF4);
        piix3_isa.set_u16(0x2E, 0x1100);
        piix3_isa.set_u16(0x04, 0x0007); // I/O + Mem + Bus Master
        for off in 0x60..=0x63 {
            piix3_isa.set_u8(off, 0x80); // PIRQRC[A..D] disabled at reset
        }
        piix3_isa.set_u8(0x69, 0x02); // TOM
        piix3_isa.set_u8(0x70, 0x80); // MBIRQ0
        bridge.add_function(0, 1, 0, piix3_isa);

        let pirq_routes = pc.pirq_routes.clone();
        bridge.set_config_write_hook(0, 1, 0, move |_offset, bytes| {
            let packed = u32::from_le_bytes([bytes[0x60], bytes[0x61], bytes[0x62], bytes[0x63]]);
            pirq_routes.store(packed, Ordering::Release);
        });

        // 00:01.1: Intel 82371SB PIIX3 IDE with BAR4 (16-byte Bus Master DMA).
        let mut piix3_ide = ConfigSpace::device(0x8086, 0x7010, 0x01_01_80, 0x00);
        piix3_ide.set_u16(0x2C, 0x1AF4);
        piix3_ide.set_u16(0x2E, 0x1100);
        piix3_ide.set_u16(0x40, 0x8000); // Primary IDETIM decode enabled
        piix3_ide.set_u16(0x42, 0x8000); // Secondary IDETIM decode enabled
        piix3_ide.set_bar(4, Bar::io(0x10));
        bridge.attach_pio(
            0,
            1,
            1,
            piix3_ide,
            4,
            Box::new(SharedIoDevice::new(ide_bmdma)),
        );

        // 00:01.3: Intel 82371AB PIIX4 Power Management (full Piix4Pm wired in Milestone 3).
        let mut piix4_pm = ConfigSpace::device(0x8086, 0x7113, 0x06_80_00, 0x00);
        piix4_pm.set_u8(0x08, 0x03); // Revision 0x03
        piix4_pm.set_u16(0x2C, 0x1AF4);
        piix4_pm.set_u16(0x2E, 0x1100);
        piix4_pm.set_u8(0x3C, 0x09); // SCI IRQ 9
        piix4_pm.set_u8(0x3D, 0x01); // INTA#
        piix4_pm.set_u32(0x40, 0x0000_0601); // PMBA = 0x0600 (bit 0 = I/O space)
        piix4_pm.set_write_mask(0x40, 0xC0); // bits [5:0] read-only (bit 0 stays 1)
        piix4_pm.set_write_mask(0x42, 0x00);
        piix4_pm.set_write_mask(0x43, 0x00);
        // DEVACTB (0x58..0x5B): set APMC_EN (bit 25 = 0x0200_0000) matching QEMU
        // `-machine pc,smm=off` so SeaBIOS skips SMM relocation cleanly.
        piix4_pm.set_u32(0x58, 0x0200_0000);
        piix4_pm.set_u8(0x80, 0x01); // PMREGMISC: PMIOSE enabled
        piix4_pm.set_u32(0x90, 0x0000_0001); // SMBBA
        bridge.add_function(0, 1, 3, piix4_pm);
        let pm_for_hook = pc.piix4_pm.clone().expect("piix4_pm initialized above");
        bridge.set_config_write_hook(0, 1, 3, move |_offset, bytes| {
            if let Ok(mut pm) = pm_for_hook.lock() {
                pm.update_from_pci_config(bytes);
            }
        });

        // 00:02.0: QEMU/Bochs Standard VGA (BAR0 16 MiB LFB, BAR2 4 KiB MMIO, optional Expansion ROM).
        let vga_cfg = stdvga_config_space(vga_rom);
        bridge.attach_mmio(0, 2, 0, vga_cfg, 0, Box::new(StdVgaLfbMmio(stdvga.clone())));
        bridge.attach_extra_mmio(0, 2, 0, 2, Box::new(StdVgaRegMmio(stdvga)));
    }

    Ok(firmware)
}

/// Bind the `00:00.0` PAM config-write hook after vCPU kick handles exist so
/// PAM transitions atomically update `PcFirmwareMap` and kick all peer vCPUs.
pub(crate) fn install_pam_hook(
    pci_bridge: &Arc<Mutex<PciStub>>,
    firmware: Arc<PcFirmwareMap>,
    kicks: Vec<Arc<VcpuKick>>,
) -> Result<()> {
    let mut bridge = pci_bridge
        .lock()
        .map_err(|_| Error::Emulator("PCI bridge lock poisoned".into()))?;
    bridge.set_config_write_hook(0, 0, 0, move |_offset, bytes| {
        let regs: [u8; 7] = [
            bytes[0x59],
            bytes[0x5A],
            bytes[0x5B],
            bytes[0x5C],
            bytes[0x5D],
            bytes[0x5E],
            bytes[0x5F],
        ];
        if firmware.update_pam_from_i440fx(&regs) {
            for kick in &kicks {
                kick.raise(kick_bits::TLB | kick_bits::SMC);
            }
        }
    });
    Ok(())
}
