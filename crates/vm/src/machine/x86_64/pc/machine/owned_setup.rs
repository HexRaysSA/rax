//! Owned PC setup and boot helper; the VMM never uses the legacy global slot.
use super::*;
use std::fs::File;
impl PcMachine {
    pub(in crate::machine::x86_64::pc) fn setup_pc_devices(
        &self,
        io_bus: &mut IoBus,
        mmio_bus: &mut MmioBus,
    ) -> Result<PcDevices> {
        // setup_pci_bridge connects the PCI host bridge at 0xCF8-0xCFF, because
        // the VMM shares it with the emulator MMU for BAR-mapped MMIO routing.

        let rtc = Arc::new(Mutex::new(RtcStub::new()));
        let fw_cfg = Arc::new(Mutex::new(FwCfg::new()));
        let ioapic = Arc::new(Mutex::new(IoApic::new()));
        // CMOS/RTC
        io_bus.register(
            IoRange {
                base: RTC_ADDRESS,
                len: 2,
            },
            Box::new(SharedIoDevice::new(rtc.clone())),
        )?;

        let debugcon = Arc::new(Mutex::new(DebugPort::new()));
        io_bus.register(
            IoRange {
                base: debug::PORT_BASE,
                len: debug::PORT_LEN,
            },
            Box::new(SharedIoDevice::new(debugcon.clone())),
        )?;

        // QEMU fw_cfg (selector 0x510, data 0x511) - reachable via PIO exits.
        io_bus.register(
            IoRange {
                base: 0x510,
                len: 2,
            },
            Box::new(SharedIoDevice::new(fw_cfg.clone())),
        )?;

        // I/O APIC indexed registers and version-0x20 directed EOI window.
        mmio_bus.register(
            MmioRange {
                base: 0xFEC0_0000,
                len: IOAPIC_SIZE,
            },
            Box::new(SharedMmioDevice::new(ioapic.clone())),
        )?;

        // High Precision Event Timer (HPET) at 0xFED0_0000..0xFED0_0400.
        let hpet = Arc::new(Mutex::new(Hpet::new()));
        mmio_bus.register(
            MmioRange {
                base: HPET_BASE,
                len: HPET_SIZE,
            },
            Box::new(SharedMmioDevice::new(hpet.clone())),
        )?;

        // ---------------------------------------------------------------------
        // Legacy ISA devices. These are wired so the guest's drivers can probe
        // and attach to them. Devices that span several non-contiguous port
        // windows share one instance via SharedIoDevice.
        // ---------------------------------------------------------------------

        // 8237A DMA controller pair. Reachable at 0x00-0x0F (controller 1),
        // 0xC0-0xDF (controller 2), and the page-register file 0x80-0x8F (which
        // also covers the 0x80 POST diagnostic port).
        let dma = Arc::new(Mutex::new(Dma::new()));
        for range in [
            IoRange {
                base: 0x00,
                len: 0x10,
            },
            IoRange {
                base: 0x80,
                len: 0x10,
            },
            IoRange {
                base: 0xC0,
                len: 0x20,
            },
        ] {
            io_bus.register(range, Box::new(SharedIoDevice::new(dma.clone())))?;
        }

        // Legacy system-control ports: 0x61 (NMI status / PC speaker / refresh)
        // and 0x92 (Port A: A20 gate + fast reset). 0xCF9 (reset control) is not
        // wired separately because it falls inside the PCI CONFIG_ADDRESS window
        // (0xCF8-0xCFF) owned by the PCI host bridge.
        let sysctl = Arc::new(Mutex::new(SystemControl::new()));
        for base in [0x61u16, 0x92] {
            io_bus.register(
                IoRange { base, len: 1 },
                Box::new(SharedIoDevice::new(sysctl.clone())),
            )?;
        }

        // i8042 PS/2 keyboard/mouse controller: data 0x60, status/command 0x64.
        // 0x61 in between belongs to the system-control block above.
        let i8042 = Arc::new(Mutex::new(I8042::new()));
        io_bus.register(
            IoRange { base: 0x60, len: 1 },
            Box::new(SharedIoDevice::new(i8042.clone())),
        )?;
        io_bus.register(
            IoRange { base: 0x64, len: 1 },
            Box::new(SharedIoDevice::new(i8042.clone())),
        )?;

        // Legacy IDE/ATA controllers, present with no media attached (the guest
        // detects the channel and finds no drive). Primary: 0x1F0-0x1F7 cmd +
        // 0x3F6 control; secondary: 0x170-0x177 cmd + 0x376 control.
        let ide_primary = Arc::new(Mutex::new(IdeController::new(0x1F0, 0x3F6, Vec::new())));
        io_bus.register(
            IoRange {
                base: 0x1F0,
                len: 8,
            },
            Box::new(SharedIoDevice::new(ide_primary.clone())),
        )?;
        io_bus.register(
            IoRange {
                base: 0x3F6,
                len: 1,
            },
            Box::new(SharedIoDevice::new(ide_primary.clone())),
        )?;
        let ide_secondary = Arc::new(Mutex::new(IdeController::new(0x170, 0x376, Vec::new())));
        io_bus.register(
            IoRange {
                base: 0x170,
                len: 8,
            },
            Box::new(SharedIoDevice::new(ide_secondary.clone())),
        )?;
        io_bus.register(
            IoRange {
                base: 0x376,
                len: 1,
            },
            Box::new(SharedIoDevice::new(ide_secondary.clone())),
        )?;

        // 82077AA floppy disk controller, no floppy inserted. The 0x3F0-0x3F7
        // window minus 0x3F6 (which is the IDE primary control port above):
        // 0x3F0-0x3F5 plus 0x3F7.
        let fdc = Arc::new(Mutex::new(Fdc::new()));
        io_bus.register(
            IoRange {
                base: 0x3F0,
                len: 6,
            },
            Box::new(SharedIoDevice::new(fdc.clone())),
        )?;
        io_bus.register(
            IoRange {
                base: 0x3F7,
                len: 1,
            },
            Box::new(SharedIoDevice::new(fdc.clone())),
        )?;

        Ok(PcDevices {
            powered_off: Default::default(),
            rtc,
            fw_cfg,
            ioapic,
            dma,
            sysctl,
            i8042,
            ide_primary,
            ide_secondary,
            fdc,
            hpet,
            debugcon,
            debugcon_port: PcDevices::default_debugcon_port(),
            firmware: None,
            pending_reset: Default::default(),
            pirq_routes: Arc::new(std::sync::atomic::AtomicU32::new(0x8080_8080)),
            stdvga: None,
            vga_rom: None,
            ide_bmdma: None,
            piix4_pm: None,
        })
    }
    pub(super) fn load_pc_kernel(
        &self,
        mem: &GuestMemoryMmap,
        config: &VmConfig,
        ide_primary: Option<&Arc<Mutex<IdeController>>>,
    ) -> Result<BootInfo> {
        if config.bios.is_some() {
            let (tss_addr, identity_map_addr) = kvm_setup_addresses();
            return Ok(BootInfo::X86_64(X86_64BootInfo {
                entry_point: 0xFFF0,
                boot_params_addr: GuestAddress(0),
                tss_addr,
                identity_map_addr,
                real_mode: None,
                firmware_reset: true,
            }));
        }
        // Legacy/El-Torito boot: if the image is an ISO-9660 CD (cheap probe for
        // "CD001" at offset 0x8001), set it up for a 16-bit real-mode BIOS boot
        // (load the boot image at 0x7C00, install the CD for INT 13h) instead of
        // loading a Linux kernel into long mode.
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut magic = [0u8; 5];
            let looks_iso = File::open(&config.kernel)
                .and_then(|mut f| {
                    f.seek(SeekFrom::Start(0x8001))?;
                    f.read_exact(&mut magic)
                })
                .map(|_| bios_boot::is_iso_image_header(&magic))
                .unwrap_or(false);
            if looks_iso {
                info!(path = %config.kernel.display(), "ISO image detected — El-Torito real-mode boot");
                let data = std::fs::read(&config.kernel)?;
                let boot = bios_boot::arm_real_mode_boot(mem, data)
                    .map_err(|e| Error::KernelLoad(format!("El-Torito boot setup: {e}")))?;
                let cdrom = Arc::new(boot.iso);
                // Also expose the ISO as an ATAPI CD-ROM on the primary IDE
                // master, so a guest that probes ATA for its CD/DVD (e.g.
                // TempleOS) finds and mounts it instead of stalling.
                if let Some(ide) = ide_primary {
                    ide.lock()
                        .map_err(|_| Error::Emulator("IDE boot binding poisoned".into()))?
                        .attach_cdrom(cdrom.clone());
                }
                let (tss_addr, identity_map_addr) = kvm_setup_addresses();
                return Ok(BootInfo::X86_64(X86_64BootInfo {
                    entry_point: 0x7C00,
                    boot_params_addr: GuestAddress(0),
                    tss_addr,
                    identity_map_addr,
                    real_mode: Some(X86_64RealModeBootInfo {
                        sregs: boot.sregs,
                        regs: boot.regs,
                        cdrom,
                        mem_bytes: config.memory.bytes(),
                    }),
                    firmware_reset: false,
                }));
            }
        }

        // Use the configured memory size (what we report to the kernel via e820),
        // NOT the actual allocated size (which includes padding for per-CPU overflow).
        let ram_layout = ram::Layout::new(config.memory.bytes())?;
        let mem_size = ram_layout.reported;
        if mem_size <= KERNEL_LOAD_ADDR + KVM_RESERVED_SIZE {
            return Err(Error::InvalidConfig(
                "memory is too small for kernel and reserved pages".to_string(),
            ));
        }

        // Calculate reserved_start for e820 and initrd placement (within reported memory)
        let reserved_start = align_down(ram_layout.low_end - KVM_RESERVED_SIZE, PAGE_SIZE);

        // Place identity map and TSS addresses in the MMIO gap below 4GB.
        // These must NOT overlap with registered guest memory slots.
        // KVM's set_tss_address creates an internal memory slot, which fails
        // with EEXIST if it overlaps user-registered memory.
        // The memory registration leaves a gap at KVM_TSS_IDENTITY_GAP_START for this purpose.
        let (tss_addr, identity_map_addr) = kvm_setup_addresses();

        let kernel = Self::load_kernel_image(mem, config, ram_layout, reserved_start)?;
        if kernel.low_end >= reserved_start {
            return Err(Error::KernelLoad(
                "kernel image overlaps reserved KVM region".to_string(),
            ));
        }

        let cmdline = Cmdline::new(&config.cmdline)?;
        if CMDLINE_ADDR + u64::from(cmdline.size()) >= BIOS_END {
            return Err(Error::KernelLoad("cmdline exceeds low memory".to_string()));
        }
        info!(cmdline = %config.cmdline, "loading kernel command line");
        cmdline.write(mem, GuestAddress(CMDLINE_ADDR))?;

        // The header limits where a Linux kernel accepts its initrd. Zero means
        // that it states no limit.
        let initrd_max = match kernel
            .setup_header
            .as_ref()
            .map(SetupHeader::initrd_addr_max)
        {
            None | Some(0) => reserved_start - 1,
            Some(limit) => u64::from(limit).min(reserved_start - 1),
        };
        let initrd = match &config.initrd {
            Some(path) => Some(Self::load_initrd(mem, path, initrd_max, kernel.low_end)?),
            None => None,
        };

        match kernel.setup_header {
            Some(header) => {
                Self::write_zero_page(mem, header, &cmdline, initrd, ram_layout, reserved_start)?;
            }
            None => {
                if let Some((address, size)) = initrd {
                    info!(
                        initrd_addr = format!("{:#x}", address.raw_value()),
                        initrd_size = size,
                        "initrd loaded for raw binary"
                    );
                }
            }
        }

        Ok(BootInfo::X86_64(X86_64BootInfo {
            entry_point: kernel.entry,
            boot_params_addr: GuestAddress(BOOT_PARAMS_ADDR),
            tss_addr,
            identity_map_addr,
            real_mode: None,
            firmware_reset: false,
        }))
    }

    /// Complete the kernel's setup header and publish the zero page.
    fn write_zero_page(
        mem: &GuestMemoryMmap,
        mut header: SetupHeader,
        cmdline: &Cmdline,
        initrd: Option<(GuestAddress, u64)>,
        ram_layout: ram::Layout,
        reserved_start: u64,
    ) -> Result<()> {
        header.set_type_of_loader(LOADER_UNDEFINED);
        header.set_loadflags(header.loadflags() | LOADED_HIGH | KEEP_SEGMENTS);
        header.set_cmd_line_ptr(CMDLINE_ADDR as u32);
        header.set_cmdline_size(cmdline.size());
        if let Some((address, size)) = initrd {
            // Both values fit: the initrd lies in RAM below 3 GiB.
            header.set_ramdisk_image(address.raw_value() as u32);
            header.set_ramdisk_size(size as u32);
        }

        let entries = Self::build_e820(ram_layout, reserved_start);
        debug!(entries = entries.len(), "built e820 map");
        let mut page = ZeroPage::new(&header);
        page.set_e820(&entries)?;
        page.write(mem, GuestAddress(BOOT_PARAMS_ADDR))
    }
}
