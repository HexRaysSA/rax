//! ARM guest machines that model no particular hardware board.
//!
//! This module provides machine definitions for the ARM family:
//! - AArch64 (64-bit ARMv8-A)
//! - ARMv8-A AArch32 (32-bit mode on ARMv8)
//! - Cortex-M (Thumb-2 based microcontrollers)
//! - Cortex-R (real-time processors)

use std::fs::File;
use std::io::Read;
use std::sync::{Arc, Mutex};

use rax_elf::EM_AARCH64;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use crate::config::VmConfig;
use crate::machine::arm::reset::armv7a_initial_cpu_state;
use crate::machine::arm::s3c64xx::boot::load_linux;
use crate::machine::common::elf;
use crate::machine::{BoardDevices, BoardSetup, BootInfo, Machine, PL011_MMIO_LEN};
use crate::vcpu::CpuState;
use rax_core::error::{Error, Result};
use rax_devices::bus::{IoBus, MmioBus, MmioRange};
use rax_devices::serial::pl011::{Pl011, Pl011MmioDevice};

// =============================================================================
// ARM Boot Info
// =============================================================================

pub use crate::machine::ArmBootInfo;

// =============================================================================
// AArch64 virtual machine
// =============================================================================

pub use rax_platform::arm_virt::{
    AARCH64_GICD_BASE, AARCH64_GICR_BASE, AARCH64_GICR_HIGH_BASE, AARCH64_RAM_BASE,
    AARCH64_UART_BASE, AARCH64_UART_IRQ,
};
use rax_platform::arm_virt::{
    GICD_SIZE, GICR_SIZE_PER_CPU, UART_SIZE, aarch64_redist_high_base, aarch64_redist_regions,
};

/// ARM64 `Image` header magic ("ARM\x64") at offset 56.
pub const AARCH64_IMAGE_MAGIC: u32 = 0x644D_5241;

/// Fields of the ARM64 Image header needed for placement (all little-endian).
struct Aarch64ImageHeader {
    /// Image load offset from a 2MB-aligned RAM base.
    text_offset: u64,
    /// Effective kernel memory footprint (incl. BSS); 0 on very old kernels.
    image_size: u64,
}

fn parse_aarch64_image_header(buf: &[u8]) -> Option<Aarch64ImageHeader> {
    if buf.len() < 64 {
        return None;
    }
    let magic = u32::from_le_bytes(buf[56..60].try_into().unwrap());
    if magic != AARCH64_IMAGE_MAGIC {
        return None;
    }
    Some(Aarch64ImageHeader {
        text_offset: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
        image_size: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
    })
}

/// Returns true when the file looks like an ARM64 Linux `Image`.
pub fn is_aarch64_image(buf: &[u8]) -> bool {
    parse_aarch64_image_header(buf).is_some()
}

pub struct Aarch64VirtMachine;

impl Aarch64VirtMachine {
    pub fn new() -> Self {
        Aarch64VirtMachine
    }

    fn load_elf(mem: &GuestMemoryMmap, buf: &[u8]) -> Result<ArmBootInfo> {
        let elf = elf::parse(buf)?;

        if !elf.is_64() {
            return Err(Error::KernelLoad("AArch64 ELF must be 64-bit".to_string()));
        }

        // Check for ARM64 machine type
        let machine = elf.header().e_machine;
        if machine != EM_AARCH64 {
            return Err(Error::KernelLoad(format!(
                "Expected AArch64 ELF (e_machine=183), got {machine}"
            )));
        }

        let mut min_addr = u64::MAX;
        let mut max_addr = 0u64;

        for ph in elf.load_segments() {
            let file_start = ph.p_offset as usize;
            let file_end = file_start
                .checked_add(ph.p_filesz as usize)
                .ok_or_else(|| Error::KernelLoad("ELF segment overflow".to_string()))?;
            if file_end > buf.len() {
                return Err(Error::KernelLoad("ELF segment out of range".to_string()));
            }
            let load_addr = if ph.p_paddr != 0 {
                ph.p_paddr
            } else {
                ph.p_vaddr
            };

            mem.write_slice(&buf[file_start..file_end], GuestAddress(load_addr))?;

            min_addr = min_addr.min(load_addr);
            max_addr = max_addr.max(load_addr + ph.p_memsz);
        }

        Ok(ArmBootInfo {
            entry_point: elf.entry(),
            load_addr: min_addr,
            image_size: max_addr.saturating_sub(min_addr),
            dtb_addr: None,
            initial_sp: None,
        })
    }

    fn load_raw(mem: &GuestMemoryMmap, buf: &[u8]) -> Result<ArmBootInfo> {
        // ARM64 boot protocol: load the Image at a 2MB-aligned base plus the
        // header's text_offset. image_size covers BSS, which must not overlap
        // anything we place after the kernel.
        let header = parse_aarch64_image_header(buf);
        let text_offset = header.as_ref().map(|h| h.text_offset).unwrap_or(0);
        let image_size = header
            .as_ref()
            .map(|h| h.image_size)
            .filter(|&s| s != 0)
            .unwrap_or(buf.len() as u64)
            .max(buf.len() as u64);

        let load_addr = AARCH64_RAM_BASE + text_offset;
        mem.write_slice(buf, GuestAddress(load_addr))?;

        Ok(ArmBootInfo {
            entry_point: load_addr,
            load_addr,
            image_size,
            dtb_addr: None,
            initial_sp: None,
        })
    }

    /// Build the device tree for the configured AArch64 virt CPU topology, RAM,
    /// GICv3, the architected timer, PSCI over HVC, and a PL011 console.
    fn build_dtb(
        cmdline: &str,
        ram_base: u64,
        ram_size: u64,
        initrd: Option<(u64, u64)>,
        cpu_count: u8,
        high_base: u64,
    ) -> Vec<u8> {
        use rax_platform::fdt::FdtBuilder;

        const PHANDLE_GIC: u32 = 1;
        const PHANDLE_CLK: u32 = 2;
        // Device tree interrupt cells: <type intid flags>.
        const GIC_SPI: u32 = 0;
        const GIC_PPI: u32 = 1;
        const IRQ_LEVEL_HI: u32 = 4;

        let mut fdt = FdtBuilder::new();
        fdt.begin_node("");
        fdt.prop_str("compatible", "linux,dummy-virt");
        fdt.prop_u32("#address-cells", 2);
        fdt.prop_u32("#size-cells", 2);
        fdt.prop_u32("interrupt-parent", PHANDLE_GIC);

        fdt.begin_node("chosen");
        fdt.prop_str("bootargs", cmdline);
        fdt.prop_str("stdout-path", &format!("/pl011@{AARCH64_UART_BASE:x}"));
        if let Some((start, end)) = initrd {
            fdt.prop_u64("linux,initrd-start", start);
            fdt.prop_u64("linux,initrd-end", end);
        }
        fdt.end_node();

        fdt.begin_node(&format!("memory@{ram_base:x}"));
        fdt.prop_str("device_type", "memory");
        fdt.prop_cells(
            "reg",
            &[
                (ram_base >> 32) as u32,
                ram_base as u32,
                (ram_size >> 32) as u32,
                ram_size as u32,
            ],
        );
        fdt.end_node();

        fdt.begin_node("cpus");
        fdt.prop_u32("#address-cells", 1);
        fdt.prop_u32("#size-cells", 0);
        for id in 0..cpu_count {
            fdt.begin_node(&format!("cpu@{id:x}"));
            fdt.prop_str("device_type", "cpu");
            fdt.prop_str("compatible", "arm,arm-v8");
            fdt.prop_u32("reg", u32::from(id));
            fdt.prop_str("enable-method", "psci");
            fdt.end_node();
        }
        fdt.end_node();

        fdt.begin_node("psci");
        fdt.prop_str_list("compatible", &["arm,psci-1.0", "arm,psci-0.2"]);
        fdt.prop_str("method", "hvc");
        fdt.end_node();

        fdt.begin_node(&format!("intc@{AARCH64_GICD_BASE:x}"));
        fdt.prop_str("compatible", "arm,gic-v3");
        fdt.prop_u32("#interrupt-cells", 3);
        fdt.prop_empty("interrupt-controller");
        let regions = aarch64_redist_regions(cpu_count, high_base);
        let mut reg = vec![
            (AARCH64_GICD_BASE >> 32) as u32,
            AARCH64_GICD_BASE as u32,
            (GICD_SIZE >> 32) as u32,
            GICD_SIZE as u32,
        ];
        for (base, size) in regions {
            if size != 0 {
                reg.extend([
                    (base >> 32) as u32,
                    base as u32,
                    (size >> 32) as u32,
                    size as u32,
                ]);
            }
        }
        fdt.prop_cells("reg", &reg);
        fdt.prop_u32(
            "#redistributor-regions",
            if regions[1].1 == 0 { 1 } else { 2 },
        );
        fdt.prop_u64("redistributor-stride", GICR_SIZE_PER_CPU);
        fdt.prop_u32("phandle", PHANDLE_GIC);
        fdt.end_node();

        fdt.begin_node("timer");
        fdt.prop_str("compatible", "arm,armv8-timer");
        fdt.prop_cells(
            "interrupts",
            &[
                GIC_PPI,
                13,
                IRQ_LEVEL_HI, // secure physical
                GIC_PPI,
                14,
                IRQ_LEVEL_HI, // non-secure physical
                GIC_PPI,
                11,
                IRQ_LEVEL_HI, // virtual
                GIC_PPI,
                10,
                IRQ_LEVEL_HI, // hypervisor
            ],
        );
        fdt.prop_empty("always-on");
        fdt.end_node();

        fdt.begin_node("apb-pclk");
        fdt.prop_str("compatible", "fixed-clock");
        fdt.prop_u32("#clock-cells", 0);
        fdt.prop_u32("clock-frequency", 24_000_000);
        fdt.prop_str("clock-output-names", "clk24mhz");
        fdt.prop_u32("phandle", PHANDLE_CLK);
        fdt.end_node();

        fdt.begin_node(&format!("pl011@{AARCH64_UART_BASE:x}"));
        fdt.prop_str_list("compatible", &["arm,pl011", "arm,primecell"]);
        fdt.prop_cells(
            "reg",
            &[
                (AARCH64_UART_BASE >> 32) as u32,
                AARCH64_UART_BASE as u32,
                0,
                UART_SIZE as u32,
            ],
        );
        fdt.prop_cells(
            "interrupts",
            &[GIC_SPI, AARCH64_UART_IRQ - 32, IRQ_LEVEL_HI],
        );
        fdt.prop_cells("clocks", &[PHANDLE_CLK, PHANDLE_CLK]);
        fdt.prop_str_list("clock-names", &["uartclk", "apb_pclk"]);
        fdt.end_node();

        fdt.end_node();
        fdt.finish()
    }
}

impl Machine for Aarch64VirtMachine {
    fn name(&self) -> &'static str {
        "aarch64"
    }

    fn setup_devices(&self, _io_bus: &mut IoBus, _mmio_bus: &mut MmioBus) -> Result<()> {
        // ARM uses MMIO for everything, no port I/O
        // TODO: Register PL011 UART, GIC, etc.
        Ok(())
    }

    fn setup_board_devices(
        &self,
        setup: &BoardSetup<'_>,
        io_bus: &mut IoBus,
        mmio_bus: &mut MmioBus,
    ) -> Result<BoardDevices> {
        let base = AARCH64_UART_BASE;
        let pl011 = Arc::new(Mutex::new(Pl011::new()));
        mmio_bus.register(
            MmioRange {
                base,
                len: PL011_MMIO_LEN,
            },
            Box::new(Pl011MmioDevice::new(base, pl011.clone())),
        )?;
        let devices = BoardDevices::with_other_console(Some(base), setup, io_bus, mmio_bus)?;
        Ok(BoardDevices {
            pl011: Some(pl011),
            ..devices
        })
    }

    fn serial_mmio_base(&self) -> Option<u64> {
        Some(AARCH64_UART_BASE)
    }

    fn serial_irq(&self) -> Option<u32> {
        Some(AARCH64_UART_IRQ) // SPI 1 (first SPI is 32)
    }

    fn ram_base(&self) -> u64 {
        AARCH64_RAM_BASE
    }

    fn load_kernel(&self, mem: &GuestMemoryMmap, config: &VmConfig) -> Result<BootInfo> {
        let mut file = File::open(&config.kernel)?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;

        if buf.len() < 4 {
            return Err(Error::KernelLoad("image is too small".to_string()));
        }

        let mut info = if buf.starts_with(b"\x7fELF") {
            Self::load_elf(mem, &buf)?
        } else {
            Self::load_raw(mem, &buf)?
        };

        let ram_size = config.memory.bytes();
        let ram_end = AARCH64_RAM_BASE + ram_size;
        const ALIGN_2M: u64 = 0x20_0000;
        let align_2m = |addr: u64| (addr + ALIGN_2M - 1) & !(ALIGN_2M - 1);

        // Place the initrd (optional) and DTB above the kernel footprint.
        let mut next = align_2m(info.load_addr + info.image_size);

        let initrd_range = match &config.initrd {
            Some(path) => {
                let mut initrd = Vec::new();
                File::open(path)?.read_to_end(&mut initrd)?;
                let start = next;
                let end = start + initrd.len() as u64;
                if end > ram_end {
                    return Err(Error::KernelLoad(format!(
                        "initrd ({} bytes) does not fit in guest RAM",
                        initrd.len()
                    )));
                }
                mem.write_slice(&initrd, GuestAddress(start))?;
                next = align_2m(end);
                Some((start, end))
            }
            None => None,
        };

        let dtb = Self::build_dtb(
            &config.cmdline,
            AARCH64_RAM_BASE,
            ram_size,
            initrd_range,
            config.vcpus,
            aarch64_redist_high_base(ram_end)?,
        );
        let dtb_addr = next;
        if dtb_addr + dtb.len() as u64 > ram_end {
            return Err(Error::KernelLoad(
                "no room for device tree in guest RAM".to_string(),
            ));
        }
        mem.write_slice(&dtb, GuestAddress(dtb_addr))?;

        tracing::info!(
            entry = format!("{:#x}", info.entry_point),
            image_size = info.image_size,
            dtb_addr = format!("{:#x}", dtb_addr),
            dtb_size = dtb.len(),
            initrd = ?initrd_range.map(|(s, e)| format!("{s:#x}..{e:#x}")),
            "AArch64 boot layout"
        );

        info.dtb_addr = Some(dtb_addr);
        info.initial_sp = Some(ram_end & !0xF);
        Ok(BootInfo::Arm(info))
    }

    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    fn init_vm(&self, _vm: &rax_backend::kvm::KvmVm, _boot: &BootInfo) -> Result<()> {
        // TODO: Initialize KVM for ARM
        Err(Error::InvalidConfig(
            "KVM for AArch64 not yet implemented".to_string(),
        ))
    }

    fn initial_cpu_state(&self, _mem: &GuestMemoryMmap, boot: &BootInfo) -> Result<CpuState> {
        use crate::vcpu::{Aarch64Registers, Aarch64SystemRegisters};

        let boot = match boot {
            BootInfo::Arm(info) => info,
            _ => return Err(Error::InvalidConfig("expected ARM boot info".to_string())),
        };

        // ARM64 boot protocol: PC at the image entry, x0 = DTB physical
        // address, x1-x3 zero, MMU off, all interrupts masked at EL1h (the
        // default PSTATE is 0x3C5). The kernel sets up its own stack.
        let mut regs = Aarch64Registers::default();
        regs.pc = boot.entry_point;
        regs.sp = boot.initial_sp.unwrap_or(0) & !0xF;
        regs.x[0] = boot.dtb_addr.unwrap_or(0);

        let mut sregs = Aarch64SystemRegisters::default();
        sregs.sctlr_el1 = 0; // MMU off, caches off initially

        Ok(CpuState::aarch64(regs, sregs))
    }
}

// =============================================================================
// ARMv8-A AArch32 Mode
// =============================================================================

/// UART base address, common for Versatile/RealView
const ARMV8A32_UART_BASE: u64 = 0x1010_0000;

pub struct Armv8a32VirtMachine;

impl Armv8a32VirtMachine {
    pub fn new() -> Self {
        Armv8a32VirtMachine
    }
}

impl Machine for Armv8a32VirtMachine {
    fn name(&self) -> &'static str {
        "armv8a32"
    }

    fn setup_devices(&self, _io_bus: &mut IoBus, _mmio_bus: &mut MmioBus) -> Result<()> {
        Ok(())
    }

    fn serial_mmio_base(&self) -> Option<u64> {
        Some(ARMV8A32_UART_BASE)
    }

    fn load_kernel(&self, mem: &GuestMemoryMmap, config: &VmConfig) -> Result<BootInfo> {
        // Same as the S3C64xx board for now
        load_linux(mem, config)
    }

    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    fn init_vm(&self, _vm: &rax_backend::kvm::KvmVm, _boot: &BootInfo) -> Result<()> {
        Err(Error::InvalidConfig(
            "KVM for ARMv8-A AArch32 not supported".to_string(),
        ))
    }

    fn initial_cpu_state(&self, mem: &GuestMemoryMmap, boot: &BootInfo) -> Result<CpuState> {
        armv7a_initial_cpu_state(mem, boot)
    }
}

// =============================================================================
// Cortex-M machine
// =============================================================================

/// Default UART base for Cortex-M (varies by vendor, using ARM MPS2 as example)
const CORTEXM_UART_BASE: u64 = 0x4000_4000;
/// Default vector table address
const CORTEXM_VTOR_DEFAULT: u32 = 0x0000_0000;

pub struct CortexMMachine;

impl CortexMMachine {
    pub fn new() -> Self {
        CortexMMachine
    }
}

impl Machine for CortexMMachine {
    fn name(&self) -> &'static str {
        "cortex-m"
    }

    fn setup_devices(&self, _io_bus: &mut IoBus, _mmio_bus: &mut MmioBus) -> Result<()> {
        Ok(())
    }

    fn serial_mmio_base(&self) -> Option<u64> {
        Some(CORTEXM_UART_BASE)
    }

    fn load_kernel(&self, mem: &GuestMemoryMmap, config: &VmConfig) -> Result<BootInfo> {
        let mut file = File::open(&config.kernel)?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;

        if buf.len() < 8 {
            return Err(Error::KernelLoad("image is too small".to_string()));
        }

        // Cortex-M vector table starts at load address
        // First word is initial SP, second word is reset handler
        let load_addr = 0u64;
        mem.write_slice(&buf, GuestAddress(load_addr))?;

        // Read initial SP and reset handler from vector table
        let initial_sp = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        let reset_handler = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);

        let info = ArmBootInfo {
            entry_point: reset_handler as u64,
            load_addr,
            image_size: buf.len() as u64,
            dtb_addr: None,
            initial_sp: Some(initial_sp as u64),
        };

        Ok(BootInfo::Arm(info))
    }

    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    fn init_vm(&self, _vm: &rax_backend::kvm::KvmVm, _boot: &BootInfo) -> Result<()> {
        Err(Error::InvalidConfig(
            "KVM for Cortex-M not supported".to_string(),
        ))
    }

    fn initial_cpu_state(&self, _mem: &GuestMemoryMmap, boot: &BootInfo) -> Result<CpuState> {
        use crate::vcpu::{CortexMRegisters, CortexMSystemRegisters};

        let boot = match boot {
            BootInfo::Arm(info) => info,
            _ => return Err(Error::InvalidConfig("expected ARM boot info".to_string())),
        };

        let mut regs = CortexMRegisters::default();
        // PC must have LSB set for Thumb mode (Cortex-M is always Thumb)
        regs.pc = (boot.entry_point as u32) & !1;
        regs.msp = boot.initial_sp.unwrap_or(0x2000_0000) as u32;
        regs.xpsr = 0x0100_0000; // Thumb bit set

        let mut sregs = CortexMSystemRegisters::default();
        sregs.vtor = boot.load_addr as u32;

        Ok(CpuState::cortex_m(regs, sregs))
    }
}

// =============================================================================
// Cortex-R machine
// =============================================================================

pub struct CortexRMachine;

impl CortexRMachine {
    pub fn new() -> Self {
        CortexRMachine
    }
}

impl Machine for CortexRMachine {
    fn name(&self) -> &'static str {
        "cortex-r"
    }

    fn setup_devices(&self, _io_bus: &mut IoBus, _mmio_bus: &mut MmioBus) -> Result<()> {
        Ok(())
    }

    fn serial_mmio_base(&self) -> Option<u64> {
        Some(0x1010_0000) // Typical for Cortex-R platforms
    }

    fn load_kernel(&self, mem: &GuestMemoryMmap, config: &VmConfig) -> Result<BootInfo> {
        // Same as the S3C64xx board for now
        load_linux(mem, config)
    }

    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    fn init_vm(&self, _vm: &rax_backend::kvm::KvmVm, _boot: &BootInfo) -> Result<()> {
        Err(Error::InvalidConfig(
            "KVM for Cortex-R not supported".to_string(),
        ))
    }

    fn initial_cpu_state(&self, mem: &GuestMemoryMmap, boot: &BootInfo) -> Result<CpuState> {
        // Cortex-R uses AArch32 state
        armv7a_initial_cpu_state(mem, boot)
    }
}

// Names of the S3C64xx board from before it had its own module.
pub use super::s3c64xx::boot::{
    DTB_ADDR as ARMV7A_DTB_ADDR, INITRD_ADDR as ARMV7A_INITRD_ADDR, RAM_BASE as ARMV7A_RAM_BASE,
    TEXT_OFFSET as ARMV7A_TEXT_OFFSET,
};
pub use super::s3c64xx::{S3c64xxMachine as Armv7aVirtMachine, S3c64xxMachine as Armv7aArch};

// Compatibility names retained for the previous architecture terminology.
pub use Aarch64VirtMachine as Aarch64Arch;
pub use Armv8a32VirtMachine as Armv8a32Arch;
pub use CortexMMachine as CortexMArch;
pub use CortexRMachine as CortexRArch;

#[cfg(test)]
mod tests;
