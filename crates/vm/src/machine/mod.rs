//! Guest machine abstraction layer.
//!
//! A machine owns platform boot, RAM placement, and device wiring. Instruction
//! set semantics live in the `rax-isa-*` crates, while execution mechanisms live
//! in `rax-backend`.

#[cfg(feature = "guest-arm")]
pub mod arm;
pub mod common;
mod devices;
#[cfg(feature = "guest-hexagon")]
pub mod hexagon;
#[cfg(feature = "guest-riscv")]
pub mod riscv;
mod unavailable;
pub mod x86_64;

// Preserve board imports used by embedders before the family split.
#[cfg(feature = "guest-arm")]
pub use arm::arm926::{boot as arm926_boot, platform as arm926_platform};
#[cfg(feature = "guest-arm")]
pub use arm::{
    gt_b2710, integrator_cp as integratorcp, s3c64xx, s5l8900, versatile_pb as versatilepb,
    virt as arm_virt,
};
pub use common::{atags, fdt};
pub use devices::{BoardDevices, BoardSetup};
pub(crate) use devices::{PL011_MMIO_LEN, SERIAL_BASE};
#[cfg(feature = "guest-hexagon")]
pub use hexagon::{baremetal as hexagon_baremetal, comet as hexagon_comet};
#[cfg(feature = "guest-riscv")]
pub use riscv::{gsc, virt as riscv_virt};
pub use x86_64::pc;

use std::sync::{Arc, Mutex};

use vm_memory::{GuestAddress, GuestMemoryMmap};

use crate::config::{ArchKind, VmConfig};
use crate::vcpu::{CpuState, Registers, SystemRegisters};
#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
use rax_backend::kvm::KvmVm;
use rax_core::error::Result;
use rax_devices::bus::{IoBus, MmioBus};
use rax_devices::pci::PciStub;

/// Boot information for ARM platforms.
#[derive(Clone, Debug)]
pub struct ArmBootInfo {
    /// Entry point address
    pub entry_point: u64,
    /// Load address of the image
    pub load_addr: u64,
    /// Size of the loaded image
    pub image_size: u64,
    /// Device tree blob address (if applicable)
    pub dtb_addr: Option<u64>,
    /// Initial stack pointer
    pub initial_sp: Option<u64>,
}

/// Boot information for x86_64 kernel loading.
pub struct X86_64BootInfo {
    pub entry_point: u64,
    pub boot_params_addr: GuestAddress,
    pub tss_addr: u64,
    pub identity_map_addr: u64,
    pub real_mode: Option<X86_64RealModeBootInfo>,
    /// True when booting real guest firmware (`--bios`) from the architectural
    /// 16-bit reset vector `0xFFFF_FFF0`.
    pub firmware_reset: bool,
}

/// Per-VM real-mode BIOS state for x86_64 El-Torito boot.
pub struct X86_64RealModeBootInfo {
    pub sregs: SystemRegisters,
    pub regs: Registers,
    pub cdrom: Arc<Vec<u8>>,
    pub mem_bytes: u64,
}

/// Boot information for Hexagon bare-metal loading.
pub struct HexagonBootInfo {
    pub entry_point: u64,
    pub load_addr: u64,
    pub image_size: u64,
}

/// Boot information for RISC-V bare-metal loading.
pub struct RiscVBootInfo {
    pub entry_point: u64,
    pub load_addr: u64,
    pub image_size: u64,
    pub tohost_addr: Option<u64>,
}

/// Boot information returned after image loading.
pub enum BootInfo {
    X86_64(X86_64BootInfo),
    Hexagon(HexagonBootInfo),
    Arm(ArmBootInfo),
    RiscV(RiscVBootInfo),
}

impl BootInfo {
    pub fn entry_point(&self) -> u64 {
        match self {
            BootInfo::X86_64(info) => info.entry_point,
            BootInfo::Hexagon(info) => info.entry_point,
            BootInfo::Arm(info) => info.entry_point,
            BootInfo::RiscV(info) => info.entry_point,
        }
    }

    pub fn as_x86_64(&self) -> Option<&X86_64BootInfo> {
        match self {
            BootInfo::X86_64(info) => Some(info),
            _ => None,
        }
    }

    pub fn as_hexagon(&self) -> Option<&HexagonBootInfo> {
        match self {
            BootInfo::Hexagon(info) => Some(info),
            _ => None,
        }
    }

    pub fn as_arm(&self) -> Option<&ArmBootInfo> {
        match self {
            BootInfo::Arm(info) => Some(info),
            _ => None,
        }
    }

    pub fn as_riscv(&self) -> Option<&RiscVBootInfo> {
        match self {
            BootInfo::RiscV(info) => Some(info),
            _ => None,
        }
    }
}

/// Guest machine abstraction.
pub trait Machine: Send + Sync {
    /// Machine name.
    fn name(&self) -> &'static str;

    /// Set up machine-specific I/O devices.
    fn setup_devices(&self, io_bus: &mut IoBus, mmio_bus: &mut MmioBus) -> Result<()>;

    /// Additive ownership hook. Non-PC boards keep their existing setup path.
    fn setup_owned_devices(
        &self,
        io_bus: &mut IoBus,
        mmio_bus: &mut MmioBus,
    ) -> Result<Option<x86_64::pc::PcDevices>> {
        self.setup_devices(io_bus, mmio_bus)?;
        Ok(None)
    }

    /// Create and connect the PCI host bridge of a board that has one.
    ///
    /// The VM calls this after `setup_owned_devices`. It attaches the optional
    /// PCI models to the bridge before it calls `setup_board_devices`.
    fn setup_pci_bridge(
        &self,
        _io_bus: &mut IoBus,
        _mmio_bus: &mut MmioBus,
    ) -> Result<Option<Arc<Mutex<PciStub>>>> {
        Ok(None)
    }

    /// Create and connect the console, timer and interrupt controllers.
    ///
    /// By default the console is a 16550 at `serial_mmio_base`.
    fn setup_board_devices(
        &self,
        setup: &BoardSetup<'_>,
        io_bus: &mut IoBus,
        mmio_bus: &mut MmioBus,
    ) -> Result<BoardDevices> {
        BoardDevices::with_uart(self.serial_mmio_base(), setup, io_bus, mmio_bus)
    }

    /// Load with the same machine-local devices returned by setup_owned_devices.
    fn load_kernel_with_devices(
        &self,
        mem: &GuestMemoryMmap,
        config: &VmConfig,
        _devices: Option<&x86_64::pc::PcDevices>,
    ) -> Result<BootInfo> {
        self.load_kernel(mem, config)
    }

    /// Optional MMIO base for the serial device.
    fn serial_mmio_base(&self) -> Option<u64> {
        None
    }

    /// Optional IRQ line for the serial device.
    fn serial_irq(&self) -> Option<u32> {
        None
    }

    /// Guest physical address where platform RAM begins. x86 RAM starts at 0;
    /// ARM platforms place RAM above the device MMIO window.
    fn ram_base(&self) -> u64 {
        0
    }

    /// Load kernel and prepare boot environment.
    fn load_kernel(&self, mem: &GuestMemoryMmap, config: &VmConfig) -> Result<BootInfo>;

    /// Initialize VM-level state (IRQ chip, PIT, TSS, identity map).
    /// This is KVM-specific.
    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    fn init_vm(&self, vm: &KvmVm, boot: &BootInfo) -> Result<()>;

    /// Get initial CPU state for booting.
    /// Writes necessary structures (GDT, page tables) to guest memory
    /// and returns the initial CPU state.
    fn initial_cpu_state(&self, mem: &GuestMemoryMmap, boot: &BootInfo) -> Result<CpuState>;
}

/// Compatibility name retained while callers migrate from `arch` to
/// `machine` terminology.
pub use Machine as Arch;

/// Create a machine implementation honoring board-level selection in [`VmConfig`].
///
/// `arm_board` has priority over `RAX_MACHINE`, as in the software backend. Both
/// must select the same board, because the backend creates the vCPUs.
pub fn from_config(config: &VmConfig) -> Box<dyn Machine> {
    #[cfg(feature = "guest-hexagon")]
    if config.arch == ArchKind::Hexagon
        && config.hexagon_board == Some(crate::config::HexagonBoardKind::Comet)
    {
        return Box::new(hexagon_comet::CometMachine);
    }
    #[cfg(feature = "guest-arm")]
    if let Some(board) = config.arm_board {
        use crate::config::Arm32BoardKind;

        // Config validation rejects a board of another architecture.
        match (config.arch, board) {
            (ArchKind::Armv5tej, Arm32BoardKind::IntegratorCp) => {
                return Box::new(integratorcp::IntegratorCpMachine::new());
            }
            (ArchKind::Armv5tej, _) => {
                return Box::new(versatilepb::VersatilePbMachine::new());
            }
            (ArchKind::Armv7a, Arm32BoardKind::S5l8900) => {
                return Box::new(arm::s5l8900::S5l8900Machine::new());
            }
            (ArchKind::Armv7a, Arm32BoardKind::S3c64xx) => {
                return Box::new(arm::s3c64xx::S3c64xxMachine::new());
            }
            _ => {}
        }
    }
    from_arch_kind(config.arch)
}

/// Create a machine implementation from the legacy architecture selector and
/// `RAX_MACHINE`.
///
/// A guest left out of this build gets a machine whose operations all fail
/// with a configuration error.
pub fn from_arch_kind(kind: ArchKind) -> Box<dyn Machine> {
    match kind {
        #[cfg(feature = "guest-x86_64")]
        ArchKind::X86_64 => Box::new(x86_64::pc::PcMachine::new()),
        #[cfg(feature = "guest-hexagon")]
        ArchKind::Hexagon => Box::new(hexagon::baremetal::HexagonBaremetalMachine::new()),
        #[cfg(feature = "guest-riscv")]
        ArchKind::Riscv64 => match std::env::var("RAX_MACHINE").as_deref() {
            Ok("gsc") => Box::new(riscv::gsc::GscMachine::new()),
            _ => Box::new(riscv::virt::RiscvVirtMachine::new()),
        },
        #[cfg(feature = "guest-arm")]
        ArchKind::Aarch64
        | ArchKind::Armv5tej
        | ArchKind::Armv7a
        | ArchKind::Armv8a32
        | ArchKind::CortexM
        | ArchKind::CortexR => arm_machine(kind),
        #[allow(unreachable_patterns)]
        arch => Box::new(unavailable::UnavailableMachine { arch }),
    }
}

#[cfg(feature = "guest-arm")]
fn arm_machine(kind: ArchKind) -> Box<dyn Machine> {
    match kind {
        ArchKind::Armv5tej => match std::env::var("RAX_MACHINE").as_deref() {
            Ok("integratorcp" | "integrator_cp") => {
                Box::new(integratorcp::IntegratorCpMachine::new())
            }
            _ => Box::new(versatilepb::VersatilePbMachine::new()),
        },
        ArchKind::Armv7a => match std::env::var("RAX_MACHINE").as_deref() {
            Ok("s5l8900") => Box::new(arm::s5l8900::S5l8900Machine::new()),
            _ => Box::new(arm::s3c64xx::S3c64xxMachine::new()),
        },
        ArchKind::Armv8a32 => Box::new(arm::virt::Armv8a32VirtMachine::new()),
        ArchKind::CortexM => Box::new(arm::virt::CortexMMachine::new()),
        ArchKind::CortexR => Box::new(arm::virt::CortexRMachine::new()),
        ArchKind::Aarch64 => Box::new(arm::virt::Aarch64VirtMachine::new()),
        arch => Box::new(unavailable::UnavailableMachine { arch }),
    }
}

/// Compatibility factory retained for callers using the previous module API.
pub fn from_kind(kind: ArchKind) -> Box<dyn Machine> {
    from_arch_kind(kind)
}
