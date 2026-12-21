//! ARM Integrator/CP + CM926EJ-S (`integratorcp`, `MACH_TYPE = 275`) system machine
//! (`ARM DUI 0159B` & `ARM DUI 0221B`).

use vm_memory::GuestMemoryMmap;

use crate::config::{Arm32BoardKind, VmConfig};
use crate::devices::bus::{IoBus, MmioBus};
#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
use crate::error::Error;
use crate::error::Result;
use crate::machine::arm::arm926::boot::{MACH_TYPE_INTEGRATOR_CP, load_arm926_board_image};
use crate::machine::versatilepb::arm926_initial_cpu_state;
use crate::machine::{BootInfo, Machine};
use crate::vm::vcpu::CpuState;

/// Integrator/CP primary console PL011 UART0 base (`0x1600_0000`).
pub const INTEGRATORCP_UART0_BASE: u64 = 0x1600_0000;
/// Integrator/CP UART0 PIC IRQ line (`1`).
pub const INTEGRATORCP_UART0_IRQ: u32 = 1;

pub struct IntegratorCpMachine;

impl Default for IntegratorCpMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl IntegratorCpMachine {
    pub const fn new() -> Self {
        Self
    }
}

impl Machine for IntegratorCpMachine {
    fn name(&self) -> &'static str {
        "integratorcp"
    }

    fn setup_devices(&self, _io_bus: &mut IoBus, _mmio_bus: &mut MmioBus) -> Result<()> {
        Ok(())
    }

    fn serial_mmio_base(&self) -> Option<u64> {
        Some(INTEGRATORCP_UART0_BASE)
    }

    fn serial_irq(&self) -> Option<u32> {
        Some(INTEGRATORCP_UART0_IRQ)
    }

    fn ram_base(&self) -> u64 {
        0
    }

    fn load_kernel(&self, mem: &GuestMemoryMmap, config: &VmConfig) -> Result<BootInfo> {
        Ok(BootInfo::Arm(load_arm926_board_image(
            Arm32BoardKind::IntegratorCp,
            mem,
            config,
        )?))
    }

    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    fn init_vm(&self, _vm: &crate::backend::kvm::KvmVm, _boot: &BootInfo) -> Result<()> {
        Err(Error::InvalidConfig(
            "KVM is not supported for ARMv5TEJ Integrator/CP".into(),
        ))
    }

    fn initial_cpu_state(&self, mem: &GuestMemoryMmap, boot: &BootInfo) -> Result<CpuState> {
        arm926_initial_cpu_state(mem, boot, MACH_TYPE_INTEGRATOR_CP)
    }
}
