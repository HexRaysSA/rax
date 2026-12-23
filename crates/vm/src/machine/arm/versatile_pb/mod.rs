//! RealView Versatile/PB926EJ-S (`versatilepb`, `MACH_TYPE = 387`) machine.
//!
//! The software backend owns the shared ARM926 vCPU and its peripherals. This
//! module selects the board, loads its image and re-exports the runtime types.

use vm_memory::GuestMemoryMmap;

use crate::config::{Arm32BoardKind, VmConfig};
use crate::machine::arm::arm926;
use crate::machine::arm::arm926::boot::{
    MACH_TYPE_VERSATILE_PB, arm926_initial_cpu_state, load_arm926_board_image,
};
use crate::machine::{BoardDevices, BoardSetup, BootInfo, Machine};
use crate::vcpu::CpuState;
#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
use rax_core::error::Error;
use rax_core::error::Result;
use rax_devices::bus::{IoBus, MmioBus};

pub use rax_backend_emulator::arm::boards::arm926::{
    ARM926_POWEROFF_BASE, ARM926_POWEROFF_MAGIC, Arm926BoardVcpu, BoardPeripherals,
    IntegratorCpDevices, VERSATILEPB_UART0_BASE, VERSATILEPB_UART0_IRQ, VersatilePbDevices,
};

pub struct VersatilePbMachine;

impl Default for VersatilePbMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl VersatilePbMachine {
    pub const fn new() -> Self {
        Self
    }
}

impl Machine for VersatilePbMachine {
    fn name(&self) -> &'static str {
        "versatilepb"
    }

    fn setup_devices(&self, _io_bus: &mut IoBus, _mmio_bus: &mut MmioBus) -> Result<()> {
        Ok(())
    }

    fn setup_board_devices(
        &self,
        setup: &BoardSetup<'_>,
        io_bus: &mut IoBus,
        mmio_bus: &mut MmioBus,
    ) -> Result<BoardDevices> {
        arm926::setup_board_devices(VERSATILEPB_UART0_BASE, setup, io_bus, mmio_bus)
    }

    fn serial_mmio_base(&self) -> Option<u64> {
        Some(VERSATILEPB_UART0_BASE)
    }

    fn serial_irq(&self) -> Option<u32> {
        Some(VERSATILEPB_UART0_IRQ)
    }

    fn ram_base(&self) -> u64 {
        0
    }

    fn load_kernel(&self, mem: &GuestMemoryMmap, config: &VmConfig) -> Result<BootInfo> {
        Ok(BootInfo::Arm(load_arm926_board_image(
            Arm32BoardKind::VersatilePb,
            mem,
            config,
        )?))
    }

    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    fn init_vm(&self, _vm: &rax_backend::kvm::KvmVm, _boot: &BootInfo) -> Result<()> {
        Err(Error::InvalidConfig(
            "KVM is not supported for ARMv5TEJ Versatile/PB".into(),
        ))
    }

    fn initial_cpu_state(&self, mem: &GuestMemoryMmap, boot: &BootInfo) -> Result<CpuState> {
        arm926_initial_cpu_state(mem, boot, MACH_TYPE_VERSATILE_PB)
    }
}
