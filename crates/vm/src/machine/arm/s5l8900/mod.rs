//! Apple S5L8900 (iPod Touch 1G) firmware machine.
//!
//! The software backend owns the vCPU and its peripherals. This module loads
//! the boot ROM, iBoot and NOR images, connects the console and re-exports the
//! runtime types.

use vm_memory::GuestMemoryMmap;

use crate::config::VmConfig;
use crate::machine::arm::reset::armv7a_initial_cpu_state;
use crate::machine::arm::s3c64xx;
use crate::machine::{BoardDevices, BoardSetup, BootInfo, Machine};
use crate::vcpu::CpuState;
use rax_backend_emulator::arm::boards::s5l8900::{S5L_RAM_BASE, UART0_BASE};
#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
use rax_core::error::Error;
use rax_core::error::Result;
use rax_devices::bus::{IoBus, MmioBus};

pub mod boot;

pub use rax_backend_emulator::arm::boards::s5l8900 as runtime;
pub use runtime::S5L8900Vcpu;

pub struct S5l8900Machine;

impl Default for S5l8900Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl S5l8900Machine {
    pub const fn new() -> Self {
        Self
    }
}

impl Machine for S5l8900Machine {
    fn name(&self) -> &'static str {
        "s5l8900"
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
        s3c64xx::setup_board_devices(setup, io_bus, mmio_bus)
    }

    fn serial_mmio_base(&self) -> Option<u64> {
        Some(u64::from(UART0_BASE))
    }

    fn ram_base(&self) -> u64 {
        S5L_RAM_BASE
    }

    fn load_kernel(&self, mem: &GuestMemoryMmap, config: &VmConfig) -> Result<BootInfo> {
        boot::load_firmware(mem, config)
    }

    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    fn init_vm(&self, _vm: &rax_backend::kvm::KvmVm, _boot: &BootInfo) -> Result<()> {
        Err(Error::InvalidConfig(
            "KVM for ARMv7-A not supported".to_string(),
        ))
    }

    fn initial_cpu_state(&self, mem: &GuestMemoryMmap, boot: &BootInfo) -> Result<CpuState> {
        armv7a_initial_cpu_state(mem, boot)
    }
}
