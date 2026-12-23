//! Samsung S3C64xx (SMDK6410) machine.
//!
//! The software backend owns the vCPU and its peripherals. This module loads
//! the kernel, connects the console and re-exports the runtime types.

use std::sync::{Arc, Mutex};

use vm_memory::GuestMemoryMmap;

use crate::config::VmConfig;
use crate::machine::arm::reset::armv7a_initial_cpu_state;
use crate::machine::{BoardDevices, BoardSetup, BootInfo, Machine};
use crate::vcpu::CpuState;
use rax_backend_emulator::arm::boards::s3c64xx::UART0_BASE;
#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
use rax_core::error::Error;
use rax_core::error::Result;
use rax_devices::bus::{IoBus, MmioBus};
use rax_devices::soc::s3c64xx::S3cUart;

pub mod boot;

pub use rax_backend_emulator::arm::boards::s3c64xx as runtime;
pub use runtime::{Armv6Vcpu, S3C_RAM_BASE, S3C_RAM_SIZE};

/// Create the devices of a board with a Samsung UART.
///
/// The memory bridge of the vCPU serves the UART registers. The VM only feeds
/// the UART host console input. Checkpoints of every such board, including the
/// S5L8900, record the S3C64xx console address in the unused 16550.
pub(super) fn setup_board_devices(
    setup: &BoardSetup<'_>,
    io_bus: &mut IoBus,
    mmio_bus: &mut MmioBus,
) -> Result<BoardDevices> {
    let recorded_base = Some(u64::from(UART0_BASE));
    let devices = BoardDevices::with_other_console(recorded_base, setup, io_bus, mmio_bus)?;
    Ok(BoardDevices {
        s3c_uart: Some(Arc::new(Mutex::new(S3cUart::new()))),
        ..devices
    })
}

pub struct S3c64xxMachine;

impl Default for S3c64xxMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl S3c64xxMachine {
    pub const fn new() -> Self {
        Self
    }
}

impl Machine for S3c64xxMachine {
    fn name(&self) -> &'static str {
        "armv7a"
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
        setup_board_devices(setup, io_bus, mmio_bus)
    }

    fn serial_mmio_base(&self) -> Option<u64> {
        Some(u64::from(UART0_BASE))
    }

    fn ram_base(&self) -> u64 {
        boot::RAM_BASE
    }

    fn load_kernel(&self, mem: &GuestMemoryMmap, config: &VmConfig) -> Result<BootInfo> {
        boot::load_linux(mem, config)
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
