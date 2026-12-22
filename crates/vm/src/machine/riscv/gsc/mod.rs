//! Google Security Chip firmware machine.
//!
//! The software backend owns the vCPU and its peripherals. This module maps
//! the signed flash image and re-exports the runtime types.

use vm_memory::{Address, GuestMemory, GuestMemoryMmap};

use crate::config::VmConfig;
use crate::machine::{BootInfo, Machine};
use crate::vcpu::{CpuState, RiscVRegisters};
use rax_backend_emulator::riscv::platform::UART_BASE;
use rax_core::error::{Error, Result};
use rax_devices::bus::{IoBus, MmioBus};

pub mod image;

pub use rax_backend_emulator::riscv::boards::gsc as runtime;
pub use runtime::GscVcpu;

pub struct GscMachine;

impl Default for GscMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl GscMachine {
    pub const fn new() -> Self {
        Self
    }
}

impl Machine for GscMachine {
    fn name(&self) -> &'static str {
        "gsc"
    }

    fn setup_devices(&self, _io_bus: &mut IoBus, _mmio_bus: &mut MmioBus) -> Result<()> {
        Ok(())
    }

    /// The 16550 of the RISC-V virt board. The vCPU serves the chip's own
    /// UARTs, but debuggers and checkpoints use this window as well.
    fn serial_mmio_base(&self) -> Option<u64> {
        Some(UART_BASE)
    }

    fn load_kernel(&self, mem: &GuestMemoryMmap, config: &VmConfig) -> Result<BootInfo> {
        let flash = std::fs::read(&config.kernel)?;
        if flash.len() < 4 {
            return Err(Error::KernelLoad("image is too small".to_string()));
        }
        Ok(BootInfo::RiscV(image::load(mem, &flash)?))
    }

    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    fn init_vm(&self, _vm: &rax_backend::kvm::KvmVm, _boot: &BootInfo) -> Result<()> {
        Ok(())
    }

    fn initial_cpu_state(&self, mem: &GuestMemoryMmap, boot: &BootInfo) -> Result<CpuState> {
        let boot = boot
            .as_riscv()
            .ok_or_else(|| Error::InvalidConfig("expected riscv boot info".to_string()))?;

        let mut regs = RiscVRegisters::default();
        regs.pc = boot.entry_point;
        regs.tohost_addr = boot.tohost_addr;
        // Stack pointer (x2) at the top of guest RAM, 16-byte aligned.
        let mem_end = mem.last_addr().raw_value().saturating_add(1);
        regs.x[2] = mem_end.saturating_sub(16) & !0xf;
        Ok(CpuState::riscv(regs))
    }
}
