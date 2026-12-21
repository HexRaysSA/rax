//! RISC-V hart creation and the platform shared between harts.

use std::sync::{Arc, OnceLock};

use rax_backend_emulator::riscv::boards::gsc::GscVcpu;
use rax_backend_emulator::riscv::{RiscVVcpu, platform::Platform};
use rax_contracts::VCpu;
use rax_core::timing::TimingContext;
use rax_core::{Error, Result};
use rax_model_riscv::RiscVConfig;
use vm_memory::GuestMemoryMmap;

use super::{EmulatorVm, MachineFamily};

#[derive(Default)]
pub(super) struct Shared {
    pub platform: OnceLock<Arc<Platform>>,
}

impl EmulatorVm {
    /// CLINT, PLIC and firmware state, once the topology is configured.
    pub fn riscv_platform(&self) -> Option<Arc<Platform>> {
        self.riscv.platform.get().cloned()
    }

    pub(super) fn configure_riscv_platform(&self, count: u8, ram_end: u64) -> Result<()> {
        self.require_new_cluster()?;
        let clock = TimingContext::current().unwrap_or_else(|| Arc::new(TimingContext::new()));
        let architectural_traps = std::env::var("RAX_MACHINE").as_deref() == Ok("riscv-virt");
        self.riscv
            .platform
            .set(Arc::new(Platform::new(
                count,
                ram_end,
                clock,
                architectural_traps,
            )?))
            .map_err(|_| Error::InvalidConfig("CPU topology was configured concurrently".into()))
    }

    pub(super) fn create_riscv_vcpu(
        &self,
        id: u32,
        mem: Arc<GuestMemoryMmap>,
    ) -> Result<Box<dyn VCpu>> {
        if self.machine == MachineFamily::Gsc {
            if self.checkpoint_targets {
                return Ok(Box::new(GscVcpu::new_checkpoint_target(id, mem)?));
            }
            return Ok(Box::new(GscVcpu::new(id, mem)));
        }
        let Some(platform) = self.riscv.platform.get() else {
            return Ok(Box::new(RiscVVcpu::new_with_config(
                id,
                mem,
                self.riscv_config.unwrap_or_else(RiscVConfig::rv64gc),
            )));
        };
        let config = self.riscv_config.unwrap_or_else(|| {
            let mut config = RiscVConfig::rv64gc();
            if platform.architectural_traps() {
                // Firmware uses misa.H to discover the hypervisor
                // register file and two-stage address translation.
                config.isa.h = false;
            }
            config
        });
        Ok(Box::new(RiscVVcpu::new_in_platform(
            id,
            mem,
            config,
            platform.clone(),
        )?))
    }
}
