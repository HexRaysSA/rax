//! Boot handoff for external ARM926 boards and the platform extension point.
use std::sync::Arc;

use vm_memory::{Address, Bytes, GuestAddress, GuestMemory, GuestMemoryMmap};

use super::boot::arm926_initial_cpu_state;
use crate::config::VmConfig;
use crate::devices::bus::{IoBus, MmioBus};
use crate::error::{Error, Result};
use crate::machine::{ArmBootInfo, BootInfo, Machine};
use crate::vm::vcpu::CpuState;

pub use rax_backend_emulator::arm::boards::arm926::platform::{
    Arm926Platform, DmaMemory, Lines, PlatformFactory,
};

/// Flat image after a board loader has completed its work. No ATAGs, DTB
/// or boot ROM are inserted. The entry address is passed in R0.
pub struct Handoff {
    pub name: &'static str,
    pub load: u32,
    pub entry: u32,
    pub image: Arc<[u8]>,
}

impl Machine for Handoff {
    fn name(&self) -> &'static str {
        self.name
    }

    fn setup_devices(&self, _: &mut IoBus, _: &mut MmioBus) -> Result<()> {
        Ok(())
    }

    fn load_kernel(&self, ram: &GuestMemoryMmap, _: &VmConfig) -> Result<BootInfo> {
        let start = u64::from(self.load);
        let entry = u64::from(self.entry);
        let end = start
            .checked_add(self.image.len() as u64)
            .ok_or_else(|| Error::KernelLoad("image extent overflow".into()))?;
        if entry & 3 != 0
            || entry < start
            || entry + 4 > end
            || end > ram.last_addr().raw_value() + 1
        {
            return Err(Error::KernelLoad(
                "invalid ARM926 image extent or entry".into(),
            ));
        }
        ram.write_slice(&self.image, GuestAddress(start))
            .map_err(|e| Error::KernelLoad(e.to_string()))?;
        Ok(BootInfo::Arm(ArmBootInfo {
            entry_point: entry,
            load_addr: start,
            image_size: end - start,
            dtb_addr: None,
            initial_sp: Some(0),
        }))
    }

    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    fn init_vm(&self, _: &crate::backend::kvm::KvmVm, _: &BootInfo) -> Result<()> {
        Err(Error::InvalidConfig(
            "ARM926 requires software execution".into(),
        ))
    }

    fn initial_cpu_state(&self, ram: &GuestMemoryMmap, boot: &BootInfo) -> Result<CpuState> {
        let mut state = arm926_initial_cpu_state(ram, boot, 0)?;
        if let CpuState::Aarch32(cpu) = &mut state {
            cpu.regs.r[0] = self.entry;
        }
        Ok(state)
    }
}
