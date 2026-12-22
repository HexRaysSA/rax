//! Machine returned for a guest that this build leaves out.
//!
//! The machine factories cannot fail, so the missing guest is reported by the
//! first operation, before any device or guest memory changes.

use vm_memory::GuestMemoryMmap;

use super::{BootInfo, Machine};
use crate::backend::emulator::excluded_guest;
#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
use crate::backend::kvm::KvmVm;
use crate::config::{ArchKind, VmConfig};
use crate::devices::bus::{IoBus, MmioBus};
use crate::error::Result;
use crate::vcpu::CpuState;

pub(super) struct UnavailableMachine {
    pub(super) arch: ArchKind,
}

impl Machine for UnavailableMachine {
    fn name(&self) -> &'static str {
        "unavailable"
    }

    fn setup_devices(&self, _: &mut IoBus, _: &mut MmioBus) -> Result<()> {
        Err(excluded_guest(self.arch))
    }

    fn load_kernel(&self, _: &GuestMemoryMmap, _: &VmConfig) -> Result<BootInfo> {
        Err(excluded_guest(self.arch))
    }

    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    fn init_vm(&self, _: &KvmVm, _: &BootInfo) -> Result<()> {
        Err(excluded_guest(self.arch))
    }

    fn initial_cpu_state(&self, _: &GuestMemoryMmap, _: &BootInfo) -> Result<CpuState> {
        Err(excluded_guest(self.arch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::emulator::includes_guest;
    use crate::machine::from_arch_kind;

    /// The factory returns a real board exactly for the guests in this build.
    #[test]
    fn missing_guests_fail_on_first_use() {
        for arch in [
            ArchKind::X86_64,
            ArchKind::Hexagon,
            ArchKind::Aarch64,
            ArchKind::Armv5tej,
            ArchKind::Armv7a,
            ArchKind::Armv8a32,
            ArchKind::CortexM,
            ArchKind::CortexR,
            ArchKind::Riscv64,
        ] {
            let machine = from_arch_kind(arch);
            assert_eq!(machine.name() != "unavailable", includes_guest(arch));

            let machine = UnavailableMachine { arch };
            let error = machine
                .setup_devices(&mut IoBus::new(), &mut MmioBus::new())
                .unwrap_err();
            assert!(error.to_string().contains("not included"), "{error}");
        }
    }
}
