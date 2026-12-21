//! Arm CPU creation, board selection and state shared between CPUs.

use std::sync::{Arc, OnceLock};

use rax_backend_emulator::arm::aarch64::{Aarch64Vcpu, cluster::ArmCluster};
use rax_backend_emulator::arm::boards::arm926::Arm926BoardVcpu;
use rax_backend_emulator::arm::boards::s3c64xx::Armv6Vcpu;
use rax_backend_emulator::arm::boards::s5l8900::S5L8900Vcpu;
use rax_backend_emulator::arm::cortex_m::CortexMVcpu;
use rax_config::kinds::Arm32BoardKind;
use rax_contracts::VCpu;
use rax_core::guest::ArchKind;
use rax_core::{Error, Result};
use rax_isa_arm::aarch32::events::EventGroup;
use vm_memory::GuestMemoryMmap;

use super::{EmulatorVm, MachineFamily};

#[derive(Default)]
pub(super) struct Shared {
    pub cluster: OnceLock<Arc<ArmCluster>>,
    events: OnceLock<Arc<EventGroup>>,
    coordinated_armv6_jit: OnceLock<()>,
}

impl EmulatorVm {
    /// Allow native Armv6 regions while the VM coordinates its CPUs.
    ///
    /// CPUs read this once, so call it before creating them.
    pub fn enable_coordinated_armv6_jit(&self) {
        if cfg!(all(
            feature = "smir-jit",
            target_arch = "x86_64",
            target_os = "linux"
        )) && self.arch == ArchKind::Armv7a
            && self.machine == MachineFamily::Generic
            && std::env::var_os("RAX_NO_JIT").is_none()
        {
            let _ = self.arm.coordinated_armv6_jit.set(());
        }
    }

    pub fn supports_coordinated_armv6_jit(&self) -> bool {
        self.arm.coordinated_armv6_jit.get().is_some()
    }

    /// AArch64 power and interrupt state, once the topology is configured.
    pub fn arm_cluster(&self) -> Option<Arc<ArmCluster>> {
        self.arm.cluster.get().cloned()
    }

    pub(super) fn configure_arm_cluster(&self, count: u8, ram_end: u64) -> Result<()> {
        self.require_new_cluster()?;
        self.arm
            .cluster
            .set(Arc::new(ArmCluster::new(count, ram_end)?))
            .map_err(|_| Error::InvalidConfig("CPU topology was configured concurrently".into()))
    }

    pub(super) fn create_arm_vcpu(
        &self,
        id: u32,
        mem: Arc<GuestMemoryMmap>,
    ) -> Result<Box<dyn VCpu>> {
        match self.arch {
            ArchKind::Aarch64 => match self.arm.cluster.get() {
                Some(cluster) => Ok(Box::new(Aarch64Vcpu::new_in_cluster(
                    id,
                    mem,
                    cluster.clone(),
                )?)),
                None => Ok(Box::new(Aarch64Vcpu::new(id, mem))),
            },
            ArchKind::CortexM => Ok(Box::new(CortexMVcpu::new(id, mem))),
            ArchKind::Armv5tej => {
                let board = match self.machine {
                    MachineFamily::IntegratorCp => Arm32BoardKind::IntegratorCp,
                    _ => Arm32BoardKind::VersatilePb,
                };
                let mut cpu = Arm926BoardVcpu::new(id, board, mem, true);
                cpu.configure_isa(self.aarch32_isa);
                Ok(Box::new(cpu))
            }
            ArchKind::Armv7a => {
                let events = self.arm.events.get_or_init(Default::default);
                if self.machine == MachineFamily::S5l8900 {
                    let mut cpu = if self.checkpoint_targets {
                        S5L8900Vcpu::new_checkpoint_target(id, mem)?
                    } else {
                        S5L8900Vcpu::new(id, mem)
                    };
                    cpu.configure_fp_profile(self.aarch32_isa);
                    cpu.join_event_group(events);
                    Ok(Box::new(cpu))
                } else {
                    let mut cpu = Armv6Vcpu::new(id, mem);
                    cpu.configure_fp_profile(self.aarch32_isa);
                    cpu.join_event_group(events);
                    cpu.set_coordinated_jit(self.supports_coordinated_armv6_jit());
                    Ok(Box::new(cpu))
                }
            }
            _ => Err(Error::Emulator(format!(
                "Unsupported architecture: {:?}",
                self.arch
            ))),
        }
    }
}
