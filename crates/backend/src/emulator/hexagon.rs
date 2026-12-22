//! Hexagon board selection, thread topology and CPU creation.

use std::sync::{Arc, OnceLock};

use rax_config::kinds::HexagonBoardKind;
use rax_contracts::VCpu;
use rax_contracts::backend_context::BackendContexts;
use rax_core::guest::{ArchKind, HexagonIsa};
use rax_core::{Error, Result};
use rax_devices_hexagon::comet_timer;
use rax_isa_hexagon::{HexagonCore, HexagonVcpu};
use rax_model_hexagon::hvm::cluster::HvmCluster;
use vm_memory::{Address, GuestMemory, GuestMemoryMmap};

use super::{EmulatorVm, MachineFamily};

#[derive(Default)]
pub(super) struct Shared {
    core: OnceLock<HexagonCore>,
    hvm_cluster: OnceLock<Arc<HvmCluster>>,
}

impl EmulatorVm {
    /// Virtual processors sharing one HVM, when more than one was configured.
    pub fn hvm_cluster(&self) -> Option<Arc<HvmCluster>> {
        self.hexagon.hvm_cluster.get().cloned()
    }

    pub(super) fn configure_hexagon_topology(&self, count: u8, ram_end: u64) -> Result<()> {
        if self.hexagon_monitor {
            self.require_no_cpus()?;
            return self
                .hexagon
                .core
                .set(HexagonCore::new(self.hexagon_isa, count)?)
                .map_err(|_| {
                    Error::InvalidConfig("Hexagon Monitor topology already configured".into())
                });
        }
        if self.machine == MachineFamily::Comet {
            validate_comet_topology(count, ram_end)?;
        }
        if count > 1 {
            let _ = self
                .hexagon
                .hvm_cluster
                .set(HvmCluster::new(usize::from(count)));
        }
        Ok(())
    }

    pub(super) fn create_hexagon_vcpu(
        &self,
        id: u32,
        mem: Arc<GuestMemoryMmap>,
        created: &[u32],
    ) -> Result<Box<dyn VCpu>> {
        if self.hexagon_monitor {
            if created.contains(&id) {
                return Err(Error::InvalidConfig("duplicate Hexagon thread id".into()));
            }
            if let Some(core) = self.hexagon.core.get() {
                return Ok(Box::new(core.vcpu(id, mem, self.hexagon_endian)?));
            }
            if id != 0 {
                return Err(Error::InvalidConfig(
                    "configure Hexagon threads before creating a secondary".into(),
                ));
            }
            let core = HexagonCore::new(self.hexagon_isa, 1)?;
            return Ok(Box::new(core.vcpu(id, mem, self.hexagon_endian)?));
        }

        let cluster = self.hexagon.hvm_cluster.get();
        let mut cpu = if self.machine == MachineFamily::Comet {
            if cluster.is_none() && (id != 0 || !created.is_empty()) {
                return Err(Error::InvalidConfig("Comet has only vCPU 0".into()));
            }
            validate_comet_topology(
                cluster.map_or(1, |cluster| cluster.vp_count() as u8),
                mem.last_addr().raw_value().saturating_add(1),
            )?;
            HexagonVcpu::new_hvm(id, mem, self.hexagon_isa, self.hexagon_endian)
        } else {
            HexagonVcpu::new(id, mem, self.hexagon_isa, self.hexagon_endian)
        };
        if let Some(cluster) = cluster {
            cpu.attach_hvm_cluster(cluster.clone());
        }
        Ok(Box::new(cpu))
    }
}

/// Derive the board from the saved CPU records and check an explicit request.
///
/// Old snapshots without a private record describe the flat CPU only. Never
/// reconstruct a virtual map, clock or interrupt controller from just the
/// architectural register projection.
pub fn resume_board(
    arch: ArchKind,
    requested: Option<HexagonBoardKind>,
    contexts: Option<&BackendContexts>,
) -> Result<Option<HexagonBoardKind>> {
    if arch != ArchKind::Hexagon {
        return Ok(requested);
    }

    let entries = contexts.map_or(&[][..], BackendContexts::entries);
    let mut saved = HexagonBoardKind::Baremetal;
    for raw in entries.iter().flatten() {
        if HexagonVcpu::checkpoint_is_hvm(raw)? {
            if entries.len() != 1 {
                return Err(Error::InvalidConfig(
                    "Comet checkpoint requires exactly one HVM CPU".into(),
                ));
            }
            saved = HexagonBoardKind::Comet;
        } else if HexagonVcpu::checkpoint_is_hardware(raw) {
            if !entries.iter().all(|raw| {
                raw.as_ref()
                    .is_some_and(HexagonVcpu::checkpoint_is_hardware)
            }) {
                return Err(Error::InvalidConfig(
                    "mixed Hexagon Monitor and non-Monitor contexts".into(),
                ));
            }
            saved = HexagonBoardKind::Monitor;
            break;
        }
    }

    if requested.is_some_and(|board| board != saved) {
        return Err(Error::InvalidConfig(format!(
            "Hexagon checkpoint board {saved:?} differs from requested board"
        )));
    }
    Ok(Some(saved))
}

/// Check the thread count against the hardware threads of one processor.
pub fn validate_monitor_topology(isa: HexagonIsa, count: u8) -> Result<()> {
    let limit = HexagonCore::maximum_threads(isa);
    if !(1..=limit).contains(&count) {
        return Err(Error::InvalidConfig(format!(
            "Hexagon Monitor requires 1 to {limit} threads"
        )));
    }
    Ok(())
}

/// Check the fixed Comet processor count and memory map.
pub fn validate_comet_topology(count: u8, ram_end: u64) -> Result<()> {
    if count != 1 {
        return Err(Error::InvalidConfig(
            "Comet requires exactly one vCPU".into(),
        ));
    }
    // Logical RAM starts at zero. The timer precedes both UART windows.
    if ram_end > u64::from(comet_timer::BASE) {
        return Err(Error::InvalidConfig(
            "Comet RAM overlaps the timer at 0xab000000".into(),
        ));
    }
    Ok(())
}
