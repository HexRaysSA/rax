//! Profile selection for cold boot and for historical flat/HVM CPU images.
use super::{ArchKind, HexagonBoardKind, VmConfig};
use crate::error::{Error, Result};
use crate::isa::hexagon::HexagonVcpu;
use crate::vm::snapshot::{BackendContexts, SnapshotBundle};

impl HexagonBoardKind {
    pub(crate) fn for_resume(
        arch: ArchKind,
        requested: Option<Self>,
        contexts: Option<&BackendContexts>,
    ) -> Result<Option<Self>> {
        if arch != ArchKind::Hexagon {
            return Ok(requested);
        }
        // Old snapshots without a private record describe the flat CPU only.
        // Never reconstruct a virtual map, clock or interrupt controller from
        // just the architectural register projection.
        let entries = contexts.map_or(&[][..], BackendContexts::entries);
        let mut saved = Self::Baremetal;
        for raw in entries.iter().flatten() {
            if HexagonVcpu::checkpoint_is_hvm(raw)? {
                if entries.len() != 1 {
                    return Err(Error::InvalidConfig(
                        "Comet checkpoint requires exactly one HVM CPU".into(),
                    ));
                }
                saved = Self::Comet;
            } else if HexagonVcpu::checkpoint_is_hardware(raw) {
                if !entries.iter().all(|raw| {
                    raw.as_ref()
                        .is_some_and(HexagonVcpu::checkpoint_is_hardware)
                }) {
                    return Err(Error::InvalidConfig(
                        "mixed Hexagon Monitor and non-Monitor contexts".into(),
                    ));
                }
                saved = Self::Monitor;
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

    pub(crate) fn validate_comet_topology(count: u8, ram_end: u64) -> Result<()> {
        if count != 1 {
            return Err(Error::InvalidConfig(
                "Comet requires exactly one vCPU".into(),
            ));
        }
        // Logical RAM starts at zero. The timer precedes both UART windows.
        if ram_end > u64::from(crate::devices::comet_timer::BASE) {
            return Err(Error::InvalidConfig(
                "Comet RAM overlaps the timer at 0xab000000".into(),
            ));
        }
        Ok(())
    }
}

impl VmConfig {
    pub(crate) fn resume_hexagon_board(
        &self,
        bundle: &SnapshotBundle,
    ) -> Result<Option<HexagonBoardKind>> {
        let board =
            HexagonBoardKind::for_resume(self.arch, self.hexagon_board, bundle.backend_contexts())?;
        self.validate_hexagon_board(board)?;
        Ok(board)
    }

    pub(super) fn validate_hexagon_board(&self, board: Option<HexagonBoardKind>) -> Result<()> {
        if board.is_some() && self.arch != ArchKind::Hexagon {
            return Err(Error::InvalidConfig(
                "hexagon-board requires a Hexagon guest".into(),
            ));
        }
        if board == Some(HexagonBoardKind::Monitor) {
            let limit = crate::isa::hexagon::HexagonCore::maximum_threads(self.hexagon_isa);
            if !(1..=limit).contains(&self.vcpus) {
                return Err(Error::InvalidConfig(format!(
                    "Hexagon Monitor requires 1 to {limit} threads"
                )));
            }
        }
        if board == Some(HexagonBoardKind::Comet) {
            HexagonBoardKind::validate_comet_topology(self.vcpus, self.memory.bytes())?;
            if self.initrd.is_some() {
                return Err(Error::InvalidConfig(
                    "Comet needs an embedded initramfs. Rebuild the guest with CONFIG_INITRAMFS_SOURCE".into(),
                ));
            }
            if [self.hexagon_entry, self.hexagon_load_addr]
                .into_iter()
                .flatten()
                .any(|a| a.raw() & 3 != 0)
            {
                return Err(Error::InvalidConfig(
                    "Comet load and entry addresses must be word aligned".into(),
                ));
            }
        }
        Ok(())
    }
}
