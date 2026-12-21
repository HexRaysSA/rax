//! Hexagon board selection for cold boot and checkpoint resume.
use super::{ArchKind, HexagonBoardKind, VmConfig};
use crate::backend::emulator::hexagon::{resume_board, validate_comet_topology};
use crate::error::{Error, Result};
use crate::vm::snapshot::SnapshotBundle;

impl VmConfig {
    pub(crate) fn resume_hexagon_board(
        &self,
        bundle: &SnapshotBundle,
    ) -> Result<Option<HexagonBoardKind>> {
        let board = resume_board(self.arch, self.hexagon_board, bundle.backend_contexts())?;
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
            validate_comet_topology(self.vcpus, self.memory.bytes())?;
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
