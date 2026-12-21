//! Hexagon board selection and the compatibility path for the software CPU.
//!
//! New code should import Hexagon ISA types from [`crate::isa::hexagon`].

use rax_config::kinds::{ArchKind, HexagonBoardKind};
use rax_contracts::backend_context::BackendContexts;
use rax_core::{Error, Result};
use rax_devices::timer::comet_timer;

pub(crate) use crate::isa::hexagon::opcode;
pub use crate::isa::hexagon::*;

/// Derive the board from the saved CPU records and check an explicit request.
///
/// Old snapshots without a private record describe the flat CPU only. Never
/// reconstruct a virtual map, clock or interrupt controller from just the
/// architectural register projection.
pub(crate) fn resume_board(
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

pub(crate) fn validate_comet_topology(count: u8, ram_end: u64) -> Result<()> {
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
