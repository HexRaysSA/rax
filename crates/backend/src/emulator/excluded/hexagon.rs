//! Board checks for builds without the Hexagon CPU.

use rax_config::kinds::HexagonBoardKind;
use rax_contracts::backend_context::BackendContexts;
use rax_core::Result;
use rax_core::guest::{ArchKind, HexagonIsa};

use crate::emulator::excluded_guest;

/// Another guest keeps its request. Hexagon records cannot be read here.
pub fn resume_board(
    arch: ArchKind,
    requested: Option<HexagonBoardKind>,
    _contexts: Option<&BackendContexts>,
) -> Result<Option<HexagonBoardKind>> {
    if arch == ArchKind::Hexagon {
        return Err(excluded_guest(arch));
    }
    Ok(requested)
}

pub fn validate_comet_topology(_count: u8, _ram_end: u64) -> Result<()> {
    Err(excluded_guest(ArchKind::Hexagon))
}

pub fn validate_monitor_topology(_isa: HexagonIsa, _count: u8) -> Result<()> {
    Err(excluded_guest(ArchKind::Hexagon))
}
