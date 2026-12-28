//! Architectural observability at Hexagon packet boundaries.

use crate::ir::types::{ArchReg, HexagonReg, VReg};

pub(super) fn boundary_sources() -> impl Iterator<Item = VReg> {
    // Implicit reads anchor writes across a later packet fault.
    (0..32)
        .map(HexagonReg::R)
        .chain((0..4).map(HexagonReg::P))
        .chain((0..32).map(HexagonReg::V))
        .chain((0..4).map(HexagonReg::Q))
        .chain([
            HexagonReg::Pc,
            HexagonReg::Gp,
            HexagonReg::Ugp,
            HexagonReg::C5,
            HexagonReg::FrameLimit,
            HexagonReg::FrameKey,
            HexagonReg::PktCountLo,
            HexagonReg::PktCountHi,
            HexagonReg::UpCycleLo,
            HexagonReg::UpCycleHi,
            HexagonReg::UTimerLo,
            HexagonReg::UTimerHi,
            HexagonReg::Sp,
            HexagonReg::Fp,
            HexagonReg::Lr,
            HexagonReg::Usr,
            HexagonReg::Lc0,
            HexagonReg::Lc1,
            HexagonReg::Sa0,
            HexagonReg::Sa1,
            HexagonReg::M(0),
            HexagonReg::M(1),
            HexagonReg::Cs(0),
            HexagonReg::Cs(1),
        ])
        .map(|reg| VReg::Arch(ArchReg::Hexagon(reg)))
}
