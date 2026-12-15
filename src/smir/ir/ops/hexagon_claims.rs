//! Packet-entry HVX destination claims. A slot can only name a scalar
//! predicate here, never a forwarded value or an arbitrary IR temporary.
use crate::smir::ir::types::{ArchReg, HexagonReg, VReg};

#[derive(Clone, Copy, Debug)]
pub struct HexagonVectorClaim {
    /// Bit N denotes VN, independently of scalar register claims.
    pub mask: u32,
    /// Optional packet-entry P index and required value of bit zero.
    pub guard: Option<(u8, bool)>,
}

impl HexagonVectorClaim {
    pub(crate) fn valid(self) -> bool {
        self.mask != 0 && self.guard.is_none_or(|(index, _)| index < 4)
    }

    pub(crate) fn condition(self) -> Option<VReg> {
        self.guard
            .map(|(index, _)| VReg::Arch(ArchReg::Hexagon(HexagonReg::P(index))))
    }

    pub(crate) fn sense(self) -> bool {
        self.guard.is_none_or(|(_, sense)| sense)
    }
}
