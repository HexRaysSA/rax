//! One 32-bit half of a slot-3 supervisor register transfer. S has a
//! seven-bit index. Even an unused read must perform the privilege check.
//! A swap stages the old GPR before reading the old supervisor register.
use crate::smir::ir::types::VReg;

#[derive(Clone, Copy, Debug)]
pub enum HexagonSupervisorOp {
    Read { index: u8, dst: VReg },
    Write { index: u8, src: VReg },
}

impl HexagonSupervisorOp {
    pub(crate) fn index(self) -> u8 {
        match self {
            Self::Read { index, .. } | Self::Write { index, .. } => index,
        }
    }

    pub(crate) fn source(self) -> Option<VReg> {
        match self {
            Self::Read { .. } => None,
            Self::Write { src, .. } => Some(src),
        }
    }

    pub(crate) fn destination(self) -> Option<VReg> {
        match self {
            Self::Read { dst, .. } => Some(dst),
            Self::Write { .. } => None,
        }
    }
}

impl crate::isa::hexagon::decode::SystemOperation<VReg> {
    /// Solo SYSTEM operands are encoded GPRs. Reject synthetic operands
    /// before entering a packet or touching the physical address space.
    pub(crate) fn valid(self) -> bool {
        use crate::smir::ir::types::{ArchReg, HexagonReg};
        self.sources()
            .chain(self.destination())
            .all(|reg| matches!(reg, VReg::Arch(ArchReg::Hexagon(HexagonReg::R(0..=31)))))
    }
}
