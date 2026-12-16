//! One 32-bit half of a slot-3 supervisor register transfer. S has a
//! seven-bit index. Even an unused read must perform the privilege check.
//! A swap stages the old GPR before reading the old supervisor register.
use crate::smir::ir::types::VReg;

#[derive(Clone, Copy, Debug)]
pub enum HexagonSupervisorOp {
    /// RTE reads the packet-entry ELR and releases exception state at commit.
    Return {
        dst: VReg,
    },
    Read {
        index: u8,
        dst: VReg,
    },
    Write {
        index: u8,
        src: VReg,
    },
    /// SWI/CSWI target IPEND. SIAD/CIAD target IAD. Ordinary S writes cannot alter either.
    WriteInterrupt {
        auto_disable: bool,
        src: VReg,
    },
}

impl HexagonSupervisorOp {
    pub(crate) fn index(self) -> u8 {
        match self {
            Self::Return { .. } => 3,
            Self::Read { index, .. } | Self::Write { index, .. } => index,
            Self::WriteInterrupt { auto_disable, .. } => {
                if auto_disable {
                    102
                } else {
                    101
                }
            }
        }
    }

    pub(crate) fn source(self) -> Option<VReg> {
        match self {
            Self::Read { .. } | Self::Return { .. } => None,
            Self::Write { src, .. } | Self::WriteInterrupt { src, .. } => Some(src),
        }
    }

    pub(crate) fn destination(self) -> Option<VReg> {
        match self {
            Self::Read { dst, .. } | Self::Return { dst } => Some(dst),
            Self::Write { .. } | Self::WriteInterrupt { .. } => None,
        }
    }
}

impl crate::isa::hexagon::decode::SystemOperation<VReg> {
    /// Solo SYSTEM operands are encoded GPRs. Reject synthetic operands
    /// before entering a packet or touching the physical address space.
    pub(crate) fn valid(self) -> bool {
        use crate::isa::hexagon::decode::{SystemOperation, TlbCommand};
        use crate::smir::ir::types::{ArchReg, HexagonReg};
        if let SystemOperation::Thread { command, mask } = self
            && command.uses_mask() != mask.is_some()
        {
            return false;
        }
        if let SystemOperation::InstructionCache(op) = self
            && (op.command.has_input() != op.value.is_some()
                || op.command.reads_array() != op.dst.is_some())
        {
            return false;
        }
        if let SystemOperation::Tlb(op) = self {
            fn pair([lo, hi]: [VReg; 2]) -> bool {
                matches!((lo,hi),
                    (VReg::Arch(ArchReg::Hexagon(HexagonReg::R(n))), VReg::Arch(ArchReg::Hexagon(HexagonReg::R(m))))
                    if n < 32 && n&1==0 && m==n+1)
            }
            if op.command.has_pair() != op.entry.is_some()
                || op.command.has_argument() != op.argument.is_some()
                || op.command.has_result() != op.result.is_some()
                || (op.command == TlbCommand::Read) != op.upper.is_some()
                || op.entry.is_some_and(|regs| !pair(regs))
                || op
                    .result
                    .zip(op.upper)
                    .is_some_and(|(lo, hi)| !pair([lo, hi]))
            {
                return false;
            }
        }
        self.sources()
            .chain(self.destinations())
            .all(|reg| matches!(reg, VReg::Arch(ArchReg::Hexagon(HexagonReg::R(0..=31)))))
    }
}
