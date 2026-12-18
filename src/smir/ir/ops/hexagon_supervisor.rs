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
    /// A fixed hardware-thread projection of IMASK (S10) or the
    /// STID.PRIO field (S2). Absent threads read zero and ignore writes.
    ReadThread {
        index: u8,
        thread: u8,
        dst: VReg,
    },
    WriteThread {
        index: u8,
        thread: u8,
        src: VReg,
    },
    /// SWI/CSWI target IPEND. SIAD/CIAD target IAD. Ordinary S writes cannot alter either.
    WriteInterrupt {
        auto_disable: bool,
        src: VReg,
    },
}

impl HexagonSupervisorOp {
    pub(crate) fn valid(self) -> bool {
        match self {
            Self::ReadThread { index, thread, .. } | Self::WriteThread { index, thread, .. } => {
                matches!(index, 2 | 10)
                    && usize::from(thread) < rax_model_hexagon::hardware::MAX_THREADS
            }
            _ => self.index() < 128,
        }
    }

    pub(crate) fn index(self) -> u8 {
        match self {
            Self::Return { .. } => 3,
            Self::Read { index, .. }
            | Self::Write { index, .. }
            | Self::ReadThread { index, .. }
            | Self::WriteThread { index, .. } => index,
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
            Self::Read { .. } | Self::ReadThread { .. } | Self::Return { .. } => None,
            Self::Write { src, .. }
            | Self::WriteThread { src, .. }
            | Self::WriteInterrupt { src, .. } => Some(src),
        }
    }

    pub(crate) fn destination(self) -> Option<VReg> {
        match self {
            Self::Read { dst, .. } | Self::ReadThread { dst, .. } | Self::Return { dst } => {
                Some(dst)
            }
            Self::Write { .. } | Self::WriteThread { .. } | Self::WriteInterrupt { .. } => None,
        }
    }
}
