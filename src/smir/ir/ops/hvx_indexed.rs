//! Hexagon V65+ indexed vector transfers. The operand shape determines
//! both the size of one memory element and the width/order of the offsets.
use crate::smir::ir::types::VReg;

#[derive(Clone, Copy, Debug)]
pub enum HvxOffsets {
    Halfwords(VReg),
    Words(VReg),
    /// Interleaved 32-bit offsets for 64 halfword elements.
    WideHalfwords {
        even: VReg,
        odd: VReg,
    },
}

#[derive(Clone, Copy, Debug)]
pub enum HvxIndexedAccess {
    /// Both destinations are private temporaries. Bit i of valid enables
    /// byte i at the paired VMEM store, preserving the other bytes.
    Gather {
        dst: VReg,
        valid: VReg,
    },
    Scatter {
        data: VReg,
        accumulate: bool,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct HvxIndexedOp {
    pub base: VReg,
    pub modifier: VReg,
    pub offsets: HvxOffsets,
    pub mask: Option<VReg>,
    pub access: HvxIndexedAccess,
}

impl HvxIndexedOp {
    pub fn sources(&self) -> Vec<VReg> {
        let mut regs = vec![self.base, self.modifier];
        match self.offsets {
            HvxOffsets::Halfwords(reg) | HvxOffsets::Words(reg) => regs.push(reg),
            HvxOffsets::WideHalfwords { even, odd } => regs.extend([even, odd]),
        }
        regs.extend(self.mask);
        if let HvxIndexedAccess::Scatter { data, .. } = self.access {
            regs.push(data);
        }
        regs
    }

    pub fn dests(&self) -> Vec<VReg> {
        match self.access {
            HvxIndexedAccess::Gather { dst, valid } => vec![dst, valid],
            HvxIndexedAccess::Scatter { .. } => Vec::new(),
        }
    }

    pub fn reads_memory(&self) -> bool {
        !matches!(
            self.access,
            HvxIndexedAccess::Scatter {
                accumulate: false,
                ..
            }
        )
    }

    pub fn writes_memory(&self) -> bool {
        matches!(self.access, HvxIndexedAccess::Scatter { .. })
    }
}
