//! VMEM and VMEMU transfer a complete 128-byte vector. The scalar guard
//! gates every memory effect, while the optional Q guard gates each byte.
use crate::smir::ir::types::VReg;

#[derive(Clone, Copy, Debug)]
pub struct HvxMemoryOp {
    pub base: VReg,
    /// Signed byte displacement, added modulo 2^32 before alignment.
    pub offset: i32,
    pub aligned: bool,
    /// Packet-entry scalar predicate and required value of bit zero.
    pub pred: Option<(VReg, bool)>,
    pub access: HvxAccess,
}

#[derive(Clone, Copy, Debug)]
pub enum HvxAccess {
    Load {
        dst: VReg,
        /// On cancellation an ordinary source still sees its entry value.
        merge: VReg,
        /// A histogram with no enabled input cannot execute.
        histogram: bool,
    },
    Store {
        src: VReg,
        /// Each bit enables one byte. False sense complements all 128 bits.
        mask: Option<(VReg, bool)>,
    },
}

impl HvxMemoryOp {
    pub fn is_load(&self) -> bool {
        matches!(self.access, HvxAccess::Load { .. })
    }

    pub fn dests(&self) -> Vec<VReg> {
        match self.access {
            HvxAccess::Load { dst, .. } => vec![dst],
            HvxAccess::Store { .. } => Vec::new(),
        }
    }

    pub fn sources(&self) -> Vec<VReg> {
        let mut registers = vec![self.base];
        if let Some((pred, _)) = self.pred {
            registers.push(pred);
        }
        match self.access {
            HvxAccess::Load { merge, .. } => {
                if self.pred.is_some() {
                    registers.push(merge);
                }
            }
            HvxAccess::Store { src, mask } => {
                registers.push(src);
                if let Some((mask, _)) = mask {
                    registers.push(mask);
                }
            }
        }
        registers
    }
}
