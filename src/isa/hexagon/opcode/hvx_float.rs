//! Operations on binary16 and binary32 elements introduced with V68 HVX.
//! The FP and QFloat unit encodings of extrema differ in scheduling.
use super::Opcode;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Combine {
    Set,
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Action {
    Copy,
    Absolute,
    Negate,
    Minimum,
    Maximum,
    Greater(Combine),
}

#[derive(Clone, Copy)]
pub(crate) struct FloatLane {
    pub bits: u32,
    pub infinity: u32,
    pub action: Action,
}

impl FloatLane {
    pub fn from_opcode(op: Opcode) -> Option<Self> {
        use Action::*;
        use Combine::*;
        use Opcode::*;
        let (bits, action) = match op {
            V6_vassign_fp => (32, Copy),
            V6_vabs_hf => (16, Absolute),
            V6_vabs_sf => (32, Absolute),
            V6_vfneg_hf => (16, Negate),
            V6_vfneg_sf => (32, Negate),
            V6_vfmin_hf | V6_vmin_hf => (16, Minimum),
            V6_vfmin_sf | V6_vmin_sf => (32, Minimum),
            V6_vfmax_hf | V6_vmax_hf => (16, Maximum),
            V6_vfmax_sf | V6_vmax_sf => (32, Maximum),
            V6_vgthf => (16, Greater(Set)),
            V6_vgthf_and => (16, Greater(And)),
            V6_vgthf_or => (16, Greater(Or)),
            V6_vgthf_xor => (16, Greater(Xor)),
            V6_vgtsf => (32, Greater(Set)),
            V6_vgtsf_and => (32, Greater(And)),
            V6_vgtsf_or => (32, Greater(Or)),
            V6_vgtsf_xor => (32, Greater(Xor)),
            _ => return None,
        };
        let infinity = if bits == 16 { 0x7c00 } else { 0x7f80_0000 };
        Some(Self {
            bits,
            infinity,
            action,
        })
    }

    /// Qualcomm linux-user cmpgt_hf_wrap maps an exponent of zero to
    /// signed zero. Its binary32 comparator preserves subnormal values.
    /// This threshold applies only to ordered greater-than, never extrema.
    pub fn first_nonzero_for_compare(self) -> u32 {
        if self.bits == 16 { 0x0400 } else { 1 }
    }

    pub fn sign(self) -> u32 {
        1 << (self.bits - 1)
    }
}
