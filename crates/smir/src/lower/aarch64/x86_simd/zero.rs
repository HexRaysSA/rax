//! Upper parts of vector registers that are zero.
//!
//! A VEX or EVEX instruction clears the bits of its destination above the
//! length of its vectors. In a sequence of such instructions these bits are
//! mostly zero already. The region emitter carries what is known about them from
//! one instruction to the next, and the lowering of an instruction neither loads
//! nor stores zeros that the extension state already holds.

/// Number of 128-bit parts above XMM0 to XMM31.
const PARTS: usize = 3;

/// The 128-bit parts of ZMM0 to ZMM31, without the lowest ones, that are zero.
/// The parts that are not a member can have any value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in super::super) struct ZeroParts([u32; PARTS]);

impl ZeroParts {
    /// Nothing is known to be zero.
    pub(in super::super) const NONE: Self = Self([0; PARTS]);

    /// Whether part `part` of a register is zero. Part 0 is its XMM register.
    pub(super) fn contains(self, register: u8, part: usize) -> bool {
        part != 0 && self.0[part - 1] >> register & 1 != 0
    }

    /// Record the value of a part above the XMM register.
    pub(super) fn set(&mut self, register: u8, part: usize, is_zero: bool) {
        let parts = &mut self.0[part - 1];
        *parts = *parts & !(1 << register) | u32::from(is_zero) << register;
    }

    /// Forget the registers in a bit mask.
    pub(super) fn forget(&mut self, registers: u32) {
        for parts in &mut self.0 {
            *parts &= !registers;
        }
    }

    /// The parts that are zero in both of two states.
    pub(in super::super) fn intersection(self, other: Self) -> Self {
        Self(std::array::from_fn(|part| self.0[part] & other.0[part]))
    }

    /// Whether these parts include all of `other`.
    pub(in super::super) fn includes(self, other: Self) -> bool {
        self.intersection(other) == other
    }
}
