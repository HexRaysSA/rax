//! What the bytes of an instruction say about its operands.
//!
//! Hints only narrow the search for rules. A wrong or missing hint makes a
//! recording larger, never wrong, because every rule is checked against the
//! observed values.

use super::{aarch64, x86_64};
use crate::arch::Isa;
use crate::form::Site;
use crate::rule::{Extend, Shift, Width};

/// Stands for an operand that the instruction does not have.
pub const ABSENT: u16 = u16::MAX - 1;

/// Operand candidates. The position in each list is the role of the operand,
/// so a rule found for one instruction can be moved to another one with the
/// same opcode.
#[derive(Clone, Debug, Default)]
pub struct Hints {
    /// Identifies instructions that compute alike.
    pub opcode: u64,
    /// Scalar cells.
    pub cells: Vec<u16>,
    /// Vector cells.
    pub vectors: Vec<u16>,
    pub constants: Vec<u64>,
    /// Extension and shift of a second operand.
    pub modifiers: Vec<(Extend, Shift)>,
    pub conditions: Vec<u8>,
    /// Constants of the operations that move fields.
    pub fields: Vec<u64>,
    /// Constant of a conditional comparison.
    pub comparison: Option<u64>,
    /// Widths of scalar results, the most likely one first.
    pub widths: Vec<Width>,
    /// Width of addresses.
    pub address: Width,
    /// Positions of the two halves of a dividend in `cells`.
    pub dividend: Option<(u8, u8)>,
}

impl Hints {
    pub fn of(isa: Isa, site: &Site) -> Self {
        match isa {
            Isa::X86_64 => x86_64::hints(site),
            Isa::Aarch64 => aarch64::hints(site),
            _ => Self::unknown(site),
        }
    }

    /// Offers the first cells of an architecture without a decoder here.
    fn unknown(site: &Site) -> Self {
        let next = site.address.wrapping_add(site.bytes.len() as u64);
        Self {
            opcode: site.address,
            cells: (0..32).collect(),
            constants: vec![0, 1, next],
            modifiers: vec![(Extend::None, Shift::default())],
            widths: vec![Width::W64, Width::W32, Width::W32Signed],
            ..Self::default()
        }
    }
}
