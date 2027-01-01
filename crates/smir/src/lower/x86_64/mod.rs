//! x86-64 instruction encoding shared by native and cross-guest lowerers.

mod arithmetic;
mod control;
mod encoding;
mod extensions;
pub mod helper_abi;
mod moves;
pub mod older_hosts;
mod page_crossings;
mod shifts;
mod vector;

use crate::ir::types::Condition;
use crate::lower::CodeBuffer;

pub use extensions::X86SegPrefix;

/// Emits instructions directly into the caller's code buffer.
pub struct X86Emitter<'a> {
    /// Borrowed output for instructions and branch fixups.
    pub code: &'a mut CodeBuffer,
}

/// x86_64 condition codes for Jcc/SETcc/CMOVcc
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum X86Cond {
    O = 0x0,  // Overflow
    No = 0x1, // Not overflow
    B = 0x2,  // Below (unsigned <), aka C/NAE
    Ae = 0x3, // Above or equal (unsigned >=), aka NC/NB
    E = 0x4,  // Equal, aka Z
    Ne = 0x5, // Not equal, aka NZ
    Be = 0x6, // Below or equal (unsigned <=), aka NA
    A = 0x7,  // Above (unsigned >), aka NBE
    S = 0x8,  // Sign (negative)
    Ns = 0x9, // Not sign (positive or zero)
    P = 0xA,  // Parity even
    Np = 0xB, // Parity odd
    L = 0xC,  // Less (signed <), aka NGE
    Ge = 0xD, // Greater or equal (signed >=), aka NL
    Le = 0xE, // Less or equal (signed <=), aka NG
    G = 0xF,  // Greater (signed >), aka NLE
}

impl X86Cond {
    /// Convert from SMIR Condition
    pub fn from_condition(cond: Condition) -> Self {
        match cond {
            Condition::Eq => X86Cond::E,
            Condition::Ne => X86Cond::Ne,
            Condition::Ult => X86Cond::B,
            Condition::Ule => X86Cond::Be,
            Condition::Ugt => X86Cond::A,
            Condition::Uge => X86Cond::Ae,
            Condition::Slt => X86Cond::L,
            Condition::Sle => X86Cond::Le,
            Condition::Sgt => X86Cond::G,
            Condition::Sge => X86Cond::Ge,
            Condition::Negative => X86Cond::S,
            Condition::Positive => X86Cond::Ns,
            Condition::Overflow => X86Cond::O,
            Condition::NoOverflow => X86Cond::No,
            Condition::Parity => X86Cond::P,
            Condition::NoParity => X86Cond::Np,
            Condition::Always => X86Cond::E, // Shouldn't be used for conditional ops
        }
    }

    /// Invert the condition
    pub fn invert(self) -> Self {
        match self {
            X86Cond::O => X86Cond::No,
            X86Cond::No => X86Cond::O,
            X86Cond::B => X86Cond::Ae,
            X86Cond::Ae => X86Cond::B,
            X86Cond::E => X86Cond::Ne,
            X86Cond::Ne => X86Cond::E,
            X86Cond::Be => X86Cond::A,
            X86Cond::A => X86Cond::Be,
            X86Cond::S => X86Cond::Ns,
            X86Cond::Ns => X86Cond::S,
            X86Cond::P => X86Cond::Np,
            X86Cond::Np => X86Cond::P,
            X86Cond::L => X86Cond::Ge,
            X86Cond::Ge => X86Cond::L,
            X86Cond::Le => X86Cond::G,
            X86Cond::G => X86Cond::Le,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::OpWidth;
    use crate::lower::regalloc::PhysReg::{R8, R9};

    #[test]
    fn extended_register_moves_preserve_the_width_and_rex_bits() {
        let mut code = CodeBuffer::new();
        let mut emitter = X86Emitter::new(&mut code);

        emitter.emit_mov_rr(R8, R9, OpWidth::W64);
        emitter.emit_mov_rr(R8, R8, OpWidth::W32);
        emitter.emit_ret();

        // Clang's x86-64 assembler encodes movq %r9, %r8 and movl %r8d, %r8d.
        assert_eq!(code.data(), &[0x4d, 0x89, 0xc8, 0x45, 0x89, 0xc0, 0xc3]);
    }

    #[test]
    fn full_width_self_move_needs_no_instruction() {
        let mut code = CodeBuffer::new();
        X86Emitter::new(&mut code).emit_mov_rr(R8, R8, OpWidth::W64);

        assert!(code.is_empty());
    }
}

#[derive(Clone, Copy, Debug)]
pub enum ShiftCount {
    One,
    Imm(u8),
    Cl,
}

#[derive(Clone, Copy, Debug)]
pub enum BitTestRegOp {
    Test,
    Set,
    Reset,
    Complement,
}

impl BitTestRegOp {
    pub fn name(self) -> &'static str {
        match self {
            Self::Test => "Bt",
            Self::Set => "Bts",
            Self::Reset => "Btr",
            Self::Complement => "Btc",
        }
    }

    fn register_opcode(self) -> u8 {
        match self {
            Self::Test => 0xA3,
            Self::Set => 0xAB,
            Self::Reset => 0xB3,
            Self::Complement => 0xBB,
        }
    }

    fn immediate_digit(self) -> u8 {
        match self {
            Self::Test => 4,
            Self::Set => 5,
            Self::Reset => 6,
            Self::Complement => 7,
        }
    }
}
