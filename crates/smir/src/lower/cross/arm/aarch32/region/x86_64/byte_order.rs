//! The byte order of data.
//!
//! CPSR.E selects it, and a region is compiled for one value of CPSR.E. The
//! host is little-endian. For big-endian data the code reverses the bytes of
//! each element between the memory and the register.

use super::Emitter;
use super::asm::{Reg, Rm, ShiftOp};
use super::sse::{Packed, PackedShift};
use super::vector::WORK;

impl Emitter {
    /// Converts the low `size` bytes of a register between a value and its
    /// order in memory. A halfword gets zeros above it. Eight bytes are two
    /// words.
    pub(super) fn order_bytes(&mut self, register: Reg, size: u32) {
        if !self.config.big_endian {
            return;
        }
        match size {
            1 => {}
            2 => {
                self.asm.bswap(register);
                self.asm.shift_imm(ShiftOp::Shr, Rm::Reg(register), 16);
            }
            4 => self.asm.bswap(register),
            _ => {
                self.asm.bswap_64(register);
                self.asm.shift_imm_64(ShiftOp::Rol, Rm::Reg(register), 32);
            }
        }
    }

    /// The register whose low `size` bytes a store has to copy to memory for
    /// the value in `rs`, up to a word. It is `rs` or `temporary`.
    pub(super) fn order_stored(&mut self, rs: Reg, temporary: Reg, size: u32) -> Reg {
        if !self.config.big_endian || size == 1 {
            return rs;
        }
        if rs != temporary {
            self.asm.mov(temporary, Rm::Reg(rs));
        }
        self.order_bytes(temporary, size);
        temporary
    }

    /// Converts the elements of `1 << size` bytes in an XMM register between
    /// their order in memory and that in a vector register. Uses [`WORK`].
    pub(super) fn order_elements(&mut self, xmm: Reg, size: u8) {
        if self.config.big_endian {
            self.reverse_bytes(xmm, size);
        }
    }

    /// Reverses the bytes of each element of `1 << size` bytes. Uses
    /// [`WORK`].
    pub(super) fn reverse_bytes(&mut self, xmm: Reg, size: u8) {
        if size == 0 {
            return;
        }
        // The bytes of each halfword change places, then the halfwords.
        self.asm.mov_xmm(WORK, xmm);
        self.asm.packed_shift(PackedShift::LeftWords, xmm, 8);
        self.asm.packed_shift(PackedShift::RightWords, WORK, 8);
        self.asm.packed(Packed::Or, xmm, WORK);
        let halfwords = match size {
            1 => return,
            2 => 0b10_11_00_01,
            _ => 0b00_01_10_11,
        };
        self.asm.shuffle_low_words(xmm, xmm, halfwords);
        self.asm.shuffle_high_words(xmm, xmm, halfwords);
    }
}
