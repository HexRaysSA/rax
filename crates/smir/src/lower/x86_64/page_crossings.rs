//! Operands that start in one page of a guest and end in the next one.
//!
//! The pages of such an operand can be anywhere in the host. A load takes its bytes
//! from both and puts them together in a buffer. A store writes its bytes to a
//! buffer first. They then go to both pages in the largest aligned blocks of up to 8
//! bytes, each byte once, because another processor may store to the bytes next to
//! the operand or read an element of it.

use super::X86Emitter;
use crate::ir::types::OpWidth;
use crate::lower::regalloc::PhysReg;

const RAX: PhysReg = PhysReg::Rax;
const RCX: PhysReg = PhysReg::Rcx;
const RDX: PhysReg = PhysReg::Rdx;
const RSI: PhysReg = PhysReg::Rsi;
const RDI: PhysReg = PhysReg::Rdi;

/// Opcode of JE with an 8-bit displacement.
const JE_SHORT: u8 = 0x74;

impl X86Emitter<'_> {
    /// Change the guest address of a load of `size` bytes, 16 or 32, in RSI to a host
    /// address with these bytes. RCX and RDX have the distances of its pages from the
    /// guest to the host, and RAX has the guest address of the second one. The
    /// `2 * size` bytes at `displacement` from the address in `base` are free. Destroys
    /// RAX, RCX, RDX, RDI and the flags.
    pub fn emit_load_from_two_pages(&mut self, size: i32, base: PhysReg, displacement: i32) {
        debug_assert!(matches!(size, 16 | 32));
        let width = OpWidth::W64;
        self.emit_lea_sib(RSI, Some(RSI), RCX, 1, 0);
        self.emit_cmp_rr(RCX, RDX, width);
        let contiguous = self.emit_short_je();

        // The start of the second page behind the first one and at its own place, and
        // the distance of the operand from it.
        self.emit_add_rr(RCX, RAX, width);
        self.emit_add_rr(RDX, RAX, width);
        self.emit_sub_rr(RSI, RCX, width);
        self.emit_lea(RDI, base, displacement + size);
        // Bytes outside of the operand come along. They are in the same pages.
        for (from, start) in [(RCX, -size), (RDX, 0)] {
            for offset in (start..start + size).step_by(8) {
                self.emit_mov_rm(RAX, from, offset, width);
                self.emit_mov_mr(RDI, offset, RAX, width);
            }
        }
        self.emit_add_rr(RSI, RDI, width);
        self.patch_short_je(contiguous);
    }

    /// Store the `size` bytes at the host address in RDI, 16 or 32: the first ones, as
    /// many as EAX says, at the host address in RCX, which end with their page, and the
    /// other ones at the host address in RDX. Destroys RAX, RCX, RSI, RDI and the flags.
    pub fn emit_store_to_two_pages(&mut self, size: i32) {
        debug_assert!(matches!(size, 16 | 32));
        // The first page ends at a multiple of every size. The low bits of the negative
        // number of bytes in it are the number of those in the second page.
        let bits = size.ilog2();
        for bit in 0..bits {
            self.emit_store_block(1 << bit);
        }
        self.code.emit_bytes(&[0xF7, 0xD8]); // neg eax
        self.emit_mov_rr(RCX, RDX, OpWidth::W64);
        for bit in (0..bits).rev() {
            self.emit_store_block(1 << bit);
        }
    }

    /// If EAX has the bit `bytes`, copy that many bytes from `[RDI]` to `[RCX]` and move
    /// both pointers behind them.
    fn emit_store_block(&mut self, bytes: i32) {
        self.code.emit_bytes(&[0xA8, bytes as u8]); // test al, bytes
        let skip = self.emit_short_je();
        let width = match bytes {
            1 => OpWidth::W8,
            2 => OpWidth::W16,
            4 => OpWidth::W32,
            _ => OpWidth::W64,
        };
        for offset in (0..bytes).step_by(8) {
            self.emit_mov_rm(RSI, RDI, offset, width);
            self.emit_mov_mr(RCX, offset, RSI, width);
        }
        for pointer in [RDI, RCX] {
            self.emit_lea(pointer, pointer, bytes);
        }
        self.patch_short_je(skip);
    }

    /// Jump if ZF is set, by less than 128 bytes. Returns the position behind it.
    fn emit_short_je(&mut self) -> usize {
        self.code.emit_bytes(&[JE_SHORT, 0]);
        self.code.position()
    }

    /// Point the jump in front of the position `end` to the current one.
    fn patch_short_je(&mut self, end: usize) {
        let distance = self.code.position() - end;
        debug_assert!(distance < 128, "short jump over {distance} bytes");
        self.code.patch_u8(end - 1, distance as u8);
    }
}
