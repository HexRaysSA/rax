//! The byte order of data.
//!
//! CPSR.E selects it, and a region is compiled for one value of CPSR.E. The
//! host is little-endian. For big-endian data the code reverses the bytes of
//! each element between the memory and the register.

use super::Emitter;
use super::asm::{Reg, Unary, ZR};

impl Emitter {
    /// Converts the `size` bytes in `rt`, which a load has copied from memory
    /// and extended with zeros, to a value. Eight bytes are two words.
    pub(super) fn order_loaded(&mut self, rt: Reg, size: u32) {
        if self.config.big_endian && rt != ZR {
            self.reverse_bytes(rt, rt, size);
        }
    }

    /// The register whose low `size` bytes a store has to copy to memory for
    /// the value in `rs`. It is `rs` or `temporary`. Eight bytes are two
    /// words.
    pub(super) fn order_stored(&mut self, rs: Reg, temporary: Reg, size: u32) -> Reg {
        if !self.config.big_endian || rs == ZR || size == 1 {
            return rs;
        }
        self.reverse_bytes(temporary, rs, size);
        temporary
    }

    /// Converts elements of `1 << size` bytes between their order in memory
    /// and that in a vector register. The result is in `vn` or `vd`.
    pub(super) fn order_elements(&mut self, vd: Reg, vn: Reg, size: u8) -> Reg {
        const REV16: u32 = 0x4e20_1800;
        const REV32: u32 = 0x6e20_0800;
        const REV64: u32 = 0x4e20_0800;
        if !self.config.big_endian {
            return vn;
        }
        let reverse = match size {
            0 => return vn,
            1 => REV16,
            2 => REV32,
            _ => REV64,
        };
        self.asm.word(reverse | u32::from(vn) << 5 | u32::from(vd));
        vd
    }

    fn reverse_bytes(&mut self, rd: Reg, rn: Reg, size: u32) {
        let reverse = match size {
            1 => return,
            2 => Unary::Rev16,
            4 => Unary::Rev,
            _ => Unary::Rev32X,
        };
        self.asm.unary(reverse, rd, rn);
    }
}
