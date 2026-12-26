//! Rearrangement of vector elements: ZIP, UZP, TRN and table lookups.

use crate::ir::ops::OpKind;
use crate::ir::types::{ArchReg, ArmReg, VReg, VecElementType, VecPermuteKind};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::Aarch64X86_64Lowerer;
use super::asm::*;
use super::vector::{splat, table_register, vector_extent};

/// UNPCKL and UNPCKH, which interleave the lower and the upper halves.
fn interleave(elem: VecElementType, high: bool) -> Sse {
    match (elem.bytes(), high) {
        (1, false) => PUNPCKLBW,
        (1, true) => PUNPCKHBW,
        (2, false) => PUNPCKLWD,
        (2, true) => PUNPCKHWD,
        (4, false) => PUNPCKLDQ,
        (4, true) => PUNPCKHDQ,
        (_, false) => PUNPCKLQDQ,
        (_, true) => PUNPCKHQDQ,
    }
}

impl Aarch64X86_64Lowerer {
    pub(super) fn lower_vector_permutation(&mut self, kind: &OpKind) -> Result<bool, LowerError> {
        match *kind {
            OpKind::VPermute2 {
                dst,
                src1,
                src2,
                elem,
                lanes,
                kind,
            } => self.lower_permute(dst, [src1, src2], elem, lanes, kind),
            OpKind::VTableLookup {
                dst,
                table,
                num_tables,
                index,
                lanes,
                is_tbx,
            } => self.lower_table_lookup(dst, table, num_tables, index, lanes, is_tbx),
            _ => Ok(false),
        }
    }

    fn lower_permute(
        &mut self,
        dst: VReg,
        [src1, src2]: [VReg; 2],
        elem: VecElementType,
        lanes: u8,
        kind: VecPermuteKind,
    ) -> Result<bool, LowerError> {
        use VecPermuteKind as Kind;
        let Some(bytes @ (8 | 16)) = vector_extent(elem, lanes) else {
            return Ok(false);
        };
        if lanes < 2 {
            return Ok(false);
        }
        match kind {
            Kind::Zip1 => {
                return self.lower_lanewise(interleave(elem, false), dst, src1, src2, bytes);
            }
            Kind::Zip2 if bytes == 16 => {
                return self.lower_lanewise(interleave(elem, true), dst, src1, src2, bytes);
            }
            // With two elements all other kinds are ZIP1 or ZIP2.
            Kind::Uzp1 | Kind::Trn1 if lanes == 2 => {
                return self.lower_lanewise(interleave(elem, false), dst, src1, src2, bytes);
            }
            Kind::Uzp2 | Kind::Trn2 if lanes == 2 && bytes == 16 => {
                return self.lower_lanewise(interleave(elem, true), dst, src1, src2, bytes);
            }
            _ => {}
        }
        let first = self.read_vector(src1, X0)?;
        let second = self.read_vector(src2, X1)?;
        match kind {
            Kind::Zip1 | Kind::Zip2 => {
                // The interleaved lower halves fill the register. Its upper half
                // is the result.
                self.vector_op(interleave(elem, false), X2, first, second);
                self.vector_shift_imm(PSRLDQ, X2, 8);
            }
            Kind::Uzp1 | Kind::Uzp2 => {
                let odd = kind == Kind::Uzp2;
                if bytes == 16 {
                    self.emit_unzip(elem, odd, first, second);
                } else {
                    self.vector_op(PUNPCKLQDQ, X2, first, second);
                    self.copy_vector(X4, X2);
                    self.emit_unzip(elem, odd, X4, X4);
                }
            }
            Kind::Trn1 | Kind::Trn2 => self.emit_transpose(elem, kind == Kind::Trn2, first, second),
        }
        self.write_extent(dst, X2, bytes)?;
        Ok(true)
    }

    /// Set `X2` to the even or odd elements of `first`, followed by those of
    /// `second`. Uses `X3`, and `X5` for even bytes.
    fn emit_unzip(&mut self, elem: VecElementType, odd: bool, first: PhysReg, second: PhysReg) {
        if elem.bytes() == 4 {
            let elements = if odd { 0b1101_1101 } else { 0b1000_1000 };
            return self.vector_op_imm(SHUFPS, X2, first, second, elements);
        }
        // Reduce each pair of elements to a wide one that the packing
        // instruction does not change, then pack both registers.
        self.copy_vector(X2, first);
        self.copy_vector(X3, second);
        if elem.bytes() == 1 {
            if odd {
                self.vector_shift_imm(PSRLW_IMM, X2, 8);
                self.vector_shift_imm(PSRLW_IMM, X3, 8);
            } else {
                self.load_constant(X5, splat(0x00FF, 2));
                self.sse(PAND, X2, X5);
                self.sse(PAND, X3, X5);
            }
            return self.sse(PACKUSWB, X2, X3);
        }
        for register in [X2, X3] {
            if !odd {
                self.vector_shift_imm(PSLLD_IMM, register, 16);
            }
            self.vector_shift_imm(PSRAD_IMM, register, 16);
        }
        self.sse(PACKSSDW, X2, X3);
    }

    /// Set `X2` to the even or odd elements of both operands in turn. Uses `X3`
    /// and `X4`.
    fn emit_transpose(&mut self, elem: VecElementType, odd: bool, first: PhysReg, second: PhysReg) {
        let bytes = elem.bytes();
        let bits = 8 * bytes as u8;
        let (left, right) = match bytes {
            1 => (PSLLW_IMM, PSRLW_IMM),
            2 => (PSLLD_IMM, PSRLD_IMM),
            _ => (PSLLQ_IMM, PSRLQ_IMM),
        };
        self.load_constant(X4, splat((1 << bits) - 1, 2 * bytes));
        if odd {
            self.vector_op(PANDN, X3, X4, second);
            self.copy_vector(X2, first);
            self.vector_shift_imm(right, X2, bits);
        } else {
            self.vector_op(PAND, X3, first, X4);
            self.copy_vector(X2, second);
            self.vector_shift_imm(left, X2, bits);
        }
        self.sse(POR, X2, X3);
    }

    fn lower_table_lookup(
        &mut self,
        dst: VReg,
        table: VReg,
        tables: u8,
        index: VReg,
        lanes: u8,
        extends: bool,
    ) -> Result<bool, LowerError> {
        let first = table_register(table, tables, lanes)?;
        let bytes = usize::from(lanes);
        if !self.host.sse42 || !matches!(bytes, 8 | 16) {
            return Ok(false);
        }
        let index = self.read_vector(index, X0)?;
        // PSHUFB gives zero for an index with bit 7 set. The saturating addition
        // sets it for every index from 16 and leaves the low four bits of the
        // others alone.
        self.load_constant(X4, splat(0x70, 1));
        for number in 0..tables {
            let register = ArmReg::V((first + number) % 32);
            let entries = self.read_vector(VReg::Arch(ArchReg::Arm(register)), X1)?;
            let result = if number == 0 { X2 } else { X3 };
            self.emit_table_indices(index, 16 * number);
            self.vector_op(PSHUFB, result, entries, X5);
            if number != 0 {
                self.sse(POR, X2, X3);
            }
        }
        if extends {
            // Keep the old byte where the index is beyond the tables.
            self.load_constant(X3, splat(u64::from(16 * tables), 1));
            self.vector_op(PMAXUB, X4, index, X3);
            self.sse(PCMPEQB, X4, index);
            let old = self.read_vector(dst, X1)?;
            self.sse(PAND, X4, old);
            self.sse(POR, X2, X4);
        }
        self.write_extent(dst, X2, bytes)?;
        Ok(true)
    }

    /// Set `X5` to the shuffle control for the table that starts at `offset`.
    /// `X4` has the constant that marks other indices. Uses `X3`.
    fn emit_table_indices(&mut self, index: PhysReg, offset: u8) {
        self.copy_vector(X5, index);
        if offset != 0 {
            self.load_constant(X3, splat(u64::from(offset), 1));
            self.sse(PSUBB, X5, X3);
        }
        self.sse(PADDUSB, X5, X4);
    }
}
