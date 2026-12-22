//! NEON encoding predicates and operand decoding shared by the handlers.

use crate::aarch32::cpu::ArmMemory;
use crate::aarch32::execute::instructions::neon::*;
use rax_model_arm::decoder::{Aarch32Decoder, DecodedInsn};

impl<'a, M: ArmMemory> Executor<'a, M> {
    pub(crate) fn is_neon_abs_neg(raw: u32) -> bool {
        if (raw >> 23) != 0b111100111
            || ((raw >> 20) & 0x3) != 0b11
            || ((raw >> 16) & 0x3) != 0b01
            || ((raw >> 11) & 1) != 0
            || ((raw >> 4) & 1) != 0
        {
            return false;
        }

        let size = (raw >> 18) & 0x3;
        match (raw >> 7) & 0xF {
            0b0110 | 0b0111 => size != 0b11,
            0b1110 | 0b1111 => matches!(size, 0b01 | 0b10),
            _ => false,
        }
    }

    pub(crate) fn is_neon_integer_multiply_shape(raw: u32) -> bool {
        (raw >> 25) == 0b1111001
            && ((raw >> 23) & 1) == 0
            && ((raw >> 8) & 0xF) == 0b1001
            && (((raw >> 4) & 1) == 0 || ((raw >> 24) & 1) == 0)
    }

    pub(crate) fn is_neon_polynomial_multiply_shape(raw: u32) -> bool {
        (raw >> 25) == 0b1111001
            && ((raw >> 24) & 1) == 1
            && ((raw >> 23) & 1) == 0
            && ((raw >> 20) & 0x3) == 0
            && ((raw >> 8) & 0xF) == 0b1001
            && ((raw >> 4) & 1) == 1
    }

    pub(crate) fn is_neon_integer_multiply_scalar_shape(raw: u32) -> bool {
        if (raw >> 25) != 0b1111001
            || ((raw >> 23) & 1) != 1
            || ((raw >> 6) & 1) != 1
            || ((raw >> 4) & 1) != 0
        {
            return false;
        }

        matches!((raw >> 8) & 0xF, 0b0000 | 0b0100 | 0b1000)
    }

    pub(crate) fn is_neon_long_multiply_shape(raw: u32) -> bool {
        (raw >> 25) == 0b1111001
            && ((raw >> 23) & 1) == 1
            && ((raw >> 6) & 1) == 0
            && ((raw >> 4) & 1) == 0
            && matches!(
                (raw >> 8) & 0xF,
                0b1000 | 0b1001 | 0b1010 | 0b1011 | 0b1100 | 0b1101
            )
    }

    pub(crate) fn is_neon_long_multiply_scalar_shape(raw: u32) -> bool {
        if (raw >> 25) != 0b1111001
            || ((raw >> 23) & 1) != 1
            || ((raw >> 6) & 1) != 1
            || ((raw >> 4) & 1) != 0
        {
            return false;
        }

        matches!(
            (raw >> 8) & 0xF,
            0b0010 | 0b0011 | 0b0110 | 0b0111 | 0b1010 | 0b1011
        )
    }

    pub(crate) fn is_neon_polynomial_multiply_long_shape(raw: u32) -> bool {
        (raw >> 25) == 0b1111001
            && ((raw >> 24) & 1) == 0
            && ((raw >> 23) & 1) == 1
            && ((raw >> 20) & 0x3) == 0
            && ((raw >> 8) & 0xF) == 0b1110
            && ((raw >> 6) & 1) == 0
            && ((raw >> 4) & 1) == 0
    }

    pub(crate) fn is_neon_modified_immediate_shape(raw: u32) -> bool {
        Aarch32Decoder::is_neon_modified_immediate_shape(raw)
    }

    pub(crate) fn is_neon_directed_convert_shape(raw: u32) -> bool {
        (raw >> 24) == 0xF3
            && ((raw >> 23) & 1) == 1
            && ((raw >> 21) & 1) == 1
            && ((raw >> 20) & 1) == 1
            && ((raw >> 16) & 0x3) == 0b11
            && ((raw >> 10) & 0x3) == 0
            && ((raw >> 4) & 1) == 0
    }

    pub(crate) fn decode_vfp_mem(&mut self, insn: &DecodedInsn) -> Option<(u32, u32, u8)> {
        let u = (insn.raw >> 23) & 1;
        let d_bit = ((insn.raw >> 22) & 1) as u8;
        let rn = ((insn.raw >> 16) & 0xF) as usize;
        let vd = ((insn.raw >> 12) & 0xF) as u8;
        let size = (insn.raw >> 8) & 0x3;
        let scale = if size == 1 { 2 } else { 4 };
        let imm = (insn.raw & 0xFF).wrapping_mul(scale);
        let base = if rn == 15 {
            self.cpu.get_pc() & !3
        } else {
            self.reg(rn)
        };
        let addr = if u == 1 {
            base.wrapping_add(imm)
        } else {
            base.wrapping_sub(imm)
        };
        match size {
            1 => Some((addr, 16, (vd << 1) | d_bit)),
            2 => Some((addr, 32, (vd << 1) | d_bit)),
            3 => Some((addr, 64, (d_bit << 4) | vd)),
            _ => None,
        }
    }

    pub(crate) fn decode_vfp_block_mem(
        &mut self,
        insn: &DecodedInsn,
    ) -> Option<(u32, u32, u32, u8, u8, bool, usize)> {
        let p = (insn.raw >> 24) & 1;
        let u = (insn.raw >> 23) & 1;
        let w = ((insn.raw >> 21) & 1) != 0;
        let rn = ((insn.raw >> 16) & 0xF) as usize;
        if !matches!((p, u, w), (0, 1, _) | (1, 0, true))
            || rn == 15 && (w || insn.state.is_thumb())
        {
            return None;
        }

        let (elem_size, first, count) = Aarch32Decoder::vfp_block_registers(insn.raw)?;
        // The final unused word of FLDMX/FSTMX contributes to the addressing
        // span. The transfer loop visits only the decoded registers.
        let byte_count = (insn.raw & 0xff) * 4;
        let base = if rn == 15 {
            self.cpu.get_pc() & !3
        } else {
            self.reg(rn)
        };
        let start = match (p, u) {
            (0, 1) => base,
            (1, 0) => base.wrapping_sub(byte_count),
            _ => return None,
        };
        let final_addr = if u == 1 {
            base.wrapping_add(byte_count)
        } else {
            base.wrapping_sub(byte_count)
        };

        Some((start, final_addr, elem_size, first, count, w, rn))
    }

    pub(crate) fn decode_vfp_cond_select_regs(
        &self,
        insn: &DecodedInsn,
    ) -> Option<(u8, u8, u8, u32)> {
        let d_bit = ((insn.raw >> 22) & 1) as u8;
        let vd = ((insn.raw >> 12) & 0xF) as u8;
        let n_bit = ((insn.raw >> 7) & 1) as u8;
        let vn = ((insn.raw >> 16) & 0xF) as u8;
        let m_bit = ((insn.raw >> 5) & 1) as u8;
        let vm = (insn.raw & 0xF) as u8;
        match (insn.raw >> 8) & 0x3 {
            1 => Some(((vd << 1) | d_bit, (vn << 1) | n_bit, (vm << 1) | m_bit, 16)),
            2 => Some(((vd << 1) | d_bit, (vn << 1) | n_bit, (vm << 1) | m_bit, 32)),
            3 => Some(((d_bit << 4) | vd, (n_bit << 4) | vn, (m_bit << 4) | vm, 64)),
            _ => None,
        }
    }

    pub(crate) fn decode_vfp_ternary_regs(&self, insn: &DecodedInsn) -> Option<(u8, u8, u8, u32)> {
        let d_bit = ((insn.raw >> 22) & 1) as u8;
        let vd = ((insn.raw >> 12) & 0xF) as u8;
        let n_bit = ((insn.raw >> 7) & 1) as u8;
        let vn = ((insn.raw >> 16) & 0xF) as u8;
        let m_bit = ((insn.raw >> 5) & 1) as u8;
        let vm = (insn.raw & 0xF) as u8;
        match (insn.raw >> 8) & 0x3 {
            1 => Some(((vd << 1) | d_bit, (vn << 1) | n_bit, (vm << 1) | m_bit, 16)),
            2 => Some(((vd << 1) | d_bit, (vn << 1) | n_bit, (vm << 1) | m_bit, 32)),
            3 => Some(((d_bit << 4) | vd, (n_bit << 4) | vn, (m_bit << 4) | vm, 64)),
            _ => None,
        }
    }

    pub(crate) fn decode_vfp_unary_regs(&self, insn: &DecodedInsn) -> Option<(u8, u8, u32)> {
        let d_bit = ((insn.raw >> 22) & 1) as u8;
        let vd = ((insn.raw >> 12) & 0xF) as u8;
        let m_bit = ((insn.raw >> 5) & 1) as u8;
        let vm = (insn.raw & 0xF) as u8;
        match (insn.raw >> 8) & 0x3 {
            1 => Some(((vd << 1) | d_bit, (vm << 1) | m_bit, 16)),
            2 => Some(((vd << 1) | d_bit, (vm << 1) | m_bit, 32)),
            3 => Some(((d_bit << 4) | vd, (m_bit << 4) | vm, 64)),
            _ => None,
        }
    }
}
