//! Compressed dispatch and immediate extraction.

use crate::ir::ops::SmirOp;
use crate::lift::riscv::*;
use rax_model_riscv::{Op as RvOp, compressed::decode_rvc as rv_decode_rvc};

use crate::lift::{ControlFlow, LiftContext, LiftError};

impl RiscVLifter {
    /// Lift a 16-bit compressed instruction
    pub(super) fn lift_insn16(
        &mut self,
        insn: u16,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        if (self.xlen == 32 && self.extensions.zclsd)
            || self.extensions.zcmp
            || self.extensions.zcmt
        {
            let decoded = rv_decode_rvc(insn, self.rv_xlen(), &self.decoder_isa());
            match decoded.op {
                RvOp::LdPair => {
                    return self.lift_load_pair(decoded.rd, decoded.rs1, decoded.imm, addr, ctx);
                }
                RvOp::SdPair => {
                    return self.lift_store_pair(decoded.rs2, decoded.rs1, decoded.imm, addr, ctx);
                }
                RvOp::CmMvsa01 | RvOp::CmMva01s => {
                    return self.lift_zcmp_move(decoded.op, decoded.rd, decoded.rs1, addr, ctx);
                }
                RvOp::CmPush | RvOp::CmPop | RvOp::CmPopRet | RvOp::CmPopRetz => {
                    return self.lift_zcmp_stack(&decoded, addr, ctx);
                }
                RvOp::CmJt | RvOp::CmJalt => return self.lift_zcmt(&decoded, addr, ctx),
                _ => {}
            }
        }
        let op = insn & 0x3;
        let funct3 = (insn >> 13) & 0x7;

        match (op, funct3) {
            // Quadrant 0
            (0b00, 0b000) if insn != 0 => self.lift_c_addi4spn(insn, addr, ctx),
            (0b00, 0b100) if self.extensions.zcb => self.lift_c_zcb_ldst(insn, addr, ctx),
            (0b00, 0b010) => self.lift_c_lw(insn, addr, ctx),
            (0b00, 0b001) if self.extensions.d => self.lift_c_fp_ldst(insn, addr, ctx), // c.fld
            (0b00, 0b011) if self.xlen == 64 => self.lift_c_ld(insn, addr, ctx),
            (0b00, 0b011) if self.extensions.f => self.lift_c_fp_ldst(insn, addr, ctx), // c.flw
            (0b00, 0b110) => self.lift_c_sw(insn, addr, ctx),
            (0b00, 0b101) if self.extensions.d => self.lift_c_fp_ldst(insn, addr, ctx), // c.fsd
            (0b00, 0b111) if self.xlen == 64 => self.lift_c_sd(insn, addr, ctx),
            (0b00, 0b111) if self.extensions.f => self.lift_c_fp_ldst(insn, addr, ctx), // c.fsw

            // Quadrant 1
            (0b01, 0b000) => self.lift_c_addi(insn, addr, ctx), // C.NOP/C.ADDI
            (0b01, 0b001) if self.xlen == 64 => self.lift_c_addiw(insn, addr, ctx),
            (0b01, 0b001) if self.xlen == 32 => self.lift_c_jal(insn, addr, ctx),
            (0b01, 0b010) => self.lift_c_li(insn, addr, ctx),
            (0b01, 0b011) => self.lift_c_lui_addi16sp(insn, addr, ctx),
            (0b01, 0b100) => self.lift_c_misc_alu(insn, addr, ctx),
            (0b01, 0b101) => self.lift_c_j(insn, addr, ctx),
            (0b01, 0b110) => self.lift_c_beqz(insn, addr, ctx),
            (0b01, 0b111) => self.lift_c_bnez(insn, addr, ctx),

            // Quadrant 2
            (0b10, 0b000) => self.lift_c_slli(insn, addr, ctx),
            (0b10, 0b010) => self.lift_c_lwsp(insn, addr, ctx),
            (0b10, 0b001) if self.extensions.d => self.lift_c_fp_ldst(insn, addr, ctx), // c.fldsp
            (0b10, 0b011) if self.xlen == 64 => self.lift_c_ldsp(insn, addr, ctx),
            (0b10, 0b011) if self.extensions.f => self.lift_c_fp_ldst(insn, addr, ctx), // c.flwsp
            (0b10, 0b100) => self.lift_c_jr_mv_add(insn, addr, ctx),
            (0b10, 0b110) => self.lift_c_swsp(insn, addr, ctx),
            (0b10, 0b101) if self.extensions.d => self.lift_c_fp_ldst(insn, addr, ctx), // c.fsdsp
            (0b10, 0b111) if self.xlen == 64 => self.lift_c_sdsp(insn, addr, ctx),
            (0b10, 0b111) if self.extensions.f => self.lift_c_fp_ldst(insn, addr, ctx), // c.fswsp

            _ => Err(LiftError::InvalidEncoding {
                addr,
                bytes: insn.to_le_bytes().to_vec(),
            }),
        }
    }

    /// Get compressed register (rd', rs1', rs2' - maps 0-7 to x8-x15)
    pub(super) fn creg(r: u8) -> u8 {
        8 + (r & 0x7)
    }

    // Extract C.J / C.JAL offset
    pub(super) fn c_j_offset(&self, insn: u16) -> i64 {
        let bit11 = ((insn >> 12) & 1) as i16;
        let bit4 = ((insn >> 11) & 1) as i16;
        let bit9_8 = ((insn >> 9) & 0x3) as i16;
        let bit10 = ((insn >> 8) & 1) as i16;
        let bit6 = ((insn >> 7) & 1) as i16;
        let bit7 = ((insn >> 6) & 1) as i16;
        let bit3_1 = ((insn >> 3) & 0x7) as i16;
        let bit5 = ((insn >> 2) & 1) as i16;

        let raw = (bit11 << 11)
            | (bit10 << 10)
            | (bit9_8 << 8)
            | (bit7 << 7)
            | (bit6 << 6)
            | (bit5 << 5)
            | (bit4 << 4)
            | (bit3_1 << 1);
        ((raw << 4) >> 4) as i64 // Sign-extend from 12 bits
    }

    pub(super) fn c_branch_offset(&self, insn: u16) -> i64 {
        let bit8 = ((insn >> 12) & 1) as i16;
        let bit4_3 = ((insn >> 10) & 0x3) as i16;
        let bit7_6 = ((insn >> 5) & 0x3) as i16;
        let bit2_1 = ((insn >> 3) & 0x3) as i16;
        let bit5 = ((insn >> 2) & 1) as i16;

        let raw = (bit8 << 8) | (bit7_6 << 6) | (bit5 << 5) | (bit4_3 << 3) | (bit2_1 << 1);
        ((raw << 7) >> 7) as i64 // Sign-extend from 9 bits
    }
}
