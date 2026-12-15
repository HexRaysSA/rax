//! Intel XScale 40-bit `acc0` (`MAR`, `MRA`, `MIA`, `MIAPH`, `MIA<x><y>`) and
//! Wireless MMX 64-bit `TMCRR`, `TMRRC`, `TMIA`, `TMIAPH`, `TMIA<x><y>` instructions.

use super::sign_extend_40;
use crate::isa::arm::aarch32::cpu::ArmMemory;
use crate::isa::arm::aarch32::instructions::{ExecResult, Executor};
use crate::isa::arm::decoder::DecodedInsn;

impl<'a, M: ArmMemory> Executor<'a, M> {
    /// `MAR acc0, RdLo, RdHi` (XScale) / `TMCRR wRm, RdLo, RdHi` (`iwMMXt`):
    /// Encoding: `cccc 1100 0100 RdHi[19:16] RdLo[15:12] 0000 0000 wRm[3:0]`.
    pub(crate) fn exec_xscale_mcrr(&mut self, insn: &DecodedInsn) -> ExecResult {
        if insn.state.is_thumb() || (insn.raw >> 28) == 0xF {
            return ExecResult::Undefined;
        }
        let profile = self.cpu.core_profile();
        if !profile.has_xscale_acc0() {
            return ExecResult::Undefined;
        }
        let rd_lo = ((insn.raw >> 12) & 0xF) as usize;
        let rd_hi = ((insn.raw >> 16) & 0xF) as usize;
        let opc = (insn.raw >> 4) & 0xF;
        let wrm = (insn.raw & 0xF) as usize;

        if opc != 0 || rd_lo == 15 || rd_hi == 15 {
            return ExecResult::Undefined;
        }

        if profile.has_iwmmxt() {
            if !self.cpu.xscale.iwmmxt_enabled() {
                return ExecResult::Undefined;
            }
            let val = (u64::from(self.reg(rd_hi)) << 32) | u64::from(self.reg(rd_lo));
            self.cpu.xscale.wr[wrm] = val;
            self.cpu.xscale.mark_cup();
            ExecResult::Continue
        } else {
            // Plain XScale (PXA255): only acc0 (CRm == 0) exists and is 40 bits signed.
            if wrm != 0 || !self.cpu.xscale.cp0_enabled() {
                return ExecResult::Undefined;
            }
            let raw64 = (u64::from(self.reg(rd_hi)) << 32) | u64::from(self.reg(rd_lo));
            self.cpu.xscale.wr[0] = sign_extend_40(raw64);
            ExecResult::Continue
        }
    }

    /// `MRA RdLo, RdHi, acc0` (XScale) / `TMRRC RdLo, RdHi, wRm` (`iwMMXt`):
    /// Encoding: `cccc 1100 0101 RdHi[19:16] RdLo[15:12] 0000 0000 wRm[3:0]`.
    pub(crate) fn exec_xscale_mrrc(&mut self, insn: &DecodedInsn) -> ExecResult {
        if insn.state.is_thumb() || (insn.raw >> 28) == 0xF {
            return ExecResult::Undefined;
        }
        let profile = self.cpu.core_profile();
        if !profile.has_xscale_acc0() {
            return ExecResult::Undefined;
        }
        let rd_lo = ((insn.raw >> 12) & 0xF) as usize;
        let rd_hi = ((insn.raw >> 16) & 0xF) as usize;
        let opc = (insn.raw >> 4) & 0xF;
        let wrm = (insn.raw & 0xF) as usize;

        if opc != 0 || rd_lo == 15 || rd_hi == 15 || rd_lo == rd_hi {
            return ExecResult::Undefined;
        }

        if profile.has_iwmmxt() {
            if !self.cpu.xscale.iwmmxt_enabled() {
                return ExecResult::Undefined;
            }
            let val = self.cpu.xscale.wr[wrm];
            self.cpu.regs[rd_lo] = val as u32;
            self.cpu.regs[rd_hi] = (val >> 32) as u32;
            ExecResult::Continue
        } else {
            if wrm != 0 || !self.cpu.xscale.cp0_enabled() {
                return ExecResult::Undefined;
            }
            let acc0 = sign_extend_40(self.cpu.xscale.wr[0]);
            self.cpu.regs[rd_lo] = acc0 as u32;
            self.cpu.regs[rd_hi] = (acc0 >> 32) as u32;
            ExecResult::Continue
        }
    }

    /// `MIA` / `MIAPH` / `MIA<x><y>` (XScale 40-bit `acc0`) and
    /// `TMIA` / `TMIAPH` / `TMIA<x><y>` (`iwMMXt` 64-bit `wR0..wR15`):
    /// Encoding: `cccc 1110 0010 op[19:16] Rs[15:12] wRd[3][8] wRd[2:0][7:5] 1 Rm[3:0]`.
    pub(super) fn exec_xscale_mia(&mut self, raw: u32) -> ExecResult {
        let profile = self.cpu.core_profile();
        if !profile.has_xscale_acc0() {
            return ExecResult::Undefined;
        }
        let op = (raw >> 16) & 0xF;
        let rs_idx = ((raw >> 12) & 0xF) as usize;
        let rm_idx = (raw & 0xF) as usize;
        if rs_idx == 15 || rm_idx == 15 {
            return ExecResult::Undefined;
        }
        let wrd = (((raw >> 8) & 1) << 3 | ((raw >> 5) & 7)) as usize;

        if profile.has_iwmmxt() {
            if !self.cpu.xscale.iwmmxt_enabled() {
                return ExecResult::Undefined;
            }
        } else {
            if wrd != 0 || !self.cpu.xscale.cp0_enabled() {
                return ExecResult::Undefined;
            }
        }

        let rm = self.reg(rm_idx);
        let rs = self.reg(rs_idx);
        let delta: i64 = match op {
            // MIA / TMIA: signed 32x32 -> 64 multiply-accumulate
            0x0 => i64::from(rm as i32) * i64::from(rs as i32),
            // MIAPH / TMIAPH: dual packed signed 16x16 multiply-accumulate
            0x8 => {
                let m0 = i64::from(rm as i16);
                let m1 = i64::from((rm >> 16) as i16);
                let s0 = i64::from(rs as i16);
                let s1 = i64::from((rs >> 16) as i16);
                m0 * s0 + m1 * s1
            }
            // MIABB (0xC), MIABT (0xD), MIATB (0xE), MIATT (0xF):
            // bit 1 (0x2) selects top half of Rm (`x`); bit 0 (0x1) selects top half of Rs (`y`).
            0xC..=0xF => {
                let m_half = if (op & 0x2) != 0 {
                    (rm >> 16) as i16
                } else {
                    rm as i16
                };
                let s_half = if (op & 0x1) != 0 {
                    (rs >> 16) as i16
                } else {
                    rs as i16
                };
                i64::from(m_half) * i64::from(s_half)
            }
            _ => return ExecResult::Undefined,
        };

        let sum = self.cpu.xscale.wr[wrd].wrapping_add(delta as u64);
        if profile.has_iwmmxt() {
            self.cpu.xscale.wr[wrd] = sum;
            self.cpu.xscale.mark_cup();
        } else {
            self.cpu.xscale.wr[0] = sign_extend_40(sum);
        }
        ExecResult::Continue
    }
}
