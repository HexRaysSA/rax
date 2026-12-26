//! Bitfield, saturating, DSP multiply, and parallel SIMD integer execution.

use crate::aarch32::cpu::ArmMemory;
use crate::aarch32::execute::instructions::{ExecResult, Executor};
use rax_model_arm::decoder::DecodedInsn;

impl<'a, M: ArmMemory> Executor<'a, M> {
    // =========================================================================
    // Bit Field Operations
    // =========================================================================

    pub(crate) fn bitfield_low_mask(width: u32) -> Option<u32> {
        match width {
            0 => None,
            1..=31 => Some((1u32 << width) - 1),
            32 => Some(u32::MAX),
            _ => None,
        }
    }

    pub(crate) fn bitfield_range_valid(lsb: u32, width: u32) -> bool {
        lsb < 32 && width != 0 && lsb.checked_add(width).is_some_and(|end| end <= 32)
    }

    /// Bitfield instruction fields (Rd, Rn, lsb, five) where `five` is the
    /// width-minus-1 (SBFX/UBFX) or msb (BFI/BFC) field. Handles A32 and T32.
    pub(crate) fn bitfield_fields(&self, insn: &DecodedInsn) -> (usize, usize, u32, u32) {
        let raw = insn.raw;
        if insn.state.is_thumb() {
            let d = ((raw >> 8) & 0xF) as usize;
            let n = ((raw >> 16) & 0xF) as usize;
            let lsb = (((raw >> 12) & 0x7) << 2) | ((raw >> 6) & 0x3);
            (d, n, lsb, raw & 0x1F)
        } else {
            let d = ((raw >> 12) & 0xF) as usize;
            let n = (raw & 0xF) as usize;
            (d, n, (raw >> 7) & 0x1F, (raw >> 16) & 0x1F)
        }
    }

    // =========================================================================
    // Saturating Arithmetic
    // =========================================================================

    /// Saturate instruction fields: (Rd, Rn, sat_imm5, sh, imm5). A32/T32.
    pub(crate) fn sat_fields(&self, insn: &DecodedInsn) -> (usize, usize, u32, bool, u32) {
        let raw = insn.raw;
        if insn.state.is_thumb() {
            let d = ((raw >> 8) & 0xF) as usize;
            let n = ((raw >> 16) & 0xF) as usize;
            let imm5 = (((raw >> 12) & 0x7) << 2) | ((raw >> 6) & 0x3);
            (d, n, raw & 0x1F, (raw >> 21) & 1 != 0, imm5)
        } else {
            let d = ((raw >> 12) & 0xF) as usize;
            let n = (raw & 0xF) as usize;
            (
                d,
                n,
                (raw >> 16) & 0x1F,
                (raw >> 6) & 1 != 0,
                (raw >> 7) & 0x1F,
            )
        }
    }

    /// Signed-saturate a value to 32 bits, setting the Q flag on saturation.
    pub(crate) fn ssat32(&mut self, x: i64) -> u32 {
        if x > i32::MAX as i64 {
            self.cpu.cpsr.q = true;
            i32::MAX as u32
        } else if x < i32::MIN as i64 {
            self.cpu.cpsr.q = true;
            i32::MIN as u32
        } else {
            x as u32
        }
    }

    /// SMUL/SMLA/SMULW/SMLAW/SMLAL <x><y> (halfword and word multiplies).
    pub(crate) fn exec_a32_hmul(&mut self, insn: &DecodedInsn) -> ExecResult {
        let raw = insn.raw;
        let (rd, ra, rm, rn) = self.dsp4_regs(insn);
        let rn_v = self.reg(rn);
        let rm_v = self.reg(rm);
        let half = |v: u32, top: bool| -> i64 {
            if top {
                (v >> 16) as u16 as i16 as i64
            } else {
                v as u16 as i16 as i64
            }
        };
        // Normalized kind: 0=SMLA 1=SMLAW 2=SMULW 3=SMLAL 4=SMUL.
        let (kind, n_top, m_top) = if insn.state.is_thumb() {
            let op1 = (raw >> 20) & 0x7; // hw1[6:4]
            let nt = (raw >> 5) & 1 != 0;
            let mt = (raw >> 4) & 1 != 0;
            match op1 {
                0b001 => (if ra == 15 { 4 } else { 0 }, nt, mt), // SMUL / SMLA
                0b100 => (3, nt, mt),                            // SMLAL
                _ => (if ra == 15 { 2 } else { 1 }, false, mt),  // SMULW / SMLAW
            }
        } else {
            let nt = (raw >> 5) & 1 != 0;
            let mt = (raw >> 6) & 1 != 0;
            match (raw >> 21) & 0x3 {
                0b00 => (0, nt, mt),
                0b01 => (if (raw >> 5) & 1 != 0 { 2 } else { 1 }, false, mt),
                0b10 => (3, nt, mt),
                _ => (4, nt, mt),
            }
        };
        match kind {
            0 => {
                // SMLA<x><y>: Rd = Rn.x * Rm.y + Ra (Q on signed overflow)
                let result = half(rn_v, n_top) * half(rm_v, m_top) + self.reg(ra) as i32 as i64;
                let r32 = result as i32;
                if result != r32 as i64 {
                    self.cpu.cpsr.q = true;
                }
                self.set_reg(rd, r32 as u32)
            }
            1 => {
                // SMLAW<y>: Rd = (Rn * Rm.y)[47:16] + Ra (Q on overflow)
                let prod = (rn_v as i32 as i64) * half(rm_v, m_top);
                let result = (prod >> 16) + self.reg(ra) as i32 as i64;
                let r32 = result as i32;
                if result != r32 as i64 {
                    self.cpu.cpsr.q = true;
                }
                self.set_reg(rd, r32 as u32)
            }
            2 => {
                // SMULW<y>: Rd = (Rn * Rm.y)[47:16]
                let prod = (rn_v as i32 as i64) * half(rm_v, m_top);
                self.set_reg(rd, (prod >> 16) as i32 as u32)
            }
            3 => {
                // SMLAL<x><y>: RdHi:RdLo += Rn.x * Rm.y (RdHi=rd, RdLo=ra)
                let acc = (((self.cpu.regs[rd] as u64) << 32) | self.cpu.regs[ra] as u64) as i64;
                let result = acc.wrapping_add(half(rn_v, n_top) * half(rm_v, m_top)) as u64;
                self.cpu.regs[ra] = result as u32;
                self.cpu.regs[rd] = (result >> 32) as u32;
                ExecResult::Continue
            }
            _ => {
                // SMUL<x><y>: Rd = Rn.x * Rm.y
                self.set_reg(rd, (half(rn_v, n_top) * half(rm_v, m_top)) as i32 as u32)
            }
        }
    }

    /// SMUAD / SMUSD / SMLAD / SMLSD.
    pub(crate) fn exec_a32_dual(&mut self, insn: &DecodedInsn) -> ExecResult {
        let raw = insn.raw;
        let (rd, ra, rm, rn) = self.dsp4_regs(insn);
        // X (swap Rm halves) and sub flags differ by encoding.
        let (swap, sub) = if insn.state.is_thumb() {
            ((raw >> 4) & 1 != 0, (raw >> 20) & 0x7 == 0b100)
        } else {
            ((raw >> 5) & 1 != 0, (raw >> 6) & 1 != 0)
        };
        let rn_v = self.reg(rn);
        let mut rm_v = self.reg(rm);
        if swap {
            rm_v = rm_v.rotate_right(16);
        }
        let p1 = (rn_v as u16 as i16 as i64) * (rm_v as u16 as i16 as i64);
        let p2 = ((rn_v >> 16) as u16 as i16 as i64) * ((rm_v >> 16) as u16 as i16 as i64);
        let mut result = if sub { p1 - p2 } else { p1 + p2 };
        if ra != 15 {
            result += self.reg(ra) as i32 as i64;
        }
        let r32 = result as i32;
        if result != r32 as i64 {
            self.cpu.cpsr.q = true;
        }
        self.set_reg(rd, r32 as u32)
    }

    /// SMMUL / SMMLA / SMMLS (signed most-significant-word multiply).
    pub(crate) fn exec_a32_smmul(&mut self, insn: &DecodedInsn) -> ExecResult {
        let raw = insn.raw;
        let (rd, ra, rm, rn) = self.dsp4_regs(insn);
        let (round, sub) = if insn.state.is_thumb() {
            ((raw >> 4) & 1 != 0, (raw >> 20) & 0x7 == 0b110)
        } else {
            ((raw >> 5) & 1 != 0, (raw >> 6) & 1 != 0)
        };
        let prod = (self.reg(rn) as i32 as i64) * (self.reg(rm) as i32 as i64);
        let acc = if ra == 15 {
            0i64
        } else {
            (self.reg(ra) as i32 as i64) << 32
        };
        // The instruction returns bits [63:32] of the full sum or
        // difference. Wrapping at bit 64 preserves those bits on overflow.
        let mut result = if sub {
            acc.wrapping_sub(prod)
        } else {
            acc.wrapping_add(prod)
        };
        if round {
            result = result.wrapping_add(0x8000_0000);
        }
        self.set_reg(rd, (result >> 32) as u32)
    }

    /// USAD8 / USADA8 (sum of absolute differences).
    pub(crate) fn exec_a32_usad(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (rd, ra, rm, rn) = self.dsp4_regs(insn);
        let n = self.reg(rn);
        let m = self.reg(rm);
        let mut sum: u32 = 0;
        for i in 0..4 {
            let a = ((n >> (i * 8)) & 0xFF) as i32;
            let b = ((m >> (i * 8)) & 0xFF) as i32;
            sum = sum.wrapping_add((a - b).unsigned_abs());
        }
        if ra != 15 {
            sum = sum.wrapping_add(self.reg(ra));
        }
        self.set_reg(rd, sum)
    }

    /// PKHBT / PKHTB (pack halfword).
    pub(crate) fn exec_a32_pkh(&mut self, insn: &DecodedInsn) -> ExecResult {
        let raw = insn.raw;
        let (rd, rn, rm) = self.media_regs(insn);
        let (tbform, imm5) = if insn.state.is_thumb() {
            (
                (raw >> 5) & 1 != 0,
                (((raw >> 12) & 0x7) << 2) | ((raw >> 6) & 0x3),
            )
        } else {
            ((raw >> 6) & 1 != 0, (raw >> 7) & 0x1F)
        };
        let n = self.reg(rn);
        let m = self.reg(rm);
        let result = if tbform {
            // PKHTB: top from Rn, bottom from (Rm ASR imm5; imm5==0 => 32)
            let op2 = if imm5 == 0 {
                ((m as i32) >> 31) as u32
            } else {
                ((m as i32) >> imm5) as u32
            };
            (n & 0xFFFF_0000) | (op2 & 0xFFFF)
        } else {
            // PKHBT: bottom from Rn, top from (Rm LSL imm5)
            let op2 = m.wrapping_shl(imm5);
            (op2 & 0xFFFF_0000) | (n & 0xFFFF)
        };
        self.set_reg(rd, result)
    }

    /// (U|S)XT(A)(B|H|B16) sign/zero extend, with optional add and rotate.
    pub(crate) fn exec_a32_extend(&mut self, insn: &DecodedInsn) -> ExecResult {
        let raw = insn.raw;
        let (rd, rn, rm) = self.media_regs(insn);
        // size: 00=B16, 10=B, 11=H ; unsigned ; rotation.
        let (unsigned, size, rotation) = if insn.state.is_thumb() {
            let ty = (raw >> 20) & 0x7; // hw1[6:4]: 0SXTH 1UXTH 2SXTB16 3UXTB16 4SXTB 5UXTB
            let size = match ty >> 1 {
                0 => 0b11, // H
                1 => 0b00, // B16
                _ => 0b10, // B
            };
            (ty & 1 != 0, size, ((raw >> 4) & 0x3) * 8)
        } else {
            (
                (raw >> 22) & 1 != 0,
                (raw >> 20) & 0x3,
                ((raw >> 10) & 0x3) * 8,
            )
        };
        let rotated = self.reg(rm).rotate_right(rotation);
        let add = rn != 15;
        let n = self.reg(rn);
        let extb = |b: u32, u: bool| -> u32 {
            if u {
                b & 0xFF
            } else {
                (b & 0xFF) as u8 as i8 as i32 as u32
            }
        };
        let result = match size {
            0b10 => {
                let ext = extb(rotated, unsigned);
                if add { n.wrapping_add(ext) } else { ext }
            }
            0b11 => {
                let h = rotated & 0xFFFF;
                let ext = if unsigned {
                    h
                } else {
                    h as u16 as i16 as i32 as u32
                };
                if add { n.wrapping_add(ext) } else { ext }
            }
            _ => {
                let lo = extb(rotated, unsigned) & 0xFFFF;
                let hi = extb(rotated >> 16, unsigned) & 0xFFFF;
                if add {
                    let l = (n & 0xFFFF).wrapping_add(lo) & 0xFFFF;
                    let h = ((n >> 16) & 0xFFFF).wrapping_add(hi) & 0xFFFF;
                    l | (h << 16)
                } else {
                    lo | (hi << 16)
                }
            }
        };
        self.set_reg(rd, result)
    }

    /// SSAT16 / USAT16 (parallel halfword saturate).
    pub(crate) fn exec_a32_sat16(&mut self, insn: &DecodedInsn) -> ExecResult {
        let raw = insn.raw;
        let (rd, rn, sat, unsigned) = if insn.state.is_thumb() {
            (
                ((raw >> 8) & 0xF) as usize,
                ((raw >> 16) & 0xF) as usize,
                raw & 0xF,
                (raw >> 23) & 1 != 0,
            )
        } else {
            (
                ((raw >> 12) & 0xF) as usize,
                (raw & 0xF) as usize,
                (raw >> 16) & 0xF,
                (raw >> 22) & 1 != 0,
            )
        };
        let n = self.reg(rn);
        let mut out: u32 = 0;
        for i in 0..2u32 {
            let h = ((n >> (i * 16)) & 0xFFFF) as u16 as i16 as i32;
            let clamped = if unsigned {
                let max = ((1u32 << sat) - 1) as i32;
                if h < 0 {
                    self.cpu.cpsr.q = true;
                    0
                } else if h > max {
                    self.cpu.cpsr.q = true;
                    max
                } else {
                    h
                }
            } else {
                let bits = sat + 1;
                let max = (1i32 << (bits - 1)) - 1;
                let min = -(1i32 << (bits - 1));
                if h > max {
                    self.cpu.cpsr.q = true;
                    max
                } else if h < min {
                    self.cpu.cpsr.q = true;
                    min
                } else {
                    h
                }
            };
            out |= ((clamped as u32) & 0xFFFF) << (i * 16);
        }
        self.set_reg(rd, out)
    }

    /// Signed/unsigned parallel add/sub (SADD8/QADD16/UHASX/...). Sets GE for
    /// the plain signed (S) and unsigned (U) prefixes.
    pub(crate) fn exec_a32_parallel(&mut self, insn: &DecodedInsn) -> ExecResult {
        let raw = insn.raw;
        let (rd, rn, rm) = self.media_regs(insn);
        // Normalize to the A32 codes: prefix 001=S 010=Q 011=SH 101=U 110=UQ
        // 111=UH ; op2 000=add16 001=asx 010=sax 011=sub16 100=add8 111=sub8.
        let (prefix, op2) = if insn.state.is_thumb() {
            let prefix = match (raw >> 4) & 0x7 {
                // hw2[6:4]: 0=S 1=Q 2=SH 4=U 5=UQ 6=UH
                0 => 0b001,
                1 => 0b010,
                2 => 0b011,
                4 => 0b101,
                5 => 0b110,
                _ => 0b111,
            };
            let op2 = match (raw >> 20) & 0x7 {
                // hw1[6:4]: 0=add8 1=add16 2=asx 4=sub8 5=sub16 6=sax
                0 => 0b100,
                1 => 0b000,
                2 => 0b001,
                4 => 0b111,
                5 => 0b011,
                _ => 0b010,
            };
            (prefix, op2)
        } else {
            ((raw >> 20) & 0x7, (raw >> 5) & 0x7)
        };
        let n = self.reg(rn);
        let m = self.reg(rm);

        let eight = op2 == 0b100 || op2 == 0b111;
        let width: u32 = if eight { 8 } else { 16 };
        let lane = |v: u32, idx: u32, w: u32| (v >> (idx * w)) & ((1u32 << w) - 1);

        // (a, b, sub) per lane.
        let mut lanes: [(u32, u32, bool); 4] = [(0, 0, false); 4];
        let nlanes: usize = match op2 {
            0b000 => {
                for i in 0..2 {
                    lanes[i] = (lane(n, i as u32, 16), lane(m, i as u32, 16), false);
                }
                2
            }
            0b011 => {
                for i in 0..2 {
                    lanes[i] = (lane(n, i as u32, 16), lane(m, i as u32, 16), true);
                }
                2
            }
            0b001 => {
                // ASX: lane0 = n.lo - m.hi ; lane1 = n.hi + m.lo
                lanes[0] = (lane(n, 0, 16), lane(m, 1, 16), true);
                lanes[1] = (lane(n, 1, 16), lane(m, 0, 16), false);
                2
            }
            0b010 => {
                // SAX: lane0 = n.lo + m.hi ; lane1 = n.hi - m.lo
                lanes[0] = (lane(n, 0, 16), lane(m, 1, 16), false);
                lanes[1] = (lane(n, 1, 16), lane(m, 0, 16), true);
                2
            }
            0b100 => {
                for i in 0..4 {
                    lanes[i] = (lane(n, i as u32, 8), lane(m, i as u32, 8), false);
                }
                4
            }
            0b111 => {
                for i in 0..4 {
                    lanes[i] = (lane(n, i as u32, 8), lane(m, i as u32, 8), true);
                }
                4
            }
            _ => return ExecResult::Undefined,
        };

        let sign_ext = |v: u32, w: u32| -> i64 {
            let sh = 64 - w;
            ((v as i64) << sh) >> sh
        };
        let maskw: u32 = if width == 32 {
            u32::MAX
        } else {
            (1u32 << width) - 1
        };
        let smax = (1i64 << (width - 1)) - 1;
        let smin = -(1i64 << (width - 1));
        let umax = (1i64 << width) - 1;

        let mut result: u32 = 0;
        let mut ge: u8 = 0;
        let mut set_ge = false;
        for (idx, &(a, b, sub)) in lanes.iter().take(nlanes).enumerate() {
            let avs = sign_ext(a, width);
            let bvs = sign_ext(b, width);
            let avu = a as i64;
            let bvu = b as i64;
            let (val, ge_opt): (u32, Option<bool>) = match prefix {
                0b001 => {
                    let r = if sub { avs - bvs } else { avs + bvs };
                    (r as u32, Some(r >= 0))
                }
                0b101 => {
                    if sub {
                        ((avu - bvu) as u32, Some(avu >= bvu))
                    } else {
                        let r = avu + bvu;
                        (r as u32, Some(r >= (1i64 << width)))
                    }
                }
                0b010 => {
                    let r = if sub { avs - bvs } else { avs + bvs };
                    (r.clamp(smin, smax) as u32, None)
                }
                0b110 => {
                    let r = if sub { avu - bvu } else { avu + bvu };
                    (r.clamp(0, umax) as u32, None)
                }
                0b011 => {
                    let r = if sub { avs - bvs } else { avs + bvs };
                    ((r >> 1) as u32, None)
                }
                0b111 => {
                    let r = if sub { avu - bvu } else { avu + bvu };
                    ((r >> 1) as u32, None)
                }
                _ => return ExecResult::Undefined,
            };
            result |= (val & maskw) << (idx as u32 * width);
            if let Some(g) = ge_opt {
                set_ge = true;
                if g {
                    if eight {
                        ge |= 1 << idx;
                    } else {
                        ge |= 0b11 << (idx * 2);
                    }
                }
            }
        }

        if set_ge {
            self.cpu.cpsr.ge = ge;
        }
        self.set_reg(rd, result)
    }
}
