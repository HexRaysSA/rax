//! Widening FP16 fused multiply-add and the FP16/FP32 lane conversions.

use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::execute::math::*;
use rax_model_arm::common::cpu::{ArmError, CpuExit};

impl AArch64Cpu {
    /// FMLAL/FMLSL/FMLAL2/FMLSL2 (FEAT_FHM): widening FP16 fused multiply-add.
    /// Each FP32 result lane accumulates the exact product of two FP16 source
    /// lanes. The non-`2` forms take the lower half of the FP16 lanes, the `2`
    /// forms the upper half. `a` (size<1>) selects add vs subtract.
    pub(crate) fn exec_fmlal(&mut self, insn: u32, indexed: bool) -> Result<CpuExit, ArmError> {
        if (insn >> 31) & 1 != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }
        let q = (insn >> 30) & 1;
        let rn = ((insn >> 5) & 0x1F) as usize;
        let rd = (insn & 0x1F) as usize;
        // Vector form: sub=bit23, "2"=U(bit29), Rm=bits[20:16]. Indexed form:
        // sub=bit13, "2"=bit15, Rm=bits[19:16], index=(H:L:M)=bit11:bit21:bit20.
        let (sub, top, rm, index) = if indexed {
            (
                (insn >> 14) & 1 != 0, // FMLSL/FMLSL2 (op[15:12] bit14)
                (insn >> 15) & 1 != 0, // FMLAL2/FMLSL2 (upper FP16 lanes)
                ((insn >> 16) & 0xF) as usize,
                Some(
                    (((insn >> 11) & 1) << 2 | ((insn >> 21) & 1) << 1 | ((insn >> 20) & 1))
                        as usize,
                ),
            )
        } else {
            (
                (insn >> 23) & 1 != 0,
                (insn >> 29) & 1 != 0,
                ((insn >> 16) & 0x1F) as usize,
                None,
            )
        };
        let elements = if q == 1 { 4 } else { 2 };
        let sel = if top { elements } else { 0 }; // "2" forms read the upper FP16 lanes
        let vn = self.v[rn];
        let vm = self.v[rm];
        let vd = self.v[rd];
        let mut result: u128 = 0;
        for e in 0..elements {
            let lane = e + sel;
            // FMLSL negates the multiplicand (FPNeg op1) before the fused MAC.
            let h1 = (vn >> (16 * lane)) as u16;
            let h1 = if sub {
                fp_neg_bits_with_fpcr(h1 as u64, 16, self.fpcr) as u16
            } else {
                h1
            };
            let h2 = match index {
                Some(ix) => (vm >> (16 * ix)) as u16,
                None => (vm >> (16 * lane)) as u16,
            };
            let h1 = fp16_flush_input_with_fpcr(h1, self.fpcr);
            let h2 = fp16_flush_input_with_fpcr(h2, self.fpcr);
            let nn = Self::fp16_to_f32(h1).to_bits();
            let mm = Self::fp16_to_f32(h2).to_bits();
            let acc_raw = (vd >> (32 * e)) as u64;
            let acc = fp_flush_input_bits_with_fpcr(acc_raw, 32, self.fpcr) as u32;
            let ah_nan_result = if self.fpcr & FPCR_AH != 0 && fp16_is_nan(h1) {
                Some(nn | 0x0040_0000)
            } else if self.fpcr & FPCR_AH != 0 && fp16_is_nan(h2) {
                Some(mm | 0x0040_0000)
            } else if self.fpcr & FPCR_AH != 0 && is_nan32(acc) {
                Some(if is_snan32(acc) {
                    acc | 0x0040_0000
                } else {
                    acc
                })
            } else {
                None
            };
            let r = ah_nan_result.unwrap_or_else(|| {
                fp_muladd_bits_with_fpcr(acc as u64, nn as u64, mm as u64, 32, self.fpcr) as u32
            });
            self.fpsr |= fp_status_fma(4, acc as u64, nn as u64, mm as u64, r as u64)
                | if ah_nan_result.is_some() {
                    0
                } else {
                    fp_fz_input_status(4, acc_raw, self.fpcr)
                };
            result |= (r as u128) << (32 * e);
        }
        // Q==0 leaves the upper 64 bits zero.
        self.v[rd] = result;
        Ok(CpuExit::Continue)
    }

    pub(crate) fn fp16_to_f32(h: u16) -> f32 {
        let sign = ((h >> 15) & 1) as u32;
        let exp = ((h >> 10) & 0x1F) as u32;
        let mant = (h & 0x3FF) as u32;

        let f32_bits = if exp == 0 {
            if mant == 0 {
                sign << 31
            } else {
                let mut m = mant;
                let mut e = 0i32;
                while (m & 0x400) == 0 {
                    m <<= 1;
                    e += 1;
                }
                m &= 0x3FF;
                // A binary16 subnormal has value mant*2^-24; once normalised so
                // the implicit 1 sits at bit 10 (after `e` left shifts) the
                // unbiased exponent is -14-e, i.e. biased (127-14-e).
                let new_exp = (127 - 14 - e) as u32;
                (sign << 31) | (new_exp << 23) | (m << 13)
            }
        } else if exp == 0x1F {
            (sign << 31) | (0xFF << 23) | (mant << 13)
        } else {
            let new_exp = exp + 127 - 15;
            (sign << 31) | (new_exp << 23) | (mant << 13)
        };

        f32::from_bits(f32_bits)
    }

    pub(crate) fn f32_to_fp16(f: f32) -> u16 {
        let bits = f.to_bits();
        let sign = ((bits >> 31) & 1) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = (bits & 0x7FFFFF) as u32;

        if exp == 0xFF {
            if mant == 0 {
                (sign << 15) | (0x1F << 10)
            } else {
                (sign << 15) | (0x1F << 10) | ((mant >> 13) as u16 & 0x3FF).max(1)
            }
        } else {
            // f32 -> f64 is exact, so a single fp16_round is correctly rounded
            // (round-to-nearest-even, with carry into the exponent and the
            // proper overflow/subnormal thresholds). The prior code truncated
            // the mantissa, which lost the rounding bit.
            fp16_round(f as f64)
        }
    }
}
