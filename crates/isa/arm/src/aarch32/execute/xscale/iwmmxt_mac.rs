//! Wireless MMX (`iwMMXt` / `iwMMXt2`) packed multiply, multiply-add, multiply-accumulate,
//! sum-of-absolute-differences (`WSAD*`), and Q15 / Q31 fractional DSP instructions.

use super::iwmmxt_alu::{get_u16, get_u32, sat_i16, sat_i32, set_u16, set_u32};
use super::{nzcv_nibble, pack_wcasf_h, pack_wcasf_w};
use crate::aarch32::cpu::ArmMemory;
use crate::aarch32::execute::instructions::{ExecResult, Executor};

impl<'a, M: ArmMemory> Executor<'a, M> {
    /// `CP1, byte4 == 0x0`: `WMULUL`, `WMULUM`, `WMULSL`, `WMULSM`, `WMACU[Z]`, `WMACS[Z]`,
    /// `WMADDSN`, `WMADDUN`, and `iwMMXt2` `WMADDSX`, `WMADDUX`.
    pub(super) fn exec_iwmmxt_cp1_mul_mac(
        &mut self,
        wrd: usize,
        rn: u64,
        rm: u64,
        op1: u8,
        has_v2: bool,
    ) -> ExecResult {
        match op1 {
            // WMULUL (`0x0`), WMULUM (`0x1`), WMULSL (`0x2`), WMULSM (`0x3`)
            0x0..=0x3 => {
                let high = (op1 & 1) != 0;
                let signed = (op1 & 2) != 0;
                let mut out = 0u64;
                let mut nibs = [0u32; 4];
                for h in 0..4 {
                    let r = if signed {
                        let p = i32::from(get_u16(rn, h) as i16) * i32::from(get_u16(rm, h) as i16);
                        if high { (p >> 16) as u16 } else { p as u16 }
                    } else {
                        let p = u32::from(get_u16(rn, h)) * u32::from(get_u16(rm, h));
                        if high { (p >> 16) as u16 } else { p as u16 }
                    };
                    set_u16(&mut out, h, r);
                    nibs[h] = nzcv_nibble((r & 0x8000) != 0, r == 0, false, false);
                }
                self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
                self.cpu.xscale.wr[wrd] = out;
                self.cpu.xscale.mark_data_and_flags();
                ExecResult::Continue
            }

            // WMACU (`0x4`), WMACUZ (`0x5`), WMACS (`0x6`), WMACSZ (`0x7`)
            0x4..=0x7 => {
                let zero = (op1 & 1) != 0;
                let signed = (op1 & 2) != 0;
                let base = if zero { 0u64 } else { self.cpu.xscale.wr[wrd] };
                let res = if signed {
                    let mut sum = 0i64;
                    for h in 0..4 {
                        sum += i64::from(get_u16(rn, h) as i16) * i64::from(get_u16(rm, h) as i16);
                    }
                    base.wrapping_add(sum as u64)
                } else {
                    let mut sum = 0u64;
                    for h in 0..4 {
                        sum += u64::from(get_u16(rn, h)) * u64::from(get_u16(rm, h));
                    }
                    base.wrapping_add(sum)
                };
                self.cpu.xscale.wr[wrd] = res;
                self.cpu.xscale.mark_mup();
                ExecResult::Continue
            }

            // WMADDUN (`0xC`), WMADDSN (`0xE`), and iwMMXt2 WMADDUX (`0x9`), WMADDSX (`0xB`)
            0x9 | 0xB | 0xC | 0xE => {
                let crossed = matches!(op1, 0x9 | 0xB);
                if crossed && !has_v2 {
                    return ExecResult::Undefined;
                }
                let signed = matches!(op1, 0xB | 0xE);
                let mut out = 0u64;
                for w in 0..2 {
                    let a0 = get_u16(rn, 2 * w);
                    let a1 = get_u16(rn, 2 * w + 1);
                    let (b0, b1) = if crossed {
                        (get_u16(rm, 2 * w + 1), get_u16(rm, 2 * w))
                    } else {
                        (get_u16(rm, 2 * w), get_u16(rm, 2 * w + 1))
                    };
                    let val = if signed {
                        let p0 = i64::from(a0 as i16) * i64::from(b0 as i16);
                        let p1 = i64::from(a1 as i16) * i64::from(b1 as i16);
                        (p0 + p1) as u32
                    } else {
                        let p0 = u64::from(a0) * u64::from(b0);
                        let p1 = u64::from(a1) * u64::from(b1);
                        (p0 + p1) as u32
                    };
                    set_u32(&mut out, w, val);
                }
                self.cpu.xscale.wr[wrd] = out;
                self.cpu.xscale.mark_mup();
                ExecResult::Continue
            }

            _ => ExecResult::Undefined,
        }
    }

    /// `CP1, byte4 == 0x2`: `WSADB`, `WSADBZ`, `WSADH`, `WSADHZ`, and `iwMMXt2` `WMIAW<x><y>[N]`.
    pub(super) fn exec_iwmmxt_sad_miaw(
        &mut self,
        wrd: usize,
        rn: u64,
        rm: u64,
        op1: u8,
        has_v2: bool,
    ) -> ExecResult {
        match op1 {
            // WSADB (`0x0`), WSADBZ (`0x1`), WSADH (`0x4`), WSADHZ (`0x5`)
            0x0 | 0x1 | 0x4 | 0x5 => {
                let zero = (op1 & 1) != 0;
                let half = (op1 & 4) != 0;
                let diff_sum: u32 = if half {
                    (0..4)
                        .map(|h| {
                            let a = u32::from(get_u16(rn, h));
                            let b = u32::from(get_u16(rm, h));
                            a.abs_diff(b)
                        })
                        .sum()
                } else {
                    (0..8)
                        .map(|i| {
                            let a = ((rn >> (i * 8)) & 0xFF) as u32;
                            let b = ((rm >> (i * 8)) & 0xFF) as u32;
                            a.abs_diff(b)
                        })
                        .sum()
                };
                let acc = if zero {
                    0u32
                } else {
                    self.cpu.xscale.wr[wrd] as u32
                };
                // Intel 251793-002: WSAD accumulates in the low 32-bit word and zeroes the high 32 bits.
                self.cpu.xscale.wr[wrd] = u64::from(acc.wrapping_add(diff_sum));
                self.cpu.xscale.mark_mup();
                ExecResult::Continue
            }

            // iwMMXt2 WMIAWBB..WMIAWTTN (`0x8..=0xF`): 32x32 -> 64 signed multiply-accumulate/subtract
            0x8..=0xF if has_v2 => {
                let neg = (op1 & 4) != 0;
                let x_top = usize::from((op1 & 2) != 0);
                let y_top = usize::from((op1 & 1) != 0);
                let a = i64::from(get_u32(rn, x_top) as i32);
                let b = i64::from(get_u32(rm, y_top) as i32);
                let prod = a.wrapping_mul(b);
                let cur = self.cpu.xscale.wr[wrd];
                self.cpu.xscale.wr[wrd] = if neg {
                    cur.wrapping_sub(prod as u64)
                } else {
                    cur.wrapping_add(prod as u64)
                };
                self.cpu.xscale.mark_mup();
                ExecResult::Continue
            }

            _ => ExecResult::Undefined,
        }
    }

    /// `iwMMXt2` `WQMULM` / `WQMULMR`: 4 x Q15 fractional 16x16 -> 16 signed saturating multiply.
    pub(super) fn exec_iwmmxt_wqmulm(
        &mut self,
        wrd: usize,
        rn: u64,
        rm: u64,
        round: bool,
    ) -> ExecResult {
        let bias = if round { 0x4000i32 } else { 0i32 };
        let mut out = 0u64;
        let mut sat_mask = 0u32;
        let mut nibs = [0u32; 4];
        for h in 0..4 {
            let a = i32::from(get_u16(rn, h) as i16);
            let b = i32::from(get_u16(rm, h) as i16);
            let q = (a * b + bias) >> 15;
            let (r, sat) = sat_i16(q);
            if sat {
                sat_mask |= 0b11 << (2 * h);
            }
            set_u16(&mut out, h, r);
            nibs[h] = nzcv_nibble((r & 0x8000) != 0, r == 0, false, false);
        }
        self.cpu.xscale.wcssf |= sat_mask;
        self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
        self.cpu.xscale.wr[wrd] = out;
        self.cpu.xscale.mark_data_and_flags();
        ExecResult::Continue
    }

    /// `iwMMXt2` `WQMULWM` / `WQMULWMR`: 2 x Q31 fractional 32x32 -> 32 signed saturating multiply.
    pub(super) fn exec_iwmmxt_wqmulwm(
        &mut self,
        wrd: usize,
        rn: u64,
        rm: u64,
        round: bool,
    ) -> ExecResult {
        let bias = if round { 0x4000_0000i64 } else { 0i64 };
        let mut out = 0u64;
        let mut sat_mask = 0u32;
        let mut nibs = [0u32; 2];
        for w in 0..2 {
            let a = i64::from(get_u32(rn, w) as i32);
            let b = i64::from(get_u32(rm, w) as i32);
            let q = ((i128::from(a) * i128::from(b) + i128::from(bias)) >> 31) as i64;
            let (r, sat) = sat_i32(q);
            if sat {
                sat_mask |= 0b1111 << (4 * w);
            }
            set_u32(&mut out, w, r);
            nibs[w] = nzcv_nibble((r & 0x8000_0000) != 0, r == 0, false, false);
        }
        self.cpu.xscale.wcssf |= sat_mask;
        self.cpu.xscale.wcasf = pack_wcasf_w(nibs);
        self.cpu.xscale.wr[wrd] = out;
        self.cpu.xscale.mark_data_and_flags();
        ExecResult::Continue
    }

    /// `iwMMXt2` 32x32 -> 32 packed word multiplies:
    /// `WMULWL` (`0xB`), `WMULWUMR` (`0xC`), `WMULWUM` (`0xD`), `WMULWSMR` (`0xE`), `WMULWSM` (`0xF`).
    pub(super) fn exec_iwmmxt_wmulw(
        &mut self,
        wrd: usize,
        rn: u64,
        rm: u64,
        op1: u8,
    ) -> ExecResult {
        let mut out = 0u64;
        let mut nibs = [0u32; 2];
        for w in 0..2 {
            let a = get_u32(rn, w);
            let b = get_u32(rm, w);
            let r = match op1 {
                0xB => a.wrapping_mul(b),
                0xC => {
                    let p = u128::from(a) * u128::from(b) + 0x8000_0000u128;
                    (p >> 32) as u32
                }
                0xD => ((u64::from(a) * u64::from(b)) >> 32) as u32,
                0xE => {
                    let p = i128::from(a as i32) * i128::from(b as i32) + 0x8000_0000i128;
                    (p >> 32) as u32
                }
                0xF => (((i64::from(a as i32) * i64::from(b as i32)) >> 32) as i32) as u32,
                _ => return ExecResult::Undefined,
            };
            set_u32(&mut out, w, r);
            nibs[w] = nzcv_nibble((r & 0x8000_0000) != 0, r == 0, false, false);
        }
        self.cpu.xscale.wcasf = pack_wcasf_w(nibs);
        self.cpu.xscale.wr[wrd] = out;
        self.cpu.xscale.mark_data_and_flags();
        ExecResult::Continue
    }

    /// `iwMMXt2` `WMIA<x><y>[N]` (`0x0..=0x7`) and `WQMIA<x><y>[N]` (`0x8..=0xF`):
    /// Dual 16x16 -> 32 multiply-accumulate/subtract per 32-bit word lane `w in 0..=1`.
    pub(super) fn exec_iwmmxt_wmia(&mut self, wrd: usize, rn: u64, rm: u64, op1: u8) -> ExecResult {
        let q15 = (op1 & 0x8) != 0;
        let neg = (op1 & 0x4) != 0;
        let x_top = usize::from((op1 & 0x2) != 0);
        let y_top = usize::from((op1 & 0x1) != 0);

        let cur = self.cpu.xscale.wr[wrd];
        let mut out = 0u64;
        let mut sat_mask = 0u32;
        for w in 0..2 {
            let a = i64::from(get_u16(rn, 2 * w + x_top) as i16);
            let b = i64::from(get_u16(rm, 2 * w + y_top) as i16);
            let acc = i64::from(get_u32(cur, w) as i32);
            if q15 {
                // WQMIA*: Q31 fractional product `sat_i32(2 * a * b)` accumulated with 32-bit signed saturation!
                let (prod, sat_p) = sat_i32(2 * a * b);
                let delta = i64::from(prod as i32);
                let (r, sat_a) = sat_i32(if neg { acc - delta } else { acc + delta });
                if sat_p || sat_a {
                    sat_mask |= 0b1111 << (4 * w);
                }
                set_u32(&mut out, w, r);
            } else {
                // WMIA*: wrapping 32-bit signed accumulate/subtract
                let prod = (a * b) as i32;
                let r = if neg {
                    (acc as i32).wrapping_sub(prod) as u32
                } else {
                    (acc as i32).wrapping_add(prod) as u32
                };
                set_u32(&mut out, w, r);
            }
        }
        self.cpu.xscale.wr[wrd] = out;
        self.cpu.xscale.mark_mup();
        if q15 {
            self.cpu.xscale.wcssf |= sat_mask;
            self.cpu.xscale.mark_cup();
        }
        ExecResult::Continue
    }
}
