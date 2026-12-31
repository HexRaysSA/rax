//! Wireless MMX (`iwMMXt` / `iwMMXt2`) `CDP` / `CDP2` packed ALU, compare, min/max,
//! average, shift/rotate (`wRm`, `wCGRx`, `#imm`), pack, unpack, align, merge, and shuffle ops.

use super::{nzcv_nibble, pack_wcasf_b, pack_wcasf_d, pack_wcasf_h, pack_wcasf_w};
use crate::aarch32::cpu::ArmMemory;
use crate::aarch32::execute::instructions::{ExecResult, Executor};
use rax_model_arm::decoder::DecodedInsn;

#[inline]
fn get_u8(v: u64, i: usize) -> u8 {
    ((v >> (i * 8)) & 0xFF) as u8
}
#[inline]
fn set_u8(dst: &mut u64, i: usize, b: u8) {
    *dst |= u64::from(b) << (i * 8);
}
#[inline]
pub(super) fn get_u16(v: u64, i: usize) -> u16 {
    ((v >> (i * 16)) & 0xFFFF) as u16
}
#[inline]
pub(super) fn set_u16(dst: &mut u64, i: usize, h: u16) {
    *dst |= u64::from(h) << (i * 16);
}
#[inline]
pub(super) fn get_u32(v: u64, i: usize) -> u32 {
    ((v >> (i * 32)) & 0xFFFF_FFFF) as u32
}
#[inline]
pub(super) fn set_u32(dst: &mut u64, i: usize, w: u32) {
    *dst |= u64::from(w) << (i * 32);
}

#[inline]
pub(super) fn sat_i8(v: i32) -> (u8, bool) {
    if v > i32::from(i8::MAX) {
        (i8::MAX as u8, true)
    } else if v < i32::from(i8::MIN) {
        (i8::MIN as u8, true)
    } else {
        (v as i8 as u8, false)
    }
}

#[inline]
pub(super) fn sat_u8(v: i32) -> (u8, bool) {
    if v > 255 {
        (255, true)
    } else if v < 0 {
        (0, true)
    } else {
        (v as u8, false)
    }
}

#[inline]
pub(super) fn sat_i16(v: i32) -> (u16, bool) {
    if v > i32::from(i16::MAX) {
        (i16::MAX as u16, true)
    } else if v < i32::from(i16::MIN) {
        (i16::MIN as u16, true)
    } else {
        (v as i16 as u16, false)
    }
}

#[inline]
pub(super) fn sat_u16(v: i64) -> (u16, bool) {
    if v > 65535 {
        (65535, true)
    } else if v < 0 {
        (0, true)
    } else {
        (v as u16, false)
    }
}

#[inline]
pub(super) fn sat_i32(v: i64) -> (u32, bool) {
    if v > i64::from(i32::MAX) {
        (i32::MAX as u32, true)
    } else if v < i64::from(i32::MIN) {
        (i32::MIN as u32, true)
    } else {
        (v as i32 as u32, false)
    }
}

#[inline]
pub(super) fn sat_u32(v: i64) -> (u32, bool) {
    if v > i64::from(u32::MAX) {
        (u32::MAX, true)
    } else if v < 0 {
        (0, true)
    } else {
        (v as u32, false)
    }
}

impl<'a, M: ArmMemory> Executor<'a, M> {
    /// Top-level `CDP` / `CDP2` dispatcher for `CP0` and `CP1` (`iwMMXt` / `iwMMXt2`).
    pub(crate) fn exec_xscale_cdp(&mut self, insn: &DecodedInsn) -> ExecResult {
        if insn.state.is_thumb() {
            return ExecResult::Undefined;
        }
        let profile = self.cpu.core_profile();
        if !profile.has_iwmmxt() || !self.cpu.xscale.iwmmxt_enabled() {
            return ExecResult::Undefined;
        }
        let has_v2 = profile.has_iwmmxt2();

        let raw = insn.raw;
        let is_uncond = (raw >> 28) == 0xF;
        let cp = ((raw >> 8) & 0xF) as u8;
        if cp > 1 {
            return ExecResult::Undefined;
        }
        let op1 = ((raw >> 20) & 0xF) as u8;
        let wrn = ((raw >> 16) & 0xF) as usize;
        let wrd = ((raw >> 12) & 0xF) as usize;
        let byte4 = ((raw >> 4) & 0xF) as u8; // bit 4 == 0 -> even 0x0..=0xE
        let wrm = (raw & 0xF) as usize;

        // `cond == 0xF` (`CDP2`): iwMMXt2 immediate shift/rotate (`byte4 == 0x4`, `size in 1..=3`).
        if is_uncond {
            if !has_v2 || byte4 != 0x4 {
                return ExecResult::Undefined;
            }
            let size = op1 >> 2;
            if !(1..=3).contains(&size) {
                return ExecResult::Undefined;
            }
            let raw5 = (u32::from(cp) << 4) | (wrm as u32);
            let count = if raw5 == 0 { 32 } else { u64::from(raw5) };
            return self.exec_iwmmxt_shift(wrd, wrn, size, op1 & 3, count);
        }

        let rn = self.cpu.xscale.wr[wrn];
        let rm = self.cpu.xscale.wr[wrm];

        match (cp, byte4) {
            // CP0, 0x0: Logical (`WOR`, `WXOR`, `WAND`, `WANDN`) & Byte/Halfword Averages
            (0, 0x0) => {
                let res = match op1 {
                    0x0 => {
                        let v = rn | rm;
                        self.update_logical_wcasf_d(v);
                        v
                    }
                    0x1 => {
                        let v = rn ^ rm;
                        self.update_logical_wcasf_d(v);
                        v
                    }
                    0x2 => {
                        let v = rn & rm;
                        self.update_logical_wcasf_d(v);
                        v
                    }
                    0x3 => {
                        let v = rn & !rm;
                        self.update_logical_wcasf_d(v);
                        v
                    }
                    0x4 | 0x5 if has_v2 => {
                        // WAVG4 / WAVG4R: 4-byte pair average into 4 x u16 halfwords
                        let bias = if op1 == 0x5 { 2u32 } else { 0u32 };
                        let mut out = 0u64;
                        let mut nibs = [0u32; 4];
                        for h in 0..4 {
                            let s = u32::from(get_u8(rn, 2 * h))
                                + u32::from(get_u8(rn, 2 * h + 1))
                                + u32::from(get_u8(rm, 2 * h))
                                + u32::from(get_u8(rm, 2 * h + 1))
                                + bias;
                            let avg = (s >> 2) as u16;
                            set_u16(&mut out, h, avg);
                            nibs[h] = nzcv_nibble((avg & 0x8000) != 0, avg == 0, false, false);
                        }
                        self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
                        out
                    }
                    0x8 | 0x9 => {
                        let bias = if op1 == 0x9 { 1u16 } else { 0u16 };
                        let mut out = 0u64;
                        let mut nibs = [0u32; 8];
                        for i in 0..8 {
                            let avg = ((u16::from(get_u8(rn, i)) + u16::from(get_u8(rm, i)) + bias)
                                >> 1) as u8;
                            set_u8(&mut out, i, avg);
                            nibs[i] = nzcv_nibble((avg & 0x80) != 0, avg == 0, false, false);
                        }
                        self.cpu.xscale.wcasf = pack_wcasf_b(nibs);
                        out
                    }
                    0xC | 0xD => {
                        let bias = if op1 == 0xD { 1u32 } else { 0u32 };
                        let mut out = 0u64;
                        let mut nibs = [0u32; 4];
                        for h in 0..4 {
                            let avg =
                                ((u32::from(get_u16(rn, h)) + u32::from(get_u16(rm, h)) + bias)
                                    >> 1) as u16;
                            set_u16(&mut out, h, avg);
                            nibs[h] = nzcv_nibble((avg & 0x8000) != 0, avg == 0, false, false);
                        }
                        self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
                        out
                    }
                    _ => return ExecResult::Undefined,
                };
                self.cpu.xscale.wr[wrd] = res;
                self.cpu.xscale.mark_data_and_flags();
                ExecResult::Continue
            }

            // CP0, 0x2: WALIGNI (#imm3) & WALIGNR0..3 (wCGRx)
            (0, 0x2) => {
                let byte_shift = match op1 {
                    0x0..=0x7 => u32::from(op1),
                    0x8..=0xB => self.cpu.xscale.wcgr[(op1 - 8) as usize] & 0x7,
                    _ => return ExecResult::Undefined,
                };
                let pair = (u128::from(rm) << 64) | u128::from(rn);
                self.cpu.xscale.wr[wrd] = (pair >> (byte_shift * 8)) as u64;
                self.cpu.xscale.mark_mup();
                ExecResult::Continue
            }

            // CP0, 0x4: Register shifts/rotates (`WSLL*`, `WSRL*`, `WSRA*`, `WROR*` with `wRm`)
            (0, 0x4) => {
                let size = op1 >> 2;
                if !(1..=3).contains(&size) {
                    return ExecResult::Undefined;
                }
                self.exec_iwmmxt_shift(wrd, wrn, size, op1 & 3, rm)
            }

            // CP0, 0x6: Compares (`WCMPEQ*`, `WCMPGTU*`, `WCMPGTS*`)
            (0, 0x6) => self.exec_iwmmxt_compare(wrd, rn, rm, op1),

            // CP0, 0x8: Pack (`WPACK*`), `WMERGE` (v2), `WQMULM[R]` (v2)
            (0, 0x8) => {
                if (op1 & 1) == 0 {
                    if !has_v2 {
                        return ExecResult::Undefined;
                    }
                    let imm3 = u32::from(op1 >> 1);
                    // WMERGE wRd, wRn, wRm, #N: upper (8 - N) bytes from wRn?
                    // Intel WMMX2: shifts/merges split at (8 - N) bytes: high bytes from wRn<<.. / mask:
                    // Specifically for N in 0..=7: `mask = if N == 0 { !0u64 } else { (!0u64) >> (N * 8) }`
                    // Wait: WMERGE wRd, wRn, wRm, #N keeps top (8 - N) bytes from wRm and bottom N?
                    // No: `mask = (!0u64) << ((8 - imm3) * 8)` when imm3 > 0 else 0:
                    // WMMX2 §4.2 WMERGE: `wRd = ((wRn << (imm3 * 8)) & mask) ...` -> no shift!
                    // Byte `i` (0..8): `if i >= (8 - imm3) { wRn.byte[i] } else { wRm.byte[i] }`
                    // (for imm3=0: all wRm; imm3=4: high 4 bytes wRn, low 4 bytes wRm!).
                    let split = 8 - imm3;
                    let mask = if split == 8 {
                        0u64
                    } else {
                        (!0u64) << (split * 8)
                    };
                    self.cpu.xscale.wr[wrd] = (rn & mask) | (rm & !mask);
                    self.cpu.xscale.mark_mup();
                    return ExecResult::Continue;
                }
                if matches!(op1, 0x1 | 0x3) {
                    if !has_v2 {
                        return ExecResult::Undefined;
                    }
                    return self.exec_iwmmxt_wqmulm(wrd, rn, rm, op1 == 0x3);
                }
                self.exec_iwmmxt_pack(wrd, rn, rm, op1)
            }

            // CP0, 0xA: iwMMXt2 `WMIA<x><y>[N]` & `WQMIA<x><y>[N]`
            (0, 0xA) => {
                if !has_v2 {
                    return ExecResult::Undefined;
                }
                self.exec_iwmmxt_wmia(wrd, rn, rm, op1)
            }

            // CP0, 0xC: Unpack High (`WUNPCKIH*`, `WUNPCKEH*`) & iwMMXt2 `WMULW*`
            (0, 0xC) => {
                if op1 >= 0xB {
                    if !has_v2 {
                        return ExecResult::Undefined;
                    }
                    return self.exec_iwmmxt_wmulw(wrd, rn, rm, op1);
                }
                self.exec_iwmmxt_unpack(wrd, rn, rm, wrm, op1, true)
            }

            // CP0, 0xE: Unpack Low (`WUNPCKIL*`, `WUNPCKEL*`) & iwMMXt2 `WQMULWM[R]`
            (0, 0xE) => {
                if matches!(op1, 0xC | 0xE) {
                    if !has_v2 {
                        return ExecResult::Undefined;
                    }
                    return self.exec_iwmmxt_wqmulwm(wrd, rn, rm, op1 == 0xE);
                }
                self.exec_iwmmxt_unpack(wrd, rn, rm, wrm, op1, false)
            }

            // CP1, 0x0: 16-bit Multiplies, MACs, MADDs
            (1, 0x0) => self.exec_iwmmxt_cp1_mul_mac(wrd, rn, rm, op1, has_v2),

            // CP1, 0x2: WSAD* & iwMMXt2 WMIAW*
            (1, 0x2) => self.exec_iwmmxt_sad_miaw(wrd, rn, rm, op1, has_v2),

            // CP1, 0x4: wCGRx shifts/rotates (`WSLL*G`, `WSRL*G`, `WSRA*G`, `WROR*G`)
            (1, 0x4) => {
                let size = op1 >> 2;
                if !(1..=3).contains(&size) || !(8..=11).contains(&wrm) {
                    return ExecResult::Undefined;
                }
                let count = u64::from(self.cpu.xscale.wcgr[wrm - 8]);
                self.exec_iwmmxt_shift(wrd, wrn, size, op1 & 3, count)
            }

            // CP1, 0x6: WMAX* & WMIN*
            (1, 0x6) => self.exec_iwmmxt_minmax(wrd, rn, rm, op1),

            // CP1, 0x8: WADD*
            (1, 0x8) => self.exec_iwmmxt_addsub(wrd, rn, rm, op1, false),

            // CP1, 0xA: WSUB* + iwMMXt2 `WADDBHUSL`/`WADDBHUSM`/`WADDSUBHX`
            (1, 0xA) => {
                if (op1 & 3) == 2 {
                    if !has_v2 {
                        return ExecResult::Undefined;
                    }
                    return self.exec_iwmmxt2_special_addsub(wrd, rn, rm, op1);
                }
                self.exec_iwmmxt_addsub(wrd, rn, rm, op1, true)
            }

            // CP1, 0xC: WACC*, iwMMXt2 WABS*, iwMMXt2 WSUBADDHX
            (1, 0xC) => self.exec_iwmmxt_acc_abs(wrd, rn, rm, wrm, op1, has_v2),

            // CP1, 0xE: WSHUFH
            (1, 0xE) => {
                let imm8 = (op1 << 4) | (wrm as u8);
                let mut out = 0u64;
                let mut nibs = [0u32; 4];
                for h in 0..4 {
                    let sel = ((imm8 >> (2 * h)) & 3) as usize;
                    let val = get_u16(rn, sel);
                    set_u16(&mut out, h, val);
                    nibs[h] = nzcv_nibble((val & 0x8000) != 0, val == 0, false, false);
                }
                self.cpu.xscale.wr[wrd] = out;
                self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
                self.cpu.xscale.mark_data_and_flags();
                ExecResult::Continue
            }

            _ => ExecResult::Undefined,
        }
    }

    #[inline]
    fn update_logical_wcasf_d(&mut self, val: u64) {
        self.cpu.xscale.wcasf = pack_wcasf_d(nzcv_nibble((val >> 63) != 0, val == 0, false, false));
    }

    fn exec_iwmmxt_shift(
        &mut self,
        wrd: usize,
        wrn: usize,
        size: u8,
        kind: u8,
        count: u64,
    ) -> ExecResult {
        let rn = self.cpu.xscale.wr[wrn];
        let mut out = 0u64;
        match size {
            // 16-bit halfwords
            1 => {
                let mut nibs = [0u32; 4];
                for h in 0..4 {
                    let v = get_u16(rn, h);
                    let (r, c) = match kind {
                        // WSRAH
                        0 => {
                            if count == 0 {
                                (v, false)
                            } else if count >= 16 {
                                let fill = if (v as i16) < 0 { 0xFFFF } else { 0 };
                                (fill, (v & 0x8000) != 0)
                            } else {
                                let r = ((v as i16) >> count) as u16;
                                let c = ((v >> (count - 1)) & 1) != 0;
                                (r, c)
                            }
                        }
                        // WSLLH
                        1 => {
                            if count == 0 {
                                (v, false)
                            } else if count > 16 {
                                (0, false)
                            } else if count == 16 {
                                (0, (v & 1) != 0)
                            } else {
                                (v << count, ((v >> (16 - count)) & 1) != 0)
                            }
                        }
                        // WSRLH
                        2 => {
                            if count == 0 {
                                (v, false)
                            } else if count > 16 {
                                (0, false)
                            } else if count == 16 {
                                (0, (v & 0x8000) != 0)
                            } else {
                                (v >> count, ((v >> (count - 1)) & 1) != 0)
                            }
                        }
                        // WRORH
                        _ => {
                            let rem = (count & 15) as u32;
                            if count == 0 {
                                (v, false)
                            } else if rem == 0 {
                                (v, (v & 0x8000) != 0)
                            } else {
                                let r = v.rotate_right(rem);
                                (r, (r & 0x8000) != 0)
                            }
                        }
                    };
                    set_u16(&mut out, h, r);
                    nibs[h] = nzcv_nibble((r & 0x8000) != 0, r == 0, c, false);
                }
                self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
            }

            // 32-bit words
            2 => {
                let mut nibs = [0u32; 2];
                for w in 0..2 {
                    let v = get_u32(rn, w);
                    let (r, c) = match kind {
                        0 => {
                            if count == 0 {
                                (v, false)
                            } else if count >= 32 {
                                let fill = if (v as i32) < 0 { u32::MAX } else { 0 };
                                (fill, (v & 0x8000_0000) != 0)
                            } else {
                                let r = ((v as i32) >> count) as u32;
                                (r, ((v >> (count - 1)) & 1) != 0)
                            }
                        }
                        1 => {
                            if count == 0 {
                                (v, false)
                            } else if count > 32 {
                                (0, false)
                            } else if count == 32 {
                                (0, (v & 1) != 0)
                            } else {
                                (v << count, ((v >> (32 - count)) & 1) != 0)
                            }
                        }
                        2 => {
                            if count == 0 {
                                (v, false)
                            } else if count > 32 {
                                (0, false)
                            } else if count == 32 {
                                (0, (v & 0x8000_0000) != 0)
                            } else {
                                (v >> count, ((v >> (count - 1)) & 1) != 0)
                            }
                        }
                        _ => {
                            let rem = (count & 31) as u32;
                            if count == 0 {
                                (v, false)
                            } else if rem == 0 {
                                (v, (v & 0x8000_0000) != 0)
                            } else {
                                let r = v.rotate_right(rem);
                                (r, (r & 0x8000_0000) != 0)
                            }
                        }
                    };
                    set_u32(&mut out, w, r);
                    nibs[w] = nzcv_nibble((r & 0x8000_0000) != 0, r == 0, c, false);
                }
                self.cpu.xscale.wcasf = pack_wcasf_w(nibs);
            }

            // 64-bit doubleword
            _ => {
                let (r, c) = match kind {
                    0 => {
                        if count == 0 {
                            (rn, false)
                        } else if count >= 64 {
                            let fill = if (rn as i64) < 0 { u64::MAX } else { 0 };
                            (fill, (rn >> 63) != 0)
                        } else {
                            let r = ((rn as i64) >> count) as u64;
                            (r, ((rn >> (count - 1)) & 1) != 0)
                        }
                    }
                    1 => {
                        if count == 0 {
                            (rn, false)
                        } else if count > 64 {
                            (0, false)
                        } else if count == 64 {
                            (0, (rn & 1) != 0)
                        } else {
                            (rn << count, ((rn >> (64 - count)) & 1) != 0)
                        }
                    }
                    2 => {
                        if count == 0 {
                            (rn, false)
                        } else if count > 64 {
                            (0, false)
                        } else if count == 64 {
                            (0, (rn >> 63) != 0)
                        } else {
                            (rn >> count, ((rn >> (count - 1)) & 1) != 0)
                        }
                    }
                    _ => {
                        let rem = (count & 63) as u32;
                        if count == 0 {
                            (rn, false)
                        } else if rem == 0 {
                            (rn, (rn >> 63) != 0)
                        } else {
                            let r = rn.rotate_right(rem);
                            (r, (r >> 63) != 0)
                        }
                    }
                };
                out = r;
                self.cpu.xscale.wcasf = pack_wcasf_d(nzcv_nibble((r >> 63) != 0, r == 0, c, false));
            }
        }
        self.cpu.xscale.wr[wrd] = out;
        self.cpu.xscale.mark_data_and_flags();
        ExecResult::Continue
    }

    fn exec_iwmmxt_compare(&mut self, wrd: usize, rn: u64, rm: u64, op1: u8) -> ExecResult {
        let size = op1 >> 2;
        let kind = op1 & 3;
        if size > 2 || kind == 2 {
            return ExecResult::Undefined;
        }
        let mut out = 0u64;
        match size {
            0 => {
                let mut nibs = [0u32; 8];
                for i in 0..8 {
                    let a = get_u8(rn, i);
                    let b = get_u8(rm, i);
                    let cond = match kind {
                        0 => a == b,
                        1 => a > b,
                        _ => (a as i8) > (b as i8),
                    };
                    let r = if cond { 0xFF } else { 0x00 };
                    set_u8(&mut out, i, r);
                    nibs[i] = nzcv_nibble((r & 0x80) != 0, r == 0, false, false);
                }
                self.cpu.xscale.wcasf = pack_wcasf_b(nibs);
            }
            1 => {
                let mut nibs = [0u32; 4];
                for h in 0..4 {
                    let a = get_u16(rn, h);
                    let b = get_u16(rm, h);
                    let cond = match kind {
                        0 => a == b,
                        1 => a > b,
                        _ => (a as i16) > (b as i16),
                    };
                    let r = if cond { 0xFFFF } else { 0x0000 };
                    set_u16(&mut out, h, r);
                    nibs[h] = nzcv_nibble((r & 0x8000) != 0, r == 0, false, false);
                }
                self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
            }
            _ => {
                let mut nibs = [0u32; 2];
                for w in 0..2 {
                    let a = get_u32(rn, w);
                    let b = get_u32(rm, w);
                    let cond = match kind {
                        0 => a == b,
                        1 => a > b,
                        _ => (a as i32) > (b as i32),
                    };
                    let r = if cond { u32::MAX } else { 0 };
                    set_u32(&mut out, w, r);
                    nibs[w] = nzcv_nibble((r & 0x8000_0000) != 0, r == 0, false, false);
                }
                self.cpu.xscale.wcasf = pack_wcasf_w(nibs);
            }
        }
        self.cpu.xscale.wr[wrd] = out;
        self.cpu.xscale.mark_data_and_flags();
        ExecResult::Continue
    }

    fn exec_iwmmxt_minmax(&mut self, wrd: usize, rn: u64, rm: u64, op1: u8) -> ExecResult {
        let size = op1 >> 2;
        if size > 2 {
            return ExecResult::Undefined;
        }
        let kind = op1 & 3; // 0=MAXU, 1=MINU, 2=MAXS, 3=MINS
        let mut out = 0u64;
        match size {
            0 => {
                let mut nibs = [0u32; 8];
                for i in 0..8 {
                    let a = get_u8(rn, i);
                    let b = get_u8(rm, i);
                    let r = match kind {
                        0 => a.max(b),
                        1 => a.min(b),
                        2 => (a as i8).max(b as i8) as u8,
                        _ => (a as i8).min(b as i8) as u8,
                    };
                    set_u8(&mut out, i, r);
                    nibs[i] = nzcv_nibble((r & 0x80) != 0, r == 0, false, false);
                }
                self.cpu.xscale.wcasf = pack_wcasf_b(nibs);
            }
            1 => {
                let mut nibs = [0u32; 4];
                for h in 0..4 {
                    let a = get_u16(rn, h);
                    let b = get_u16(rm, h);
                    let r = match kind {
                        0 => a.max(b),
                        1 => a.min(b),
                        2 => (a as i16).max(b as i16) as u16,
                        _ => (a as i16).min(b as i16) as u16,
                    };
                    set_u16(&mut out, h, r);
                    nibs[h] = nzcv_nibble((r & 0x8000) != 0, r == 0, false, false);
                }
                self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
            }
            _ => {
                let mut nibs = [0u32; 2];
                for w in 0..2 {
                    let a = get_u32(rn, w);
                    let b = get_u32(rm, w);
                    let r = match kind {
                        0 => a.max(b),
                        1 => a.min(b),
                        2 => (a as i32).max(b as i32) as u32,
                        _ => (a as i32).min(b as i32) as u32,
                    };
                    set_u32(&mut out, w, r);
                    nibs[w] = nzcv_nibble((r & 0x8000_0000) != 0, r == 0, false, false);
                }
                self.cpu.xscale.wcasf = pack_wcasf_w(nibs);
            }
        }
        self.cpu.xscale.wr[wrd] = out;
        self.cpu.xscale.mark_data_and_flags();
        ExecResult::Continue
    }

    fn exec_iwmmxt_addsub(
        &mut self,
        wrd: usize,
        rn: u64,
        rm: u64,
        op1: u8,
        is_sub: bool,
    ) -> ExecResult {
        let size = op1 >> 2;
        let mode = op1 & 3; // 0=wrap, 1=US, 3=SS
        if size > 2 || mode == 2 {
            return ExecResult::Undefined;
        }
        let mut out = 0u64;
        let mut sat_mask = 0u32;
        match size {
            0 => {
                let mut nibs = [0u32; 8];
                for i in 0..8 {
                    let a = get_u8(rn, i);
                    let b = get_u8(rm, i);
                    let (r, c, v, sat) = match (is_sub, mode) {
                        (false, 0) => {
                            let (r, c) = a.overflowing_add(b);
                            let (_, v) = (a as i8).overflowing_add(b as i8);
                            (r, c, v, false)
                        }
                        (false, 1) => {
                            let (r, sat) = sat_u8(i32::from(a) + i32::from(b));
                            (r, false, false, sat)
                        }
                        (false, _) => {
                            let (r, sat) = sat_i8(i32::from(a as i8) + i32::from(b as i8));
                            (r, false, false, sat)
                        }
                        (true, 0) => {
                            let (r, borrow) = a.overflowing_sub(b);
                            let (_, v) = (a as i8).overflowing_sub(b as i8);
                            (r, !borrow, v, false)
                        }
                        (true, 1) => {
                            let (r, sat) = sat_u8(i32::from(a) - i32::from(b));
                            (r, false, false, sat)
                        }
                        (true, _) => {
                            let (r, sat) = sat_i8(i32::from(a as i8) - i32::from(b as i8));
                            (r, false, false, sat)
                        }
                    };
                    if sat {
                        sat_mask |= 1 << i;
                    }
                    set_u8(&mut out, i, r);
                    nibs[i] = nzcv_nibble((r & 0x80) != 0, r == 0, c, v);
                }
                self.cpu.xscale.wcasf = pack_wcasf_b(nibs);
            }
            1 => {
                let mut nibs = [0u32; 4];
                for h in 0..4 {
                    let a = get_u16(rn, h);
                    let b = get_u16(rm, h);
                    let (r, c, v, sat) = match (is_sub, mode) {
                        (false, 0) => {
                            let (r, c) = a.overflowing_add(b);
                            let (_, v) = (a as i16).overflowing_add(b as i16);
                            (r, c, v, false)
                        }
                        (false, 1) => {
                            let (r, sat) = sat_u16(i64::from(a) + i64::from(b));
                            (r, false, false, sat)
                        }
                        (false, _) => {
                            let (r, sat) = sat_i16(i32::from(a as i16) + i32::from(b as i16));
                            (r, false, false, sat)
                        }
                        (true, 0) => {
                            let (r, borrow) = a.overflowing_sub(b);
                            let (_, v) = (a as i16).overflowing_sub(b as i16);
                            (r, !borrow, v, false)
                        }
                        (true, 1) => {
                            let (r, sat) = sat_u16(i64::from(a) - i64::from(b));
                            (r, false, false, sat)
                        }
                        (true, _) => {
                            let (r, sat) = sat_i16(i32::from(a as i16) - i32::from(b as i16));
                            (r, false, false, sat)
                        }
                    };
                    if sat {
                        sat_mask |= 0b11 << (2 * h);
                    }
                    set_u16(&mut out, h, r);
                    nibs[h] = nzcv_nibble((r & 0x8000) != 0, r == 0, c, v);
                }
                self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
            }
            _ => {
                let mut nibs = [0u32; 2];
                for w in 0..2 {
                    let a = get_u32(rn, w);
                    let b = get_u32(rm, w);
                    let (r, c, v, sat) = match (is_sub, mode) {
                        (false, 0) => {
                            let (r, c) = a.overflowing_add(b);
                            let (_, v) = (a as i32).overflowing_add(b as i32);
                            (r, c, v, false)
                        }
                        (false, 1) => {
                            let (r, sat) = sat_u32(i64::from(a) + i64::from(b));
                            (r, false, false, sat)
                        }
                        (false, _) => {
                            let (r, sat) = sat_i32(i64::from(a as i32) + i64::from(b as i32));
                            (r, false, false, sat)
                        }
                        (true, 0) => {
                            let (r, borrow) = a.overflowing_sub(b);
                            let (_, v) = (a as i32).overflowing_sub(b as i32);
                            (r, !borrow, v, false)
                        }
                        (true, 1) => {
                            let (r, sat) = sat_u32(i64::from(a) - i64::from(b));
                            (r, false, false, sat)
                        }
                        (true, _) => {
                            let (r, sat) = sat_i32(i64::from(a as i32) - i64::from(b as i32));
                            (r, false, false, sat)
                        }
                    };
                    if sat {
                        sat_mask |= 0b1111 << (4 * w);
                    }
                    set_u32(&mut out, w, r);
                    nibs[w] = nzcv_nibble((r & 0x8000_0000) != 0, r == 0, c, v);
                }
                self.cpu.xscale.wcasf = pack_wcasf_w(nibs);
            }
        }
        self.cpu.xscale.wcssf |= sat_mask;
        self.cpu.xscale.wr[wrd] = out;
        self.cpu.xscale.mark_data_and_flags();
        ExecResult::Continue
    }

    fn exec_iwmmxt2_special_addsub(&mut self, wrd: usize, rn: u64, rm: u64, op1: u8) -> ExecResult {
        let mut out = 0u64;
        let mut sat_mask = 0u32;
        let mut nibs = [0u32; 4];
        match op1 {
            // WADDBHUSL (`0x2`) / WADDBHUSM (`0x6`): signed halfwords `wRn.i16[h]` + unsigned bytes `wRm.u8[base + h]` -> signed sat i16!
            0x2 | 0x6 => {
                let base = if op1 == 0x6 { 4 } else { 0 };
                for h in 0..4 {
                    let a = i32::from(get_u16(rn, h) as i16);
                    let b = i32::from(get_u8(rm, base + h));
                    let (r, sat) = sat_i16(a + b);
                    if sat {
                        sat_mask |= 0b11 << (2 * h);
                    }
                    set_u16(&mut out, h, r);
                    nibs[h] = nzcv_nibble((r & 0x8000) != 0, r == 0, false, false);
                }
            }
            // WADDSUBHX (`0xA`): crossed saturating add/sub per 32-bit half
            0xA => {
                for w in 0..2 {
                    let rn_lo = i32::from(get_u16(rn, 2 * w) as i16);
                    let rn_hi = i32::from(get_u16(rn, 2 * w + 1) as i16);
                    let rm_lo = i32::from(get_u16(rm, 2 * w) as i16);
                    let rm_hi = i32::from(get_u16(rm, 2 * w + 1) as i16);
                    let (lo, sat0) = sat_i16(rn_lo - rm_hi);
                    let (hi, sat1) = sat_i16(rn_hi + rm_lo);
                    if sat0 {
                        sat_mask |= 0b11 << (4 * w);
                    }
                    if sat1 {
                        sat_mask |= 0b11 << (4 * w + 2);
                    }
                    set_u16(&mut out, 2 * w, lo);
                    set_u16(&mut out, 2 * w + 1, hi);
                    nibs[2 * w] = nzcv_nibble((lo & 0x8000) != 0, lo == 0, false, false);
                    nibs[2 * w + 1] = nzcv_nibble((hi & 0x8000) != 0, hi == 0, false, false);
                }
            }
            _ => return ExecResult::Undefined,
        }
        self.cpu.xscale.wcssf |= sat_mask;
        self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
        self.cpu.xscale.wr[wrd] = out;
        self.cpu.xscale.mark_data_and_flags();
        ExecResult::Continue
    }

    fn exec_iwmmxt_pack(&mut self, wrd: usize, rn: u64, rm: u64, op1: u8) -> ExecResult {
        let signed = (op1 & 0x2) != 0;
        let size = op1 >> 2; // 1=H->B, 2=W->H, 3=D->W
        let mut out = 0u64;
        let mut sat_mask = 0u32;
        match size {
            1 => {
                let mut nibs = [0u32; 8];
                for i in 0..8 {
                    let src_h = if i < 4 {
                        get_u16(rn, i) as i16
                    } else {
                        get_u16(rm, i - 4) as i16
                    };
                    let (r, sat) = if signed {
                        sat_i8(i32::from(src_h))
                    } else {
                        sat_u8(i32::from(src_h))
                    };
                    if sat {
                        sat_mask |= 1 << i;
                    }
                    set_u8(&mut out, i, r);
                    nibs[i] = nzcv_nibble((r & 0x80) != 0, r == 0, false, false);
                }
                self.cpu.xscale.wcasf = pack_wcasf_b(nibs);
            }
            2 => {
                let mut nibs = [0u32; 4];
                for h in 0..4 {
                    let src_w = if h < 2 {
                        get_u32(rn, h) as i32
                    } else {
                        get_u32(rm, h - 2) as i32
                    };
                    let (r, sat) = if signed {
                        sat_i16(src_w)
                    } else {
                        sat_u16(i64::from(src_w))
                    };
                    if sat {
                        sat_mask |= 0b11 << (2 * h);
                    }
                    set_u16(&mut out, h, r);
                    nibs[h] = nzcv_nibble((r & 0x8000) != 0, r == 0, false, false);
                }
                self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
            }
            3 => {
                let mut nibs = [0u32; 2];
                for w in 0..2 {
                    let src_d = if w == 0 { rn as i64 } else { rm as i64 };
                    let (r, sat) = if signed {
                        sat_i32(src_d)
                    } else {
                        sat_u32(src_d)
                    };
                    if sat {
                        sat_mask |= 0b1111 << (4 * w);
                    }
                    set_u32(&mut out, w, r);
                    nibs[w] = nzcv_nibble((r & 0x8000_0000) != 0, r == 0, false, false);
                }
                self.cpu.xscale.wcasf = pack_wcasf_w(nibs);
            }
            _ => return ExecResult::Undefined,
        }
        self.cpu.xscale.wcssf |= sat_mask;
        self.cpu.xscale.wr[wrd] = out;
        self.cpu.xscale.mark_data_and_flags();
        ExecResult::Continue
    }

    fn exec_iwmmxt_unpack(
        &mut self,
        wrd: usize,
        rn: u64,
        rm: u64,
        wrm_field: usize,
        op1: u8,
        high: bool,
    ) -> ExecResult {
        let size = op1 >> 2;
        if size > 2 {
            return ExecResult::Undefined;
        }
        let interleave = (op1 & 1) != 0;
        let mut out = 0u64;
        if interleave {
            if (op1 & 2) != 0 {
                return ExecResult::Undefined;
            }
            match size {
                0 => {
                    let base = if high { 4 } else { 0 };
                    let mut nibs = [0u32; 8];
                    for i in 0..4 {
                        let b0 = get_u8(rn, base + i);
                        let b1 = get_u8(rm, base + i);
                        set_u8(&mut out, 2 * i, b0);
                        set_u8(&mut out, 2 * i + 1, b1);
                        nibs[2 * i] = nzcv_nibble((b0 & 0x80) != 0, b0 == 0, false, false);
                        nibs[2 * i + 1] = nzcv_nibble((b1 & 0x80) != 0, b1 == 0, false, false);
                    }
                    self.cpu.xscale.wcasf = pack_wcasf_b(nibs);
                }
                1 => {
                    let base = if high { 2 } else { 0 };
                    let mut nibs = [0u32; 4];
                    for h in 0..2 {
                        let h0 = get_u16(rn, base + h);
                        let h1 = get_u16(rm, base + h);
                        set_u16(&mut out, 2 * h, h0);
                        set_u16(&mut out, 2 * h + 1, h1);
                        nibs[2 * h] = nzcv_nibble((h0 & 0x8000) != 0, h0 == 0, false, false);
                        nibs[2 * h + 1] = nzcv_nibble((h1 & 0x8000) != 0, h1 == 0, false, false);
                    }
                    self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
                }
                _ => {
                    let idx = usize::from(high);
                    let w0 = get_u32(rn, idx);
                    let w1 = get_u32(rm, idx);
                    set_u32(&mut out, 0, w0);
                    set_u32(&mut out, 1, w1);
                    self.cpu.xscale.wcasf = pack_wcasf_w([
                        nzcv_nibble((w0 & 0x8000_0000) != 0, w0 == 0, false, false),
                        nzcv_nibble((w1 & 0x8000_0000) != 0, w1 == 0, false, false),
                    ]);
                }
            }
        } else {
            if wrm_field != 0 {
                return ExecResult::Undefined;
            }
            let signed = (op1 & 2) != 0;
            match size {
                0 => {
                    let base = if high { 4 } else { 0 };
                    let mut nibs = [0u32; 4];
                    for h in 0..4 {
                        let b = get_u8(rn, base + h);
                        let ext = if signed {
                            (b as i8) as i16 as u16
                        } else {
                            u16::from(b)
                        };
                        set_u16(&mut out, h, ext);
                        nibs[h] = nzcv_nibble((ext & 0x8000) != 0, ext == 0, false, false);
                    }
                    self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
                }
                1 => {
                    let base = if high { 2 } else { 0 };
                    let mut nibs = [0u32; 2];
                    for w in 0..2 {
                        let h = get_u16(rn, base + w);
                        let ext = if signed {
                            (h as i16) as i32 as u32
                        } else {
                            u32::from(h)
                        };
                        set_u32(&mut out, w, ext);
                        nibs[w] = nzcv_nibble((ext & 0x8000_0000) != 0, ext == 0, false, false);
                    }
                    self.cpu.xscale.wcasf = pack_wcasf_w(nibs);
                }
                _ => {
                    let w = get_u32(rn, usize::from(high));
                    out = if signed {
                        (w as i32) as i64 as u64
                    } else {
                        u64::from(w)
                    };
                    self.update_logical_wcasf_d(out);
                }
            }
        }
        self.cpu.xscale.wr[wrd] = out;
        self.cpu.xscale.mark_data_and_flags();
        ExecResult::Continue
    }

    fn exec_iwmmxt_acc_abs(
        &mut self,
        wrd: usize,
        rn: u64,
        rm: u64,
        wrm_field: usize,
        op1: u8,
        has_v2: bool,
    ) -> ExecResult {
        if op1 == 0xD {
            if !has_v2 {
                return ExecResult::Undefined;
            }
            // WSUBADDHX (`0xD`): crossed saturating sub/add per 32-bit half
            let mut out = 0u64;
            let mut sat_mask = 0u32;
            let mut nibs = [0u32; 4];
            for w in 0..2 {
                let rn_lo = i32::from(get_u16(rn, 2 * w) as i16);
                let rn_hi = i32::from(get_u16(rn, 2 * w + 1) as i16);
                let rm_lo = i32::from(get_u16(rm, 2 * w) as i16);
                let rm_hi = i32::from(get_u16(rm, 2 * w + 1) as i16);
                let (lo, sat0) = sat_i16(rn_lo + rm_hi);
                let (hi, sat1) = sat_i16(rn_hi - rm_lo);
                if sat0 {
                    sat_mask |= 0b11 << (4 * w);
                }
                if sat1 {
                    sat_mask |= 0b11 << (4 * w + 2);
                }
                set_u16(&mut out, 2 * w, lo);
                set_u16(&mut out, 2 * w + 1, hi);
                nibs[2 * w] = nzcv_nibble((lo & 0x8000) != 0, lo == 0, false, false);
                nibs[2 * w + 1] = nzcv_nibble((hi & 0x8000) != 0, hi == 0, false, false);
            }
            self.cpu.xscale.wcssf |= sat_mask;
            self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
            self.cpu.xscale.wr[wrd] = out;
            self.cpu.xscale.mark_data_and_flags();
            return ExecResult::Continue;
        }

        if wrm_field != 0 || (op1 & 1) != 0 {
            return ExecResult::Undefined;
        }
        let size = op1 >> 2;
        if size > 2 {
            return ExecResult::Undefined;
        }
        let is_abs = (op1 & 2) != 0;
        if is_abs {
            if !has_v2 {
                return ExecResult::Undefined;
            }
            let mut out = 0u64;
            let mut sat_mask = 0u32;
            match size {
                0 => {
                    let mut nibs = [0u32; 8];
                    for i in 0..8 {
                        let v = get_u8(rn, i) as i8;
                        let (r, sat) = if v == i8::MIN {
                            (i8::MAX as u8, true)
                        } else {
                            (v.unsigned_abs(), false)
                        };
                        if sat {
                            sat_mask |= 1 << i;
                        }
                        set_u8(&mut out, i, r);
                        nibs[i] = nzcv_nibble(false, r == 0, false, false);
                    }
                    self.cpu.xscale.wcasf = pack_wcasf_b(nibs);
                }
                1 => {
                    let mut nibs = [0u32; 4];
                    for h in 0..4 {
                        let v = get_u16(rn, h) as i16;
                        let (r, sat) = if v == i16::MIN {
                            (i16::MAX as u16, true)
                        } else {
                            (v.unsigned_abs(), false)
                        };
                        if sat {
                            sat_mask |= 0b11 << (2 * h);
                        }
                        set_u16(&mut out, h, r);
                        nibs[h] = nzcv_nibble(false, r == 0, false, false);
                    }
                    self.cpu.xscale.wcasf = pack_wcasf_h(nibs);
                }
                _ => {
                    let mut nibs = [0u32; 2];
                    for w in 0..2 {
                        let v = get_u32(rn, w) as i32;
                        let (r, sat) = if v == i32::MIN {
                            (i32::MAX as u32, true)
                        } else {
                            (v.unsigned_abs(), false)
                        };
                        if sat {
                            sat_mask |= 0b1111 << (4 * w);
                        }
                        set_u32(&mut out, w, r);
                        nibs[w] = nzcv_nibble(false, r == 0, false, false);
                    }
                    self.cpu.xscale.wcasf = pack_wcasf_w(nibs);
                }
            }
            self.cpu.xscale.wcssf |= sat_mask;
            self.cpu.xscale.wr[wrd] = out;
            self.cpu.xscale.mark_data_and_flags();
        } else {
            // WACCB / WACCH / WACCW: unsigned horizontal sum of all lanes into 64-bit wRd
            let sum: u64 = match size {
                0 => (0..8).map(|i| u64::from(get_u8(rn, i))).sum(),
                1 => (0..4).map(|h| u64::from(get_u16(rn, h))).sum(),
                _ => u64::from(get_u32(rn, 0)) + u64::from(get_u32(rn, 1)),
            };
            self.cpu.xscale.wr[wrd] = sum;
            self.cpu.xscale.mark_mup();
        }
        ExecResult::Continue
    }
}
