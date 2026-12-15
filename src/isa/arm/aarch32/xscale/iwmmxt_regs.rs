//! Wireless MMX (`iwMMXt` / `iwMMXt2`) core <-> SIMD register transfers:
//! `TMCR`, `TMRC`, `TORCB/H/W`, `TORVSCB/H/W`, `TINSRB/H/W`, `TEXTRMS/UB/H/W`,
//! `TMOVMSKB/H/W`, `TBCSTB/H/W`, and XScale `MIA*`/`TMIA*` routing.

use crate::isa::arm::aarch32::cpu::ArmMemory;
use crate::isa::arm::aarch32::instructions::{ExecResult, Executor};
use crate::isa::arm::decoder::DecodedInsn;

impl<'a, M: ArmMemory> Executor<'a, M> {
    /// `MCR` / `MCR2` to `CP0` or `CP1`:
    /// - `CP0, opc1 = 1`: `MIA` / `MIAPH` / `MIA<x><y>` (XScale) and `TMIA*` (`iwMMXt` low `wR0..wR7`)
    /// - `CP1, opc1 = 1`: `TMIA*` (`iwMMXt` high `wR8..wR15`)
    /// - `CP0, opc1 = 2`: `TBCSTB` / `TBCSTH` / `TBCSTW`
    /// - `CP0, opc1 = 3`: `TINSRB` / `TINSRH` / `TINSRW`
    /// - `CP1, opc1 = 0`: `TMCR wCon/wCSSF/wCASF/wCGR0..3, Rn`
    pub(crate) fn exec_xscale_mcr(&mut self, insn: &DecodedInsn) -> ExecResult {
        if insn.state.is_thumb() || (insn.raw >> 28) == 0xF {
            return ExecResult::Undefined;
        }
        let raw = insn.raw;
        let cp = ((raw >> 8) & 0xF) as u8;
        let opc1 = ((raw >> 21) & 0x7) as u8;

        // MIA* / TMIA* uses opc1 == 1 across CP0 (wR0..wR7) and CP1 (wR8..wR15).
        if (cp == 0 || cp == 1) && opc1 == 1 {
            return self.exec_xscale_mia(raw);
        }

        let profile = self.cpu.core_profile();
        if !profile.has_iwmmxt() || !self.cpu.xscale.iwmmxt_enabled() {
            return ExecResult::Undefined;
        }

        let rt = ((raw >> 12) & 0xF) as usize;
        if rt == 15 {
            return ExecResult::Undefined;
        }
        let crn = ((raw >> 16) & 0xF) as usize;
        let crm = (raw & 0xF) as u32;
        let opc2 = ((raw >> 5) & 0x7) as u8;

        match (cp, opc1) {
            // TBCSTB / TBCSTH / TBCSTW wRd, Rn:
            // `cccc 1110 0100 wRd[19:16] Rn[15:12] 0000 size[7:6]0 1 0000`
            (0, 2) => {
                if crm != 0 || (opc2 & 1) != 0 {
                    return ExecResult::Undefined;
                }
                let src = self.reg(rt);
                let val64 = match opc2 >> 1 {
                    0 => {
                        let b = u64::from(src as u8);
                        b * 0x0101_0101_0101_0101
                    }
                    1 => {
                        let h = u64::from(src as u16);
                        h * 0x0001_0001_0001_0001
                    }
                    2 => {
                        let w = u64::from(src);
                        (w << 32) | w
                    }
                    _ => return ExecResult::Undefined,
                };
                self.cpu.xscale.wr[crn] = val64;
                self.cpu.xscale.mark_cup();
                ExecResult::Continue
            }

            // TINSRB / TINSRH / TINSRW wRd, Rn, #imm:
            // `cccc 1110 0110 wRd[19:16] Rn[15:12] 0000 size[7:6]0 1 0imm[2:0]`
            (0, 3) => {
                if (opc2 & 1) != 0 || (crm & 0x8) != 0 {
                    return ExecResult::Undefined;
                }
                let src = self.reg(rt);
                let cur = self.cpu.xscale.wr[crn];
                let updated = match opc2 >> 1 {
                    0 => {
                        let lane = (crm & 0x7) as u32;
                        let shift = lane * 8;
                        (cur & !(0xFFu64 << shift)) | (u64::from(src as u8) << shift)
                    }
                    1 => {
                        if (crm & 0x4) != 0 {
                            return ExecResult::Undefined;
                        }
                        let lane = (crm & 0x3) as u32;
                        let shift = lane * 16;
                        (cur & !(0xFFFFu64 << shift)) | (u64::from(src as u16) << shift)
                    }
                    2 => {
                        if (crm & 0x6) != 0 {
                            return ExecResult::Undefined;
                        }
                        let lane = (crm & 0x1) as u32;
                        let shift = lane * 32;
                        (cur & !(0xFFFF_FFFFu64 << shift)) | (u64::from(src) << shift)
                    }
                    _ => return ExecResult::Undefined,
                };
                self.cpu.xscale.wr[crn] = updated;
                self.cpu.xscale.mark_cup();
                ExecResult::Continue
            }

            // TMCR wCx, Rn: `cccc 1110 0000 wCx[19:16] Rn[15:12] 0001 000 1 0000`
            (1, 0) => {
                if opc2 != 0 || crm != 0 {
                    return ExecResult::Undefined;
                }
                let val = self.reg(rt);
                match crn {
                    // wCID is Read-Only!
                    0 => ExecResult::Undefined,
                    // wCon (CUP, MUP)
                    1 => {
                        self.cpu.xscale.wcon = val & 0x3;
                        ExecResult::Continue
                    }
                    // wCSSF
                    2 => {
                        self.cpu.xscale.wcssf = val & 0xFF;
                        ExecResult::Continue
                    }
                    // wCASF
                    3 => {
                        self.cpu.xscale.wcasf = val;
                        ExecResult::Continue
                    }
                    // wCGR0..wCGR3
                    8..=11 => {
                        self.cpu.xscale.wcgr[crn - 8] = val;
                        self.cpu.xscale.mark_mup();
                        ExecResult::Continue
                    }
                    _ => ExecResult::Undefined,
                }
            }

            _ => ExecResult::Undefined,
        }
    }

    /// `MRC` / `MRC2` from `CP0` or `CP1`:
    /// - `CP0`: `TMOVMSKB/H/W` (`opc2 == 1`) and `TEXTRMSB/UB/SH/UH/SW/UW` (`opc2 == 3`)
    /// - `CP1`: `TMRC Rd, wCx` (`opc1 == 0, opc2 == 0`), plus `iwMMXt2` `TORCB/H/W r15`
    ///   (`opc2 == 0b101, CRn == 3`) and `TORVSCB/H/W r15` (`opc2 == 0b110, CRn == 2`).
    pub(crate) fn exec_xscale_mrc(&mut self, insn: &DecodedInsn) -> ExecResult {
        if insn.state.is_thumb() || (insn.raw >> 28) == 0xF {
            return ExecResult::Undefined;
        }
        let profile = self.cpu.core_profile();
        if !profile.has_iwmmxt() || !self.cpu.xscale.iwmmxt_enabled() {
            return ExecResult::Undefined;
        }

        let raw = insn.raw;
        let cp = ((raw >> 8) & 0xF) as u8;
        let opc1 = ((raw >> 21) & 0x7) as u8;
        let crn = ((raw >> 16) & 0xF) as usize;
        let rt = ((raw >> 12) & 0xF) as usize;
        let opc2 = ((raw >> 5) & 0x7) as u8;
        let crm = (raw & 0xF) as u32;

        match cp {
            0 => {
                // In CP0 MRC, size is in bits[23:22] -> opc1 is 0 (B), 2 (H), or 4 (W).
                let size = match opc1 {
                    0 => 0u8,
                    2 => 1u8,
                    4 => 2u8,
                    _ => return ExecResult::Undefined,
                };
                let src = self.cpu.xscale.wr[crn];
                match opc2 {
                    // TMOVMSKB / TMOVMSKH / TMOVMSKW Rd, wRn (`opc2 == 1, CRm == 0`)
                    1 => {
                        if crm != 0 || rt == 15 {
                            return ExecResult::Undefined;
                        }
                        let mask = match size {
                            0 => {
                                let mut m = 0u32;
                                for i in 0..8 {
                                    if ((src >> (i * 8 + 7)) & 1) != 0 {
                                        m |= 1 << i;
                                    }
                                }
                                m
                            }
                            1 => {
                                let mut m = 0u32;
                                for i in 0..4 {
                                    if ((src >> (i * 16 + 15)) & 1) != 0 {
                                        m |= 1 << i;
                                    }
                                }
                                m
                            }
                            _ => {
                                let m0 = ((src >> 31) & 1) as u32;
                                let m1 = ((src >> 63) & 1) as u32;
                                m0 | (m1 << 1)
                            }
                        };
                        self.cpu.regs[rt] = mask;
                        ExecResult::Continue
                    }

                    // TEXTRMSB/UB/SH/UH/SW/UW Rd, wRn, #imm (`opc2 == 3, bit3 == signed, bits[2:0] == lane`)
                    3 => {
                        let signed = (crm & 0x8) != 0;
                        let lane = crm & 0x7;
                        let (val, msb) = match size {
                            0 => {
                                let b = ((src >> (lane * 8)) & 0xFF) as u8;
                                let out = if signed {
                                    (b as i8) as i32 as u32
                                } else {
                                    u32::from(b)
                                };
                                (out, (b & 0x80) != 0)
                            }
                            1 => {
                                if lane >= 4 {
                                    return ExecResult::Undefined;
                                }
                                let h = ((src >> (lane * 16)) & 0xFFFF) as u16;
                                let out = if signed {
                                    (h as i16) as i32 as u32
                                } else {
                                    u32::from(h)
                                };
                                (out, (h & 0x8000) != 0)
                            }
                            _ => {
                                if lane >= 2 {
                                    return ExecResult::Undefined;
                                }
                                let w = ((src >> (lane * 32)) & 0xFFFF_FFFF) as u32;
                                (w, (w & 0x8000_0000) != 0)
                            }
                        };
                        if rt == 15 {
                            self.cpu.cpsr.n = msb;
                            self.cpu.cpsr.z = val == 0;
                            self.cpu.cpsr.c = false;
                            self.cpu.cpsr.v = false;
                        } else {
                            self.cpu.regs[rt] = val;
                        }
                        ExecResult::Continue
                    }

                    _ => ExecResult::Undefined,
                }
            }

            1 => {
                // TMRC Rd, wCx (`opc1 == 0, opc2 == 0, CRm == 0`)
                if opc1 == 0 && opc2 == 0 && crm == 0 {
                    let val = match crn {
                        0 => self.cpu.xscale.wcid,
                        1 => self.cpu.xscale.wcon,
                        2 => self.cpu.xscale.wcssf,
                        3 => self.cpu.xscale.wcasf,
                        8..=11 => self.cpu.xscale.wcgr[crn - 8],
                        _ => return ExecResult::Undefined,
                    };
                    if rt == 15 {
                        self.cpu.cpsr.n = (val & (1 << 31)) != 0;
                        self.cpu.cpsr.z = (val & (1 << 30)) != 0;
                        self.cpu.cpsr.c = (val & (1 << 29)) != 0;
                        self.cpu.cpsr.v = (val & (1 << 28)) != 0;
                    } else {
                        self.cpu.regs[rt] = val;
                    }
                    return ExecResult::Continue;
                }

                // iwMMXt2 TORCB/H/W r15 (`CRn == 3, opc2 == 2`) & TORVSCB/H/W r15 (`CRn == 2, opc2 == 4`)
                if profile.has_iwmmxt2() && rt == 15 && crm == 0 {
                    let nibbles: &[usize] = match opc1 {
                        0 => &[0, 1, 2, 3, 4, 5, 6, 7], // Byte
                        2 => &[1, 3, 5, 7],             // Halfword
                        4 => &[3, 7],                   // Word
                        _ => return ExecResult::Undefined,
                    };
                    let mut or_nib = 0u32;
                    for &n in nibbles {
                        or_nib |= (self.cpu.xscale.wcasf >> (n * 4)) & 0xF;
                    }
                    match (crn, opc2) {
                        (3, 2) => {
                            self.cpu.cpsr.n = (or_nib & 0x8) != 0;
                            self.cpu.cpsr.z = (or_nib & 0x4) != 0;
                            self.cpu.cpsr.c = (or_nib & 0x2) != 0;
                            self.cpu.cpsr.v = (or_nib & 0x1) != 0;
                            return ExecResult::Continue;
                        }
                        (2, 4) => {
                            let sat = (self.cpu.xscale.wcssf & 0xFF) != 0;
                            self.cpu.cpsr.n = (or_nib & 0x8) != 0;
                            self.cpu.cpsr.z = (or_nib & 0x4) != 0;
                            self.cpu.cpsr.c = (or_nib & 0x2) != 0;
                            self.cpu.cpsr.v = ((or_nib & 0x1) != 0) || sat;
                            return ExecResult::Continue;
                        }
                        _ => {}
                    }
                }

                ExecResult::Undefined
            }

            _ => ExecResult::Undefined,
        }
    }
}
