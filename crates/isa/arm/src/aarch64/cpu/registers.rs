//! General-purpose, stack pointer, SIMD/FP and predicate registers, condition
//! flags and condition evaluation.

use super::AArch64Cpu;
use crate::aarch64::execute::math::{FPCR_ALTERNATE, mask_fpcr, mask_fpsr};

impl AArch64Cpu {
    // =========================================================================
    // Register Access
    // =========================================================================

    /// Get X register (X0-X30, or XZR if reg == 31).
    pub fn get_x(&self, reg: u8) -> u64 {
        if reg < 31 {
            self.x[reg as usize]
        } else {
            0 // XZR
        }
    }

    /// Get the full 128 bits of a V (SIMD/FP) register V0-V31.
    pub fn get_simd(&self, n: u8) -> u128 {
        self.v[(n & 31) as usize]
    }

    /// Set the full 128 bits of a V (SIMD/FP) register V0-V31.
    pub fn set_simd(&mut self, n: u8, value: u128) {
        self.v[(n & 31) as usize] = value;
    }

    /// Floating-point control register, masked to architecturally modeled bits.
    pub fn fpcr_value(&self) -> u32 {
        mask_fpcr(self.fpcr)
            | if self.fp_trapping_profile() {
                self.fpcr & 0x9f00
            } else {
                0
            }
    }

    /// Replace the floating-point control register. NEP, AH and FIZ stay clear on
    /// a CPU without FEAT_AFP, where they are RES0.
    pub fn set_fpcr_value(&mut self, value: u32) {
        let reserved = if self.has_alternate_fp() {
            0
        } else {
            FPCR_ALTERNATE
        };
        self.fpcr = mask_fpcr(value) & !reserved
            | if self.fp_trapping_profile() {
                value & 0x9f00
            } else {
                0
            };
    }

    /// Floating-point status register, masked to architecturally modeled bits.
    pub fn fpsr_value(&self) -> u32 {
        mask_fpsr(self.fpsr)
    }

    /// Replace the floating-point status register.
    pub fn set_fpsr_value(&mut self, value: u32) {
        self.fpsr = mask_fpsr(value);
    }

    /// Set X register (X0-X30, write to XZR is ignored).
    pub fn set_x(&mut self, reg: u8, value: u64) {
        if reg < 31 {
            self.x[reg as usize] = value;
        }
    }

    /// Get W register (lower 32 bits of X).
    pub fn get_w(&self, reg: u8) -> u32 {
        self.get_x(reg) as u32
    }

    /// Set W register (zero-extends to X).
    pub fn set_w(&mut self, reg: u8, value: u32) {
        self.set_x(reg, value as u64);
    }

    /// Read a register encoded in the "Xn|SP" slot: index 31 selects the
    /// current stack pointer rather than XZR.
    pub(crate) fn gpr_or_sp(&self, reg: u8) -> u64 {
        if reg == 31 {
            self.current_sp()
        } else {
            self.get_x(reg)
        }
    }

    /// Write a register encoded in the "Xn|SP" slot.
    pub(crate) fn set_gpr_or_sp(&mut self, reg: u8, value: u64) {
        if reg == 31 {
            self.set_current_sp(value);
        } else {
            self.set_x(reg, value);
        }
    }

    /// Get current stack pointer.
    pub fn current_sp(&self) -> u64 {
        if let Some(state) = self.aarch32 {
            return u64::from(self.x[usize::from(state.sp_register())] as u32);
        }
        if self.sp_sel || self.current_el == 0 {
            if self.current_el == 0 {
                self.sp_el[0]
            } else {
                self.sp_el[self.current_el as usize]
            }
        } else {
            self.sp_el[0]
        }
    }

    /// Set current stack pointer.
    pub fn set_current_sp(&mut self, value: u64) {
        if let Some(state) = self.aarch32 {
            let register = &mut self.x[usize::from(state.sp_register())];
            *register = (*register & 0xffff_ffff_0000_0000) | u64::from(value as u32);
            return;
        }
        if self.sp_sel || self.current_el == 0 {
            if self.current_el == 0 {
                self.sp_el[0] = value;
            } else {
                self.sp_el[self.current_el as usize] = value;
            }
        } else {
            self.sp_el[0] = value;
        }
    }

    /// Read SVE predicate register `i` (the low VL/8 bits are meaningful;
    /// 16 bits at VL=128). Exposed for the differential harness.
    pub fn sve_pred(&self, i: usize) -> u32 {
        self.sve_p[i]
    }

    /// Read the SVE first-fault register. Exposed for the differential harness.
    pub fn sve_ffr(&self) -> u32 {
        self.sve_ffr
    }

    // =========================================================================
    // Flag Access
    // =========================================================================

    /// Get N flag.
    pub fn get_n(&self) -> bool {
        (self.nzcv >> 3) & 1 != 0
    }

    /// Get Z flag.
    pub fn get_z(&self) -> bool {
        (self.nzcv >> 2) & 1 != 0
    }

    /// Get C flag.
    pub fn get_c(&self) -> bool {
        (self.nzcv >> 1) & 1 != 0
    }

    /// Get V flag.
    pub fn get_v(&self) -> bool {
        self.nzcv & 1 != 0
    }

    /// Set N flag.
    pub fn set_n(&mut self, v: bool) {
        if v {
            self.nzcv |= 0x8;
        } else {
            self.nzcv &= !0x8;
        }
    }

    /// Set Z flag.
    pub fn set_z(&mut self, v: bool) {
        if v {
            self.nzcv |= 0x4;
        } else {
            self.nzcv &= !0x4;
        }
    }

    /// Set C flag.
    pub fn set_c(&mut self, v: bool) {
        if v {
            self.nzcv |= 0x2;
        } else {
            self.nzcv &= !0x2;
        }
    }

    /// Set V flag.
    pub fn set_v(&mut self, v: bool) {
        if v {
            self.nzcv |= 0x1;
        } else {
            self.nzcv &= !0x1;
        }
    }

    /// Set all NZCV flags.
    pub fn set_nzcv(&mut self, n: bool, z: bool, c: bool, v: bool) {
        self.nzcv = ((n as u8) << 3) | ((z as u8) << 2) | ((c as u8) << 1) | (v as u8);
    }

    /// Update N and Z flags based on result.
    pub fn update_nz_64(&mut self, result: u64) {
        self.set_n((result as i64) < 0);
        self.set_z(result == 0);
    }

    /// Update N and Z flags based on 32-bit result.
    pub fn update_nz_32(&mut self, result: u32) {
        self.set_n((result as i32) < 0);
        self.set_z(result == 0);
    }

    // =========================================================================
    // Condition Evaluation
    // =========================================================================

    /// Evaluate condition code.
    pub fn condition_holds(&self, cond: u8) -> bool {
        let result = match cond >> 1 {
            0b000 => self.get_z(),                                  // EQ/NE
            0b001 => self.get_c(),                                  // CS/CC
            0b010 => self.get_n(),                                  // MI/PL
            0b011 => self.get_v(),                                  // VS/VC
            0b100 => self.get_c() && !self.get_z(),                 // HI/LS
            0b101 => self.get_n() == self.get_v(),                  // GE/LT
            0b110 => self.get_n() == self.get_v() && !self.get_z(), // GT/LE
            0b111 => true,                                          // AL
            _ => unreachable!(),
        };

        if cond & 1 != 0 && cond != 0xF {
            !result
        } else {
            result
        }
    }
}
