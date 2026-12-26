//! Changes of the floating-point environment and the flags of comparisons.

use crate::abi::aarch64::x86_guest::{FPCR_FIZ, FPCR_FZ};
use crate::ir::types::{ArmReg, OpWidth};
use crate::lower::LowerError;

use super::super::super::Aarch64Lowerer;
use super::super::graph::{File, FpEnv, X_BIC};
use super::super::{AF_HOME, PF_HOME, TMP, TMP2};
use super::{Emitter, FpFlags};

/// Floating-point environment that differs from the one of the guest.
pub(super) struct ActiveEnv {
    env: FpEnv,
    guest_fpcr: Option<u8>,
    guest_fpsr: Option<u8>,
}

impl Emitter<'_> {
    pub(super) fn enter_env(&mut self, env: FpEnv) -> Result<(), LowerError> {
        if self
            .env
            .as_ref()
            .map_or(FpEnv::default(), |active| active.env)
            == env
        {
            return Ok(());
        }
        self.leave_env()?;
        if env == FpEnv::default() {
            return Ok(());
        }
        let mut active = ActiveEnv {
            env,
            guest_fpcr: None,
            guest_fpsr: None,
        };
        if env.quiet {
            let saved = self.allocate(File::X)?;
            self.lowerer.emit_sysreg(saved, ArmReg::Fpsr, true)?;
            active.guest_fpsr = Some(saved);
        }
        if env.rounding.is_some() || env.denormals {
            let saved = self.allocate(File::X)?;
            self.lowerer.emit_sysreg(saved, ArmReg::Fpcr, true)?;
            active.guest_fpcr = Some(saved);
            self.lowerer.emit_mov_reg(TMP2, saved, OpWidth::W64)?;
            if let Some(mode) = env.rounding {
                self.lowerer
                    .emit_mov_imm(TMP, i64::from(mode), OpWidth::W64)?;
                // BFI X30, X17, #22, #2.
                self.insn(0xb36a_0400, TMP2, &[TMP]);
            }
            if env.denormals {
                let flush = (FPCR_FZ | FPCR_FIZ) as i64;
                self.lowerer.emit_mov_imm(TMP, flush, OpWidth::W64)?;
                self.insn(X_BIC, TMP2, &[TMP2, TMP]);
            }
            self.lowerer.emit_sysreg(TMP2, ArmReg::Fpcr, false)?;
        }
        self.env = Some(active);
        Ok(())
    }

    /// Return to the environment of the guest.
    pub(super) fn leave_env(&mut self) -> Result<(), LowerError> {
        let Some(active) = self.env.take() else {
            return Ok(());
        };
        if let Some(saved) = active.guest_fpcr {
            self.lowerer.emit_sysreg(saved, ArmReg::Fpcr, false)?;
            self.give_back(File::X, saved);
        }
        if let Some(saved) = active.guest_fpsr {
            self.lowerer.emit_sysreg(saved, ArmReg::Fpsr, false)?;
            self.give_back(File::X, saved);
        }
        Ok(())
    }

    /// Compare two values and set the status flags of the guest.
    pub(super) fn fp_flags(&mut self, flags: &FpFlags) -> Result<(), LowerError> {
        self.value(flags.left)?;
        self.value(flags.right)?;
        self.enter_env(flags.env)?;
        let left = self.pinned_value(flags.left)?;
        let right = self.pinned_value(flags.right)?;
        self.insn(flags.word, 0, &[left, right]);
        self.unpin(flags.left);
        self.unpin(flags.right);
        self.leave_env()?;
        self.release(flags.left);
        self.release(flags.right);
        self.lowerer
            .emit_x86_fp_flags(flags.needs_pf, flags.needs_af)
    }
}

/// `CSINC Wd, Wn, Wm, cond`.
fn csinc(d: u8, n: u8, m: u8, cond: u32) -> u32 {
    0x1a80_0400 | (u32::from(m) << 16) | (cond << 12) | (u32::from(n) << 5) | u32::from(d)
}

impl Aarch64Lowerer {
    /// Convert the result of `FCMP` to that of `COMISS`: CF is set for less and
    /// unordered, ZF for equal and unordered, PF for unordered.
    fn emit_x86_fp_flags(&mut self, needs_pf: bool, needs_af: bool) -> Result<(), LowerError> {
        const ZERO: u8 = 31;
        const NE: u32 = 1;
        const VS: u32 = 6;
        const VC: u32 = 7;
        const GE: u32 = 10;
        if needs_pf {
            // Three has even parity, one has not.
            self.emit_mov_imm(TMP, 3, OpWidth::W64)?;
            self.emit(csinc(PF_HOME, TMP, ZERO, VS));
        }
        if needs_af {
            self.emit_mov_imm(AF_HOME, 0, OpWidth::W64)?;
        }
        if self.x86_simd.settings.features.flagm2 {
            self.emit(0xd500_405f); // axflag
            self.emit(0xd500_401f); // cfinv
            return Ok(());
        }
        // X17 is equal or unordered, X30 is less or unordered.
        self.emit(csinc(TMP, ZERO, ZERO, NE));
        self.emit(csinc(TMP, TMP, ZERO, VC));
        self.emit(csinc(TMP2, ZERO, ZERO, GE));
        let registers = (u32::from(TMP) << 5) | u32::from(TMP2);
        self.emit(0x331f_0000 | registers); // bfi w30, w17, #1, #1
        let registers = (u32::from(TMP2) << 5) | u32::from(TMP2);
        self.emit(0x5303_0800 | registers); // lsl w30, w30, #29
        self.emit_sysreg(TMP2, ArmReg::Nzcv, false)
    }
}
