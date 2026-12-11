//! X86-64 guest bridge helpers on an AArch64 host (`Aarch64Lowerer`).
//!
//! Bridges x86 architectural semantics onto the AArch64 identity register map:
//! - Legacy x86 GPRs `RAX..R15` -> `X0..X15`
//! - XMM0..XMM15 -> `V0..V15` (via `rax_a64_enter_native_fp`)
//! - Width-aware `X86Lea` (W16 partial-register merge, W32 zero-extend, W64)
//! - Canonical x86 carry (`CF = borrow`) normalization after AArch64 `SUBS`
//!   (`Sub`/`Cmp`/`Neg`), enabling live-CF carry chains and unsigned branches
//!   (`JB`/`JAE`/`JBE`/`JA`) on ARM64 hosts.

use crate::smir::ir::types::{Address, Condition, OpWidth, VReg};
use crate::smir::lower::{Aarch64GuestRegs, LowerError};

use super::{A64_STATE_REG, Aarch64Lowerer};

impl Aarch64Lowerer {
    /// Enable x86 canonical carry-flag normalization (`CF = borrow` for
    /// `Sub`/`Cmp`/`Neg`, plus matching unsigned condition mapping).
    pub fn set_x86_canonical_cf(&mut self, enable: bool) {
        self.x86_canonical_cf = enable;
    }

    /// Invert PSTATE.C (`NZCV` bit 29) without disturbing N/Z/V or any GPR.
    /// Uses single-instruction `CFINV` when `FEAT_FLAGM` is available, or a
    /// push/pop-saved scratch `MRS`/`EOR`/`MSR` sequence otherwise.
    pub(crate) fn emit_invert_carry_flag(&mut self) -> Result<(), LowerError> {
        if self.flagm_available {
            self.emit(0xd500_401f); // cfinv
            return Ok(());
        }
        const S: u8 = 9;
        self.emit_push_scratch(S);
        self.emit_sysreg(S, crate::smir::ir::types::ArmReg::Nzcv, true)?;
        let (n, immr, imms) = Self::logical_bitmask_imm(1i64 << 29, OpWidth::W64)?;
        self.emit_logic_imm(S, S, 0b10, n, immr, imms, OpWidth::W64)?;
        self.emit_sysreg(S, crate::smir::ir::types::ArmReg::Nzcv, false)?;
        self.emit_pop_scratch(S);
        Ok(())
    }

    /// Lower width-aware `OpKind::X86Lea { dst, addr, width }` on an AArch64 host:
    /// - W16 merges the low 16 bits preserving upper 48 bits of `dst`;
    /// - W32 zero-extends the 32-bit effective address to 64 bits;
    /// - W64 writes full 64 bits.
    pub(crate) fn lower_x86_lea(
        &mut self,
        dst: VReg,
        addr: &Address,
        width: OpWidth,
        guest_pc: u64,
    ) -> Result<(), LowerError> {
        if !matches!(width, OpWidth::W16 | OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 X86Lea width {width:?}"),
            });
        }
        let dst_phys = Self::dst_gpr_arm_or_x86(dst)?;
        if width == OpWidth::W16 {
            let scratch = Self::scratch_regs(&[dst_phys], 1)?[0];
            self.emit_push_scratch(scratch);
            self.lower_lea(
                VReg::Arch(crate::smir::ir::types::ArchReg::Arm(
                    crate::smir::ir::types::ArmReg::X(scratch),
                )),
                addr,
                guest_pc,
            )?;
            // BFM Xd, Xn, #0, #15 -> inserts low 16 bits of scratch into dst_phys[15:0].
            self.emit_bitfield(dst_phys, scratch, 0b01, 0, 15, OpWidth::W64)?;
            self.emit_pop_scratch(scratch);
            return Ok(());
        }

        self.lower_lea(dst, addr, guest_pc)?;
        if width == OpWidth::W32 {
            self.emit_mov_reg(dst_phys, dst_phys, OpWidth::W32)?;
        }
        Ok(())
    }

    /// Map a SMIR [`Condition`] to its AArch64 4-bit condition code when
    /// `x86_canonical_cf` is active (where PSTATE.C == x86 CF, i.e., `1 = borrow`
    /// instead of AArch64's `1 = no-borrow`).
    ///
    /// Notice:
    /// - `Ult` (x86 `JB`/`JC`: `CF == 1`) -> AArch64 `CS`/`HS` (`0b0010`, `C == 1`)!
    /// - `Uge` (x86 `JAE`/`JNC`: `CF == 0`) -> AArch64 `CC`/`LO` (`0b0011`, `C == 0`)!
    /// - `Ugt` (x86 `JA`: `CF == 0 && ZF == 0`): standard AArch64 `HI` tests `C == 1 && Z == 0`,
    ///   so `Ugt`/`Ule` cannot use a single `B.HI`/`B.LS` when `C` is inverted; those
    ///   return `None` so callers emit an exact 2-condition sequence or invert C.
    pub(crate) fn x86_canonical_cf_cond(cond: Condition) -> Option<u32> {
        match cond {
            Condition::Ult => Some(0b0010), // C == 1 (x86 CF == 1)
            Condition::Uge => Some(0b0011), // C == 0 (x86 CF == 0)
            Condition::Ugt | Condition::Ule => None,
            _ => Self::arm_cond_code(cond).ok(),
        }
    }

    /// Resolve a guest [`Condition`] into a single AArch64 4-bit condition code,
    /// respecting `self.x86_canonical_cf`. Returns `None` only for `Ugt`/`Ule`
    /// under `x86_canonical_cf` (which require a 2-flag check).
    pub(crate) fn guest_cond_code_opt(&self, cond: Condition) -> Result<Option<u32>, LowerError> {
        if self.x86_canonical_cf {
            match cond {
                Condition::Ugt | Condition::Ule => Ok(None),
                Condition::Ult => Ok(Some(0b0010)),
                Condition::Uge => Ok(Some(0b0011)),
                _ => Self::arm_cond_code(cond).map(Some),
            }
        } else {
            Self::arm_cond_code(cond).map(Some)
        }
    }

    /// Emit a conditional branch that skips to the returned patch site(s) when
    /// `cond` is FALSE, supporting `Ugt`/`Ule` under `x86_canonical_cf`.
    pub(crate) fn emit_skip_if_cond_false(
        &mut self,
        cond: Condition,
    ) -> Result<Vec<(usize, u32)>, LowerError> {
        if let Some(code) = self.guest_cond_code_opt(cond)? {
            let inv = (code ^ 1) & 0xf;
            let off = self.code.position();
            self.emit(0x5400_0000 | inv);
            return Ok(vec![(off, inv)]);
        }
        // Only Ugt / Ule with x86_canonical_cf reach here (C = x86 CF, Z = x86 ZF).
        match cond {
            Condition::Ugt => {
                // Skip if !(C == 0 && Z == 0), i.e. if Z == 1 (EQ) or C == 1 (CS).
                let eq_skip = self.code.position();
                self.emit(0x5400_0000 | 0b0000); // B.EQ skip
                let cs_skip = self.code.position();
                self.emit(0x5400_0000 | 0b0010); // B.CS skip
                Ok(vec![(eq_skip, 0b0000), (cs_skip, 0b0010)])
            }
            Condition::Ule => {
                // Execute body if Z == 1 || C == 1; skip if Z == 0 && C == 0.
                let eq_run = self.code.position();
                self.emit(0x5400_0000 | 0b0000); // B.EQ body
                let cc_skip = self.code.position();
                self.emit(0x5400_0000 | 0b0011); // B.CC skip
                self.patch_cond_branch_to_current(eq_run, 0b0000)?;
                Ok(vec![(cc_skip, 0b0011)])
            }
            _ => unreachable!(),
        }
    }

    /// Load x86 guest `FS` or `GS` base from `Aarch64GuestRegs` into `dst_phys`.
    pub(crate) fn emit_load_x86_seg_base(&mut self, dst_phys: u8, is_gs: bool) {
        let off = if is_gs {
            Aarch64GuestRegs::X86_GS_BASE_OFFSET
        } else {
            Aarch64GuestRegs::X86_FS_BASE_OFFSET
        };
        self.emit_ldst_unsigned(dst_phys, A64_STATE_REG, 3, 0b01, (off as u32) / 8);
    }
}
