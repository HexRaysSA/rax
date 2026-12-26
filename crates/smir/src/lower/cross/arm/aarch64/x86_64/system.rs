//! NZCV, FPCR and FPSR as system registers, barriers and pointer authentication.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::ops::OpKind;
use crate::ir::types::{ArchReg, ArmReg, FenceKind, OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::x86_64::X86Cond;

use super::{
    A64_FPCR_OFFSET, A64_FPSR_OFFSET, A64_NZCV_OFFSET, ACC, ADDR, Aarch64X86_64Lowerer, B0, HI,
    RHS, STATE,
};

const SYSREG_NZCV: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (2 << 3);
const SYSREG_FPCR: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (4 << 3);
const SYSREG_FPSR: u32 = SYSREG_FPCR | 1;

/// Slot and implemented bits of a system register.
fn system_register(reg: u32) -> Result<(i32, i64), LowerError> {
    match reg {
        SYSREG_NZCV => Ok((A64_NZCV_OFFSET, 0xf000_0000)),
        SYSREG_FPCR => Ok((A64_FPCR_OFFSET, 0x07ff_9f00)),
        SYSREG_FPSR => Ok((A64_FPSR_OFFSET, 0xf800_009f)),
        _ => Err(LowerError::UnsupportedOp {
            op: format!("AArch64 sysreg {reg:#06x}"),
        }),
    }
}

/// Whether the inline code for `kind` changes FPCR.
pub(super) fn writes_fpcr(kind: &OpKind) -> bool {
    const FPCR: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Fpcr));
    matches!(
        kind,
        OpKind::WriteSysReg {
            reg: SYSREG_FPCR,
            ..
        }
    ) || kind.dests().contains(&FPCR)
}

/// Whether x86-64 needs an instruction for the barrier. Its memory model only
/// lets a load pass an earlier store to another address, and callbacks see the
/// results of all instructions before them.
fn needs_instruction(kind: FenceKind) -> bool {
    match kind {
        FenceKind::LoadLoad | FenceKind::LoadStore | FenceKind::StoreStore | FenceKind::ISync => {
            false
        }
        FenceKind::StoreLoad
        | FenceKind::Full
        | FenceKind::DSync
        | FenceKind::InstructionSerialize => true,
    }
}

impl Aarch64X86_64Lowerer {
    pub(super) fn lower_fence(&mut self, kind: FenceKind) {
        if needs_instruction(kind) {
            // LOCK OR dword [RSP], 0. Every locked instruction is a full barrier
            // for ordinary memory, and faster than MFENCE.
            self.code.emit_bytes(&[0xF0, 0x83, 0x0C, 0x24, 0x00]);
        }
    }

    pub(super) fn lower_read_sysreg(&mut self, dst: VReg, reg: u32) -> Result<(), LowerError> {
        let (slot, mask) = system_register(reg)?;
        if reg == SYSREG_FPSR {
            self.emit_synchronize_fpsr();
        }
        let work = self.dst_gpr(dst, ACC);
        if reg == SYSREG_NZCV {
            self.emit_load_nzcv(work);
            return self.write_gpr(dst, work);
        }
        let mut e = self.asm();
        e.emit_mov_rm(work, STATE, slot, OpWidth::W32);
        e.emit_and_ri(work, i64::from(mask as i32), OpWidth::W32);
        self.write_gpr(dst, work)
    }

    pub(super) fn lower_write_sysreg(&mut self, reg: u32, src: VReg) -> Result<(), LowerError> {
        let (slot, mask) = system_register(reg)?;
        if reg == SYSREG_FPSR {
            // Drops the exceptions that MXCSR has recorded.
            self.emit_synchronize_fpsr();
        }
        self.load_vreg_to(src, ACC, OpWidth::W64)?;
        self.asm()
            .emit_and_ri(ACC, i64::from(mask as i32), OpWidth::W32);
        if reg == SYSREG_NZCV {
            self.emit_store_nzcv(ACC);
        } else {
            self.asm().emit_mov_mr(STATE, slot, ACC, OpWidth::W32);
        }
        Ok(())
    }

    /// Call `pauth_fn(STATE, phase, raw, pc, features) -> ok`, which reads and
    /// writes the guest registers in the guest state. After a failure the guest
    /// state holds the error and the PC.
    pub(super) fn lower_pauth_helper(
        &mut self,
        phase: u64,
        raw: u32,
        pc: u64,
        features: u64,
    ) -> Result<(), LowerError> {
        if !self.pauth_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 PAuth scoped helper ABI is disabled".into(),
            });
        }
        {
            let mut e = self.asm();
            e.emit_mov_rm(ACC, STATE, Aarch64GuestRegs::PAUTH_FN_OFFSET, OpWidth::W64);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
        }
        let absent = self.emit_jcc_placeholder(X86Cond::E);
        let live = self.homes.live_temporaries(self.operation);
        self.emit_spill_temporaries(&live)?;
        self.emit_publish_guest_state();
        for (register, value) in [
            (ADDR, phase),
            (HI, u64::from(raw)),
            (RHS, pc),
            (B0, features),
        ] {
            self.emit_mov_imm(register, value as i64, OpWidth::W64);
        }
        self.asm()
            .emit_mov_rm(ACC, STATE, Aarch64GuestRegs::PAUTH_FN_OFFSET, OpWidth::W64);
        self.emit_state_helper_call(ACC, false);
        self.emit_reload_guest_state();
        self.emit_reload_temporaries(&live)?;
        self.asm().emit_test_rr(ACC, ACC, OpWidth::W64);
        let failed = self.emit_jcc_placeholder(X86Cond::E);
        self.emit_cold_path(vec![failed], |s| {
            s.emit_epilogue();
            Ok(())
        });
        self.emit_cold_path(vec![absent], move |s| {
            s.emit_leave_without_reason(pc);
            Ok(())
        });
        Ok(())
    }

    /// Leave at `pc` with a valid exit record and the reason that the guest
    /// state already holds.
    fn emit_leave_without_reason(&mut self, pc: u64) {
        self.emit_mov_imm(ACC, pc as i64, OpWidth::W64);
        let mut e = self.asm();
        e.emit_mov_mr(STATE, super::A64_PC_OFFSET, ACC, OpWidth::W64);
        e.emit_mov_rm(
            ACC,
            STATE,
            Aarch64GuestRegs::EXIT_FLAGS_OFFSET,
            OpWidth::W64,
        );
        e.emit_or_ri(ACC, Aarch64GuestRegs::EXIT_VALID as i64, OpWidth::W64);
        e.emit_mov_mr(
            STATE,
            Aarch64GuestRegs::EXIT_FLAGS_OFFSET,
            ACC,
            OpWidth::W64,
        );
        self.emit_epilogue();
    }
}
