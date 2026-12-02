//! Prologue/epilogue, block, and terminator lowering

use crate::smir::lower::x86_64::*;
use std::collections::HashMap;

use crate::smir::ir::flags::{FlagSet, FlagUpdate};
use crate::smir::ir::ops::{
    OpKind, SmirOp, X86AdxKind, X86AluEncoding, X86BlsKind, X86CacheControlKind, X86CountKind,
    X86OpHint, X86RepMode, X86SsePrefix, X86StringKind, X86VecAlign, X86VecMap, X86X87ControlKind,
};
use crate::smir::ir::types::{
    Address, ArchReg, BlockId, Condition, DispSize, FenceKind, FpRoundMode, GuestAddr, MemWidth,
    OpWidth, ShiftOp, SignExtend, SrcOperand, VLaneOp, VReg, VecCmpCond, VecElementType,
    VecUnaryOp, VecWidth, X86Reg,
};
use crate::smir::ir::{CallTarget, SmirBlock, SmirFunction, Terminator, x86_native_replay_spans};

use crate::smir::lower::regalloc::{PhysReg, RegAlloc, RegLocation};
use crate::smir::lower::{
    CodeBuffer, LowerError, LowerResult, RelocKind, RelocTarget, Relocation, SmirLowerer,
    X86_GUEST_APX_ENABLED_OFFSET, X86_GUEST_CALL_FN_OFFSET, X86_GUEST_CPL_OFFSET,
    X86_GUEST_CR0_OFFSET, X86_GUEST_CR4_OFFSET, X86_GUEST_CTX_OFFSET, X86_GUEST_EXIT_PC_OFFSET,
    X86_GUEST_FS_BASE_OFFSET, X86_GUEST_GS_BASE_OFFSET, X86_GUEST_K_OFFSET,
    X86_GUEST_LOAD_FN_OFFSET, X86_GUEST_MXCSR_OFFSET, X86_GUEST_PAIR_LOAD_FN_OFFSET,
    X86_GUEST_PAIR_STORE_FN_OFFSET, X86_GUEST_RFLAGS_OFFSET, X86_GUEST_STORE_FN_OFFSET,
    X86_GUEST_TSC_AUX_OFFSET, X86_GUEST_VEC_LOAD_FN_OFFSET, X86_GUEST_VEC_STORE_FN_OFFSET,
    X86_GUEST_X87_TAG_WORD_OFFSET, X86_GUEST_XCR0_OFFSET, X86_GUEST_XGETBV1_OFFSET,
    X86_HOST_MXCSR_OFFSET, X86_STATE_PTR_AT_RBP,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PhiLoc {
    Loc(RegLocation),
    Mask(u8),
    StateMask(u8),
    StateGpr(u8),
    StateVec(u8, VecWidth),
}

impl X86_64Lowerer {
    /// Emit function prologue
    pub(crate) fn emit_prologue(&mut self) {
        let mut emitter = X86Emitter::new(&mut self.code);

        // PUSH RBP
        emitter.emit_push(PhysReg::Rbp);

        // MOV RBP, RSP
        emitter.emit_mov_rr(PhysReg::Rbp, PhysReg::Rsp, OpWidth::W64);

        // Save callee-saved registers
        for &reg in self.regalloc.callee_saved_used() {
            emitter.emit_push(reg);
        }

        // Allocate stack space for spills
        let frame_size = self.regalloc.frame_size();
        if frame_size > 0 {
            emitter.emit_sub_ri(PhysReg::Rsp, frame_size as i64, OpWidth::W64);
        }
    }

    /// Emit function epilogue
    pub(crate) fn emit_epilogue(&mut self) {
        self.emit_epilogue_with_ret(None);
    }

    pub(crate) fn emit_epilogue_with_ret(&mut self, ret_imm: Option<u16>) {
        // Deallocate the frame with `lea rsp, [rsp + frame]` rather than
        // `mov rsp, rbp`. The block body is guest-controlled and owns all GPRs,
        // so it can overwrite RBP (`mov rbp, imm`, `lea rbp, ...`); restoring
        // RSP from RBP would let the guest pivot the host stack and hijack the
        // `ret`. The frame-size LEA is also flag-preserving (unlike `add`), and
        // it mirrors the prologue's `lea rsp, [rsp - frame]`. The frame size is
        // not final yet, so emit a forced-disp32 placeholder and record it for
        // backpatching once lowering completes.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea_disp(PhysReg::Rsp, PhysReg::Rsp, 0, DispSize::Disp32);
        }
        // The disp32 is the final 4 bytes of the LEA just emitted.
        self.epilogue_stack_patches.push(self.code.position() - 4);

        let mut emitter = X86Emitter::new(&mut self.code);

        // NOTE: callee-saved guest registers are intentionally NOT restored
        // here. A lowered block owns all GPRs (identity-mapped guest state), and
        // the `enter_native` shim preserves the HOST's callee-saved registers.
        // Restoring them here would clobber guest writes to RBX/R12-R15 — the
        // hazard the native differential exposes.

        // POP RBP
        emitter.emit_pop(PhysReg::Rbp);

        // RET
        if let Some(imm) = ret_imm {
            if imm == 0 {
                emitter.emit_ret();
            } else {
                emitter.emit_ret_imm16(imm);
            }
        } else {
            emitter.emit_ret();
        }
    }

    fn emit_phi_state_scalar_copy(&mut self, dst: PhiLoc, src: PhiLoc) -> Result<(), LowerError> {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(PhysReg::Rax);
            e.emit_push(PhysReg::Rcx);
            e.emit_mov_rm(
                PhysReg::Rcx,
                PhysReg::Rbp,
                X86_STATE_PTR_AT_RBP,
                OpWidth::W64,
            );
            match src {
                PhiLoc::StateGpr(5) => {
                    e.emit_mov_rm(PhysReg::Rax, PhysReg::Rbp, 0, OpWidth::W64);
                }
                PhiLoc::StateGpr(s) => {
                    e.emit_mov_rm(PhysReg::Rax, PhysReg::Rcx, i32::from(s) * 8, OpWidth::W64);
                }
                PhiLoc::StateMask(s) => {
                    e.emit_mov_rm(
                        PhysReg::Rax,
                        PhysReg::Rcx,
                        X86_GUEST_K_OFFSET + i32::from(s) * 8,
                        OpWidth::W64,
                    );
                }
                PhiLoc::Loc(RegLocation::Stack(off)) => {
                    e.emit_mov_rm(PhysReg::Rax, PhysReg::Rbp, off, OpWidth::W64);
                }
                PhiLoc::Loc(RegLocation::Constant(val)) => {
                    if i32::try_from(val).is_ok() {
                        e.emit_mov_ri(PhysReg::Rax, val, OpWidth::W64);
                    } else {
                        e.emit_mov_ri_imm64(PhysReg::Rax, val);
                    }
                }
                PhiLoc::Loc(RegLocation::Register(PhysReg::Rax)) => {
                    e.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 8, OpWidth::W64);
                }
                PhiLoc::Loc(RegLocation::Register(PhysReg::Rcx)) => {
                    e.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 0, OpWidth::W64);
                }
                PhiLoc::Loc(RegLocation::Register(r)) if !r.is_vec() && !r.is_mmx() => {
                    e.emit_mov_rr(PhysReg::Rax, r, OpWidth::W64);
                }
                other => {
                    return Err(LowerError::InvalidOperand {
                        op: "state-backed phi copy".to_string(),
                        operand: format!("unsupported source {other:?}"),
                    });
                }
            }
            match dst {
                PhiLoc::StateGpr(d) => {
                    e.emit_mov_mr(PhysReg::Rcx, i32::from(d) * 8, PhysReg::Rax, OpWidth::W64);
                    if d == 5 {
                        e.emit_mov_mr(PhysReg::Rbp, 0, PhysReg::Rax, OpWidth::W64);
                    }
                }
                PhiLoc::StateMask(d) => {
                    e.emit_mov_mr(
                        PhysReg::Rcx,
                        X86_GUEST_K_OFFSET + i32::from(d) * 8,
                        PhysReg::Rax,
                        OpWidth::W64,
                    );
                }
                PhiLoc::Loc(RegLocation::Stack(off)) => {
                    e.emit_mov_mr(PhysReg::Rbp, off, PhysReg::Rax, OpWidth::W64);
                }
                PhiLoc::Loc(RegLocation::Register(PhysReg::Rax)) => {
                    e.emit_mov_mr(PhysReg::Rsp, 8, PhysReg::Rax, OpWidth::W64);
                }
                PhiLoc::Loc(RegLocation::Register(PhysReg::Rcx)) => {
                    e.emit_mov_mr(PhysReg::Rsp, 0, PhysReg::Rax, OpWidth::W64);
                }
                PhiLoc::Loc(RegLocation::Register(r)) if !r.is_vec() && !r.is_mmx() => {
                    e.emit_mov_rr(r, PhysReg::Rax, OpWidth::W64);
                }
                other => {
                    return Err(LowerError::InvalidOperand {
                        op: "state-backed phi copy".to_string(),
                        operand: format!("unsupported destination {other:?}"),
                    });
                }
            }
            e.emit_pop(PhysReg::Rcx);
            e.emit_pop(PhysReg::Rax);
        }
        Ok(())
    }

    fn emit_phi_state_vec_copy(
        &mut self,
        dst: PhiLoc,
        src: PhiLoc,
        width: VecWidth,
    ) -> Result<(), LowerError> {
        let qwords = (width.bytes() / 8) as i32;
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_push(PhysReg::Rax);
        e.emit_push(PhysReg::Rcx);
        e.emit_mov_rm(
            PhysReg::Rcx,
            PhysReg::Rbp,
            X86_STATE_PTR_AT_RBP,
            OpWidth::W64,
        );
        for q in 0..qwords {
            match src {
                PhiLoc::StateVec(s, _) => {
                    e.emit_mov_rm(
                        PhysReg::Rax,
                        PhysReg::Rcx,
                        X86_GUEST_ZMM_OFFSET + i32::from(s) * 64 + q * 8,
                        OpWidth::W64,
                    );
                }
                PhiLoc::Loc(RegLocation::Stack(off)) => {
                    e.emit_mov_rm(PhysReg::Rax, PhysReg::Rbp, off + q * 8, OpWidth::W64);
                }
                other => {
                    return Err(LowerError::InvalidOperand {
                        op: "state-backed vector phi copy".to_string(),
                        operand: format!("unsupported source {other:?}"),
                    });
                }
            }
            match dst {
                PhiLoc::StateVec(d, _) => {
                    e.emit_mov_mr(
                        PhysReg::Rcx,
                        X86_GUEST_ZMM_OFFSET + i32::from(d) * 64 + q * 8,
                        PhysReg::Rax,
                        OpWidth::W64,
                    );
                }
                PhiLoc::Loc(RegLocation::Stack(off)) => {
                    e.emit_mov_mr(PhysReg::Rbp, off + q * 8, PhysReg::Rax, OpWidth::W64);
                }
                other => {
                    return Err(LowerError::InvalidOperand {
                        op: "state-backed vector phi copy".to_string(),
                        operand: format!("unsupported destination {other:?}"),
                    });
                }
            }
        }
        e.emit_pop(PhysReg::Rcx);
        e.emit_pop(PhysReg::Rax);
        Ok(())
    }

    /// Copy a value between arbitrary phi locations (GPR, state-backed GPR,
    /// stack, constant, MMX, XMM/YMM/ZMM, or AVX-512 / software opmask K0..K7)
    /// without modifying RFLAGS or clobbering any live register.
    fn emit_phi_loc_copy(&mut self, dst: PhiLoc, src: PhiLoc) -> Result<(), LowerError> {
        if dst == src {
            return Ok(());
        }
        match (dst, src) {
            (PhiLoc::Mask(d), PhiLoc::Mask(s)) => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_kmovq_rr(d, s);
                Ok(())
            }
            (PhiLoc::Mask(d), PhiLoc::Loc(RegLocation::Stack(off))) => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_kmovq_rm_disp(d, PhysReg::Rbp, off, DispSize::Auto);
                Ok(())
            }
            (PhiLoc::Loc(RegLocation::Stack(off)), PhiLoc::Mask(s)) => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_kmovq_mr_disp(PhysReg::Rbp, off, DispSize::Auto, s);
                Ok(())
            }
            (PhiLoc::StateMask(_), PhiLoc::StateMask(_))
            | (PhiLoc::StateMask(_), PhiLoc::Loc(RegLocation::Stack(_)))
            | (PhiLoc::Loc(RegLocation::Stack(_)), PhiLoc::StateMask(_))
            | (PhiLoc::StateGpr(_), PhiLoc::StateGpr(_))
            | (PhiLoc::StateGpr(_), PhiLoc::Loc(_))
            | (PhiLoc::Loc(_), PhiLoc::StateGpr(_)) => self.emit_phi_state_scalar_copy(dst, src),
            (PhiLoc::StateVec(_, dw), PhiLoc::StateVec(_, sw)) if dw == sw => {
                self.emit_phi_state_vec_copy(dst, src, dw)
            }
            (PhiLoc::StateVec(_, w), PhiLoc::Loc(RegLocation::Stack(_)))
            | (PhiLoc::Loc(RegLocation::Stack(_)), PhiLoc::StateVec(_, w)) => {
                self.emit_phi_state_vec_copy(dst, src, w)
            }
            (PhiLoc::Loc(d), PhiLoc::Loc(s)) => self.emit_loc_copy(d, s),
            (d, s) => Err(LowerError::InvalidOperand {
                op: "phi copy".to_string(),
                operand: format!("{d:?} <- {s:?}"),
            }),
        }
    }

    /// Copy a 64-bit GPR or vector/MMX value between `RegLocation`s without
    /// modifying RFLAGS or clobbering any live register.
    fn emit_loc_copy(&mut self, dst: RegLocation, src: RegLocation) -> Result<(), LowerError> {
        if dst == src {
            return Ok(());
        }
        match (dst, src) {
            (RegLocation::Register(PhysReg::Xmm(dn)), RegLocation::Register(PhysReg::Xmm(sn))) => {
                let d = PhysReg::Xmm(dn);
                let s = PhysReg::Xmm(sn);
                let mut e = X86Emitter::new(&mut self.code);
                if dn >= 16 || sn >= 16 {
                    e.emit_evex_vmovdqu64_rr(VecWidth::V128, d, s);
                } else {
                    e.emit_sse_mov_rr(Some(0xF3), 0x6F, d, s);
                }
            }
            (RegLocation::Register(PhysReg::Ymm(dn)), RegLocation::Register(PhysReg::Ymm(sn))) => {
                let d = PhysReg::Ymm(dn);
                let s = PhysReg::Ymm(sn);
                let mut e = X86Emitter::new(&mut self.code);
                if dn >= 16 || sn >= 16 {
                    e.emit_evex_vmovdqu64_rr(VecWidth::V256, d, s);
                } else {
                    e.emit_vex_prefix(
                        X86VecMap::Map0F,
                        X86SsePrefix::Rep,
                        VecWidth::V256,
                        false,
                        d.vec_ext(),
                        0,
                        s.vec_ext(),
                        0,
                    );
                    e.code.emit_u8(0x6F);
                    e.emit_modrm_rr(d, s);
                }
            }
            (RegLocation::Register(PhysReg::Zmm(dn)), RegLocation::Register(PhysReg::Zmm(sn))) => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_evex_vmovdqu64_rr(VecWidth::V512, PhysReg::Zmm(dn), PhysReg::Zmm(sn));
            }
            (RegLocation::Register(PhysReg::Mm(dn)), RegLocation::Register(PhysReg::Mm(sn))) => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mmx_movq_rr(PhysReg::Mm(dn), PhysReg::Mm(sn));
            }
            (RegLocation::Register(PhysReg::Xmm(dn)), RegLocation::Stack(off)) => {
                let d = PhysReg::Xmm(dn);
                let mut e = X86Emitter::new(&mut self.code);
                if dn >= 16 {
                    e.emit_evex_vmovdqu64_rm_disp32(VecWidth::V128, d, PhysReg::Rbp, off);
                } else {
                    e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, d, PhysReg::Rbp, off, DispSize::Auto);
                }
            }
            (RegLocation::Stack(off), RegLocation::Register(PhysReg::Xmm(sn))) => {
                let s = PhysReg::Xmm(sn);
                let mut e = X86Emitter::new(&mut self.code);
                if sn >= 16 {
                    e.emit_evex_vmovdqu64_mr_disp32(VecWidth::V128, PhysReg::Rbp, off, s);
                } else {
                    e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, s, PhysReg::Rbp, off, DispSize::Auto);
                }
            }
            (RegLocation::Register(PhysReg::Ymm(dn)), RegLocation::Stack(off)) => {
                let d = PhysReg::Ymm(dn);
                let mut e = X86Emitter::new(&mut self.code);
                if dn >= 16 {
                    e.emit_evex_vmovdqu64_rm_disp32(VecWidth::V256, d, PhysReg::Rbp, off);
                } else {
                    e.emit_vex_rm_disp(
                        X86VecMap::Map0F,
                        X86SsePrefix::Rep,
                        VecWidth::V256,
                        false,
                        0x6F,
                        d,
                        0,
                        PhysReg::Rbp,
                        off,
                        DispSize::Auto,
                    );
                }
            }
            (RegLocation::Stack(off), RegLocation::Register(PhysReg::Ymm(sn))) => {
                let s = PhysReg::Ymm(sn);
                let mut e = X86Emitter::new(&mut self.code);
                if sn >= 16 {
                    e.emit_evex_vmovdqu64_mr_disp32(VecWidth::V256, PhysReg::Rbp, off, s);
                } else {
                    e.emit_vex_rm_disp(
                        X86VecMap::Map0F,
                        X86SsePrefix::Rep,
                        VecWidth::V256,
                        false,
                        0x7F,
                        s,
                        0,
                        PhysReg::Rbp,
                        off,
                        DispSize::Auto,
                    );
                }
            }
            (RegLocation::Register(PhysReg::Zmm(dn)), RegLocation::Stack(off)) => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_evex_vmovdqu64_rm_disp32(
                    VecWidth::V512,
                    PhysReg::Zmm(dn),
                    PhysReg::Rbp,
                    off,
                );
            }
            (RegLocation::Stack(off), RegLocation::Register(PhysReg::Zmm(sn))) => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_evex_vmovdqu64_mr_disp32(
                    VecWidth::V512,
                    PhysReg::Rbp,
                    off,
                    PhysReg::Zmm(sn),
                );
            }
            (RegLocation::Register(PhysReg::Mm(dn)), RegLocation::Stack(off)) => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mmx_movq_rm_disp(PhysReg::Mm(dn), PhysReg::Rbp, off, DispSize::Auto);
            }
            (RegLocation::Stack(off), RegLocation::Register(PhysReg::Mm(sn))) => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mmx_movq_mr_disp(PhysReg::Rbp, off, DispSize::Auto, PhysReg::Mm(sn));
            }
            (RegLocation::Register(d), RegLocation::Register(s))
                if !d.is_vec() && !d.is_mmx() && !s.is_vec() && !s.is_mmx() =>
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(d, s, OpWidth::W64);
            }
            (RegLocation::Register(d), RegLocation::Stack(off)) if !d.is_vec() && !d.is_mmx() => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(d, PhysReg::Rbp, off, OpWidth::W64);
            }
            (RegLocation::Register(d), RegLocation::Constant(val))
                if !d.is_vec() && !d.is_mmx() =>
            {
                let mut e = X86Emitter::new(&mut self.code);
                if i32::try_from(val).is_ok() {
                    e.emit_mov_ri(d, val, OpWidth::W64);
                } else {
                    e.emit_mov_ri_imm64(d, val);
                }
            }
            (RegLocation::Stack(off), RegLocation::Register(s)) if !s.is_vec() && !s.is_mmx() => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_mr(PhysReg::Rbp, off, s, OpWidth::W64);
            }
            (RegLocation::Stack(dst_off), RegLocation::Stack(src_off)) => {
                if let Some(tmp) = self.regalloc.try_alloc_temp_excluding(&self.op_locked_regs) {
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_mov_rm(tmp, PhysReg::Rbp, src_off, OpWidth::W64);
                        e.emit_mov_mr(PhysReg::Rbp, dst_off, tmp, OpWidth::W64);
                    }
                    self.regalloc.free_temp(tmp);
                } else {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_push(PhysReg::Rax);
                    e.emit_mov_rm(PhysReg::Rax, PhysReg::Rbp, src_off, OpWidth::W64);
                    e.emit_mov_mr(PhysReg::Rbp, dst_off, PhysReg::Rax, OpWidth::W64);
                    e.emit_pop(PhysReg::Rax);
                }
            }
            (RegLocation::Stack(dst_off), RegLocation::Constant(val)) => {
                if let Some(tmp) = self.regalloc.try_alloc_temp_excluding(&self.op_locked_regs) {
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        if i32::try_from(val).is_ok() {
                            e.emit_mov_ri(tmp, val, OpWidth::W64);
                        } else {
                            e.emit_mov_ri_imm64(tmp, val);
                        }
                        e.emit_mov_mr(PhysReg::Rbp, dst_off, tmp, OpWidth::W64);
                    }
                    self.regalloc.free_temp(tmp);
                } else {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_push(PhysReg::Rax);
                    if i32::try_from(val).is_ok() {
                        e.emit_mov_ri(PhysReg::Rax, val, OpWidth::W64);
                    } else {
                        e.emit_mov_ri_imm64(PhysReg::Rax, val);
                    }
                    e.emit_mov_mr(PhysReg::Rbp, dst_off, PhysReg::Rax, OpWidth::W64);
                    e.emit_pop(PhysReg::Rax);
                }
            }
            (dst_loc, src_loc) => {
                return Err(LowerError::InvalidOperand {
                    op: "phi copy".to_string(),
                    operand: format!("{dst_loc:?} <- {src_loc:?}"),
                });
            }
        }
        Ok(())
    }

    fn resolve_phi_loc(&mut self, vreg: VReg) -> Result<PhiLoc, LowerError> {
        if let VReg::Arch(ArchReg::X86(X86Reg::K(k))) = vreg {
            if k < 8 {
                return Ok(if self.software_opmask_state {
                    PhiLoc::StateMask(k)
                } else {
                    PhiLoc::Mask(k)
                });
            }
            return Err(LowerError::InvalidOperand {
                op: "PhiNode".to_string(),
                operand: format!("invalid opmask k{k}"),
            });
        }
        if x86_state_backed_arch_gpr(&vreg) {
            if let Some(idx) = Self::x86_gpr_index(vreg) {
                return Ok(PhiLoc::StateGpr(idx));
            }
        }
        if self.avx10_sw_bridge_enabled && !self.host_vector_caps.avx512f {
            match vreg {
                VReg::Arch(ArchReg::X86(X86Reg::Zmm(n))) if n < 32 => {
                    return Ok(PhiLoc::StateVec(n, VecWidth::V512));
                }
                VReg::Arch(ArchReg::X86(X86Reg::Ymm(n)))
                    if n < 32 && (n >= 16 || self.sse_xmm16_vector_state) =>
                {
                    return Ok(PhiLoc::StateVec(n, VecWidth::V256));
                }
                VReg::Arch(ArchReg::X86(X86Reg::Xmm(n))) if (16..32).contains(&n) => {
                    return Ok(PhiLoc::StateVec(n, VecWidth::V128));
                }
                _ => {}
            }
        }
        Ok(PhiLoc::Loc(self.regalloc.alloc_vreg(vreg)?))
    }

    pub(super) fn target_has_phis(&self, target: BlockId) -> bool {
        self.block_phis
            .get(&target)
            .is_some_and(|phis| !phis.is_empty())
    }

    /// Emit parallel phi-node edge copies along CFG edge `source -> target`.
    /// Preserves RFLAGS and handles register/vector/opmask/stack cycles cleanly.
    pub(crate) fn emit_phi_edge_copies(
        &mut self,
        source: BlockId,
        target: BlockId,
    ) -> Result<(), LowerError> {
        let Some(phis) = self.block_phis.get(&target).cloned() else {
            return Ok(());
        };
        if phis.is_empty() {
            return Ok(());
        }

        let mut moves: Vec<(PhiLoc, PhiLoc)> = Vec::with_capacity(phis.len());
        for phi in &phis {
            let Some(&(_, src_vreg)) = phi.sources.iter().find(|&&(pred, _)| pred == source) else {
                return Err(LowerError::InvalidOperand {
                    op: "PhiNode".to_string(),
                    operand: format!(
                        "block {:?} phi {:?} missing incoming edge from {:?}",
                        target, phi.dst, source
                    ),
                });
            };
            let dst_loc = self.resolve_phi_loc(phi.dst)?;
            if !matches!(dst_loc, PhiLoc::StateGpr(_)) {
                Self::ensure_native_stack_dst_safe(phi.dst)?;
            }
            let src_loc = self.resolve_phi_loc(src_vreg)?;
            if dst_loc != src_loc {
                moves.push((dst_loc, src_loc));
            }
        }

        // Parallel move scheduling with cycle-breaking via a dedicated stack slot
        // (8-byte for GPR/opmask cycles, 64-byte for vector/MMX cycles).
        while !moves.is_empty() {
            let ready = moves
                .iter()
                .position(|&(dst, _)| !moves.iter().any(|&(_, s)| s == dst));
            if let Some(pos) = ready {
                let (dst, src) = moves.remove(pos);
                self.emit_phi_loc_copy(dst, src)?;
            } else {
                // Every remaining move is part of a cycle: save moves[0].0 into
                // the lazy phi scratch slot and redirect all reads of moves[0].0.
                let cycle_loc = moves[0].0;
                let scratch_slot = match cycle_loc {
                    PhiLoc::StateVec(_, _) => self.regalloc.alloc_vec_phi_scratch_slot(),
                    PhiLoc::Loc(RegLocation::Register(r)) if r.is_vec() || r.is_mmx() => {
                        self.regalloc.alloc_vec_phi_scratch_slot()
                    }
                    _ => self.regalloc.alloc_phi_scratch_slot(),
                };
                let scratch = PhiLoc::Loc(RegLocation::Stack(scratch_slot));
                self.emit_phi_loc_copy(scratch, cycle_loc)?;
                for &mut (_, ref mut src) in &mut moves {
                    if *src == cycle_loc {
                        *src = scratch;
                    }
                }
            }
        }

        Ok(())
    }

    pub(crate) fn emit_branch_edge(
        &mut self,
        source: BlockId,
        target: BlockId,
    ) -> Result<(), LowerError> {
        if let Some(&resume_pc) = self.native_exit_edges.get(&(source, target)) {
            if self.budgeted_native_exit_edges {
                self.emit_budgeted_backedge_exit(source, target, resume_pc)?;
            } else {
                self.emit_native_exit(resume_pc);
            }
            return Ok(());
        }
        self.emit_phi_edge_copies(source, target)?;
        let jump_offset = self.code.position();
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_jmp_rel32(0); // Placeholder
        self.pending_jumps
            .push((jump_offset + 1, target, RelocKind::PcRel32));
        Ok(())
    }

    fn emit_cond_branch_edge(
        &mut self,
        source: BlockId,
        cond: X86Cond,
        target: BlockId,
    ) -> Result<(), LowerError> {
        if let Some(&resume_pc) = self.native_exit_edges.get(&(source, target)) {
            let skip_exit = self.emit_jcc_placeholder(cond.invert());
            if self.budgeted_native_exit_edges {
                self.emit_budgeted_backedge_exit(source, target, resume_pc)?;
            } else {
                self.emit_native_exit(resume_pc);
            }
            return self.patch_rel32_to_current(skip_exit);
        }
        if self.target_has_phis(target) {
            // Split the critical edge inline so phi copies run only when taken.
            let skip_edge = self.emit_jcc_placeholder(cond.invert());
            self.emit_phi_edge_copies(source, target)?;
            let jump_offset = self.code.position();
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_jmp_rel32(0);
            }
            self.pending_jumps
                .push((jump_offset + 1, target, RelocKind::PcRel32));
            return self.patch_rel32_to_current(skip_edge);
        }
        let jcc_offset = self.code.position();
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_jcc_rel32(cond, 0); // Placeholder
        }
        self.pending_jumps
            .push((jcc_offset + 2, target, RelocKind::PcRel32));
        Ok(())
    }

    // This edge is physically last in the block. Interior stubs (switch,
    // fallback, conditional spills) must still jump over their sibling paths.
    fn emit_final_branch_edge(
        &mut self,
        source: BlockId,
        target: BlockId,
    ) -> Result<(), LowerError> {
        if self.next_layout_block == Some(target)
            && !self.native_exit_edges.contains_key(&(source, target))
            && self.pending_dst_spills.is_empty()
        {
            self.emit_phi_edge_copies(source, target)
        } else {
            self.emit_branch_edge(source, target)
        }
    }

    /// Lower a block terminator
    pub(crate) fn lower_terminator(
        &mut self,
        source: BlockId,
        term: &Terminator,
    ) -> Result<(), LowerError> {
        match term {
            Terminator::Branch { target } => {
                self.emit_final_branch_edge(source, *target)?;
            }

            Terminator::CondBranch {
                cond,
                true_target,
                false_target,
            } => {
                // If `true_target` is a same-PC fault/trap exit (e.g. `BOUND` or `INTO`),
                // `lower_block` deferred retirement so the trapping path exits without
                // over-retiring, and only the non-trapping `false_target` retires.
                let retire_false_only = self
                    .block_guest_pcs
                    .get(&source)
                    .copied()
                    .is_some_and(|pc| self.native_exits.get(true_target) == Some(&pc));

                // Determine the native condition for the taken branch. If
                // `lower_block` folded a trailing `TestCondition` (the common
                // guest-Jcc shape), branch directly off the live guest flags
                // with the guest condition — no register is touched. Otherwise
                // test `cond` while preserving guest RFLAGS (required for
                // `LOOP`/`JCXZ`/`BOUND`).
                if let Some(c) = self.pending_cond.take() {
                    let taken = X86Cond::from_condition(c);
                    if self.fallthrough_retirement_count != 0 {
                        let (cond, side) = if self.next_layout_block == Some(*true_target) {
                            (taken.invert(), *false_target)
                        } else {
                            (taken, *true_target)
                        };
                        let patch = self.emit_jcc_placeholder(cond);
                        self.retirement_edge_stubs.push((
                            patch,
                            source,
                            side,
                            self.fallthrough_retirement_count,
                        ));
                    } else if self.next_layout_block == Some(*true_target) && !retire_false_only {
                        self.emit_cond_branch_edge(source, taken.invert(), *false_target)?;
                        self.emit_final_branch_edge(source, *true_target)?;
                    } else {
                        self.emit_cond_branch_edge(source, taken, *true_target)?;
                        if retire_false_only {
                            self.emit_x86_retirement();
                        }
                        self.emit_final_branch_edge(source, *false_target)?;
                    }
                } else {
                    // A materialized condition needs two separate restore paths.
                    // Publish here and start the successor with a fresh count.
                    self.emit_x86_retirement_count(self.fallthrough_retirement_count);
                    self.fallthrough_retirement_count = 0;
                    let cond_reg = self.get_reg(*cond)?;
                    self.code.emit_u8(0x9C); // pushfq
                    {
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_test_rr(cond_reg, cond_reg, OpWidth::W64);
                    }
                    let taken_stub = self.emit_jcc_placeholder(X86Cond::Ne);
                    self.code.emit_u8(0x9D); // popfq (false path)
                    if retire_false_only {
                        self.emit_x86_retirement();
                    }
                    self.emit_branch_edge(source, *false_target)?;
                    self.patch_rel32_to_current(taken_stub)?;
                    self.code.emit_u8(0x9D); // popfq (true path)
                    self.emit_branch_edge(source, *true_target)?;
                }
            }

            Terminator::Switch {
                index,
                targets,
                default,
            } => {
                let state_backed_index = Self::x86_state_backed_gpr(*index)
                    .then(|| Self::x86_gpr_index(*index))
                    .flatten();
                let idx_reg = if let Some(enc) = state_backed_index {
                    // Preserve guest RAX on the stack and load the state-backed
                    // RSP/RBP/R16..R31 index from `GuestRegs.gpr[enc]` before
                    // pushing guest RFLAGS.
                    self.code.emit_u8(0x50); // push guest RAX
                    self.emit_load_state_ptr_rax();
                    {
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_mov_rm(
                            PhysReg::Rax,
                            PhysReg::Rax,
                            i32::from(enc) * 8,
                            OpWidth::W64,
                        );
                    }
                    PhysReg::Rax
                } else {
                    self.get_reg(*index)?
                };
                // Preserve live guest RFLAGS across the case CMP chain.
                self.code.emit_u8(0x9C); // pushfq
                for (case_idx, &target) in targets.iter().enumerate() {
                    let case_val = case_idx as u64;
                    if let Ok(imm32) = i32::try_from(case_val as i64) {
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_cmp_ri(idx_reg, i64::from(imm32), OpWidth::W64);
                    } else if state_backed_index.is_none()
                        && let Some(tmp) =
                            self.regalloc.try_alloc_temp_excluding(&self.op_locked_regs)
                    {
                        {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            emitter.emit_mov_ri_imm64(tmp, case_val as i64);
                            emitter.emit_cmp_rr(idx_reg, tmp, OpWidth::W64);
                        }
                        self.regalloc.free_temp(tmp);
                    } else {
                        let scratch = if idx_reg == PhysReg::Rax {
                            PhysReg::Rcx
                        } else {
                            PhysReg::Rax
                        };
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_push(scratch);
                        emitter.emit_mov_ri_imm64(scratch, case_val as i64);
                        emitter.emit_cmp_rr(idx_reg, scratch, OpWidth::W64);
                        // POP does not modify RFLAGS.
                        emitter.emit_pop(scratch);
                    }
                    let skip_case = self.emit_jcc_placeholder(X86Cond::Ne);
                    self.code.emit_u8(0x9D); // popfq
                    if state_backed_index.is_some() {
                        self.code.emit_u8(0x58); // pop guest RAX (flag-neutral)
                    }
                    self.emit_branch_edge(source, target)?;
                    self.patch_rel32_to_current(skip_case)?;
                }
                self.code.emit_u8(0x9D); // popfq
                if state_backed_index.is_some() {
                    self.code.emit_u8(0x58); // pop guest RAX (flag-neutral)
                }
                self.emit_branch_edge(source, *default)?;
            }

            Terminator::IndirectBranch { target, .. } => {
                if self.jit_fault_deopt_guards {
                    let jmp_pc = self
                        .block_guest_pcs
                        .get(&source)
                        .copied()
                        .unwrap_or(self.guest_base);
                    self.emit_x86_near_indirect_branch(jmp_pc, *target)?;
                } else {
                    let target_reg = self.get_reg(*target)?;
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_jmp_reg(target_reg);
                }
            }

            Terminator::IndirectBranchMem { addr, .. } => {
                if self.jit_fault_deopt_guards {
                    let jmp_pc = self
                        .block_guest_pcs
                        .get(&source)
                        .copied()
                        .unwrap_or(self.guest_base);
                    self.emit_x86_near_indirect_branch_mem(jmp_pc, addr)?;
                } else {
                    self.emit_group5_mem(4, addr)?;
                }
            }

            Terminator::Return { .. } => {
                self.emit_epilogue();
            }

            Terminator::Call {
                target,
                continuation,
                ..
            } if self.call_helpers => {
                // Lift-through-calls: run the callee in the interpreter, resume
                // native at `continuation`.
                let call_pc = self.jit_call_site_pc(source, *continuation)?;
                self.emit_jit_call_op(target, *continuation, call_pc)?;
            }

            Terminator::Call {
                target,
                continuation,
                ..
            } => match target {
                CallTarget::GuestAddr(addr) => {
                    let call_pos = self.code.position();
                    let next_rip = if self.pcrel_adjust {
                        self.guest_base as i64 + (call_pos + 5) as i64
                    } else {
                        self.block_guest_pcs
                            .get(continuation)
                            .copied()
                            .unwrap_or(self.guest_base + (call_pos + 5) as u64)
                            as i64
                    };
                    let rel = *addr as i64 - next_rip;
                    if rel < i32::MIN as i64 || rel > i32::MAX as i64 {
                        return Err(LowerError::RelocationOutOfRange {
                            offset: call_pos,
                            target: *addr as usize,
                        });
                    }
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_call_rel32(rel as i32);
                }
                CallTarget::Indirect(reg) => {
                    let target_reg = self.get_reg(*reg)?;
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_call_reg(target_reg);
                }
                CallTarget::IndirectMem(addr) => {
                    self.emit_group5_mem(2, addr)?;
                }
                _ => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("Call target {:?}", target),
                    });
                }
            },

            Terminator::TailCall { target, .. } => match target {
                CallTarget::GuestAddr(addr) => {
                    let jmp_pos = self.code.position();
                    let next_rip = if self.pcrel_adjust {
                        self.guest_base as i64 + (jmp_pos + 5) as i64
                    } else {
                        self.guest_base as i64 + (jmp_pos + 5) as i64
                    };
                    let rel = *addr as i64 - next_rip;
                    if rel < i32::MIN as i64 || rel > i32::MAX as i64 {
                        return Err(LowerError::RelocationOutOfRange {
                            offset: jmp_pos,
                            target: *addr as usize,
                        });
                    }
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_jmp_rel32(rel as i32);
                }
                CallTarget::Indirect(reg) => {
                    let target_reg = self.get_reg(*reg)?;
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_jmp_reg(target_reg);
                }
                CallTarget::IndirectMem(addr) => {
                    self.emit_group5_mem(4, addr)?;
                }
                _ => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("TailCall target {:?}", target),
                    });
                }
            },

            Terminator::Trap { .. } => {
                if self.jit_fault_deopt_guards || !self.native_exits.is_empty() {
                    let trap_pc = self
                        .block_guest_pcs
                        .get(&source)
                        .copied()
                        .unwrap_or(self.guest_base);
                    self.emit_native_exit(trap_pc);
                } else {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("Terminator: {:?}", term),
                    });
                }
            }

            Terminator::Unreachable => {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_ud2();
            }
        }

        self.flush_op_spills();
        Ok(())
    }

    pub(crate) fn lower_block(&mut self, block: &SmirBlock) -> Result<(), LowerError> {
        // Record block offset
        self.block_offsets.insert(block.id, self.code.position());
        self.block_guest_pcs.insert(block.id, block.guest_pc);

        // JIT frontier native-exit stub: return to the trampoline before
        // executing this block's ops/terminator.
        if let Some(&resume_pc) = self.native_exits.get(&block.id) {
            self.emit_native_exit(resume_pc);
            return Ok(());
        }

        // Per-instruction runtime fallback block for host-missing ISA extensions,
        // unmasked-MXCSR FP ops, or Mode32 long-mode-only system ops.
        // The helper itself retires the instruction on success, so we bypass
        // native op lowering and the block-end retirement increment.
        if let Some(&desc) = self.fallback_blocks.get(&block.id) {
            self.emit_jit_insn_fallback(block.id, desc)?;
            return Ok(());
        }

        // Validated near `RET` (`C3` / `C2 imm16`) block: perform the stack load,
        // Mode64 canonicality guard, `RSP` commit, dynamic `exit_pc` write, and
        // retirement atomically so any fault deoptimizes cleanly before `RSP`
        // changes.
        if self.jit_fault_deopt_guards
            && self.mem_helpers
            && let Some(shape) = x86_near_return_terminal_shape_valid(
                block,
                &self.x86_instruction_bytes,
                self.x86_lift_mode(),
            )
        {
            return self.emit_x86_near_return(&shape);
        }

        // Initialize register allocator for this block
        self.regalloc.begin_block(block);
        let native_replay_spans = x86_native_replay_spans(block, &self.x86_instruction_bytes);
        #[cfg(feature = "smir-jit")]
        let (block_has_evex, block_has_vex, block_has_other) =
            crate::smir::ir::x86_block_prefix_classes(block, &self.x86_instruction_bytes);

        // Count virtual definitions and uses once. Exact helper-backed fusion
        // validation and lowering are then O(1) per candidate; the complete
        // block pass remains O(N).
        let mut virtual_definitions = HashMap::new();
        let mut virtual_uses = HashMap::new();
        for op in &block.ops {
            for reg in op.kind.dests() {
                if matches!(reg, VReg::Virtual(_)) {
                    *virtual_definitions.entry(reg).or_insert(0usize) += 1;
                }
            }
            for reg in op.kind.source_vregs() {
                if matches!(reg, VReg::Virtual(_)) {
                    *virtual_uses.entry(reg).or_insert(0usize) += 1;
                }
            }
        }

        // Validate before peepholes consume operations so no direct-memory fold
        // can hide a guest RSP/RBP destination or address from the safety guard.
        // Exact helper-backed fusion/stack sequences are validated as units
        // because their virtual/state-backed destinations are intentionally
        // elided.
        let mut validate_idx = 0;
        while validate_idx < block.ops.len() {
            if !native_replay_spans.is_empty()
                && let Some(span) = native_replay_spans.get(&validate_idx)
            {
                validate_idx = span.end;
                continue;
            }
            #[cfg(feature = "smir-jit")]
            {
                if self.mem_helpers {
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mmx_scalar_memory_transfer_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mmx_memory_source_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if block_has_evex || block_has_vex {
                        if let Some(sequence) =
                            crate::smir::lower::runtime::x86_jit_vex_fp_compare_memory_sequence(
                                block,
                                validate_idx,
                                true,
                                &self.x86_instruction_bytes,
                                &virtual_definitions,
                                &virtual_uses,
                            )
                        {
                            validate_idx += sequence.consumed;
                            continue;
                        }
                        if let Some(sequence) =
                            crate::smir::lower::runtime::x86_jit_vex_scalar_convert_memory_sequence(
                                block,
                                validate_idx,
                                true,
                                &self.x86_instruction_bytes,
                                &virtual_definitions,
                                &virtual_uses,
                            )
                        {
                            validate_idx += sequence.consumed;
                            continue;
                        }
                        if let Some(sequence) =
                            crate::smir::lower::runtime::x86_jit_vex_ne_convert_memory_sequence(
                                block,
                                validate_idx,
                                true,
                                &self.x86_instruction_bytes,
                                &virtual_definitions,
                                &virtual_uses,
                            )
                        {
                            validate_idx += sequence.consumed;
                            continue;
                        }
                        if let Some(sequence) =
                            crate::smir::lower::runtime::x86_jit_vex_fp16_narrow_memory_sequence(
                                block,
                                validate_idx,
                                true,
                                &self.x86_instruction_bytes,
                            )
                        {
                            validate_idx += sequence.consumed;
                            continue;
                        }
                        if let Some(sequence) =
                            crate::smir::lower::runtime::x86_jit_vex_extract_memory_sequence(
                                block,
                                validate_idx,
                                true,
                                &self.x86_instruction_bytes,
                                &virtual_definitions,
                                &virtual_uses,
                            )
                        {
                            validate_idx += sequence.consumed();
                            continue;
                        }
                        if let Some(consumed) =
                            crate::smir::lower::runtime::x86_jit_vex_scalar_move_memory_sequence_len(
                                block,
                                validate_idx,
                                true,
                                &self.x86_instruction_bytes,
                                &virtual_definitions,
                                &virtual_uses,
                            )
                        {
                            validate_idx += consumed;
                            continue;
                        }
                        if let Some(sequence) =
                            crate::smir::lower::runtime::x86_jit_vex_movntdqa_memory_sequence(
                                block,
                                validate_idx,
                                true,
                                &self.x86_instruction_bytes,
                                &virtual_definitions,
                                &virtual_uses,
                            )
                        {
                            validate_idx += sequence.consumed;
                            continue;
                        }
                        if let Some(sequence) =
                            crate::smir::lower::runtime::x86_jit_vex_phminposuw_memory_sequence(
                                block,
                                validate_idx,
                                true,
                                &self.x86_instruction_bytes,
                                &virtual_definitions,
                                &virtual_uses,
                            )
                        {
                            validate_idx += sequence.consumed;
                            continue;
                        }
                        if let Some(sequence) =
                            crate::smir::lower::runtime::x86_jit_vex_packed_abs_memory_sequence(
                                block,
                                validate_idx,
                                true,
                                &self.x86_instruction_bytes,
                                &virtual_definitions,
                                &virtual_uses,
                            )
                        {
                            validate_idx += sequence.consumed;
                            continue;
                        }
                        if let Some(sequence) =
                            crate::smir::lower::runtime::x86_jit_vex_broadcast_memory_sequence(
                                block,
                                validate_idx,
                                true,
                                &self.x86_instruction_bytes,
                                &virtual_definitions,
                                &virtual_uses,
                            )
                        {
                            validate_idx += sequence.consumed;
                            continue;
                        }
                        if let Some(sequence) =
                            crate::smir::lower::runtime::x86_jit_vex_packed_extend_memory_sequence(
                                block,
                                validate_idx,
                                true,
                                &self.x86_instruction_bytes,
                                &virtual_definitions,
                                &virtual_uses,
                            )
                        {
                            validate_idx += sequence.consumed;
                            continue;
                        }
                        if let Some(sequence) =
                            crate::smir::lower::runtime::x86_jit_vex_binary_memory_sequence(
                                block,
                                validate_idx,
                                true,
                                &self.x86_instruction_bytes,
                                &virtual_definitions,
                                &virtual_uses,
                            )
                        {
                            validate_idx += sequence.consumed;
                            continue;
                        }
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_shift_rmw_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_unary_rmw_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_alu_rmw_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_cmpccxadd_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &self.x86_instruction_bytes,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_movdir64b_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_atomic_rmw_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_state_compare_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_push_memory_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_push_flags_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_cmpxchg_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_bit_offset_test_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_bit_offset_update_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_bit_update_rmw_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_alu_source_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_tbm_source_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_cmove_source_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_extend_source_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_movrs_high_byte_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_movrs_state_backed_load_sequence_len(
                            block,
                            validate_idx,
                            true,
                            self.x86_instruction_bytes
                                .get(&(block.id, block.ops[validate_idx].guest_pc)),
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_movbe_memory_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_widening_mul_source_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_mulx_source_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_bmi_source_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_bmi2_shift_source_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if self.jit_fault_deopt_guards {
                        if let Some(consumed) =
                            crate::smir::lower::runtime::x86_jit_mem_unsigned_div_source_sequence_len(
                                block,
                                validate_idx,
                                true,
                                &virtual_definitions,
                                &virtual_uses,
                            )
                        {
                            validate_idx += consumed;
                            continue;
                        }
                        if let Some(consumed) =
                            crate::smir::lower::runtime::x86_jit_mem_signed_div_source_sequence_len(
                                block,
                                validate_idx,
                                true,
                                &virtual_definitions,
                                &virtual_uses,
                            )
                        {
                            validate_idx += consumed;
                            continue;
                        }
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_bit_test_source_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_bit_scan_source_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_mem_count_source_sequence_len(
                            block,
                            validate_idx,
                            true,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if crate::smir::lower::runtime::x86_mem_crc32_pair_valid(
                        block,
                        validate_idx,
                        true,
                        &virtual_definitions,
                        &virtual_uses,
                    ) {
                        validate_idx += 2;
                        continue;
                    }
                    if let Some(consumed) = crate::smir::lower::runtime::x86_jit_pop2_sequence_len(
                        block,
                        validate_idx,
                        true,
                        &virtual_definitions,
                        &virtual_uses,
                    ) {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) = crate::smir::lower::runtime::x86_jit_push2_sequence_len(
                        block,
                        validate_idx,
                        true,
                        &virtual_definitions,
                        &virtual_uses,
                    ) {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) = crate::smir::lower::runtime::x86_jit_pop_sequence_len(
                        block,
                        validate_idx,
                        true,
                        &virtual_definitions,
                        &virtual_uses,
                    ) {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(sequence) =
                        crate::smir::lower::runtime::x86_jit_legacy_sse_memory_sequence(
                            block,
                            validate_idx,
                            true,
                            &self.x86_instruction_bytes,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += sequence.consumed;
                        continue;
                    }
                }
                if self.jit_fault_deopt_guards {
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_high_byte_unsigned_div_source_sequence_len(
                            block,
                            validate_idx,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if let Some(consumed) =
                        crate::smir::lower::runtime::x86_jit_high_byte_signed_div_source_sequence_len(
                            block,
                            validate_idx,
                            &virtual_definitions,
                            &virtual_uses,
                        )
                    {
                        validate_idx += consumed;
                        continue;
                    }
                    if crate::smir::lower::runtime::x86_jit_unsigned_div_register_shape_valid(
                        &block.ops[validate_idx],
                    ) {
                        validate_idx += 1;
                        continue;
                    }
                    if crate::smir::lower::runtime::x86_jit_signed_div_register_shape_valid(
                        &block.ops[validate_idx],
                    ) {
                        validate_idx += 1;
                        continue;
                    }
                }
            }
            let op = &block.ops[validate_idx];
            Self::ensure_native_stack_dests_safe(op, self.mem_helpers)?;
            Self::ensure_native_stack_memory_safe(op, self.mem_helpers)?;
            validate_idx += 1;
        }

        let mut end_idx = block.ops.len();

        // Fold a trailing `TestCondition` that exists only to feed this block's
        // `CondBranch` into a direct `Jcc<cond>` off live flags. The x86 lifter
        // emits, for a guest Jcc, `TestCondition { dst, cond }` as the block's
        // last op plus `CondBranch { cond: dst, .. }`. Materializing `dst` into
        // a host register would clobber guest state under the identity reg map
        // (no free scratch GPR), so skip the op and let `lower_terminator` read
        // the flags the block body's last flag-setting op (e.g. `dec`) produced.
        self.pending_cond = None;
        if let Terminator::CondBranch { cond, .. } = &block.terminator {
            if end_idx > 0 {
                if let OpKind::TestCondition {
                    dst,
                    cond: guest_cond,
                } = &block.ops[end_idx - 1].kind
                {
                    if dst == cond
                        && matches!(dst, VReg::Virtual(_))
                        && virtual_uses.get(dst).copied().unwrap_or(0) == 0
                        && !self.regalloc.is_cross_block_virtual(*dst)
                    {
                        self.pending_cond = Some(*guest_cond);
                        end_idx -= 1;
                    }
                }
            }
        }

        // Lower each operation
        let mut idx = 0;
        while idx < end_idx {
            self.regalloc.set_current_idx(idx);
            if !native_replay_spans.is_empty()
                && let Some(span) = native_replay_spans.get(&idx)
                && !(span.end == idx + 1 && self.will_lower_avx10_sw_bridge(&block.ops[idx]))
            {
                self.emit_native_replay_span(span)?;
                idx = span.end;
                continue;
            }
            #[cfg(feature = "smir-jit")]
            if self.emit_x86_io_if_present(block, idx)? {
                return Ok(());
            }
            #[cfg(feature = "smir-jit")]
            if self.emit_x86_enter_if_present(block, idx)? {
                idx += 1;
                continue;
            }
            #[cfg(feature = "smir-jit")]
            if self.emit_x86_leave_if_present(block, idx)? {
                idx += 1;
                continue;
            }
            #[cfg(feature = "smir-jit")]
            if matches!(block.ops[idx].kind, OpKind::X86StackFlags(..)) {
                if self.emit_x86_stack_flags(block, idx)? {
                    // POPF supplies a complete RFLAGS override to the runtime
                    // bridge, so its successful path leaves at `next_pc`.
                    return Ok(());
                }
                // PUSHF preserves flags and commits guest RSP through state, so
                // successful execution can continue inside the native region.
                idx += 1;
                continue;
            }
            if self.emit_xsetbv_if_present(block, idx)? {
                // Both success and fault paths return through an exit stub.
                // No following op or terminator in this block is reachable.
                return Ok(());
            }
            if matches!(block.ops[idx].kind, OpKind::X86WriteControl { .. }) {
                self.emit_x86_write_control(&block.ops[idx])?;
                // Control-state changes terminate native execution.
                return Ok(());
            }
            if matches!(block.ops[idx].kind, OpKind::X86DescriptorTableLoad(..)) {
                self.emit_x86_descriptor_table_load(&block.ops[idx])?;
                // Descriptor-state changes terminate native execution.
                return Ok(());
            }
            if matches!(block.ops[idx].kind, OpKind::X86Invlpg(..)) {
                self.emit_x86_invlpg(&block.ops[idx])?;
                // Translation invalidation is a serializing frontier.
                return Ok(());
            }
            if matches!(block.ops[idx].kind, OpKind::X86Invpcid(..)) {
                self.emit_x86_invpcid(&block.ops[idx])?;
                // Process-context invalidation is a serializing frontier.
                return Ok(());
            }
            if matches!(block.ops[idx].kind, OpKind::X86SystemSelectorLoad(..)) {
                self.emit_x86_system_selector_load(&block.ops[idx])?;
                // LLDT/LTR serialize; MOV Sreg, POP FS/GS, and LSS/LFS/LGS
                // still change hidden segment state. Every success and fault
                // path leaves through an exact exit stub before any later
                // guest op.
                return Ok(());
            }
            if matches!(block.ops[idx].kind, OpKind::X86LoadMxcsr { .. }) {
                self.emit_x86_load_mxcsr(&block.ops[idx])?;
                // A valid load commits MXCSR and leaves at next_pc; every
                // fault or feature rejection leaves at the original guest PC.
                // No later operation or terminator in this block is reachable.
                return Ok(());
            }
            if matches!(block.ops[idx].kind, OpKind::X86FarJump(..)) {
                if idx + 1 != block.ops.len() || !x86_far_jump_terminal_shape_valid(block) {
                    return Err(LowerError::InvalidOperand {
                        op: "X86FarJump".to_string(),
                        operand: "must be the sole owner of a matching terminal indirect branch"
                            .to_string(),
                    });
                }
                self.emit_x86_far_jump(&block.ops[idx])?;
                // The helper supplies the dynamic target and both success and
                // deoptimization paths return before the generic indirect term.
                return Ok(());
            }
            if matches!(block.ops[idx].kind, OpKind::X86FarCall(..)) {
                if idx + 1 != block.ops.len() || !x86_far_call_terminal_shape_valid(block) {
                    return Err(LowerError::InvalidOperand {
                        op: "X86FarCall".to_string(),
                        operand: "must be the sole owner of a matching terminal indirect branch"
                            .to_string(),
                    });
                }
                self.emit_x86_far_call(&block.ops[idx])?;
                // The helper owns return-frame construction and the dynamic
                // target; both success and replay paths return before the term.
                return Ok(());
            }
            if matches!(block.ops[idx].kind, OpKind::X86FarReturn(..)) {
                if idx + 1 != block.ops.len() || !x86_far_return_terminal_shape_valid(block) {
                    return Err(LowerError::InvalidOperand {
                        op: "X86FarReturn".to_string(),
                        operand: "must be the sole owner of a matching terminal indirect branch"
                            .to_string(),
                    });
                }
                self.emit_x86_far_return(&block.ops[idx])?;
                // The helper owns the return-frame reads and dynamic target;
                // both success and replay paths return before the terminator.
                return Ok(());
            }
            if matches!(block.ops[idx].kind, OpKind::X86FastSystemTransfer(..)) {
                if idx + 1 != block.ops.len()
                    || !x86_fast_system_transfer_terminal_shape_valid(block)
                {
                    return Err(LowerError::InvalidOperand {
                        op: "X86FastSystemTransfer".to_string(),
                        operand: "must be the sole owner of a matching terminal indirect branch"
                            .to_string(),
                    });
                }
                self.emit_x86_fast_system_transfer(&block.ops[idx])?;
                // The helper supplies the dynamic target and both success and
                // replay paths return before generic indirect lowering.
                return Ok(());
            }
            if matches!(&block.ops[idx].kind, OpKind::X86Msr(msr) if msr.write) {
                self.emit_x86_msr(&block.ops[idx])?;
                // Successful WRMSR changes architectural admission state and
                // both success/fault paths leave through exact exit stubs.
                return Ok(());
            }
            #[cfg(feature = "smir-jit")]
            if let Some(consumed) =
                self.try_lower_jit_ah_flags(block, idx, &virtual_definitions, &virtual_uses)?
            {
                idx += consumed;
                continue;
            }
            // The memory-fusion peepholes emit direct host-pointer accesses,
            // which are invalid under the JIT's MMU helper-call mode. In that
            // mode each Load/Store is lowered individually via the helper path
            // (see `emit_jit_mem_op`). The helper-backed scalar, vector-source,
            // XMM/MMX masked, and CRC fusions below are explicitly restricted
            // to that mode.
            if self.mem_helpers {
                #[cfg(feature = "smir-jit")]
                if block_has_evex || block_has_vex || block_has_other {
                    if let Some(consumed) = self.try_lower_jit_exact_vector_memory_replay(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_evex_gfni_affine_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_gfni_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_duplicate_move_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_estimate_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_fp_flag_compare_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_sqrt_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_packed_convert_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_ne_convert_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) =
                        self.try_lower_jit_vex_fp16_narrow_memory_destination(block, idx)?
                    {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_round_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_scalar_convert_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_extract_memory_destination(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_scalar_move_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_fp_compare_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_fp_dot_product_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_mpsadbw_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_scalar_insert_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_alignr_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_fp_shuffle_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_immediate_blend_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_immediate_permute_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_cross_lane_128_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_variable_blend_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_variable_permute_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_lane_shuffle_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_aes_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_movntdqa_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_phminposuw_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_packed_abs_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_broadcast_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_packed_extend_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    #[cfg(feature = "smir-jit")]
                    if let Some(consumed) = self.try_lower_jit_vex_ptest_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                    if let Some(consumed) = self.try_lower_jit_vex_binary_memory_source(
                        block,
                        idx,
                        &virtual_definitions,
                        &virtual_uses,
                    )? {
                        idx += consumed;
                        continue;
                    }
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) =
                    self.try_lower_jit_maskmovdqu(block, idx, &virtual_definitions, &virtual_uses)?
                {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mmx_maskmovq(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mmx_scalar_memory_transfer(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mmx_memory_source(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_three_dnow_memory_source(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_shift_rmw(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_unary_rmw(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) =
                    self.try_lower_jit_mem_alu_rmw(block, idx, &virtual_definitions, &virtual_uses)?
                {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_cmpccxadd(block, idx)? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) =
                    self.try_lower_jit_movdir64b(block, idx, &virtual_definitions, &virtual_uses)?
                {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_atomic_rmw(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_state_compare(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) =
                    self.try_lower_jit_push_memory(block, idx, &virtual_definitions, &virtual_uses)?
                {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) =
                    self.try_lower_jit_push_flags(block, idx, &virtual_definitions, &virtual_uses)?
                {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) =
                    self.try_lower_jit_cmpxchg(block, idx, &virtual_definitions, &virtual_uses)?
                {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_bit_offset_test(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_bit_offset_update(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_bit_update_rmw(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_alu_source(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_tbm_source(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) =
                    self.try_lower_jit_mem_cmove(block, idx, &virtual_definitions, &virtual_uses)?
                {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) =
                    self.try_lower_jit_mem_extend(block, idx, &virtual_definitions, &virtual_uses)?
                {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_movrs_high_byte(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_movrs_state_backed(block, idx)? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_movbe_memory(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_widening_mul_source(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_mulx_source(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_bmi_source(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_bmi2_shift_source(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_bit_test_source(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_bit_scan_source(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                #[cfg(feature = "smir-jit")]
                if let Some(consumed) = self.try_lower_jit_mem_count_source(
                    block,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
                if let Some(consumed) =
                    self.try_lower_jit_pop2(&block.ops, idx, &virtual_definitions, &virtual_uses)?
                {
                    idx += consumed;
                    continue;
                }
                if let Some(consumed) =
                    self.try_lower_jit_push2(&block.ops, idx, &virtual_definitions, &virtual_uses)?
                {
                    idx += consumed;
                    continue;
                }
                if let Some(consumed) =
                    self.try_lower_jit_pop(&block.ops, idx, &virtual_definitions, &virtual_uses)?
                {
                    idx += consumed;
                    continue;
                }
                if let Some(consumed) =
                    self.try_lower_jit_push(&block.ops, idx, &virtual_definitions, &virtual_uses)?
                {
                    idx += consumed;
                    continue;
                }
                if let Some(consumed) = self.try_lower_jit_mem_crc32c(
                    &block.ops,
                    idx,
                    &virtual_definitions,
                    &virtual_uses,
                )? {
                    idx += consumed;
                    continue;
                }
            } else {
                if let Some(consumed) = self.try_lower_mem_extend(&block.ops, idx)? {
                    idx += consumed;
                    continue;
                }
                if let Some(consumed) = self.try_lower_vmem_binop(&block.ops, idx)? {
                    idx += consumed;
                    continue;
                }
                if let Some(consumed) = self.try_lower_mem_shift(&block.ops, idx)? {
                    idx += consumed;
                    continue;
                }
                if let Some(consumed) = self.try_lower_mem_alu(&block.ops, idx)? {
                    idx += consumed;
                    continue;
                }
                if let Some(consumed) = self.try_lower_mem_imul(&block.ops, idx)? {
                    idx += consumed;
                    continue;
                }
                if let Some(consumed) = self.try_lower_mem_group3(&block.ops, idx)? {
                    idx += consumed;
                    continue;
                }
                if let Some(consumed) = self.try_lower_mem_shld(&block.ops, idx)? {
                    idx += consumed;
                    continue;
                }
                if let Some(consumed) = self.try_lower_push_pop(&block.ops, idx)? {
                    idx += consumed;
                    continue;
                }
            }
            #[cfg(feature = "smir-jit")]
            if let Some(consumed) =
                self.try_lower_jit_unsigned_div(block, idx, &virtual_definitions, &virtual_uses)?
            {
                idx += consumed;
                continue;
            }
            #[cfg(feature = "smir-jit")]
            if let Some(consumed) =
                self.try_lower_jit_signed_div(block, idx, &virtual_definitions, &virtual_uses)?
            {
                idx += consumed;
                continue;
            }
            self.lower_op(&block.ops[idx])?;
            self.flush_op_spills();
            idx += 1;
        }

        // CALL retires in its helper only after the return-address push.
        // Same-PC conditional traps (`BOUND`/`INTO`) retire only on the
        // non-trapping `false_target` edge inside `lower_terminator`.
        // JIT near indirect JMPs (`FF /4`) retire only after target load and
        // canonicality checks succeed inside `lower_terminator`.
        let defer_cond_trap_retirement = matches!(
            &block.terminator,
            Terminator::CondBranch { true_target, .. }
                if self.native_exits.get(true_target) == Some(&block.guest_pc)
        );
        let defer_indirect_jmp_retirement = self.jit_fault_deopt_guards
            && matches!(
                block.terminator,
                Terminator::IndirectBranch { .. } | Terminator::IndirectBranchMem { .. }
            );
        if !matches!(block.terminator, Terminator::Call { .. })
            && !defer_cond_trap_retirement
            && !defer_indirect_jmp_retirement
        {
            self.emit_x86_retirement_count(self.block_retirement_count);
        }
        // Lower terminator
        self.lower_terminator(block.id, &block.terminator)?;

        Ok(())
    }
}
