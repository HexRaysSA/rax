//! Data-movement lowering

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
use crate::smir::ir::{
    CallTarget, SmirBlock, SmirFunction, Terminator, X86InstructionBytes,
    x86_evex_native_replay_spans,
};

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
    X86_GUEST_ZMM_OFFSET, X86_HOST_MXCSR_OFFSET, X86_STATE_PTR_AT_RBP,
};

impl X86_64Lowerer {
    fn lower_lea_width(
        &mut self,
        dst: VReg,
        addr: &Address,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if !matches!(width, OpWidth::W16 | OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::InvalidOperand {
                op: "Lea".to_string(),
                operand: format!("unsupported destination width {width:?}"),
            });
        }
        let dst_reg = self.get_dst_reg(dst)?;

        match addr {
            Address::Direct(base) => {
                let base_reg = self.get_reg(*base)?;
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_rr(dst_reg, base_reg, width);
            }
            Address::BaseOffset {
                base,
                offset,
                disp_size,
            } => {
                let base_reg = self.get_reg(*base)?;
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_lea_disp_width(dst_reg, base_reg, *offset as i32, *disp_size, width);
            }
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                disp_size,
            } => {
                let index_reg = self.get_reg(*index)?;
                let base_phys = match base {
                    Some(base) => Some(self.get_reg(*base)?),
                    None => None,
                };
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_lea_sib_disp_width(
                    dst_reg, base_phys, index_reg, *scale, *disp, *disp_size, width,
                );
            }
            Address::PcRel { offset, base, .. } => {
                if self.guest_pcrel_lea_immediates {
                    if let Some(base_pc) = base {
                        let target = base_pc.wrapping_add_signed(*offset);
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_mov_ri(dst_reg, target as i64, width);
                        return Ok(());
                    }
                }

                let disp_offset = {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_lea_pcrel_width(dst_reg, 0, width)
                };
                let insn_end = self.code.position();

                let disp = if let Some(base_pc) = base {
                    let target = base_pc.wrapping_add_signed(*offset);
                    let disp = if self.pcrel_adjust {
                        let next_rip = self.guest_base as i64 + insn_end as i64;
                        target as i64 - next_rip
                    } else {
                        *offset
                    };
                    if disp < i32::MIN as i64 || disp > i32::MAX as i64 {
                        return Err(LowerError::InvalidOperand {
                            op: "Lea".to_string(),
                            operand: "PcRel offset out of range".to_string(),
                        });
                    }
                    self.relocations.push(Relocation {
                        offset: disp_offset,
                        kind: RelocKind::PcRel32,
                        target: RelocTarget::GuestAddr(target),
                    });
                    disp
                } else {
                    let disp = *offset;
                    if disp < i32::MIN as i64 || disp > i32::MAX as i64 {
                        return Err(LowerError::InvalidOperand {
                            op: "Lea".to_string(),
                            operand: "PcRel offset out of range".to_string(),
                        });
                    }
                    disp
                };

                self.code.patch_i32(disp_offset, disp as i32);
            }
            Address::Absolute(addr) => {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_ri(dst_reg, *addr as i64, width);
            }
            Address::X86Addr16(inner) => {
                // Evaluate inner EA modulo 2^16; if destination width is W32 or
                // W64, zero-extend the low 16 bits without touching RFLAGS.
                if width == OpWidth::W16 {
                    self.lower_lea_width(dst, inner, OpWidth::W16)?;
                } else {
                    self.lower_lea_width(dst, inner, OpWidth::W32)?;
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_movzx(dst_reg, dst_reg, OpWidth::W16, OpWidth::W32);
                }
            }
            Address::X86Addr32(inner) => {
                // Evaluate inner EA at 32-bit width (modulo 2^32, zero-extended to 64 bits),
                // then truncate to W16 if `width == W16`.
                let inner_width = if width == OpWidth::W16 {
                    OpWidth::W16
                } else {
                    OpWidth::W32
                };
                self.lower_lea_width(dst, inner, inner_width)?;
            }
            Address::SegmentRel {
                segment,
                base,
                index,
                scale,
                disp,
            } => {
                let seg_off = match segment {
                    VReg::Arch(ArchReg::X86(X86Reg::FsBase)) => X86_GUEST_FS_BASE_OFFSET,
                    VReg::Arch(ArchReg::X86(X86Reg::GsBase)) => X86_GUEST_GS_BASE_OFFSET,
                    _ => {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("Lea with SegmentRel segment {segment:?}"),
                        });
                    }
                };
                // Compute base + index*scale + disp into dst_reg first (without touching flags).
                match (base, index) {
                    (Some(b), Some(idx)) => {
                        let base_phys = self.get_reg(*b)?;
                        let idx_phys = self.get_reg(*idx)?;
                        if idx_phys == PhysReg::Rsp {
                            return Err(LowerError::InvalidOperand {
                                op: "Lea".to_string(),
                                operand: "RSP cannot be encoded as SIB index".to_string(),
                            });
                        }
                        let disp32 = i32::try_from(*disp).unwrap_or(0);
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_lea_sib_disp_width(
                            dst_reg,
                            Some(base_phys),
                            idx_phys,
                            *scale,
                            disp32,
                            DispSize::Auto,
                            OpWidth::W64,
                        );
                        if i32::try_from(*disp).is_err() {
                            let (tmp, pushed) = self.acquire_scratch_gpr(&[dst_reg])?;
                            {
                                let mut e = X86Emitter::new(&mut self.code);
                                e.emit_mov_ri_imm64(tmp, *disp);
                                e.emit_lea_sib_disp_width(
                                    dst_reg,
                                    Some(dst_reg),
                                    tmp,
                                    1,
                                    0,
                                    DispSize::Auto,
                                    OpWidth::W64,
                                );
                            }
                            self.release_materialized_src(tmp, pushed);
                        }
                    }
                    (Some(b), None) => {
                        let base_phys = self.get_reg(*b)?;
                        if let Ok(d32) = i32::try_from(*disp) {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            emitter.emit_lea_disp_width(
                                dst_reg,
                                base_phys,
                                d32,
                                DispSize::Auto,
                                OpWidth::W64,
                            );
                        } else {
                            let (tmp, pushed) = self.acquire_scratch_gpr(&[dst_reg, base_phys])?;
                            {
                                let mut e = X86Emitter::new(&mut self.code);
                                e.emit_mov_ri_imm64(tmp, *disp);
                                e.emit_lea_sib_disp_width(
                                    dst_reg,
                                    Some(base_phys),
                                    tmp,
                                    1,
                                    0,
                                    DispSize::Auto,
                                    OpWidth::W64,
                                );
                            }
                            self.release_materialized_src(tmp, pushed);
                        }
                    }
                    (None, Some(idx)) => {
                        let idx_phys = self.get_reg(*idx)?;
                        if idx_phys == PhysReg::Rsp {
                            return Err(LowerError::InvalidOperand {
                                op: "Lea".to_string(),
                                operand: "RSP cannot be encoded as SIB index".to_string(),
                            });
                        }
                        let disp32 = i32::try_from(*disp).unwrap_or(0);
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_lea_sib_disp_width(
                            dst_reg,
                            None,
                            idx_phys,
                            *scale,
                            disp32,
                            DispSize::Auto,
                            OpWidth::W64,
                        );
                        if i32::try_from(*disp).is_err() {
                            let (tmp, pushed) = self.acquire_scratch_gpr(&[dst_reg])?;
                            {
                                let mut e = X86Emitter::new(&mut self.code);
                                e.emit_mov_ri_imm64(tmp, *disp);
                                e.emit_lea_sib_disp_width(
                                    dst_reg,
                                    Some(dst_reg),
                                    tmp,
                                    1,
                                    0,
                                    DispSize::Auto,
                                    OpWidth::W64,
                                );
                            }
                            self.release_materialized_src(tmp, pushed);
                        }
                    }
                    (None, None) => {
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_mov_ri(dst_reg, *disp, OpWidth::W64);
                    }
                }
                // Add GuestRegs.{fs,gs}_base via flag-preserving LEA.
                let (seg_tmp, pushed) = self.acquire_scratch_gpr(&[dst_reg])?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_rm(seg_tmp, PhysReg::Rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
                    e.emit_mov_rm(seg_tmp, seg_tmp, seg_off, OpWidth::W64);
                    e.emit_lea_sib_disp_width(
                        dst_reg,
                        Some(dst_reg),
                        seg_tmp,
                        1,
                        0,
                        DispSize::Auto,
                        width,
                    );
                }
                self.release_materialized_src(seg_tmp, pushed);
            }
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("Lea with {addr:?} address"),
                });
            }
        }
        Ok(())
    }

    /// Acquire a scratch GPR not in `excluded`. If the allocator has a free
    /// register, borrows it; otherwise pushes a non-excluded allocatable GPR
    /// onto the stack (flag-neutral) and returns `(reg, true)`.
    pub(crate) fn acquire_scratch_gpr(
        &mut self,
        excluded: &[PhysReg],
    ) -> Result<(PhysReg, bool), LowerError> {
        if let Some(reg) = self.regalloc.try_alloc_temp_excluding(excluded) {
            return Ok((reg, false));
        }
        let reg = [PhysReg::R11, PhysReg::R10, PhysReg::R9]
            .into_iter()
            .chain(PhysReg::ALLOCATABLE)
            .find(|r| !excluded.contains(r))
            .ok_or_else(|| LowerError::RegisterAllocationFailed {
                reason: "no non-excluded allocatable GPR for scratch".to_string(),
            })?;
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_push(reg);
        Ok((reg, true))
    }

    /// Release a scratch GPR returned by [`Self::acquire_scratch_gpr`] or
    /// [`Self::materialize_src_operand`] without modifying `RFLAGS`.
    pub(crate) fn release_materialized_src(&mut self, reg: PhysReg, pushed: bool) {
        if pushed {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_pop(reg);
        } else {
            self.regalloc.free_temp(reg);
        }
    }

    /// Materialize a `SrcOperand::Shifted`, `SrcOperand::Extended`, or
    /// `SrcOperand::Imm64` into a dedicated scratch register while preserving
    /// `RFLAGS` (including incoming `CF` for `ShiftOp::Rrx` and `Adc`/`Sbb`).
    pub(crate) fn materialize_src_operand(
        &mut self,
        src: &SrcOperand,
        width: OpWidth,
        excluded: &[PhysReg],
    ) -> Result<(PhysReg, bool), LowerError> {
        match src {
            SrcOperand::Shifted { reg, shift, amount } => {
                let src_reg = self.get_reg(*reg)?;
                let mut ex = excluded.to_vec();
                if !ex.contains(&src_reg) {
                    ex.push(src_reg);
                }
                let (scratch, pushed) = self.acquire_scratch_gpr(&ex)?;
                self.code.emit_u8(0x9C); // pushfq (preserves incoming CF for Rrx too!)
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_rr(scratch, src_reg, OpWidth::W64);
                    match shift {
                        ShiftOp::Rrx => e.emit_rcr_ri(scratch, 1, width),
                        _ if *amount == 0 => {}
                        ShiftOp::Lsl => e.emit_shl_ri(scratch, *amount, width),
                        ShiftOp::Lsr => e.emit_shr_ri(scratch, *amount, width),
                        ShiftOp::Asr => e.emit_sar_ri(scratch, *amount, width),
                        ShiftOp::Ror => e.emit_ror_ri(scratch, *amount, width),
                    }
                }
                self.code.emit_u8(0x9D); // popfq
                Ok((scratch, pushed))
            }
            SrcOperand::Extended { reg, extend, shift } => {
                use crate::smir::ir::types::ExtendOp;
                let src_reg = self.get_reg(*reg)?;
                let mut ex = excluded.to_vec();
                if !ex.contains(&src_reg) {
                    ex.push(src_reg);
                }
                let (scratch, pushed) = self.acquire_scratch_gpr(&ex)?;
                self.code.emit_u8(0x9C); // pushfq
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    match extend {
                        ExtendOp::Uxtb => e.emit_movzx(scratch, src_reg, OpWidth::W8, OpWidth::W64),
                        ExtendOp::Uxth => {
                            e.emit_movzx(scratch, src_reg, OpWidth::W16, OpWidth::W64)
                        }
                        ExtendOp::Uxtw => e.emit_mov_rr(scratch, src_reg, OpWidth::W32),
                        ExtendOp::Uxtx => e.emit_mov_rr(scratch, src_reg, OpWidth::W64),
                        ExtendOp::Sxtb => e.emit_movsx(scratch, src_reg, OpWidth::W8, OpWidth::W64),
                        ExtendOp::Sxth => {
                            e.emit_movsx(scratch, src_reg, OpWidth::W16, OpWidth::W64)
                        }
                        ExtendOp::Sxtw => {
                            e.emit_movsx(scratch, src_reg, OpWidth::W32, OpWidth::W64)
                        }
                        ExtendOp::Sxtx => e.emit_mov_rr(scratch, src_reg, OpWidth::W64),
                    }
                    if *shift != 0 {
                        e.emit_shl_ri(scratch, *shift, width);
                    }
                }
                self.code.emit_u8(0x9D); // popfq
                Ok((scratch, pushed))
            }
            SrcOperand::Imm64(val) | SrcOperand::Imm(val) => {
                let (scratch, pushed) = self.acquire_scratch_gpr(excluded)?;
                let mut e = X86Emitter::new(&mut self.code);
                if i32::try_from(*val).is_ok() {
                    e.emit_mov_ri(scratch, *val, OpWidth::W64);
                } else {
                    e.emit_mov_ri_imm64(scratch, *val);
                }
                Ok((scratch, pushed))
            }
            SrcOperand::Reg(r) => {
                let src_reg = self.get_reg(*r)?;
                let mut ex = excluded.to_vec();
                if !ex.contains(&src_reg) {
                    ex.push(src_reg);
                }
                let (scratch, pushed) = self.acquire_scratch_gpr(&ex)?;
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(scratch, src_reg, OpWidth::W64);
                Ok((scratch, pushed))
            }
        }
    }

    pub(crate) fn lower_op_data_movement(
        &mut self,
        op: &crate::smir::ir::ops::SmirOp,
    ) -> Result<(), LowerError> {
        let alu_hint = match op.x86_hint {
            Some(X86OpHint::AluEncoding(enc)) => Some(enc),
            _ => None,
        };

        match &op.kind {
            // ================================================================
            // Data Movement
            // ================================================================
            OpKind::Mov { dst, src, width } => {
                if Self::mov_touches_state_backed_gpr(&op.kind) {
                    return self.lower_state_backed_gpr_mov(*dst, src, *width);
                }
                let dst_reg = self.get_dst_reg(*dst)?;
                let use_modrm_imm = matches!(op.x86_hint, Some(X86OpHint::MovImmModRm));
                match src {
                    SrcOperand::Reg(r) => {
                        let src_reg = self.get_reg(*r)?;
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_mov_rr(dst_reg, src_reg, *width);
                    }
                    SrcOperand::Imm(val) => {
                        let mut emitter = X86Emitter::new(&mut self.code);
                        if use_modrm_imm {
                            emitter.emit_mov_rm_imm(dst_reg, *val, *width);
                        } else {
                            emitter.emit_mov_ri(dst_reg, *val, *width);
                        }
                    }
                    SrcOperand::Imm64(val) => {
                        let mut emitter = X86Emitter::new(&mut self.code);
                        if *width == OpWidth::W64 {
                            emitter.emit_mov_ri_imm64(dst_reg, *val);
                        } else {
                            emitter.emit_mov_ri(dst_reg, *val, *width);
                        }
                    }
                    _ => {
                        let (src_reg, pushed) =
                            self.materialize_src_operand(src, *width, &[dst_reg])?;
                        {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            emitter.emit_mov_rr(dst_reg, src_reg, *width);
                        }
                        self.release_materialized_src(src_reg, pushed);
                    }
                }
            }

            OpKind::Lea { dst, addr } => self.lower_lea_width(*dst, addr, OpWidth::W64)?,
            OpKind::X86Lea { dst, addr, width } => {
                if x86_state_backed_gpr_lea_candidate(op) {
                    if !x86_state_backed_gpr_lea_valid(op) {
                        return Err(LowerError::InvalidOperand {
                            op: "state-backed LEA".to_string(),
                            operand: format!("invalid x86 GPR effective address {width:?}"),
                        });
                    }
                    return self.lower_state_backed_gpr_lea(*dst, addr, *width);
                }
                self.lower_lea_width(*dst, addr, *width)?;
            }

            OpKind::Xchg { reg1, reg2, width } => {
                if x86_state_backed_gpr_xchg_candidate(op) {
                    if !x86_state_backed_gpr_xchg_valid(op) {
                        return Err(LowerError::InvalidOperand {
                            op: "state-backed Xchg".to_string(),
                            operand: format!("invalid x86 GPR exchange {width:?}"),
                        });
                    }
                    return self.lower_state_backed_gpr_xchg(*reg1, *reg2, *width);
                }
                if !matches!(
                    width,
                    OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64
                ) {
                    return Err(LowerError::InvalidOperand {
                        op: "Xchg".to_string(),
                        operand: format!("unsupported width {width:?}"),
                    });
                }
                let reg1 = self.get_dst_reg(*reg1)?;
                let reg2 = self.get_dst_reg(*reg2)?;
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_xchg(reg1, reg2, *width);
            }

            OpKind::CMove {
                dst,
                src,
                cond,
                width,
            } => {
                if x86_state_backed_gpr_cmove_candidate(op) {
                    if !x86_state_backed_gpr_cmove_valid(op) {
                        return Err(LowerError::InvalidOperand {
                            op: "state-backed CMOVcc".to_string(),
                            operand: format!("invalid x86 GPR conditional move {width:?}"),
                        });
                    }
                    return self.lower_state_backed_gpr_cmove(*dst, *src, *cond, *width);
                }
                let dst_reg = self.get_dst_reg(*dst)?;
                let src_reg = self.get_reg(*src)?;
                let x86_cond = X86Cond::from_condition(*cond);

                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_cmovcc(x86_cond, dst_reg, src_reg, *width);
            }

            OpKind::Select {
                dst,
                cond,
                src_true,
                src_false,
                width,
            } => {
                if x86_state_backed_gpr_select_candidate(op) {
                    if !x86_state_backed_gpr_select_valid(op) {
                        return Err(LowerError::InvalidOperand {
                            op: "state-backed Select".to_string(),
                            operand: format!("invalid x86 GPR select {width:?}"),
                        });
                    }
                    return self
                        .lower_state_backed_gpr_select(*dst, *cond, *src_true, *src_false, *width);
                }
                let dst_reg = self.get_dst_reg(*dst)?;
                let cond_reg = self.get_reg(*cond)?;
                let true_reg = self.get_reg(*src_true)?;
                let false_reg = self.get_reg(*src_false)?;
                Self::ensure_flag_stack_operands_safe(
                    "Select",
                    &[dst_reg, cond_reg, true_reg, false_reg],
                )?;

                self.code.emit_u8(0x9C); // pushfq
                {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_test_rr(cond_reg, cond_reg, OpWidth::W64);
                    if dst_reg == true_reg {
                        emitter.emit_cmovcc(X86Cond::E, dst_reg, false_reg, *width);
                    } else if dst_reg == false_reg {
                        emitter.emit_cmovcc(X86Cond::Ne, dst_reg, true_reg, *width);
                    } else {
                        emitter.emit_mov_rr(dst_reg, false_reg, *width);
                        emitter.emit_cmovcc(X86Cond::Ne, dst_reg, true_reg, *width);
                    }
                }
                self.code.emit_u8(0x9D); // popfq
            }

            _ => return self.lower_op_integer_arithmetic(op),
        }

        Ok(())
    }
}
