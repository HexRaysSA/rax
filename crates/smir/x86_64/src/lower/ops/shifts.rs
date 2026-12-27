//! Shift lowering

use crate::lower::*;

use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{OpKind, X86OpHint};
use rax_smir::ir::types::{OpWidth, SrcOperand, VReg};

use crate::LowerError;
use crate::regalloc::PhysReg;

impl X86_64Lowerer {
    /// Emit `SHLD`/`SHRD dst, src, amt_reg` for any count GPR while preserving
    /// `RCX` (when `amt_reg != RCX` and `dst != RCX`) and output `RFLAGS`.
    fn emit_double_shift_by_gpr(
        &mut self,
        dst_reg: PhysReg,
        src_reg: PhysReg,
        amt_reg: PhysReg,
        width: OpWidth,
        left: bool,
    ) -> Result<(), LowerError> {
        let emit_shift = |e: &mut X86Emitter<'_>, d: PhysReg, s: PhysReg| {
            if left {
                e.emit_shld_rr_cl(d, s, width);
            } else {
                e.emit_shrd_rr_cl(d, s, width);
            }
        };
        if amt_reg == PhysReg::Rcx {
            let mut emitter = X86Emitter::new(&mut self.code);
            emit_shift(&mut emitter, dst_reg, src_reg);
            return Ok(());
        }
        if dst_reg != PhysReg::Rcx && src_reg != PhysReg::Rcx {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_push(PhysReg::Rcx);
            emitter.emit_mov_rr(PhysReg::Rcx, amt_reg, OpWidth::W64);
            emit_shift(&mut emitter, dst_reg, src_reg);
            emitter.emit_pop(PhysReg::Rcx);
            return Ok(());
        }
        // Handle dst == RCX and/or src == RCX via non-RCX scratch registers.
        let mut ex = vec![PhysReg::Rcx, dst_reg, src_reg, amt_reg];
        let d_scratch = if dst_reg == PhysReg::Rcx {
            let (reg, pushed) = self.acquire_scratch_gpr(&ex)?;
            ex.push(reg);
            Some((reg, pushed))
        } else {
            None
        };
        let s_scratch = if src_reg == PhysReg::Rcx {
            if let Some((d_reg, _)) = d_scratch {
                // dst == src == RCX: share the same moved copy!
                Some((d_reg, false, true))
            } else {
                let (reg, pushed) = self.acquire_scratch_gpr(&ex)?;
                Some((reg, pushed, false))
            }
        } else {
            None
        };
        let eff_dst = d_scratch.map_or(dst_reg, |(r, _)| r);
        let eff_src = s_scratch.map_or(src_reg, |(r, _, _)| r);
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            if let Some((d_reg, _)) = d_scratch {
                emitter.emit_mov_rr(d_reg, PhysReg::Rcx, OpWidth::W64);
            }
            if let Some((s_reg, _, shared)) = s_scratch {
                if !shared {
                    emitter.emit_mov_rr(s_reg, PhysReg::Rcx, OpWidth::W64);
                }
            }
            if dst_reg != PhysReg::Rcx {
                emitter.emit_push(PhysReg::Rcx);
            }
            emitter.emit_mov_rr(PhysReg::Rcx, amt_reg, OpWidth::W64);
            emit_shift(&mut emitter, eff_dst, eff_src);
            if dst_reg == PhysReg::Rcx {
                emitter.emit_mov_rr(PhysReg::Rcx, eff_dst, width);
            } else {
                emitter.emit_pop(PhysReg::Rcx);
            }
        }
        if let Some((s_reg, s_pushed, shared)) = s_scratch {
            if !shared {
                self.release_materialized_src(s_reg, s_pushed);
            }
        }
        if let Some((d_reg, d_pushed)) = d_scratch {
            self.release_materialized_src(d_reg, d_pushed);
        }
        Ok(())
    }

    /// Shift or rotate with an operand in the state block, in place if the width
    /// allows it.
    fn lower_state_shift(
        &mut self,
        kind: ShiftRegOp,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        if self.lower_in_place_shift(kind, dst, src, amount, width, flags) {
            return Ok(());
        }
        match kind {
            ShiftRegOp::Rol | ShiftRegOp::Ror => {
                let right = matches!(kind, ShiftRegOp::Ror);
                self.lower_state_backed_gpr_rotate(dst, src, amount, width, flags, right)
            }
            _ => self.lower_state_backed_gpr_shift(dst, src, amount, width, flags, kind),
        }
    }

    pub(crate) fn lower_op_shifts(
        &mut self,
        op: &rax_smir::ir::ops::SmirOp,
    ) -> Result<(), LowerError> {
        let alu_hint = match op.x86_hint {
            Some(X86OpHint::AluEncoding(enc)) => Some(enc),
            _ => None,
        };

        match &op.kind {
            // ================================================================
            // Shifts
            // ================================================================
            OpKind::Shl {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                if matches!(op.x86_hint, Some(X86OpHint::ShiftGroup6)) {
                    return self.lower_x86_shift_group6(op);
                }
                if x86_state_backed_gpr_shift_candidate(op) {
                    if !x86_state_backed_gpr_shift_valid(op) {
                        return Err(LowerError::InvalidOperand {
                            op: "state-backed Shl".to_string(),
                            operand: format!(
                                "invalid x86 GPR shift {dst:?} {src:?} {amount:?} {width:?} {flags:?}"
                            ),
                        });
                    }
                    return self.lower_state_shift(
                        ShiftRegOp::Shl,
                        *dst,
                        *src,
                        amount,
                        *width,
                        *flags,
                    );
                }
                self.lower_shift_reg_op(ShiftRegOp::Shl, *dst, *src, amount, *width, *flags)?;
            }

            OpKind::Shr {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                if x86_state_backed_gpr_shift_candidate(op) {
                    if !x86_state_backed_gpr_shift_valid(op) {
                        return Err(LowerError::InvalidOperand {
                            op: "state-backed Shr".to_string(),
                            operand: format!(
                                "invalid x86 GPR shift {dst:?} {src:?} {amount:?} {width:?} {flags:?}"
                            ),
                        });
                    }
                    return self.lower_state_shift(
                        ShiftRegOp::Shr,
                        *dst,
                        *src,
                        amount,
                        *width,
                        *flags,
                    );
                }
                self.lower_shift_reg_op(ShiftRegOp::Shr, *dst, *src, amount, *width, *flags)?;
            }

            OpKind::Sar {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                if x86_state_backed_gpr_shift_candidate(op) {
                    if !x86_state_backed_gpr_shift_valid(op) {
                        return Err(LowerError::InvalidOperand {
                            op: "state-backed Sar".to_string(),
                            operand: format!(
                                "invalid x86 GPR shift {dst:?} {src:?} {amount:?} {width:?} {flags:?}"
                            ),
                        });
                    }
                    return self.lower_state_shift(
                        ShiftRegOp::Sar,
                        *dst,
                        *src,
                        amount,
                        *width,
                        *flags,
                    );
                }
                self.lower_shift_reg_op(ShiftRegOp::Sar, *dst, *src, amount, *width, *flags)?;
            }

            OpKind::Rol {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                if x86_state_backed_gpr_rotate_candidate(op) {
                    if !x86_state_backed_gpr_rotate_valid(op) {
                        return Err(LowerError::InvalidOperand {
                            op: "state-backed Rol".to_string(),
                            operand: format!(
                                "invalid x86 GPR rotate {dst:?} {src:?} {amount:?} {width:?} {flags:?}"
                            ),
                        });
                    }
                    return self.lower_state_shift(
                        ShiftRegOp::Rol,
                        *dst,
                        *src,
                        amount,
                        *width,
                        *flags,
                    );
                }
                self.lower_shift_reg_op(ShiftRegOp::Rol, *dst, *src, amount, *width, *flags)?;
            }

            OpKind::Ror {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                if x86_state_backed_gpr_rotate_candidate(op) {
                    if !x86_state_backed_gpr_rotate_valid(op) {
                        return Err(LowerError::InvalidOperand {
                            op: "state-backed Ror".to_string(),
                            operand: format!(
                                "invalid x86 GPR rotate {dst:?} {src:?} {amount:?} {width:?} {flags:?}"
                            ),
                        });
                    }
                    return self.lower_state_shift(
                        ShiftRegOp::Ror,
                        *dst,
                        *src,
                        amount,
                        *width,
                        *flags,
                    );
                }
                self.lower_shift_reg_op(ShiftRegOp::Ror, *dst, *src, amount, *width, *flags)?;
            }

            OpKind::Rcl {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                if x86_state_backed_gpr_carry_rotate_candidate(op) {
                    if !x86_state_backed_gpr_carry_rotate_valid(op) {
                        return Err(LowerError::InvalidOperand {
                            op: "state-backed Rcl".to_string(),
                            operand: format!(
                                "invalid x86 GPR carry rotate {dst:?} {src:?} {amount:?} {width:?} {flags:?}"
                            ),
                        });
                    }
                    return self.lower_state_backed_gpr_carry_rotate(
                        *dst, *src, amount, *width, *flags, false,
                    );
                }
                self.lower_shift_reg_op(ShiftRegOp::Rcl, *dst, *src, amount, *width, *flags)?;
            }

            OpKind::Rcr {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                if x86_state_backed_gpr_carry_rotate_candidate(op) {
                    if !x86_state_backed_gpr_carry_rotate_valid(op) {
                        return Err(LowerError::InvalidOperand {
                            op: "state-backed Rcr".to_string(),
                            operand: format!(
                                "invalid x86 GPR carry rotate {dst:?} {src:?} {amount:?} {width:?} {flags:?}"
                            ),
                        });
                    }
                    return self.lower_state_backed_gpr_carry_rotate(
                        *dst, *src, amount, *width, *flags, true,
                    );
                }
                self.lower_shift_reg_op(ShiftRegOp::Rcr, *dst, *src, amount, *width, *flags)?;
            }

            OpKind::Shld {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                if x86_state_backed_gpr_double_shift_candidate(op) {
                    if !x86_state_backed_gpr_double_shift_valid(op) {
                        return Err(LowerError::InvalidOperand {
                            op: "state-backed Shld".to_string(),
                            operand: format!(
                                "invalid x86 GPR double shift {dst:?} {src:?} {amount:?} {width:?} {flags:?}"
                            ),
                        });
                    }
                    return self.lower_state_backed_gpr_double_shift(
                        *dst, *dst, *src, amount, *width, *flags, true,
                    );
                }
                let dst_reg = self.get_dst_reg(*dst)?;
                let src_reg = self.get_reg(*src)?;
                let preserve_flags = !flags.updates_any();
                if preserve_flags {
                    self.code.emit_u8(0x9C); // pushfq
                }

                match amount {
                    SrcOperand::Imm(val) => {
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_shld_rr_imm(dst_reg, src_reg, *val as u8, *width);
                    }
                    SrcOperand::Reg(r) => {
                        let amt_reg = self.get_reg(*r)?;
                        self.emit_double_shift_by_gpr(dst_reg, src_reg, amt_reg, *width, true)?;
                    }
                    _ => {
                        let (amt_reg, pushed) = self.materialize_src_operand(
                            amount,
                            OpWidth::W64,
                            &[dst_reg, src_reg],
                        )?;
                        self.emit_double_shift_by_gpr(dst_reg, src_reg, amt_reg, *width, true)?;
                        self.release_materialized_src(amt_reg, pushed);
                    }
                }
                if preserve_flags {
                    self.code.emit_u8(0x9D); // popfq
                }
            }

            OpKind::Shrd {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                if x86_state_backed_gpr_double_shift_candidate(op) {
                    if !x86_state_backed_gpr_double_shift_valid(op) {
                        return Err(LowerError::InvalidOperand {
                            op: "state-backed Shrd".to_string(),
                            operand: format!(
                                "invalid x86 GPR double shift {dst:?} {src:?} {amount:?} {width:?} {flags:?}"
                            ),
                        });
                    }
                    return self.lower_state_backed_gpr_double_shift(
                        *dst, *dst, *src, amount, *width, *flags, false,
                    );
                }
                let dst_reg = self.get_dst_reg(*dst)?;
                let src_reg = self.get_reg(*src)?;
                let preserve_flags = !flags.updates_any();
                if preserve_flags {
                    self.code.emit_u8(0x9C); // pushfq
                }

                match amount {
                    SrcOperand::Imm(val) => {
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_shrd_rr_imm(dst_reg, src_reg, *val as u8, *width);
                    }
                    SrcOperand::Reg(r) => {
                        let amt_reg = self.get_reg(*r)?;
                        self.emit_double_shift_by_gpr(dst_reg, src_reg, amt_reg, *width, false)?;
                    }
                    _ => {
                        let (amt_reg, pushed) = self.materialize_src_operand(
                            amount,
                            OpWidth::W64,
                            &[dst_reg, src_reg],
                        )?;
                        self.emit_double_shift_by_gpr(dst_reg, src_reg, amt_reg, *width, false)?;
                        self.release_materialized_src(amt_reg, pushed);
                    }
                }
                if preserve_flags {
                    self.code.emit_u8(0x9D); // popfq
                }
            }

            OpKind::X86NddDoubleShift {
                dst,
                base,
                fill,
                amount,
                width,
                left,
                flags,
            } => {
                if x86_state_backed_gpr_double_shift_candidate(op) {
                    if !x86_state_backed_gpr_double_shift_valid(op) {
                        return Err(LowerError::InvalidOperand {
                            op: "state-backed X86NddDoubleShift".to_string(),
                            operand: format!(
                                "invalid x86 GPR NDD double shift {dst:?} {base:?} {fill:?} {amount:?} {width:?} {flags:?}"
                            ),
                        });
                    }
                    return self.lower_state_backed_gpr_double_shift(
                        *dst, *base, *fill, amount, *width, *flags, *left,
                    );
                }
                self.lower_x86_ndd_double_shift(*dst, *base, *fill, amount, *width, *left, *flags)?
            }

            _ => return self.lower_op_comparisons(op),
        }

        Ok(())
    }
}
