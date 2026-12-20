//! Generic SMIR scalar, bitfield, pair-memory, and atomic lowering for the
//! standalone `X86_64Lowerer` (Track D).
//!
//! All operations here are flag-preserving (except `Cmn`, which architecturally
//! defines RFLAGS), alias-safe across arbitrary input/output register overlaps,
//! and fail-closed on unsupported widths or `mem_helpers` direct-memory bypasses.

use crate::smir::ir::ops::{OpKind, SmirOp};
use crate::smir::ir::types::{
    Address, AtomicOp, DispSize, ExtendOp, MemWidth, MemoryOrder, OpWidth, ShiftOp, SrcOperand,
    VReg,
};
use crate::smir::lower::LowerError;
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::{X86_64Lowerer, X86Cond, X86Emitter};

impl X86_64Lowerer {
    /// Dispatch Track D generic scalar, bit-manipulation, pair-memory, and
    /// standalone atomic operations. Returns `Ok(true)` if handled.
    pub(crate) fn try_lower_generic_ext(&mut self, op: &SmirOp) -> Result<bool, LowerError> {
        match &op.kind {
            OpKind::Cmn { src1, src2, width } => {
                self.lower_cmn(*src1, src2, *width)?;
                Ok(true)
            }
            OpKind::MulAdd {
                dst,
                acc,
                src1,
                src2,
                width,
            } => {
                self.lower_mul_acc(*dst, *acc, *src1, *src2, *width, false)?;
                Ok(true)
            }
            OpKind::MulSub {
                dst,
                acc,
                src1,
                src2,
                width,
            } => {
                self.lower_mul_acc(*dst, *acc, *src1, *src2, *width, true)?;
                Ok(true)
            }
            OpKind::Rbit { dst, src, width } => {
                self.lower_rbit(*dst, *src, *width)?;
                Ok(true)
            }
            OpKind::Bfx {
                dst,
                src,
                lsb,
                width_bits,
                sign_extend,
                op_width,
            } => {
                self.lower_bfx(*dst, *src, *lsb, *width_bits, *sign_extend, *op_width)?;
                Ok(true)
            }
            OpKind::Bfi {
                dst,
                dst_in,
                src,
                lsb,
                width_bits,
                op_width,
            } => {
                self.lower_bfi(*dst, *dst_in, *src, *lsb, *width_bits, *op_width)?;
                Ok(true)
            }
            OpKind::Truncate {
                dst,
                src,
                from_width: _,
                to_width,
            } => {
                self.lower_truncate(*dst, *src, *to_width)?;
                Ok(true)
            }
            OpKind::LoadPair {
                dst1,
                dst2,
                addr,
                width,
            } => {
                if self.mem_helpers {
                    self.lower_load_pair_mem_helpers(op.guest_pc, *dst1, *dst2, addr, *width)?;
                } else {
                    self.lower_load_pair(*dst1, *dst2, addr, *width)?;
                }
                Ok(true)
            }
            OpKind::StorePair {
                src1,
                src2,
                addr,
                width,
            } => {
                if self.mem_helpers {
                    self.lower_store_pair_mem_helpers(op.guest_pc, *src1, *src2, addr, *width)?;
                } else {
                    self.lower_store_pair(*src1, *src2, addr, *width)?;
                }
                Ok(true)
            }
            OpKind::AtomicLoad {
                dst,
                addr,
                width,
                order,
            } => {
                if self.mem_helpers {
                    self.lower_atomic_load_mem_helpers(op.guest_pc, *dst, addr, *width, *order)?;
                } else {
                    self.lower_atomic_load(*dst, addr, *width, *order)?;
                }
                Ok(true)
            }
            OpKind::AtomicStore {
                src,
                addr,
                width,
                order,
            } => {
                if self.mem_helpers {
                    self.lower_atomic_store_mem_helpers(op.guest_pc, *src, addr, *width, *order)?;
                } else {
                    self.lower_atomic_store(*src, addr, *width, *order)?;
                }
                Ok(true)
            }
            OpKind::AtomicRmw {
                dst,
                addr,
                src,
                op: atomic_op,
                width,
                order,
            } => {
                self.lower_atomic_rmw(*dst, addr, *src, *atomic_op, *width, *order)?;
                Ok(true)
            }
            OpKind::Cas {
                dst,
                success,
                addr,
                expected,
                new_val,
                width,
                order,
            } => {
                if self.mem_helpers {
                    self.lower_cas_mem_helpers(
                        op.guest_pc,
                        *dst,
                        *success,
                        addr,
                        *expected,
                        *new_val,
                        *width,
                        *order,
                    )?;
                } else {
                    self.lower_cas(*dst, *success, addr, *expected, *new_val, *width, *order)?;
                }
                Ok(true)
            }
            OpKind::CasPair {
                dst_lo,
                dst_hi,
                success,
                addr,
                expected_lo,
                expected_hi,
                new_lo,
                new_hi,
                order,
                failure_order: _,
            } => {
                if self.mem_helpers {
                    self.lower_cas_pair_mem_helpers(
                        op.guest_pc,
                        *dst_lo,
                        *dst_hi,
                        *success,
                        addr,
                        *expected_lo,
                        *expected_hi,
                        *new_lo,
                        *new_hi,
                        *order,
                    )?;
                } else {
                    self.lower_cas_pair(
                        *dst_lo,
                        *dst_hi,
                        *success,
                        addr,
                        *expected_lo,
                        *expected_hi,
                        *new_lo,
                        *new_hi,
                        *order,
                    )?;
                }
                Ok(true)
            }
            OpKind::Prefetch { addr, write } => {
                self.lower_prefetch(addr, *write)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    // ------------------------------------------------------------------------
    // Snapshot helpers: push a fixed set of scratch GPRs so any operand/dst
    // aliasing is resolved cleanly against the pre-op register snapshot.
    // ------------------------------------------------------------------------

    fn saved_slot_offset(saved: &[PhysReg], reg: PhysReg) -> Option<i32> {
        // `saved` is pushed in slice order; the last element sits at `[rsp + 0]`.
        saved
            .iter()
            .position(|&r| r == reg)
            .map(|idx| ((saved.len() - 1 - idx) * 8) as i32)
    }

    fn emit_push_saved(&mut self, saved: &[PhysReg]) {
        let mut e = X86Emitter::new(&mut self.code);
        for &r in saved {
            e.emit_push(r);
        }
    }

    fn emit_pop_saved(&mut self, saved: &[PhysReg]) {
        let mut e = X86Emitter::new(&mut self.code);
        for &r in saved.iter().rev() {
            e.emit_pop(r);
        }
    }

    /// Load the pre-op 64-bit value of `orig` into `target`.
    fn emit_load_from_saved(&mut self, target: PhysReg, orig: PhysReg, saved: &[PhysReg]) {
        let mut e = X86Emitter::new(&mut self.code);
        if let Some(off) = Self::saved_slot_offset(saved, orig) {
            e.emit_mov_rm_disp(target, PhysReg::Rsp, off, DispSize::Auto, OpWidth::W64);
        } else {
            e.emit_mov_rr(target, orig, OpWidth::W64);
        }
    }

    /// Commit a 64-bit result in `val` to destination `dst` (writing through
    /// the saved stack slot if `dst` is part of `saved`), honoring `width` for
    /// partial-register updates (`W8`/`W16` preserve upper bits, `W32`
    /// zero-extends to 64 bits, `W64` writes all 64 bits).
    fn emit_store_to_saved_width(
        &mut self,
        dst: PhysReg,
        val: PhysReg,
        width: OpWidth,
        saved: &[PhysReg],
    ) {
        let mut e = X86Emitter::new(&mut self.code);
        if let Some(off) = Self::saved_slot_offset(saved, dst) {
            match width {
                OpWidth::W8 => {
                    e.emit_mov_mr_disp(PhysReg::Rsp, off, DispSize::Auto, val, OpWidth::W8);
                }
                OpWidth::W16 => {
                    e.emit_mov_mr_disp(PhysReg::Rsp, off, DispSize::Auto, val, OpWidth::W16);
                }
                OpWidth::W32 => {
                    e.emit_mov_rr(val, val, OpWidth::W32); // zero-extend to 64-bit
                    e.emit_mov_mr_disp(PhysReg::Rsp, off, DispSize::Auto, val, OpWidth::W64);
                }
                OpWidth::W64 | OpWidth::W128 => {
                    e.emit_mov_mr_disp(PhysReg::Rsp, off, DispSize::Auto, val, OpWidth::W64);
                }
            }
        } else {
            e.emit_mov_rr(dst, val, width);
        }
    }

    /// Commit a full 64-bit value (already zero-extended / masked as needed)
    /// into destination `dst`.
    fn emit_store_to_saved_full(&mut self, dst: PhysReg, val: PhysReg, saved: &[PhysReg]) {
        self.emit_store_to_saved_width(dst, val, OpWidth::W64, saved);
    }

    fn mem_to_op_width(op_name: &str, width: MemWidth) -> Result<OpWidth, LowerError> {
        match width {
            MemWidth::B1 => Ok(OpWidth::W8),
            MemWidth::B2 => Ok(OpWidth::W16),
            MemWidth::B4 => Ok(OpWidth::W32),
            MemWidth::B8 => Ok(OpWidth::W64),
            other => Err(LowerError::UnsupportedOp {
                op: format!("{op_name} width {other:?}"),
            }),
        }
    }

    /// Pre-resolve any `VReg`s referenced inside `addr` before pushing a scratch
    /// snapshot so spills/register allocation happen at the normal stack depth.
    fn resolve_direct_addr(
        &mut self,
        addr: &Address,
        op_name: &str,
    ) -> Result<ResolvedDirectAddr, LowerError> {
        match addr {
            Address::Direct(base) => Ok(ResolvedDirectAddr::BaseOffset {
                base: self.get_reg(*base)?,
                offset: 0,
            }),
            Address::BaseOffset { base, offset, .. } => Ok(ResolvedDirectAddr::BaseOffset {
                base: self.get_reg(*base)?,
                offset: *offset,
            }),
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => {
                if !matches!(*scale, 1 | 2 | 4 | 8) {
                    return Err(LowerError::InvalidOperand {
                        op: op_name.to_string(),
                        operand: format!("invalid scale {scale}"),
                    });
                }
                let base_reg = base.map(|b| self.get_reg(b)).transpose()?;
                let index_reg = self.get_reg(*index)?;
                Ok(ResolvedDirectAddr::BaseIndexScale {
                    base: base_reg,
                    index: index_reg,
                    scale: *scale,
                    disp: *disp,
                })
            }
            Address::Absolute(abs) => Ok(ResolvedDirectAddr::Absolute(*abs)),
            Address::X86Addr32(inner) => Ok(ResolvedDirectAddr::Addr32(Box::new(
                self.resolve_direct_addr(inner, op_name)?,
            ))),
            other => Err(LowerError::UnsupportedOp {
                op: format!("{op_name} with unsupported addressing {other:?}"),
            }),
        }
    }

    /// Materialize a resolved direct address into `target` using `aux` as an
    /// internal temporary (`target != aux`, both in `saved`). May clobber flags.
    fn emit_resolved_addr(
        &mut self,
        target: PhysReg,
        aux: PhysReg,
        resolved: &ResolvedDirectAddr,
        saved: &[PhysReg],
    ) {
        match resolved {
            ResolvedDirectAddr::Absolute(abs) => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_ri(target, *abs as i64, OpWidth::W64);
            }
            ResolvedDirectAddr::BaseOffset { base, offset } => {
                self.emit_load_from_saved(target, *base, saved);
                if *offset != 0 {
                    let mut e = X86Emitter::new(&mut self.code);
                    if let Ok(disp32) = i32::try_from(*offset) {
                        e.emit_lea(target, target, disp32);
                    } else {
                        e.emit_mov_ri_imm64(aux, *offset);
                        e.emit_add_rr(target, aux, OpWidth::W64);
                    }
                }
            }
            ResolvedDirectAddr::BaseIndexScale {
                base,
                index,
                scale,
                disp,
            } => {
                self.emit_load_from_saved(aux, *index, saved);
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    let shift = match *scale {
                        1 => 0,
                        2 => 1,
                        4 => 2,
                        8 => 3,
                        _ => 0,
                    };
                    if shift != 0 {
                        e.emit_shl_ri(aux, shift, OpWidth::W64);
                    }
                }
                if let Some(base_reg) = base {
                    self.emit_load_from_saved(target, *base_reg, saved);
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_add_rr(target, aux, OpWidth::W64);
                } else {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_rr(target, aux, OpWidth::W64);
                }
                if *disp != 0 {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_lea(target, target, *disp);
                }
            }
            ResolvedDirectAddr::Addr32(inner) => {
                self.emit_resolved_addr(target, aux, inner, saved);
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(target, target, OpWidth::W32); // zero-extend 32-bit address
            }
        }
    }

    fn emit_zero_extend_to_64(e: &mut X86Emitter<'_>, reg: PhysReg, width: OpWidth) {
        match width {
            OpWidth::W8 => e.emit_movzx(reg, reg, OpWidth::W8, OpWidth::W64),
            OpWidth::W16 => e.emit_movzx(reg, reg, OpWidth::W16, OpWidth::W64),
            OpWidth::W32 => e.emit_mov_rr(reg, reg, OpWidth::W32),
            OpWidth::W64 | OpWidth::W128 => {}
        }
    }

    fn emit_sign_extend_to_64(e: &mut X86Emitter<'_>, reg: PhysReg, width: OpWidth) {
        match width {
            OpWidth::W8 => e.emit_movsx(reg, reg, OpWidth::W8, OpWidth::W64),
            OpWidth::W16 => e.emit_movsx(reg, reg, OpWidth::W16, OpWidth::W64),
            OpWidth::W32 => e.emit_movsx(reg, reg, OpWidth::W32, OpWidth::W64),
            OpWidth::W64 | OpWidth::W128 => {}
        }
    }

    // ------------------------------------------------------------------------
    // Individual generic op lowerings
    // ------------------------------------------------------------------------

    fn lower_cmn(
        &mut self,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let src1_reg = self.get_reg(src1)?;
        let src2_reg = match src2 {
            SrcOperand::Reg(r)
            | SrcOperand::Shifted { reg: r, .. }
            | SrcOperand::Extended { reg: r, .. } => Some(self.get_reg(*r)?),
            SrcOperand::Imm(_) | SrcOperand::Imm64(_) => None,
        };

        // Preserve all GPRs; only RFLAGS is updated by the final `add`.
        let saved = [PhysReg::Rax, PhysReg::Rcx];
        self.emit_push_saved(&saved);
        self.emit_load_from_saved(PhysReg::Rax, src1_reg, &saved);

        match src2 {
            SrcOperand::Reg(_) => {
                self.emit_load_from_saved(PhysReg::Rcx, src2_reg.unwrap(), &saved);
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_add_rr(PhysReg::Rax, PhysReg::Rcx, width);
            }
            SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) => {
                let mut e = X86Emitter::new(&mut self.code);
                if width == OpWidth::W64 && i32::try_from(*imm).is_err() {
                    e.emit_mov_ri_imm64(PhysReg::Rcx, *imm);
                    e.emit_add_rr(PhysReg::Rax, PhysReg::Rcx, width);
                } else {
                    e.emit_add_ri(PhysReg::Rax, *imm, width);
                }
            }
            SrcOperand::Shifted { shift, amount, .. } => {
                self.emit_load_from_saved(PhysReg::Rcx, src2_reg.unwrap(), &saved);
                let mut e = X86Emitter::new(&mut self.code);
                let amt = *amount;
                if *shift == ShiftOp::Rrx {
                    e.emit_rcr_ri(PhysReg::Rcx, 1, width);
                } else if amt != 0 {
                    match shift {
                        ShiftOp::Lsl => e.emit_shl_ri(PhysReg::Rcx, amt, width),
                        ShiftOp::Lsr => e.emit_shr_ri(PhysReg::Rcx, amt, width),
                        ShiftOp::Asr => e.emit_sar_ri(PhysReg::Rcx, amt, width),
                        ShiftOp::Ror => e.emit_ror_ri(PhysReg::Rcx, amt, width),
                        ShiftOp::Rrx => unreachable!(),
                    }
                }
                e.emit_add_rr(PhysReg::Rax, PhysReg::Rcx, width);
            }
            SrcOperand::Extended { extend, shift, .. } => {
                self.emit_load_from_saved(PhysReg::Rcx, src2_reg.unwrap(), &saved);
                let mut e = X86Emitter::new(&mut self.code);
                match extend {
                    ExtendOp::Uxtb => {
                        e.emit_movzx(PhysReg::Rcx, PhysReg::Rcx, OpWidth::W8, OpWidth::W64)
                    }
                    ExtendOp::Uxth => {
                        e.emit_movzx(PhysReg::Rcx, PhysReg::Rcx, OpWidth::W16, OpWidth::W64)
                    }
                    ExtendOp::Uxtw => e.emit_mov_rr(PhysReg::Rcx, PhysReg::Rcx, OpWidth::W32),
                    ExtendOp::Uxtx => {}
                    ExtendOp::Sxtb => {
                        e.emit_movsx(PhysReg::Rcx, PhysReg::Rcx, OpWidth::W8, OpWidth::W64)
                    }
                    ExtendOp::Sxth => {
                        e.emit_movsx(PhysReg::Rcx, PhysReg::Rcx, OpWidth::W16, OpWidth::W64)
                    }
                    ExtendOp::Sxtw => {
                        e.emit_movsx(PhysReg::Rcx, PhysReg::Rcx, OpWidth::W32, OpWidth::W64)
                    }
                    ExtendOp::Sxtx => {}
                }
                if *shift != 0 {
                    e.emit_shl_ri(PhysReg::Rcx, *shift, width);
                }
                e.emit_add_rr(PhysReg::Rax, PhysReg::Rcx, width);
            }
        }

        // `POP` preserves RFLAGS set by `add`.
        self.emit_pop_saved(&saved);
        Ok(())
    }

    fn lower_mul_acc(
        &mut self,
        dst: VReg,
        acc: VReg,
        src1: VReg,
        src2: VReg,
        width: OpWidth,
        is_sub: bool,
    ) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        let acc_reg = self.get_reg(acc)?;
        let src1_reg = self.get_reg(src1)?;
        let src2_reg = self.get_reg(src2)?;

        let mul_width = if width == OpWidth::W64 {
            OpWidth::W64
        } else {
            OpWidth::W32
        };

        let saved = [PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx];
        self.code.emit_u8(0x9C); // pushfq
        self.emit_push_saved(&saved);

        self.emit_load_from_saved(PhysReg::Rax, src1_reg, &saved);
        self.emit_load_from_saved(PhysReg::Rcx, src2_reg, &saved);
        self.emit_load_from_saved(PhysReg::Rdx, acc_reg, &saved);

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_imul_rr(PhysReg::Rax, PhysReg::Rcx, mul_width);
            if is_sub {
                e.emit_sub_rr(PhysReg::Rdx, PhysReg::Rax, mul_width);
            } else {
                e.emit_add_rr(PhysReg::Rdx, PhysReg::Rax, mul_width);
            }
        }

        self.emit_store_to_saved_width(dst_reg, PhysReg::Rdx, width, &saved);
        self.emit_pop_saved(&saved);
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    fn lower_rbit(&mut self, dst: VReg, src: VReg, width: OpWidth) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        let src_reg = self.get_reg(src)?;

        match width {
            OpWidth::W8 | OpWidth::W16 => {
                // Match `SmirInterpreter`: non-W32/W64 widths return `src` unchanged.
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(dst_reg, src_reg, width);
                return Ok(());
            }
            OpWidth::W32 | OpWidth::W64 => {}
            OpWidth::W128 => {
                return Err(LowerError::InvalidOperand {
                    op: "Rbit".to_string(),
                    operand: "unsupported width W128".to_string(),
                });
            }
        }

        let saved = [PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx];
        self.code.emit_u8(0x9C); // pushfq
        self.emit_push_saved(&saved);
        self.emit_load_from_saved(PhysReg::Rax, src_reg, &saved);

        {
            let mut e = X86Emitter::new(&mut self.code);
            // Reverse bytes first via BSWAP, then 3 SWAR bit-swap rounds within each byte.
            e.emit_bswap(PhysReg::Rax, width);
            let rounds: &[(u64, u8)] = if width == OpWidth::W64 {
                &[
                    (0x0F0F_0F0F_0F0F_0F0Fu64, 4),
                    (0x3333_3333_3333_3333u64, 2),
                    (0x5555_5555_5555_5555u64, 1),
                ]
            } else {
                &[
                    (0x0F0F_0F0Fu64, 4),
                    (0x3333_3333u64, 2),
                    (0x5555_5555u64, 1),
                ]
            };
            for &(mask, shift) in rounds {
                e.emit_mov_rr(PhysReg::Rcx, PhysReg::Rax, width);
                e.emit_mov_ri(PhysReg::Rdx, mask as i64, width);
                e.emit_and_rr(PhysReg::Rax, PhysReg::Rdx, width);
                e.emit_shl_ri(PhysReg::Rax, shift, width);
                e.emit_shr_ri(PhysReg::Rcx, shift, width);
                e.emit_and_rr(PhysReg::Rcx, PhysReg::Rdx, width);
                e.emit_or_rr(PhysReg::Rax, PhysReg::Rcx, width);
            }
        }

        self.emit_store_to_saved_width(dst_reg, PhysReg::Rax, width, &saved);
        self.emit_pop_saved(&saved);
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    fn lower_bfx(
        &mut self,
        dst: VReg,
        src: VReg,
        lsb: u8,
        width_bits: u8,
        sign_extend: bool,
        op_width: OpWidth,
    ) -> Result<(), LowerError> {
        if lsb >= 64 || width_bits == 0 || width_bits > 64 {
            return Err(LowerError::InvalidOperand {
                op: "Bfx".to_string(),
                operand: format!("invalid bitfield lsb={lsb} width_bits={width_bits}"),
            });
        }
        let dst_reg = self.get_dst_reg(dst)?;
        let src_reg = self.get_reg(src)?;

        let saved = [PhysReg::Rax, PhysReg::Rcx];
        self.code.emit_u8(0x9C); // pushfq
        self.emit_push_saved(&saved);
        self.emit_load_from_saved(PhysReg::Rax, src_reg, &saved);

        {
            let mut e = X86Emitter::new(&mut self.code);
            if lsb != 0 {
                e.emit_shr_ri(PhysReg::Rax, lsb, OpWidth::W64);
            }
            if width_bits < 64 {
                if sign_extend {
                    let shift = 64 - width_bits;
                    e.emit_shl_ri(PhysReg::Rax, shift, OpWidth::W64);
                    e.emit_sar_ri(PhysReg::Rax, shift, OpWidth::W64);
                } else {
                    let mask = (1u64 << width_bits) - 1;
                    e.emit_mov_ri(PhysReg::Rcx, mask as i64, OpWidth::W64);
                    e.emit_and_rr(PhysReg::Rax, PhysReg::Rcx, OpWidth::W64);
                }
            }
            // Match `SmirInterpreter::execute_op_bit`: `ctx.write_vreg(*dst, result & op_width.mask())`.
            Self::emit_zero_extend_to_64(&mut e, PhysReg::Rax, op_width);
        }

        self.emit_store_to_saved_full(dst_reg, PhysReg::Rax, &saved);
        self.emit_pop_saved(&saved);
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    fn lower_bfi(
        &mut self,
        dst: VReg,
        dst_in: VReg,
        src: VReg,
        lsb: u8,
        width_bits: u8,
        op_width: OpWidth,
    ) -> Result<(), LowerError> {
        if lsb >= 64 || width_bits == 0 || width_bits > 64 {
            return Err(LowerError::InvalidOperand {
                op: "Bfi".to_string(),
                operand: format!("invalid bitfield lsb={lsb} width_bits={width_bits}"),
            });
        }
        let dst_reg = self.get_dst_reg(dst)?;
        let dst_in_reg = self.get_reg(dst_in)?;
        let src_reg = self.get_reg(src)?;

        let field_mask: u64 = if width_bits == 64 {
            u64::MAX
        } else {
            (1u64 << width_bits) - 1
        };
        let shifted_mask: u64 = field_mask.wrapping_shl(u32::from(lsb));

        let saved = [PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx];
        self.code.emit_u8(0x9C); // pushfq
        self.emit_push_saved(&saved);
        self.emit_load_from_saved(PhysReg::Rax, dst_in_reg, &saved);
        self.emit_load_from_saved(PhysReg::Rcx, src_reg, &saved);

        {
            let mut e = X86Emitter::new(&mut self.code);
            // Clear target bitfield in `dst_in`
            e.emit_mov_ri(PhysReg::Rdx, (!shifted_mask) as i64, OpWidth::W64);
            e.emit_and_rr(PhysReg::Rax, PhysReg::Rdx, OpWidth::W64);
            // Shift & mask `src`
            if lsb != 0 {
                e.emit_shl_ri(PhysReg::Rcx, lsb, OpWidth::W64);
            }
            e.emit_mov_ri(PhysReg::Rdx, shifted_mask as i64, OpWidth::W64);
            e.emit_and_rr(PhysReg::Rcx, PhysReg::Rdx, OpWidth::W64);
            e.emit_or_rr(PhysReg::Rax, PhysReg::Rcx, OpWidth::W64);
            // Match `SmirInterpreter`: `ctx.write_vreg(*dst, result & op_width.mask())`.
            Self::emit_zero_extend_to_64(&mut e, PhysReg::Rax, op_width);
        }

        self.emit_store_to_saved_full(dst_reg, PhysReg::Rax, &saved);
        self.emit_pop_saved(&saved);
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    fn lower_truncate(
        &mut self,
        dst: VReg,
        src: VReg,
        to_width: OpWidth,
    ) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        let src_reg = self.get_reg(src)?;
        let mut e = X86Emitter::new(&mut self.code);
        match to_width {
            OpWidth::W8 => e.emit_movzx(dst_reg, src_reg, OpWidth::W8, OpWidth::W64),
            OpWidth::W16 => e.emit_movzx(dst_reg, src_reg, OpWidth::W16, OpWidth::W64),
            OpWidth::W32 => e.emit_mov_rr(dst_reg, src_reg, OpWidth::W32),
            OpWidth::W64 => e.emit_mov_rr(dst_reg, src_reg, OpWidth::W64),
            OpWidth::W128 => {
                return Err(LowerError::InvalidOperand {
                    op: "Truncate".to_string(),
                    operand: "unsupported width W128".to_string(),
                });
            }
        }
        Ok(())
    }

    fn lower_load_pair(
        &mut self,
        dst1: VReg,
        dst2: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        if self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "LoadPair requires mem_helpers bridge".to_string(),
            });
        }
        let op_width = Self::mem_to_op_width("LoadPair", width)?;
        let stride = width.bytes() as i32;
        let dst1_reg = self.get_dst_reg(dst1)?;
        let dst2_reg = self.get_dst_reg(dst2)?;
        let resolved = self.resolve_direct_addr(addr, "LoadPair")?;

        let saved = [PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx, PhysReg::Rsi];
        self.code.emit_u8(0x9C); // pushfq
        self.emit_push_saved(&saved);
        self.emit_resolved_addr(PhysReg::Rsi, PhysReg::Rax, &resolved, &saved);

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm_disp(PhysReg::Rax, PhysReg::Rsi, 0, DispSize::Auto, op_width);
            Self::emit_zero_extend_to_64(&mut e, PhysReg::Rax, op_width);
            e.emit_mov_rm_disp(PhysReg::Rcx, PhysReg::Rsi, stride, DispSize::Auto, op_width);
            Self::emit_zero_extend_to_64(&mut e, PhysReg::Rcx, op_width);
        }

        self.emit_store_to_saved_full(dst1_reg, PhysReg::Rax, &saved);
        self.emit_store_to_saved_full(dst2_reg, PhysReg::Rcx, &saved);
        self.emit_pop_saved(&saved);
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    fn lower_store_pair(
        &mut self,
        src1: VReg,
        src2: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        if self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "StorePair requires mem_helpers bridge".to_string(),
            });
        }
        let op_width = Self::mem_to_op_width("StorePair", width)?;
        let stride = width.bytes() as i32;
        let src1_reg = self.get_reg(src1)?;
        let src2_reg = self.get_reg(src2)?;
        let resolved = self.resolve_direct_addr(addr, "StorePair")?;

        let saved = [PhysReg::Rax, PhysReg::Rcx, PhysReg::Rsi];
        self.code.emit_u8(0x9C); // pushfq
        self.emit_push_saved(&saved);
        self.emit_resolved_addr(PhysReg::Rsi, PhysReg::Rax, &resolved, &saved);
        self.emit_load_from_saved(PhysReg::Rax, src1_reg, &saved);
        self.emit_load_from_saved(PhysReg::Rcx, src2_reg, &saved);

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr_disp(PhysReg::Rsi, 0, DispSize::Auto, PhysReg::Rax, op_width);
            e.emit_mov_mr_disp(PhysReg::Rsi, stride, DispSize::Auto, PhysReg::Rcx, op_width);
        }

        self.emit_pop_saved(&saved);
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    fn lower_atomic_load(
        &mut self,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        if self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "AtomicLoad requires mem_helpers bridge".to_string(),
            });
        }
        let op_width = Self::mem_to_op_width("AtomicLoad", width)?;
        let dst_reg = self.get_dst_reg(dst)?;
        let resolved = self.resolve_direct_addr(addr, "AtomicLoad")?;

        let saved = [PhysReg::Rax, PhysReg::Rsi];
        self.code.emit_u8(0x9C); // pushfq
        self.emit_push_saved(&saved);
        self.emit_resolved_addr(PhysReg::Rsi, PhysReg::Rax, &resolved, &saved);

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm_disp(PhysReg::Rax, PhysReg::Rsi, 0, DispSize::Auto, op_width);
            Self::emit_zero_extend_to_64(&mut e, PhysReg::Rax, op_width);
            if matches!(
                order,
                MemoryOrder::Acquire | MemoryOrder::AcqRel | MemoryOrder::SeqCst
            ) {
                e.emit_lfence();
            }
        }

        self.emit_store_to_saved_full(dst_reg, PhysReg::Rax, &saved);
        self.emit_pop_saved(&saved);
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    fn lower_atomic_store(
        &mut self,
        src: VReg,
        addr: &Address,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        if self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "AtomicStore requires mem_helpers bridge".to_string(),
            });
        }
        let op_width = Self::mem_to_op_width("AtomicStore", width)?;
        let src_reg = self.get_reg(src)?;
        let resolved = self.resolve_direct_addr(addr, "AtomicStore")?;

        let saved = [PhysReg::Rax, PhysReg::Rsi];
        self.code.emit_u8(0x9C); // pushfq
        self.emit_push_saved(&saved);
        self.emit_resolved_addr(PhysReg::Rsi, PhysReg::Rax, &resolved, &saved);
        self.emit_load_from_saved(PhysReg::Rax, src_reg, &saved);

        {
            let mut e = X86Emitter::new(&mut self.code);
            if matches!(order, MemoryOrder::Release | MemoryOrder::AcqRel) {
                e.emit_sfence();
            }
            e.emit_mov_mr_disp(PhysReg::Rsi, 0, DispSize::Auto, PhysReg::Rax, op_width);
            if order == MemoryOrder::SeqCst {
                e.emit_mfence();
            }
        }

        self.emit_pop_saved(&saved);
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    fn lower_atomic_rmw(
        &mut self,
        dst: VReg,
        addr: &Address,
        src: VReg,
        atomic_op: AtomicOp,
        width: MemWidth,
        _order: MemoryOrder,
    ) -> Result<(), LowerError> {
        if self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "AtomicRmw requires admitted helper transaction under mem_helpers".to_string(),
            });
        }
        let op_width = Self::mem_to_op_width("AtomicRmw", width)?;
        let dst_reg = self.get_dst_reg(dst)?;
        let src_reg = self.get_reg(src)?;
        let resolved = self.resolve_direct_addr(addr, "AtomicRmw")?;

        let saved = [
            PhysReg::Rax,
            PhysReg::Rcx,
            PhysReg::Rdx,
            PhysReg::Rsi,
            PhysReg::R8,
        ];
        self.code.emit_u8(0x9C); // pushfq
        self.emit_push_saved(&saved);
        self.emit_resolved_addr(PhysReg::Rsi, PhysReg::Rax, &resolved, &saved);
        self.emit_load_from_saved(PhysReg::Rcx, src_reg, &saved);

        match atomic_op {
            AtomicOp::Swap => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_xchg_mr_disp(PhysReg::Rsi, 0, DispSize::Auto, PhysReg::Rcx, op_width);
                e.emit_mov_rr(PhysReg::Rax, PhysReg::Rcx, OpWidth::W64);
                Self::emit_zero_extend_to_64(&mut e, PhysReg::Rax, op_width);
            }
            AtomicOp::Add => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_lock_prefix();
                e.emit_xadd_mr_disp(PhysReg::Rsi, 0, DispSize::Auto, PhysReg::Rcx, op_width);
                e.emit_mov_rr(PhysReg::Rax, PhysReg::Rcx, OpWidth::W64);
                Self::emit_zero_extend_to_64(&mut e, PhysReg::Rax, op_width);
            }
            _ => {
                // Pre-extend operand into R8 for Min/Max/Umin/Umax so the retry
                // loop body compares 64-bit values cleanly for all widths.
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_rr(PhysReg::R8, PhysReg::Rcx, OpWidth::W64);
                    match atomic_op {
                        AtomicOp::Min | AtomicOp::Max => {
                            Self::emit_sign_extend_to_64(&mut e, PhysReg::R8, op_width);
                        }
                        AtomicOp::Umin | AtomicOp::Umax => {
                            Self::emit_zero_extend_to_64(&mut e, PhysReg::R8, op_width);
                        }
                        _ => {}
                    }
                    e.emit_mov_rm_disp(PhysReg::Rax, PhysReg::Rsi, 0, DispSize::Auto, op_width);
                }

                let retry_pos = self.code.position();
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_rr(PhysReg::Rdx, PhysReg::Rax, OpWidth::W64);
                    match atomic_op {
                        AtomicOp::Sub => e.emit_sub_rr(PhysReg::Rdx, PhysReg::Rcx, op_width),
                        AtomicOp::Neg => e.emit_neg(PhysReg::Rdx, op_width),
                        AtomicOp::And => e.emit_and_rr(PhysReg::Rdx, PhysReg::Rcx, op_width),
                        AtomicOp::Or => e.emit_or_rr(PhysReg::Rdx, PhysReg::Rcx, op_width),
                        AtomicOp::Xor => e.emit_xor_rr(PhysReg::Rdx, PhysReg::Rcx, op_width),
                        AtomicOp::Nand => {
                            e.emit_and_rr(PhysReg::Rdx, PhysReg::Rcx, op_width);
                            e.emit_not(PhysReg::Rdx, op_width);
                        }
                        AtomicOp::Min | AtomicOp::Max | AtomicOp::Umin | AtomicOp::Umax => {
                            match atomic_op {
                                AtomicOp::Min | AtomicOp::Max => {
                                    Self::emit_sign_extend_to_64(&mut e, PhysReg::Rdx, op_width);
                                }
                                _ => {
                                    Self::emit_zero_extend_to_64(&mut e, PhysReg::Rdx, op_width);
                                }
                            }
                            e.emit_cmp_rr(PhysReg::Rdx, PhysReg::R8, OpWidth::W64);
                            let keep_old = match atomic_op {
                                AtomicOp::Min => X86Cond::Le,
                                AtomicOp::Max => X86Cond::Ge,
                                AtomicOp::Umin => X86Cond::Be,
                                AtomicOp::Umax => X86Cond::Ae,
                                _ => X86Cond::E,
                            };
                            // `mov rdx, r8` is 3 bytes (`4C 89 C2`), so skip over 3 bytes.
                            let skip_jcc_pos = e.code.position();
                            e.emit_jcc_rel8(keep_old, 0);
                            let move_start = e.code.position();
                            e.emit_mov_rr(PhysReg::Rdx, PhysReg::R8, OpWidth::W64);
                            let move_len = (e.code.position() - move_start) as i8;
                            e.code.patch_u8(skip_jcc_pos + 1, move_len as u8);
                        }
                        AtomicOp::Add | AtomicOp::Swap => {}
                    }
                    e.emit_lock_prefix();
                    e.emit_cmpxchg_mr_disp(PhysReg::Rsi, 0, DispSize::Auto, PhysReg::Rdx, op_width);
                }
                let next_ip = self.code.position() + 6; // `jnz rel32` is 6 bytes
                let back_rel = (retry_pos as i64 - next_ip as i64) as i32;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_jcc_rel32(X86Cond::Ne, back_rel);
                    Self::emit_zero_extend_to_64(&mut e, PhysReg::Rax, op_width);
                }
            }
        }

        self.emit_store_to_saved_full(dst_reg, PhysReg::Rax, &saved);
        self.emit_pop_saved(&saved);
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_cas(
        &mut self,
        dst: VReg,
        success: VReg,
        addr: &Address,
        expected: VReg,
        new_val: VReg,
        width: MemWidth,
        _order: MemoryOrder,
    ) -> Result<(), LowerError> {
        if self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "Cas requires mem_helpers bridge".to_string(),
            });
        }
        let op_width = Self::mem_to_op_width("Cas", width)?;
        let dst_reg = self.get_dst_reg(dst)?;
        let succ_reg = self.get_dst_reg(success)?;
        let exp_reg = self.get_reg(expected)?;
        let new_reg = self.get_reg(new_val)?;
        let resolved = self.resolve_direct_addr(addr, "Cas")?;

        let saved = [PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx, PhysReg::Rsi];
        self.code.emit_u8(0x9C); // pushfq
        self.emit_push_saved(&saved);
        self.emit_resolved_addr(PhysReg::Rsi, PhysReg::Rax, &resolved, &saved);
        self.emit_load_from_saved(PhysReg::Rax, exp_reg, &saved);
        self.emit_load_from_saved(PhysReg::Rcx, new_reg, &saved);

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lock_prefix();
            e.emit_cmpxchg_mr_disp(PhysReg::Rsi, 0, DispSize::Auto, PhysReg::Rcx, op_width);
            e.emit_setcc(X86Cond::E, PhysReg::Rdx);
            e.emit_movzx(PhysReg::Rdx, PhysReg::Rdx, OpWidth::W8, OpWidth::W64);
            Self::emit_zero_extend_to_64(&mut e, PhysReg::Rax, op_width);
        }

        self.emit_store_to_saved_full(dst_reg, PhysReg::Rax, &saved);
        self.emit_store_to_saved_full(succ_reg, PhysReg::Rdx, &saved);
        self.emit_pop_saved(&saved);
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_cas_pair(
        &mut self,
        dst_lo: VReg,
        dst_hi: VReg,
        success: VReg,
        addr: &Address,
        expected_lo: VReg,
        expected_hi: VReg,
        new_lo: VReg,
        new_hi: VReg,
        _order: MemoryOrder,
    ) -> Result<(), LowerError> {
        if self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "CasPair requires mem_helpers bridge".to_string(),
            });
        }
        let dst_lo_reg = self.get_dst_reg(dst_lo)?;
        let dst_hi_reg = self.get_dst_reg(dst_hi)?;
        let succ_reg = self.get_dst_reg(success)?;
        let exp_lo_reg = self.get_reg(expected_lo)?;
        let exp_hi_reg = self.get_reg(expected_hi)?;
        let new_lo_reg = self.get_reg(new_lo)?;
        let new_hi_reg = self.get_reg(new_hi)?;
        let resolved = self.resolve_direct_addr(addr, "CasPair")?;

        let saved = [
            PhysReg::Rax,
            PhysReg::Rbx,
            PhysReg::Rcx,
            PhysReg::Rdx,
            PhysReg::Rsi,
            PhysReg::Rdi,
        ];
        self.code.emit_u8(0x9C); // pushfq
        self.emit_push_saved(&saved);
        self.emit_resolved_addr(PhysReg::Rsi, PhysReg::Rax, &resolved, &saved);
        self.emit_load_from_saved(PhysReg::Rax, exp_lo_reg, &saved);
        self.emit_load_from_saved(PhysReg::Rdx, exp_hi_reg, &saved);
        self.emit_load_from_saved(PhysReg::Rbx, new_lo_reg, &saved);
        self.emit_load_from_saved(PhysReg::Rcx, new_hi_reg, &saved);

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lock_prefix();
            e.emit_cmpxchg16b_disp(PhysReg::Rsi, 0, DispSize::Auto);
            e.emit_setcc(X86Cond::E, PhysReg::Rdi);
            e.emit_movzx(PhysReg::Rdi, PhysReg::Rdi, OpWidth::W8, OpWidth::W64);
        }

        self.emit_store_to_saved_full(dst_lo_reg, PhysReg::Rax, &saved);
        self.emit_store_to_saved_full(dst_hi_reg, PhysReg::Rdx, &saved);
        self.emit_store_to_saved_full(succ_reg, PhysReg::Rdi, &saved);
        self.emit_pop_saved(&saved);
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    fn lower_prefetch(&mut self, addr: &Address, write: bool) -> Result<(), LowerError> {
        if self.mem_helpers {
            // Prefetch is an architectural hint with no faulting semantics;
            // never dereference an untranslated guest virtual address on host.
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_nop();
            return Ok(());
        }
        let resolved = self.resolve_direct_addr(addr, "Prefetch")?;
        let saved = [PhysReg::Rax, PhysReg::Rsi];
        self.code.emit_u8(0x9C); // pushfq
        self.emit_push_saved(&saved);
        self.emit_resolved_addr(PhysReg::Rsi, PhysReg::Rax, &resolved, &saved);
        {
            let mut e = X86Emitter::new(&mut self.code);
            if write {
                e.emit_prefetchw_disp(PhysReg::Rsi, 0, DispSize::Auto);
            } else {
                e.emit_prefetcht0_disp(PhysReg::Rsi, 0, DispSize::Auto);
            }
        }
        self.emit_pop_saved(&saved);
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }
}

enum ResolvedDirectAddr {
    Absolute(u64),
    BaseOffset {
        base: PhysReg,
        offset: i64,
    },
    BaseIndexScale {
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
    },
    Addr32(Box<ResolvedDirectAddr>),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smir::ir::types::{
        ArchReg, BlockId, FunctionId, LocalId, OpId, SignExtend, VecWidth, X86Reg,
    };
    use crate::smir::ir::{LocalSlot, PhiNode, SmirBlock, SmirFunction, Terminator};
    use crate::smir::lower::{CodeBuffer, SmirLowerer};

    fn gpr(r: X86Reg) -> VReg {
        VReg::Arch(ArchReg::X86(r))
    }

    #[test]
    fn func_locals_reserves_aligned_stack_frame_and_rejects_overflow() {
        let mut block = SmirBlock::new(BlockId(0), 0x1000);
        block.set_terminator(Terminator::Return { values: vec![] });
        let mut func = SmirFunction::new(FunctionId(0), block.id, 0x1000);
        func.locals.push(LocalSlot {
            id: LocalId(0),
            size: 16,
            align: 16,
        });
        func.locals.push(LocalSlot {
            id: LocalId(1),
            size: 24,
            align: 32,
        });
        func.add_block(block);

        let mut lowerer = X86_64Lowerer::new();
        let lowered = lowerer
            .lower_function(&func)
            .expect("valid func.locals should reserve stack frame");
        assert!(
            lowered.stack_size >= 64 && lowered.stack_size % 16 == 0,
            "expected aligned stack frame >= 64 bytes, got {}",
            lowered.stack_size
        );

        // Oversized local slot must fail closed with StackOverflow.
        let mut bad_block = SmirBlock::new(BlockId(0), 0x1000);
        bad_block.set_terminator(Terminator::Return { values: vec![] });
        let mut bad_func = SmirFunction::new(FunctionId(1), bad_block.id, 0x1000);
        bad_func.locals.push(LocalSlot {
            id: LocalId(0),
            size: u32::MAX,
            align: 16,
        });
        bad_func.add_block(bad_block);
        let mut bad_lowerer = X86_64Lowerer::new();
        let err = bad_lowerer
            .lower_function(&bad_func)
            .expect_err("oversized func.locals must fail closed");
        assert!(
            matches!(err, LowerError::StackOverflow { .. }),
            "expected StackOverflow, got {err:?}"
        );
    }

    #[test]
    fn fail_closed_on_out_of_range_absolute_address_without_dangling_bytes() {
        for bad_addr in [0x0000_0000_8000_0000u64, 0x0000_0001_0000_0000u64] {
            let mut block = SmirBlock::new(BlockId(0), 0x1000);
            block.ops.push(SmirOp::new(
                OpId(0),
                0x1000,
                OpKind::Load {
                    dst: gpr(X86Reg::Rax),
                    addr: Address::Absolute(bad_addr),
                    width: MemWidth::B8,
                    sign: SignExtend::Zero,
                },
            ));
            block.set_terminator(Terminator::Return { values: vec![] });
            let mut func = SmirFunction::new(FunctionId(0), block.id, 0x1000);
            func.add_block(block);

            let mut lowerer = X86_64Lowerer::new();
            let err = lowerer
                .lower_function(&func)
                .expect_err("out-of-range Address::Absolute must fail closed");
            assert!(
                matches!(err, LowerError::RelocationOutOfRange { .. }),
                "expected RelocationOutOfRange for {bad_addr:#x}, got {err:?}"
            );
        }

        // Direct emitter checks leave zero dangling bytes on error.
        let mut buf = CodeBuffer::new();
        let mut e = X86Emitter::new(&mut buf);
        assert!(e.try_emit_modrm_abs(PhysReg::Rax, 0x1_0000_0000).is_err());
        assert!(e.try_emit_bswap(PhysReg::Rax, OpWidth::W16).is_err());
        assert!(e.try_emit_rep_stos(MemWidth::B16).is_err());
        assert!(e.try_emit_rep_movs(MemWidth::B32).is_err());
        assert!(
            buf.data().is_empty(),
            "failed emitters must not emit dangling prefix bytes: {:02X?}",
            buf.data()
        );
    }

    #[test]
    fn emit_rep_stos_and_movs_leave_no_dangling_prefix_on_wide_widths() {
        let mut buf = CodeBuffer::new();
        let mut e = X86Emitter::new(&mut buf);
        e.emit_rep_stos(MemWidth::B16);
        e.emit_rep_stos(MemWidth::B32);
        e.emit_rep_stos(MemWidth::B64);
        e.emit_rep_movs(MemWidth::B16);
        e.emit_rep_movs(MemWidth::B32);
        e.emit_rep_movs(MemWidth::B64);
        assert!(buf.data().is_empty());
    }

    #[test]
    fn vector_and_opmask_phi_lowering_encodes_and_rejects_mismatches() {
        let make_phi_fn =
            |phi_dst: VReg, src_a: VReg, src_b: VReg| -> Result<Vec<u8>, LowerError> {
                let mut b0 = SmirBlock::new(BlockId(0), 0x1000);
                b0.set_terminator(Terminator::CondBranch {
                    cond: gpr(X86Reg::Rax),
                    true_target: BlockId(1),
                    false_target: BlockId(2),
                });
                let mut b1 = SmirBlock::new(BlockId(1), 0x1010);
                b1.set_terminator(Terminator::Branch { target: BlockId(3) });
                let mut b2 = SmirBlock::new(BlockId(2), 0x1020);
                b2.set_terminator(Terminator::Branch { target: BlockId(3) });
                let mut b3 = SmirBlock::new(BlockId(3), 0x1030);
                b3.phis.push(PhiNode {
                    dst: phi_dst,
                    sources: vec![(BlockId(1), src_a), (BlockId(2), src_b)],
                });
                b3.set_terminator(Terminator::Return { values: vec![] });
                let mut func = SmirFunction::new(FunctionId(0), b0.id, 0x1000);
                func.add_block(b0);
                func.add_block(b1);
                func.add_block(b2);
                func.add_block(b3);
                let mut lowerer = X86_64Lowerer::new();
                lowerer.lower_function(&func)?;
                lowerer.finalize()
            };

        // XMM (SSE2), XMM16+ (EVEX), YMM (VEX), ZMM (EVEX), MMX, and K0..7 all succeed.
        assert!(
            make_phi_fn(
                VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
                VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
            )
            .is_ok()
        );
        assert!(
            make_phi_fn(
                VReg::Arch(ArchReg::X86(X86Reg::Xmm(18))),
                VReg::Arch(ArchReg::X86(X86Reg::Xmm(19))),
                VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
            )
            .is_ok()
        );
        assert!(
            make_phi_fn(
                VReg::Arch(ArchReg::X86(X86Reg::Ymm(0))),
                VReg::Arch(ArchReg::X86(X86Reg::Ymm(1))),
                VReg::Arch(ArchReg::X86(X86Reg::Ymm(2))),
            )
            .is_ok()
        );
        assert!(
            make_phi_fn(
                VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
                VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
                VReg::Arch(ArchReg::X86(X86Reg::Zmm(19))),
            )
            .is_ok()
        );
        assert!(
            make_phi_fn(
                VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                VReg::Arch(ArchReg::X86(X86Reg::Mm(1))),
                VReg::Arch(ArchReg::X86(X86Reg::Mm(2))),
            )
            .is_ok()
        );
        let k_bytes = make_phi_fn(
            VReg::Arch(ArchReg::X86(X86Reg::K(2))),
            VReg::Arch(ArchReg::X86(X86Reg::K(5))),
            VReg::Arch(ArchReg::X86(X86Reg::K(3))),
        )
        .expect("K0..7 phi lowers");
        assert!(
            k_bytes
                .windows(5)
                .any(|w| w == [0xC4, 0xE1, 0xF8, 0x90, 0xD5]),
            "expected KMOVQ k2, k5: {k_bytes:02X?}"
        );

        // Mismatched GPR <-> XMM phi fails closed.
        let mismatch = make_phi_fn(
            VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
            gpr(X86Reg::Rax),
            VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
        );
        assert!(matches!(mismatch, Err(LowerError::InvalidOperand { .. })));
    }

    #[cfg(all(target_arch = "x86_64", feature = "smir-jit"))]
    mod exec_tests {
        use super::*;
        use crate::smir::lower::runtime::{
            ExecMem, GuestRegs, X86_VECTOR_STATE_XMM16, X86_VECTOR_STATE_YMM16,
        };

        fn run_ops(ops: Vec<OpKind>, state: &mut GuestRegs) {
            let mut block = SmirBlock::new(BlockId(0), 0x1000);
            for (i, kind) in ops.into_iter().enumerate() {
                block
                    .ops
                    .push(SmirOp::new(OpId(i as u16), 0x1000 + i as u64, kind));
            }
            block.set_terminator(Terminator::Return { values: vec![] });
            let mut func = SmirFunction::new(FunctionId(0), block.id, 0x1000);
            func.add_block(block);
            let mut lowerer = X86_64Lowerer::new();
            let res = lowerer.lower_function(&func).expect("lower ops");
            let bytes = lowerer.finalize().expect("finalize");
            let mem = ExecMem::new(&bytes).expect("exec mem");
            mem.run(res.entry_offset, state);
        }

        const RAX: usize = 0;
        const RCX: usize = 1;
        const RDX: usize = 2;
        const RBX: usize = 3;
        const RSI: usize = 6;
        const R8: usize = 8;
        const R9: usize = 9;
        const R10: usize = 10;
        const R11: usize = 11;

        #[test]
        fn cmn_sets_add_flags_without_clobbering_src1() {
            let mut state = GuestRegs::default();
            state.gpr[RAX] = 0xFFFF_FFFF_FFFF_FFFF;
            state.gpr[RCX] = 1;
            run_ops(
                vec![OpKind::Cmn {
                    src1: gpr(X86Reg::Rax),
                    src2: SrcOperand::Reg(gpr(X86Reg::Rcx)),
                    width: OpWidth::W64,
                }],
                &mut state,
            );
            assert_eq!(state.gpr[RAX], 0xFFFF_FFFF_FFFF_FFFF);
            assert_ne!(state.rflags & 0x01, 0, "CF must be set");
            assert_ne!(state.rflags & 0x40, 0, "ZF must be set");
            assert_eq!(state.rflags & 0x80, 0, "SF must be clear");

            let mut state2 = GuestRegs::default();
            state2.gpr[RDX] = 0x7FFF_FFFF;
            run_ops(
                vec![OpKind::Cmn {
                    src1: gpr(X86Reg::Rdx),
                    src2: SrcOperand::Imm(1),
                    width: OpWidth::W32,
                }],
                &mut state2,
            );
            assert_eq!(state2.gpr[RDX], 0x7FFF_FFFF);
            assert_ne!(state2.rflags & 0x800, 0, "OF must be set on i32 overflow");
            assert_ne!(state2.rflags & 0x80, 0, "SF must be set");
        }

        #[test]
        fn mul_add_and_mul_sub_preserve_flags_and_handle_aliasing() {
            for width in [OpWidth::W8, OpWidth::W16, OpWidth::W32, OpWidth::W64] {
                let mask = width.mask();
                let a = 0x1234_5678_9ABC_DEF3u64;
                let b = 0x0000_0000_0000_0017u64;
                let c = 0xFEDC_BA98_7654_3211u64;
                let init_dst = 0xAAAA_BBBB_CCCC_DDDDu64;

                let mut s_add = GuestRegs::default();
                s_add.gpr[RAX] = init_dst;
                s_add.gpr[RCX] = c;
                s_add.gpr[RDX] = a;
                s_add.gpr[RBX] = b;
                s_add.rflags = 0x246;
                run_ops(
                    vec![OpKind::MulAdd {
                        dst: gpr(X86Reg::Rax),
                        acc: gpr(X86Reg::Rcx),
                        src1: gpr(X86Reg::Rdx),
                        src2: gpr(X86Reg::Rbx),
                        width,
                    }],
                    &mut s_add,
                );
                let exp_low = (c & mask).wrapping_add((a & mask).wrapping_mul(b & mask)) & mask;
                let exp = match width {
                    OpWidth::W8 | OpWidth::W16 => (init_dst & !mask) | exp_low,
                    OpWidth::W32 | OpWidth::W64 | OpWidth::W128 => exp_low,
                };
                assert_eq!(s_add.gpr[RAX], exp, "MulAdd {width:?}");
                assert_eq!(s_add.rflags & 0x8D5, 0x246 & 0x8D5, "RFLAGS preserved");

                // Aliased dst == acc == src1
                let mut s_sub = GuestRegs::default();
                s_sub.gpr[RAX] = a;
                s_sub.gpr[RCX] = b;
                s_sub.rflags = 0x283;
                run_ops(
                    vec![OpKind::MulSub {
                        dst: gpr(X86Reg::Rax),
                        acc: gpr(X86Reg::Rax),
                        src1: gpr(X86Reg::Rax),
                        src2: gpr(X86Reg::Rcx),
                        width,
                    }],
                    &mut s_sub,
                );
                let exp_sub_low = (a & mask).wrapping_sub((a & mask).wrapping_mul(b & mask)) & mask;
                let exp_sub = match width {
                    OpWidth::W8 | OpWidth::W16 => (a & !mask) | exp_sub_low,
                    OpWidth::W32 | OpWidth::W64 | OpWidth::W128 => exp_sub_low,
                };
                assert_eq!(s_sub.gpr[RAX], exp_sub, "MulSub aliased {width:?}");
                assert_eq!(s_sub.rflags & 0x8D5, 0x283 & 0x8D5, "RFLAGS preserved");
            }
        }

        #[test]
        fn rbit_bfx_bfi_truncate_match_semantics_and_preserve_flags() {
            // Rbit W64 & W32
            let mut s = GuestRegs::default();
            s.gpr[RAX] = 0x0123_4567_89AB_CDEF;
            s.gpr[RCX] = 0xDEAD_BEEF_8000_0001;
            s.rflags = 0x247;
            run_ops(
                vec![
                    OpKind::Rbit {
                        dst: gpr(X86Reg::Rax),
                        src: gpr(X86Reg::Rax),
                        width: OpWidth::W64,
                    },
                    OpKind::Rbit {
                        dst: gpr(X86Reg::Rdx),
                        src: gpr(X86Reg::Rcx),
                        width: OpWidth::W32,
                    },
                ],
                &mut s,
            );
            assert_eq!(s.gpr[RAX], 0x0123_4567_89AB_CDEFu64.reverse_bits());
            assert_eq!(s.gpr[RDX], (0x8000_0001u32.reverse_bits()) as u64);
            assert_eq!(s.rflags & 0x8D5, 0x247 & 0x8D5);

            // Bfx (signed & unsigned, W32 & W64) + Bfi + Truncate
            let mut s2 = GuestRegs::default();
            s2.gpr[RAX] = 0x1234_5678_9ABC_DEF0;
            s2.gpr[RCX] = 0xFFFF_FFFF_FFFF_FFFF;
            s2.gpr[RDX] = 0x0000_0000_0000_00A5;
            s2.rflags = 0x203;
            run_ops(
                vec![
                    OpKind::Bfx {
                        dst: gpr(X86Reg::R8),
                        src: gpr(X86Reg::Rax),
                        lsb: 8,
                        width_bits: 8,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    },
                    OpKind::Bfx {
                        dst: gpr(X86Reg::R9),
                        src: gpr(X86Reg::Rax),
                        lsb: 8,
                        width_bits: 8,
                        sign_extend: true,
                        op_width: OpWidth::W32,
                    },
                    OpKind::Bfi {
                        dst: gpr(X86Reg::Rcx),
                        dst_in: gpr(X86Reg::Rcx),
                        src: gpr(X86Reg::Rdx),
                        lsb: 12,
                        width_bits: 8,
                        op_width: OpWidth::W64,
                    },
                    OpKind::Truncate {
                        dst: gpr(X86Reg::R10),
                        src: gpr(X86Reg::Rax),
                        from_width: OpWidth::W64,
                        to_width: OpWidth::W16,
                    },
                    OpKind::Truncate {
                        dst: gpr(X86Reg::R11),
                        src: gpr(X86Reg::Rax),
                        from_width: OpWidth::W64,
                        to_width: OpWidth::W8,
                    },
                ],
                &mut s2,
            );
            assert_eq!(s2.gpr[R8], (-0x22i8) as i64 as u64); // byte 0xDE sign-extended to 64-bit
            assert_eq!(s2.gpr[R9], ((-0x22i8) as i32 as u32) as u64); // 32-bit sign-extended
            assert_eq!(s2.gpr[RCX], (u64::MAX & !(0xFFu64 << 12)) | (0xA5u64 << 12));
            assert_eq!(s2.gpr[R10], 0xDEF0);
            assert_eq!(s2.gpr[R11], 0xF0);
            assert_eq!(s2.rflags & 0x8D5, 0x203 & 0x8D5);
        }

        #[test]
        fn load_pair_store_pair_atomic_load_store_and_prefetch_execute_natively() {
            let mut mem_buf = [0u64; 4];
            let base_ptr = mem_buf.as_mut_ptr() as u64;

            let mut s = GuestRegs::default();
            s.gpr[RAX] = base_ptr;
            s.gpr[RCX] = 0x1122_3344_5566_7788;
            s.gpr[RDX] = 0x99AA_BBCC_DDEE_FF00;
            run_ops(
                vec![
                    OpKind::Prefetch {
                        addr: Address::Direct(gpr(X86Reg::Rax)),
                        write: true,
                    },
                    OpKind::StorePair {
                        src1: gpr(X86Reg::Rcx),
                        src2: gpr(X86Reg::Rdx),
                        addr: Address::Direct(gpr(X86Reg::Rax)),
                        width: MemWidth::B8,
                    },
                    // Aliased LoadPair: dst1 == base!
                    OpKind::LoadPair {
                        dst1: gpr(X86Reg::Rax),
                        dst2: gpr(X86Reg::Rbx),
                        addr: Address::Direct(gpr(X86Reg::Rax)),
                        width: MemWidth::B8,
                    },
                    OpKind::AtomicStore {
                        src: gpr(X86Reg::Rbx),
                        addr: Address::Absolute(base_ptr + 16),
                        width: MemWidth::B8,
                        order: MemoryOrder::SeqCst,
                    },
                    OpKind::AtomicLoad {
                        dst: gpr(X86Reg::R8),
                        addr: Address::Absolute(base_ptr + 16),
                        width: MemWidth::B8,
                        order: MemoryOrder::SeqCst,
                    },
                ],
                &mut s,
            );
            assert_eq!(s.gpr[RAX], 0x1122_3344_5566_7788);
            assert_eq!(s.gpr[RBX], 0x99AA_BBCC_DDEE_FF00);
            assert_eq!(s.gpr[R8], 0x99AA_BBCC_DDEE_FF00);
            assert_eq!(mem_buf[0], 0x1122_3344_5566_7788);
            assert_eq!(mem_buf[1], 0x99AA_BBCC_DDEE_FF00);
            assert_eq!(mem_buf[2], 0x99AA_BBCC_DDEE_FF00);
        }

        #[test]
        fn atomic_rmw_all_12_ops_and_widths_match_semantics() {
            let ops = [
                AtomicOp::Add,
                AtomicOp::Sub,
                AtomicOp::Neg,
                AtomicOp::And,
                AtomicOp::Or,
                AtomicOp::Xor,
                AtomicOp::Nand,
                AtomicOp::Max,
                AtomicOp::Min,
                AtomicOp::Umax,
                AtomicOp::Umin,
                AtomicOp::Swap,
            ];
            let widths = [MemWidth::B1, MemWidth::B2, MemWidth::B4, MemWidth::B8];
            let pairs = [
                (0x0000_0000_0000_007Fu64, 0xFFFF_FFFF_FFFF_FF80u64),
                (0xFFFF_FFFF_FFFF_FFF0u64, 0x0000_0000_0000_0005u64),
                (0x1234_5678_9ABC_DEF0u64, 0xF0DE_BC9A_7856_3412u64),
            ];

            for &width in &widths {
                let bits = width.bytes() * 8;
                let mask = if bits >= 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                let sext = |v: u64| -> i64 {
                    if bits >= 64 {
                        v as i64
                    } else {
                        ((v << (64 - bits)) as i64) >> (64 - bits)
                    }
                };
                for &atomic_op in &ops {
                    for &(init, operand) in &pairs {
                        let mut cell = init;
                        let ptr = (&mut cell as *mut u64) as u64;
                        let mut s = GuestRegs::default();
                        // Test aliasing: dst == base (RAX), src == RCX.
                        s.gpr[RAX] = ptr;
                        s.gpr[RCX] = operand;
                        s.rflags = 0x246;
                        run_ops(
                            vec![OpKind::AtomicRmw {
                                dst: gpr(X86Reg::Rax),
                                addr: Address::Direct(gpr(X86Reg::Rax)),
                                src: gpr(X86Reg::Rcx),
                                op: atomic_op,
                                width,
                                order: MemoryOrder::SeqCst,
                            }],
                            &mut s,
                        );
                        let old_m = init & mask;
                        let o = operand & mask;
                        let exp_new = match atomic_op {
                            AtomicOp::Add => old_m.wrapping_add(o),
                            AtomicOp::Sub => old_m.wrapping_sub(o),
                            AtomicOp::Neg => 0u64.wrapping_sub(old_m),
                            AtomicOp::And => old_m & o,
                            AtomicOp::Or => old_m | o,
                            AtomicOp::Xor => old_m ^ o,
                            AtomicOp::Nand => !(old_m & o),
                            AtomicOp::Max => sext(old_m).max(sext(o)) as u64,
                            AtomicOp::Min => sext(old_m).min(sext(o)) as u64,
                            AtomicOp::Umax => old_m.max(o),
                            AtomicOp::Umin => old_m.min(o),
                            AtomicOp::Swap => o,
                        } & mask;
                        assert_eq!(s.gpr[RAX], old_m, "old value {atomic_op:?} {width:?}");
                        assert_eq!(cell & mask, exp_new, "stored value {atomic_op:?} {width:?}");
                        assert_eq!(
                            cell & !mask,
                            init & !mask,
                            "upper bytes untouched {atomic_op:?} {width:?}"
                        );
                        assert_eq!(s.rflags & 0x8D5, 0x246 & 0x8D5);
                    }
                }
            }
        }

        #[test]
        fn cas_and_cas_pair_match_semantics_including_aliasing() {
            // Cas success + failure
            for &width in &[MemWidth::B1, MemWidth::B2, MemWidth::B4, MemWidth::B8] {
                let mask = width.to_op_width().unwrap().mask();
                let mut cell = 0x1122_3344_5566_7788u64;
                let ptr = (&mut cell as *mut u64) as u64;

                // Matching expected -> succeeds
                let mut s_ok = GuestRegs::default();
                s_ok.gpr[RAX] = ptr;
                s_ok.gpr[RCX] = 0x1122_3344_5566_7788;
                s_ok.gpr[RDX] = 0xAABB_CCDD_EEFF_0011;
                run_ops(
                    vec![OpKind::Cas {
                        dst: gpr(X86Reg::Rax),
                        success: gpr(X86Reg::Rdx),
                        addr: Address::Direct(gpr(X86Reg::Rax)),
                        expected: gpr(X86Reg::Rcx),
                        new_val: gpr(X86Reg::Rdx),
                        width,
                        order: MemoryOrder::SeqCst,
                    }],
                    &mut s_ok,
                );
                assert_eq!(s_ok.gpr[RAX], 0x1122_3344_5566_7788 & mask);
                assert_eq!(s_ok.gpr[RDX], 1);
                assert_eq!(cell & mask, 0xAABB_CCDD_EEFF_0011 & mask);

                // Mismatched expected -> fails without modifying memory
                let before = cell;
                let mut s_fail = GuestRegs::default();
                s_fail.gpr[RSI] = ptr;
                s_fail.gpr[RCX] = !before;
                s_fail.gpr[RDX] = 0x42;
                run_ops(
                    vec![OpKind::Cas {
                        dst: gpr(X86Reg::Rax),
                        success: gpr(X86Reg::Rbx),
                        addr: Address::Direct(gpr(X86Reg::Rsi)),
                        expected: gpr(X86Reg::Rcx),
                        new_val: gpr(X86Reg::Rdx),
                        width,
                        order: MemoryOrder::SeqCst,
                    }],
                    &mut s_fail,
                );
                assert_eq!(s_fail.gpr[RAX], before & mask);
                assert_eq!(s_fail.gpr[RBX], 0);
                assert_eq!(cell, before);
            }

            // CasPair (16-byte aligned)
            #[repr(align(16))]
            struct AlignedPair([u64; 2]);
            let mut pair = AlignedPair([0x1111_2222_3333_4444, 0x5555_6666_7777_8888]);
            let ptr = pair.0.as_mut_ptr() as u64;

            let mut s = GuestRegs::default();
            s.gpr[RSI] = ptr;
            s.gpr[RAX] = 0x1111_2222_3333_4444;
            s.gpr[RDX] = 0x5555_6666_7777_8888;
            s.gpr[RBX] = 0xAAAA_BBBB_CCCC_DDDD;
            s.gpr[RCX] = 0xEEEE_FFFF_0000_1111;
            run_ops(
                vec![OpKind::CasPair {
                    dst_lo: gpr(X86Reg::R8),
                    dst_hi: gpr(X86Reg::R9),
                    success: gpr(X86Reg::R10),
                    addr: Address::Direct(gpr(X86Reg::Rsi)),
                    expected_lo: gpr(X86Reg::Rax),
                    expected_hi: gpr(X86Reg::Rdx),
                    new_lo: gpr(X86Reg::Rbx),
                    new_hi: gpr(X86Reg::Rcx),
                    order: MemoryOrder::SeqCst,
                    failure_order: MemoryOrder::Acquire,
                }],
                &mut s,
            );
            assert_eq!(s.gpr[R8], 0x1111_2222_3333_4444);
            assert_eq!(s.gpr[R9], 0x5555_6666_7777_8888);
            assert_eq!(s.gpr[R10], 1);
            assert_eq!(pair.0, [0xAAAA_BBBB_CCCC_DDDD, 0xEEEE_FFFF_0000_1111]);

            // Failure case
            let mut s2 = GuestRegs::default();
            s2.gpr[RAX] = ptr;
            s2.gpr[RCX] = 0;
            s2.gpr[RDX] = 0;
            s2.gpr[R8] = 1;
            s2.gpr[R9] = 2;
            run_ops(
                vec![OpKind::CasPair {
                    dst_lo: gpr(X86Reg::Rax),
                    dst_hi: gpr(X86Reg::Rdx),
                    success: gpr(X86Reg::Rcx),
                    addr: Address::Direct(gpr(X86Reg::Rax)),
                    expected_lo: gpr(X86Reg::Rcx),
                    expected_hi: gpr(X86Reg::Rdx),
                    new_lo: gpr(X86Reg::R8),
                    new_hi: gpr(X86Reg::R9),
                    order: MemoryOrder::SeqCst,
                    failure_order: MemoryOrder::Relaxed,
                }],
                &mut s2,
            );
            assert_eq!(s2.gpr[RAX], 0xAAAA_BBBB_CCCC_DDDD);
            assert_eq!(s2.gpr[RDX], 0xEEEE_FFFF_0000_1111);
            assert_eq!(s2.gpr[RCX], 0);
            assert_eq!(pair.0, [0xAAAA_BBBB_CCCC_DDDD, 0xEEEE_FFFF_0000_1111]);
        }

        #[test]
        fn xmm_and_ymm_phi_swap_cycles_execute_natively() {
            // Test a 2-register swap cycle (`XMM0 <- XMM1`, `XMM1 <- XMM0`)
            // across a branch edge to verify 64-byte scratch slot cycle-breaking!
            let run_swap = |use_ymm: bool| {
                let (v0, v1) = if use_ymm {
                    (
                        VReg::Arch(ArchReg::X86(X86Reg::Ymm(0))),
                        VReg::Arch(ArchReg::X86(X86Reg::Ymm(1))),
                    )
                } else {
                    (
                        VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                        VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
                    )
                };
                let mut b0 = SmirBlock::new(BlockId(0), 0x1000);
                b0.set_terminator(Terminator::Branch { target: BlockId(1) });
                let mut b1 = SmirBlock::new(BlockId(1), 0x1010);
                b1.phis.push(PhiNode {
                    dst: v0,
                    sources: vec![(BlockId(0), v1)],
                });
                b1.phis.push(PhiNode {
                    dst: v1,
                    sources: vec![(BlockId(0), v0)],
                });
                b1.set_terminator(Terminator::Return { values: vec![] });
                let mut func = SmirFunction::new(FunctionId(0), b0.id, 0x1000);
                func.add_block(b0);
                func.add_block(b1);

                let mut lowerer = X86_64Lowerer::new();
                let res = lowerer.lower_function(&func).expect("lower vec phi cycle");
                let bytes = lowerer.finalize().expect("finalize");
                let mem = ExecMem::new(&bytes).expect("exec mem");
                let mut state = GuestRegs::default();
                state.vector_active = if use_ymm {
                    X86_VECTOR_STATE_YMM16
                } else {
                    X86_VECTOR_STATE_XMM16
                };
                state.zmm[0] = [0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0];
                state.zmm[1] = [0xAA, 0xBB, 0xCC, 0xDD, 0, 0, 0, 0];
                mem.run(res.entry_offset, &mut state);
                if use_ymm {
                    assert_eq!(&state.zmm[0][..4], &[0xAA, 0xBB, 0xCC, 0xDD]);
                    assert_eq!(&state.zmm[1][..4], &[0x11, 0x22, 0x33, 0x44]);
                } else {
                    assert_eq!(&state.zmm[0][..2], &[0xAA, 0xBB]);
                    assert_eq!(&state.zmm[1][..2], &[0x11, 0x22]);
                }
            };
            run_swap(false);
            if std::is_x86_feature_detected!("avx") {
                run_swap(true);
            }
        }
    }
}
