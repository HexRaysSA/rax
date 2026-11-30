//! Atomic / LSE memory-ordering lowering

use crate::smir::lower::aarch64::*;
use std::collections::HashMap;

use crate::smir::ir::flags::{FlagSet, FlagUpdate};
use crate::smir::ir::ops::{
    ArmDpRegShiftKind, OpKind, SmirOp, X86AdxKind, X86BlsKind, X86CountKind,
};
use crate::smir::ir::types::{
    Address, ArchReg, ArmReg, AtomicOp, Avx10FP16Op, BlockId, Condition, ExtendOp, FenceKind,
    FpPrecision, FpRoundMode, MemWidth, MemoryOrder, OpWidth, ShiftOp, SignExtend, SrcOperand,
    VLaneOp, VReg, VecElementType, VecPermuteKind, VecReduceOp, VecUnaryOp, VecWidth,
};
use crate::smir::ir::{CallTarget, SmirBlock, SmirFunction, Terminator, TrapKind};

use super::{CodeBuffer, LowerError, LowerResult, Relocation, SmirLowerer};

impl Aarch64Lowerer {
    pub(crate) fn emit_atomic_load(&mut self, rt: u8, rn: u8, size: u32) {
        self.emit(
            (size << 30)
                | (0b001000 << 24)
                | (1 << 23)
                | (1 << 22)
                | (0b11111 << 16)
                | (1 << 15)
                | (0b11111 << 10)
                | ((rn as u32) << 5)
                | (rt as u32),
        );
    }

    pub(crate) fn emit_atomic_store(&mut self, rt: u8, rn: u8, size: u32) {
        self.emit(
            (size << 30)
                | (0b001000 << 24)
                | (1 << 23)
                | (0b11111 << 16)
                | (1 << 15)
                | (0b11111 << 10)
                | ((rn as u32) << 5)
                | (rt as u32),
        );
    }

    pub(crate) fn emit_atomic_rmw(
        &mut self,
        rt: u8,
        rn: u8,
        rs: u8,
        size: u32,
        acquire: u32,
        release: u32,
        o3: u32,
        opc: u32,
    ) {
        self.emit(
            (size << 30)
                | (0b111 << 27)
                | (acquire << 23)
                | (release << 22)
                | (1 << 21)
                | ((rs as u32) << 16)
                | (o3 << 15)
                | (opc << 12)
                | ((rn as u32) << 5)
                | (rt as u32),
        );
    }

    pub(crate) fn emit_cas(
        &mut self,
        rs: u8,
        rt: u8,
        rn: u8,
        size: u32,
        acquire: u32,
        release: u32,
    ) {
        self.emit(
            (size << 30)
                | (0b001000 << 24)
                | (1 << 23)
                | (acquire << 22)
                | (1 << 21)
                | ((rs as u32) << 16)
                | (release << 15)
                | (0b11111 << 10)
                | ((rn as u32) << 5)
                | (rt as u32),
        );
    }

    pub(crate) fn lower_atomic_addr_to_base(
        &mut self,
        avoid: &[u8],
        addr: &Address,
    ) -> Result<(Vec<u8>, u8), LowerError> {
        match addr {
            Address::Direct(base) => {
                let base_reg = Self::base_gpr(*base)?;
                if base_reg == 31 {
                    self.lower_base_offset_to_scratch(avoid, *base, 0)
                } else {
                    Ok((Vec::new(), base_reg))
                }
            }
            Address::BaseOffset { base, offset, .. } if *offset == 0 => {
                let base_reg = Self::base_gpr(*base)?;
                if base_reg == 31 {
                    self.lower_base_offset_to_scratch(avoid, *base, 0)
                } else {
                    Ok((Vec::new(), base_reg))
                }
            }
            Address::BaseOffset { base, offset, .. } => {
                self.lower_base_offset_to_scratch(avoid, *base, *offset)
            }
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => self.lower_base_index_scale_to_scratch(avoid, *base, *index, *scale, *disp),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native atomic memory address {other:?}"),
            }),
        }
    }

    pub(crate) fn atomic_order_bits(order: MemoryOrder) -> (u32, u32) {
        match order {
            MemoryOrder::Relaxed => (0, 0),
            MemoryOrder::Acquire => (1, 0),
            MemoryOrder::Release => (0, 1),
            MemoryOrder::AcqRel | MemoryOrder::SeqCst => (1, 1),
        }
    }

    pub(crate) fn lower_atomic_load(
        &mut self,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let rt = Self::dst_gpr_arm_or_x86(dst)?;
        let size = Self::mem_size(width)?;
        match order {
            MemoryOrder::Relaxed => self.lower_mem_access(rt, addr, size, 0b01),
            MemoryOrder::Acquire | MemoryOrder::SeqCst => {
                let (scratches, rn) = self.lower_atomic_addr_to_base(&[rt], addr)?;
                self.emit_atomic_load(rt, rn, size);
                self.emit_scratch_restore(&scratches);
                Ok(())
            }
            MemoryOrder::Release | MemoryOrder::AcqRel => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native atomic load order {order:?}"),
            }),
        }
    }

    pub(crate) fn lower_atomic_store(
        &mut self,
        src: VReg,
        addr: &Address,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let rt = Self::gpr_arm_or_x86(src)?;
        let size = Self::mem_size(width)?;
        match order {
            MemoryOrder::Relaxed => self.lower_mem_access(rt, addr, size, 0b00),
            MemoryOrder::Release | MemoryOrder::SeqCst => {
                let (scratches, rn) = self.lower_atomic_addr_to_base(&[rt], addr)?;
                self.emit_atomic_store(rt, rn, size);
                self.emit_scratch_restore(&scratches);
                Ok(())
            }
            MemoryOrder::Acquire | MemoryOrder::AcqRel => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native atomic store order {order:?}"),
            }),
        }
    }

    pub(crate) fn atomic_rmw_op_encoding(
        op: AtomicOp,
        src: VReg,
    ) -> Result<(u32, u32), LowerError> {
        match op {
            AtomicOp::Add => Ok((0, 0b000)),
            AtomicOp::Xor => Ok((0, 0b010)),
            AtomicOp::Or => Ok((0, 0b011)),
            AtomicOp::Max => Ok((0, 0b100)),
            AtomicOp::Min => Ok((0, 0b101)),
            AtomicOp::Umax => Ok((0, 0b110)),
            AtomicOp::Umin => Ok((0, 0b111)),
            AtomicOp::Swap => Ok((1, 0b000)),
            AtomicOp::And if src == VReg::Imm(0) => Ok((1, 0b000)),
            AtomicOp::And if src == VReg::Imm(-1) => Ok((0, 0b001)),
            AtomicOp::Sub if src == VReg::Imm(0) => Ok((0, 0b000)),
            AtomicOp::And | AtomicOp::Sub | AtomicOp::Neg | AtomicOp::Nand => {
                Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native atomic RMW op {op:?}"),
                })
            }
        }
    }

    pub(crate) fn atomic_rmw_source_gpr(op: AtomicOp, src: VReg) -> Result<u8, LowerError> {
        if op == AtomicOp::And && src == VReg::Imm(-1) {
            return Ok(31);
        }

        Self::gpr_arm_or_x86(src)
    }

    pub(crate) fn atomic_rmw_source_avoid(src: VReg) -> Result<Option<u8>, LowerError> {
        match src {
            VReg::Imm(_) => Ok(None),
            other => Ok(Some(Self::gpr_arm_or_x86(other)?)),
        }
    }

    pub(crate) fn lower_atomic_rmw(
        &mut self,
        dst: VReg,
        addr: &Address,
        src: VReg,
        op: AtomicOp,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let rt = Self::dst_gpr_arm_or_x86(dst)?;
        let size = Self::mem_size(width)?;
        let (acquire, release) = Self::atomic_order_bits(order);
        let mut addr_avoid = vec![rt];
        if let Some(src_reg) = Self::atomic_rmw_source_avoid(src)? {
            addr_avoid.push(src_reg);
        }
        let (addr_scratches, rn) = self.lower_atomic_addr_to_base(&addr_avoid, addr)?;
        if self.lse_available
            && let Ok((o3, opc)) = Self::atomic_rmw_op_encoding(op, src)
        {
            let rs = match Self::atomic_rmw_source_gpr(op, src) {
                Ok(rs) => rs,
                Err(err) => {
                    let VReg::Imm(value) = src else {
                        return Err(err);
                    };
                    let op_width = match width {
                        MemWidth::B1 | MemWidth::B2 | MemWidth::B4 => OpWidth::W32,
                        MemWidth::B8 => OpWidth::W64,
                        other => {
                            return Err(LowerError::UnsupportedOp {
                                op: format!("AArch64 native atomic RMW width {other:?}"),
                            });
                        }
                    };
                    let scratches = Self::scratch_regs(&[rt, rn], 1)?;
                    let scratch = scratches[0];
                    self.emit_scratch_save(&scratches);
                    self.emit_mov_imm(scratch, value, op_width)?;
                    self.emit_atomic_rmw(rt, rn, scratch, size, acquire, release, o3, opc);
                    self.emit_scratch_restore(&scratches);
                    self.emit_scratch_restore(&addr_scratches);
                    return Ok(());
                }
            };
            self.emit_atomic_rmw(rt, rn, rs, size, acquire, release, o3, opc);
            self.emit_scratch_restore(&addr_scratches);
            return Ok(());
        }

        self.lower_atomic_rmw_exclusive_loop(rt, rn, src, op, width, size, acquire, release)?;
        self.emit_scratch_restore(&addr_scratches);
        Ok(())
    }

    pub(crate) fn lower_ldclr_exclusive_loop(
        &mut self,
        rt: u8,
        rn: u8,
        rs: u8,
        width: MemWidth,
        size: u32,
        acquire: u32,
        release: u32,
    ) -> Result<(), LowerError> {
        let op_width = match width {
            MemWidth::B1 | MemWidth::B2 | MemWidth::B4 => OpWidth::W32,
            MemWidth::B8 => OpWidth::W64,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native LDCLR width {other:?}"),
                });
            }
        };
        let need_base = rt == rn;
        let need_operand = rs == rt;
        let scratch_count = 2 + usize::from(need_base) + usize::from(need_operand);
        let scratches = Self::scratch_regs(&[rt, rn, rs], scratch_count)?;
        let mut idx = 0;
        let work = scratches[idx];
        idx += 1;
        let status = scratches[idx];
        idx += 1;
        let base = if need_base {
            let reg = scratches[idx];
            idx += 1;
            reg
        } else {
            rn
        };
        let operand = if need_operand { scratches[idx] } else { rs };

        self.emit_scratch_save(&scratches);
        if need_base {
            self.emit_mov_reg(base, rn, OpWidth::W64)?;
        }
        if need_operand {
            self.emit_mov_reg(operand, rs, op_width)?;
        }

        let loop_start = self.code.position();
        self.emit_load_exclusive_ordered(rt, base, size, acquire);
        // BIC work, rt, operand (rt & !operand)
        self.emit_logic_shifted(work, rt, operand, 0b00, true, 0, 0, op_width)?;
        self.emit_store_exclusive_ordered(status, work, base, size, release);
        self.emit_compare_branch_to_offset(status, true, loop_start)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(crate) fn lower_atomic_rmw_exclusive_loop(
        &mut self,
        rt: u8,
        rn: u8,
        src: VReg,
        op: AtomicOp,
        width: MemWidth,
        size: u32,
        acquire: u32,
        release: u32,
    ) -> Result<(), LowerError> {
        let op_width = match width {
            MemWidth::B1 | MemWidth::B2 | MemWidth::B4 => OpWidth::W32,
            MemWidth::B8 => OpWidth::W64,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native atomic RMW width {other:?}"),
                });
            }
        };

        let src_reg = match src {
            VReg::Imm(0) => Some(31),
            VReg::Imm(_) => None,
            other => Some(Self::gpr_arm_or_x86(other)?),
        };

        let needs_flags = matches!(
            op,
            AtomicOp::Max | AtomicOp::Min | AtomicOp::Umax | AtomicOp::Umin
        );
        let needs_signed_subword = matches!(op, AtomicOp::Max | AtomicOp::Min)
            && matches!(width, MemWidth::B1 | MemWidth::B2);
        let needs_unsigned_subword = matches!(op, AtomicOp::Umax | AtomicOp::Umin)
            && matches!(width, MemWidth::B1 | MemWidth::B2);

        let need_base = rt == rn;
        let need_operand = src_reg.is_none()
            || src_reg == Some(rt)
            || needs_signed_subword
            || needs_unsigned_subword;
        let scratch_count = 2
            + usize::from(need_base)
            + usize::from(need_operand)
            + usize::from(needs_flags)
            + usize::from(needs_signed_subword);
        let mut avoid = vec![rt, rn];
        if let Some(src_reg) = src_reg {
            avoid.push(src_reg);
        }
        let scratches = Self::scratch_regs(&avoid, scratch_count)?;
        let mut scratch_index = 0;
        let work = scratches[scratch_index];
        scratch_index += 1;
        let status = scratches[scratch_index];
        scratch_index += 1;
        let base = if need_base {
            let reg = scratches[scratch_index];
            scratch_index += 1;
            reg
        } else {
            rn
        };
        let operand = if need_operand {
            let reg = scratches[scratch_index];
            scratch_index += 1;
            Some(reg)
        } else {
            None
        };
        let saved_flags = if needs_flags {
            let reg = scratches[scratch_index];
            scratch_index += 1;
            Some(reg)
        } else {
            None
        };
        let lhs_sext = if needs_signed_subword {
            Some(scratches[scratch_index])
        } else {
            None
        };

        self.emit_scratch_save(&scratches);
        if need_base {
            self.emit_mov_reg(base, rn, OpWidth::W64)?;
        }
        let operand = if let Some(operand) = operand {
            match src {
                VReg::Imm(value) => self.emit_mov_imm(operand, value, op_width)?,
                _ => self.emit_mov_reg(operand, src_reg.unwrap(), op_width)?,
            }
            if needs_signed_subword {
                let imms = if width == MemWidth::B1 { 7 } else { 15 };
                self.emit_bitfield(operand, operand, 0b00, 0, imms, OpWidth::W32)?;
            } else if needs_unsigned_subword {
                self.emit_mask_cas_compare_value(operand, width)?;
            }
            operand
        } else {
            src_reg.unwrap()
        };
        if let Some(saved_flags) = saved_flags {
            self.emit_sysreg(saved_flags, ArmReg::Nzcv, true)?;
        }

        let loop_start = self.code.position();
        self.emit_load_exclusive_ordered(rt, base, size, acquire);
        match op {
            AtomicOp::Add => {
                self.emit_addsub_reg(work, rt, operand, false, false, op_width)?;
            }
            AtomicOp::Sub => {
                self.emit_addsub_reg(work, rt, operand, true, false, op_width)?;
            }
            AtomicOp::And => {
                self.emit_logic_shifted(work, rt, operand, 0b00, false, 0, 0, op_width)?;
            }
            AtomicOp::Or => {
                self.emit_logic_shifted(work, rt, operand, 0b01, false, 0, 0, op_width)?;
            }
            AtomicOp::Xor => {
                self.emit_logic_shifted(work, rt, operand, 0b10, false, 0, 0, op_width)?;
            }
            AtomicOp::Neg => {
                self.emit_addsub_reg(work, 31, rt, true, false, op_width)?;
            }
            AtomicOp::Nand => {
                self.emit_logic_shifted(work, rt, operand, 0b00, false, 0, 0, op_width)?;
                self.emit_logic_shifted(work, 31, work, 0b01, true, 0, 0, op_width)?;
            }
            AtomicOp::Swap => {
                self.emit_mov_reg(work, operand, op_width)?;
            }
            AtomicOp::Max | AtomicOp::Min | AtomicOp::Umax | AtomicOp::Umin => {
                let lhs = if let Some(lhs_sext) = lhs_sext {
                    let imms = if width == MemWidth::B1 { 7 } else { 15 };
                    self.emit_bitfield(lhs_sext, rt, 0b00, 0, imms, OpWidth::W32)?;
                    lhs_sext
                } else {
                    rt
                };
                self.emit_addsub_reg(31, lhs, operand, true, true, op_width)?;
                let cond = match op {
                    AtomicOp::Max => Self::arm_cond_code(Condition::Sgt)?,
                    AtomicOp::Min => Self::arm_cond_code(Condition::Slt)?,
                    AtomicOp::Umax => Self::arm_cond_code(Condition::Ugt)?,
                    AtomicOp::Umin => Self::arm_cond_code(Condition::Ult)?,
                    _ => unreachable!(),
                };
                self.emit_cond_select(work, lhs, operand, cond, 0, 0, op_width)?;
            }
        }
        self.emit_store_exclusive_ordered(status, work, base, size, release);
        self.emit_compare_branch_to_offset(status, true, loop_start)?;
        if let Some(saved_flags) = saved_flags {
            self.emit_sysreg(saved_flags, ArmReg::Nzcv, false)?;
        }
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(crate) fn atomic_cmpxadd_flags_width(width: MemWidth) -> Result<OpWidth, LowerError> {
        match width {
            MemWidth::B1 => Ok(OpWidth::W8),
            MemWidth::B2 => Ok(OpWidth::W16),
            MemWidth::B4 => Ok(OpWidth::W32),
            MemWidth::B8 => Ok(OpWidth::W64),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native AtomicCmpXadd width {other:?}"),
            }),
        }
    }

    pub(crate) fn emit_mask_cas_compare_value(
        &mut self,
        reg: u8,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        match width {
            MemWidth::B1 => self.emit_bitfield(reg, reg, 0b10, 0, 7, OpWidth::W32),
            MemWidth::B2 => self.emit_bitfield(reg, reg, 0b10, 0, 15, OpWidth::W32),
            MemWidth::B4 | MemWidth::B8 => Ok(()),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native CAS width {other:?}"),
            }),
        }
    }

    pub(crate) fn lower_cas(
        &mut self,
        dst: VReg,
        success: VReg,
        addr: &Address,
        expected: VReg,
        new_val: VReg,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let dst_reg = Self::dst_gpr_arm_or_x86(dst)?;
        let expected_reg = Self::gpr_arm_or_x86(expected)?;
        let new_reg = Self::gpr_arm_or_x86(new_val)?;
        let size = Self::mem_size(width)?;
        let compare_width = Self::cas_compare_width(width)?;
        let (acquire, release) = Self::atomic_order_bits(order);
        let success_reg = match success {
            VReg::Virtual(_) => None,
            other => Some(Self::dst_gpr_arm_or_x86(other)?),
        };

        let mut addr_avoid = vec![dst_reg, expected_reg, new_reg];
        if let Some(success_reg) = success_reg {
            addr_avoid.push(success_reg);
        }
        let (addr_scratches, rn) = self.lower_atomic_addr_to_base(&addr_avoid, addr)?;

        if !self.lse_available {
            self.lower_cas_exclusive_loop(
                dst_reg,
                success_reg,
                rn,
                expected_reg,
                new_reg,
                width,
                size,
                compare_width,
                acquire,
                release,
            )?;
            self.emit_scratch_restore(&addr_scratches);
            return Ok(());
        }

        if dst == expected && success_reg.is_none() {
            self.emit_cas(dst_reg, new_reg, rn, size, acquire, release);
            self.emit_scratch_restore(&addr_scratches);
            return Ok(());
        }

        let need_compare = dst != expected;
        let need_saved_expected = success_reg.is_some() && dst == expected;
        let need_masked_expected = success_reg.is_some()
            && dst != expected
            && matches!(width, MemWidth::B1 | MemWidth::B2);
        let need_saved_flags = success_reg.is_some();
        let scratch_count = usize::from(need_compare)
            + usize::from(need_saved_expected)
            + usize::from(need_masked_expected)
            + usize::from(need_saved_flags);

        let mut avoid = vec![dst_reg, expected_reg, new_reg, rn];
        if let Some(success_reg) = success_reg {
            avoid.push(success_reg);
        }
        let scratches = Self::scratch_regs(&avoid, scratch_count)?;
        let mut scratch_index = 0;
        let compare_reg = if need_compare {
            let reg = scratches[scratch_index];
            scratch_index += 1;
            reg
        } else {
            dst_reg
        };
        let saved_expected = if need_saved_expected {
            let reg = scratches[scratch_index];
            scratch_index += 1;
            Some(reg)
        } else {
            None
        };
        let masked_expected = if need_masked_expected {
            let reg = scratches[scratch_index];
            scratch_index += 1;
            Some(reg)
        } else {
            None
        };
        let saved_flags = if need_saved_flags {
            Some(scratches[scratch_index])
        } else {
            None
        };

        self.emit_scratch_save(&scratches);
        if need_compare {
            self.emit_mov_reg(compare_reg, expected_reg, compare_width)?;
        }
        if let Some(saved_expected) = saved_expected {
            self.emit_mov_reg(saved_expected, expected_reg, compare_width)?;
            self.emit_mask_cas_compare_value(saved_expected, width)?;
        }

        self.emit_cas(compare_reg, new_reg, rn, size, acquire, release);
        if need_compare {
            self.emit_mov_reg(dst_reg, compare_reg, compare_width)?;
        }
        if let Some(success_reg) = success_reg {
            let expected_for_compare = if let Some(saved_expected) = saved_expected {
                saved_expected
            } else if let Some(masked_expected) = masked_expected {
                self.emit_mov_reg(masked_expected, expected_reg, OpWidth::W32)?;
                self.emit_mask_cas_compare_value(masked_expected, width)?;
                masked_expected
            } else {
                expected_reg
            };
            let saved_flags = saved_flags.expect("observable CAS success saves flags");
            self.emit_sysreg(saved_flags, ArmReg::Nzcv, true)?;
            self.emit_addsub_shifted(
                31,
                compare_reg,
                expected_for_compare,
                true,
                true,
                0,
                0,
                compare_width,
            )?;
            self.lower_test_condition(Self::arm_x_reg(success_reg), Condition::Eq)?;
            self.emit_sysreg(saved_flags, ArmReg::Nzcv, false)?;
        }
        self.emit_scratch_restore(&scratches);
        self.emit_scratch_restore(&addr_scratches);
        Ok(())
    }

    pub(crate) fn lower_cas_exclusive_loop(
        &mut self,
        dst_reg: u8,
        success_reg: Option<u8>,
        rn: u8,
        expected_reg: u8,
        new_reg: u8,
        width: MemWidth,
        size: u32,
        compare_width: OpWidth,
        acquire: u32,
        release: u32,
    ) -> Result<(), LowerError> {
        let need_mask_expected = matches!(width, MemWidth::B1 | MemWidth::B2);
        let scratch_count = 2 + usize::from(need_mask_expected);
        let mut avoid = vec![dst_reg, rn, expected_reg, new_reg];
        if let Some(sreg) = success_reg {
            avoid.push(sreg);
        }
        let scratches = Self::scratch_regs(&avoid, scratch_count)?;
        let old_val = scratches[0];
        let status_or_diff = scratches[1];
        let exp_masked = need_mask_expected.then(|| scratches[2]);

        self.emit_scratch_save(&scratches);
        let cmp_expected = if let Some(exp_masked) = exp_masked {
            self.emit_mov_reg(exp_masked, expected_reg, OpWidth::W32)?;
            self.emit_mask_cas_compare_value(exp_masked, width)?;
            exp_masked
        } else {
            expected_reg
        };

        let loop_start = self.code.position();
        self.emit_load_exclusive_ordered(old_val, rn, size, acquire);
        // NZCV-clean comparison: EOR produces 0 iff equal (32-bit EOR zero-extends to 64-bit).
        self.emit_logic_shifted(
            status_or_diff,
            old_val,
            cmp_expected,
            0b10,
            false,
            0,
            0,
            compare_width,
        )?;
        let mismatch_branch = self.code.position();
        self.emit(0xb500_0000 | u32::from(status_or_diff)); // cbnz status_or_diff, mismatch
        self.emit_store_exclusive_ordered(status_or_diff, new_reg, rn, size, release);
        self.emit_compare_branch_to_offset(status_or_diff, true, loop_start)?;

        // Match & store succeeded.
        self.emit_mov_reg(dst_reg, old_val, compare_width)?;
        if let Some(sreg) = success_reg {
            self.emit_mov_imm(sreg, 1, OpWidth::W32)?;
        }
        let done_branch = self.code.position();
        self.emit(0x1400_0000); // b done

        // Mismatch: clear monitor, write observed value and success = 0.
        self.patch_compare_branch_to_current(mismatch_branch, status_or_diff, true)?;
        self.emit(0xd503_3f5f); // clrex
        self.emit_mov_reg(dst_reg, old_val, compare_width)?;
        if let Some(sreg) = success_reg {
            self.emit_mov_imm(sreg, 0, OpWidth::W32)?;
        }

        self.patch_branch_to_current(done_branch)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(crate) fn emit_casp(&mut self, rs: u8, rt: u8, rn: u8, acquire: u32, release: u32) {
        self.emit(
            0x4820_7c00
                | (acquire << 22)
                | (u32::from(rs) << 16)
                | (release << 15)
                | (u32::from(rn) << 5)
                | u32::from(rt),
        );
    }

    pub(crate) fn emit_ldxp_ordered(&mut self, rt1: u8, rt2: u8, rn: u8, acquire: u32) {
        self.emit(
            0xc87f_0000
                | (acquire << 15)
                | (u32::from(rt2) << 10)
                | (u32::from(rn) << 5)
                | u32::from(rt1),
        );
    }

    pub(crate) fn emit_stxp_ordered(&mut self, rs: u8, rt1: u8, rt2: u8, rn: u8, release: u32) {
        self.emit(
            0xc820_0000
                | (u32::from(rs) << 16)
                | (release << 15)
                | (u32::from(rt2) << 10)
                | (u32::from(rn) << 5)
                | u32::from(rt1),
        );
    }

    /// Lower 128-bit double-register compare-and-swap (`CasPair`).
    /// Uses LSE `CASP` when available for even/odd non-overlapping pairs with
    /// discarded `success`; otherwise emits baseline ARMv8.0-A NZCV-clean
    /// `LDXP`/`LDAXP` + `STXP`/`STLXP` + `CLREX`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_cas_pair(
        &mut self,
        dst_lo: VReg,
        dst_hi: VReg,
        success: VReg,
        addr: &Address,
        expected_lo: VReg,
        expected_hi: VReg,
        new_lo: VReg,
        new_hi: VReg,
        order: MemoryOrder,
        _failure_order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let dst_lo_reg = Self::dst_gpr_arm_or_x86(dst_lo)?;
        let dst_hi_reg = Self::dst_gpr_arm_or_x86(dst_hi)?;
        if dst_lo_reg == dst_hi_reg {
            return Err(LowerError::InvalidOperand {
                op: "AArch64 native CasPair".into(),
                operand: format!("aliased destinations X{dst_lo_reg}"),
            });
        }
        let exp_lo_reg = Self::gpr_arm_or_x86(expected_lo)?;
        let exp_hi_reg = Self::gpr_arm_or_x86(expected_hi)?;
        let new_lo_reg = Self::gpr_arm_or_x86(new_lo)?;
        let new_hi_reg = Self::gpr_arm_or_x86(new_hi)?;
        let success_reg = match success {
            VReg::Virtual(_) => None,
            other => Some(Self::dst_gpr_arm_or_x86(other)?),
        };
        let (acquire, release) = Self::atomic_order_bits(order);

        let mut addr_avoid = vec![
            dst_lo_reg, dst_hi_reg, exp_lo_reg, exp_hi_reg, new_lo_reg, new_hi_reg,
        ];
        if let Some(sreg) = success_reg {
            addr_avoid.push(sreg);
        }
        let (addr_scratches, rn) = self.lower_atomic_addr_to_base(&addr_avoid, addr)?;

        if self.lse_available
            && success_reg.is_none()
            && exp_lo_reg.is_multiple_of(2)
            && exp_hi_reg == exp_lo_reg + 1
            && new_lo_reg.is_multiple_of(2)
            && new_hi_reg == new_lo_reg + 1
            && dst_lo_reg == exp_lo_reg
            && dst_hi_reg == exp_hi_reg
            && exp_lo_reg != new_lo_reg
        {
            self.emit_casp(exp_lo_reg, new_lo_reg, rn, acquire, release);
            self.emit_scratch_restore(&addr_scratches);
            return Ok(());
        }

        let mut avoid = addr_avoid;
        avoid.push(rn);
        let scratches = Self::scratch_regs(&avoid, 4)?;
        let old_lo = scratches[0];
        let old_hi = scratches[1];
        let diff_or_status = scratches[2];
        let tmp_diff = scratches[3];

        self.emit_scratch_save(&scratches);
        let loop_start = self.code.position();
        self.emit_ldxp_ordered(old_lo, old_hi, rn, acquire);
        self.emit_logic_shifted(
            diff_or_status,
            old_lo,
            exp_lo_reg,
            0b10,
            false,
            0,
            0,
            OpWidth::W64,
        )?;
        self.emit_logic_shifted(
            tmp_diff,
            old_hi,
            exp_hi_reg,
            0b10,
            false,
            0,
            0,
            OpWidth::W64,
        )?;
        self.emit_logic_shifted(
            diff_or_status,
            diff_or_status,
            tmp_diff,
            0b01,
            false,
            0,
            0,
            OpWidth::W64,
        )?;
        let mismatch_branch = self.code.position();
        self.emit(0xb500_0000 | u32::from(diff_or_status)); // cbnz diff_or_status, mismatch
        self.emit_stxp_ordered(diff_or_status, new_lo_reg, new_hi_reg, rn, release);
        self.emit_compare_branch_to_offset(diff_or_status, true, loop_start)?;

        self.emit_mov_reg(dst_lo_reg, old_lo, OpWidth::W64)?;
        self.emit_mov_reg(dst_hi_reg, old_hi, OpWidth::W64)?;
        if let Some(sreg) = success_reg {
            self.emit_mov_imm(sreg, 1, OpWidth::W32)?;
        }
        let done_branch = self.code.position();
        self.emit(0x1400_0000); // b done

        self.patch_compare_branch_to_current(mismatch_branch, diff_or_status, true)?;
        self.emit(0xd503_3f5f); // clrex
        self.emit_mov_reg(dst_lo_reg, old_lo, OpWidth::W64)?;
        self.emit_mov_reg(dst_hi_reg, old_hi, OpWidth::W64)?;
        if let Some(sreg) = success_reg {
            self.emit_mov_imm(sreg, 0, OpWidth::W32)?;
        }

        self.patch_branch_to_current(done_branch)?;
        self.emit_scratch_restore(&scratches);
        self.emit_scratch_restore(&addr_scratches);
        Ok(())
    }

    pub(crate) fn lower_atomic_cmpxadd(
        &mut self,
        dst_old: VReg,
        addr: &Address,
        cmp: VReg,
        add: VReg,
        cond: Condition,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let dst_reg = Self::dst_gpr_arm_or_x86(dst_old)?;
        let cmp_reg = Self::gpr_arm_or_x86(cmp)?;
        let add_reg = Self::gpr_arm_or_x86(add)?;
        let size = Self::mem_size(width)?;
        let flags_width = Self::atomic_cmpxadd_flags_width(width)?;
        let emit_width = Self::cas_compare_width(width)?;
        let cond_code = Self::arm_cond_code(cond)?;
        let (acquire, release) = Self::atomic_order_bits(order);

        let (addr_scratches, rn) =
            self.lower_atomic_addr_to_base(&[dst_reg, cmp_reg, add_reg], addr)?;
        let need_base = rn == dst_reg;
        let need_saved_cmp = cmp_reg == dst_reg;
        let need_saved_add = add_reg == dst_reg;
        let need_subword_compare = matches!(flags_width, OpWidth::W8 | OpWidth::W16);

        let scratch_count = 2
            + usize::from(need_base)
            + usize::from(need_saved_cmp)
            + usize::from(need_saved_add)
            + if need_subword_compare { 2 } else { 0 };
        let scratches = Self::scratch_regs(&[dst_reg, rn, cmp_reg, add_reg], scratch_count)?;
        let mut scratch_index = 0;
        let work = scratches[scratch_index];
        scratch_index += 1;
        let status = scratches[scratch_index];
        scratch_index += 1;
        let base = if need_base {
            let reg = scratches[scratch_index];
            scratch_index += 1;
            reg
        } else {
            rn
        };
        let cmp_operand = if need_saved_cmp {
            let reg = scratches[scratch_index];
            scratch_index += 1;
            reg
        } else {
            cmp_reg
        };
        let add_operand = if need_saved_add {
            let reg = scratches[scratch_index];
            scratch_index += 1;
            reg
        } else {
            add_reg
        };
        let compare_lhs = if need_subword_compare {
            let reg = scratches[scratch_index];
            scratch_index += 1;
            Some(reg)
        } else {
            None
        };
        let compare_rhs = if need_subword_compare {
            Some(scratches[scratch_index])
        } else {
            None
        };

        self.emit_scratch_save(&scratches);
        if need_base {
            self.emit_mov_reg(base, rn, OpWidth::W64)?;
        }
        if need_saved_cmp {
            self.emit_mov_reg(cmp_operand, cmp_reg, emit_width)?;
        }
        if need_saved_add {
            self.emit_mov_reg(add_operand, add_reg, emit_width)?;
        }

        let loop_start = self.code.position();
        self.emit_load_exclusive_ordered(dst_reg, base, size, acquire);
        if let (Some(lhs), Some(rhs)) = (compare_lhs, compare_rhs) {
            self.emit_shifted_subword_addsub_operand(lhs, dst_reg, flags_width)?;
            self.emit_shifted_subword_addsub_operand(rhs, cmp_operand, flags_width)?;
            self.emit_addsub_reg(31, lhs, rhs, true, true, OpWidth::W32)?;
        } else {
            self.emit_addsub_reg(31, dst_reg, cmp_operand, true, true, emit_width)?;
        }
        self.emit_addsub_reg(work, dst_reg, add_operand, false, false, emit_width)?;
        self.emit_cond_select(work, work, dst_reg, cond_code, 0, 0, emit_width)?;
        self.emit_store_exclusive_ordered(status, work, base, size, release);
        self.emit_compare_branch_to_offset(status, true, loop_start)?;

        self.emit_scratch_restore(&scratches);
        self.emit_scratch_restore(&addr_scratches);
        Ok(())
    }
}
