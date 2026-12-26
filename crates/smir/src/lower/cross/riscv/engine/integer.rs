//! Integer operations, comparisons and selections.

use super::analysis::{FCSR, Guest, guest_register};
use super::masm::{Alu, Cc, DivResults, Gpr, Masm, Shift, Unary};
use super::reservations::is_part_of_reserved_access;
use super::values::{BOX_SINGLE, Operand};
use super::{Engine, frame, unsupported, virtual_id};
use crate::ir::SmirBlock;
use crate::ir::Terminator;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{Condition, FenceKind, OpWidth, SrcOperand, VReg};
use crate::lower::LowerError;

/// A comparison whose flags do not survive until every reader.
#[derive(Clone, Copy, Debug)]
pub(super) struct SavedComparison {
    wide: bool,
    /// Block position after which the host flags are gone.
    valid_until: usize,
}

fn condition(cond: Condition) -> Result<Option<Cc>, LowerError> {
    Ok(Some(match cond {
        Condition::Eq => Cc::Eq,
        Condition::Ne => Cc::Ne,
        Condition::Ult => Cc::Ult,
        Condition::Ule => Cc::Ule,
        Condition::Ugt => Cc::Ugt,
        Condition::Uge => Cc::Uge,
        Condition::Slt => Cc::Slt,
        Condition::Sle => Cc::Sle,
        Condition::Sgt => Cc::Sgt,
        Condition::Sge => Cc::Sge,
        Condition::Always => return Ok(None),
        other => return unsupported(format_args!("condition {other:?}")),
    }))
}

fn condition_reader(kind: &OpKind) -> Option<(VReg, Condition)> {
    match kind {
        OpKind::SetCC { dst, cond, .. } | OpKind::TestCondition { dst, cond } => {
            Some((*dst, *cond))
        }
        _ => None,
    }
}

fn no_flags(kind: &OpKind) -> bool {
    matches!(kind, OpKind::Cmp { .. }) || kind.flags_written().is_empty()
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Lower an operation of this module. Returns false for other operations.
    pub(super) fn lower_integer(
        &mut self,
        block: &'a SmirBlock,
        position: usize,
    ) -> Result<bool, LowerError> {
        let kind = &block.ops[position].kind;
        if self.skip == Some(position) {
            self.skip = None;
            return Ok(true);
        }
        if !no_flags(kind) {
            return unsupported(format_args!("flag result of {kind:?}"));
        }
        match kind {
            OpKind::Nop | OpKind::SpinHint => {}
            // The lifter puts fences around LR and SC, which are lowered with
            // their ordering.
            OpKind::Fence { .. } if is_part_of_reserved_access(block, position) => {}
            OpKind::Fence { .. } => self.lower_fence(block, position),
            OpKind::Mov { dst, src, width } => self.lower_mov(*dst, src, *width)?,
            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                ..
            } => self.lower_binary(Alu::Add, *dst, *src1, src2, *width)?,
            OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                ..
            } => self.lower_binary(Alu::Sub, *dst, *src1, src2, *width)?,
            OpKind::And {
                dst,
                src1,
                src2,
                width,
                ..
            } => {
                if !self.fuse_masked_count(block, position)? {
                    self.lower_binary(Alu::And, *dst, *src1, src2, *width)?;
                }
            }
            OpKind::Or {
                dst,
                src1,
                src2,
                width,
                ..
            } => {
                if !self.lower_boxing(*dst, *src1, src2, *width)? {
                    self.lower_binary(Alu::Or, *dst, *src1, src2, *width)?;
                }
            }
            OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                ..
            } => {
                if !self.fuse_inverted(block, position)? {
                    self.lower_binary(Alu::Xor, *dst, *src1, src2, *width)?;
                }
            }
            OpKind::AndNot {
                dst,
                src1,
                src2,
                width,
                ..
            } => self.lower_binary(Alu::AndNot, *dst, *src1, src2, *width)?,
            OpKind::Not { dst, src, width } => {
                if !self.fuse_inverted(block, position)? {
                    self.lower_binary(Alu::Xor, *dst, *src, &SrcOperand::Imm(-1), *width)?;
                }
            }
            OpKind::Neg {
                dst, src, width, ..
            } => self.lower_binary(Alu::Sub, *dst, VReg::Imm(0), &SrcOperand::Reg(*src), *width)?,
            OpKind::Shl {
                dst,
                src,
                amount,
                width,
                ..
            } => {
                if !self.fuse_shift_add(block, position)? {
                    self.lower_shift(Shift::Shl, *dst, *src, amount, *width)?;
                }
            }
            OpKind::Shr {
                dst,
                src,
                amount,
                width,
                ..
            } => self.lower_shift(Shift::Shr, *dst, *src, amount, *width)?,
            OpKind::Sar {
                dst,
                src,
                amount,
                width,
                ..
            } => self.lower_shift(Shift::Sar, *dst, *src, amount, *width)?,
            OpKind::Ror {
                dst,
                src,
                amount,
                width,
                ..
            } => self.lower_rotate(false, *dst, *src, amount, *width)?,
            OpKind::Rol {
                dst,
                src,
                amount,
                width,
                ..
            } => self.lower_rotate(true, *dst, *src, amount, *width)?,
            OpKind::MulU {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                ..
            } => self.lower_mul(false, *dst_lo, *dst_hi, *src1, src2, *width)?,
            OpKind::MulS {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                ..
            } => self.lower_mul(true, *dst_lo, *dst_hi, *src1, src2, *width)?,
            OpKind::DivU {
                quot,
                rem,
                src1,
                src2,
                width,
                ..
            } => self.lower_div(false, *quot, *rem, *src1, src2, *width)?,
            OpKind::DivS {
                quot,
                rem,
                src1,
                src2,
                width,
                ..
            } => self.lower_div(true, *quot, *rem, *src1, src2, *width)?,
            OpKind::Cmp { src1, src2, width } => {
                self.lower_cmp(block, position, *src1, src2, *width)?;
            }
            OpKind::SetCC { dst, cond, .. } | OpKind::TestCondition { dst, cond } => {
                // Host flags do not survive from one block to the next.
                let is_compared = block.ops[..position]
                    .iter()
                    .rev()
                    .any(|op| matches!(op.kind, OpKind::Cmp { .. }));
                if !is_compared && *cond != Condition::Always {
                    return unsupported(format_args!("{kind:?} without a comparison"));
                }
                self.lower_set(position, *dst, *cond)?;
            }
            OpKind::Select {
                dst,
                cond,
                src_true,
                src_false,
                width,
            } => self.lower_select(*dst, *cond, *src_true, *src_false, *width)?,
            OpKind::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            } => self.lower_extend(false, *dst, *src, *from_width, *to_width)?,
            OpKind::SignExtend {
                dst,
                src,
                from_width,
                to_width,
            } => self.lower_extend(true, *dst, *src, *from_width, *to_width)?,
            OpKind::Truncate {
                dst, src, to_width, ..
            } => self.lower_extend(false, *dst, *src, *to_width, OpWidth::W64)?,
            OpKind::Clz { dst, src, width } => self.lower_unary(Unary::Clz, *dst, *src, *width)?,
            OpKind::Ctz { dst, src, width } => self.lower_unary(Unary::Ctz, *dst, *src, *width)?,
            OpKind::Popcnt { dst, src, width } => {
                self.lower_unary(Unary::Popcnt, *dst, *src, *width)?;
            }
            OpKind::Bswap { dst, src, width } => {
                self.lower_unary(Unary::Bswap, *dst, *src, *width)?;
            }
            OpKind::Rbit { dst, src, width } => {
                self.lower_unary(Unary::Rbit, *dst, *src, *width)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn register_width(width: OpWidth) -> Result<bool, LowerError> {
        match width {
            OpWidth::W32 => Ok(false),
            OpWidth::W64 => Ok(true),
            other => unsupported(format_args!("operation width {other:?}")),
        }
    }

    /// Whether an operation of `width` uses 64-bit registers. Narrower ones
    /// use 32 bits.
    fn scalar_width(width: OpWidth) -> Result<bool, LowerError> {
        if width.bits() > 64 {
            return unsupported(format_args!("operation width {width:?}"));
        }
        Ok(width == OpWidth::W64)
    }

    /// Clear the bits above a narrow result.
    fn trim(&mut self, reg: Gpr, width: OpWidth) {
        if width.bits() < 32 {
            self.m.extend(reg, reg, width.bits(), false);
        }
    }

    fn lower_mov(
        &mut self,
        dst: VReg,
        source: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let wide = Self::scalar_width(width)?;
        if let SrcOperand::Reg(src) = source
            && wide
            && self.move_float(dst, *src)
        {
            return Ok(());
        }
        match self.operand(source, M::T0)? {
            Operand::Immediate(value) => self.define_constant(dst, value as u64 & width.mask()),
            Operand::Register(value) if wide => self.define(dst, value),
            Operand::Register(value) => {
                let target = self.target(dst, M::T0);
                self.m.extend(target, value, width.bits(), false);
                self.define(dst, target)
            }
        }
    }

    /// Copy between two pinned floating-point registers.
    fn move_float(&mut self, dst: VReg, src: VReg) -> bool {
        let (Some(Guest::Float(to)), Some(Guest::Float(from))) =
            (guest_register(dst), guest_register(src))
        else {
            return false;
        };
        let (Some(to_host), Some(from_host)) =
            (self.regions.float_pins[to], self.regions.float_pins[from])
        else {
            return false;
        };
        let single = self.state.singles & (1 << from) != 0;
        let unboxed = self.state.unboxed & (1 << from) != 0;
        if to != from {
            self.m.fmov(to_host, from_host);
        }
        self.note_float(to, single, unboxed);
        true
    }

    /// `fd = value | 0xffff_ffff_0000_0000` places a binary32 value in a
    /// floating-point register. The host register only needs the low half.
    fn lower_boxing(
        &mut self,
        dst: VReg,
        src: VReg,
        source: &SrcOperand,
        width: OpWidth,
    ) -> Result<bool, LowerError> {
        let Some(n) = boxed_destination(dst, source, width) else {
            return Ok(false);
        };
        let Some(host) = self.regions.float_pins[n] else {
            return Ok(false);
        };
        let value = self.low_value(src, M::T0)?;
        self.m.fmov_from_gpr(false, host, value);
        self.note_float(n, true, true);
        Ok(true)
    }

    fn lower_binary(
        &mut self,
        op: Alu,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let wide = Self::scalar_width(width)?;
        if self.lower_shifted_binary(op, dst, src1, src2, width)? {
            return Ok(());
        }
        let commutes = matches!(op, Alu::Add | Alu::And | Alu::Or | Alu::Xor);
        let swapped = match (self.constant(src1), src2) {
            (Some(value), SrcOperand::Reg(reg)) if commutes && self.constant(*reg).is_none() => {
                Some((*reg, SrcOperand::Imm(value as i64)))
            }
            _ => None,
        };
        let (src1, src2) = match &swapped {
            Some((reg, source)) => (*reg, source),
            None => (src1, src2),
        };
        let a = self.value(src1, M::T0)?;
        let b = self.operand(src2, M::T1)?;
        let target = self.target(dst, M::T0);
        match b {
            Operand::Register(b) => self.m.alu(op, wide, target, a, b),
            Operand::Immediate(value) => self.m.alu_imm(op, wide, target, a, value),
        }
        self.trim(target, width);
        self.define(dst, target)
    }

    /// Combine a shift by 1 to 3 with the addition that consumes it.
    fn fuse_shift_add(
        &mut self,
        block: &'a SmirBlock,
        position: usize,
    ) -> Result<bool, LowerError> {
        let OpKind::Shl {
            dst: shifted,
            src,
            amount,
            width: OpWidth::W64,
            ..
        } = &block.ops[position].kind
        else {
            return Ok(false);
        };
        let amount = match amount {
            SrcOperand::Imm(value @ 1..=3) | SrcOperand::Imm64(value @ 1..=3) => *value as u32,
            _ => return Ok(false),
        };
        let Some(OpKind::Add {
            dst,
            src1,
            src2: SrcOperand::Reg(src2),
            width: OpWidth::W64,
            ..
        }) = block.ops.get(position + 1).map(|op| &op.kind)
        else {
            return Ok(false);
        };
        let other = match (src1 == shifted, src2 == shifted) {
            (true, false) => *src2,
            (false, true) => *src1,
            _ => return Ok(false),
        };
        if !no_flags(&block.ops[position + 1].kind) || !self.dies_at(*shifted, position + 1) {
            return Ok(false);
        }
        let base = self.value(other, M::T0)?;
        let index = self.value(*src, M::T1)?;
        let target = self.target(*dst, M::T0);
        self.m.add_shifted(target, base, index, amount);
        self.define(*dst, target)?;
        self.skip = Some(position + 1);
        Ok(true)
    }

    /// Drop the mask of the count in front of a 32-bit shift. Both hosts take
    /// the count of such a shift modulo 32 themselves.
    fn fuse_masked_count(
        &mut self,
        block: &'a SmirBlock,
        position: usize,
    ) -> Result<bool, LowerError> {
        let OpKind::And {
            dst: masked,
            src1: count,
            src2,
            ..
        } = &block.ops[position].kind
        else {
            return Ok(false);
        };
        let Some(next) = block.ops.get(position + 1).map(|op| &op.kind) else {
            return Ok(false);
        };
        let shift = match next {
            OpKind::Shl { .. } => Shift::Shl,
            OpKind::Shr { .. } => Shift::Shr,
            OpKind::Sar { .. } => Shift::Sar,
            _ => return Ok(false),
        };
        let (OpKind::Shl {
            dst,
            src,
            amount: SrcOperand::Reg(amount),
            width: OpWidth::W32,
            ..
        }
        | OpKind::Shr {
            dst,
            src,
            amount: SrcOperand::Reg(amount),
            width: OpWidth::W32,
            ..
        }
        | OpKind::Sar {
            dst,
            src,
            amount: SrcOperand::Reg(amount),
            width: OpWidth::W32,
            ..
        }) = next
        else {
            return Ok(false);
        };
        let is_count = amount == masked && src != masked && src2.as_imm() == Some(31);
        if !is_count || !no_flags(next) || !self.dies_at(*masked, position + 1) {
            return Ok(false);
        }
        let count = SrcOperand::Reg(*count);
        self.lower_shift(shift, *dst, *src, &count, OpWidth::W32)?;
        self.skip = Some(position + 1);
        Ok(true)
    }

    /// Combine an inversion with the logical operation next to it: `a | !b`,
    /// `a & !b` and `!(a ^ b)`.
    fn fuse_inverted(&mut self, block: &'a SmirBlock, position: usize) -> Result<bool, LowerError> {
        let Some(next) = block.ops.get(position + 1).map(|op| &op.kind) else {
            return Ok(false);
        };
        let (op, dst, a, b, width, between) = match (&block.ops[position].kind, next) {
            (
                OpKind::Xor {
                    dst: between,
                    src1,
                    src2: SrcOperand::Reg(src2),
                    width: first_width,
                    ..
                },
                OpKind::Not { dst, src, width },
            ) if src == between && width == first_width => {
                (Alu::XorNot, *dst, *src1, *src2, *width, *between)
            }
            (
                OpKind::Not {
                    dst: between,
                    src,
                    width: first_width,
                },
                OpKind::Or {
                    dst,
                    src1,
                    src2: SrcOperand::Reg(src2),
                    width,
                    ..
                }
                | OpKind::And {
                    dst,
                    src1,
                    src2: SrcOperand::Reg(src2),
                    width,
                    ..
                },
            ) if width == first_width && (src1 == between) != (src2 == between) => {
                let op = if matches!(next, OpKind::Or { .. }) {
                    Alu::OrNot
                } else {
                    Alu::AndNot
                };
                let other = if src1 == between { *src2 } else { *src1 };
                (op, *dst, other, *src, *width, *between)
            }
            _ => return Ok(false),
        };
        if !no_flags(&block.ops[position].kind)
            || !no_flags(next)
            || !self.dies_at(between, position + 1)
        {
            return Ok(false);
        }
        self.lower_binary(op, dst, a, &SrcOperand::Reg(b), width)?;
        self.skip = Some(position + 1);
        Ok(true)
    }

    /// Whether `reg` is a block-local value last used at `position`.
    pub(super) fn dies_at(&self, reg: VReg, position: usize) -> bool {
        virtual_id(reg).is_some_and(|id| {
            self.last_use.get(&id) == Some(&position) && !self.shared_slots.contains_key(&id)
        })
    }

    fn lower_shift(
        &mut self,
        op: Shift,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let bits = width.bits();
        let wide = Self::scalar_width(width)?;
        let mut a = self.value(src, M::T0)?;
        let amount = self.operand(amount, M::T1)?;
        if bits < 32 {
            // Narrow operands are extended so that amounts up to 31 shift in
            // zeros or copies of the sign.
            self.m.extend(M::T0, a, bits, op == Shift::Sar);
            a = M::T0;
        }
        let target = self.target(dst, M::T0);
        match amount {
            Operand::Immediate(value) => {
                let amount = value as u32 & if wide { 63 } else { 31 };
                self.m.shift_imm(op, wide, target, a, amount);
            }
            Operand::Register(amount) => self.m.shift(op, wide, target, a, amount),
        }
        self.trim(target, width);
        self.define(dst, target)
    }

    fn lower_rotate(
        &mut self,
        left: bool,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let wide = Self::scalar_width(width)?;
        let bits = width.bits();
        let mut a = self.value(src, M::T0)?;
        let amount = self.operand(amount, M::T1)?;
        if bits < 32 {
            // 32 bits filled with copies of the value rotate like the value.
            self.m.extend(M::T0, a, bits, false);
            a = M::T0;
            let mut filled = bits;
            while filled < 32 {
                self.m.shift_imm(Shift::Shl, false, M::T2, a, filled);
                self.m.alu(Alu::Or, false, a, a, M::T2);
                filled *= 2;
            }
        }
        match amount {
            Operand::Immediate(value) => {
                let value = value as u32 & (bits - 1);
                let right = if left { (bits - value) % bits } else { value };
                let target = self.target(dst, M::T0);
                self.m.shift_imm(Shift::Ror, wide, target, a, right);
                self.trim(target, width);
                self.define(dst, target)
            }
            Operand::Register(amount) => {
                let mut amount = amount;
                if left {
                    self.m.imm(M::T2, 0);
                    self.m.alu(Alu::Sub, false, M::T1, M::T2, amount);
                    amount = M::T1;
                }
                let target = self.target(dst, M::T0);
                self.m.shift(Shift::Ror, wide, target, a, amount);
                self.trim(target, width);
                self.define(dst, target)
            }
        }
    }

    fn is_unused(&self, reg: VReg) -> bool {
        virtual_id(reg).is_some_and(|id| {
            !self.last_use.contains_key(&id) && !self.shared_slots.contains_key(&id)
        })
    }

    fn lower_mul(
        &mut self,
        signed: bool,
        dst_lo: VReg,
        dst_hi: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let wide = Self::register_width(width)?;
        let a = self.value(src1, M::T0)?;
        let b = self.operand_register(src2, M::T1)?;
        let Some(dst_hi) = dst_hi else {
            let target = self.target(dst_lo, M::T0);
            self.m.mul(wide, target, a, b);
            return self.define(dst_lo, target);
        };
        if wide {
            if self.is_unused(dst_lo) {
                let target = self.target(dst_hi, M::T0);
                self.m.mul_high(signed, target, a, b);
                return self.define(dst_hi, target);
            }
            self.m.mul_high(signed, M::T2, a, b);
            self.m.mul(true, M::T0, a, b);
        } else {
            self.m.extend(M::T0, a, 32, signed);
            self.m.extend(M::T1, b, 32, signed);
            self.m.mul(true, M::T0, M::T0, M::T1);
            self.m.shift_imm(Shift::Shr, true, M::T2, M::T0, 32);
            self.m.mov_w(false, M::T0, M::T0);
        }
        self.define(dst_lo, M::T0)?;
        self.define(dst_hi, M::T2)
    }

    fn lower_div(
        &mut self,
        signed: bool,
        quot: VReg,
        rem: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let wide = Self::register_width(width)?;
        let a = self.value(src1, M::T0)?;
        let b = self.operand_register(src2, M::T2)?;
        let rem = rem.filter(|&rem| !self.is_unused(rem));
        let results = match rem {
            None => DivResults::Quotient,
            Some(_) if self.is_unused(quot) => DivResults::Remainder,
            Some(_) => DivResults::Both,
        };
        self.m.div(signed, wide, results, a, b);
        if results != DivResults::Remainder {
            self.define(quot, M::T0)?;
        }
        match rem {
            Some(rem) => self.define(rem, M::T1),
            None => Ok(()),
        }
    }

    fn lower_unary(
        &mut self,
        op: Unary,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let wide = Self::register_width(width)?;
        let value = self.value(src, M::T0)?;
        let target = self.target(dst, M::T0);
        self.m.unary(op, wide, target, value);
        self.define(dst, target)
    }

    fn lower_extend(
        &mut self,
        signed: bool,
        dst: VReg,
        src: VReg,
        from: OpWidth,
        to: OpWidth,
    ) -> Result<(), LowerError> {
        if from.bits() > 64 || to.bits() > 64 {
            return unsupported(format_args!("extension from {from:?} to {to:?}"));
        }
        let value = if from.bits() <= 32 {
            self.low_value(src, M::T0)?
        } else {
            self.value(src, M::T0)?
        };
        let target = self.target(dst, M::T0);
        let bits = from.bits().min(to.bits());
        self.m.extend(target, value, bits, signed);
        if signed && to.bits() < 64 {
            self.m.extend(target, target, to.bits(), false);
        }
        self.define(dst, target)
    }

    fn lower_cmp(
        &mut self,
        block: &'a SmirBlock,
        position: usize,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        self.fused = None;
        self.saved_comparison = None;
        let rest = &block.ops[position + 1..];
        let adjacent = rest
            .iter()
            .take_while(|op| condition_reader(&op.kind).is_some())
            .count();
        let detached = rest[adjacent..]
            .iter()
            .take_while(|op| !matches!(op.kind, OpKind::Cmp { .. }))
            .any(|op| condition_reader(&op.kind).is_some());

        // Edge fixups may change the flags, so they precede a comparison that
        // the terminator reads.
        let fuse_branch = !detached
            && adjacent == 1
            && rest.len() == 1
            && matches!(
                &block.terminator,
                Terminator::CondBranch { cond, .. }
                    if condition_reader(&rest[0].kind).is_some_and(|(dst, _)| dst == *cond)
                        && self.dies_at(*cond, block.ops.len())
            )
            && !self.successors_need_code(block);
        if fuse_branch {
            self.settle_rounding();
        }

        let mut wide = Self::scalar_width(width)?;
        let mut a = self.value(src1, M::T0)?;
        let mut b = self.operand(src2, M::T1)?;
        if width.bits() < 32 {
            let up = 32 - width.bits();
            self.m.shift_imm(Shift::Shl, false, M::T0, a, up);
            a = M::T0;
            b = match b {
                Operand::Immediate(value) => Operand::Immediate(i64::from((value as i32) << up)),
                Operand::Register(reg) => {
                    self.m.shift_imm(Shift::Shl, false, M::T1, reg, up);
                    Operand::Register(M::T1)
                }
            };
            wide = false;
        }
        if detached {
            let b = match b {
                Operand::Register(reg) => reg,
                Operand::Immediate(value) => {
                    self.m.imm(M::T1, value as u64);
                    M::T1
                }
            };
            self.m.store(a, M::FRAME, frame::COMPARISON, 8);
            self.m.store(b, M::FRAME, frame::COMPARISON + 8, 8);
            self.saved_comparison = Some(SavedComparison {
                wide,
                valid_until: position + adjacent,
            });
            self.m.cmp(wide, a, b);
            return Ok(());
        }
        match b {
            Operand::Register(b) => self.m.cmp(wide, a, b),
            Operand::Immediate(value) => self.m.cmp_imm(wide, a, value),
        }

        let Some((dst, cond)) = rest.first().and_then(|op| condition_reader(&op.kind)) else {
            return Ok(());
        };
        let Some(cc) = condition(cond)? else {
            return Ok(());
        };
        let fuse_select = adjacent == 1
            && matches!(
                rest.get(1).map(|op| &op.kind),
                Some(OpKind::Select { cond, src_true, src_false, .. })
                    if *cond == dst
                        && self.dies_at(dst, position + 2)
                        && [src_true, src_false].iter().all(|&&reg| {
                            reg != dst
                                && !matches!(
                                    guest_register(reg),
                                    Some(Guest::Float(_) | Guest::Int(FCSR))
                                )
                        })
            );
        if (fuse_branch || fuse_select)
            && let Some(id) = virtual_id(dst)
        {
            self.fused = Some((id, cc));
            self.skip = Some(position + 1);
        }
        Ok(())
    }

    fn lower_set(&mut self, position: usize, dst: VReg, cond: Condition) -> Result<(), LowerError> {
        let Some(cc) = condition(cond)? else {
            return self.define_constant(dst, 1);
        };
        if let Some(saved) = self.saved_comparison
            && position > saved.valid_until
        {
            self.m.load(M::T0, M::FRAME, frame::COMPARISON, 8, false);
            self.m
                .load(M::T1, M::FRAME, frame::COMPARISON + 8, 8, false);
            self.m.cmp(saved.wide, M::T0, M::T1);
        }
        let target = self.target(dst, M::T0);
        self.m.set(cc, target);
        self.define(dst, target)
    }

    /// Emit one barrier for the fences of a guest instruction at the first of
    /// them.
    fn lower_fence(&mut self, block: &SmirBlock, position: usize) {
        let guest_pc = block.ops[position].guest_pc;
        let kind = |op: &SmirOp| match op.kind {
            OpKind::Fence { kind } if op.guest_pc == guest_pc => Some(kind),
            _ => None,
        };
        let (before, rest) = block.ops.split_at(position);
        if before.last().and_then(kind).is_some() {
            return;
        }
        let kinds = || rest.iter().map_while(kind);
        let is_partial = |kind| {
            matches!(
                kind,
                FenceKind::LoadLoad | FenceKind::LoadStore | FenceKind::StoreStore
            )
        };
        if kinds().all(is_partial) {
            let stores = kinds().any(|kind| kind == FenceKind::StoreStore);
            let loads = kinds().any(|kind| kind != FenceKind::StoreStore);
            self.m.partial_fence(loads, stores);
        } else {
            self.m.fence();
        }
    }

    fn lower_select(
        &mut self,
        dst: VReg,
        cond: VReg,
        src_true: VReg,
        src_false: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let cc = match self.fused.take() {
            Some((id, cc)) if virtual_id(cond) == Some(id) => cc,
            _ => {
                // Materialize SIMD values before the comparison because doing
                // so may change the flags.
                let a = self.value(src_true, M::T0)?;
                let b = self.value(src_false, M::T1)?;
                let cond = self.value(cond, M::T2)?;
                self.m.cmp_imm(true, cond, 0);
                return self.finish_select(dst, Cc::Ne, a, b, width);
            }
        };
        let a = self.value(src_true, M::T0)?;
        let b = self.value(src_false, M::T1)?;
        self.finish_select(dst, cc, a, b, width)
    }

    fn finish_select(
        &mut self,
        dst: VReg,
        cc: Cc,
        a: Gpr,
        b: Gpr,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let wide = Self::scalar_width(width)?;
        let target = self.target(dst, M::T0);
        self.m.select(cc, target, a, b);
        if !wide {
            self.m.extend(target, target, width.bits(), false);
        }
        self.define(dst, target)
    }
}

/// Floating-point register written by the boxing form of `Or`.
pub(super) fn boxed_destination(dst: VReg, source: &SrcOperand, width: OpWidth) -> Option<usize> {
    let (SrcOperand::Imm(BOX_SINGLE) | SrcOperand::Imm64(BOX_SINGLE)) = source else {
        return None;
    };
    match guest_register(dst) {
        Some(Guest::Float(n)) if width == OpWidth::W64 => Some(n),
        _ => None,
    }
}
