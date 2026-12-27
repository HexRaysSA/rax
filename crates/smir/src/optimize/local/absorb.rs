//! Definitions that their only reader can absorb.
//!
//! RISC-V instructions have no shifted operand and build a constant of more
//! than 12 bits in two steps. [`absorb_definitions`] turns `x = y << 3` and
//! `x = z + x` into `x = z + (y << 3)`, which is one instruction on an AArch64
//! host, and `x = 0x12345000` and `x = x + 0x678` into one constant.
//!
//! A definition goes away with the pair, so its register must have no other
//! reader and must be overwritten before the interpreter can observe it.
//!
//! The pass runs after the last round of the pipeline. The rules for rotates,
//! byte swaps, extensions and sums then have already seen the separate
//! operations, and no copy of a large constant has replaced a register.

use crate::ir::SmirBlock;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{OpWidth, ShiftOp, SrcOperand, VReg};
use crate::optimize::liveness::{op_exit_observes_state, op_fully_defines};
use crate::optimize::registry::BlockContext;

use super::build::{Binary, Shift, as_binary, as_shift, binary, constant};
use super::facts::{Facts, is_barrier};
use super::guest::{Guest, has_plain_operands, is_bitmask_immediate};
use super::operands::{reads_register, writes_register};
use super::transfer::{known_result, scalar_result};
use super::updates_flags;

/// Operations after a definition that the search for its reader looks at.
const MAX_DISTANCE: usize = 16;

/// An operation whose result another operation can compute itself.
#[derive(Clone, Copy)]
enum Definition {
    Shifted {
        source: VReg,
        shift: ShiftOp,
        amount: u8,
        width: OpWidth,
    },
    Constant(u64),
}

impl Definition {
    /// The register that `op` defines, and how.
    fn of(op: &SmirOp, guest: Guest) -> Option<(VReg, Self)> {
        let (register, width) = scalar_result(&op.kind)?;
        if !guest.tracks(register)
            || !matches!(width, OpWidth::W32 | OpWidth::W64)
            || !has_plain_operands(op)
            || updates_flags(&op.kind)
        {
            return None;
        }
        if let OpKind::Mov { src, .. } = &op.kind {
            let value = src.as_imm()? as u64 & width.mask();
            return Some((register, Self::Constant(value)));
        }
        let (operation, source, amount, width) = as_shift(&op.kind)?;
        let amount = guest.shift_count(amount.as_imm()? as u64, width)?;
        let shift = match operation {
            Shift::Left => ShiftOp::Lsl,
            Shift::Right => ShiftOp::Lsr,
            Shift::SignedRight => ShiftOp::Asr,
        };
        let definition = Self::Shifted {
            source,
            shift,
            amount: amount as u8,
            width,
        };
        (guest.tracks(source) && (1..width.bits()).contains(&amount))
            .then_some((register, definition))
    }

    /// The register that the definition reads.
    fn source(self) -> Option<VReg> {
        match self {
            Self::Shifted { source, .. } => Some(source),
            Self::Constant(_) => None,
        }
    }

    /// The form of `reader` that does without `register`, which the definition
    /// wrote.
    fn absorbed_by(self, reader: &SmirOp, register: VReg, guest: Guest) -> Option<OpKind> {
        if !has_plain_operands(reader) || updates_flags(&reader.kind) {
            return None;
        }
        match self {
            Self::Shifted {
                source,
                shift,
                amount,
                width,
            } => {
                let operand = SrcOperand::Shifted {
                    reg: source,
                    shift,
                    amount,
                };
                shifted_operand(&reader.kind, register, operand, width)
            }
            Self::Constant(value) => folded_constant(reader, register, value, guest),
        }
    }
}

/// `kind` with `operand` in place of `register`, the result of a shift of
/// `shift_width`.
fn shifted_operand(
    kind: &OpKind,
    register: VReg,
    operand: SrcOperand,
    shift_width: OpWidth,
) -> Option<OpKind> {
    let SrcOperand::Shifted { shift, amount, .. } = operand else {
        return None;
    };
    let (operation, src1, src2, width) = as_binary(kind)?;
    let (dst, _) = scalar_result(kind)?;
    // The operand is shifted at the width of the operation. The low half of a
    // wide left shift is a narrow one.
    let same_value = width == shift_width
        || (width == OpWidth::W32 && shift == ShiftOp::Lsl && u32::from(amount) < width.bits());
    if !same_value {
        return None;
    }
    let commutes = matches!(
        operation,
        Binary::Add | Binary::And | Binary::Or | Binary::Xor
    );
    let other = match src2 {
        SrcOperand::Reg(src2) if *src2 == register && src1 != register => src1,
        SrcOperand::Reg(src2) if src1 == register && *src2 != register && commutes => *src2,
        _ => return None,
    };
    Some(binary(operation, dst, other, operand, width))
}

/// The constant that `reader` computes from `value` in `register`, when it
/// takes no more instructions than the two steps.
fn folded_constant(reader: &SmirOp, register: VReg, value: u64, guest: Guest) -> Option<OpKind> {
    let (dst, width) = scalar_result(&reader.kind)?;
    let mut facts = Facts::default();
    let definition = constant(register, value, OpWidth::W64);
    facts.record(
        &SmirOp::new(reader.id, reader.guest_pc, definition),
        guest,
        false,
    );
    let result = known_result(&reader.kind, &facts, guest)?.value(width.mask())?;
    (move_count(result) <= move_count(value) + 1).then(|| constant(dst, result, width))
}

/// Move instructions that an AArch64 host needs for `value`.
fn move_count(value: u64) -> usize {
    if is_bitmask_immediate(value, OpWidth::W64) {
        return 1;
    }
    let halfwords_other_than = |filler: u16| {
        (0..4)
            .filter(|index| (value >> (index * 16)) as u16 != filler)
            .count()
    };
    halfwords_other_than(0)
        .min(halfwords_other_than(u16::MAX))
        .max(1)
}

/// The only reader of the definition at `index`, and its form without the
/// definition.
fn reader(
    block: &SmirBlock,
    index: usize,
    context: &BlockContext<'_>,
    guest: Guest,
) -> Option<(usize, OpKind)> {
    let (register, definition) = Definition::of(&block.ops[index], guest)?;
    let is_virtual = matches!(register, VReg::Virtual(_));
    let mut reader = None;
    for (position, op) in block.ops.iter().enumerate().skip(index + 1) {
        if position > index + MAX_DISTANCE {
            return None;
        }
        if reads_register(&op.kind, register) {
            if reader.is_some() {
                return None;
            }
            let kind = definition.absorbed_by(op, register, guest)?;
            reader = Some((position, kind));
        }
        let is_observed = !is_virtual && op_exit_observes_state(&op.kind, context.attrs);
        if is_observed || is_barrier(&op.kind) {
            return None;
        }
        if writes_register(&op.kind, register) {
            return reader.filter(|_| op_fully_defines(&op.kind));
        }
        if reader.is_none()
            && definition
                .source()
                .is_some_and(|source| writes_register(&op.kind, source))
        {
            return None;
        }
    }
    reader.filter(|_| !context.register_observed_after(register))
}

/// Merge shifts and constants into the operation that reads them. Returns the
/// number of merged definitions.
pub(in crate::optimize) fn absorb_definitions(
    block: &mut SmirBlock,
    context: &BlockContext<'_>,
    _: &mut Facts,
) -> usize {
    if context.guest != Guest::RiscV {
        return 0;
    }
    let mut absorbed = 0;
    for index in 0..block.ops.len() {
        let Some((position, kind)) = reader(block, index, context, Guest::RiscV) else {
            continue;
        };
        block.ops[position].kind = kind;
        block.ops[index].kind = OpKind::Nop;
        absorbed += 1;
    }
    if absorbed != 0 {
        block.ops.retain(|op| !matches!(op.kind, OpKind::Nop));
    }
    absorbed
}
