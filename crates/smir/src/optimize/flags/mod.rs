//! Status-flag simplification within a block.
//!
//! [`remove_compares`] serves the guests with status flags, x86 and Arm. It
//! removes a comparison with zero when the operation that computed the compared
//! value sets the same flags. Which flags must stay equal follows from the live
//! flags after the comparison; every exit of a region observes all of them.
//!
//! [`forward_conditions`] serves RISC-V and eBPF, whose lifters use the flags
//! only between a comparison and the operations behind it.
//!
//! The lowerers accept an operation with exact flag sets only. The passes
//! therefore never narrow a [`FlagUpdate`] to the flags in use.

mod condition;

pub(super) use condition::forward_conditions;

use crate::ir::flags::{FlagSet, FlagUpdate};
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{ArchReg, ArmReg, OpId, OpWidth, SrcOperand, VReg};
use crate::ir::{FunctionAttrs, SmirBlock};

use super::analysis::effects::flags_read;
use super::liveness::op_exit_observes_state;
use super::local::facts::Facts;
use super::local::guest::{Guest, has_plain_operands};
use super::local::transfer::scalar_result;
use super::registry::BlockContext;

/// Flags that an addition or subtraction and a comparison of its result with
/// zero set to the same value.
const RESULT_FLAGS: FlagSet = FlagSet(FlagSet::ZF.0 | FlagSet::SF.0 | FlagSet::PF.0);

/// How an operation tests a register against zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ZeroTest {
    /// Subtraction of zero.
    Subtract,
    /// Logical AND of the register with itself.
    Logic,
}

/// The register, width and form of a comparison with zero.
fn zero_test(kind: &OpKind) -> Option<(VReg, OpWidth, ZeroTest)> {
    let (register, width, test) = match kind {
        OpKind::Cmp { src1, src2, width } if src2.as_imm() == Some(0) => {
            (*src1, *width, ZeroTest::Subtract)
        }
        OpKind::Test {
            src1,
            src2: SrcOperand::Reg(src2),
            width,
        } if src1 == src2 => (*src1, *width, ZeroTest::Logic),
        _ => return None,
    };
    (!matches!(register, VReg::Imm(_))).then_some((register, width, test))
}

/// Flags that `kind`, when it updates all flags, and the zero test of its
/// result set to the same value.
fn flags_of_result(kind: &OpKind, guest: Guest, test: ZeroTest) -> FlagSet {
    match kind {
        OpKind::And { .. } | OpKind::Or { .. } | OpKind::Xor { .. } => {
            if guest == Guest::Arm && test == ZeroTest::Subtract {
                // A64 logical operations clear C, and a subtraction of zero
                // sets it.
                FlagSet::ALL_X86.difference(FlagSet::CF)
            } else {
                // The SDM leaves AF undefined after AND, OR and XOR. SMIR
                // defines it as zero, the value that CMP gives it.
                FlagSet::ALL_X86
            }
        }
        OpKind::Add { .. }
        | OpKind::Sub { .. }
        | OpKind::Neg { .. }
        | OpKind::Inc { .. }
        | OpKind::Dec { .. } => RESULT_FLAGS,
        _ => FlagSet::EMPTY,
    }
}

/// The flag update of an operation that [`flags_of_result`] describes.
fn update_of(kind: &OpKind) -> Option<FlagUpdate> {
    match kind {
        OpKind::Add { flags, .. }
        | OpKind::Sub { flags, .. }
        | OpKind::Neg { flags, .. }
        | OpKind::Inc { flags, .. }
        | OpKind::Dec { flags, .. }
        | OpKind::And { flags, .. }
        | OpKind::Or { flags, .. }
        | OpKind::Xor { flags, .. } => Some(*flags),
        _ => None,
    }
}

/// Whether the lowerers that accept `kind` without a flag update also accept it
/// with a full one.
fn may_set_flags(kind: &OpKind, guest: Guest) -> bool {
    let is_numbered = |register: &VReg| {
        matches!(
            register,
            VReg::Arch(ArchReg::Arm(ArmReg::X(0..=30))) | VReg::Imm(_)
        )
    };
    match guest {
        Guest::X86 => guest.accepts_result(kind),
        // AArch32 logical operations preserve C and V.
        Guest::Arm => {
            matches!(kind, OpKind::Add { .. } | OpKind::Sub { .. })
                && kind.dests().iter().all(is_numbered)
                && kind.source_vregs().iter().all(is_numbered)
        }
        _ => false,
    }
}

/// Live flags after each operation of `block`.
fn live_flags(block: &SmirBlock, attrs: &FunctionAttrs, flags_out: FlagSet) -> Vec<FlagSet> {
    let mut live = flags_out;
    let mut result = vec![FlagSet::EMPTY; block.ops.len()];
    for (index, op) in block.ops.iter().enumerate().rev() {
        result[index] = live;
        live = live
            .difference(op.kind.flags_must_write())
            .union(flags_read(&op.kind, &op.kind.source_vregs()));
        if op_exit_observes_state(&op.kind, attrs) {
            live = FlagSet::ALL_X86;
        }
    }
    result
}

/// Remove comparisons with zero whose flags the operation that computed the
/// compared value sets or can set. Returns their number.
pub(super) fn remove_compares(block: &mut SmirBlock, context: &BlockContext<'_>) -> usize {
    let guest = Guest::of_block(block);
    let has_zero_test = block.ops.iter().any(|op| zero_test(&op.kind).is_some());
    if !matches!(guest, Guest::X86 | Guest::Arm) || !has_zero_test {
        return 0;
    }
    let live = live_flags(block, context.attrs, context.flags_out);
    let mut facts = Facts::default();
    let mut access = FlagAccess::default();
    let mut changes = 0;
    for index in 0..block.ops.len() {
        if let Some(producer) = producer_of_test(block, index, &facts, guest, live[index]) {
            let update = update_of(&block.ops[producer].kind);
            let is_set = update == Some(FlagUpdate::All) && access.last_write == Some(producer);
            // Without an update, nothing between the producer and the
            // comparison may use the flags from before the producer.
            let can_be_set = update == Some(FlagUpdate::None)
                && access.last.is_none_or(|access| access < producer)
                && may_set_flags(&block.ops[producer].kind, guest);
            if can_be_set && let Some(flags) = block.ops[producer].kind.flags_written_mut() {
                *flags = FlagUpdate::All;
                access.last = Some(producer);
                access.last_write = Some(producer);
            }
            if is_set || can_be_set {
                replace(&mut block.ops, index, OpKind::Nop);
                changes += 1;
            }
        }
        let op = &block.ops[index];
        let exits = op_exit_observes_state(&op.kind, context.attrs);
        access.record(index, &op.kind, exits);
        facts.record(op, guest, exits);
    }
    changes
}

/// Positions at which the operations so far used the status flags.
#[derive(Default)]
struct FlagAccess {
    /// Last read or write, or exit at which the interpreter observes the flags.
    last: Option<usize>,
    last_write: Option<usize>,
}

impl FlagAccess {
    fn record(&mut self, index: usize, kind: &OpKind, exits: bool) {
        let writes = !kind.flags_written().is_empty();
        if writes {
            self.last_write = Some(index);
        }
        if exits || writes || !flags_read(kind, &kind.source_vregs()).is_empty() {
            self.last = Some(index);
        }
    }
}

/// The operation whose result the operation at `index` compares with zero, when
/// both give the `live` flags the same value.
fn producer_of_test(
    block: &SmirBlock,
    index: usize,
    facts: &Facts,
    guest: Guest,
    live: FlagSet,
) -> Option<usize> {
    let op = &block.ops[index];
    let (register, width, test) = zero_test(&op.kind)?;
    let position = facts.definition_index(register)?;
    let producer = &block.ops[position];
    let is_result = has_plain_operands(op)
        && has_plain_operands(producer)
        && scalar_result(&producer.kind) == Some((register, width));
    let agrees = live
        .difference(flags_of_result(&producer.kind, guest, test))
        .is_empty();
    (is_result && agrees && !live.is_empty()).then_some(position)
}

/// An identifier that no operation of `block` uses.
fn next_id(block: &SmirBlock) -> OpId {
    let highest = block.ops.iter().map(|op| op.id.0).max().unwrap_or(0);
    OpId(highest.wrapping_add(1))
}

/// Replace the operation at `index` by `kind`.
fn replace(ops: &mut [SmirOp], index: usize, kind: OpKind) {
    ops[index].kind = kind;
    ops[index].x86_hint = None;
}
