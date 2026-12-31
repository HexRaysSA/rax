//! Exact instruction fusions shared by the native gates and the lowerer.

mod long_multiply;
mod sequences;

use crate::hash::FastHashMap;
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{OpWidth, SrcOperand, VReg};
use crate::ir::{SmirFunction, Terminator};
use crate::lower::LowerError;
use crate::optimize::terminator_reg_uses;

use super::Aarch64Lowerer;
use super::advanced_simd::neon_fusion;
use super::operand_table::OperandTable;

pub struct ExactFusion {
    pub(super) instruction: u32,
    pub consumed: usize,
    pub(super) temporaries: Vec<VReg>,
}

impl ExactFusion {
    pub(super) fn two_ops(instruction: u32, temporary: VReg) -> Self {
        Self {
            instruction,
            consumed: 2,
            temporaries: vec![temporary],
        }
    }
}

/// A W-register shift already discards all but the low five count bits.
/// The identity trampoline can use it directly only for physical guest GPRs.
fn masked_word_shift(first: &OpKind, second: &OpKind) -> Option<ExactFusion> {
    let OpKind::And {
        dst: temporary @ VReg::Virtual(_),
        src1: amount,
        src2: SrcOperand::Imm(0x1f),
        width: OpWidth::W32,
        flags: FlagUpdate::None,
    } = *first
    else {
        return None;
    };
    let (opcode, dst, src, count) = match *second {
        OpKind::Shl {
            dst,
            src,
            amount: SrcOperand::Reg(count),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        } => (0b1000, dst, src, count),
        OpKind::Shr {
            dst,
            src,
            amount: SrcOperand::Reg(count),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        } => (0b1001, dst, src, count),
        OpKind::Sar {
            dst,
            src,
            amount: SrcOperand::Reg(count),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        } => (0b1010, dst, src, count),
        _ => return None,
    };
    if count != temporary
        || [dst, src, amount]
            .into_iter()
            .any(Aarch64Lowerer::is_reserved_gpr)
    {
        return None;
    }
    let rd = u32::from(Aarch64Lowerer::dst_gpr(dst).ok()?);
    let rn = u32::from(Aarch64Lowerer::gpr(src).ok()?);
    let rm = u32::from(Aarch64Lowerer::gpr(amount).ok()?);
    let instruction = 0x1ac0_0000 | (rm << 16) | (opcode << 10) | (rn << 5) | rd;
    Some(ExactFusion::two_ops(instruction, temporary))
}

/// Recognize an exact composition. The caller must prove all its temporaries
/// are private before admitting or lowering the containing function.
pub fn aarch64_fusion(ops: &[SmirOp]) -> Option<ExactFusion> {
    let [first, second, ..] = ops else {
        return None;
    };
    let fusion = masked_word_shift(&first.kind, &second.kind).or_else(|| neon_fusion(ops))?;
    if ops[..fusion.consumed]
        .iter()
        .any(|op| op.guest_pc != first.guest_pc || op.x86_hint.is_some())
    {
        return None;
    }
    Some(fusion)
}

/// Validate fusion temporaries against every block and terminator, including
/// excluded interpreter frontiers. Expected time is O(N); auxiliary space is O(V),
/// where N is the function size (blocks, operations, and operands) and V is the
/// number of distinct virtual registers.
pub fn aarch64_fusions_are_private(function: &SmirFunction) -> bool {
    let mut fused = Vec::new();
    for block in &function.blocks {
        append_fused_temporaries(&mut fused, &block.ops);
    }
    // Most functions have no fusion, and counting is the larger part.
    if fused.is_empty() {
        return true;
    }

    let mut references = ReferenceCounts::default();
    for block in &function.blocks {
        for phi in &block.phis {
            references.count(phi.dst);
            for &(_, source) in &phi.sources {
                references.count(source);
            }
        }
        references.count_operations(&block.ops, &block.terminator);
    }
    references.are_private(&fused)
}

/// [`aarch64_fusions_are_private`] for one guest instruction, whose temporaries
/// no other instruction names.
pub fn aarch64_instruction_fusions_are_private(ops: &[SmirOp], terminator: &Terminator) -> bool {
    let mut fused = Vec::new();
    append_fused_temporaries(&mut fused, ops);
    if fused.is_empty() {
        return true;
    }
    let mut references = ReferenceCounts::default();
    references.count_operations(ops, terminator);
    references.are_private(&fused)
}

fn append_fused_temporaries(fused: &mut Vec<VReg>, ops: &[SmirOp]) {
    for index in 0..ops.len() {
        if let Some(fusion) = aarch64_fusion(&ops[index..]) {
            fused.extend(fusion.temporaries);
        }
    }
}

/// How often operations name each temporary value.
#[derive(Default)]
struct ReferenceCounts(FastHashMap<VReg, usize>);

impl ReferenceCounts {
    fn count(&mut self, register: VReg) {
        if matches!(register, VReg::Virtual(_)) {
            *self.0.entry(register).or_default() += 1;
        }
    }

    fn count_operations(&mut self, ops: &[SmirOp], terminator: &Terminator) {
        for op in ops {
            for register in op.kind.dests().into_iter().chain(op.kind.source_vregs()) {
                self.count(register);
            }
        }
        for register in terminator_reg_uses(terminator) {
            self.count(register);
        }
    }

    /// Whether only the two operations of its fusion name each of `fused`.
    fn are_private(&self, fused: &[VReg]) -> bool {
        fused
            .iter()
            .all(|temporary| self.0.get(temporary) == Some(&2))
    }
}

impl Aarch64Lowerer {
    /// Count the operations and terminators that read each temporary value.
    pub(super) fn count_value_readers(&mut self, function: &SmirFunction, operands: &OperandTable) {
        self.value_readers.clear();
        for (block_index, block) in function.blocks.iter().enumerate() {
            for position in 0..block.ops.len() {
                let named = operands.get(block_index, position);
                for (index, operand) in named.iter().enumerate() {
                    if let (VReg::Virtual(id), false) = *operand
                        && !named[..index].contains(operand)
                    {
                        *self.value_readers.entry(id).or_default() += 1;
                    }
                }
            }
            for source in terminator_reg_uses(&block.terminator) {
                if let VReg::Virtual(id) = source {
                    *self.value_readers.entry(id).or_default() += 1;
                }
            }
        }
    }

    /// Whether nothing reads `register`, a temporary value.
    pub(super) fn is_unread(&self, register: VReg) -> bool {
        matches!(register, VReg::Virtual(id) if !self.value_readers.contains_key(&id))
    }

    /// Whether something outside `fused` reads a temporary value that one of its
    /// operations but the last writes. A fused sequence does not produce these.
    /// Copy propagation and common subexpression elimination let later
    /// instructions read the temporary values of an earlier one.
    pub(super) fn loses_a_value(&self, fused: &[SmirOp]) -> bool {
        let skipped = &fused[..fused.len().saturating_sub(1)];
        skipped.iter().enumerate().any(|(index, op)| {
            op.kind.dests().into_iter().any(|value| {
                let VReg::Virtual(id) = value else {
                    return false;
                };
                let readers = self.value_readers.get(&id).copied().unwrap_or(0);
                let fused_readers = fused[index + 1..]
                    .iter()
                    .filter(|reader| reader.kind.source_vregs().contains(&value))
                    .count();
                readers > fused_readers
            })
        })
    }

    pub(super) fn try_lower_exact_fusion(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        let Some(fusion) = aarch64_fusion(ops) else {
            return Ok(None);
        };
        // lower_function validated privacy across every block and frontier.
        self.emit(fusion.instruction);
        Ok(Some(fusion.consumed))
    }
}
