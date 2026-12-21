//! Exact instruction fusions shared by the native gates and the lowerer.

mod sequences;

use std::collections::HashMap;

use crate::smir::ir::SmirFunction;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::{OpKind, SmirOp};
use crate::smir::ir::types::{OpWidth, SrcOperand, VReg};
use crate::smir::lower::LowerError;
use crate::smir::optimize::terminator_reg_uses;

use super::Aarch64Lowerer;
use super::advanced_simd::neon_fusion;

pub(crate) struct ExactFusion {
    pub(super) instruction: u32,
    pub(crate) consumed: usize,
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
            .any(Aarch64Lowerer::is_state_backed_gpr)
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
pub(crate) fn aarch64_fusion(ops: &[SmirOp]) -> Option<ExactFusion> {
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
pub(crate) fn aarch64_fusions_are_private(function: &SmirFunction) -> bool {
    let mut reference_counts = HashMap::<VReg, usize>::new();
    for block in &function.blocks {
        for phi in &block.phis {
            let registers =
                std::iter::once(phi.dst).chain(phi.sources.iter().map(|(_, source)| *source));
            for reg in registers {
                if matches!(reg, VReg::Virtual(_)) {
                    *reference_counts.entry(reg).or_default() += 1;
                }
            }
        }
        for op in &block.ops {
            let registers = op.kind.dests().into_iter().chain(op.kind.source_vregs());
            for reg in registers {
                if matches!(reg, VReg::Virtual(_)) {
                    *reference_counts.entry(reg).or_default() += 1;
                }
            }
        }
        for reg in terminator_reg_uses(&block.terminator) {
            if matches!(reg, VReg::Virtual(_)) {
                *reference_counts.entry(reg).or_default() += 1;
            }
        }
    }

    for block in &function.blocks {
        for index in 0..block.ops.len() {
            if let Some(fusion) = aarch64_fusion(&block.ops[index..]) {
                if fusion
                    .temporaries
                    .iter()
                    .any(|temporary| reference_counts.get(temporary) != Some(&2))
                {
                    return false;
                }
            }
        }
    }
    true
}

impl Aarch64Lowerer {
    pub(crate) fn try_lower_exact_fusion(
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
