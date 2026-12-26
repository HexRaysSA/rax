//! Alignment checks of 128-bit memory operands.

use rax_model_x86_64::simd::alignment::needs_aligned_operand;

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{OpId, VecWidth};
use crate::lift::x86_64::{X86_64Lifter, X86Prefix};
use crate::lift::{LiftError, LiftResult};

impl X86_64Lifter {
    /// Put the check of its operand in front of the access of a legacy SSE
    /// instruction that needs one and does not have it yet. `opcode` holds the
    /// instruction from the byte behind 0F on.
    pub(crate) fn check_operand_alignment(
        &self,
        opcode: &[u8],
        prefix: &X86Prefix,
        pc: u64,
        mut result: LiftResult,
    ) -> Result<LiftResult, LiftError> {
        if !self.sse_alignment_checks {
            return Ok(result);
        }
        let (map, opcode) = match *opcode {
            [0x38, opcode, ..] => (2, opcode),
            [0x3A, opcode, ..] => (3, opcode),
            [opcode, ..] => (1, opcode),
            [] => return Ok(result),
        };
        if !needs_aligned_operand(map, opcode, prefix.operand_size_override, prefix.rep_prefix) {
            return Ok(result);
        }
        let access = result
            .ops
            .iter()
            .position(|op| op.kind.reads_memory() || op.kind.writes_memory());
        let is_checked = result
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::X86CheckAlignment { .. }));
        let Some(access) = access.filter(|_| !is_checked) else {
            return Ok(result);
        };
        let addr = match &result.ops[access].kind {
            OpKind::VLoad {
                addr,
                width: VecWidth::V128,
                ..
            }
            | OpKind::VStore {
                addr,
                width: VecWidth::V128,
                ..
            } => addr.clone(),
            _ => {
                return Err(LiftError::Unsupported {
                    addr: pc,
                    mnemonic: format!("aligned operand of the SSE opcode {map}:{opcode:02x}"),
                });
            }
        };
        let check = OpKind::X86CheckAlignment {
            addr,
            alignment: 16,
        };
        result.ops.insert(access, SmirOp::new(OpId(0), pc, check));
        for (index, op) in result.ops.iter_mut().enumerate() {
            op.id = OpId(index as u16);
        }
        Ok(result)
    }
}
