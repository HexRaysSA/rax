//! Fail-closed x87 state-backed operation validation for the native gate.

use crate::lower::{x86_x87_helper_shape_valid, x86_x87_state_shape_valid};
use rax_smir::ir::ops::{OpKind, SmirOp};

pub(super) fn x86_x87_op_shape_valid(op: &SmirOp, allow_mem: bool) -> bool {
    !matches!(
        op.kind,
        OpKind::X86X87Control { .. } | OpKind::X86X87Data { .. }
    ) || x86_x87_state_shape_valid(op)
        || (allow_mem && x86_x87_helper_shape_valid(op))
}
