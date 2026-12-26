//! Structured state-backed AArch64 operation output.

use rax_smir::ir::ops::{ArmPauthOp, OpKind};
use serde_json::{Value, json};

pub(super) fn operation_json(operation: &OpKind) -> Value {
    match operation {
        OpKind::ArmInstructionBegin { raw, features } => json!({
            "opcode": "arm_instruction_begin", "raw": raw, "features": features,
        }),
        OpKind::ArmInstructionCommit { raw } => json!({
            "opcode": "arm_instruction_commit", "raw": raw,
        }),
        OpKind::ArmPauth(ArmPauthOp { raw, instruction }) => json!({
            "opcode": "arm_pauth", "raw": raw,
            "instruction": format!("{instruction:?}"),
        }),
        OpKind::ArmHost(operation) => json!({
            "opcode": "arm_host", "raw": operation.raw,
        }),
        OpKind::ArmHostAccess(access) => json!({
            "opcode": "arm_host_access", "host": access.host,
        }),
        OpKind::ArmRuntime(operation) => json!({
            "opcode": "arm_runtime", "operation": format!("{operation:?}"),
        }),
        _ => json!({ "opcode": "invalid_arm_pauth" }),
    }
}
