//! JSON representation of SMIR call targets and of the next instruction.

use serde_json::{Value, json};

use super::{OracleJson, hex_u64};
use rax_smir::ir::CallTarget;

pub(super) fn fallthrough_json(next_pc: u64) -> Value {
    json!({"kind": "fallthrough", "next_pc": hex_u64(next_pc)})
}

pub(super) fn call_target_json(target: &CallTarget) -> Value {
    match target {
        CallTarget::Direct(id) => json!({"kind": "direct_function", "id": id.0}),
        CallTarget::GuestAddr(addr) => json!({"kind": "direct", "addr": hex_u64(*addr)}),
        CallTarget::GuestAddrInterworking { addr, thumb } => json!({
            "kind": "direct_interworking",
            "addr": hex_u64(*addr),
            "thumb": thumb,
        }),
        CallTarget::Indirect(reg) => json!({
            "kind": "indirect",
            "reg": format!("{reg:?}"),
            "reg_value": reg.oracle_json(),
        }),
        CallTarget::IndirectInterworking(reg) => json!({
            "kind": "indirect_interworking",
            "reg": format!("{reg:?}"),
            "reg_value": reg.oracle_json(),
        }),
        CallTarget::IndirectMem(addr) => json!({
            "kind": "indirect_mem",
            "addr": format!("{addr:?}"),
            "address": addr.oracle_json(),
        }),
        CallTarget::X86IndirectMemAddr32(addr) => json!({
            "kind": "indirect_mem",
            "address_size_bits": 32,
            "addr": format!("{addr:?}"),
            "address": addr.oracle_json(),
        }),
        CallTarget::Runtime(func) => json!({"kind": "runtime", "func": format!("{func:?}")}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::types::{Address, ArchReg, VReg, X86Reg};

    #[test]
    fn addr32_memory_target_retains_c_api_compatible_kind_and_width_marker() {
        let value = call_target_json(&CallTarget::X86IndirectMemAddr32(Address::Direct(
            VReg::Arch(ArchReg::X86(X86Reg::Rax)),
        )));

        assert_eq!(value["kind"], "indirect_mem");
        assert_eq!(value["address_size_bits"], 32);
        assert!(value.get("address").is_some());
    }
}

use rax_smir::lift::ControlFlow;

pub(super) fn control_flow_json(cf: &ControlFlow) -> Value {
    match cf {
        ControlFlow::Fallthrough | ControlFlow::NextInsn => json!({"kind": "fallthrough"}),
        ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
            json!({"kind": "branch", "target": hex_u64(*target)})
        }
        ControlFlow::CondBranch {
            cond,
            target,
            fallthrough,
        } => json!({
            "kind": "cond_branch",
            "condition": format!("{cond:?}"),
            "target": hex_u64(*target),
            "fallthrough": hex_u64(*fallthrough),
        }),
        ControlFlow::CondBranchReg {
            cond,
            taken,
            not_taken,
        } => json!({
            "kind": "cond_branch_reg",
            "condition_reg": format!("{cond:?}"),
            "condition_value": cond.oracle_json(),
            "target": hex_u64(*taken),
            "fallthrough": hex_u64(*not_taken),
        }),
        ControlFlow::IndirectBranch { target } => {
            json!({
                "kind": "indirect_branch",
                "target": format!("{target:?}"),
                "target_value": target.oracle_json(),
            })
        }
        ControlFlow::IndirectBranchMem { addr } => {
            json!({
                "kind": "indirect_branch_mem",
                "addr": format!("{addr:?}"),
                "address": addr.oracle_json(),
            })
        }
        ControlFlow::Call { target } => json!({"kind": "call", "target": call_target_json(target)}),
        ControlFlow::Return | ControlFlow::ReturnTo(_) => json!({"kind": "return"}),
        ControlFlow::Trap { kind } => json!({"kind": "trap", "trap": format!("{kind:?}")}),
        ControlFlow::CondTrap {
            cond,
            kind,
            fallthrough,
        } => json!({
            "kind": "cond_trap",
            "cond": format!("{cond:?}"),
            "cond_value": cond.oracle_json(),
            "trap": format!("{kind:?}"),
            "fallthrough": hex_u64(*fallthrough),
        }),
        ControlFlow::Syscall => json!({"kind": "syscall"}),
    }
}
