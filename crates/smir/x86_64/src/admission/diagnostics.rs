/// Classify the first reason an executed block of `func` fails the clobber gate:
/// the offending op's variant name, or `rsp/rbp` / `virtual-dst`.
pub fn classify_rejection(
    func: &rax_smir::ir::SmirFunction,
    exits: &std::collections::HashMap<rax_smir::ir::types::BlockId, u64>,
    allow_mem: bool,
) -> String {
    use super::{
        is_x86_native_vector_op, x86_jit_mmx_mem_shape_valid, x86_jit_pop_candidate,
        x86_jit_pop_sequence_len, x86_jit_pop2_candidate, x86_jit_pop2_sequence_len,
        x86_jit_push_candidate, x86_jit_push_sequence_len, x86_jit_push2_candidate,
        x86_jit_push2_sequence_len, x86_jit_scalar_alu_immediate_valid,
        x86_jit_vector_mem_shape_valid, x86_state_backed_stack_alu_valid,
        x86_state_backed_stack_mov_valid,
    };
    use rax_smir::ir::types::{ArchReg, VReg, X86Reg};
    let is_sp_bp = |v: &VReg| {
        matches!(
            v,
            VReg::Arch(ArchReg::X86(X86Reg::Rsp)) | VReg::Arch(ArchReg::X86(X86Reg::Rbp))
        )
    };
    let variant = |k: &rax_smir::ir::ops::OpKind| -> String {
        let s = format!("{k:?}");
        s.split([' ', '{', '(']).next().unwrap_or("?").to_string()
    };
    use rax_smir::ir::Terminator;
    use rax_smir::ir::ops::OpKind;
    for b in &func.blocks {
        if exits.contains_key(&b.id) {
            continue;
        }
        let n = b.ops.len();
        let mut virtual_definitions = std::collections::HashMap::new();
        let mut virtual_uses = std::collections::HashMap::new();
        for op in &b.ops {
            for reg in op.kind.dests() {
                if matches!(reg, VReg::Virtual(_)) {
                    *virtual_definitions.entry(reg).or_insert(0usize) += 1;
                }
            }
            for reg in op.kind.source_vregs() {
                if matches!(reg, VReg::Virtual(_)) {
                    *virtual_uses.entry(reg).or_insert(0usize) += 1;
                }
            }
        }
        let mut i = 0;
        while i < n {
            if let Some(consumed) =
                x86_jit_pop2_sequence_len(b, i, allow_mem, &virtual_definitions, &virtual_uses)
            {
                i += consumed;
                continue;
            }
            if x86_jit_pop2_candidate(b, i) {
                return "pop2-shape".to_string();
            }
            if let Some(consumed) =
                x86_jit_push2_sequence_len(b, i, allow_mem, &virtual_definitions, &virtual_uses)
            {
                i += consumed;
                continue;
            }
            if x86_jit_push2_candidate(b, i) {
                return "push2-shape".to_string();
            }
            if let Some(consumed) =
                x86_jit_pop_sequence_len(b, i, allow_mem, &virtual_definitions, &virtual_uses)
            {
                i += consumed;
                continue;
            }
            if x86_jit_pop_candidate(b, i) {
                return "pop-shape".to_string();
            }
            if let Some(consumed) =
                x86_jit_push_sequence_len(b, i, allow_mem, &virtual_definitions, &virtual_uses)
            {
                i += consumed;
                continue;
            }
            if x86_jit_push_candidate(b, i) {
                return "push-shape".to_string();
            }
            let op = &b.ops[i];
            // Mirror block_is_clobber_safe: a trailing TestCondition feeding the
            // block's CondBranch is folded to a direct Jcc (exempt), not a bail.
            if i + 1 == n {
                if let (Terminator::CondBranch { cond, .. }, OpKind::TestCondition { dst, .. }) =
                    (&b.terminator, &op.kind)
                {
                    if dst == cond {
                        i += 1;
                        continue;
                    }
                }
            }
            let mem_ok = allow_mem
                && (matches!(op.kind, OpKind::Load { .. } | OpKind::Store { .. })
                    || x86_jit_vector_mem_shape_valid(&op.kind)
                    || x86_jit_mmx_mem_shape_valid(op));
            let vector_ok = is_x86_native_vector_op(&op.kind);
            let stack_mov_ok = x86_state_backed_stack_mov_valid(&op.kind);
            let stack_alu_ok = x86_state_backed_stack_alu_valid(&op.kind);
            let stack_state_ok = stack_mov_ok || stack_alu_ok;
            if !op.is_jit_safe() && !mem_ok && !vector_ok {
                return variant(&op.kind);
            }
            if !x86_jit_scalar_alu_immediate_valid(&op.kind) {
                return format!("unencodable-immediate:{}", variant(&op.kind));
            }
            if op
                .kind
                .dests()
                .iter()
                .any(|d| matches!(d, VReg::Virtual(_)))
            {
                return format!("virtual-dst:{}", variant(&op.kind));
            }
            if (!stack_state_ok && op.kind.dests().iter().any(is_sp_bp))
                || (!mem_ok
                    && !stack_state_ok
                    && op.kind.source_vregs().iter().any(|v| is_sp_bp(v)))
            {
                return format!("rsp/rbp:{}", variant(&op.kind));
            }
            i += 1;
        }
    }
    "?".to_string()
}
