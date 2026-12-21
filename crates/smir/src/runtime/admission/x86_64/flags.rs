//! Backward flag liveness at x86-64 native execution boundaries.

pub fn x86_flag_live_in(
    func: &crate::ir::SmirFunction,
    excluded: &std::collections::HashMap<crate::ir::types::BlockId, u64>,
) -> std::collections::HashMap<crate::ir::types::BlockId, crate::ir::flags::FlagSet> {
    use crate::ir::flags::FlagSet;

    let mut live_in: std::collections::HashMap<_, _> = func
        .blocks
        .iter()
        .filter(|b| !excluded.contains_key(&b.id))
        .map(|b| (b.id, FlagSet::EMPTY))
        .collect();

    let mut changed = true;
    while changed {
        changed = false;
        for block in func
            .blocks
            .iter()
            .rev()
            .filter(|b| !excluded.contains_key(&b.id))
        {
            let mut live = x86_block_flag_live_out(block, excluded, &live_in);
            for op in block.ops.iter().rev() {
                live = x86_flags_before_op(&op.kind, live);
            }
            if live_in.get(&block.id).copied() != Some(live) {
                live_in.insert(block.id, live);
                changed = true;
            }
        }
    }

    live_in
}

pub fn x86_block_flag_live_out(
    block: &crate::ir::SmirBlock,
    excluded: &std::collections::HashMap<crate::ir::types::BlockId, u64>,
    live_in: &std::collections::HashMap<crate::ir::types::BlockId, crate::ir::flags::FlagSet>,
) -> crate::ir::flags::FlagSet {
    use crate::ir::flags::FlagSet;

    let successors = block.terminator.successors();
    if successors.is_empty() {
        return FlagSet::ALL_X86;
    }

    let mut live = FlagSet::EMPTY;
    for succ in successors {
        live = live.union(if excluded.contains_key(&succ) {
            FlagSet::ALL_X86
        } else {
            live_in.get(&succ).copied().unwrap_or(FlagSet::ALL_X86)
        });
    }
    live
}

pub fn x86_flags_before_op(
    op: &crate::ir::ops::OpKind,
    live_after: crate::ir::flags::FlagSet,
) -> crate::ir::flags::FlagSet {
    live_after
        .difference(x86_flag_defs(op))
        .union(x86_flag_uses(op))
}

pub fn x86_flag_uses(op: &crate::ir::ops::OpKind) -> crate::ir::flags::FlagSet {
    use crate::ir::flags::{FlagSet, FlagState};
    use crate::ir::ops::{OpKind, X86AdxKind};

    match op {
        OpKind::TestCondition { cond, .. }
        | OpKind::SetCC { cond, .. }
        | OpKind::CMove { cond, .. } => FlagState::required_flags(*cond),
        OpKind::Adc { .. } | OpKind::Sbb { .. } | OpKind::Rcl { .. } | OpKind::Rcr { .. } => {
            FlagSet::CF
        }
        OpKind::X86Adx { kind, .. } => match kind {
            X86AdxKind::Adcx => FlagSet::CF,
            X86AdxKind::Adox => FlagSet::OF,
        },
        OpKind::CmcCF => FlagSet::CF,
        _ => FlagSet::EMPTY,
    }
}

pub fn x86_flag_defs(op: &crate::ir::ops::OpKind) -> crate::ir::flags::FlagSet {
    use crate::ir::flags::FlagSet;
    use crate::ir::ops::{OpKind, X86WaitPkgOp};

    match op {
        OpKind::Add { flags, .. }
        | OpKind::Sub { flags, .. }
        | OpKind::Adc { flags, .. }
        | OpKind::Sbb { flags, .. }
        | OpKind::Neg { flags, .. }
        | OpKind::Inc { flags, .. }
        | OpKind::Dec { flags, .. }
        | OpKind::MulU { flags, .. }
        | OpKind::MulS { flags, .. }
        | OpKind::And { flags, .. }
        | OpKind::Or { flags, .. }
        | OpKind::Xor { flags, .. }
        | OpKind::AndNot { flags, .. }
        | OpKind::Shl { flags, .. }
        | OpKind::Shr { flags, .. }
        | OpKind::Sar { flags, .. }
        | OpKind::Shld { flags, .. }
        | OpKind::Shrd { flags, .. }
        | OpKind::X86NddDoubleShift { flags, .. }
        | OpKind::Rol { flags, .. }
        | OpKind::Ror { flags, .. }
        | OpKind::Rcl { flags, .. }
        | OpKind::Rcr { flags, .. }
        | OpKind::Bsf { flags, .. }
        | OpKind::Bsr { flags, .. }
        | OpKind::Bextr { flags, .. }
        | OpKind::Bzhi { flags, .. }
        | OpKind::X86Bls { flags, .. }
        | OpKind::X86Tbm { flags, .. }
        | OpKind::X86Adx { flags, .. }
        | OpKind::X86Count { flags, .. } => flags.as_set(),
        OpKind::Cmp { .. }
        | OpKind::Test { .. }
        | OpKind::AtomicCmpXadd { .. }
        | OpKind::X86XTest => FlagSet::ALL_X86,
        OpKind::X86Random { .. } => FlagSet::ALL_X86,
        OpKind::X86WaitPkg(X86WaitPkgOp::Umwait { .. } | X86WaitPkgOp::Tpause { .. }) => {
            FlagSet::ALL_X86
        }
        OpKind::Bt { .. }
        | OpKind::Bts { .. }
        | OpKind::Btr { .. }
        | OpKind::Btc { .. }
        | OpKind::SetCF { .. }
        | OpKind::CmcCF => FlagSet::CF,
        _ => FlagSet::EMPTY,
    }
}
