//! Validate stack transfers and paired APX push and pop sequences.

/// Validate the exact five-op APX PUSH2 shape emitted by the x86 lifter. Both
/// source snapshots are single-definition/single-use virtuals; native lowering
/// replaces the complete sequence with one paired helper call.
pub(crate) fn x86_jit_push2_sequence_len(
    block: &crate::smir::ir::SmirBlock,
    index: usize,
    allow_mem: bool,
    virtual_definitions: &std::collections::HashMap<crate::smir::ir::types::VReg, usize>,
    virtual_uses: &std::collections::HashMap<crate::smir::ir::types::VReg, usize>,
) -> Option<usize> {
    use crate::smir::ir::flags::FlagUpdate;
    use crate::smir::ir::ops::OpKind;
    use crate::smir::ir::types::{Address, ArchReg, MemWidth, OpWidth, SrcOperand, VReg, X86Reg};

    if !allow_mem {
        return None;
    }
    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let first = block.ops.get(index)?;
    let (tmp_low, src_low) = match first.kind {
        OpKind::Mov {
            dst: temporary @ VReg::Virtual(_),
            src: SrcOperand::Reg(source @ VReg::Arch(ArchReg::X86(reg))),
            width: OpWidth::W64,
        } if reg.gpr_index().is_some() && source != rsp => (temporary, source),
        _ => return None,
    };
    let second = block.ops.get(index + 1)?;
    let (tmp_high, src_high) = match second.kind {
        OpKind::Mov {
            dst: temporary @ VReg::Virtual(_),
            src: SrcOperand::Reg(source @ VReg::Arch(ArchReg::X86(reg))),
            width: OpWidth::W64,
        } if reg.gpr_index().is_some() && source != rsp => (temporary, source),
        _ => return None,
    };
    let sub = block.ops.get(index + 2)?;
    let store_low = block.ops.get(index + 3)?;
    let store_high = block.ops.get(index + 4)?;
    if [second, sub, store_low, store_high]
        .iter()
        .any(|op| op.guest_pc != first.guest_pc)
        || !matches!(
            sub.kind,
            OpKind::Sub {
                dst,
                src1,
                src2: SrcOperand::Imm(16),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            } if dst == rsp && src1 == rsp
        )
        || !matches!(
            store_low.kind,
            OpKind::Store {
                src,
                addr: Address::Direct(base),
                width: MemWidth::B8,
            } if src == tmp_low && base == rsp
        )
        || !matches!(
            &store_high.kind,
            OpKind::Store {
                src,
                addr,
                width: MemWidth::B8,
            } if *src == tmp_high && *addr == Address::base_off(rsp, 8)
        )
        || virtual_definitions.get(&tmp_low) != Some(&1)
        || virtual_uses.get(&tmp_low) != Some(&1)
        || virtual_definitions.get(&tmp_high) != Some(&1)
        || virtual_uses.get(&tmp_high) != Some(&1)
    {
        return None;
    }

    let _ = (src_low, src_high);
    Some(5)
}
/// Identify a PUSH2-like same-instruction sequence that failed exact
/// validation. This prevents its virtual snapshots and two stores from being
/// admitted independently.
pub(crate) fn x86_jit_push2_candidate(block: &crate::smir::ir::SmirBlock, index: usize) -> bool {
    use crate::smir::ir::flags::FlagUpdate;
    use crate::smir::ir::ops::OpKind;
    use crate::smir::ir::types::{ArchReg, OpWidth, SrcOperand, VReg, X86Reg};

    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let Some(first) = block.ops.get(index) else {
        return false;
    };
    matches!(
        first.kind,
        OpKind::Mov {
            dst: VReg::Virtual(_),
            width: OpWidth::W64,
            ..
        }
    ) && matches!(
        block.ops.get(index + 1),
        Some(second) if second.guest_pc == first.guest_pc
            && matches!(second.kind, OpKind::Mov { dst: VReg::Virtual(_), width: OpWidth::W64, .. })
    ) && matches!(
        block.ops.get(index + 2),
        Some(sub) if sub.guest_pc == first.guest_pc
            && matches!(
                sub.kind,
                OpKind::Sub {
                    dst,
                    src1,
                    src2: SrcOperand::Imm(16),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                } if dst == rsp && src1 == rsp
            )
    )
}
/// Validate the exact five-op APX POP2 shape emitted by the x86 lifter. The
/// V-register destination consumes `[RSP]`; the distinct ModRM B-register
/// destination consumes `[RSP+8]`.
pub(crate) fn x86_jit_pop2_sequence_len(
    block: &crate::smir::ir::SmirBlock,
    index: usize,
    allow_mem: bool,
    virtual_definitions: &std::collections::HashMap<crate::smir::ir::types::VReg, usize>,
    virtual_uses: &std::collections::HashMap<crate::smir::ir::types::VReg, usize>,
) -> Option<usize> {
    use crate::smir::ir::flags::FlagUpdate;
    use crate::smir::ir::ops::OpKind;
    use crate::smir::ir::types::{
        Address, ArchReg, MemWidth, OpWidth, SignExtend, SrcOperand, VReg, X86Reg,
    };

    if !allow_mem {
        return None;
    }
    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let first = block.ops.get(index)?;
    let tmp_low = match first.kind {
        OpKind::Load {
            dst: temporary @ VReg::Virtual(_),
            addr: Address::Direct(base),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        } if base == rsp => temporary,
        _ => return None,
    };
    let second = block.ops.get(index + 1)?;
    let tmp_high = match &second.kind {
        OpKind::Load {
            dst: temporary @ VReg::Virtual(_),
            addr,
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        } if *addr == Address::base_off(rsp, 8) => *temporary,
        _ => return None,
    };
    let add = block.ops.get(index + 2)?;
    let low_commit = block.ops.get(index + 3)?;
    let high_commit = block.ops.get(index + 4)?;
    let dst_low = match low_commit.kind {
        OpKind::Mov {
            dst: destination @ VReg::Arch(ArchReg::X86(reg)),
            src: SrcOperand::Reg(source),
            width: OpWidth::W64,
        } if reg.gpr_index().is_some() && destination != rsp && source == tmp_low => destination,
        _ => return None,
    };
    let dst_high = match high_commit.kind {
        OpKind::Mov {
            dst: destination @ VReg::Arch(ArchReg::X86(reg)),
            src: SrcOperand::Reg(source),
            width: OpWidth::W64,
        } if reg.gpr_index().is_some() && destination != rsp && source == tmp_high => destination,
        _ => return None,
    };
    if dst_low == dst_high
        || [second, add, low_commit, high_commit]
            .iter()
            .any(|op| op.guest_pc != first.guest_pc)
        || !matches!(
            add.kind,
            OpKind::Add {
                dst,
                src1,
                src2: SrcOperand::Imm(16),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            } if dst == rsp && src1 == rsp
        )
        || virtual_definitions.get(&tmp_low) != Some(&1)
        || virtual_uses.get(&tmp_low) != Some(&1)
        || virtual_definitions.get(&tmp_high) != Some(&1)
        || virtual_uses.get(&tmp_high) != Some(&1)
    {
        return None;
    }
    Some(5)
}
/// Identify a POP2-like paired-load prefix that failed exact validation.
pub(crate) fn x86_jit_pop2_candidate(block: &crate::smir::ir::SmirBlock, index: usize) -> bool {
    use crate::smir::ir::ops::OpKind;
    use crate::smir::ir::types::{Address, ArchReg, MemWidth, SignExtend, VReg, X86Reg};

    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let Some(first) = block.ops.get(index) else {
        return false;
    };
    matches!(
        first.kind,
        OpKind::Load {
            dst: VReg::Virtual(_),
            addr: Address::Direct(base),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        } if base == rsp
    ) && matches!(
        block.ops.get(index + 1),
        Some(second) if second.guest_pc == first.guest_pc
            && matches!(
                &second.kind,
                OpKind::Load {
                    dst: VReg::Virtual(_),
                    addr,
                    width: MemWidth::B8,
                    sign: SignExtend::Zero,
                } if *addr == Address::base_off(rsp, 8)
            )
    )
}
/// Validate the exact POP shapes emitted by the x86 lifter. Ordinary POP uses
/// a helper load followed by a state-backed RSP increment. POP RSP commits the
/// loaded value without exposing the increment, while POP SP first computes
/// the full-width increment and then replaces only its low 16 bits.
pub(crate) fn x86_jit_pop_sequence_len(
    block: &crate::smir::ir::SmirBlock,
    index: usize,
    allow_mem: bool,
    virtual_definitions: &std::collections::HashMap<crate::smir::ir::types::VReg, usize>,
    virtual_uses: &std::collections::HashMap<crate::smir::ir::types::VReg, usize>,
) -> Option<usize> {
    use crate::smir::ir::flags::FlagUpdate;
    use crate::smir::ir::ops::OpKind;
    use crate::smir::ir::types::{
        Address, ArchReg, MemWidth, OpWidth, SignExtend, SrcOperand, VReg, X86Reg,
    };

    if !allow_mem {
        return None;
    }
    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let load = block.ops.get(index)?;
    let (popped, mem_width, delta, stack_width) = match &load.kind {
        OpKind::Load {
            dst,
            addr,
            width,
            sign: SignExtend::Zero,
        } => {
            let (stack_width, _) = crate::smir::lower::x86_64::match_x86_stack_address(addr)?;
            let valid_width = match stack_width {
                OpWidth::W64 => matches!(width, MemWidth::B2 | MemWidth::B8),
                OpWidth::W32 | OpWidth::W16 => matches!(width, MemWidth::B2 | MemWidth::B4),
                _ => false,
            };
            if !valid_width {
                return None;
            }
            (*dst, *width, i64::from(width.bytes()), stack_width)
        }
        _ => return None,
    };
    let same_pc = |offset: usize| {
        block
            .ops
            .get(index + offset)
            .is_some_and(|op| op.guest_pc == load.guest_pc)
    };

    if matches!(popped, VReg::Arch(ArchReg::X86(reg)) if reg.gpr_index().is_some()) && popped != rsp
    {
        let increment = block.ops.get(index + 1)?;
        if increment.guest_pc == load.guest_pc
            && matches!(
                increment.kind,
                OpKind::Add {
                    dst,
                    src1,
                    src2: SrcOperand::Imm(amount),
                    width,
                    flags: FlagUpdate::None,
                } if dst == rsp && src1 == rsp && amount == delta && width == stack_width
            )
        {
            return Some(2);
        }
        return None;
    }

    let VReg::Virtual(_) = popped else {
        return None;
    };
    if virtual_definitions.get(&popped) != Some(&1) || virtual_uses.get(&popped) != Some(&1) {
        return None;
    }

    if (stack_width == OpWidth::W64 && mem_width == MemWidth::B8)
        || (matches!(stack_width, OpWidth::W32 | OpWidth::W16) && mem_width == MemWidth::B4)
    {
        let expected_mov_w = if mem_width == MemWidth::B8 {
            OpWidth::W64
        } else {
            OpWidth::W32
        };
        let commit = block.ops.get(index + 1)?;
        return (same_pc(1)
            && matches!(
                commit.kind,
                OpKind::Mov {
                    dst,
                    src: SrcOperand::Reg(src),
                    width,
                } if dst == rsp && src == popped && width == expected_mov_w
            ))
        .then_some(2);
    }

    let increment = block.ops.get(index + 1)?;
    let incremented = match increment.kind {
        OpKind::Add {
            dst: temporary @ VReg::Virtual(_),
            src1,
            src2: SrcOperand::Imm(2),
            width,
            flags: FlagUpdate::None,
        } if src1 == rsp && width == stack_width && increment.guest_pc == load.guest_pc => {
            temporary
        }
        _ => return None,
    };
    if virtual_definitions.get(&incremented) != Some(&1)
        || virtual_uses.get(&incremented) != Some(&1)
        || !same_pc(2)
        || !same_pc(3)
    {
        return None;
    }
    let increment_commit = &block.ops[index + 2];
    let low_commit = &block.ops[index + 3];
    (matches!(
        increment_commit.kind,
        OpKind::Mov {
            dst,
            src: SrcOperand::Reg(src),
            width,
        } if dst == rsp && src == incremented && width == stack_width
    ) && matches!(
        low_commit.kind,
        OpKind::Mov {
            dst,
            src: SrcOperand::Reg(src),
            width: OpWidth::W16,
        } if dst == rsp && src == popped
    ))
    .then_some(4)
}
/// Identify a POP-like same-instruction sequence that failed exact validation.
/// Without this fail-closed check, its individual helper load and stack-state
/// operations could be admitted independently with different alias ordering.
pub(crate) fn x86_jit_pop_candidate(block: &crate::smir::ir::SmirBlock, index: usize) -> bool {
    use crate::smir::ir::ops::OpKind;
    use crate::smir::ir::types::{Address, ArchReg, MemWidth, SignExtend, VReg, X86Reg};

    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let Some(load) = block.ops.get(index) else {
        return false;
    };
    let is_stack_load = match &load.kind {
        OpKind::Load {
            addr,
            width,
            sign: SignExtend::Zero,
            ..
        } => crate::smir::lower::x86_64::match_x86_stack_address(addr).is_some_and(
            |(stack_width, _)| match stack_width {
                crate::smir::ir::types::OpWidth::W64 => {
                    matches!(width, MemWidth::B2 | MemWidth::B8)
                }
                crate::smir::ir::types::OpWidth::W32 | crate::smir::ir::types::OpWidth::W16 => {
                    matches!(width, MemWidth::B2 | MemWidth::B4)
                }
                _ => false,
            },
        ),
        _ => false,
    };
    if !is_stack_load {
        return false;
    }
    matches!(
        block.ops.get(index + 1),
        Some(next) if next.guest_pc == load.guest_pc
            && match &next.kind {
                OpKind::Add { src1, .. } => *src1 == rsp,
                OpKind::Mov { dst, .. } => *dst == rsp,
                _ => false,
            }
    )
}
/// Validate the exact PUSH shapes emitted by the x86 lifter. Lowering performs
/// the helper-backed store against `old_rsp - width` before committing RSP, so
/// a fault restarts with the architectural stack pointer unchanged. PUSH RSP
/// has an additional single-use virtual snapshot of the pre-decrement source.
pub(crate) fn x86_jit_push_sequence_len(
    block: &crate::smir::ir::SmirBlock,
    index: usize,
    allow_mem: bool,
    virtual_definitions: &std::collections::HashMap<crate::smir::ir::types::VReg, usize>,
    virtual_uses: &std::collections::HashMap<crate::smir::ir::types::VReg, usize>,
) -> Option<usize> {
    use crate::smir::ir::flags::FlagUpdate;
    use crate::smir::ir::ops::OpKind;
    use crate::smir::ir::types::{Address, ArchReg, MemWidth, OpWidth, SrcOperand, VReg, X86Reg};

    if !allow_mem {
        return None;
    }
    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let (sub_index, store_index, snapshot) = match block.ops.get(index).map(|op| &op.kind) {
        Some(OpKind::Mov {
            dst: temporary @ VReg::Virtual(_),
            src: SrcOperand::Reg(source),
            width: OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
        }) if *source == rsp => (index + 1, index + 2, Some(*temporary)),
        _ => (index, index + 1, None),
    };
    let sub = block.ops.get(sub_index)?;
    let (delta, stack_width) = match sub.kind {
        OpKind::Sub {
            dst,
            src1,
            src2: SrcOperand::Imm(delta @ (2 | 8)),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        } if dst == rsp && src1 == rsp => (delta, OpWidth::W64),
        OpKind::Sub {
            dst,
            src1,
            src2: SrcOperand::Imm(delta @ (2 | 4)),
            width: stack_width @ (OpWidth::W32 | OpWidth::W16),
            flags: FlagUpdate::None,
        } if dst == rsp && src1 == rsp => (delta, stack_width),
        _ => return None,
    };
    let store = block.ops.get(store_index)?;
    if sub.guest_pc != store.guest_pc
        || snapshot.is_some_and(|_| block.ops[index].guest_pc != sub.guest_pc)
    {
        return None;
    }
    let source_valid = |source: VReg| {
        matches!(source, VReg::Imm(_))
            || matches!(source, VReg::Arch(ArchReg::X86(reg)) if reg.gpr_index().is_some())
    };
    let expected_width = match delta {
        2 => MemWidth::B2,
        4 => MemWidth::B4,
        _ => MemWidth::B8,
    };
    let OpKind::Store { src, addr, width } = &store.kind else {
        return None;
    };
    let (addr_stack_width, _) = crate::smir::lower::x86_64::match_x86_stack_address(addr)?;
    if addr_stack_width != stack_width || *width != expected_width {
        return None;
    }
    let store_source = *src;

    match snapshot {
        Some(temporary) => {
            let expected_snapshot_width = match delta {
                2 => OpWidth::W16,
                4 => OpWidth::W32,
                _ => OpWidth::W64,
            };
            if store_source != temporary
                || !matches!(block.ops[index].kind, OpKind::Mov { width, .. } if width == expected_snapshot_width)
                || virtual_definitions.get(&temporary) != Some(&1)
                || virtual_uses.get(&temporary) != Some(&1)
            {
                return None;
            }
            Some(3)
        }
        None => {
            if store_source == rsp || !source_valid(store_source) {
                return None;
            }
            Some(2)
        }
    }
}

pub(crate) fn x86_jit_push_candidate(block: &crate::smir::ir::SmirBlock, index: usize) -> bool {
    use crate::smir::ir::flags::FlagUpdate;
    use crate::smir::ir::ops::OpKind;
    use crate::smir::ir::types::{Address, ArchReg, MemWidth, OpWidth, SrcOperand, VReg, X86Reg};

    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let Some(sub) = block.ops.get(index) else {
        return false;
    };
    let (delta, stack_width) = match sub.kind {
        OpKind::Sub {
            dst,
            src1,
            src2: SrcOperand::Imm(delta @ (2 | 8)),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        } if dst == rsp && src1 == rsp => (delta, OpWidth::W64),
        OpKind::Sub {
            dst,
            src1,
            src2: SrcOperand::Imm(delta @ (2 | 4)),
            width: stack_width @ (OpWidth::W32 | OpWidth::W16),
            flags: FlagUpdate::None,
        } if dst == rsp && src1 == rsp => (delta, stack_width),
        _ => return false,
    };
    let expected_width = match delta {
        2 => MemWidth::B2,
        4 => MemWidth::B4,
        _ => MemWidth::B8,
    };
    matches!(
        block.ops.get(index + 1),
        Some(crate::smir::ir::ops::SmirOp {
            guest_pc,
            kind: OpKind::Store { addr, width, .. },
            ..
        }) if *guest_pc == sub.guest_pc
            && *width == expected_width
            && crate::smir::lower::x86_64::match_x86_stack_address(addr)
                .is_some_and(|(addr_w, _)| addr_w == stack_width)
    )
}
