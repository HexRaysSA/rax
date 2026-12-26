//! Native admission shape for LOCK-prefixed x86 memory read-modify-write.
//!
//! A locked ALU instruction lifts to
//! `[Mov v_src, imm] ; AtomicRmw v_old, [mem], v_src ; <alu> v_flags, v_old, v_src(All)`.
//! The trailing operation exists only to publish the architectural flags and is
//! deleted by optimization when they are dead.
//!
//! Native execution invokes one atomic-transaction callback, then optionally
//! replays the arithmetic solely to publish flags. The canonical vCPU callback
//! retains the direct engine's serial MMU contract; concurrent custom memory
//! backends provide their own indivisible, sequentially consistent transaction,
//! as they already do for the SMIR memory interface's `atomic_rmw` method.

use crate::admission::X86AtomicRmwOp;
use rax_smir::ir::SmirBlock;
use rax_smir::ir::types::{Address, AtomicOp, MemWidth, OpWidth, VReg};

/// One validated LOCK-prefixed or generic scalar memory read-modify-write.
pub(crate) struct X86JitAtomicRmw<'a> {
    /// Total operations consumed by the fused form.
    pub(crate) consumed: usize,
    pub(crate) guest_pc: u64,
    pub(crate) addr: &'a Address,
    pub(crate) mem_width: MemWidth,
    pub(crate) width: OpWidth,
    /// Callback operation tag for `GuestRegs::atomic_rmw_fn`.
    pub(crate) rmw_op: X86AtomicRmwOp,
    /// Group-1 opcode base (`ADD` = 00h) for binary flag replay, if applicable.
    pub(crate) opcode: u8,
    /// `None` for the immediate form, otherwise the architectural source GPR.
    pub(crate) source_reg: Option<VReg>,
    pub(crate) source_imm: i64,
    /// Whether the architectural flags are still published.
    pub(crate) replay: bool,
    /// `NEG`/`INC`/`DEC` publish unary flag contracts (`0 = NEG`, `1 = INC`,
    /// `2 = DEC`, where `INC`/`DEC` leave CF unchanged).
    pub(crate) replay_unary: Option<u8>,
    /// `XADD`/`XCHG` write the pre-operation memory value back to an
    /// architectural GPR (any of the 32 GPRs, at `W8`/`W16`/`W32`/`W64`) after
    /// the memory update retires.
    pub(crate) writeback: Option<VReg>,
    /// Source and write-back are bits 15:8 of their register (`XCHG` with AH,
    /// CH, DH or BH).
    pub(crate) high_byte: bool,
}

/// Map every SMIR `AtomicOp` to its callback ABI tag and optional Group-1
/// binary replay metadata `(opcode_base, x86_binary_alu_shape tag)`.
fn atomic_group(op: AtomicOp) -> (X86AtomicRmwOp, Option<(u8, u8)>) {
    match op {
        AtomicOp::Add => (X86AtomicRmwOp::Add, Some((0x00, 0))),
        AtomicOp::Or => (X86AtomicRmwOp::Or, Some((0x08, 1))),
        AtomicOp::And => (X86AtomicRmwOp::And, Some((0x20, 4))),
        AtomicOp::Sub => (X86AtomicRmwOp::Sub, Some((0x28, 5))),
        AtomicOp::Xor => (X86AtomicRmwOp::Xor, Some((0x30, 6))),
        AtomicOp::Swap => (X86AtomicRmwOp::Swap, None),
        AtomicOp::Neg => (X86AtomicRmwOp::Neg, None),
        AtomicOp::Nand => (X86AtomicRmwOp::Nand, None),
        AtomicOp::Max => (X86AtomicRmwOp::Max, None),
        AtomicOp::Min => (X86AtomicRmwOp::Min, None),
        AtomicOp::Umax => (X86AtomicRmwOp::Umax, None),
        AtomicOp::Umin => (X86AtomicRmwOp::Umin, None),
    }
}

/// Recognize `XCHG m8, AH/CH/DH/BH`: the extraction of bits 15:8, the atomic
/// swap and the merge of the old element into bits 15:8 of the same register.
fn high_byte_exchange_sequence<'a>(
    block: &'a SmirBlock,
    index: usize,
    virtual_definitions: &std::collections::HashMap<VReg, usize>,
    virtual_uses: &std::collections::HashMap<VReg, usize>,
) -> Option<X86JitAtomicRmw<'a>> {
    use rax_smir::ir::flags::FlagUpdate;
    use rax_smir::ir::ops::OpKind;
    use rax_smir::ir::types::{ArchReg, SrcOperand};

    const LENGTH: usize = 6;
    let ops = block.ops.get(index..index + LENGTH)?;
    let [extract, swap, low_byte, shift, preserve, merge] = ops else {
        return None;
    };
    let guest_pc = extract.guest_pc;
    if ops
        .iter()
        .any(|op| op.guest_pc != guest_pc || op.x86_hint.is_some())
    {
        return None;
    }

    let OpKind::Shr {
        dst: source_byte @ VReg::Virtual(_),
        src: register @ VReg::Arch(ArchReg::X86(parent)),
        amount: SrcOperand::Imm(8),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    } = &extract.kind
    else {
        return None;
    };
    if !matches!(parent.gpr_index(), Some(0..=3)) {
        return None;
    }
    let OpKind::AtomicRmw {
        dst: old @ VReg::Virtual(_),
        addr,
        src,
        op: AtomicOp::Swap,
        width: MemWidth::B1,
        order: _,
    } = &swap.kind
    else {
        return None;
    };
    let OpKind::And {
        dst: old_byte @ VReg::Virtual(_),
        src1: merged_value,
        src2: SrcOperand::Imm(0xFF),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    } = &low_byte.kind
    else {
        return None;
    };
    let OpKind::Shl {
        dst: shifted @ VReg::Virtual(_),
        src: shift_source,
        amount: SrcOperand::Imm(8),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    } = &shift.kind
    else {
        return None;
    };
    let OpKind::And {
        dst: preserved @ VReg::Virtual(_),
        src1: preserved_source,
        src2: SrcOperand::Imm(preserved_mask),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    } = &preserve.kind
    else {
        return None;
    };
    let OpKind::Or {
        dst: written,
        src1: merge_base,
        src2: SrcOperand::Reg(merge_byte),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    } = &merge.kind
    else {
        return None;
    };

    let values_match = src == source_byte
        && merged_value == old
        && shift_source == old_byte
        && preserved_source == register
        && *preserved_mask as u64 == !0xFF00
        && merge_base == preserved
        && merge_byte == shifted
        && written == register;
    let temporaries_are_local = [source_byte, old, old_byte, shifted, preserved]
        .into_iter()
        .all(|temporary| {
            virtual_definitions.get(temporary) == Some(&1)
                && virtual_uses.get(temporary) == Some(&1)
        });
    if !values_match || !temporaries_are_local || !super::x86_jit_mem_address_shape_valid(addr) {
        return None;
    }
    Some(X86JitAtomicRmw {
        consumed: LENGTH,
        guest_pc,
        addr,
        mem_width: MemWidth::B1,
        width: OpWidth::W8,
        rmw_op: X86AtomicRmwOp::Swap,
        opcode: 0,
        source_reg: Some(*register),
        source_imm: 0,
        replay: false,
        replay_unary: None,
        writeback: Some(*register),
        high_byte: true,
    })
}

/// Recognize the fused LOCK / scalar read-modify-write starting at `index`.
pub(crate) fn x86_jit_mem_atomic_rmw_sequence<'a>(
    block: &'a SmirBlock,
    index: usize,
    allow_mem: bool,
    virtual_definitions: &std::collections::HashMap<VReg, usize>,
    virtual_uses: &std::collections::HashMap<VReg, usize>,
) -> Option<X86JitAtomicRmw<'a>> {
    use rax_smir::ir::ops::OpKind;
    use rax_smir::ir::types::SrcOperand;

    if !allow_mem {
        return None;
    }
    if let Some(exchange) =
        high_byte_exchange_sequence(block, index, virtual_definitions, virtual_uses)
    {
        return Some(exchange);
    }

    // An immediate source (or an O0 XADD register-save copy) may be
    // materialized into a single-definition virtual first.
    let mut cursor = index;
    let mut source_imm = 0i64;
    let mut materialized_source: Option<VReg> = None;
    let mut materialized_reg_source: Option<VReg> = None;
    let mut materialized_width = None;
    if let Some(OpKind::Mov {
        dst: dst @ VReg::Virtual(_),
        src,
        width,
    }) = block.ops.get(index).map(|op| &op.kind)
    {
        let valid_src = match src {
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                source_imm = *value;
                true
            }
            SrcOperand::Reg(reg @ VReg::Arch(rax_smir::ir::types::ArchReg::X86(x86)))
                if x86.gpr_index().is_some() =>
            {
                materialized_reg_source = Some(*reg);
                true
            }
            _ => false,
        };
        if valid_src {
            if block.ops.get(index)?.x86_hint.is_some() || virtual_definitions.get(dst) != Some(&1)
            {
                return None;
            }
            materialized_source = Some(*dst);
            materialized_width = Some(*width);
            cursor += 1;
        }
    }

    let atomic = block.ops.get(cursor)?;
    let OpKind::AtomicRmw {
        dst: old @ VReg::Virtual(_),
        addr,
        src,
        op,
        width: mem_width,
        order: _,
    } = &atomic.kind
    else {
        return None;
    };
    if block.ops.get(index)?.guest_pc != atomic.guest_pc {
        return None;
    }
    let (rmw_op, binary_replay) = atomic_group(*op);
    let width = mem_width.to_op_width()?;
    if !matches!(
        width,
        OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64
    ) || !super::x86_jit_mem_address_shape_valid(addr)
    {
        return None;
    }
    let old_defs = virtual_definitions.get(old).copied().unwrap_or(0);
    if !matches!(old_defs, 1 | 2) {
        return None;
    }

    // The source is either the materialized immediate/register-copy or a direct
    // architectural GPR whose live value the fused form stages before the call.
    let source_reg = match (materialized_source, materialized_reg_source, src) {
        (Some(materialized), None, src) if materialized == *src => None,
        (Some(materialized), Some(reg), src) if materialized == *src => Some(reg),
        (None, None, VReg::Arch(rax_smir::ir::types::ArchReg::X86(reg)))
            if reg.gpr_index().is_some() =>
        {
            Some(*src)
        }
        _ => return None,
    };
    if materialized_width.is_some_and(|w| w != width) {
        return None;
    }

    let source_operand = match source_reg {
        Some(reg) => SrcOperand::Reg(reg),
        None => SrcOperand::Imm(source_imm),
    };
    let expected_source = match materialized_source {
        Some(materialized) => SrcOperand::Reg(materialized),
        None => source_operand.clone(),
    };

    let consumed_without_replay = cursor + 1 - index;
    let mut result = X86JitAtomicRmw {
        consumed: consumed_without_replay,
        guest_pc: atomic.guest_pc,
        addr,
        mem_width: *mem_width,
        width,
        rmw_op,
        opcode: binary_replay.map_or(0, |(opcode, _)| opcode),
        source_reg,
        source_imm,
        replay: false,
        replay_unary: None,
        writeback: None,
        high_byte: false,
    };

    // Optional trailing operations, in the order the lifter emits them: the
    // flag replay (Group-1 binary or unary NEG/INC/DEC on the loaded value),
    // then XADD/XCHG's architectural write-back of the loaded value.
    let mut tail = cursor + 1;
    let mut source_uses = 1usize;
    let mut replay_redefined_old = false;
    if let Some(replay) = block
        .ops
        .get(tail)
        .filter(|op| op.guest_pc == atomic.guest_pc)
    {
        if let Some((_, tag)) = binary_replay
            && let Some((
                replay_tag,
                flags_result,
                replay_old,
                replay_source,
                replay_width,
                replay_flags,
            )) = super::x86_binary_alu_shape(&replay.kind)
        {
            // Constant or copy propagation can fold the materialized source
            // back into the replay's source operand, leaving the materializing
            // MOV with a single use.
            let folded_source = materialized_source.is_some()
                && match materialized_reg_source {
                    None => replay_source.as_imm() == Some(source_imm),
                    Some(reg) => replay_source == SrcOperand::Reg(reg),
                };
            let result_ok = if flags_result == *old {
                old_defs == 2
            } else {
                matches!(flags_result, VReg::Virtual(_))
                    && virtual_definitions.get(&flags_result) == Some(&1)
                    && !virtual_uses.contains_key(&flags_result)
            };
            if replay_tag == tag
                && replay_old == *old
                && (replay_source == expected_source || folded_source)
                && replay_width == width
                && replay_flags == rax_smir::ir::flags::FlagUpdate::All
                && (width != OpWidth::W64
                    || matches!(
                        replay.x86_hint,
                        None | Some(rax_smir::ir::ops::X86OpHint::AluEncoding(_))
                    ))
                && result_ok
            {
                result.replay = true;
                replay_redefined_old = flags_result == *old;
                if !folded_source && materialized_source.is_some() {
                    source_uses += 1;
                }
                tail += 1;
            }
        } else if let Some((unary_tag, flags_result, replay_old, replay_width, replay_flags)) =
            super::x86_flagged_unary_shape(&replay.kind)
        {
            // `lock neg` publishes unary NEG flags; `lock inc`/`lock dec` update
            // memory through ADD/SUB of one and publish INC/DEC flags (CF unchanged).
            let unary_matches = match (unary_tag, *op) {
                (0, AtomicOp::Neg) => source_reg.is_none() && source_imm == 0,
                (1, AtomicOp::Add) | (2, AtomicOp::Sub) => source_reg.is_none() && source_imm == 1,
                _ => false,
            };
            let result_ok = if flags_result == *old {
                old_defs == 2
            } else {
                matches!(flags_result, VReg::Virtual(_))
                    && virtual_definitions.get(&flags_result) == Some(&1)
                    && !virtual_uses.contains_key(&flags_result)
            };
            if unary_matches
                && replay_old == *old
                && replay_width == width
                && replay_flags == rax_smir::ir::flags::FlagUpdate::All
                && result_ok
            {
                result.replay = true;
                result.replay_unary = Some(unary_tag);
                replay_redefined_old = flags_result == *old;
                tail += 1;
            }
        }
    }
    if !replay_redefined_old
        && let Some(write) = block
            .ops
            .get(tail)
            .filter(|op| op.guest_pc == atomic.guest_pc)
    {
        if let OpKind::Mov {
            dst: dst @ VReg::Arch(rax_smir::ir::types::ArchReg::X86(reg)),
            src: SrcOperand::Reg(moved),
            width: move_width,
        } = &write.kind
        {
            if *moved == *old
                && *move_width == width
                && matches!(
                    width,
                    OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64
                )
                && write.x86_hint.is_none()
                && reg.gpr_index().is_some()
            {
                result.writeback = Some(*dst);
                tail += 1;
            }
        }
    }

    if old_defs != if replay_redefined_old { 2 } else { 1 } {
        return None;
    }
    let expected_old_uses = usize::from(result.replay) + usize::from(result.writeback.is_some());
    if virtual_uses.get(old).copied().unwrap_or(0) != expected_old_uses {
        return None;
    }
    if let Some(materialized) = materialized_source {
        if virtual_uses.get(&materialized).copied().unwrap_or(0) != source_uses {
            return None;
        }
    }
    result.consumed = tail - index;
    Some(result)
}

/// Length of the fused LOCK read-modify-write starting at `index`, if any.
pub(crate) fn x86_jit_mem_atomic_rmw_sequence_len(
    block: &SmirBlock,
    index: usize,
    allow_mem: bool,
    virtual_definitions: &std::collections::HashMap<VReg, usize>,
    virtual_uses: &std::collections::HashMap<VReg, usize>,
) -> Option<usize> {
    x86_jit_mem_atomic_rmw_sequence(block, index, allow_mem, virtual_definitions, virtual_uses)
        .map(|sequence| sequence.consumed)
}
