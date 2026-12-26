//! Fail-closed admission for VEX AVX2 VSIB gather instructions
//! (`VGATHERDPS/DPD/QPS/QPD`, `VPGATHERDD/DQ/QD/QQ`).

use std::collections::HashMap;

use super::super::evex::x86_jit_vsib_lane_segment;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{
    Address, ArchReg, BlockId, GuestAddr, OpWidth, SignExtend, SrcOperand, VReg, X86Reg,
};
use rax_smir::ir::{SmirBlock, X86InstructionBytes, X86VexVsibMemoryEncoding};

/// Validated contiguous SMIR span for one VEX VSIB gather instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct X86JitVexVsibMemorySequence {
    pub(crate) consumed: usize,
    /// Encoding with the segment base of the lifted addresses.
    pub(crate) encoding: X86VexVsibMemoryEncoding,
}

fn local_virtual_counts_match(
    ops: &[SmirOp],
    virtual_definitions: &HashMap<VReg, usize>,
    virtual_uses: &HashMap<VReg, usize>,
) -> bool {
    let mut local_definitions = HashMap::new();
    let mut local_uses = HashMap::new();
    for op in ops {
        for reg in op.kind.dests() {
            if matches!(reg, VReg::Virtual(_)) {
                *local_definitions.entry(reg).or_insert(0usize) += 1;
            }
        }
        for reg in op.kind.source_vregs() {
            if matches!(reg, VReg::Virtual(_)) {
                *local_uses.entry(reg).or_insert(0usize) += 1;
            }
        }
    }
    local_definitions
        .iter()
        .all(|(reg, count)| virtual_definitions.get(reg) == Some(count))
        && local_uses
            .iter()
            .all(|(reg, count)| virtual_uses.get(reg) == Some(count))
}

fn is_low_vec(reg: VReg, idx: u8) -> bool {
    matches!(
        reg,
        VReg::Arch(ArchReg::X86(X86Reg::Xmm(actual) | X86Reg::Ymm(actual))) if actual == idx
    )
}

/// Operation that defines each virtual register, and `None` for a register with
/// several definitions.
fn definitions(ops: &[SmirOp]) -> HashMap<VReg, Option<&OpKind>> {
    let mut definitions = HashMap::new();
    for op in ops {
        for reg in op.kind.dests() {
            if matches!(reg, VReg::Virtual(_)) {
                definitions
                    .entry(reg)
                    .and_modify(|definition| *definition = None)
                    .or_insert(Some(&op.kind));
            }
        }
    }
    definitions
}

/// Whether `offset` is the effective address of `lane` that `encoding`
/// describes, without the segment base:
/// `base + sign_extend(index[lane]) * scale + displacement`, in 32 bits with
/// the address size prefix.
fn is_lane_offset(
    definitions: &HashMap<VReg, Option<&OpKind>>,
    encoding: X86VexVsibMemoryEncoding,
    lane: u8,
    offset: VReg,
) -> bool {
    let definition = |reg: VReg| definitions.get(&reg).copied().flatten();
    let address_width = if encoding.address_32 {
        OpWidth::W32
    } else {
        OpWidth::W64
    };
    let mut offset = offset;
    if encoding.displacement != 0 {
        offset = match definition(offset) {
            Some(OpKind::Add {
                src1,
                src2: SrcOperand::Imm(displacement),
                width,
                ..
            }) if *displacement == encoding.displacement && *width == address_width => *src1,
            _ => return false,
        };
    }
    if let Some(base) = encoding.base {
        let base = VReg::Arch(ArchReg::X86(X86Reg::gpr(base)));
        offset = match definition(offset) {
            Some(OpKind::Add {
                src1,
                src2: SrcOperand::Reg(sum),
                width,
                ..
            }) if *src1 == base && *width == address_width => *sum,
            _ => return false,
        };
    }
    if encoding.scale != 1 {
        let shift = i64::from(encoding.scale.trailing_zeros());
        offset = match definition(offset) {
            Some(OpKind::Shl {
                src,
                amount: SrcOperand::Imm(amount),
                width,
                ..
            }) if *amount == shift && *width == address_width => *src,
            _ => return false,
        };
    }
    if encoding.address_32 {
        offset = match definition(offset) {
            Some(OpKind::Mov {
                src: SrcOperand::Reg(src),
                width: OpWidth::W32,
                ..
            }) => *src,
            _ => return false,
        };
    }
    matches!(
        definition(offset),
        Some(OpKind::VExtractLane { vec, lane: from, elem, sign: SignExtend::Sign, .. })
            if is_low_vec(*vec, encoding.index_register)
                && *from == lane
                && *elem == encoding.index_elem
    )
}

/// Validate a VEX VSIB gather span starting at `index`.
pub(crate) fn x86_jit_vex_vsib_memory_sequence(
    block: &SmirBlock,
    index: usize,
    allow_mem: bool,
    instruction_bytes: &HashMap<(BlockId, GuestAddr), X86InstructionBytes>,
    virtual_definitions: &HashMap<VReg, usize>,
    virtual_uses: &HashMap<VReg, usize>,
) -> Option<X86JitVexVsibMemorySequence> {
    if !allow_mem {
        return None;
    }
    let first = block.ops.get(index)?;
    let guest_pc = first.guest_pc;
    if index
        .checked_sub(1)
        .and_then(|prev| block.ops.get(prev))
        .is_some_and(|op| op.guest_pc == guest_pc)
    {
        return None;
    }

    let encoding = instruction_bytes
        .get(&(block.id, guest_pc))?
        .vex_vsib_memory_encoding()?;

    let mut end = index + 1;
    while block.ops.get(end).is_some_and(|op| op.guest_pc == guest_pc) {
        end += 1;
    }
    let span = &block.ops[index..end];
    let definitions = definitions(span);

    let mut pred_loads = 0u8;
    let mut segment = None;
    let mut touches_dst = false;
    let mut touches_index = false;
    let mut touches_mask = false;

    for op in span {
        if op.x86_hint.is_some() {
            return None;
        }
        match &op.kind {
            OpKind::PredLoad { addr, width, .. }
                if width.bytes() == encoding.data_elem.bytes() && pred_loads < encoding.lanes =>
            {
                let (Address::Direct(offset)
                | Address::SegmentRel {
                    base: Some(offset), ..
                }) = addr
                else {
                    return None;
                };
                if !is_lane_offset(&definitions, encoding, pred_loads, *offset) {
                    return None;
                }
                // All lanes use one segment.
                let lane_segment = x86_jit_vsib_lane_segment(addr, *offset, encoding.segment)?;
                if *segment.get_or_insert(lane_segment) != lane_segment {
                    return None;
                }
                pred_loads += 1;
            }
            OpKind::Load { .. }
            | OpKind::VLoad { .. }
            | OpKind::Store { .. }
            | OpKind::VStore { .. }
            | OpKind::PredLoad { .. }
            | OpKind::PredStore { .. }
            | OpKind::X86X87Control { .. } => return None,
            _ => {}
        }
        for reg in op.kind.dests() {
            if matches!(
                reg,
                VReg::Arch(ArchReg::X86(X86Reg::Zmm(_) | X86Reg::K(_) | X86Reg::Mm(_)))
            ) {
                return None;
            }
            if is_low_vec(reg, encoding.data_register) {
                touches_dst = true;
            }
            if is_low_vec(reg, encoding.mask_register) {
                touches_mask = true;
            }
        }
        for reg in op.kind.source_vregs() {
            if matches!(
                reg,
                VReg::Arch(ArchReg::X86(X86Reg::Zmm(_) | X86Reg::K(_) | X86Reg::Mm(_)))
            ) {
                return None;
            }
            if is_low_vec(reg, encoding.index_register) {
                touches_index = true;
            }
        }
    }

    if pred_loads != encoding.lanes || !touches_dst || !touches_index || !touches_mask {
        return None;
    }
    if !local_virtual_counts_match(span, virtual_definitions, virtual_uses) {
        return None;
    }

    Some(X86JitVexVsibMemorySequence {
        consumed: end - index,
        encoding: X86VexVsibMemoryEncoding {
            segment: segment?,
            ..encoding
        },
    })
}
