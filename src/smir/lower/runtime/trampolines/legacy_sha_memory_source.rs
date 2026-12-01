//! Fail-closed helper-backed legacy SSE SHA-NI memory-source admission.

use std::collections::{HashMap, HashSet};

use crate::smir::ir::ops::{OpKind, SmirOp, X86OpHint, X86Sha32Op, X86VecAlign};
use crate::smir::ir::types::{
    ArchReg, BlockId, GuestAddr, SignExtend, VReg, VecElementType, VecWidth, X86Reg,
};
use crate::smir::ir::{X86InstructionBytes, X86LegacyShaMemoryEncoding};

use super::x86_jit_mem_address_shape_valid;

/// Exact contiguous legacy SHA-NI memory-source decomposition consumed by the
/// helper-backed x86-64 lowerer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct X86JitLegacyShaMemorySequence {
    pub(crate) consumed: usize,
    pub(crate) encoding: X86LegacyShaMemoryEncoding,
}

fn is_xmm(reg: VReg, expected: u8) -> bool {
    matches!(reg, VReg::Arch(ArchReg::X86(X86Reg::Xmm(actual))) if actual == expected)
}

fn unique_virtual(reg: VReg, seen: &mut HashSet<VReg>) -> Option<VReg> {
    matches!(reg, VReg::Virtual(_))
        .then_some(reg)
        .filter(|candidate| seen.insert(*candidate))
}

fn exact_wk(op: X86Sha32Op, wk: Option<VReg>) -> bool {
    match (op, wk) {
        (X86Sha32Op::Sha256Rounds2, Some(register)) => is_xmm(register, 0),
        (X86Sha32Op::Sha256Rounds2, None) => false,
        (_, None) => true,
        (_, Some(_)) => false,
    }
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

/// Validate the exact 11-op legacy SHA-NI memory-source sequence:
/// `[X86CheckAlignment(16), VLoad(V128, loaded), X86Sha32(raw, dst, loaded),
///   4x VExtractLane(I32), 4x VInsertLane(I32)]`.
pub(crate) fn x86_jit_legacy_sha_memory_sequence(
    block: &crate::smir::ir::SmirBlock,
    index: usize,
    allow_mem: bool,
    instruction_bytes: &HashMap<(BlockId, GuestAddr), X86InstructionBytes>,
    virtual_definitions: &HashMap<VReg, usize>,
    virtual_uses: &HashMap<VReg, usize>,
) -> Option<X86JitLegacyShaMemorySequence> {
    if !allow_mem {
        return None;
    }
    const CONSUMED: usize = 11;
    let sequence = block.ops.get(index..index.checked_add(CONSUMED)?)?;
    let guest_pc = sequence[0].guest_pc;
    if index
        .checked_sub(1)
        .and_then(|prev| block.ops.get(prev))
        .is_some_and(|op| op.guest_pc == guest_pc)
        || block
            .ops
            .get(index + CONSUMED)
            .is_some_and(|op| op.guest_pc == guest_pc)
    {
        return None;
    }
    if sequence.iter().any(|op| op.guest_pc != guest_pc) {
        return None;
    }

    let align_op = &sequence[0];
    let load_op = &sequence[1];
    let sha_op = &sequence[2];
    if align_op.x86_hint.is_some()
        || !matches!(
            load_op.x86_hint,
            None | Some(X86OpHint::VecAlign(
                X86VecAlign::Aligned | X86VecAlign::Unaligned
            ))
        )
        || sequence[2..].iter().any(|op| op.x86_hint.is_some())
    {
        return None;
    }

    let OpKind::X86CheckAlignment {
        addr: align_addr,
        alignment: 16,
    } = &align_op.kind
    else {
        return None;
    };
    let OpKind::VLoad {
        dst: loaded,
        addr: load_addr,
        width: VecWidth::V128,
    } = &load_op.kind
    else {
        return None;
    };
    if load_addr != align_addr || !x86_jit_mem_address_shape_valid(load_addr) {
        return None;
    }

    let encoding = instruction_bytes
        .get(&(block.id, guest_pc))?
        .legacy_memory_sha_encoding()?;

    let mut seen = HashSet::new();
    let loaded = unique_virtual(*loaded, &mut seen)?;

    let OpKind::X86Sha32 {
        dst: raw,
        src1,
        src2,
        wk,
        op,
        imm,
    } = &sha_op.kind
    else {
        return None;
    };
    let raw = unique_virtual(*raw, &mut seen)?;
    if *op != encoding.op
        || *imm != encoding.immediate
        || !is_xmm(*src1, encoding.destination)
        || *src2 != loaded
        || !exact_wk(encoding.op, *wk)
    {
        return None;
    }

    let mut lanes = [VReg::Imm(0); 4];
    for lane in 0..4u8 {
        let OpKind::VExtractLane {
            dst,
            vec,
            lane: actual_lane,
            elem: VecElementType::I32,
            sign: SignExtend::Zero,
        } = sequence[3 + usize::from(lane)].kind
        else {
            return None;
        };
        if vec != raw || actual_lane != lane {
            return None;
        }
        lanes[usize::from(lane)] = unique_virtual(dst, &mut seen)?;
    }
    for lane in 0..4u8 {
        let OpKind::VInsertLane {
            dst,
            vec,
            scalar,
            lane: actual_lane,
            elem: VecElementType::I32,
        } = sequence[7 + usize::from(lane)].kind
        else {
            return None;
        };
        if !is_xmm(dst, encoding.destination)
            || !is_xmm(vec, encoding.destination)
            || scalar != lanes[usize::from(lane)]
            || actual_lane != lane
        {
            return None;
        }
    }

    if !local_virtual_counts_match(sequence, virtual_definitions, virtual_uses) {
        return None;
    }

    Some(X86JitLegacyShaMemorySequence {
        consumed: CONSUMED,
        encoding,
    })
}
