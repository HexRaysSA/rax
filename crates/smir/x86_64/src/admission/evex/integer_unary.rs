//! Fail-closed helper-backed EVEX unary packed-integer memory admission.

use std::collections::HashMap;

use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{ArchReg, BlockId, GuestAddr, VReg, X86Reg};
use rax_smir::ir::{
    X86EvexIntegerUnaryMemoryEncoding, X86EvexIntegerUnaryMemoryKind,
    X86EvexIntegerUnaryMemoryReplay, X86InstructionBytes,
};

use super::common::{
    X86EvexE4MemoryReplayForm, X86EvexE4MemoryShape, exact_evex_e4_memory_sequence_tail,
    vector_index,
};

/// Exact contiguous decomposition consumed by the helper-backed x86-64 unary
/// packed-integer memory lowerer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct X86JitEvexIntegerUnaryMemorySequence {
    pub(crate) consumed: usize,
    pub(crate) address_offset: usize,
    pub(crate) memory_size: u32,
    pub(crate) encoding: X86EvexIntegerUnaryMemoryEncoding,
}

fn exact_integer_unary(
    op: &rax_smir::ir::ops::SmirOp,
    memory_source: VReg,
    encoding: X86EvexIntegerUnaryMemoryEncoding,
) -> bool {
    if op.x86_hint.is_some() {
        return false;
    }
    let expected_mask = encoding
        .writemask
        .map(|index| VReg::Arch(ArchReg::X86(X86Reg::K(index))));
    match op.kind {
        OpKind::VConflict {
            dst,
            src,
            mask,
            elem,
            width,
            zeroing,
        } => {
            encoding.kind == X86EvexIntegerUnaryMemoryKind::Conflict
                && vector_index(&dst, encoding.width) == Some(encoding.destination)
                && src == memory_source
                && mask == expected_mask
                && elem == encoding.elem
                && width == encoding.width
                && zeroing == encoding.zeroing
        }
        OpKind::VLeadingZeros {
            dst,
            src,
            mask,
            elem,
            width,
            zeroing,
        } => {
            encoding.kind == X86EvexIntegerUnaryMemoryKind::LeadingZeros
                && vector_index(&dst, encoding.width) == Some(encoding.destination)
                && src == memory_source
                && mask == expected_mask
                && elem == encoding.elem
                && width == encoding.width
                && zeroing == encoding.zeroing
        }
        OpKind::VPopcnt {
            dst,
            src,
            mask,
            elem,
            width,
            zeroing,
        } => {
            encoding.kind == X86EvexIntegerUnaryMemoryKind::Popcnt
                && vector_index(&dst, encoding.width) == Some(encoding.destination)
                && src == memory_source
                && mask == expected_mask
                && elem == encoding.elem
                && width == encoding.width
                && zeroing == encoding.zeroing
        }
        _ => false,
    }
}

/// Validate the complete O0/O1/O2 decomposition emitted for one EVEX unary
/// packed-integer memory source.
///
/// Exact provenance binds the operation, element/vector widths, architectural
/// destination and writemask, tuple form, helper address, every fault-
/// suppressing lane predicate, APX guard, and sole same-PC frontier. A masked
/// VPCONFLICTD/Q reads its complete operand and has no such predicates.
/// Matching is O(L) time and O(1) auxiliary space for at most 64 lanes; callers
/// build definition/use maps once in O(N) time and O(V) space.
pub(crate) fn x86_jit_evex_integer_unary_memory_sequence(
    block: &rax_smir::ir::SmirBlock,
    index: usize,
    allow_mem: bool,
    instruction_bytes: &HashMap<(BlockId, GuestAddr), X86InstructionBytes>,
    virtual_definitions: &HashMap<VReg, usize>,
    virtual_uses: &HashMap<VReg, usize>,
) -> Option<X86JitEvexIntegerUnaryMemorySequence> {
    if !allow_mem {
        return None;
    }
    let guest_pc = block.ops.get(index)?.guest_pc;
    let encoding = instruction_bytes
        .get(&(block.id, guest_pc))?
        .evex_integer_unary_memory_encoding()?;

    let form = match encoding.replay {
        X86EvexIntegerUnaryMemoryReplay::Vector { .. } => X86EvexE4MemoryReplayForm::Vector,
        X86EvexIntegerUnaryMemoryReplay::Broadcast { .. } => X86EvexE4MemoryReplayForm::Broadcast,
        X86EvexIntegerUnaryMemoryReplay::MaskedVector { .. } if encoding.broadcast => {
            X86EvexE4MemoryReplayForm::Broadcast
        }
        X86EvexIntegerUnaryMemoryReplay::MaskedVector { .. } => {
            X86EvexE4MemoryReplayForm::MaskedVector
        }
    };
    let accesses_active_lanes = matches!(
        encoding.replay,
        X86EvexIntegerUnaryMemoryReplay::MaskedVector { .. }
    );
    let shape = X86EvexE4MemoryShape {
        width: encoding.width,
        elem: encoding.elem,
        writemask: encoding.writemask.filter(|_| accesses_active_lanes),
        zeroing: encoding.zeroing && accesses_active_lanes,
        vector_load_hint: None,
        form,
        memory_source_uses: 1,
    };
    let exact = exact_evex_e4_memory_sequence_tail(
        block,
        index,
        shape,
        virtual_definitions,
        virtual_uses,
        |block, tail_index, memory_source| {
            exact_integer_unary(block.ops.get(tail_index)?, memory_source, encoding).then_some(1)
        },
    )?;
    // The shared broadcast matcher also recognizes the aggregate one-load
    // shape used by other lifter families. This replay deliberately preserves
    // the unary lifters' independently predicated per-lane accesses, and its
    // lowerer therefore requires their common LEA frontier.
    if accesses_active_lanes
        && !matches!(
            block.ops.get(index + exact.address_offset)?.kind,
            OpKind::Lea { .. }
        )
    {
        return None;
    }
    Some(X86JitEvexIntegerUnaryMemorySequence {
        consumed: exact.consumed,
        address_offset: exact.address_offset,
        memory_size: exact.memory_size,
        encoding,
    })
}
