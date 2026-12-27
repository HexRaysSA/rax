//! Fail-closed unified helper-backed legacy SSE memory-operand admission.
//!
//! Matches any single-instruction legacy SSE/SSE2/SSE3/SSSE3/SSE4.1/SSE4.2/
//! AES-NI/GFNI memory-source or memory-destination span whose exact source
//! bytes are classified by [`X86InstructionBytes::legacy_sse_memory_encoding`]
//! and whose SMIR decomposition matches the exact expected memory access,
//! alignment check, architectural operands, and closed virtual lifetime.

use std::collections::HashMap;

use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{Address, ArchReg, BlockId, GuestAddr, VReg, VecWidth, X86Reg};
use rax_smir::ir::{X86InstructionBytes, X86LegacySseMemoryEncoding, X86LegacySseMemorySpecial};

use super::{is_enter_mmx_marker, x86_jit_mem_address_shape_valid};

/// Exact contiguous legacy SSE memory-operand span consumed by the unified
/// `[rsp]`-staged x86-64 lowerer.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct X86JitLegacySseMemorySequence {
    pub(crate) consumed: usize,
    pub(crate) has_align16_check: bool,
    pub(crate) address: Address,
    pub(crate) encoding: X86LegacySseMemoryEncoding,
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

/// Whether `op` uses one of the general registers R16 to R31, other than in its
/// address or as the destination of the conversion `encoding`.
fn uses_unexpected_new_gpr(op: &SmirOp, encoding: &X86LegacySseMemoryEncoding) -> bool {
    let new_gpr = |reg: &VReg| match reg {
        VReg::Arch(ArchReg::X86(x86)) => x86.gpr_index().filter(|&index| index >= 16),
        _ => None,
    };
    let is_source = match &op.kind {
        // The address is their only source.
        OpKind::X86CheckAlignment { .. }
        | OpKind::Load { .. }
        | OpKind::VLoad { .. }
        | OpKind::Lea { .. } => false,
        OpKind::Store { src, .. } | OpKind::VStore { src, .. } => new_gpr(src).is_some(),
        kind => kind.source_vregs().iter().any(|reg| new_gpr(reg).is_some()),
    };
    let dests = op.kind.dests();
    let mut new_dests = dests.iter().filter_map(new_gpr);
    is_source || new_dests.any(|index| encoding.state_gpr_dst != Some(index))
}

fn op_is_forbidden_in_legacy_sse_span(op: &SmirOp, encoding: &X86LegacySseMemoryEncoding) -> bool {
    let mmx_destination = (encoding.special == X86LegacySseMemorySpecial::MmxDst)
        .then_some(VReg::Arch(ArchReg::X86(X86Reg::Mm(encoding.reg_index))));
    if matches!(
        op.x86_hint,
        Some(
            rax_smir::ir::ops::X86OpHint::VexOp { .. }
                | rax_smir::ir::ops::X86OpHint::EvexOp { .. }
        )
    ) {
        return true;
    }
    if matches!(
        op.kind,
        OpKind::X86X87Control { .. }
            | OpKind::Syscall { .. }
            | OpKind::IoIn { .. }
            | OpKind::IoOut { .. }
            | OpKind::PredLoad { .. }
            | OpKind::PredStore { .. }
            | OpKind::X86String { .. }
            | OpKind::X86Cpuid { .. }
            // The span is replayed as one instruction, which would lose the check.
            | OpKind::X86RequireApx
    ) {
        return true;
    }
    if uses_unexpected_new_gpr(op, encoding) {
        return true;
    }
    op.kind
        .dests()
        .into_iter()
        .chain(op.kind.source_vregs())
        .filter(|reg| Some(*reg) != mmx_destination)
        .any(|reg| {
            matches!(
                reg,
                VReg::Arch(ArchReg::X86(
                    X86Reg::Mm(_)
                        | X86Reg::Ymm(_)
                        | X86Reg::Zmm(_)
                        | X86Reg::K(_)
                        | X86Reg::Xmm(16..=31)
                ))
            )
        })
}

fn span_is_trivial_direct_vmem(span: &[SmirOp]) -> bool {
    matches!(
        span,
        [SmirOp {
            kind: OpKind::VLoad {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15))),
                width: VecWidth::V128,
                ..
            } | OpKind::VStore {
                src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15))),
                width: VecWidth::V128,
                ..
            },
            ..
        }] | [
            SmirOp {
                kind: OpKind::X86CheckAlignment { alignment: 16, .. },
                ..
            },
            SmirOp {
                kind: OpKind::VLoad {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15))),
                    width: VecWidth::V128,
                    ..
                } | OpKind::VStore {
                    src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15))),
                    width: VecWidth::V128,
                    ..
                },
                ..
            }
        ] | [
            // VEX/EVEX `VMOVNTDQA` 3-op decomposition (`VMov` zeroes upper YMM/ZMM
            // lanes, which legacy `MOVNTDQA` never does).
            SmirOp {
                kind: OpKind::X86CheckAlignment { alignment: 16, .. },
                ..
            },
            SmirOp {
                kind: OpKind::VLoad {
                    dst: VReg::Virtual(_),
                    width: VecWidth::V128,
                    ..
                },
                ..
            },
            SmirOp {
                kind: OpKind::VMov {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15))),
                    src: VReg::Virtual(_),
                    width: VecWidth::V128,
                },
                ..
            }
        ]
    )
}

fn extract_packed_extend_address(span: &[SmirOp], expected_bytes: u32) -> Option<Address> {
    let mut lea_base: Option<(VReg, Address)> = None;
    let mut next_offset = 0i64;
    let mut total_bytes = 0u32;

    for op in span {
        match &op.kind {
            OpKind::Lea { dst, addr } => {
                if lea_base.is_some() || !matches!(dst, VReg::Virtual(_)) {
                    return None;
                }
                lea_base = Some((*dst, addr.clone()));
            }
            OpKind::Load { addr, width, .. } => {
                let (base_vreg, _) = lea_base.as_ref()?;
                let Address::BaseOffset { base, offset, .. } = addr else {
                    return None;
                };
                if base != base_vreg || *offset != next_offset {
                    return None;
                }
                let elem_bytes = width.bytes();
                next_offset += i64::from(elem_bytes);
                total_bytes += elem_bytes;
            }
            OpKind::VLoad { .. } | OpKind::Store { .. } | OpKind::VStore { .. } => {
                return None;
            }
            _ => {}
        }
    }

    if total_bytes != expected_bytes {
        return None;
    }
    lea_base.map(|(_, addr)| addr)
}

fn extract_single_memory_address(
    span: &[SmirOp],
    is_store: bool,
    expected_bytes: u32,
) -> Option<Address> {
    let mut found: Option<Address> = None;
    for op in span {
        let candidate = match &op.kind {
            OpKind::Load { addr, width, .. } if !is_store && width.bytes() == expected_bytes => {
                Some(addr.clone())
            }
            OpKind::VLoad { addr, width, .. }
                if !is_store
                    && ((expected_bytes == 16 && *width == VecWidth::V128)
                        || (expected_bytes == 8 && *width == VecWidth::V64)) =>
            {
                Some(addr.clone())
            }
            OpKind::Store { addr, width, .. } if is_store && width.bytes() == expected_bytes => {
                Some(addr.clone())
            }
            OpKind::VStore { addr, width, .. }
                if is_store && expected_bytes == 16 && *width == VecWidth::V128 =>
            {
                Some(addr.clone())
            }
            OpKind::Load { .. }
            | OpKind::VLoad { .. }
            | OpKind::Store { .. }
            | OpKind::VStore { .. } => return None,
            _ => None,
        };
        if let Some(addr) = candidate {
            if found.is_some() {
                return None;
            }
            found = Some(addr);
        }
    }
    found
}

fn span_matches_reg_operand(span: &[SmirOp], encoding: &X86LegacySseMemoryEncoding) -> bool {
    match encoding.special {
        X86LegacySseMemorySpecial::GprDst => {
            let expected = encoding.reg_index;
            span.iter().any(|op| {
                op.kind.dests().into_iter().any(|reg| {
                    matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index() == Some(expected))
                })
            })
        }
        X86LegacySseMemorySpecial::FlagCompare | X86LegacySseMemorySpecial::PtestFlags => {
            let expected = VReg::Arch(ArchReg::X86(X86Reg::Xmm(encoding.reg_index)));
            span.iter()
                .any(|op| op.kind.source_vregs().contains(&expected))
        }
        X86LegacySseMemorySpecial::MmxDst => {
            let expected = VReg::Arch(ArchReg::X86(X86Reg::Mm(encoding.reg_index)));
            span.iter().any(|op| op.kind.dests().contains(&expected))
        }
        X86LegacySseMemorySpecial::Normal
        | X86LegacySseMemorySpecial::EnterMmx
        | X86LegacySseMemorySpecial::EstimateControl => {
            let expected = VReg::Arch(ArchReg::X86(X86Reg::Xmm(encoding.reg_index)));
            if encoding.is_store {
                span.iter()
                    .any(|op| op.kind.source_vregs().contains(&expected))
            } else {
                span.iter().any(|op| op.kind.dests().contains(&expected))
            }
        }
    }
}

/// Validate a contiguous legacy SSE memory-operand span starting at `index`.
pub(crate) fn x86_jit_legacy_sse_memory_sequence(
    block: &rax_smir::ir::SmirBlock,
    index: usize,
    allow_mem: bool,
    instruction_bytes: &HashMap<(BlockId, GuestAddr), X86InstructionBytes>,
    virtual_definitions: &HashMap<VReg, usize>,
    virtual_uses: &HashMap<VReg, usize>,
) -> Option<X86JitLegacySseMemorySequence> {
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
        .legacy_sse_memory_encoding()?;

    let mut end = index + 1;
    while block.ops.get(end).is_some_and(|op| op.guest_pc == guest_pc) {
        end += 1;
    }
    let mut span = &block.ops[index..end];
    if encoding.special.enters_mmx() {
        // The transition follows the operation, so neither a fault of the load
        // nor an exception of the conversion changes the x87 state.
        let (marker, operation) = span.split_last()?;
        if !is_enter_mmx_marker(marker) || operation.is_empty() {
            return None;
        }
        span = operation;
    }
    if span_is_trivial_direct_vmem(span) {
        return None;
    }
    if span
        .iter()
        .any(|op| op_is_forbidden_in_legacy_sse_span(op, &encoding))
    {
        return None;
    }

    let (has_align16_check, align_addr, body) = match &span[0].kind {
        OpKind::X86CheckAlignment {
            addr,
            alignment: 16,
        } if encoding.mem_size == 16 && span[0].x86_hint.is_none() => {
            (true, Some(addr.clone()), &span[1..])
        }
        OpKind::X86CheckAlignment { .. } => return None,
        _ => (false, None, span),
    };
    if body
        .iter()
        .any(|op| matches!(op.kind, OpKind::X86CheckAlignment { .. }))
    {
        return None;
    }

    let address = if encoding.is_packed_extend {
        extract_packed_extend_address(body, encoding.mem_size)?
    } else {
        extract_single_memory_address(body, encoding.is_store, encoding.mem_size)?
    };
    if let Some(align_addr) = align_addr {
        if align_addr != address {
            return None;
        }
    }
    if !x86_jit_mem_address_shape_valid(&address) {
        return None;
    }
    if !span_matches_reg_operand(body, &encoding) {
        return None;
    }
    if !local_virtual_counts_match(span, virtual_definitions, virtual_uses) {
        return None;
    }

    Some(X86JitLegacySseMemorySequence {
        consumed: end - index,
        has_align16_check,
        address,
        encoding,
    })
}
