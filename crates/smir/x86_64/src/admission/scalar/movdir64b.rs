//! Native admission for legacy (`66 0F 38 F8`) and APX (`EVEX MAP4 0xF8`)
//! `MOVDIR64B` transfers.
//!
//! `MOVDIR64B` lifts to:
//!   `[X86RequireApx]` (APX only, lowered independently before this 3-op tail)
//!   `X86CheckAlignment { addr: dst, alignment: 64 }`
//!   `VLoad { dst: tmp, addr: src, width: VecWidth::V512 }`
//!   `VStore { src: tmp, addr: dst, width: VecWidth::V512 }`
//!
//! Code with segment bases checks the destination offset and stores to that
//! offset behind the base of ES.
//!
//! Recognizing the 3-op transfer tail lets the JIT lower `MOVDIR64B` through
//! `X86CheckAlignment(64)` + `vec_load_fn(scratch)` + `vec_store_fn(scratch)`
//! on EVERY x86-64 host with zero AVX-512 requirement and zero virtual register
//! materialization.

use std::collections::HashMap;

use rax_smir::ir::SmirBlock;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{Address, ArchReg, VReg, VecWidth, X86Reg};

/// Validated 3-op `MOVDIR64B` transfer tail.
pub(crate) struct X86JitMovdir64b<'a> {
    pub(crate) consumed: usize,
    pub(crate) guest_pc: u64,
    pub(crate) src_addr: &'a Address,
    pub(crate) dst_addr: &'a Address,
}

/// Whether `checked` is `destination` or its offset behind the base of ES.
fn is_destination_offset(checked: &Address, destination: &Address) -> bool {
    let offset = |address: &Address| match *address {
        Address::SegmentRel {
            segment: VReg::Arch(ArchReg::X86(X86Reg::EsBase)),
            base: Some(base),
            index: None,
            disp: 0,
            ..
        } => Some(Address::Direct(base)),
        _ => None,
    };
    checked == destination
        || match (checked, destination) {
            (Address::X86Addr16(checked), Address::X86Addr16(destination))
            | (Address::X86Addr32(checked), Address::X86Addr32(destination)) => {
                offset(destination).as_ref() == Some(&**checked)
            }
            _ => false,
        }
}

/// Recognize the exact 3-op `MOVDIR64B` transfer tail starting at `index`.
pub(crate) fn x86_jit_movdir64b_sequence<'a>(
    block: &'a SmirBlock,
    index: usize,
    allow_mem: bool,
    virtual_definitions: &HashMap<VReg, usize>,
    virtual_uses: &HashMap<VReg, usize>,
) -> Option<X86JitMovdir64b<'a>> {
    if !allow_mem {
        return None;
    }
    let align_op = block.ops.get(index)?;
    let load_op = block.ops.get(index + 1)?;
    let store_op = block.ops.get(index + 2)?;
    if align_op.guest_pc != load_op.guest_pc || load_op.guest_pc != store_op.guest_pc {
        return None;
    }
    if align_op.x86_hint.is_some() || load_op.x86_hint.is_some() || store_op.x86_hint.is_some() {
        return None;
    }

    let OpKind::X86CheckAlignment {
        addr: checked_dst,
        alignment: 64,
    } = &align_op.kind
    else {
        return None;
    };
    let OpKind::VLoad {
        dst: tmp @ VReg::Virtual(_),
        addr: src_addr,
        width: VecWidth::V512,
    } = &load_op.kind
    else {
        return None;
    };
    let OpKind::VStore {
        src: stored,
        addr: dst_addr,
        width: VecWidth::V512,
    } = &store_op.kind
    else {
        return None;
    };
    if stored != tmp || !is_destination_offset(checked_dst, dst_addr) {
        return None;
    }
    if virtual_definitions.get(tmp) != Some(&1) || virtual_uses.get(tmp) != Some(&1) {
        return None;
    }
    if !super::x86_jit_mem_address_shape_valid(src_addr)
        || !super::x86_jit_mem_address_shape_valid(dst_addr)
    {
        return None;
    }

    Some(X86JitMovdir64b {
        consumed: 3,
        guest_pc: align_op.guest_pc,
        src_addr,
        dst_addr,
    })
}

pub(crate) fn x86_jit_movdir64b_sequence_len(
    block: &SmirBlock,
    index: usize,
    allow_mem: bool,
    virtual_definitions: &HashMap<VReg, usize>,
    virtual_uses: &HashMap<VReg, usize>,
) -> Option<usize> {
    x86_jit_movdir64b_sequence(block, index, allow_mem, virtual_definitions, virtual_uses)
        .map(|seq| seq.consumed)
}
