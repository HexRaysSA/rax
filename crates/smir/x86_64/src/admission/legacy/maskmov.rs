//! Admission of the lifted MASKMOVQ, MASKMOVDQU and VMASKMOVDQU sequences.

use std::collections::HashMap;

use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{
    Address, ArchReg, BlockId, DispSize, MemWidth, OpWidth, SignExtend, SrcOperand, VReg,
    VecElementType, X86Reg,
};
use rax_smir::ir::{SmirBlock, SmirFunction};

const RDI: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rdi));

/// Operands of the byte stores of one MASKMOVQ, MASKMOVDQU or VMASKMOVDQU.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct X86MaskedByteStores {
    /// Operations of the instruction. The last one of MASKMOVQ is the marker of
    /// the MMX state.
    pub(crate) consumed: usize,
    pub(crate) lanes: u8,
    pub(crate) data_index: u8,
    pub(crate) mask_index: u8,
    /// Address of byte 0. Its offset is RDI.
    pub(crate) address: Address,
}

impl X86MaskedByteStores {
    /// Address of byte `lane`. An offset with an address size wraps in front of
    /// the segment base.
    pub(crate) fn lane_address(&self, lane: u8) -> Address {
        fn displaced(address: &Address, bytes: i64) -> Address {
            let mut address = address.clone();
            match &mut address {
                Address::BaseOffset { offset, .. } => *offset += bytes,
                Address::SegmentRel { disp, .. } => *disp += bytes,
                Address::X86Addr16(inner) | Address::X86Addr32(inner) => {
                    **inner = displaced(inner, bytes);
                }
                _ => unreachable!("the matcher accepts no other address"),
            }
            address
        }
        displaced(&self.address, lane.into())
    }
}

/// Address of byte 0, from the lifted address of a byte `displacement` above
/// `base`. With `wrapped`, `base` is an offset that has wrapped at 32 bits.
fn first_byte_address(
    address: &Address,
    base: VReg,
    displacement: i64,
    wrapped: bool,
) -> Option<Address> {
    let first = |address: &Address, any_segment: bool| match address {
        Address::BaseOffset {
            base: lane_base,
            offset,
            disp_size: DispSize::Auto,
        } if *lane_base == base && *offset == displacement => Some(Address::base_off(RDI, 0)),
        Address::SegmentRel {
            segment: segment @ VReg::Arch(ArchReg::X86(register)),
            base: Some(lane_base),
            index: None,
            scale: 1,
            disp,
        } if *lane_base == base
            && *disp == displacement
            && (matches!(register, X86Reg::FsBase | X86Reg::GsBase)
                || any_segment
                    && matches!(
                        register,
                        X86Reg::CsBase | X86Reg::DsBase | X86Reg::EsBase | X86Reg::SsBase
                    )) =>
        {
            Some(Address::SegmentRel {
                segment: *segment,
                base: Some(RDI),
                index: None,
                scale: 1,
                disp: 0,
            })
        }
        _ => None,
    };
    match address {
        Address::X86Addr16(inner) if !wrapped => {
            Some(Address::X86Addr16(Box::new(first(inner, true)?)))
        }
        Address::X86Addr32(inner) if !wrapped => {
            Some(Address::X86Addr32(Box::new(first(inner, true)?)))
        }
        _ if wrapped => Some(Address::X86Addr32(Box::new(first(address, false)?))),
        _ => first(address, false),
    }
}

/// Match the expansion of `lanes` conditional byte stores from `index` onwards,
/// without the MMX marker. `vector_index` returns the number of a register of
/// the instruction.
///
/// Each temporary has one definition and one use, and each address and mask test
/// has the form of the lifter. A flat 32-bit offset has explicit additions that
/// wrap. An offset of segmented or 16-bit code wraps in the address of each
/// byte.
pub(super) fn x86_masked_byte_stores(
    block: &SmirBlock,
    index: usize,
    lanes: u8,
    vector_index: impl Fn(VReg) -> Option<u8>,
    virtual_definitions: &HashMap<VReg, usize>,
    virtual_uses: &HashMap<VReg, usize>,
) -> Option<X86MaskedByteStores> {
    let first = block.ops.get(index)?;
    let guest_pc = first.guest_pc;
    let of_instruction = |op: &SmirOp| op.guest_pc == guest_pc && op.x86_hint.is_none();
    let is_temporary = |register: &VReg, uses: usize| {
        virtual_definitions.get(register) == Some(&1) && virtual_uses.get(register) == Some(&uses)
    };
    let extracted = |op: &SmirOp, lane: u8| match &op.kind {
        OpKind::VExtractLane {
            dst: byte @ VReg::Virtual(_),
            vec,
            lane: actual,
            elem: VecElementType::I8,
            sign: SignExtend::Zero,
        } if *actual == lane => Some((*byte, vector_index(*vec)?)),
        _ => None,
    };

    let truncated = match &first.kind {
        OpKind::And {
            dst: truncated @ VReg::Virtual(_),
            src1: RDI,
            src2: SrcOperand::Imm(0xFFFF_FFFF),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        } if first.x86_hint.is_none() && is_temporary(truncated, lanes.into()) => Some(*truncated),
        _ => None,
    };

    let mut operands: Option<(u8, u8, Address)> = None;
    let mut cursor = index + usize::from(truncated.is_some());
    for lane in 0..lanes {
        let (lane_base, displacement) = match truncated {
            None => (RDI, i64::from(lane)),
            Some(truncated) if lane == 0 => (truncated, 0),
            Some(truncated) => {
                let wrap = block.ops.get(cursor).filter(|op| of_instruction(op))?;
                let OpKind::Add {
                    dst: wrapped @ VReg::Virtual(_),
                    src1,
                    src2: SrcOperand::Imm(offset),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                } = &wrap.kind
                else {
                    return None;
                };
                if *src1 != truncated || *offset != i64::from(lane) || !is_temporary(wrapped, 1) {
                    return None;
                }
                cursor += 1;
                (*wrapped, 0)
            }
        };

        let ops = block.ops.get(cursor..cursor + 4)?;
        if !ops.iter().all(of_instruction) {
            return None;
        }
        let (mask_byte, mask_index) = extracted(&ops[0], lane)?;
        let active = match &ops[1].kind {
            OpKind::Shr {
                dst: active @ VReg::Virtual(_),
                src,
                amount: SrcOperand::Imm(7),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            } if *src == mask_byte => *active,
            _ => return None,
        };
        let (data_byte, data_index) = extracted(&ops[2], lane)?;
        let address = match &ops[3].kind {
            OpKind::PredStore {
                src: SrcOperand::Reg(src),
                cond,
                addr,
                width: MemWidth::B1,
            } if *src == data_byte && *cond == active => {
                first_byte_address(addr, lane_base, displacement, truncated.is_some())?
            }
            _ => return None,
        };
        if ![mask_byte, active, data_byte]
            .iter()
            .all(|register| is_temporary(register, 1))
        {
            return None;
        }

        let lane_operands = (data_index, mask_index, address);
        match &operands {
            None => operands = Some(lane_operands),
            Some(first) if *first == lane_operands => {}
            Some(_) => return None,
        }
        cursor += 4;
    }

    let (data_index, mask_index, address) = operands?;
    Some(X86MaskedByteStores {
        consumed: cursor - index,
        lanes,
        data_index,
        mask_index,
        address,
    })
}

/// Match the sixteen conditional byte stores of MASKMOVDQU or VMASKMOVDQU.
pub(crate) fn x86_jit_maskmovdqu_sequence(
    block: &SmirBlock,
    index: usize,
    allow_mem: bool,
    virtual_definitions: &HashMap<VReg, usize>,
    virtual_uses: &HashMap<VReg, usize>,
) -> Option<X86MaskedByteStores> {
    if !allow_mem {
        return None;
    }
    let xmm_index = |register| match register {
        VReg::Arch(ArchReg::X86(X86Reg::Xmm(index @ 0..=15))) => Some(index),
        _ => None,
    };
    x86_masked_byte_stores(
        block,
        index,
        16,
        xmm_index,
        virtual_definitions,
        virtual_uses,
    )
}

pub(crate) fn x86_jit_maskmovdqu_sequence_len(
    block: &SmirBlock,
    index: usize,
    allow_mem: bool,
    virtual_definitions: &HashMap<VReg, usize>,
    virtual_uses: &HashMap<VReg, usize>,
) -> Option<usize> {
    x86_jit_maskmovdqu_sequence(block, index, allow_mem, virtual_definitions, virtual_uses)
        .map(|sequence| sequence.consumed)
}

/// Whether a region needs low XMM source state copied into `GuestRegs` even
/// though it has no independently admitted native vector operation.
pub(crate) fn uses_x86_maskmovdqu_state_excluding(
    function: &SmirFunction,
    excluded: &HashMap<BlockId, u64>,
) -> bool {
    function
        .blocks
        .iter()
        .filter(|block| !excluded.contains_key(&block.id))
        .any(|block| {
            let mut definitions = HashMap::new();
            let mut uses = HashMap::new();
            for op in &block.ops {
                for reg in op.kind.dests() {
                    if matches!(reg, VReg::Virtual(_)) {
                        *definitions.entry(reg).or_insert(0usize) += 1;
                    }
                }
                for reg in op.kind.source_vregs() {
                    if matches!(reg, VReg::Virtual(_)) {
                        *uses.entry(reg).or_insert(0usize) += 1;
                    }
                }
            }
            (0..block.ops.len()).any(|index| {
                x86_jit_maskmovdqu_sequence_len(block, index, true, &definitions, &uses).is_some()
            })
        })
}

/// Whether a region needs XMM/ZMM slots copied through `GuestRegs` without
/// activating the AVX-512 native-vector trampoline. This includes read-only
/// MASKMOVDQU snapshots and state-backed SSE4A operations that commit their
/// low destination qword directly in the marshalled file.
pub fn uses_x86_xmm_state_excluding(
    function: &SmirFunction,
    excluded: &HashMap<BlockId, u64>,
) -> bool {
    uses_x86_maskmovdqu_state_excluding(function, excluded)
        || super::uses_x86_xop_state_excluding(function, excluded)
        || super::uses_x86_vbit_select_state_excluding(function, excluded)
        || super::uses_x86_state_vcmp_excluding(function, excluded)
        || function
            .blocks
            .iter()
            .filter(|block| !excluded.contains_key(&block.id))
            .flat_map(|block| &block.ops)
            .any(crate::lower::x86_mmx_xmm_transfer_shape_valid)
        || function
            .blocks
            .iter()
            .filter(|block| !excluded.contains_key(&block.id))
            .flat_map(|block| &block.ops)
            .any(|op| {
                crate::lower::x86_sse4a_bitfield_shape_valid(op)
                    || crate::lower::x86_sse4a_movnt_store_shape_valid(op)
                    || crate::lower::x86_xsave_family_shape_valid(op)
                    || matches!(op.kind, OpKind::X86XGetBv { .. })
            })
}

/// Operations that reach the x86 MMU helper path after exact sequence gates.
pub fn x86_jit_op_uses_mem_helper(op: &OpKind) -> bool {
    matches!(
        op,
        OpKind::Load { .. }
            | OpKind::PredLoad { .. }
            | OpKind::Store { .. }
            | OpKind::VLoad { .. }
            | OpKind::VStore { .. }
            | OpKind::PredStore { .. }
            | OpKind::X86LoadMxcsr { .. }
            | OpKind::X86StoreMxcsr { .. }
            | OpKind::X86Sse4aMovntStore { .. }
            | OpKind::X86CacheControl {
                kind: rax_smir::ir::ops::X86CacheControlKind::Clflush
                    | rax_smir::ir::ops::X86CacheControlKind::Clflushopt
                    | rax_smir::ir::ops::X86CacheControlKind::Clwb,
                ..
            }
            | OpKind::X86Cmpxchg8b16b { .. }
            | OpKind::X86FxSave { .. }
            | OpKind::X86FxRstor { .. }
            | OpKind::X86XSave { .. }
            | OpKind::X86XRstor { .. }
            | OpKind::X86X87Control { addr: Some(_), .. }
            | OpKind::X86X87Data { addr: Some(_), .. }
            | OpKind::X86String { .. }
            | OpKind::X86DescriptorTableStore(..)
            | OpKind::X86DescriptorTableLoad(..)
            | OpKind::X86Invpcid(..)
            | OpKind::X86SystemSelectorLoad(..)
            | OpKind::X86SelectorVerify(..)
            | OpKind::X86SelectorQuery(..)
            | OpKind::X86FarJump(..)
            | OpKind::X86FarCall(..)
            | OpKind::X86FarReturn(..)
            | OpKind::X86Enter(..)
            | OpKind::X86Leave(..)
            | OpKind::X86StackFlags(..)
            | OpKind::X86SystemSelectorStore(rax_smir::ir::ops::X86SystemSelectorStoreOp {
                target: rax_smir::ir::ops::X86SystemSelectorTarget::Memory { .. }
                    | rax_smir::ir::ops::X86SystemSelectorTarget::Stack { .. },
                ..
            },)
    ) || matches!(
        op,
        OpKind::X86Opmask(opmask) if opmask.reads_memory() || opmask.writes_memory()
    )
}
