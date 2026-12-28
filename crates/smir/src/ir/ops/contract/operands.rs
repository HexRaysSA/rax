//! Shared operand and lane constraints.

use super::*;

pub(super) fn scalar(width: &OpWidth) -> bool {
    *width != OpWidth::W128
}
pub(super) fn word(width: &OpWidth) -> bool {
    matches!(width, OpWidth::W16 | OpWidth::W32 | OpWidth::W64)
}
pub(super) fn wide(width: &OpWidth) -> bool {
    matches!(width, OpWidth::W32 | OpWidth::W64)
}

pub(super) fn source(src: &SrcOperand) -> bool {
    match src {
        SrcOperand::Shifted { amount, .. } => *amount < 64,
        SrcOperand::Extended { shift, .. } => *shift < 64,
        SrcOperand::Reg(_) | SrcOperand::Imm(_) | SrcOperand::Imm64(_) => true,
    }
}

pub(super) fn capacity(reg: VReg) -> u32 {
    match reg {
        VReg::Arch(ArchReg::X86(X86Reg::Mm(_))) => 8,
        VReg::Arch(ArchReg::Arm(ArmReg::V(_)) | ArchReg::X86(X86Reg::Xmm(_))) => 16,
        VReg::Arch(ArchReg::X86(X86Reg::Ymm(_))) => 32,
        VReg::Arch(ArchReg::X86(X86Reg::Zmm(_))) => 64,
        _ => 128,
    }
}

pub(super) fn vector(reg: VReg) -> bool {
    matches!(
        reg,
        VReg::Virtual(_)
            | VReg::Arch(
                ArchReg::Arm(ArmReg::V(_))
                    | ArchReg::X86(
                        X86Reg::Mm(_) | X86Reg::Xmm(_) | X86Reg::Ymm(_) | X86Reg::Zmm(_)
                    )
                    | ArchReg::Hexagon(HexagonReg::V(_) | HexagonReg::Q(_))
                    | ArchReg::RiscV(RiscVReg::V(_))
            )
    )
}

pub(super) fn float(reg: VReg) -> bool {
    vector(reg) || matches!(reg, VReg::Arch(ArchReg::RiscV(RiscVReg::F(_))))
}

pub(crate) fn integer(reg: VReg) -> bool {
    !reg.is_arch() || !vector(reg)
}

pub(super) fn mask_reg(reg: VReg) -> bool {
    matches!(
        reg,
        VReg::Virtual(_) | VReg::Arch(ArchReg::X86(X86Reg::K(0..=7)))
    )
}

pub(super) fn opmask(op: &X86OpmaskOp) -> bool {
    use X86OpmaskOp::*;
    let gpr = |r: VReg| {
        matches!(r, VReg::Virtual(_))
            || matches!(r,VReg::Arch(ArchReg::X86(reg)) if reg.gpr_index().is_some())
    };
    scalar(&op.width())
        && match op {
            MoveToMask { dst, src, .. } => {
                mask_reg(*dst)
                    && match src {
                        X86OpmaskMoveSource::Memory(addr) => address(addr),
                        X86OpmaskMoveSource::Gpr(reg) => gpr(*reg),
                        X86OpmaskMoveSource::Mask(reg) => mask_reg(*reg),
                    }
            }
            MoveFromMask { dst, src, .. } => {
                mask_reg(*src)
                    && match dst {
                        X86OpmaskMoveDestination::Memory(addr) => address(addr),
                        X86OpmaskMoveDestination::Gpr(reg) => gpr(*reg),
                    }
            }
            Not { dst, src, .. } | Shift { dst, src, .. } => mask_reg(*dst) && mask_reg(*src),
            Binary {
                dst, src1, src2, ..
            }
            | Unpack {
                dst, src1, src2, ..
            } => [*dst, *src1, *src2].into_iter().all(mask_reg),
            Test { src1, src2, .. } => mask_reg(*src1) && mask_reg(*src2),
        }
}

pub(crate) fn address(addr: &Address) -> bool {
    let inner = match addr {
        Address::X86Addr16(a) | Address::X86Addr32(a) => a.as_ref(),
        other => other,
    };
    let valid = match inner {
        Address::X86Addr16(_) | Address::X86Addr32(_) => false,
        Address::BaseIndexScale { scale, .. } => matches!(scale, 1 | 2 | 4 | 8),
        Address::SegmentRel { scale, segment, .. } => {
            matches!(scale, 1 | 2 | 4 | 8)
                && matches!(
                    segment,
                    VReg::Virtual(_)
                        | VReg::Arch(ArchReg::X86(
                            X86Reg::CsBase
                                | X86Reg::SsBase
                                | X86Reg::DsBase
                                | X86Reg::EsBase
                                | X86Reg::FsBase
                                | X86Reg::GsBase
                        ))
                )
        }
        Address::Direct(_)
        | Address::BaseOffset { .. }
        | Address::PcRel { .. }
        | Address::GpRel { .. }
        | Address::Absolute(_) => true,
    };
    valid && inner.registers().all(integer)
}

pub(super) fn scalar_source(src: &SrcOperand) -> bool {
    source(src) && src.register().is_none_or(integer)
}

pub(super) fn fits(lanes: u8, elem: VecElementType, bytes: u32) -> bool {
    lanes != 0 && u32::from(lanes) * elem.bytes() <= bytes
}

pub(super) fn packed_conversion(
    src: VReg,
    dst: VReg,
    mask: Option<VReg>,
    lanes: u8,
    from: VecElementType,
    to: VecElementType,
    src_width: VecWidth,
    dst_width: VecWidth,
) -> bool {
    vector(src)
        && vector(dst)
        && mask.is_none_or(mask_reg)
        && fits(lanes, from, src_width.bytes())
        && fits(lanes, to, dst_width.bytes())
}

pub(super) fn hvx_memory(op: &HvxMemoryOp) -> bool {
    integer(op.base)
        && op.pred.is_none_or(|(pred, _)| integer(pred))
        && match op.access {
            HvxAccess::Load { dst, merge, .. } => vector(dst) && vector(merge),
            HvxAccess::Store { src, mask } => {
                vector(src) && mask.is_none_or(|(reg, _)| vector(reg))
            }
        }
}

pub(super) fn hvx_indexed(op: &HvxIndexedOp) -> bool {
    let offsets = match op.offsets {
        HvxOffsets::Halfwords(reg) | HvxOffsets::Words(reg) => vector(reg),
        HvxOffsets::WideHalfwords { even, odd } => vector(even) && vector(odd),
    };
    integer(op.base)
        && integer(op.modifier)
        && offsets
        && op.mask.is_none_or(vector)
        && match op.access {
            HvxIndexedAccess::Gather { dst, valid } => vector(dst) && vector(valid) && dst != valid,
            HvxIndexedAccess::Scatter { data, .. } => vector(data),
        }
}

pub(super) fn x87_control(kind: X86X87ControlKind, addr: &Option<Address>) -> bool {
    use X86X87ControlKind::*;
    let memory = match kind {
        LoadControlWord | StoreControlWord | StoreStatusWord | LoadEnvironment(_)
        | StoreEnvironment(_) | RestoreState(_) | SaveState(_) => true,
        Init
        | ClearExceptions
        | EnterMmx
        | EmptyMmx
        | StoreStatusAx
        | Wait
        | NoOperation { .. } => false,
    };
    addr.is_some() == memory && addr.as_ref().is_none_or(address)
}

pub(super) fn x87_data(kind: X86X87DataKind, addr: &Option<Address>) -> bool {
    use X86X87DataKind::*;
    let memory = match kind {
        LoadExtended
        | LoadSingle
        | LoadDouble
        | LoadInt16
        | LoadInt32
        | LoadInt64
        | LoadBcd
        | StorePopExtended
        | StoreInteger { .. }
        | StoreFloat { .. }
        | StoreBcd => true,
        Multiply { source, .. } | AddSubtract { source, .. } | Divide { source, .. } => {
            source != X86X87ArithmeticSource::Register
        }
        Compare { source, pop, .. } => {
            if pop > 2 {
                return false;
            }
            source != X86X87CompareSource::Register
        }
        LoadRegister
        | StoreRegister
        | StorePopRegister
        | Exchange
        | Free
        | FreePop
        | ChangeSign
        | Absolute
        | DecrementTop
        | IncrementTop
        | LoadConstant(_)
        | ConditionalMove(_)
        | Examine
        | TestZero
        | RoundInteger
        | Extract
        | Scale
        | SquareRoot
        | Transcendental(_)
        | Remainder { .. } => false,
    };
    addr.is_some() == memory && addr.as_ref().is_none_or(address)
}
