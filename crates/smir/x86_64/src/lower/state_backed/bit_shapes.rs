//! Shapes of ANDN, BEXTR, BZHI, BLSx, TBM, ADX, PDEP and PEXT with a register
//! that the state block keeps.

use super::*;

pub(crate) fn x86_state_backed_gpr_and_not_candidate(op: &SmirOp) -> bool {
    let state_src2 =
        |src2: &SrcOperand| matches!(src2, SrcOperand::Reg(reg) if x86_state_backed_arch_gpr(reg));

    matches!(
        &op.kind,
        OpKind::AndNot {
            dst, src1, src2, ..
        } if x86_state_backed_arch_gpr(dst)
            || x86_state_backed_arch_gpr(src1)
            || state_src2(src2)
    )
}

pub(crate) fn x86_state_backed_gpr_and_not_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());
    let defined = FlagSet::CF
        .union(FlagSet::ZF)
        .union(FlagSet::SF)
        .union(FlagSet::OF);

    x86_state_backed_gpr_and_not_candidate(op)
        && op.x86_hint.is_none()
        && matches!(
            &op.kind,
            OpKind::AndNot {
                dst,
                src1,
                src2: SrcOperand::Reg(src2),
                width: OpWidth::W32 | OpWidth::W64,
                flags,
            } if arch_gpr(dst)
                && arch_gpr(src1)
                && arch_gpr(src2)
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(defined))
        )
}

pub(crate) fn x86_state_backed_gpr_bextr_bzhi_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Bextr {
            dst, src, control, ..
        } if x86_state_backed_arch_gpr(dst)
            || x86_state_backed_arch_gpr(src)
            || x86_state_backed_arch_gpr(control)
    ) || matches!(
        &op.kind,
        OpKind::Bzhi {
            dst, src, index, ..
        } if x86_state_backed_arch_gpr(dst)
            || x86_state_backed_arch_gpr(src)
            || x86_state_backed_arch_gpr(index)
    )
}

pub(crate) fn x86_state_backed_gpr_bextr_bzhi_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());
    let bextr_flags = FlagSet::CF.union(FlagSet::ZF).union(FlagSet::OF);
    let bzhi_flags = FlagSet::CF
        .union(FlagSet::ZF)
        .union(FlagSet::SF)
        .union(FlagSet::OF);

    if !x86_state_backed_gpr_bextr_bzhi_candidate(op) || op.x86_hint.is_some() {
        return false;
    }

    match &op.kind {
        OpKind::Bextr {
            dst,
            src,
            control,
            width: OpWidth::W32 | OpWidth::W64,
            flags,
        } => {
            arch_gpr(dst)
                && arch_gpr(src)
                && (arch_gpr(control) || matches!(control, VReg::Imm(_)))
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(bextr_flags))
        }
        OpKind::Bzhi {
            dst,
            src,
            index,
            width: OpWidth::W32 | OpWidth::W64,
            flags,
        } => {
            arch_gpr(dst)
                && arch_gpr(src)
                && arch_gpr(index)
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(bzhi_flags))
        }
        _ => false,
    }
}

pub(crate) fn x86_state_backed_gpr_bls_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::X86Bls { dst, src, .. }
            if x86_state_backed_arch_gpr(dst) || x86_state_backed_arch_gpr(src)
    )
}

pub(crate) fn x86_state_backed_gpr_bls_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());
    let defined = FlagSet::CF
        .union(FlagSet::ZF)
        .union(FlagSet::SF)
        .union(FlagSet::OF);

    x86_state_backed_gpr_bls_candidate(op)
        && op.x86_hint.is_none()
        && matches!(
            &op.kind,
            OpKind::X86Bls {
                dst,
                src,
                width: OpWidth::W32 | OpWidth::W64,
                flags,
                ..
            } if arch_gpr(dst)
                && arch_gpr(src)
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(defined))
        )
}

pub(crate) fn x86_state_backed_gpr_tbm_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::X86Tbm { dst, src, .. }
            if x86_state_backed_arch_gpr(dst) || x86_state_backed_arch_gpr(src)
    )
}

pub(crate) fn x86_state_backed_gpr_tbm_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());
    let defined = FlagSet::CF
        .union(FlagSet::ZF)
        .union(FlagSet::SF)
        .union(FlagSet::OF);

    x86_state_backed_gpr_tbm_candidate(op)
        && op.x86_hint.is_none()
        && matches!(
            &op.kind,
            OpKind::X86Tbm {
                dst,
                src,
                width: OpWidth::W32 | OpWidth::W64,
                flags,
                ..
            } if arch_gpr(dst)
                && arch_gpr(src)
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(defined))
        )
}

pub(crate) fn x86_state_backed_gpr_adx_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::X86Adx {
            dst, src1, src2, ..
        } if x86_state_backed_arch_gpr(dst)
            || x86_state_backed_arch_gpr(src1)
            || x86_state_backed_arch_gpr(src2)
    )
}

pub(crate) fn x86_state_backed_gpr_adx_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());

    let OpKind::X86Adx {
        dst,
        src1,
        src2,
        width: OpWidth::W32 | OpWidth::W64,
        kind,
        flags,
    } = &op.kind
    else {
        return false;
    };
    let output = match kind {
        X86AdxKind::Adcx => FlagSet::CF,
        X86AdxKind::Adox => FlagSet::OF,
    };

    x86_state_backed_gpr_adx_candidate(op)
        && op.x86_hint.is_none()
        && arch_gpr(dst)
        && arch_gpr(src1)
        && arch_gpr(src2)
        && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(output))
}

pub(crate) fn x86_state_backed_gpr_pdep_pext_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Pdep {
            dst, src, mask, ..
        }
        | OpKind::Pext {
            dst, src, mask, ..
        } if x86_state_backed_arch_gpr(dst)
            || x86_state_backed_arch_gpr(src)
            || x86_state_backed_arch_gpr(mask)
    )
}

pub(crate) fn x86_state_backed_gpr_pdep_pext_valid(op: &SmirOp) -> bool {
    let arch_gpr =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some());

    x86_state_backed_gpr_pdep_pext_candidate(op)
        && op.x86_hint.is_none()
        && matches!(
            &op.kind,
            OpKind::Pdep {
                dst,
                src,
                mask,
                width: OpWidth::W32 | OpWidth::W64,
            }
            | OpKind::Pext {
                dst,
                src,
                mask,
                width: OpWidth::W32 | OpWidth::W64,
            } if arch_gpr(dst) && arch_gpr(src) && arch_gpr(mask)
        )
}
