//! Bit scans, counts, shifts, carry chains and multiplication.

use super::super::x86_aarch64_legacy_gpr;

pub fn x86_bit_scan_shape_valid(op: &crate::ir::ops::OpKind) -> bool {
    use crate::ir::flags::{FlagSet, FlagUpdate};
    use crate::ir::ops::OpKind;
    use crate::ir::types::{ArchReg, OpWidth, VReg, X86Reg};

    let native_gpr = |reg: &VReg| {
        matches!(
            reg,
            VReg::Arch(ArchReg::X86(
                X86Reg::Rax
                    | X86Reg::Rcx
                    | X86Reg::Rdx
                    | X86Reg::Rbx
                    | X86Reg::Rsi
                    | X86Reg::Rdi
                    | X86Reg::R8
                    | X86Reg::R9
                    | X86Reg::R10
                    | X86Reg::R11
                    | X86Reg::R12
                    | X86Reg::R13
                    | X86Reg::R14
                    | X86Reg::R15
            ))
        )
    };

    matches!(
        op,
        OpKind::Bsf {
            dst,
            src,
            width: OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
            flags: FlagUpdate::None | FlagUpdate::Specific(FlagSet::ZF),
        } | OpKind::Bsr {
            dst,
            src,
            width: OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
            flags: FlagUpdate::None | FlagUpdate::Specific(FlagSet::ZF),
        } if native_gpr(dst) && native_gpr(src)
    )
}

pub fn x86_bit_test_shape_valid(op: &crate::ir::ops::OpKind) -> bool {
    use crate::ir::ops::OpKind;
    use crate::ir::types::{ArchReg, OpWidth, SrcOperand, VReg, X86Reg};

    let native_gpr = |reg: &VReg| {
        matches!(
            reg,
            VReg::Arch(ArchReg::X86(
                X86Reg::Rax
                    | X86Reg::Rcx
                    | X86Reg::Rdx
                    | X86Reg::Rbx
                    | X86Reg::Rsi
                    | X86Reg::Rdi
                    | X86Reg::R8
                    | X86Reg::R9
                    | X86Reg::R10
                    | X86Reg::R11
                    | X86Reg::R12
                    | X86Reg::R13
                    | X86Reg::R14
                    | X86Reg::R15
            ))
        )
    };
    let index_valid = |index: &SrcOperand| {
        matches!(index, SrcOperand::Imm(_) | SrcOperand::Imm64(_))
            || matches!(index, SrcOperand::Reg(reg) if native_gpr(reg))
    };
    let width_valid = |width: &OpWidth| matches!(width, OpWidth::W16 | OpWidth::W32 | OpWidth::W64);

    match op {
        OpKind::Bt { src, index, width } => {
            native_gpr(src) && index_valid(index) && width_valid(width)
        }
        OpKind::Bts {
            dst,
            src,
            index,
            width,
        }
        | OpKind::Btr {
            dst,
            src,
            index,
            width,
        }
        | OpKind::Btc {
            dst,
            src,
            index,
            width,
        } => dst == src && native_gpr(dst) && index_valid(index) && width_valid(width),
        _ => false,
    }
}

pub fn x86_bmi_shape_valid(op: &crate::ir::ops::OpKind) -> bool {
    use crate::ir::flags::{FlagSet, FlagUpdate};
    use crate::ir::ops::OpKind;
    use crate::ir::types::{ArchReg, OpWidth, SrcOperand, VReg, X86Reg};

    let native_gpr = |reg: &VReg| {
        matches!(
            reg,
            VReg::Arch(ArchReg::X86(
                X86Reg::Rax
                    | X86Reg::Rcx
                    | X86Reg::Rdx
                    | X86Reg::Rbx
                    | X86Reg::Rsi
                    | X86Reg::Rdi
                    | X86Reg::R8
                    | X86Reg::R9
                    | X86Reg::R10
                    | X86Reg::R11
                    | X86Reg::R12
                    | X86Reg::R13
                    | X86Reg::R14
                    | X86Reg::R15
            ))
        )
    };
    let andn_flags = FlagSet::CF
        .union(FlagSet::ZF)
        .union(FlagSet::SF)
        .union(FlagSet::OF);
    let bextr_flags = FlagSet::CF.union(FlagSet::ZF).union(FlagSet::OF);
    let bzhi_flags = FlagSet::CF
        .union(FlagSet::ZF)
        .union(FlagSet::SF)
        .union(FlagSet::OF);

    match op {
        OpKind::AndNot {
            dst,
            src1,
            src2: SrcOperand::Reg(src2),
            width: OpWidth::W32 | OpWidth::W64,
            flags,
        } => {
            native_gpr(dst)
                && native_gpr(src1)
                && native_gpr(src2)
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(andn_flags))
        }
        OpKind::Bextr {
            dst,
            src,
            control,
            width: OpWidth::W32 | OpWidth::W64,
            flags,
        } => {
            native_gpr(dst)
                && native_gpr(src)
                && (native_gpr(control) || matches!(control, VReg::Imm(_)))
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(bextr_flags))
        }
        OpKind::Bzhi {
            dst,
            src,
            index,
            width: OpWidth::W32 | OpWidth::W64,
            flags,
        } => {
            native_gpr(dst)
                && native_gpr(src)
                && native_gpr(index)
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(bzhi_flags))
        }
        OpKind::X86Bls {
            dst,
            src,
            width: OpWidth::W32 | OpWidth::W64,
            flags,
            ..
        } => {
            native_gpr(dst)
                && native_gpr(src)
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(andn_flags))
        }
        OpKind::X86Tbm {
            dst,
            src,
            width: OpWidth::W32 | OpWidth::W64,
            flags,
            ..
        } => {
            native_gpr(dst)
                && native_gpr(src)
                && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(andn_flags))
        }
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
        } => native_gpr(dst) && native_gpr(src) && native_gpr(mask),
        _ => false,
    }
}

pub fn x86_adx_shape_valid(op: &crate::ir::ops::OpKind) -> bool {
    use crate::ir::flags::{FlagSet, FlagUpdate};
    use crate::ir::ops::{OpKind, X86AdxKind};
    use crate::ir::types::{ArchReg, OpWidth, VReg, X86Reg};

    let native_gpr = |reg: &VReg| {
        matches!(
            reg,
            VReg::Arch(ArchReg::X86(
                X86Reg::Rax
                    | X86Reg::Rcx
                    | X86Reg::Rdx
                    | X86Reg::Rbx
                    | X86Reg::Rsi
                    | X86Reg::Rdi
                    | X86Reg::R8
                    | X86Reg::R9
                    | X86Reg::R10
                    | X86Reg::R11
                    | X86Reg::R12
                    | X86Reg::R13
                    | X86Reg::R14
                    | X86Reg::R15
            ))
        )
    };

    let OpKind::X86Adx {
        dst,
        src1,
        src2,
        width: OpWidth::W32 | OpWidth::W64,
        kind,
        flags,
    } = op
    else {
        return false;
    };
    let output = match kind {
        X86AdxKind::Adcx => FlagSet::CF,
        X86AdxKind::Adox => FlagSet::OF,
    };

    native_gpr(dst)
        && native_gpr(src1)
        && native_gpr(src2)
        && (*flags == FlagUpdate::None || *flags == FlagUpdate::Specific(output))
}

pub fn x86_count_shape_valid(op: &crate::ir::ops::OpKind) -> bool {
    use crate::ir::flags::FlagSet;
    use crate::ir::ops::{OpKind, X86CountKind};
    use crate::ir::types::{ArchReg, OpWidth, VReg, X86Reg};

    let native_gpr = |reg: &VReg| {
        matches!(
            reg,
            VReg::Arch(ArchReg::X86(
                X86Reg::Rax
                    | X86Reg::Rcx
                    | X86Reg::Rdx
                    | X86Reg::Rbx
                    | X86Reg::Rsi
                    | X86Reg::Rdi
                    | X86Reg::R8
                    | X86Reg::R9
                    | X86Reg::R10
                    | X86Reg::R11
                    | X86Reg::R12
                    | X86Reg::R13
                    | X86Reg::R14
                    | X86Reg::R15
            ))
        )
    };

    let (dst, src, width, flags_valid) = match op {
        OpKind::Clz { dst, src, width }
        | OpKind::Ctz { dst, src, width }
        | OpKind::Popcnt { dst, src, width } => (dst, src, width, true),
        OpKind::X86Count {
            dst,
            src,
            width,
            kind,
            flags,
        } => {
            let architecturally_defined = match kind {
                X86CountKind::Popcnt => FlagSet::ALL_X86,
                X86CountKind::Tzcnt | X86CountKind::Lzcnt => FlagSet::CF.union(FlagSet::ZF),
            };
            (
                dst,
                src,
                width,
                flags
                    .as_set()
                    .difference(architecturally_defined)
                    .is_empty(),
            )
        }
        _ => return false,
    };

    matches!(width, OpWidth::W16 | OpWidth::W32 | OpWidth::W64)
        && native_gpr(dst)
        && native_gpr(src)
        && flags_valid
}

pub fn x86_word_full_mul_shape_valid(
    op: &crate::ir::ops::OpKind,
    allow_flag_updates: bool,
) -> bool {
    use crate::ir::flags::FlagUpdate;
    use crate::ir::ops::OpKind;
    use crate::ir::types::{ArchReg, OpWidth, SrcOperand, VReg, X86Reg};

    matches!(
        op,
        OpKind::MulU {
            dst_lo: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
            dst_hi: Some(VReg::Arch(ArchReg::X86(X86Reg::Rdx))),
            src1: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
            src2: SrcOperand::Reg(src2),
            width: OpWidth::W16,
            flags,
        }
            | OpKind::MulS {
                dst_lo: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
                dst_hi: Some(VReg::Arch(ArchReg::X86(X86Reg::Rdx))),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
                src2: SrcOperand::Reg(src2),
                width: OpWidth::W16,
                flags,
            } if x86_aarch64_legacy_gpr(src2)
                && matches!(flags, FlagUpdate::None | FlagUpdate::All)
                && (allow_flag_updates || *flags == FlagUpdate::None)
    )
}

pub fn x86_ndd_double_shift_shape_valid(op: &crate::ir::ops::OpKind) -> bool {
    use crate::ir::flags::FlagUpdate;
    use crate::ir::ops::OpKind;
    use crate::ir::types::{ArchReg, OpWidth, SrcOperand, VReg, X86Reg};
    let OpKind::X86NddDoubleShift {
        dst,
        base,
        fill,
        amount,
        width,
        flags,
        ..
    } = op
    else {
        return false;
    };
    let native_gpr = |reg: &VReg| {
        matches!(
            reg,
            VReg::Arch(ArchReg::X86(
                X86Reg::Rax
                    | X86Reg::Rcx
                    | X86Reg::Rdx
                    | X86Reg::Rbx
                    | X86Reg::Rsi
                    | X86Reg::Rdi
                    | X86Reg::R8
                    | X86Reg::R9
                    | X86Reg::R10
                    | X86Reg::R11
                    | X86Reg::R12
                    | X86Reg::R13
                    | X86Reg::R14
                    | X86Reg::R15
            ))
        )
    };
    native_gpr(dst)
        && native_gpr(base)
        && native_gpr(fill)
        && matches!(width, OpWidth::W16 | OpWidth::W32 | OpWidth::W64)
        && matches!(flags, FlagUpdate::None | FlagUpdate::All)
        && matches!(
            amount,
            SrcOperand::Imm(_) | SrcOperand::Reg(VReg::Arch(ArchReg::X86(X86Reg::Rcx)))
        )
}
