//! Floating-point status/trap side-effect classification.

use super::{OpKind, X86SatFpFormat, x86_sat_fp_to_int_controls, x86_sat_fp_to_int_widths};
use crate::ir::types::{FpRoundMode, OpWidth, VecElementType, VecUnaryOp, X86FpBinaryOp};

impl OpKind {
    /// Even a class test or library FMA can cause a post-commit trap
    /// through a sticky flag already present at packet entry.
    pub fn is_hexagon_fp(&self) -> bool {
        matches!(
            self,
            OpKind::HexFp { .. }
                | OpKind::HexFp3 { .. }
                | OpKind::HexFpDf { .. }
                | OpKind::HexFpRecip { .. }
                | OpKind::HexFpScFma { .. }
        )
    }

    /// These forms read the current USR and may set sticky IEEE flags.
    /// Classification, the exact denormal fixup and library FMA leave it alone.
    pub(crate) fn updates_hexagon_fp_status(&self) -> bool {
        use super::{HexDfOp, HexFpOp};
        match self {
            OpKind::HexFp { op, .. } => !matches!(op, HexFpOp::SfClass | HexFpOp::DfClass),
            OpKind::HexFp3 { lib, .. } => !lib,
            OpKind::HexFpRecip { .. } | OpKind::HexFpScFma { .. } => true,
            OpKind::HexFpDf { op, .. } => *op == HexDfOp::DfMpyHh,
            _ => false,
        }
    }

    /// Generic floating-point operations, which the Arm lifters use. Each of
    /// them can set a cumulative exception bit of `FPSR`. Copies, sign changes
    /// and x86 estimates cannot.
    fn accumulates_fp_exceptions(&self) -> bool {
        match self {
            OpKind::FAdd { .. }
            | OpKind::FSub { .. }
            | OpKind::FMul { .. }
            | OpKind::FDiv { .. }
            | OpKind::FFma { .. }
            | OpKind::FSqrt { .. }
            | OpKind::FMin { .. }
            | OpKind::FMax { .. }
            | OpKind::FCmp { .. }
            | OpKind::FConvert { .. }
            | OpKind::IntToFp { .. }
            | OpKind::FpToInt { .. }
            | OpKind::FRound { .. }
            | OpKind::VUnary {
                op: VecUnaryOp::FSqrt,
                ..
            } => true,
            OpKind::VAdd { elem, .. }
            | OpKind::VSub { elem, .. }
            | OpKind::VMul { elem, .. }
            | OpKind::VDiv { elem, .. }
            | OpKind::VMin { elem, .. }
            | OpKind::VMax { elem, .. }
            | OpKind::VFma { elem, .. }
            | OpKind::VFMinMaxNm { elem, .. }
            | OpKind::VCmp { elem, .. }
            | OpKind::VReduce { elem, .. } => matches!(
                elem,
                VecElementType::F16 | VecElementType::F32 | VecElementType::F64
            ),
            _ => false,
        }
    }

    /// Return whether execution can update architectural floating-point status
    /// or request a floating-point exception independently of the data result.
    pub(crate) fn has_fp_status_side_effects(&self) -> bool {
        if self.is_hexagon_fp() || self.accumulates_fp_exceptions() {
            return true;
        }
        match self {
            OpKind::ArmSimdSaturating(_) | OpKind::ArmHost(_) => return true,
            OpKind::ArmSimdLong(operation) => {
                return !operation.shape_valid() || operation.updates_qc();
            }
            OpKind::ArmSimdNarrow(operation) => {
                return !operation.shape_valid() || operation.updates_qc();
            }
            _ => {}
        }
        if let OpKind::X86Fma(fma) = self {
            // Malformed IR must remain observable so DCE cannot erase the
            // interpreter's fail-closed #UD boundary. Canonical embedded-
            // rounding forms suppress all status/trap effects.
            return !fma.shape_valid() || fma.round == FpRoundMode::Dynamic;
        }

        if let OpKind::X86FpBinary {
            mask,
            elem,
            lanes,
            op,
            round,
            suppress_exceptions,
            ..
        } = self
        {
            let paired = matches!(
                op,
                X86FpBinaryOp::AddSub | X86FpBinaryOp::HorizontalAdd | X86FpBinaryOp::HorizontalSub
            );
            let arithmetic = matches!(
                op,
                X86FpBinaryOp::Add | X86FpBinaryOp::Sub | X86FpBinaryOp::Mul | X86FpBinaryOp::Div
            ) || paired;
            let canonical_controls = if paired {
                *round == FpRoundMode::Dynamic
                    && !*suppress_exceptions
                    && mask.is_none()
                    && matches!(
                        (elem, lanes),
                        (VecElementType::F32, 4 | 8) | (VecElementType::F64, 2 | 4)
                    )
            } else if arithmetic {
                matches!(
                    (round, suppress_exceptions),
                    (FpRoundMode::Dynamic, false)
                        | (
                            FpRoundMode::RoundNearest
                                | FpRoundMode::RoundDown
                                | FpRoundMode::RoundUp
                                | FpRoundMode::RoundTowardZero,
                            true
                        )
                )
            } else {
                *round == FpRoundMode::Dynamic
            };
            let canonical = matches!(elem, VecElementType::F32 | VecElementType::F64)
                && *lanes > 0
                && u32::from(*lanes) <= 64 / elem.bytes()
                && canonical_controls;
            // Malformed IR must retain its fail-closed #UD behavior even when
            // its noncanonical fields claim SAE. Canonical SAE forms have no
            // independent architectural status or trap effect.
            return !canonical || !*suppress_exceptions;
        }

        if let OpKind::X86IntToFp {
            elem,
            int_width,
            round,
            suppress_exceptions,
            ..
        } = self
        {
            let canonical = matches!(
                elem,
                VecElementType::F16 | VecElementType::F32 | VecElementType::F64
            ) && matches!(int_width, OpWidth::W32 | OpWidth::W64)
                && *round != FpRoundMode::RoundNearestTiesAway;
            // Every signed or unsigned 32-bit integer is exactly representable
            // in binary64's 53-bit precision; all other admitted shapes can
            // set Precision, and binary16 can additionally set Overflow.
            let always_exact = *elem == VecElementType::F64 && *int_width == OpWidth::W32;
            return !canonical || (!*suppress_exceptions && !always_exact);
        }

        if let OpKind::X86FpToInt {
            elem,
            int_width,
            truncate,
            round,
            suppress_exceptions,
            ..
        } = self
        {
            let canonical = matches!(
                elem,
                VecElementType::F16 | VecElementType::F32 | VecElementType::F64
            ) && matches!(int_width, OpWidth::W32 | OpWidth::W64)
                && *round != FpRoundMode::RoundNearestTiesAway
                && (!*truncate || *round == FpRoundMode::RoundTowardZero);
            return !*suppress_exceptions || !canonical;
        }

        if let OpKind::X86ScalarFpToIntSat {
            elem,
            int_width,
            suppress_exceptions,
            ..
        } = self
        {
            let canonical = matches!(elem, VecElementType::F32 | VecElementType::F64)
                && matches!(int_width, OpWidth::W32 | OpWidth::W64);
            // Malformed IR remains observable until interpretation rejects it.
            // Canonical SAE forms have no independent MXCSR status/trap effect.
            return !canonical || !*suppress_exceptions;
        }

        if let OpKind::X86FpConvert {
            from,
            to,
            round,
            suppress_exceptions,
            ..
        } = self
        {
            let canonical = matches!(
                (from, to),
                (VecElementType::F16, VecElementType::F32)
                    | (VecElementType::F16, VecElementType::F64)
                    | (VecElementType::F32, VecElementType::F16)
                    | (VecElementType::F32, VecElementType::F64)
                    | (VecElementType::F64, VecElementType::F16)
                    | (VecElementType::F64, VecElementType::F32)
            ) && *round != FpRoundMode::RoundNearestTiesAway;
            return !canonical || !*suppress_exceptions;
        }

        if let OpKind::VCvtFpToIntSat {
            mask,
            fp_elem: fp_format,
            int_elem,
            width,
            truncate,
            round,
            zeroing,
            suppress_exceptions,
            ..
        } = self
        {
            let widths = x86_sat_fp_to_int_widths(*fp_format, *int_elem, *width, *truncate);
            let canonical = widths.is_some_and(|(_, encoded_width)| {
                x86_sat_fp_to_int_controls(
                    *fp_format,
                    *truncate,
                    *round,
                    *suppress_exceptions,
                    encoded_width,
                )
            }) && (!*zeroing || mask.is_some())
                && *round != FpRoundMode::RoundNearestTiesAway;
            // Malformed IR must survive DCE until interpretation rejects it.
            // Canonical SAE/embedded-rounding forms and every BF16 form
            // neither update MXCSR nor request #XM.
            return !canonical || (*fp_format != X86SatFpFormat::BF16 && !*suppress_exceptions);
        }

        matches!(
            self,
            OpKind::X86Round { .. }
                | OpKind::X86DotProduct { .. }
                | OpKind::X86FpCompare {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86VectorFpCompare { .. }
                | OpKind::X86GetExponent {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86GetMantissa {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86RoundScale {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86Reduce {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86Range {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::VMinMax {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86Exp2 {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86Recip28 {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86Rsqrt28 {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86ScaleF {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86Sqrt {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86PackedFpConvert {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86PackedIntToFp {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86PackedFpToInt {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86PackedIntToFp {
                    round: FpRoundMode::RoundNearestTiesAway,
                    ..
                }
                | OpKind::X86PackedFpToInt {
                    round: FpRoundMode::RoundNearestTiesAway,
                    ..
                }
                | OpKind::X86PackedIntToFp16 {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86PackedFp16ToInt {
                    suppress_exceptions: false,
                    ..
                }
                | OpKind::X86PackedIntToFp16 {
                    round: FpRoundMode::RoundNearestTiesAway,
                    ..
                }
                | OpKind::X86PackedFp16ToInt {
                    round: FpRoundMode::RoundNearestTiesAway,
                    ..
                }
                | OpKind::VFP16Arith {
                    round: FpRoundMode::Dynamic,
                    ..
                }
                | OpKind::X86FP16Fma {
                    round: FpRoundMode::Dynamic,
                    ..
                }
                | OpKind::X86FP16Complex {
                    round: FpRoundMode::Dynamic,
                    ..
                }
                | OpKind::X86FourFma { .. }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::{ArchReg, OpWidth, VReg, VecElementType, X86Reg};

    fn scalar_conversion(suppress_exceptions: bool) -> OpKind {
        OpKind::X86FpToInt {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
            src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
            elem: VecElementType::F32,
            int_width: OpWidth::W32,
            signed: true,
            truncate: false,
            round: FpRoundMode::Dynamic,
            suppress_exceptions,
        }
    }

    fn scalar_int_to_fp(
        elem: VecElementType,
        int_width: OpWidth,
        suppress_exceptions: bool,
    ) -> OpKind {
        OpKind::X86IntToFp {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
            merge: VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
            src: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
            elem,
            int_width,
            signed: true,
            round: FpRoundMode::Dynamic,
            suppress_exceptions,
            zero_upper: true,
        }
    }

    fn scalar_fp_convert(
        from: VecElementType,
        to: VecElementType,
        suppress_exceptions: bool,
    ) -> OpKind {
        OpKind::X86FpConvert {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
            merge: VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
            src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(3))),
            mask: None,
            from,
            to,
            mask_zeroing: false,
            round: FpRoundMode::Dynamic,
            suppress_exceptions,
            zero_upper: true,
        }
    }

    #[test]
    fn scalar_fp_to_int_is_side_effecting_exactly_without_sae() {
        assert!(scalar_conversion(false).has_side_effects());
        assert!(!scalar_conversion(true).has_side_effects());

        let mut invalid = scalar_conversion(true);
        let OpKind::X86FpToInt { round, .. } = &mut invalid else {
            unreachable!()
        };
        *round = FpRoundMode::RoundNearestTiesAway;
        assert!(invalid.has_side_effects(), "invalid IR must fail closed");
    }

    #[test]
    fn scalar_int_to_fp_classifies_status_exactness_and_invalid_ir() {
        assert!(scalar_int_to_fp(VecElementType::F32, OpWidth::W64, false).has_side_effects());
        assert!(scalar_int_to_fp(VecElementType::F16, OpWidth::W32, false).has_side_effects());
        assert!(!scalar_int_to_fp(VecElementType::F32, OpWidth::W64, true).has_side_effects());
        assert!(
            !scalar_int_to_fp(VecElementType::F64, OpWidth::W32, false).has_side_effects(),
            "binary64 exactly represents the complete 32-bit integer domain"
        );

        let mut invalid = scalar_int_to_fp(VecElementType::F64, OpWidth::W32, true);
        let OpKind::X86IntToFp { round, .. } = &mut invalid else {
            unreachable!()
        };
        *round = FpRoundMode::RoundNearestTiesAway;
        assert!(invalid.has_side_effects(), "invalid IR must fail closed");
    }

    #[test]
    fn scalar_fp_convert_classifies_status_sae_and_invalid_ir() {
        assert!(
            scalar_fp_convert(VecElementType::F16, VecElementType::F64, false).has_side_effects()
        );
        assert!(
            scalar_fp_convert(VecElementType::F64, VecElementType::F16, false).has_side_effects()
        );
        assert!(
            !scalar_fp_convert(VecElementType::F64, VecElementType::F32, true).has_side_effects()
        );

        let invalid_same = scalar_fp_convert(VecElementType::F32, VecElementType::F32, true);
        assert!(
            invalid_same.has_side_effects(),
            "invalid IR must fail closed"
        );
        let mut invalid_round = scalar_fp_convert(VecElementType::F64, VecElementType::F32, true);
        let OpKind::X86FpConvert { round, .. } = &mut invalid_round else {
            unreachable!()
        };
        *round = FpRoundMode::RoundNearestTiesAway;
        assert!(
            invalid_round.has_side_effects(),
            "invalid IR must fail closed"
        );
    }
}
