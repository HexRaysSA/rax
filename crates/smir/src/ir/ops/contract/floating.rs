//! Operand and effect rules for floating-point operations.

use super::*;

impl OpKind {
    pub(super) fn floating_contract(&self, query: Query<'_>) -> Contract {
        match self {
            Self::FAdd {
                dst, src1, src2, ..
            }
            | Self::FSub {
                dst, src1, src2, ..
            }
            | Self::FMul {
                dst, src1, src2, ..
            }
            | Self::FDiv {
                dst, src1, src2, ..
            }
            | Self::FMin {
                dst, src1, src2, ..
            }
            | Self::FMax {
                dst, src1, src2, ..
            } => query
                .portable(
                    || [*dst, *src1, *src2].into_iter().all(float),
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                    },
                    |out| out.push(*dst),
                )
                .fp(true),
            Self::FFma {
                dst,
                src1,
                src2,
                src3,
                ..
            } => query
                .portable(
                    || [*dst, *src1, *src2, *src3].into_iter().all(float),
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                        out.push(*src3);
                    },
                    |out| out.push(*dst),
                )
                .fp(true),
            Self::FAbs { dst, src, .. } | Self::FNeg { dst, src, .. } => query.portable(
                || [*dst, *src].into_iter().all(float),
                |out| out.push(*src),
                |out| out.push(*dst),
            ),
            Self::FSqrt { dst, src, .. }
            | Self::FConvert { dst, src, .. }
            | Self::FRound { dst, src, .. } => query
                .portable(
                    || [*dst, *src].into_iter().all(float),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                )
                .fp(true),
            Self::FCmp { src1, src2, .. } => query
                .portable(
                    || float(*src1) && (float(*src2) || *src2 == VReg::Imm(0)),
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                    },
                    |_| {},
                )
                .writes(FlagSet::ALL_X86)
                .fp(true),
            Self::X86FpCompare {
                src1,
                src2,
                elem,
                suppress_exceptions,
                ..
            } => query
                .portable(
                    || vector(*src1) && vector(*src2) && elem.is_float(),
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                    },
                    |_| {},
                )
                .writes(FlagSet::ALL_X86)
                .fp(!*suppress_exceptions),
            Self::X86VectorFpCompare {
                dst,
                src1,
                src2,
                mask,
                elem,
                width,
                lanes,
                predicate,
                scalar,
                mask_destination,
                ..
            } => query
                .portable(
                    || {
                        (if *mask_destination {
                            mask_reg(*dst)
                        } else {
                            vector(*dst)
                        }) && vector(*src1)
                            && vector(*src2)
                            && elem.is_float()
                            && (!*scalar || *lanes == 1)
                            && mask.is_none_or(mask_reg)
                            && fits(*lanes, *elem, width.bytes())
                            && *predicate < 32
                    },
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                        out.extend(mask.iter().copied());
                    },
                    |out| out.push(*dst),
                )
                .fp(true),
            Self::X86GetExponent {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                suppress_exceptions,
                ..
            }
            | Self::X86GetMantissa {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                suppress_exceptions,
                ..
            }
            | Self::X86RoundScale {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                suppress_exceptions,
                ..
            }
            | Self::X86Reduce {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                suppress_exceptions,
                ..
            }
            | Self::X86Recip28 {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                suppress_exceptions,
                ..
            }
            | Self::X86Rsqrt28 {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                suppress_exceptions,
                ..
            } => query
                .portable(
                    || {
                        vector(*dst)
                            && mask.is_none_or(mask_reg)
                            && fits(*lanes, *elem, width.bytes())
                    },
                    |out| {
                        out.extend(merge.iter().copied());
                        out.push(*src);
                        out.extend(mask.iter().copied());
                        if mask.is_some() && !mask_zeroing {
                            out.push(*dst);
                        }
                    },
                    |out| out.push(*dst),
                )
                .fp(!*suppress_exceptions),
            Self::X86Range {
                dst,
                src1,
                src2,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                suppress_exceptions,
                ..
            }
            | Self::X86ScaleF {
                dst,
                src1,
                src2,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                suppress_exceptions,
                ..
            } => query
                .portable(
                    || {
                        vector(*dst)
                            && mask.is_none_or(mask_reg)
                            && fits(*lanes, *elem, width.bytes())
                    },
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                        out.extend(mask.iter().copied());
                        if mask.is_some() && !mask_zeroing {
                            out.push(*dst);
                        }
                    },
                    |out| out.push(*dst),
                )
                .fp(!*suppress_exceptions),
            Self::X86FixupImm {
                dst,
                src1,
                src2,
                mask,
                elem,
                width,
                lanes,
                imm,
                suppress_exceptions,
                ..
            } => query
                .portable(
                    || {
                        vector(*dst)
                            && mask.is_none_or(mask_reg)
                            && fits(*lanes, *elem, width.bytes())
                    },
                    |out| {
                        out.push(*dst);
                        out.push(*src1);
                        out.push(*src2);
                        out.extend(mask.iter().copied());
                    },
                    |out| out.push(*dst),
                )
                .observable_if(!*suppress_exceptions && *imm != 0),
            Self::X86Exp2 {
                dst,
                src,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                suppress_exceptions,
            } => query
                .portable(
                    || {
                        vector(*dst)
                            && mask.is_none_or(mask_reg)
                            && fits(*lanes, *elem, width.bytes())
                    },
                    |out| {
                        out.push(*src);
                        out.extend(mask.iter().copied());
                        if mask.is_some() && !mask_zeroing {
                            out.push(*dst);
                        }
                    },
                    |out| out.push(*dst),
                )
                .fp(!*suppress_exceptions),
            Self::X86Recip14 {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                ..
            }
            | Self::X86Rsqrt14 {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                ..
            } => query.portable(
                || vector(*dst) && mask.is_none_or(mask_reg) && fits(*lanes, *elem, width.bytes()),
                |out| {
                    out.extend(merge.iter().copied());
                    out.push(*src);
                    out.extend(mask.iter().copied());
                    if mask.is_some() && !mask_zeroing {
                        out.push(*dst);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::X86RecipFp16 {
                dst,
                merge,
                src,
                mask,
                width,
                lanes,
                mask_zeroing,
                ..
            }
            | Self::X86RsqrtFp16 {
                dst,
                merge,
                src,
                mask,
                width,
                lanes,
                mask_zeroing,
                ..
            } => query.portable(
                || {
                    vector(*dst)
                        && mask.is_none_or(mask_reg)
                        && *lanes > 0
                        && u32::from(*lanes) * 2 <= width.bytes()
                },
                |out| {
                    out.extend(merge.iter().copied());
                    out.push(*src);
                    out.extend(mask.iter().copied());
                    if mask.is_some() && !mask_zeroing {
                        out.push(*dst);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::X86FpToInt {
                dst,
                src,
                elem,
                int_width,
                truncate,
                round,
                suppress_exceptions,
                ..
            } => query
                .portable(
                    || integer(*dst) && vector(*src) && elem.is_float() && wide(int_width),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                )
                .fp({
                    let canonical = matches!(
                        elem,
                        VecElementType::F16 | VecElementType::F32 | VecElementType::F64
                    ) && matches!(int_width, OpWidth::W32 | OpWidth::W64)
                        && *round != FpRoundMode::RoundNearestTiesAway
                        && (!*truncate || *round == FpRoundMode::RoundTowardZero);
                    !*suppress_exceptions || !canonical
                }),
            Self::X86ScalarFpToIntSat {
                dst,
                src,
                elem,
                int_width,
                suppress_exceptions,
                ..
            } => query
                .portable(
                    || integer(*dst) && vector(*src) && elem.is_float() && wide(int_width),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                )
                .fp({
                    let canonical = matches!(elem, VecElementType::F32 | VecElementType::F64)
                        && matches!(int_width, OpWidth::W32 | OpWidth::W64);
                    // Malformed IR remains observable until interpretation rejects it.
                    // Canonical SAE forms have no independent MXCSR status/trap effect.
                    !canonical || !*suppress_exceptions
                }),
            Self::X86IntToFp {
                dst,
                merge,
                src,
                elem,
                int_width,
                signed,
                round,
                suppress_exceptions,
                ..
            } => query
                .portable(
                    || {
                        vector(*dst)
                            && vector(*merge)
                            && integer(*src)
                            && elem.is_float()
                            && wide(int_width)
                    },
                    |out| {
                        out.push(*merge);
                        out.push(*src);
                    },
                    |out| out.push(*dst),
                )
                .fp({
                    let canonical = matches!(
                        elem,
                        VecElementType::F16 | VecElementType::F32 | VecElementType::F64
                    ) && matches!(int_width, OpWidth::W32 | OpWidth::W64)
                        && *round != FpRoundMode::RoundNearestTiesAway;
                    // Every signed or unsigned 32-bit integer is exactly representable
                    // in binary64's 53-bit precision; all other admitted shapes can
                    // set Precision, and binary16 can additionally set Overflow.
                    let always_exact = *elem == VecElementType::F64 && *int_width == OpWidth::W32;
                    !canonical || (!*suppress_exceptions && !always_exact)
                }),
            Self::X86FpConvert {
                dst,
                merge,
                src,
                mask,
                from,
                to,
                mask_zeroing,
                round,
                suppress_exceptions,
                ..
            } => query
                .portable(
                    || mask.is_none_or(mask_reg),
                    |out| {
                        out.push(*merge);
                        out.push(*src);
                        out.extend(mask.iter().copied());
                        if mask.is_some() && !mask_zeroing {
                            out.push(*dst);
                        }
                    },
                    |out| out.push(*dst),
                )
                .fp({
                    let canonical = matches!(
                        (from, to),
                        (VecElementType::F16, VecElementType::F32)
                            | (VecElementType::F16, VecElementType::F64)
                            | (VecElementType::F32, VecElementType::F16)
                            | (VecElementType::F32, VecElementType::F64)
                            | (VecElementType::F64, VecElementType::F16)
                            | (VecElementType::F64, VecElementType::F32)
                    ) && *round != FpRoundMode::RoundNearestTiesAway;
                    !canonical || !*suppress_exceptions
                }),
            Self::X86PackedFpConvert {
                dst,
                src,
                mask,
                from,
                to,
                lanes,
                dst_width,
                mask_zeroing,
                zero_upper,
                suppress_exceptions,
                ..
            } => query
                .portable(
                    || {
                        vector(*dst)
                            && vector(*src)
                            && mask.is_none_or(mask_reg)
                            && from.is_float()
                            && to.is_float()
                            && fits(*lanes, *from, 64)
                            && fits(*lanes, *to, dst_width.bytes())
                    },
                    |out| {
                        out.push(*src);
                        out.extend(mask.iter().copied());
                        if !zero_upper || (mask.is_some() && !mask_zeroing) {
                            out.push(*dst);
                        }
                    },
                    |out| out.push(*dst),
                )
                .fp(!*suppress_exceptions),
            Self::X86PackedIntToFp {
                dst,
                src,
                mask,
                int_elem,
                fp_elem,
                lanes,
                src_width,
                dst_width,
                mask_zeroing,
                zero_upper,
                round,
                suppress_exceptions,
                ..
            }
            | Self::X86PackedFpToInt {
                dst,
                src,
                mask,
                fp_elem,
                int_elem,
                lanes,
                src_width,
                dst_width,
                mask_zeroing,
                zero_upper,
                round,
                suppress_exceptions,
                ..
            } => query
                .portable(
                    || {
                        let (from, to) = if matches!(self, Self::X86PackedIntToFp { .. }) {
                            (*int_elem, *fp_elem)
                        } else {
                            (*fp_elem, *int_elem)
                        };
                        !int_elem.is_float()
                            && fp_elem.is_float()
                            && packed_conversion(
                                *src, *dst, *mask, *lanes, from, to, *src_width, *dst_width,
                            )
                    },
                    |out| {
                        out.push(*src);
                        out.extend(mask.iter().copied());
                        if !zero_upper || (mask.is_some() && !mask_zeroing) {
                            out.push(*dst);
                        }
                    },
                    |out| out.push(*dst),
                )
                .fp(!*suppress_exceptions || *round == FpRoundMode::RoundNearestTiesAway),
            Self::X86PackedIntToFp16 {
                dst,
                src,
                mask,
                int_elem,
                lanes,
                src_width,
                dst_width,
                mask_zeroing,
                zero_upper,
                round,
                suppress_exceptions,
                ..
            }
            | Self::X86PackedFp16ToInt {
                dst,
                src,
                mask,
                int_elem,
                lanes,
                src_width,
                dst_width,
                mask_zeroing,
                zero_upper,
                round,
                suppress_exceptions,
                ..
            } => query
                .portable(
                    || {
                        let (from, to) = if matches!(self, Self::X86PackedIntToFp16 { .. }) {
                            (*int_elem, VecElementType::F16)
                        } else {
                            (VecElementType::F16, *int_elem)
                        };
                        !int_elem.is_float()
                            && packed_conversion(
                                *src, *dst, *mask, *lanes, from, to, *src_width, *dst_width,
                            )
                    },
                    |out| {
                        out.push(*src);
                        out.extend(mask.iter().copied());
                        if !zero_upper || (mask.is_some() && !mask_zeroing) {
                            out.push(*dst);
                        }
                    },
                    |out| out.push(*dst),
                )
                .fp(!*suppress_exceptions || *round == FpRoundMode::RoundNearestTiesAway),
            Self::X86PackedFpConvertStore {
                addr,
                src,
                mask,
                lanes,
                ..
            } => query
                .portable(
                    || {
                        address(addr)
                            && vector(*src)
                            && mask.is_none_or(mask_reg)
                            && fits(*lanes, VecElementType::F32, 64)
                    },
                    |out| {
                        out.push(*src);
                        out.extend(mask.iter().copied());
                        out.extend(addr.registers());
                    },
                    |_| {},
                )
                .memory(Memory::Write),
            Self::IntToFp {
                dst,
                src,
                int_width,
                ..
            } => query
                .portable(
                    || float(*dst) && scalar(int_width),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                )
                .fp(true),
            Self::FpToInt {
                dst,
                src,
                int_width,
                ..
            } => query
                .portable(
                    || float(*src) && scalar(int_width),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                )
                .fp(true),
            Self::X86Round {
                dst,
                merge,
                src,
                elem,
                width,
                lanes,
                ..
            } => query
                .portable(
                    || vector(*dst) && fits(*lanes, *elem, width.bytes()),
                    |out| {
                        out.push(*merge);
                        out.push(*src);
                    },
                    |out| out.push(*dst),
                )
                .fp(true),
            Self::X86DotProduct {
                dst,
                src1,
                src2,
                elem,
                ..
            } => query
                .portable(
                    || [*dst, *src1, *src2].into_iter().all(vector) && elem.is_float(),
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                    },
                    |out| out.push(*dst),
                )
                .fp(true),
            Self::X86FpBinary {
                dst,
                src1,
                src2,
                mask,
                elem,
                lanes,
                op,
                round,
                suppress_exceptions,
            } => query
                .portable(
                    || vector(*dst) && mask.is_none_or(mask_reg) && fits(*lanes, *elem, 64),
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                        out.extend(mask.iter().copied());
                    },
                    |out| out.push(*dst),
                )
                .fp({
                    let paired = matches!(
                        op,
                        X86FpBinaryOp::AddSub
                            | X86FpBinaryOp::HorizontalAdd
                            | X86FpBinaryOp::HorizontalSub
                    );
                    let arithmetic = matches!(
                        op,
                        X86FpBinaryOp::Add
                            | X86FpBinaryOp::Sub
                            | X86FpBinaryOp::Mul
                            | X86FpBinaryOp::Div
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
                    !canonical || !*suppress_exceptions
                }),
            _ => unreachable!("incorrect floating family dispatch for {self:?}"),
        }
    }
}
