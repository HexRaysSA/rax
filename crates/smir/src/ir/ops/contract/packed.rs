//! Operand and effect rules for x86 packed operations.

use super::*;

impl OpKind {
    pub(super) fn packed_contract(&self, query: Query<'_>) -> Contract {
        match self {
            Self::X86Sqrt {
                dst,
                src,
                elem,
                lanes,
                suppress_exceptions,
                ..
            } => query
                .portable(
                    || vector(*dst) && fits(*lanes, *elem, 64),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                )
                .fp(!*suppress_exceptions),
            Self::X86Fma(op) => query
                .portable(
                    || {
                        op.shape_valid()
                            && [op.dst, op.src1, op.src2, op.src3].into_iter().all(vector)
                            && op.mask.is_none_or(mask_reg)
                    },
                    |out| out.extend(op.source_vregs()),
                    |out| out.push(op.dst),
                )
                .fp(!op.shape_valid() || op.round == FpRoundMode::Dynamic),
            Self::X86FP16Fma {
                dst,
                src1,
                src2,
                src3,
                mask,
                round,
                lanes,
                ..
            } => query
                .portable(
                    || {
                        vector(*dst)
                            && mask.is_none_or(mask_reg)
                            && *lanes > 0
                            && u32::from(*lanes) * 2 <= 64
                    },
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                        out.push(*src3);
                        out.extend(mask.iter().copied());
                    },
                    |out| out.push(*dst),
                )
                .fp(*round == FpRoundMode::Dynamic),
            Self::X86FP16Complex {
                dst,
                src1,
                src2,
                mask,
                pairs,
                mask_zeroing,
                accumulate,
                round,
                ..
            } => query
                .portable(
                    || mask.is_none_or(mask_reg) && (1..=16).contains(pairs),
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                        out.extend(mask.iter().copied());
                        if *accumulate || (mask.is_some() && !mask_zeroing) {
                            out.push(*dst);
                        }
                    },
                    |out| out.push(*dst),
                )
                .fp(*round == FpRoundMode::Dynamic),
            Self::X86FourFma {
                dst,
                src0,
                src1,
                src2,
                src3,
                mem,
                mask,
                ..
            } => query
                .portable(
                    || mask.is_none_or(mask_reg),
                    |out| {
                        out.push(*dst);
                        out.push(*src0);
                        out.push(*src1);
                        out.push(*src2);
                        out.push(*src3);
                        out.push(*mem);
                        out.extend(mask.iter().copied());
                    },
                    |out| out.push(*dst),
                )
                .fp(true),
            Self::X86FourDotProduct {
                dst,
                src0,
                src1,
                src2,
                src3,
                mem,
                mask,
                ..
            } => query.portable(
                || mask.is_none_or(mask_reg),
                |out| {
                    out.push(*dst);
                    out.push(*src0);
                    out.push(*src1);
                    out.push(*src2);
                    out.push(*src3);
                    out.push(*mem);
                    out.extend(mask.iter().copied());
                },
                |out| out.push(*dst),
            ),
            Self::X86PermuteBytesWords {
                dst,
                table1,
                table2,
                indices,
                mask,
                zeroing,
                ..
            } => query.portable(
                || mask.is_none_or(mask_reg),
                |out| {
                    if mask.is_some() && !zeroing {
                        out.push(*dst);
                    }
                    out.push(*table1);
                    out.extend(table2.iter().copied());
                    out.push(*indices);
                    out.extend(mask.iter().copied());
                },
                |out| out.push(*dst),
            ),
            Self::X86NarrowInt {
                dst,
                src,
                mask,
                zeroing,
                ..
            } => query.portable(
                || mask.is_none_or(mask_reg),
                |out| {
                    out.push(*src);
                    if let Some(mask) = mask {
                        out.push(*mask);
                    }
                    if !zeroing {
                        out.push(*dst);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::X86Phminposuw { dst, src }
            | Self::X86Convert16ToFp32 { dst, src, .. }
            | Self::X86PackedShiftImm { dst, src, .. }
            | Self::X86PackedShuffleImm { dst, src, .. } => query.portable(
                || vector(*dst) && vector(*src),
                |out| out.push(*src),
                |out| out.push(*dst),
            ),
            Self::X86MovMask {
                dst,
                src,
                elem,
                lanes,
                dst_width,
            } => query.portable(
                || fits(*lanes, *elem, 64) && scalar(dst_width),
                |out| out.push(*src),
                |out| out.push(*dst),
            ),
            Self::X86MovdQ {
                dst, src, width, ..
            } => query.portable(|| wide(width), |out| out.push(*src), |out| out.push(*dst)),
            Self::X86Aes {
                dst, src1, src2, ..
            } => query.portable(
                || vector(*dst) && vector(*src1) && src2.is_none_or(vector),
                |out| {
                    out.push(*src1);
                    out.extend(src2.iter().copied());
                },
                |out| out.push(*dst),
            ),
            Self::X86Sha32 {
                dst,
                src1,
                src2,
                wk,
                ..
            } => query.portable(
                || [*dst, *src1, *src2].into_iter().all(vector) && wk.is_none_or(vector),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                    out.extend(wk.iter().copied());
                },
                |out| out.push(*dst),
            ),
            Self::X86PackedStringCompare {
                dst,
                src1,
                src2,
                len1,
                len2,
                length_width,
                kind,
                zero_upper,
                ..
            } => query
                .portable(
                    || wide(length_width) && len1.is_some() == len2.is_some(),
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                        out.extend(len1.iter().copied());
                        out.extend(len2.iter().copied());
                        if kind.returns_mask() && !zero_upper {
                            out.push(*dst);
                        }
                    },
                    |out| out.push(*dst),
                )
                .writes(FlagSet::ALL_X86),
            Self::X86Sha512Msg1 { dst, src } | Self::X86Sha512Msg2 { dst, src } => query.portable(
                || vector(*dst) && vector(*src),
                |out| {
                    out.push(*dst);
                    out.push(*src);
                },
                |out| out.push(*dst),
            ),
            Self::X86Sha512Rounds2 { dst, state, wk } => query.portable(
                || [*dst, *state, *wk].into_iter().all(vector),
                |out| {
                    out.push(*dst);
                    out.push(*state);
                    out.push(*wk);
                },
                |out| out.push(*dst),
            ),
            Self::X86Sm3Msg1 { dst, src1, src2 } | Self::X86Sm3Msg2 { dst, src1, src2 } => query
                .portable(
                    || [*dst, *src1, *src2].into_iter().all(vector),
                    |out| {
                        out.push(*dst);
                        out.push(*src1);
                        out.push(*src2);
                    },
                    |out| out.push(*dst),
                ),
            Self::X86Sm3Rounds2 {
                dst, state, words, ..
            } => query.portable(
                || [*dst, *state, *words].into_iter().all(vector),
                |out| {
                    out.push(*dst);
                    out.push(*state);
                    out.push(*words);
                },
                |out| out.push(*dst),
            ),
            Self::X86Sm4 {
                dst, src1, src2, ..
            } => query.portable(
                || [*dst, *src1, *src2].into_iter().all(vector),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                },
                |out| out.push(*dst),
            ),
            Self::X86PackedAlignRight { dst, high, low, .. } => query.portable(
                || [*dst, *high, *low].into_iter().all(vector),
                |out| {
                    out.push(*high);
                    out.push(*low);
                },
                |out| out.push(*dst),
            ),
            Self::X86ThreeDNow {
                dst,
                src1,
                src2,
                kind,
            } => query.portable(
                || [*dst, *src1, *src2].into_iter().all(vector),
                |out| {
                    if !matches!(
                        kind,
                        X86ThreeDNowKind::Pf2Iw
                            | X86ThreeDNowKind::Pi2Fw
                            | X86ThreeDNowKind::Pf2Id
                            | X86ThreeDNowKind::PfRcp
                            | X86ThreeDNowKind::PfRsqrt
                            | X86ThreeDNowKind::Pi2Fd
                    ) {
                        out.push(*src1);
                    }
                    out.push(*src2);
                },
                |out| out.push(*dst),
            ),
            Self::X86PackedShift {
                dst, src, count, ..
            } => query.portable(
                || [*dst, *src, *count].into_iter().all(vector),
                |out| {
                    out.push(*src);
                    out.push(*count);
                },
                |out| out.push(*dst),
            ),
            Self::X86PackedShiftVariable {
                dst,
                src,
                count,
                mask,
                ..
            } => query.portable(
                || mask.is_none_or(mask_reg),
                |out| {
                    out.push(*src);
                    out.push(*count);
                    if let Some(mask) = mask {
                        out.push(*mask);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::X86PackedRotate {
                dst,
                src,
                count,
                mask,
                ..
            } => query.portable(
                || mask.is_none_or(mask_reg),
                |out| {
                    out.push(*src);
                    if let Some(count) = count {
                        out.push(*count);
                    }
                    if let Some(mask) = mask {
                        out.push(*mask);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::X86XopPackedBit {
                dst, src, count, ..
            } => query
                .portable(
                    || source(count),
                    |out| {
                        out.push(*src);
                        out.extend(count.register());
                    },
                    |out| out.push(*dst),
                )
                .width(OpWidth::W128),
            Self::X86TernaryLogic {
                dst,
                src1,
                src2,
                src3,
                mask,
                ..
            } => query.portable(
                || mask.is_none_or(mask_reg),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                    out.push(*src3);
                    if let Some(mask) = mask {
                        out.push(*mask);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::X86PackedFunnelShift {
                dst,
                src,
                fill,
                count,
                mask,
                ..
            } => query.portable(
                || mask.is_none_or(mask_reg),
                |out| {
                    out.push(*src);
                    out.push(*fill);
                    if let Some(count) = count {
                        out.push(*count);
                    }
                    if let Some(mask) = mask {
                        out.push(*mask);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::X86MultiShiftQB {
                dst,
                control,
                source,
                mask,
                ..
            } => query.portable(
                || mask.is_none_or(mask_reg),
                |out| {
                    out.push(*control);
                    out.push(*source);
                    if let Some(mask) = mask {
                        out.push(*mask);
                    }
                },
                |out| out.push(*dst),
            ),
            _ => unreachable!("incorrect packed family dispatch for {self:?}"),
        }
    }
}
