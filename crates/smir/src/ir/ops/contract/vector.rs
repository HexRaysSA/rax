//! Operand and effect rules for vector operations.

use super::*;

impl OpKind {
    pub(super) fn vector_contract(&self, query: Query<'_>) -> Contract {
        match self {
            Self::VAdd {
                dst,
                src1,
                src2,
                elem,
                lanes,
            }
            | Self::VSub {
                dst,
                src1,
                src2,
                elem,
                lanes,
            }
            | Self::VMax {
                dst,
                src1,
                src2,
                elem,
                lanes,
            }
            | Self::VMul {
                dst,
                src1,
                src2,
                elem,
                lanes,
            }
            | Self::VDiv {
                dst,
                src1,
                src2,
                elem,
                lanes,
            }
            | Self::VFMinMaxNm {
                dst,
                src1,
                src2,
                elem,
                lanes,
                ..
            }
            | Self::VMin {
                dst,
                src1,
                src2,
                elem,
                lanes,
                ..
            } => query
                .portable(
                    || {
                        [*dst, *src1, *src2].into_iter().all(vector)
                            && fits(*lanes, *elem, capacity(*dst))
                    },
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                    },
                    |out| out.push(*dst),
                )
                .fp(matches!(
                    elem,
                    VecElementType::F16 | VecElementType::F32 | VecElementType::F64
                )),
            Self::VAddSubSat {
                dst,
                src1,
                src2,
                elem,
                lanes,
                ..
            }
            | Self::VX86MinMax {
                dst,
                src1,
                src2,
                elem,
                lanes,
                ..
            }
            | Self::VPermute2 {
                dst,
                src1,
                src2,
                elem,
                lanes,
                ..
            }
            | Self::VLane {
                dst,
                src1,
                src2,
                elem,
                lanes,
                ..
            }
            | Self::VNavg {
                dst,
                src1,
                src2,
                elem,
                lanes,
                ..
            } => query.portable(
                || {
                    [*dst, *src1, *src2].into_iter().all(vector)
                        && fits(*lanes, *elem, capacity(*dst))
                },
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                },
                |out| out.push(*dst),
            ),
            Self::VUnary {
                dst,
                src,
                elem,
                lanes,
                op,
            } => query
                .portable(
                    || [*dst, *src].into_iter().all(vector) && fits(*lanes, *elem, capacity(*dst)),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                )
                .fp(matches!(op, VecUnaryOp::FSqrt)),
            Self::VReduce {
                dst,
                src,
                elem,
                lanes,
                ..
            } => query
                .portable(
                    || fits(*lanes, *elem, 128),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                )
                .fp(matches!(
                    elem,
                    VecElementType::F16 | VecElementType::F32 | VecElementType::F64
                )),
            Self::VTableLookup {
                dst,
                table,
                num_tables,
                index,
                lanes,
                is_tbx,
            } => query.portable(
                || {
                    vector(*dst)
                        && *lanes > 0
                        && u32::from(*lanes) <= 128
                        && (1..=4).contains(num_tables)
                },
                |out| {
                    out.push(*index);
                    if let VReg::Arch(ArchReg::Arm(ArmReg::V(base))) = table {
                        for i in 0..*num_tables {
                            out.push(VReg::Arch(ArchReg::Arm(ArmReg::V((base + i) % 32))));
                        }
                    } else {
                        out.push(*table);
                    }
                    if *is_tbx {
                        out.push(*dst);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::VAnd {
                dst, src1, src2, ..
            }
            | Self::VAndNot {
                dst, src1, src2, ..
            }
            | Self::VOr {
                dst, src1, src2, ..
            }
            | Self::VXor {
                dst, src1, src2, ..
            }
            | Self::VPack {
                dst, src1, src2, ..
            }
            | Self::VDealB4W { dst, src1, src2 }
            | Self::VShuffleEO {
                dst, src1, src2, ..
            }
            | Self::VAddSubMixedSat {
                dst, src1, src2, ..
            }
            | Self::VMulSubLaneFrac {
                dst, src1, src2, ..
            }
            | Self::VMulSubLaneSh {
                dst, src1, src2, ..
            }
            | Self::VSadBytes {
                dst, src1, src2, ..
            } => query.portable(
                || [*dst, *src1, *src2].into_iter().all(vector),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                },
                |out| out.push(*dst),
            ),
            Self::VBitSelect {
                dst,
                mask,
                src_true,
                src_false,
                width,
                ..
            } => query
                .portable(
                    || vector(*dst),
                    |out| {
                        out.push(*mask);
                        out.push(*src_true);
                        out.push(*src_false);
                    },
                    |out| out.push(*dst),
                )
                .vector_width(*width),
            Self::VWidenMul {
                dst_lo,
                dst_hi,
                src1,
                src2,
                acc,
                ..
            }
            | Self::VWidenAddSub {
                dst_lo,
                dst_hi,
                src1,
                src2,
                acc,
                ..
            } => query.portable(
                || [*src1, *src2, *dst_lo, *dst_hi].into_iter().all(vector),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                    if *acc {
                        out.push(*dst_lo);
                        out.push(*dst_hi);
                    }
                },
                |out| out.extend([*dst_lo, *dst_hi]),
            ),
            Self::VWidenExt {
                dst_lo,
                dst_hi,
                src,
                ..
            } => query.portable(
                || [*src, *dst_lo, *dst_hi].into_iter().all(vector),
                |out| out.push(*src),
                |out| out.extend([*dst_lo, *dst_hi]),
            ),
            Self::VLaneUnary {
                dst,
                src,
                elem,
                lanes,
                op,
                ..
            } => query.portable(
                || {
                    [*dst, *src].into_iter().all(vector)
                        && fits(*lanes, *elem, capacity(*dst))
                        && *op < 8
                },
                |out| out.push(*src),
                |out| out.push(*dst),
            ),
            Self::VShiftAcc {
                dst,
                src,
                amount,
                elem,
                lanes,
                ..
            } => query.portable(
                || {
                    [*dst, *src].into_iter().all(vector)
                        && scalar_source(amount)
                        && fits(*lanes, *elem, capacity(*dst))
                },
                |out| {
                    out.push(*src);
                    out.push(*dst);
                    out.extend(amount.register());
                },
                |out| out.push(*dst),
            ),
            Self::VPackSat {
                dst,
                src1,
                src2,
                src_elem,
                src_lanes,
                block_lanes,
                ..
            } => query.portable(
                || {
                    [*dst, *src1, *src2].into_iter().all(vector)
                        && *src_lanes > 0
                        && u32::from(*src_lanes) * src_elem.bytes() <= 128
                        && *block_lanes != 0
                        && src_lanes.is_multiple_of(*block_lanes)
                },
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                },
                |out| out.push(*dst),
            ),
            Self::VLut16 {
                dst_lo,
                dst_hi,
                src_idx,
                table,
                sel,
                oracc,
                ..
            } => query.portable(
                || [*dst_lo, *dst_hi].into_iter().all(vector) && source(sel),
                |out| {
                    out.push(*src_idx);
                    out.push(*table);
                    out.extend(sel.register());
                    if *oracc {
                        out.push(*dst_lo);
                        out.push(*dst_hi);
                    }
                },
                |out| out.extend([*dst_lo, *dst_hi]),
            ),
            Self::VLut {
                dst,
                src_idx,
                table,
                sel,
                oracc,
                ..
            } => query.portable(
                || vector(*dst) && source(sel),
                |out| {
                    out.push(*src_idx);
                    out.push(*table);
                    out.extend(sel.register());
                    if *oracc {
                        out.push(*dst);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::VDelta {
                dst, src, control, ..
            } => query.portable(
                || [*dst, *src].into_iter().all(vector),
                |out| {
                    out.push(*src);
                    out.push(*control);
                },
                |out| out.push(*dst),
            ),
            Self::VShuffVdd {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                amount,
            }
            | Self::VDealVdd {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                amount,
            } => query.portable(
                || [*dst_lo, *dst_hi].into_iter().all(vector) && scalar_source(amount),
                |out| {
                    out.push(*src_lo);
                    out.push(*src_hi);
                    out.extend(amount.register());
                },
                |out| out.extend([*dst_lo, *dst_hi]),
            ),
            Self::VAlign {
                dst,
                src1,
                src2,
                amount,
                ..
            } => query.portable(
                || [*dst, *src1, *src2].into_iter().all(vector) && scalar_source(amount),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                    out.extend(amount.register());
                },
                |out| out.push(*dst),
            ),
            Self::VShuffle2 { dst, src, .. } | Self::VCvtBF16ToFP32 { dst, src, .. } => query
                .portable(
                    || [*dst, *src].into_iter().all(vector),
                    |out| out.push(*src),
                    |out| out.push(*dst),
                ),
            Self::VCmpToQ {
                dst,
                src1,
                src2,
                elem,
                lanes,
                accumulate,
                ..
            } => query.portable(
                || fits(*lanes, *elem, 128),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                    if accumulate.is_some() {
                        out.push(*dst);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::VQFromVAndR {
                dst,
                src1,
                src2,
                oracc,
            } => query.portable(
                || vector(*dst) && vector(*src1) && integer(*src2),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                    if *oracc {
                        out.push(*dst);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::VMaskZero {
                dst,
                mask_q,
                src,
                oracc,
                ..
            } => query.portable(
                || [*dst, *src, *mask_q].into_iter().all(vector),
                |out| {
                    out.push(*mask_q);
                    out.push(*src);
                    if *oracc {
                        out.push(*dst);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::VBlend {
                dst,
                mask_q,
                src_true,
                src_false,
            } => query.portable(
                || {
                    [*dst, *src_true, *src_false, *mask_q]
                        .into_iter()
                        .all(vector)
                },
                |out| {
                    out.push(*mask_q);
                    out.push(*src_true);
                    out.push(*src_false);
                },
                |out| out.push(*dst),
            ),
            Self::VLaneCond {
                dst,
                src,
                mask_q,
                elem,
                lanes,
                ..
            } => query.portable(
                || [*dst, *src].into_iter().all(vector) && fits(*lanes, *elem, capacity(*dst)),
                |out| {
                    out.push(*dst);
                    out.push(*src);
                    out.push(*mask_q);
                },
                |out| out.push(*dst),
            ),
            Self::VCarry {
                dst,
                src1,
                src2,
                q_inout,
                has_cin,
                has_cout,
                ..
            } => query.portable(
                || [*dst, *src1, *src2, *q_inout].into_iter().all(vector),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                    if *has_cin {
                        out.push(*q_inout);
                    }
                },
                |out| {
                    if *has_cout {
                        out.extend([*dst, *q_inout])
                    } else {
                        out.push(*dst)
                    }
                },
            ),
            Self::VSwap {
                dst_lo,
                dst_hi,
                mask_q,
                src1,
                src2,
            } => query.portable(
                || {
                    [*dst_lo, *dst_hi, *src1, *src2, *mask_q]
                        .into_iter()
                        .all(vector)
                },
                |out| {
                    out.push(*mask_q);
                    out.push(*src1);
                    out.push(*src2);
                },
                |out| out.extend([*dst_lo, *dst_hi]),
            ),
            Self::VShuffleEOPair {
                dst_lo,
                dst_hi,
                src1,
                src2,
                ..
            } => query.portable(
                || [*src1, *src2, *dst_lo, *dst_hi].into_iter().all(vector),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                },
                |out| out.extend([*dst_lo, *dst_hi]),
            ),
            Self::VShuffleDeal {
                dst_y,
                dst_x,
                amount,
                ..
            } => query.portable(
                || scalar_source(amount),
                |out| {
                    out.push(*dst_y);
                    out.push(*dst_x);
                    out.extend(amount.register());
                },
                |out| out.extend([*dst_y, *dst_x]),
            ),
            Self::VUnpackOAcc {
                dst_lo,
                dst_hi,
                src,
                ..
            } => query.portable(
                || [*src, *dst_lo, *dst_hi].into_iter().all(vector),
                |out| {
                    out.push(*src);
                    out.push(*dst_lo);
                    out.push(*dst_hi);
                },
                |out| out.extend([*dst_lo, *dst_hi]),
            ),
            Self::VInsertWordR { dst, scalar } => query.portable(
                || vector(*dst) && integer(*scalar),
                |out| {
                    out.push(*dst);
                    out.push(*scalar);
                },
                |out| out.push(*dst),
            ),
            Self::VExtractWord { dst, src, sel } => query.portable(
                || integer(*dst) && vector(*src) && integer(*sel),
                |out| {
                    out.push(*src);
                    out.push(*sel);
                },
                |out| out.push(*dst),
            ),
            Self::VLut4 { dst, src, table } => query.portable(
                || [*dst, *src].into_iter().all(vector),
                |out| {
                    out.push(*src);
                    out.push(*table);
                },
                |out| out.push(*dst),
            ),
            Self::VRotr { dst, src, amount } => query.portable(
                || [*dst, *src].into_iter().all(vector),
                |out| {
                    out.push(*src);
                    out.push(*amount);
                },
                |out| out.push(*dst),
            ),
            Self::VSetPredQ { dst, scalar, .. } => query.portable(
                || vector(*dst) && integer(*scalar),
                |out| out.push(*scalar),
                |out| out.push(*dst),
            ),
            Self::VShuffEqQ {
                dst,
                src1,
                src2,
                stride,
            } => query.portable(
                || matches!(stride, 1 | 2),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                },
                |out| out.push(*dst),
            ),
            Self::VMpaHhSat {
                dst, src, table, ..
            } => query.portable(
                || [*dst, *src].into_iter().all(vector),
                |out| {
                    out.push(*dst);
                    out.push(*src);
                    out.push(*table);
                },
                |out| out.push(*dst),
            ),
            Self::VMpyHsatAcc {
                dst_lo,
                dst_hi,
                src,
                scalar,
            } => query.portable(
                || [*src, *dst_lo, *dst_hi].into_iter().all(vector),
                |out| {
                    out.push(*dst_lo);
                    out.push(*dst_hi);
                    out.push(*src);
                    out.push(*scalar);
                },
                |out| out.extend([*dst_lo, *dst_hi]),
            ),
            Self::VAsrInto {
                dst_lo,
                dst_hi,
                src,
                amount,
            } => query.portable(
                || [*src, *dst_lo, *dst_hi].into_iter().all(vector),
                |out| {
                    out.push(*dst_lo);
                    out.push(*dst_hi);
                    out.push(*src);
                    out.push(*amount);
                },
                |out| out.extend([*dst_lo, *dst_hi]),
            ),
            Self::V6Mpy {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2_lo,
                src2_hi,
                phase,
                acc,
                ..
            } => query.portable(
                || [*dst_lo, *dst_hi].into_iter().all(vector) && *phase < 4,
                |out| {
                    out.push(*src_lo);
                    out.push(*src_hi);
                    out.push(*src2_lo);
                    out.push(*src2_hi);
                    if *acc {
                        out.push(*dst_lo);
                        out.push(*dst_hi);
                    }
                },
                |out| out.extend([*dst_lo, *dst_hi]),
            ),
            Self::VHist {
                input,
                mask_q,
                use_q,
                kind,
                ..
            } => query
                .portable(
                    || address(input) && *kind < 3,
                    |out| {
                        out.extend(input.registers());
                        if *use_q {
                            out.push(*mask_q);
                        }
                        for n in 0..32u8 {
                            out.push(VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n))));
                        }
                    },
                    |out| {
                        out.extend((0..32).map(|n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)))))
                    },
                )
                .memory(Memory::Read),
            Self::VHistReg {
                input,
                mask_q,
                kind,
                ..
            } => query.portable(
                || *kind < 3,
                |out| {
                    out.push(*input);
                    out.extend(*mask_q);
                    out.extend((0..32).map(|n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)))));
                },
                |out| out.extend((0..32).map(|n| VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n))))),
            ),
            Self::VCondMove {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                pred,
                ..
            } => query.portable(
                || {
                    integer(*pred)
                        && vector(*dst_lo)
                        && vector(*src_lo)
                        && dst_hi.is_none_or(|hi| vector(hi) && vector(*src_hi))
                },
                |out| {
                    out.push(*pred);
                    out.push(*src_lo);
                    out.push(*dst_lo);
                    if let Some(hi) = dst_hi {
                        out.push(*src_hi);
                        out.push(*hi);
                    }
                },
                |out| {
                    out.push(*dst_lo);
                    out.extend(*dst_hi);
                },
            ),
            Self::VPrefixSumQ {
                dst,
                mask_q,
                elem,
                lanes,
            } => query.portable(
                || vector(*dst) && fits(*lanes, *elem, capacity(*dst)),
                |out| out.push(*mask_q),
                |out| out.push(*dst),
            ),
            Self::VShiftV {
                dst,
                src,
                amount,
                elem,
                lanes,
                ..
            } => query.portable(
                || [*dst, *src].into_iter().all(vector) && fits(*lanes, *elem, capacity(*dst)),
                |out| {
                    out.push(*src);
                    out.push(*amount);
                },
                |out| out.push(*dst),
            ),
            Self::VMulShiftSat {
                dst,
                src1,
                src2,
                src_elem,
                lanes,
                ..
            } => query.portable(
                || {
                    [*dst, *src1, *src2].into_iter().all(vector)
                        && *lanes > 0
                        && u32::from(*lanes) * src_elem.bytes() <= 128
                },
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                },
                |out| out.push(*dst),
            ),
            Self::VNarrowShiftSat {
                dst,
                src_lo,
                src_hi,
                src_elem,
                amount,
                sat,
                ..
            } => query.portable(
                || {
                    vector(*dst)
                        && scalar_source(amount)
                        && *sat < 3
                        && matches!(src_elem, VecElementType::I16 | VecElementType::I32)
                },
                |out| {
                    out.push(*src_lo);
                    out.push(*src_hi);
                    out.extend(amount.register());
                },
                |out| out.push(*dst),
            ),
            Self::VSatDW {
                dst,
                src_lo,
                src_hi,
            } => query.portable(
                || vector(*dst),
                |out| {
                    out.push(*src_lo);
                    out.push(*src_hi);
                },
                |out| out.push(*dst),
            ),
            Self::VNarrowShiftV {
                dst,
                src_lo,
                src_hi,
                amount,
                ..
            } => query.portable(
                || vector(*dst),
                |out| {
                    out.push(*src_lo);
                    out.push(*src_hi);
                    out.push(*amount);
                },
                |out| out.push(*dst),
            ),
            Self::VMulSubLane {
                dst,
                src1,
                src2,
                acc,
                ..
            }
            | Self::VMulEvenWiden {
                dst,
                src1,
                src2,
                acc,
                ..
            } => query.portable(
                || [*dst, *src1, *src2].into_iter().all(vector),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                    if *acc {
                        out.push(*dst);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::VMulWord64Pair {
                dst_lo,
                dst_hi,
                src1,
                src2,
                mode,
            } => query.portable(
                || [*src1, *src2, *dst_lo, *dst_hi].into_iter().all(vector),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                    if *mode == 1 {
                        out.push(*dst_lo);
                        out.push(*dst_hi);
                    }
                },
                |out| out.extend([*dst_lo, *dst_hi]),
            ),
            Self::VPairPairReduceMul {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2_lo,
                src2_hi,
                ..
            } => query.portable(
                || [*dst_lo, *dst_hi].into_iter().all(vector),
                |out| {
                    out.push(*src_lo);
                    out.push(*src_hi);
                    out.push(*src2_lo);
                    out.push(*src2_hi);
                },
                |out| out.extend([*dst_lo, *dst_hi]),
            ),
            Self::VPairReduceMul {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2,
                acc,
                ..
            }
            | Self::VSlideReduceMul {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2,
                acc,
                ..
            }
            | Self::VRotReduceMulPair {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2,
                acc,
                ..
            } => query.portable(
                || [*src2, *dst_lo, *dst_hi].into_iter().all(vector),
                |out| {
                    out.push(*src_lo);
                    out.push(*src_hi);
                    out.push(*src2);
                    if *acc {
                        out.push(*dst_lo);
                        out.push(*dst_hi);
                    }
                },
                |out| out.extend([*dst_lo, *dst_hi]),
            ),
            Self::VReduceMul {
                dst,
                src1,
                src2,
                taps,
                acc,
                ..
            } => query.portable(
                || [*dst, *src1, *src2].into_iter().all(vector) && matches!(taps, 1 | 2 | 4),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                    if *acc {
                        out.push(*dst);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::VShift {
                dst,
                src,
                amount,
                elem,
                lanes,
                ..
            } => query.portable(
                || {
                    [*dst, *src].into_iter().all(vector)
                        && scalar_source(amount)
                        && fits(*lanes, *elem, capacity(*dst))
                },
                |out| {
                    out.push(*src);
                    out.extend(amount.register());
                },
                |out| out.push(*dst),
            ),
            Self::VCmp {
                dst,
                src1,
                src2,
                elem,
                lanes,
                ..
            } => query
                .portable(
                    || {
                        vector(*dst)
                            && vector(*src1)
                            && (vector(*src2) || *src2 == VReg::Imm(0))
                            && fits(*lanes, *elem, capacity(*dst))
                    },
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                    },
                    |out| out.push(*dst),
                )
                .fp(matches!(
                    elem,
                    VecElementType::F16 | VecElementType::F32 | VecElementType::F64
                )),
            Self::VMov { dst, src, .. } => query.portable(
                || vector(*src) && vector(*dst),
                |out| out.push(*src),
                |out| out.push(*dst),
            ),
            Self::VInsertLane {
                dst,
                vec,
                scalar,
                lane,
                elem,
            } => query.portable(
                || vector(*vec) && vector(*dst) && u32::from(*lane) < capacity(*vec) / elem.bytes(),
                |out| {
                    out.push(*vec);
                    out.push(*scalar);
                },
                |out| out.push(*dst),
            ),
            Self::VExtractLane {
                dst,
                vec,
                lane,
                elem,
                ..
            } => query.portable(
                || vector(*vec) && u32::from(*lane) < capacity(*vec) / elem.bytes(),
                |out| out.push(*vec),
                |out| out.push(*dst),
            ),
            Self::VShuffle {
                dst,
                src1,
                src2,
                indices,
                elem,
                lanes,
            } => query.portable(
                || [*dst, *src1].into_iter().all(vector) && fits(*lanes, *elem, capacity(*dst)),
                |out| {
                    out.push(*src1);
                    if let Some(s2) = src2 {
                        out.push(*s2);
                    }
                    out.push(*indices);
                },
                |out| out.push(*dst),
            ),
            Self::VInterleave {
                dst,
                src1,
                src2,
                elem,
                lanes,
                block_lanes,
                ..
            }
            | Self::VHorizontalBin {
                dst,
                src1,
                src2,
                elem,
                lanes,
                block_lanes,
                ..
            } => query.portable(
                || {
                    [*dst, *src1, *src2].into_iter().all(vector)
                        && fits(*lanes, *elem, capacity(*dst))
                        && *block_lanes != 0
                        && lanes.is_multiple_of(*block_lanes)
                },
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                },
                |out| out.push(*dst),
            ),
            Self::VByteShuffle {
                dst,
                src,
                control,
                lanes,
                block_lanes,
            } => query.portable(
                || {
                    [*dst, *src].into_iter().all(vector)
                        && *lanes > 0
                        && u32::from(*lanes) <= 128
                        && *block_lanes != 0
                        && lanes.is_multiple_of(*block_lanes)
                },
                |out| {
                    out.push(*src);
                    out.push(*control);
                },
                |out| out.push(*dst),
            ),
            Self::VLoad { dst, addr, .. } => query
                .portable(
                    || vector(*dst) && address(addr),
                    |out| out.extend(addr.registers()),
                    |out| out.push(*dst),
                )
                .memory(Memory::Read),
            Self::PredVLoad {
                dst, cond, addr, ..
            } => query
                .portable(
                    || vector(*dst) && address(addr),
                    |out| {
                        out.push(*dst);
                        out.push(*cond);
                        out.extend(addr.registers());
                    },
                    |out| out.push(*dst),
                )
                .memory(Memory::Read)
                .conditional(),
            Self::VStore { src, addr, .. } => query
                .portable(
                    || vector(*src) && address(addr),
                    |out| {
                        out.push(*src);
                        out.extend(addr.registers());
                    },
                    |_| {},
                )
                .memory(Memory::Write),
            Self::IoIn { dst, port, width } => query
                .portable(
                    || width.bytes() <= 4,
                    |out| out.push(*port),
                    |out| out.push(*dst),
                )
                .observable(),
            Self::IoOut { port, value, width } => query
                .portable(
                    || width.bytes() <= 4,
                    |out| {
                        out.push(*port);
                        out.push(*value);
                    },
                    |_| {},
                )
                .observable(),
            Self::VBroadcast {
                dst,
                scalar,
                elem,
                lanes,
            } => query.portable(
                || vector(*dst) && fits(*lanes, *elem, capacity(*dst)),
                |out| out.push(*scalar),
                |out| out.push(*dst),
            ),
            Self::VFma {
                dst,
                src1,
                src2,
                acc,
                elem,
                lanes,
                ..
            } => query
                .portable(
                    || {
                        [*dst, *src1, *src2].into_iter().all(vector)
                            && fits(*lanes, *elem, capacity(*dst))
                    },
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                        out.push(*acc);
                    },
                    |out| out.push(*dst),
                )
                .fp(matches!(
                    elem,
                    VecElementType::F16 | VecElementType::F32 | VecElementType::F64
                )),
            Self::VDotProduct {
                dst,
                acc,
                src1,
                src2,
                mask,
                ..
            }
            | Self::VMultiplyAdd52 {
                dst,
                acc,
                src1,
                src2,
                mask,
                ..
            }
            | Self::VDotProductBF16 {
                dst,
                acc,
                src1,
                src2,
                mask,
                ..
            } => query.portable(
                || [*dst, *src1, *src2].into_iter().all(vector) && mask.is_none_or(mask_reg),
                |out| {
                    out.push(*acc);
                    out.push(*src1);
                    out.push(*src2);
                    out.extend(mask.iter().copied());
                },
                |out| out.push(*dst),
            ),
            Self::VPopcnt { dst, src, mask, .. }
            | Self::VLeadingZeros { dst, src, mask, .. }
            | Self::VConflict { dst, src, mask, .. } => query.portable(
                || [*dst, *src].into_iter().all(vector) && mask.is_none_or(mask_reg),
                |out| {
                    out.push(*src);
                    out.extend(mask.iter().copied());
                },
                |out| out.push(*dst),
            ),
            Self::VPermute {
                dst,
                src1,
                src2,
                indices,
                ..
            } => query.portable(
                || [*dst, *src1].into_iter().all(vector),
                |out| {
                    out.push(*src1);
                    out.extend(src2.iter().copied());
                    out.push(*indices);
                },
                |out| out.push(*dst),
            ),
            Self::VShuffleBitQM {
                dst,
                src,
                indices,
                mask,
                ..
            } => query.portable(
                || mask.is_none_or(mask_reg),
                |out| {
                    out.push(*src);
                    out.push(*indices);
                    out.extend(mask.iter().copied());
                },
                |out| out.push(*dst),
            ),
            Self::VCompress {
                dst,
                src,
                mask,
                zeroing,
                ..
            }
            | Self::VExpand {
                dst,
                src,
                mask,
                zeroing,
                ..
            } => query.portable(
                || [*dst, *src].into_iter().all(vector) && mask.is_none_or(mask_reg),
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
            Self::VCvtFP32ToBF16 {
                dst,
                src1,
                src2,
                mask,
                zeroing,
                ..
            } => query.portable(
                || [*dst, *src1].into_iter().all(vector) && mask.is_none_or(mask_reg),
                |out| {
                    out.push(*src1);
                    if let Some(s2) = src2 {
                        out.push(*s2);
                    }
                    out.extend(mask.iter().copied());
                    if mask.is_some() && !zeroing {
                        out.push(*dst);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::VFP16Arith {
                dst,
                src1,
                src2,
                mask,
                round,
                width,
                lanes,
                zeroing,
                ..
            } => query
                .portable(
                    || {
                        [*dst, *src1, *src2].into_iter().all(vector)
                            && mask.is_none_or(mask_reg)
                            && *lanes > 0
                            && u32::from(*lanes) * 2 <= width.bytes()
                    },
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                        out.extend(mask.iter().copied());
                        if mask.is_some() && !zeroing {
                            out.push(*dst);
                        }
                    },
                    |out| out.push(*dst),
                )
                .fp(*round == FpRoundMode::Dynamic),
            Self::VCvtFpToIntSat {
                dst,
                src,
                mask,
                fp_elem,
                int_elem,
                width,
                truncate,
                round,
                zeroing,
                suppress_exceptions,
                ..
            } => query
                .portable(
                    || [*dst, *src].into_iter().all(vector) && mask.is_none_or(mask_reg),
                    |out| {
                        out.push(*src);
                        if let Some(mask) = mask {
                            out.push(*mask);
                            if !*zeroing {
                                out.push(*dst);
                            }
                        }
                    },
                    |out| out.push(*dst),
                )
                .fp({
                    let widths = x86_sat_fp_to_int_widths(*fp_elem, *int_elem, *width, *truncate);
                    let canonical = widths.is_some_and(|(_, encoded_width)| {
                        x86_sat_fp_to_int_controls(
                            *fp_elem,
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
                    !canonical || (*fp_elem != X86SatFpFormat::BF16 && !*suppress_exceptions)
                }),
            Self::VMinMax {
                dst,
                src1,
                src2,
                mask,
                zeroing,
                suppress_exceptions,
                ..
            } => query
                .portable(
                    || [*dst, *src1, *src2].into_iter().all(vector) && mask.is_none_or(mask_reg),
                    |out| {
                        out.push(*src1);
                        out.push(*src2);
                        out.extend(mask.iter().copied());
                        if mask.is_some() && !zeroing {
                            out.push(*dst);
                        }
                    },
                    |out| out.push(*dst),
                )
                .fp(!*suppress_exceptions),
            Self::VMpsadbw {
                dst,
                src1,
                src2,
                mask,
                zeroing,
                ..
            } => query.portable(
                || [*dst, *src1, *src2].into_iter().all(vector) && mask.is_none_or(mask_reg),
                |out| {
                    out.push(*src1);
                    out.push(*src2);
                    out.extend(mask.iter().copied());
                    if mask.is_some() && !zeroing {
                        out.push(*dst);
                    }
                },
                |out| out.push(*dst),
            ),
            Self::VDotProductExt {
                dst,
                acc,
                src1,
                src2,
                mask,
                zeroing,
                ..
            } => query.portable(
                || [*dst, *src1, *src2].into_iter().all(vector) && mask.is_none_or(mask_reg),
                |out| {
                    out.push(*acc);
                    out.push(*src1);
                    out.push(*src2);
                    out.extend(mask.iter().copied());
                    if mask.is_some() && !zeroing && dst != acc {
                        out.push(*dst);
                    }
                },
                |out| out.push(*dst),
            ),
            _ => unreachable!("incorrect vector family dispatch for {self:?}"),
        }
    }
}
