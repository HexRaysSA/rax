//! Exact AdvSIMD fusions. Every eliminated temporary has one definition and
//! one use within the composition. No virtual value is assigned a guest register.

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{SignExtend, VLaneOp, VReg, VecCmpCond, VecElementType, VecPermuteKind};

use super::Aarch64Lowerer;
use super::fusion::ExactFusion;

fn neon_vector_register(reg: VReg) -> Option<u32> {
    Aarch64Lowerer::fp_reg(reg).ok().map(u32::from)
}

fn neon_integer_shape(elem: VecElementType, lanes: u8) -> Option<(u32, u32)> {
    let (q, size) = Aarch64Lowerer::simd_integer_shape(elem, lanes).ok()?;
    if size == 3 && q == 0 {
        return None;
    }
    Some((q, size))
}

fn neon_copy_fusion(first: &OpKind, second: &OpKind) -> Option<(u32, VReg)> {
    let OpKind::VExtractLane {
        dst: temporary,
        vec: source,
        lane: source_lane,
        elem,
        sign: SignExtend::Zero,
    } = first
    else {
        return None;
    };
    if !matches!(temporary, VReg::Virtual(_)) {
        return None;
    }

    match second {
        OpKind::VBroadcast {
            dst,
            scalar,
            elem: broadcast_elem,
            lanes,
        } => {
            if scalar != temporary || broadcast_elem != elem {
                return None;
            }
            // DUP (element). The scalar form clears the vector above its lane.
            let opcode = if *lanes == 1 {
                0x5e00_0400
            } else {
                let (q, _) = neon_integer_shape(*elem, *lanes)?;
                0x0e00_0400 | (q << 30)
            };
            let (_, imm5) = Aarch64Lowerer::simd_lane_imm5(*elem, *source_lane).ok()?;

            let rd = neon_vector_register(*dst)?;
            let rn = neon_vector_register(*source)?;
            let instruction = opcode | (imm5 << 16) | (rn << 5) | rd;
            Some((instruction, *temporary))
        }
        OpKind::VInsertLane {
            dst,
            vec,
            scalar,
            lane,
            elem: insert_elem,
        } => {
            if scalar != temporary || insert_elem != elem || dst != vec {
                return None;
            }
            let lanes = (16 / elem.bytes()) as u8;
            let (_, size) = neon_integer_shape(*elem, lanes)?;
            if u32::from(*source_lane) >= (16 >> size) || u32::from(*lane) >= (16 >> size) {
                return None;
            }

            let rd = neon_vector_register(*dst)?;
            let rn = neon_vector_register(*source)?;
            let imm5 = (u32::from(*lane) << (size + 1)) | (1 << size);
            let imm4 = u32::from(*source_lane) << size;
            let instruction = 0x6e00_0400 | (imm5 << 16) | (imm4 << 11) | (rn << 5) | rd;
            Some((instruction, *temporary))
        }
        _ => None,
    }
}

fn neon_arithmetic_fusion(first: &OpKind, second: &OpKind) -> Option<(u32, VReg)> {
    let OpKind::VLane {
        dst: temporary,
        src1,
        src2,
        elem,
        lanes,
        op: producer,
        signed,
        set_ovf: false,
    } = first
    else {
        return None;
    };
    if !matches!(temporary, VReg::Virtual(_)) {
        return None;
    }

    let OpKind::VLane {
        dst,
        src1: accumulator,
        src2: intermediate,
        elem: result_elem,
        lanes: result_lanes,
        op: consumer,
        set_ovf: false,
        ..
    } = second
    else {
        return None;
    };
    if intermediate != temporary
        || dst != accumulator
        || result_elem != elem
        || result_lanes != lanes
    {
        return None;
    }

    let (q, size) = neon_integer_shape(*elem, *lanes)?;
    if size == 3 {
        return None;
    }
    let (u, opcode) = match (producer, consumer) {
        (VLaneOp::AbsDiff, VLaneOp::Add) => (u32::from(!signed), 0b01111),
        (VLaneOp::Mul, VLaneOp::Add) => (0, 0b10010),
        (VLaneOp::Mul, VLaneOp::Sub) => (1, 0b10010),
        _ => return None,
    };

    let rd = neon_vector_register(*dst)?;
    let rn = neon_vector_register(*src1)?;
    let rm = neon_vector_register(*src2)?;
    let instruction = 0x0e20_0400
        | (q << 30)
        | (u << 29)
        | (size << 22)
        | (rm << 16)
        | (opcode << 11)
        | (rn << 5)
        | rd;
    Some((instruction, *temporary))
}

fn neon_bit_test_fusion(first: &OpKind, second: &OpKind) -> Option<(u32, VReg)> {
    let OpKind::VLane {
        dst: temporary,
        src1,
        src2,
        elem,
        lanes,
        op: VLaneOp::And,
        set_ovf: false,
        ..
    } = first
    else {
        return None;
    };
    if !matches!(temporary, VReg::Virtual(_)) {
        return None;
    }

    let OpKind::VCmp {
        dst,
        src1: tested,
        src2: VReg::Imm(0),
        cond: VecCmpCond::Ne,
        elem: result_elem,
        lanes: result_lanes,
    } = second
    else {
        return None;
    };
    if tested != temporary || result_elem != elem || result_lanes != lanes {
        return None;
    }

    let shape = Aarch64Lowerer::simd_scalar_or_vector_integer_shape(*elem, *lanes).ok()?;
    let rd = neon_vector_register(*dst)?;
    let rn = neon_vector_register(*src1)?;
    let rm = neon_vector_register(*src2)?;
    let instruction = 0x0e20_8c00 | shape.encoding_bits() | (rm << 16) | (rn << 5) | rd;
    Some((instruction, *temporary))
}

fn neon_pairwise_fusion(ops: &[SmirOp]) -> Option<ExactFusion> {
    let [first, second, third, ..] = ops else {
        return None;
    };
    let OpKind::VPermute2 {
        dst: even,
        src1,
        src2,
        elem,
        lanes,
        kind: VecPermuteKind::Uzp1,
    } = &first.kind
    else {
        return None;
    };
    let OpKind::VPermute2 {
        dst: odd,
        src1: odd_src1,
        src2: odd_src2,
        elem: odd_elem,
        lanes: odd_lanes,
        kind: VecPermuteKind::Uzp2,
    } = &second.kind
    else {
        return None;
    };
    let OpKind::VLane {
        dst,
        src1: combined_even,
        src2: combined_odd,
        elem: result_elem,
        lanes: result_lanes,
        op,
        signed,
        set_ovf: false,
    } = &third.kind
    else {
        return None;
    };
    let operands_match = src1 == odd_src1
        && src2 == odd_src2
        && elem == odd_elem
        && elem == result_elem
        && lanes == odd_lanes
        && lanes == result_lanes
        && even == combined_even
        && odd == combined_odd;
    if !operands_match
        || even == odd
        || !matches!(even, VReg::Virtual(_))
        || !matches!(odd, VReg::Virtual(_))
    {
        return None;
    }
    let (q, size) = neon_integer_shape(*elem, *lanes)?;
    let (u, opcode) = match op {
        VLaneOp::Add => (0, 0b10111),
        VLaneOp::Max if size != 3 => (u32::from(!signed), 0b10100),
        VLaneOp::Min if size != 3 => (u32::from(!signed), 0b10101),
        _ => return None,
    };
    let rd = neon_vector_register(*dst)?;
    let rn = neon_vector_register(*src1)?;
    let rm = neon_vector_register(*src2)?;
    let instruction = 0x0e20_0400
        | (q << 30)
        | (u << 29)
        | (size << 22)
        | (rm << 16)
        | (opcode << 11)
        | (rn << 5)
        | rd;
    Some(ExactFusion {
        instruction,
        consumed: 3,
        temporaries: vec![*even, *odd],
    })
}

fn neon_right_shift_fusion(ops: &[SmirOp]) -> Option<ExactFusion> {
    let [first, second, ..] = ops else {
        return None;
    };
    let OpKind::VBroadcast {
        dst: counts,
        scalar: VReg::Imm(negative_amount),
        elem,
        lanes,
    } = &first.kind
    else {
        return None;
    };
    let OpKind::VLane {
        dst: shifted,
        src1: source,
        src2: shift_counts,
        elem: shift_elem,
        lanes: shift_lanes,
        op: shift_kind,
        signed,
        set_ovf: false,
    } = &second.kind
    else {
        return None;
    };
    let rounded = match shift_kind {
        VLaneOp::ShiftSigned8 => false,
        VLaneOp::ShiftSigned8Rnd => true,
        _ => return None,
    };
    if counts != shift_counts
        || elem != shift_elem
        || lanes != shift_lanes
        || !matches!(counts, VReg::Virtual(_))
    {
        return None;
    }
    let shape = Aarch64Lowerer::simd_scalar_or_vector_integer_shape(*elem, *lanes).ok()?;
    let bits = 8i64 << shape.size;
    if !(-bits..=-1).contains(negative_amount) {
        return None;
    }
    let mut temporaries = vec![*counts];
    let (dst, consumed, opcode) = if matches!(shifted, VReg::Virtual(_)) {
        let OpKind::VLane {
            dst,
            src1: accumulator,
            src2: intermediate,
            elem: result_elem,
            lanes: result_lanes,
            op: VLaneOp::Add,
            set_ovf: false,
            ..
        } = &ops.get(2)?.kind
        else {
            return None;
        };
        if dst != accumulator
            || intermediate != shifted
            || counts == shifted
            || elem != result_elem
            || lanes != result_lanes
        {
            return None;
        }
        temporaries.push(*shifted);
        (*dst, 3, if rounded { 0b00110 } else { 0b00010 })
    } else {
        (*shifted, 2, if rounded { 0b00100 } else { 0b00000 })
    };
    let rd = neon_vector_register(dst)?;
    let rn = neon_vector_register(*source)?;
    let u = u32::from(!signed);
    let encoded_amount = (2 * bits + negative_amount) as u32;
    let register_form = shape.encoding_bits() & !(3 << 22);
    let instruction = 0x0f00_0400
        | register_form
        | (u << 29)
        | (encoded_amount << 16)
        | (opcode << 11)
        | (rn << 5)
        | rd;
    Some(ExactFusion {
        instruction,
        consumed,
        temporaries,
    })
}

pub(super) fn neon_fusion(ops: &[SmirOp]) -> Option<ExactFusion> {
    let [first, second, ..] = ops else {
        return None;
    };
    neon_pairwise_fusion(ops)
        .or_else(|| neon_right_shift_fusion(ops))
        .or_else(|| {
            neon_copy_fusion(&first.kind, &second.kind)
                .or_else(|| neon_arithmetic_fusion(&first.kind, &second.kind))
                .or_else(|| neon_bit_test_fusion(&first.kind, &second.kind))
                .map(|(instruction, temporary)| ExactFusion::two_ops(instruction, temporary))
        })
}
