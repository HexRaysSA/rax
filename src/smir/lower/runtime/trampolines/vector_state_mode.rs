//! Vector-state bridge selection and host-feature gating across SSE2 XMM16,
//! AVX YMM16, AVX-512 K16, and AVX-512 K64 modes.
//!
//! Prior to this module, any directly lowered SMIR vector operation (including
//! baseline SSE2 `MOVDQU`/`PXOR`/`PADDD`/`PMOVMSKB` and AVX/AVX2 ops) forced
//! the full AVX-512 ZMM0-ZMM31 + K0-K7 entry trampoline, causing total JIT
//! fallback on every non-AVX-512 x86-64 host. This module classifies each
//! executable region into the narrowest architecturally sound state bridge so:
//! - Pure legacy SSE/SSE2..SSE4.2/AES/PCLMUL/SHA/GFNI regions use `SseXmm16`
//!   (baseline SSE2 `movdqu xmm0..15`, zero host AVX or AVX-512 required);
//! - Low-register VEX/AVX/AVX2/FMA/F16C/VAES/VPCLMUL/SHA512/SM3/SM4 regions
//!   (including direct vector ops and `VLoad`/`VStore`) use `AvxYmm16` (host
//!   AVX + exact op features, zero host AVX-512 required);
//! - EVEX / ZMM / high-register (`16..=31`) / opmask regions continue to use
//!   `Avx512K16` or `Avx512K64`.

use super::{
    x86_aes_feature_requirements, x86_jit_evex_vsib_memory_sequence,
    x86_jit_legacy_sse_memory_sequence, x86_jit_movdir64b_sequence_len,
    x86_jit_vector_mem_shape_valid, x86_jit_vex_masked_memory_sequence,
    x86_jit_vex_vsib_memory_sequence, x86_mov_mask_feature_requirements,
    x86_native_replay_mode_info, x86_native_vector_smir_op,
    x86_native_vector_uses_k16_opmasks_excluding, x86_packed_shift_feature_requirements,
    x86_packed_shift_imm_feature_requirements, x86_phminposuw_feature_requirements,
    x86_sha512_feature_required, x86_sm3_feature_required, x86_sm4_feature_required,
    x86_vector_byte_shuffle_feature_requirements, x86_vector_integer_abs_feature_requirements,
    x86_vector_integer_arithmetic_feature_requirements,
    x86_vector_integer_average_feature_requirements,
    x86_vector_integer_compare_feature_requirements,
    x86_vector_integer_horizontal_feature_requirements,
    x86_vector_integer_interleave_feature_requirements,
    x86_vector_integer_maddubs_feature_requirements,
    x86_vector_integer_maddwd_feature_requirements, x86_vector_integer_minmax_feature_requirements,
    x86_vector_integer_mul_shift_feature_requirements,
    x86_vector_integer_multiply_feature_requirements, x86_vector_integer_pack_feature_requirements,
    x86_vector_integer_sign_feature_requirements, x86_vector_logic_feature_requirements,
    x86_vector_mpsadbw_feature_requirements, x86_vector_sad_bytes_feature_requirements,
};
use crate::smir::ir::SmirFunction;
use crate::smir::ir::ops::{OpKind, SmirOp, X86OpHint};
use crate::smir::ir::types::{
    ArchReg, BlockId, FpRoundMode, ShiftOp, VReg, VecElementType, VecWidth, X86Reg,
};
use crate::smir::lower::runtime::{
    X86_VECTOR_STATE_INACTIVE, X86_VECTOR_STATE_K16, X86_VECTOR_STATE_K64, X86_VECTOR_STATE_XMM16,
    X86_VECTOR_STATE_YMM16,
};
use std::collections::HashMap;

/// Native host vector-register marshalling bridge required by an x86 region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum X86VectorStateMode {
    /// No native vector operations execute in the region.
    Inactive = 0,
    /// Baseline SSE2 bridge (`XMM0..15` via `movdqu`, zero VEX/EVEX).
    SseXmm16 = 1,
    /// AVX bridge (`YMM0..15` via `vmovdqu` + `vzeroupper`, zero EVEX/AVX-512).
    AvxYmm16 = 2,
    /// AVX-512F bridge (`ZMM0..31` + `K0..7[15:0]` via `kmovw`, no AVX-512BW).
    Avx512K16 = 3,
    /// Full AVX-512F+BW bridge (`ZMM0..31` + full 64-bit `K0..7` via `kmovq`).
    Avx512K64 = 4,
}

impl X86VectorStateMode {
    #[inline]
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::Inactive)
    }

    #[inline]
    pub const fn guest_regs_mode(self) -> u64 {
        match self {
            Self::Inactive => X86_VECTOR_STATE_INACTIVE,
            Self::SseXmm16 => X86_VECTOR_STATE_XMM16,
            Self::AvxYmm16 => X86_VECTOR_STATE_YMM16,
            Self::Avx512K16 => X86_VECTOR_STATE_K16,
            Self::Avx512K64 => X86_VECTOR_STATE_K64,
        }
    }
}

fn reg_is_low_xmm(reg: VReg) -> bool {
    matches!(reg, VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15))))
}

fn reg_is_low_xmm_or_ymm(reg: VReg) -> bool {
    matches!(
        reg,
        VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15) | X86Reg::Ymm(0..=15)))
    )
}

fn reg_is_any_vector_or_opmask(reg: VReg) -> bool {
    matches!(
        reg,
        VReg::Arch(ArchReg::X86(
            X86Reg::Xmm(_) | X86Reg::Ymm(_) | X86Reg::Zmm(_) | X86Reg::K(_)
        ))
    )
}

fn op_vector_regs_all(op: &SmirOp, pred: fn(VReg) -> bool) -> bool {
    op.kind
        .dests()
        .into_iter()
        .chain(op.kind.source_vregs())
        .filter(|&r| reg_is_any_vector_or_opmask(r))
        .all(pred)
}

fn x86_host_supports_avx512_opmask(opmask: &crate::smir::ir::ops::X86OpmaskOp) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && (!crate::smir::lower::x86_64::x86_opmask_needs_avx512dq(opmask)
                || std::is_x86_feature_detected!("avx512dq"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = opmask;
        false
    }
}

fn x86_host_has_avx512f() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Classify the narrowest host vector bridge that can execute a single directly
/// lowered SMIR vector operation (assuming it passed `x86_native_vector_smir_op`
/// or `x86_jit_vector_mem_shape_valid`).
pub(crate) fn x86_direct_vector_op_state_mode(op: &SmirOp) -> X86VectorStateMode {
    if let OpKind::X86Opmask(opmask) = &op.kind {
        return if x86_host_supports_avx512_opmask(opmask) {
            X86VectorStateMode::Avx512K64
        } else {
            // Software GPR opmask lowering operates directly on `GuestRegs.k[]`
            // and requires zero AVX/AVX-512 silicon; `SseXmm16` activates
            // `uses_vector` so `X86_64Vcpu` marshals `GuestRegs.k[0..8]`.
            X86VectorStateMode::SseXmm16
        };
    }
    if crate::smir::lower::x86_64::avx10::x86_avx10_sw_bridge_eligible(op) {
        return if crate::smir::lower::x86_64::avx10::X86HostVectorCaps::detect_host()
            .supports_native_avx10_op(&op.kind, op.x86_hint)
        {
            if matches!(op.x86_hint, Some(X86OpHint::VexOp { .. })) {
                X86VectorStateMode::AvxYmm16
            } else {
                X86VectorStateMode::Avx512K64
            }
        } else {
            // Software AVX-512 / AVX10 / VNNI bridge marshals touched ZMM/K/MXCSR
            // slots through `GuestRegs` using baseline x86-64 + SSE2.
            X86VectorStateMode::SseXmm16
        };
    }
    if matches!(op.x86_hint, Some(X86OpHint::EvexOp { .. })) {
        return X86VectorStateMode::Avx512K64;
    }
    if !op_vector_regs_all(op, reg_is_low_xmm_or_ymm) {
        return match &op.kind {
            OpKind::X86Exp2 { .. }
            | OpKind::X86Recip14 { .. }
            | OpKind::X86Rsqrt14 { .. }
            | OpKind::X86Recip28 { .. }
            | OpKind::X86Rsqrt28 { .. } => X86VectorStateMode::Avx512K16,
            _ => X86VectorStateMode::Avx512K64,
        };
    }

    let all_low_xmm = op_vector_regs_all(op, reg_is_low_xmm);
    let is_vex_hint = matches!(op.x86_hint, Some(X86OpHint::VexOp { .. }));
    let is_sse_hint = matches!(
        op.x86_hint,
        Some(X86OpHint::SseOp { .. } | X86OpHint::SseMov { .. })
    );

    match &op.kind {
        OpKind::VLoad { width, .. } | OpKind::VStore { width, .. } => match width {
            VecWidth::V128 if all_low_xmm && !is_vex_hint => X86VectorStateMode::SseXmm16,
            VecWidth::V128 | VecWidth::V256 => X86VectorStateMode::AvxYmm16,
            _ => X86VectorStateMode::Avx512K64,
        },
        OpKind::VMov { width, .. } => match width {
            VecWidth::V128 if all_low_xmm && !is_vex_hint => X86VectorStateMode::SseXmm16,
            VecWidth::V128 | VecWidth::V256 => X86VectorStateMode::AvxYmm16,
            _ => X86VectorStateMode::Avx512K64,
        },
        OpKind::X86MovdQ { .. } => {
            if all_low_xmm && is_sse_hint {
                X86VectorStateMode::SseXmm16
            } else if all_low_xmm && is_vex_hint {
                X86VectorStateMode::AvxYmm16
            } else {
                X86VectorStateMode::Avx512K64
            }
        }
        OpKind::X86MovMask { .. }
        | OpKind::X86Phminposuw { .. }
        | OpKind::VAdd { .. }
        | OpKind::VSub { .. }
        | OpKind::VAddSubSat { .. }
        | OpKind::VMul { .. }
        | OpKind::VUnary { .. }
        | OpKind::VCmp { .. }
        | OpKind::VInterleave { .. }
        | OpKind::VPackSat { .. }
        | OpKind::VByteShuffle { .. }
        | OpKind::VHorizontalBin { .. }
        | OpKind::VMulShiftSat { .. }
        | OpKind::VLane { .. }
        | OpKind::VSadBytes { .. }
        | OpKind::VAnd { .. }
        | OpKind::VAndNot { .. }
        | OpKind::VOr { .. }
        | OpKind::VXor { .. } => {
            if all_low_xmm && (is_sse_hint || op.x86_hint.is_none()) {
                X86VectorStateMode::SseXmm16
            } else {
                X86VectorStateMode::AvxYmm16
            }
        }
        OpKind::VMpsadbw {
            width,
            mask,
            zeroing,
            ..
        } => {
            if mask.is_some() || *zeroing || *width == VecWidth::V512 {
                X86VectorStateMode::Avx512K64
            } else if all_low_xmm && is_sse_hint {
                X86VectorStateMode::SseXmm16
            } else if is_vex_hint {
                X86VectorStateMode::AvxYmm16
            } else {
                X86VectorStateMode::Avx512K64
            }
        }
        OpKind::VDotProduct {
            acc,
            mask,
            zeroing,
            width,
            ..
        } => {
            // Only non-accumulating classic PMADDUBSW/PMADDWD lower via SSE/VEX;
            // accumulating VNNI forms emit EVEX.
            if *acc == VReg::Imm(0) && mask.is_none() && !*zeroing && *width != VecWidth::V512 {
                if all_low_xmm && is_sse_hint {
                    X86VectorStateMode::SseXmm16
                } else if is_vex_hint {
                    X86VectorStateMode::AvxYmm16
                } else {
                    X86VectorStateMode::Avx512K64
                }
            } else {
                X86VectorStateMode::Avx512K64
            }
        }
        OpKind::X86PackedIntToFp {
            mask,
            int_elem,
            signed,
            src_width,
            dst_width,
            mask_zeroing,
            round,
            suppress_exceptions,
            ..
        } => {
            if mask.is_some()
                || *mask_zeroing
                || *round != FpRoundMode::Dynamic
                || *suppress_exceptions
                || !*signed
                || *int_elem != VecElementType::I32
                || *src_width == VecWidth::V512
                || *dst_width == VecWidth::V512
            {
                X86VectorStateMode::Avx512K64
            } else if is_vex_hint {
                X86VectorStateMode::AvxYmm16
            } else if op.x86_hint.is_none() && all_low_xmm {
                X86VectorStateMode::SseXmm16
            } else {
                X86VectorStateMode::Avx512K64
            }
        }
        OpKind::X86PackedFpToInt {
            mask,
            int_elem,
            signed,
            src_width,
            dst_width,
            mask_zeroing,
            round,
            suppress_exceptions,
            ..
        } => {
            if mask.is_some()
                || *mask_zeroing
                || *round != FpRoundMode::Dynamic
                || *suppress_exceptions
                || !*signed
                || *int_elem != VecElementType::I32
                || *src_width == VecWidth::V512
                || *dst_width == VecWidth::V512
            {
                X86VectorStateMode::Avx512K64
            } else if is_vex_hint {
                X86VectorStateMode::AvxYmm16
            } else if op.x86_hint.is_none() && all_low_xmm {
                X86VectorStateMode::SseXmm16
            } else {
                X86VectorStateMode::Avx512K64
            }
        }
        // `avx10/ops_int.rs` lowers low-register 128/256-bit forms with VEX.
        OpKind::X86Aes {
            width: VecWidth::V128 | VecWidth::V256,
            ..
        }
        | OpKind::X86Sha512Msg1 { .. }
        | OpKind::X86Sha512Msg2 { .. }
        | OpKind::X86Sha512Rounds2 { .. }
        | OpKind::X86Sm3Msg1 { .. }
        | OpKind::X86Sm3Msg2 { .. }
        | OpKind::X86Sm3Rounds2 { .. }
        | OpKind::X86Sm4 {
            width: VecWidth::V128 | VecWidth::V256,
            ..
        } => X86VectorStateMode::AvxYmm16,
        OpKind::X86PackedShiftImm {
            width: VecWidth::V128 | VecWidth::V256,
            elem,
            shift,
            ..
        }
        | OpKind::X86PackedShift {
            width: VecWidth::V128 | VecWidth::V256,
            elem,
            shift,
            ..
        } => {
            if *elem == VecElementType::I64 && *shift == ShiftOp::Asr {
                X86VectorStateMode::Avx512K64
            } else {
                X86VectorStateMode::AvxYmm16
            }
        }
        OpKind::X86Exp2 { .. }
        | OpKind::X86Recip14 { .. }
        | OpKind::X86Rsqrt14 { .. }
        | OpKind::X86Recip28 { .. }
        | OpKind::X86Rsqrt28 { .. } => X86VectorStateMode::Avx512K16,
        _ => X86VectorStateMode::Avx512K64,
    }
}

fn collect_direct_native_vector_ops<'a>(
    func: &'a SmirFunction,
    excluded: &HashMap<BlockId, u64>,
) -> Vec<&'a SmirOp> {
    let mut out = Vec::new();
    for block in func
        .blocks
        .iter()
        .filter(|block| !excluded.contains_key(&block.id))
    {
        if !block
            .ops
            .iter()
            .any(|op| x86_native_vector_smir_op(op) || x86_jit_vector_mem_shape_valid(&op.kind))
        {
            continue;
        }
        let replay = crate::smir::ir::x86_native_replay_spans(block, &func.x86_instruction_bytes);
        let mut virtual_definitions = HashMap::new();
        let mut virtual_uses = HashMap::new();
        for op in &block.ops {
            for reg in op.kind.dests() {
                if matches!(reg, VReg::Virtual(_)) {
                    *virtual_definitions.entry(reg).or_insert(0usize) += 1;
                }
            }
            for reg in op.kind.source_vregs() {
                if matches!(reg, VReg::Virtual(_)) {
                    *virtual_uses.entry(reg).or_insert(0usize) += 1;
                }
            }
        }
        let mut index = 0usize;
        while index < block.ops.len() {
            if let Some(span) = replay.get(&index)
                && !(span.end == index + 1
                    && crate::smir::lower::x86_64::avx10::x86_avx10_sw_bridge_active_on_host(
                        &block.ops[index],
                    ))
            {
                index = span.end;
                continue;
            }
            if let Some(sequence) = x86_jit_evex_vsib_memory_sequence(
                block,
                index,
                true,
                &func.x86_instruction_bytes,
                &virtual_definitions,
                &virtual_uses,
            ) {
                index += sequence.consumed;
                continue;
            }
            if let Some(sequence) = x86_jit_vex_vsib_memory_sequence(
                block,
                index,
                true,
                &func.x86_instruction_bytes,
                &virtual_definitions,
                &virtual_uses,
            ) {
                index += sequence.consumed;
                continue;
            }
            if let Some(sequence) = x86_jit_vex_masked_memory_sequence(
                block,
                index,
                true,
                &func.x86_instruction_bytes,
                &virtual_definitions,
                &virtual_uses,
            ) {
                index += sequence.consumed;
                continue;
            }
            if let Some(sequence) = x86_jit_legacy_sse_memory_sequence(
                block,
                index,
                true,
                &func.x86_instruction_bytes,
                &virtual_definitions,
                &virtual_uses,
            ) {
                index += sequence.consumed;
                continue;
            }
            if let Some(consumed) = x86_jit_movdir64b_sequence_len(
                block,
                index,
                true,
                &virtual_definitions,
                &virtual_uses,
            ) {
                index += consumed;
                continue;
            }
            let op = &block.ops[index];
            if x86_native_vector_smir_op(op) || x86_jit_vector_mem_shape_valid(&op.kind) {
                out.push(op);
            }
            index += 1;
        }
    }
    out
}

/// Select the narrowest vector-state bridge for `func` excluding exit blocks.
pub fn x86_native_vector_state_mode_excluding(
    func: &SmirFunction,
    excluded: &HashMap<BlockId, u64>,
) -> X86VectorStateMode {
    let info = x86_native_replay_mode_info(func, excluded);
    let replay = info.requirements;
    let direct_ops = collect_direct_native_vector_ops(func, excluded);

    if !replay.any && direct_ops.is_empty() {
        return X86VectorStateMode::Inactive;
    }

    let allow_sw_evex_vsib = !x86_host_has_avx512f();
    let mut mode = if replay.any {
        if info.all_spans_support_sse_xmm16
            || (allow_sw_evex_vsib && info.all_spans_support_sse_xmm16_with_sw_evex_vsib)
        {
            X86VectorStateMode::SseXmm16
        } else if replay.all_spans_support_avx_ymm16
            || (allow_sw_evex_vsib && info.all_spans_support_avx_ymm16_with_sw_evex_vsib)
        {
            X86VectorStateMode::AvxYmm16
        } else {
            X86VectorStateMode::Avx512K64
        }
    } else {
        X86VectorStateMode::SseXmm16
    };

    for op in direct_ops {
        let op_mode = x86_direct_vector_op_state_mode(op);
        if op_mode > mode {
            mode = op_mode;
        }
    }

    if mode >= X86VectorStateMode::Avx512K16 {
        if x86_native_vector_uses_k16_opmasks_excluding(func, excluded) {
            X86VectorStateMode::Avx512K16
        } else {
            X86VectorStateMode::Avx512K64
        }
    } else {
        mode
    }
}

/// Check whether the current host supports every vector feature required by
/// `func` under the selected [`X86VectorStateMode`].
///
/// Unlike the legacy AVX-512-only path, `SseXmm16` requires zero AVX/AVX-512
/// features and `AvxYmm16` requires host `avx` plus exact op features without
/// requiring host `avx512f` or `avx512bw`.
pub fn x86_native_vector_mode_features_supported_excluding(
    func: &SmirFunction,
    excluded: &HashMap<BlockId, u64>,
    mode: X86VectorStateMode,
) -> bool {
    match mode {
        X86VectorStateMode::Inactive => true,
        X86VectorStateMode::Avx512K16 | X86VectorStateMode::Avx512K64 => {
            // Match control.rs: only directly lowered ops and single-op replay
            // spans can use the helper. Multi-op replay still needs its ISA.
            let software = collect_direct_native_vector_ops(func, excluded)
                .into_iter()
                .filter(|op| {
                    crate::smir::lower::x86_64::avx10::x86_avx10_sw_bridge_active_on_host(op)
                })
                .map(std::ptr::from_ref)
                .collect();
            super::vector::avx512_features_supported(func, excluded, &software)
        }
        X86VectorStateMode::SseXmm16 | X86VectorStateMode::AvxYmm16 => {
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = (func, excluded);
                return false;
            }
            #[cfg(target_arch = "x86_64")]
            {
                let mut replay = x86_native_replay_mode_info(func, excluded).requirements;
                if mode == X86VectorStateMode::SseXmm16 {
                    // Legacy SSE register replay spans and EVEX VSIB spans mark
                    // `needs_avx = true` for the historical YMM16/AVX-512
                    // bridges; clear that bridge bit when running under `SseXmm16`.
                    replay.needs_avx = false;
                }
                if replay.any && !replay.x86_host_supported() {
                    return false;
                }

                let mut needs_avx = mode == X86VectorStateMode::AvxYmm16;
                let mut needs_avx2 = false;
                let mut needs_ssse3 = false;
                let mut needs_sse41 = false;
                let mut needs_sse42 = false;
                let mut needs_aes = false;
                let mut needs_vaes = false;
                let mut needs_sha512 = false;
                let mut needs_sm3 = false;
                let mut needs_sm4 = false;

                for op in collect_direct_native_vector_ops(func, excluded) {
                    if crate::smir::lower::x86_64::avx10::x86_avx10_sw_bridge_active_on_host(op) {
                        continue;
                    }
                    let kind = &op.kind;
                    let (aes, vaes, _) = x86_aes_feature_requirements(kind);
                    let (shift_avx, shift_avx2, _) =
                        x86_packed_shift_imm_feature_requirements(kind);
                    let (count_avx, count_avx2, _) = x86_packed_shift_feature_requirements(kind);
                    let (logic_avx, logic_avx2, _, _) = x86_vector_logic_feature_requirements(op);
                    let (int_arith_avx, int_arith_avx2, _) =
                        x86_vector_integer_arithmetic_feature_requirements(op);
                    let (mul_sse41, mul_avx, mul_avx2, _, _) =
                        x86_vector_integer_multiply_feature_requirements(op);
                    let (abs_ssse3, abs_avx, abs_avx2, _) =
                        x86_vector_integer_abs_feature_requirements(op);
                    let (cmp_sse41, cmp_sse42, cmp_avx, cmp_avx2) =
                        x86_vector_integer_compare_feature_requirements(op);
                    let (interleave_avx, interleave_avx2, _) =
                        x86_vector_integer_interleave_feature_requirements(op);
                    let (pack_sse41, pack_avx, pack_avx2, _) =
                        x86_vector_integer_pack_feature_requirements(op);
                    let (byte_shuffle_ssse3, byte_shuffle_avx, byte_shuffle_avx2, _) =
                        x86_vector_byte_shuffle_feature_requirements(op);
                    let (horizontal_ssse3, horizontal_avx, horizontal_avx2) =
                        x86_vector_integer_horizontal_feature_requirements(op);
                    let (mul_shift_ssse3, mul_shift_avx, mul_shift_avx2, _) =
                        x86_vector_integer_mul_shift_feature_requirements(op);
                    let (average_avx, average_avx2, _) =
                        x86_vector_integer_average_feature_requirements(op);
                    let (sign_ssse3, sign_avx, sign_avx2) =
                        x86_vector_integer_sign_feature_requirements(op);
                    let (minmax_sse41, minmax_avx, minmax_avx2, _) =
                        x86_vector_integer_minmax_feature_requirements(op);
                    let (sad_bytes_avx, sad_bytes_avx2, _) =
                        x86_vector_sad_bytes_feature_requirements(op);
                    let (phminposuw_sse41, phminposuw_avx) =
                        x86_phminposuw_feature_requirements(op);
                    let (mov_mask_avx, mov_mask_avx2) = x86_mov_mask_feature_requirements(op);
                    let (mpsadbw_sse41, mpsadbw_avx, mpsadbw_avx2) =
                        x86_vector_mpsadbw_feature_requirements(op);
                    let (maddubs_ssse3, maddubs_avx, maddubs_avx2, _) =
                        x86_vector_integer_maddubs_feature_requirements(op);
                    let (maddwd_avx, maddwd_avx2, _) =
                        x86_vector_integer_maddwd_feature_requirements(op);

                    let vex_hint = matches!(op.x86_hint, Some(X86OpHint::VexOp { .. }));
                    needs_avx |= vex_hint
                        || shift_avx
                        || count_avx
                        || logic_avx
                        || int_arith_avx
                        || mul_avx
                        || abs_avx
                        || cmp_avx
                        || interleave_avx
                        || pack_avx
                        || byte_shuffle_avx
                        || horizontal_avx
                        || mul_shift_avx
                        || average_avx
                        || sign_avx
                        || minmax_avx
                        || sad_bytes_avx
                        || phminposuw_avx
                        || mov_mask_avx
                        || mpsadbw_avx
                        || maddubs_avx
                        || maddwd_avx
                        || aes
                        || vaes
                        || x86_sm3_feature_required(kind)
                        || x86_sm4_feature_required(kind);
                    needs_avx2 |= shift_avx2
                        || count_avx2
                        || logic_avx2
                        || int_arith_avx2
                        || mul_avx2
                        || abs_avx2
                        || cmp_avx2
                        || interleave_avx2
                        || pack_avx2
                        || byte_shuffle_avx2
                        || horizontal_avx2
                        || mul_shift_avx2
                        || average_avx2
                        || sign_avx2
                        || minmax_avx2
                        || sad_bytes_avx2
                        || mov_mask_avx2
                        || mpsadbw_avx2
                        || maddubs_avx2
                        || maddwd_avx2
                        || x86_sha512_feature_required(kind);
                    needs_ssse3 |= abs_ssse3
                        || byte_shuffle_ssse3
                        || horizontal_ssse3
                        || mul_shift_ssse3
                        || sign_ssse3
                        || maddubs_ssse3;
                    needs_sse41 |= mul_sse41
                        || cmp_sse41
                        || pack_sse41
                        || minmax_sse41
                        || phminposuw_sse41
                        || mpsadbw_sse41;
                    needs_sse42 |= cmp_sse42;
                    needs_aes |= aes;
                    needs_vaes |= vaes;
                    needs_sha512 |= x86_sha512_feature_required(kind);
                    needs_sm3 |= x86_sm3_feature_required(kind);
                    needs_sm4 |= x86_sm4_feature_required(kind);
                }

                (!needs_ssse3 || std::is_x86_feature_detected!("ssse3"))
                    && (!needs_sse41 || std::is_x86_feature_detected!("sse4.1"))
                    && (!needs_sse42 || std::is_x86_feature_detected!("sse4.2"))
                    && (!needs_avx || std::is_x86_feature_detected!("avx"))
                    && (!needs_avx2 || std::is_x86_feature_detected!("avx2"))
                    && (!needs_aes || std::is_x86_feature_detected!("aes"))
                    && (!needs_vaes || std::is_x86_feature_detected!("vaes"))
                    && (!needs_sha512 || std::is_x86_feature_detected!("sha512"))
                    && (!needs_sm3 || std::is_x86_feature_detected!("sm3"))
                    && (!needs_sm4 || std::is_x86_feature_detected!("sm4"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smir::ir::ops::{X86SsePrefix, X86VecMap};
    use crate::smir::ir::types::{Address, FunctionId, OpId, OpWidth};
    use crate::smir::ir::{SmirBlock, Terminator};
    use crate::smir::lower::SmirLowerer;
    use crate::smir::lower::runtime::{ExecMem, GuestRegs};
    use crate::smir::lower::x86_64::X86_64Lowerer;

    fn xmm(n: u8) -> VReg {
        VReg::Arch(ArchReg::X86(X86Reg::Xmm(n)))
    }
    fn ymm(n: u8) -> VReg {
        VReg::Arch(ArchReg::X86(X86Reg::Ymm(n)))
    }
    fn zmm(n: u8) -> VReg {
        VReg::Arch(ArchReg::X86(X86Reg::Zmm(n)))
    }
    fn gpr(r: X86Reg) -> VReg {
        VReg::Arch(ArchReg::X86(r))
    }

    fn hinted_op(id: u16, pc: u64, kind: OpKind, hint: X86OpHint) -> SmirOp {
        let mut op = SmirOp::new(OpId(id), pc, kind);
        op.x86_hint = Some(hint);
        op
    }

    fn single_block_fn(id: u32, pc: u64, ops: Vec<SmirOp>) -> SmirFunction {
        let mut block = SmirBlock::new(BlockId(0), pc);
        block.ops = ops;
        block.set_terminator(Terminator::Return { values: vec![] });
        let mut func = SmirFunction::new(FunctionId(id), BlockId(0), pc);
        func.add_block(block);
        func
    }

    #[test]
    fn direct_sse_vex_evex_classification_selects_narrowest_bridge() {
        let excluded = HashMap::new();

        // 1. Direct legacy SSE2 VLoad + VAdd + X86MovMask -> SseXmm16
        let sse_func = single_block_fn(
            0,
            0x1000,
            vec![
                hinted_op(
                    0,
                    0x1000,
                    OpKind::VLoad {
                        dst: xmm(0),
                        addr: Address::Direct(gpr(X86Reg::Rdi)),
                        width: VecWidth::V128,
                    },
                    X86OpHint::SseMov {
                        prefix: X86SsePrefix::Rep,
                        opcode: 0x6F,
                    },
                ),
                hinted_op(
                    1,
                    0x1004,
                    OpKind::VAdd {
                        dst: xmm(0),
                        src1: xmm(0),
                        src2: xmm(1),
                        elem: VecElementType::I32,
                        lanes: 4,
                    },
                    X86OpHint::SseOp {
                        prefix: X86SsePrefix::OpSize,
                        opcode: 0xFE,
                    },
                ),
                hinted_op(
                    2,
                    0x1008,
                    OpKind::X86MovMask {
                        dst: gpr(X86Reg::Rax),
                        src: xmm(0),
                        elem: VecElementType::I8,
                        lanes: 16,
                        dst_width: OpWidth::W32,
                    },
                    X86OpHint::SseOp {
                        prefix: X86SsePrefix::OpSize,
                        opcode: 0xD7,
                    },
                ),
            ],
        );
        assert_eq!(
            x86_native_vector_state_mode_excluding(&sse_func, &excluded),
            X86VectorStateMode::SseXmm16
        );
        #[cfg(target_arch = "x86_64")]
        assert!(x86_native_vector_mode_features_supported_excluding(
            &sse_func,
            &excluded,
            X86VectorStateMode::SseXmm16,
        ));

        // 2. Direct VEX AVX2 VLoad(V256) + VAdd(V256) -> AvxYmm16 (no AVX-512)
        let avx2_func = single_block_fn(
            1,
            0x2000,
            vec![
                hinted_op(
                    0,
                    0x2000,
                    OpKind::VLoad {
                        dst: ymm(0),
                        addr: Address::Direct(gpr(X86Reg::Rdi)),
                        width: VecWidth::V256,
                    },
                    X86OpHint::VexOp {
                        map: X86VecMap::Map0F,
                        pp: X86SsePrefix::Rep,
                        opcode: 0x6F,
                        width: VecWidth::V256,
                        w: false,
                    },
                ),
                hinted_op(
                    1,
                    0x2004,
                    OpKind::VAdd {
                        dst: ymm(0),
                        src1: ymm(0),
                        src2: ymm(1),
                        elem: VecElementType::I32,
                        lanes: 8,
                    },
                    X86OpHint::VexOp {
                        map: X86VecMap::Map0F,
                        pp: X86SsePrefix::OpSize,
                        opcode: 0xFE,
                        width: VecWidth::V256,
                        w: false,
                    },
                ),
            ],
        );
        assert_eq!(
            x86_native_vector_state_mode_excluding(&avx2_func, &excluded),
            X86VectorStateMode::AvxYmm16
        );
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            x86_native_vector_mode_features_supported_excluding(
                &avx2_func,
                &excluded,
                X86VectorStateMode::AvxYmm16,
            ),
            std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("avx2")
        );

        // 3. Direct EVEX ZMM -> Avx512K64
        let evex_func = single_block_fn(
            2,
            0x3000,
            vec![hinted_op(
                0,
                0x3000,
                OpKind::VAdd {
                    dst: zmm(0),
                    src1: zmm(0),
                    src2: zmm(1),
                    elem: VecElementType::I32,
                    lanes: 16,
                },
                X86OpHint::EvexOp {
                    map: X86VecMap::Map0F,
                    pp: X86SsePrefix::OpSize,
                    opcode: 0xFE,
                    width: VecWidth::V512,
                    w: false,
                },
            )],
        );
        assert_eq!(
            x86_native_vector_state_mode_excluding(&evex_func, &excluded),
            X86VectorStateMode::Avx512K64
        );

        // An AVX10 helper beside a native ZMM add must retain the add's
        // hardware requirements without requiring native AVX10.2.
        let mut mixed = evex_func.clone();
        let minmax = SmirOp::new(
            OpId(1),
            0x3006,
            OpKind::VMinMax {
                dst: zmm(2),
                src1: zmm(2),
                src2: zmm(3),
                mask: None,
                elem: VecElementType::F32,
                width: VecWidth::V512,
                imm: 1,
                scalar: false,
                suppress_exceptions: false,
                zeroing: false,
            },
        );
        if crate::smir::lower::x86_64::avx10::x86_avx10_sw_bridge_active_on_host(&minmax) {
            mixed.blocks[0].ops.push(minmax);
            let mode = x86_native_vector_state_mode_excluding(&mixed, &excluded);
            assert_eq!(mode, X86VectorStateMode::Avx512K64);
            assert_eq!(
                x86_native_vector_mode_features_supported_excluding(&mixed, &excluded, mode),
                x86_native_vector_mode_features_supported_excluding(&evex_func, &excluded, mode)
            );
            assert!(
                !super::super::x86_native_vector_features_supported_excluding(&mixed, &excluded)
            );
        }
    }

    #[test]
    fn sse_xmm16_mode_rejects_vex_direct_op_fail_closed() {
        let func = single_block_fn(
            3,
            0x4000,
            vec![hinted_op(
                0,
                0x4000,
                OpKind::VAdd {
                    dst: xmm(0),
                    src1: xmm(0),
                    src2: xmm(1),
                    elem: VecElementType::I32,
                    lanes: 4,
                },
                X86OpHint::VexOp {
                    map: X86VecMap::Map0F,
                    pp: X86SsePrefix::OpSize,
                    opcode: 0xFE,
                    width: VecWidth::V128,
                    w: false,
                },
            )],
        );

        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_sse_xmm16_vector_state(true);
        assert!(lowerer.lower_function(&func).is_err());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sse_xmm16_trampoline_round_trips_xmm16_and_preserves_upper_ymm_zmm_and_k() {
        let func = single_block_fn(
            4,
            0x5000,
            vec![hinted_op(
                0,
                0x5000,
                OpKind::VAdd {
                    dst: xmm(0),
                    src1: xmm(0),
                    src2: xmm(15),
                    elem: VecElementType::I32,
                    lanes: 4,
                },
                X86OpHint::SseOp {
                    prefix: X86SsePrefix::OpSize,
                    opcode: 0xFE,
                },
            )],
        );

        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_sse_xmm16_vector_state(true);
        let lowered = lowerer.lower_function(&func).unwrap();
        let bytes = lowerer.finalize().unwrap();
        assert!(!bytes.contains(&0x62), "emitted EVEX under SSE2 XMM16");
        assert!(!bytes.contains(&0xC4), "emitted VEX3 under SSE2 XMM16");
        assert!(!bytes.contains(&0xC5), "emitted VEX2 under SSE2 XMM16");

        let exec = ExecMem::new(&bytes).unwrap();
        let mut regs = GuestRegs::default();
        regs.vector_active = X86_VECTOR_STATE_XMM16;
        regs.mxcsr = 0x1F80;
        for i in 0..32usize {
            regs.zmm[i] =
                std::array::from_fn(|lane| 0xA000_0000_0000_0000 + (i as u64) * 16 + lane as u64);
        }
        regs.zmm[0][0] = 0x0000_0002_0000_0001;
        regs.zmm[0][1] = 0x0000_0004_0000_0003;
        regs.zmm[15][0] = 0x0000_0020_0000_0010;
        regs.zmm[15][1] = 0x0000_0040_0000_0030;
        regs.k = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];

        let expected_zmm = regs.zmm;
        let expected_k = regs.k;

        exec.run(lowered.entry_offset, &mut regs);

        assert_eq!(regs.zmm[0][0], 0x0000_0022_0000_0011);
        assert_eq!(regs.zmm[0][1], 0x0000_0044_0000_0033);
        // Upper YMM/ZMM lanes of xmm0 AND all other registers must be intact.
        assert_eq!(regs.zmm[0][2..8], expected_zmm[0][2..8]);
        for i in 1..32usize {
            assert_eq!(regs.zmm[i], expected_zmm[i], "zmm{i} perturbed");
        }
        assert_eq!(regs.k, expected_k);
        assert_eq!(regs.mxcsr, 0x1F80);
    }
}
