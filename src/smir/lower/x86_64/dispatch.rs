//! Top-level per-op lowering dispatch (lower_op)

use crate::smir::lower::x86_64::*;
use std::collections::HashMap;

use crate::smir::ir::flags::{FlagSet, FlagUpdate};
use crate::smir::ir::ops::{
    OpKind, SmirOp, X86AdxKind, X86AluEncoding, X86BlsKind, X86CacheControlKind, X86CountKind,
    X86OpHint, X86RepMode, X86SsePrefix, X86StringKind, X86VecAlign, X86VecMap, X86X87ControlKind,
};
use crate::smir::ir::types::{
    Address, ArchReg, BlockId, Condition, DispSize, FenceKind, FpRoundMode, GuestAddr, MemWidth,
    OpWidth, ShiftOp, SignExtend, SrcOperand, VLaneOp, VReg, VecCmpCond, VecElementType,
    VecUnaryOp, VecWidth, X86Reg,
};
use crate::smir::ir::{
    CallTarget, SmirBlock, SmirFunction, Terminator, X86InstructionBytes,
    x86_evex_native_replay_spans,
};

use crate::smir::lower::regalloc::{PhysReg, RegAlloc, RegLocation};
use crate::smir::lower::{
    CodeBuffer, LowerError, LowerResult, RelocKind, RelocTarget, Relocation, SmirLowerer,
    X86_GUEST_APX_ENABLED_OFFSET, X86_GUEST_CALL_FN_OFFSET, X86_GUEST_CPL_OFFSET,
    X86_GUEST_CR0_OFFSET, X86_GUEST_CR4_OFFSET, X86_GUEST_CTX_OFFSET, X86_GUEST_EXIT_PC_OFFSET,
    X86_GUEST_FS_BASE_OFFSET, X86_GUEST_GS_BASE_OFFSET, X86_GUEST_K_OFFSET,
    X86_GUEST_LOAD_FN_OFFSET, X86_GUEST_MXCSR_OFFSET, X86_GUEST_PAIR_LOAD_FN_OFFSET,
    X86_GUEST_PAIR_STORE_FN_OFFSET, X86_GUEST_RFLAGS_OFFSET, X86_GUEST_STORE_FN_OFFSET,
    X86_GUEST_TSC_AUX_OFFSET, X86_GUEST_VEC_LOAD_FN_OFFSET, X86_GUEST_VEC_STORE_FN_OFFSET,
    X86_GUEST_X87_TAG_WORD_OFFSET, X86_GUEST_XCR0_OFFSET, X86_GUEST_XGETBV1_OFFSET,
    X86_GUEST_ZMM_OFFSET, X86_HOST_MXCSR_OFFSET, X86_STATE_PTR_AT_RBP,
};

impl X86_64Lowerer {
    /// Fail-closed scalar width validation before emitter dispatch so W128 or
    /// invalid extension/byte-swap widths never silently emit truncated bytes.
    fn ensure_scalar_op_widths(kind: &OpKind) -> Result<(), LowerError> {
        let check_gpr = |op_name: &'static str, width: OpWidth| -> Result<(), LowerError> {
            match width {
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64 => Ok(()),
                OpWidth::W128 => Err(LowerError::InvalidOperand {
                    op: op_name.to_string(),
                    operand: format!("unsupported width {width:?}"),
                }),
            }
        };
        match kind {
            OpKind::Mov { width, .. } => check_gpr("Mov", *width),
            OpKind::Add { width, .. } => check_gpr("Add", *width),
            OpKind::Sub { width, .. } => check_gpr("Sub", *width),
            OpKind::Adc { width, .. } => check_gpr("Adc", *width),
            OpKind::Sbb { width, .. } => check_gpr("Sbb", *width),
            OpKind::Neg { width, .. } => check_gpr("Neg", *width),
            OpKind::Inc { width, .. } => check_gpr("Inc", *width),
            OpKind::Dec { width, .. } => check_gpr("Dec", *width),
            OpKind::MulU { width, .. } => check_gpr("MulU", *width),
            OpKind::MulS { width, .. } => check_gpr("MulS", *width),
            OpKind::DivU { width, .. } => check_gpr("DivU", *width),
            OpKind::DivS { width, .. } => check_gpr("DivS", *width),
            OpKind::MulAdd { width, .. } => check_gpr("MulAdd", *width),
            OpKind::MulSub { width, .. } => check_gpr("MulSub", *width),
            OpKind::And { width, .. } => check_gpr("And", *width),
            OpKind::Or { width, .. } => check_gpr("Or", *width),
            OpKind::Xor { width, .. } => check_gpr("Xor", *width),
            OpKind::Not { width, .. } => check_gpr("Not", *width),
            OpKind::Shl { width, .. } => check_gpr("Shl", *width),
            OpKind::Shr { width, .. } => check_gpr("Shr", *width),
            OpKind::Sar { width, .. } => check_gpr("Sar", *width),
            OpKind::Rol { width, .. } => check_gpr("Rol", *width),
            OpKind::Ror { width, .. } => check_gpr("Ror", *width),
            OpKind::Rcl { width, .. } => check_gpr("Rcl", *width),
            OpKind::Rcr { width, .. } => check_gpr("Rcr", *width),
            OpKind::Shld { width, .. } => check_gpr("Shld", *width),
            OpKind::Shrd { width, .. } => check_gpr("Shrd", *width),
            OpKind::Cmp { width, .. } => check_gpr("Cmp", *width),
            OpKind::Test { width, .. } => check_gpr("Test", *width),
            OpKind::SetCC { width, .. } => check_gpr("SetCC", *width),
            OpKind::CMove { width, .. } => check_gpr("CMove", *width),
            OpKind::Select { width, .. } => check_gpr("Select", *width),
            OpKind::Bt { width, .. } => check_gpr("Bt", *width),
            OpKind::Bts { width, .. } => check_gpr("Bts", *width),
            OpKind::Btr { width, .. } => check_gpr("Btr", *width),
            OpKind::Btc { width, .. } => check_gpr("Btc", *width),
            OpKind::Clz { width, .. } => check_gpr("Clz", *width),
            OpKind::Ctz { width, .. } => check_gpr("Ctz", *width),
            OpKind::Popcnt { width, .. } => check_gpr("Popcnt", *width),
            OpKind::Rbit { width, .. } => check_gpr("Rbit", *width),
            OpKind::ZeroExtend {
                from_width,
                to_width,
                ..
            } => match (from_width, to_width) {
                (OpWidth::W8, OpWidth::W16 | OpWidth::W32 | OpWidth::W64)
                | (OpWidth::W16, OpWidth::W16 | OpWidth::W32 | OpWidth::W64)
                | (OpWidth::W32, OpWidth::W64) => Ok(()),
                _ => Err(LowerError::InvalidOperand {
                    op: "ZeroExtend".to_string(),
                    operand: format!("unsupported width pair {from_width:?}->{to_width:?}"),
                }),
            },
            OpKind::SignExtend {
                from_width,
                to_width,
                ..
            } => match (from_width, to_width) {
                (OpWidth::W8, OpWidth::W16 | OpWidth::W32 | OpWidth::W64)
                | (OpWidth::W16, OpWidth::W16 | OpWidth::W32 | OpWidth::W64)
                | (OpWidth::W32, OpWidth::W64) => Ok(()),
                _ => Err(LowerError::InvalidOperand {
                    op: "SignExtend".to_string(),
                    operand: format!("unsupported width pair {from_width:?}->{to_width:?}"),
                }),
            },
            _ => Ok(()),
        }
    }

    /// Return the low architectural vector register index (`0..=15`) written by
    /// a directly lowered VEX instruction whose execution under the AVX-YMM16
    /// state bridge must zero its state-backed `ZMM[511:256]` upper half.
    ///
    /// Returns `None` for legacy SSE encodings (which architecturally preserve
    /// upper ZMM lanes), EVEX encodings (which require the full ZMM bridge),
    /// GPR/memory destinations, and helper-backed `VLoad` (whose Rust helper
    /// already updates all 512 bits of `GuestRegs.zmm`).
    fn x86_direct_op_vex_vector_dst(op: &SmirOp, mem_helpers: bool) -> Option<u8> {
        let low_vec = |reg: VReg| match reg {
            VReg::Arch(ArchReg::X86(X86Reg::Xmm(n) | X86Reg::Ymm(n))) if n < 16 => Some(n),
            _ => None,
        };
        let is_vex_hint = matches!(op.x86_hint, Some(X86OpHint::VexOp { .. }));
        let is_evex_hint = matches!(op.x86_hint, Some(X86OpHint::EvexOp { .. }));
        if is_evex_hint {
            return None;
        }
        let any_ymm = op
            .kind
            .dests()
            .into_iter()
            .chain(op.kind.source_vregs())
            .any(|reg| matches!(reg, VReg::Arch(ArchReg::X86(X86Reg::Ymm(0..=15)))));
        let unhinted_vex = op.x86_hint.is_none() && any_ymm;

        match &op.kind {
            OpKind::VLoad { dst, width, .. } => {
                if mem_helpers {
                    None
                } else if is_vex_hint || (op.x86_hint.is_none() && *width == VecWidth::V256) {
                    low_vec(*dst)
                } else {
                    None
                }
            }
            OpKind::VMov { dst, width, .. } => {
                if is_vex_hint || (op.x86_hint.is_none() && *width == VecWidth::V256) {
                    low_vec(*dst)
                } else {
                    None
                }
            }
            OpKind::X86MovdQ { dst, .. } => {
                if is_vex_hint {
                    low_vec(*dst)
                } else {
                    None
                }
            }
            OpKind::X86Aes {
                dst,
                width: VecWidth::V128 | VecWidth::V256,
                ..
            }
            | OpKind::X86Sha512Msg1 { dst, .. }
            | OpKind::X86Sha512Msg2 { dst, .. }
            | OpKind::X86Sha512Rounds2 { dst, .. }
            | OpKind::X86Sm3Msg1 { dst, .. }
            | OpKind::X86Sm3Msg2 { dst, .. }
            | OpKind::X86Sm3Rounds2 { dst, .. }
            | OpKind::X86Sm4 {
                dst,
                width: VecWidth::V128 | VecWidth::V256,
                ..
            }
            | OpKind::FFma { dst, .. }
            | OpKind::VFma { dst, .. } => low_vec(*dst),
            OpKind::X86PackedShiftImm {
                dst,
                width: VecWidth::V128 | VecWidth::V256,
                elem,
                shift,
                ..
            }
            | OpKind::X86PackedShift {
                dst,
                width: VecWidth::V128 | VecWidth::V256,
                elem,
                shift,
                ..
            } => {
                if *elem == VecElementType::I64 && *shift == ShiftOp::Asr {
                    None
                } else {
                    low_vec(*dst)
                }
            }
            OpKind::VAdd { dst, .. }
            | OpKind::VSub { dst, .. }
            | OpKind::VAddSubSat { dst, .. }
            | OpKind::VMax { dst, .. }
            | OpKind::VMin { dst, .. }
            | OpKind::VX86MinMax { dst, .. }
            | OpKind::VDiv { dst, .. }
            | OpKind::VMul { dst, .. }
            | OpKind::VUnary { dst, .. }
            | OpKind::VShift { dst, .. }
            | OpKind::VAnd { dst, .. }
            | OpKind::VAndNot { dst, .. }
            | OpKind::VOr { dst, .. }
            | OpKind::VXor { dst, .. }
            | OpKind::VCmp { dst, .. }
            | OpKind::VInterleave { dst, .. }
            | OpKind::VPackSat { dst, .. }
            | OpKind::VByteShuffle { dst, .. }
            | OpKind::VHorizontalBin { dst, .. }
            | OpKind::VMulShiftSat { dst, .. }
            | OpKind::VLane { dst, .. }
            | OpKind::VSadBytes { dst, .. }
            | OpKind::X86Phminposuw { dst, .. }
            | OpKind::VMpsadbw { dst, .. }
            | OpKind::VDotProduct { dst, .. }
            | OpKind::X86PackedFpConvert { dst, .. }
            | OpKind::X86PackedIntToFp { dst, .. }
            | OpKind::X86PackedFpToInt { dst, .. } => {
                if is_vex_hint || unhinted_vex {
                    low_vec(*dst)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Lower a single operation
    pub(crate) fn lower_op(&mut self, op: &crate::smir::ir::ops::SmirOp) -> Result<(), LowerError> {
        Self::ensure_scalar_op_widths(&op.kind)?;
        if matches!(op.x86_hint, Some(X86OpHint::ShiftGroup6)) && !x86_shift_group6_shape_valid(op)
        {
            return Err(LowerError::InvalidOperand {
                op: "legacy Group-2 /6 SAL".to_string(),
                operand: format!("invalid hinted SMIR shape: {:?}", op.kind),
            });
        }
        let uses_avx10_sw_bridge = self.will_lower_avx10_sw_bridge(op);
        let vex_vector_dst = if uses_avx10_sw_bridge {
            None
        } else {
            Self::x86_direct_op_vex_vector_dst(op, self.mem_helpers)
        };
        if !uses_avx10_sw_bridge
            && self.sse_xmm16_vector_state
            && (vex_vector_dst.is_some()
                || matches!(
                    op.x86_hint,
                    Some(X86OpHint::VexOp { .. } | X86OpHint::EvexOp { .. })
                ))
        {
            return Err(LowerError::UnsupportedOp {
                op: "VEX/EVEX vector operation is ineligible for baseline SSE2 XMM16 lowering"
                    .to_string(),
            });
        }
        self.lower_op_inner(op)?;
        if self.avx_ymm16_vector_state
            && let Some(destination) = vex_vector_dst
        {
            self.emit_avx_ymm16_state_backed_upper_clear(destination);
        }
        Ok(())
    }

    fn lower_op_inner(&mut self, op: &crate::smir::ir::ops::SmirOp) -> Result<(), LowerError> {
        if self.try_lower_scalar_alu_immediate(op)? {
            return Ok(());
        }
        if matches!(op.kind, OpKind::X86Random { .. }) {
            self.lower_x86_random(op)?;
            return Ok(());
        }
        if self.lower_opmask(op)? {
            return Ok(());
        }
        if self.lower_mmx_rr(op)? {
            return Ok(());
        }
        if self.lower_three_dnow(op)? {
            return Ok(());
        }
        // AVX10 owns the EVEX-native vector operations that do not have a
        // legacy scalar lowering below. Keep this dispatch in the production
        // path so the dedicated encoder is exercised by normal JIT lowering,
        // not only by its module-local unit tests.
        let is_non_accumulating_madd = matches!(
            &op.kind,
            OpKind::VDotProduct {
                acc: VReg::Imm(0),
                mask: None,
                src_elem: VecElementType::I8,
                acc_elem: VecElementType::I16,
                src1_unsigned: true,
                saturate: true,
                zeroing: false,
                ..
            } | OpKind::VDotProduct {
                acc: VReg::Imm(0),
                mask: None,
                src_elem: VecElementType::I16,
                acc_elem: VecElementType::I32,
                src1_unsigned: false,
                saturate: false,
                zeroing: false,
                ..
            }
        );
        let is_classic_mpsadbw = matches!(
            (&op.kind, op.x86_hint),
            (
                OpKind::VMpsadbw { .. },
                Some(X86OpHint::SseOp { .. } | X86OpHint::VexOp { .. })
            )
        );
        if self.try_lower_avx10_sw_bridge(op)? {
            return Ok(());
        }
        if matches!(&op.kind, OpKind::X86ScalarFpToIntSat { .. })
            && x86_state_backed_gpr_scalar_fp_int_candidate(op)
        {
            return self.lower_state_backed_gpr_scalar_fp_to_int_sat(op);
        }
        if !is_non_accumulating_madd && !is_classic_mpsadbw {
            if let Some(result) = avx10::Avx10Lowerer::new().try_lower(&op.kind, &mut self.code) {
                return result;
            }
        }
        self.lower_op_data_movement(op)
    }
}
