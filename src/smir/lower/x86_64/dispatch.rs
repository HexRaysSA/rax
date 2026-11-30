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
        if !is_non_accumulating_madd && !is_classic_mpsadbw {
            if let Some(result) = avx10::Avx10Lowerer::new().try_lower(&op.kind, &mut self.code) {
                return result;
            }
        }
        self.lower_op_data_movement(op)
    }
}
