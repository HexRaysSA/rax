//! Scalar floating-point lowering for `Aarch64X86_64Lowerer`.
//!
//! Routes all 15 scalar FP ops through `Aarch64GuestRegs::fp_op_fn` so guest
//! `FPCR` rounding/FZ/DN/AHP, AArch64 NaN propagation, saturating `FpToInt`,
//! and cumulative `FPSR` bits are exact without mutating host MXCSR.

use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{FpPrecision, OpWidth, VReg};
use crate::smir::lower::LowerError;
use crate::smir::lower::cross::aarch64_x86_abi::{
    A64FpOpCode, encode_fp_precision, encode_int_width, encode_round_mode, pack_fp_desc,
};
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::{X86Cond, X86Emitter};

use super::{A64_FP_OP_FN_OFFSET, ACC, ADDR, Aarch64X86_64Lowerer, B0, B3, HI, RHS, STATE};

impl Aarch64X86_64Lowerer {
    fn fp_store_width(prec: FpPrecision) -> Result<OpWidth, LowerError> {
        match prec {
            FpPrecision::F16 => Ok(OpWidth::W16),
            FpPrecision::F32 => Ok(OpWidth::W32),
            FpPrecision::F64 => Ok(OpWidth::W64),
            FpPrecision::F80 => Err(LowerError::UnsupportedOp {
                op: "AArch64 scalar FP precision F80".into(),
            }),
        }
    }

    fn emit_fp_helper_call(
        &mut self,
        guest_pc: u64,
        desc: u64,
        src1: VReg,
        src2: Option<VReg>,
        src3: Option<VReg>,
    ) -> Result<(), LowerError> {
        // Callback: extern "C" fn(state: RDI, desc: RSI, a: RDX, b: RCX, c: R8) -> u64
        self.load_vreg_to(src1, HI, OpWidth::W64)?;
        if let Some(s2) = src2 {
            self.load_vreg_to(s2, RHS, OpWidth::W64)?;
        } else {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_xor_rr(RHS, RHS, OpWidth::W64);
        }
        if let Some(s3) = src3 {
            self.load_vreg_to(s3, B0, OpWidth::W64)?;
        } else {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_xor_rr(B0, B0, OpWidth::W64);
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B3, STATE, A64_FP_OP_FN_OFFSET, OpWidth::W64);
            e.emit_test_rr(B3, B3, OpWidth::W64);
        }
        let null_fn = self.emit_jcc_placeholder(X86Cond::E);
        self.emit_mov_imm(ADDR, desc as i64, OpWidth::W64);
        self.emit_state_helper_call(B3, false);
        let done = self.emit_jmp_placeholder();
        self.patch_rel32_to_current(null_fn)?;
        self.emit_fault_bail(guest_pc);
        self.patch_rel32_to_current(done)
    }

    pub(super) fn lower_fp_op(&mut self, guest_pc: u64, kind: &OpKind) -> Result<(), LowerError> {
        match kind {
            OpKind::FAdd {
                dst,
                src1,
                src2,
                precision,
            }
            | OpKind::FSub {
                dst,
                src1,
                src2,
                precision,
            }
            | OpKind::FMul {
                dst,
                src1,
                src2,
                precision,
            }
            | OpKind::FDiv {
                dst,
                src1,
                src2,
                precision,
            }
            | OpKind::FMin {
                dst,
                src1,
                src2,
                precision,
            }
            | OpKind::FMax {
                dst,
                src1,
                src2,
                precision,
            } => {
                let prec_code =
                    encode_fp_precision(*precision).ok_or_else(|| LowerError::UnsupportedOp {
                        op: format!("AArch64 scalar FP precision {precision:?}"),
                    })?;
                let opcode = match kind {
                    OpKind::FAdd { .. } => A64FpOpCode::FAdd,
                    OpKind::FSub { .. } => A64FpOpCode::FSub,
                    OpKind::FMul { .. } => A64FpOpCode::FMul,
                    OpKind::FDiv { .. } => A64FpOpCode::FDiv,
                    OpKind::FMin { .. } => A64FpOpCode::FMin,
                    OpKind::FMax { .. } => A64FpOpCode::FMax,
                    _ => unreachable!(),
                };
                let desc = pack_fp_desc(opcode, prec_code, 0, 0, false);
                self.emit_fp_helper_call(guest_pc, desc, *src1, Some(*src2), None)?;
                self.store_reg_to(*dst, ACC, Self::fp_store_width(*precision)?)
            }
            OpKind::FFma {
                dst,
                src1,
                src2,
                src3,
                precision,
            } => {
                let prec_code =
                    encode_fp_precision(*precision).ok_or_else(|| LowerError::UnsupportedOp {
                        op: format!("AArch64 FFma precision {precision:?}"),
                    })?;
                let desc = pack_fp_desc(A64FpOpCode::FFma, prec_code, 0, 0, false);
                self.emit_fp_helper_call(guest_pc, desc, *src1, Some(*src2), Some(*src3))?;
                self.store_reg_to(*dst, ACC, Self::fp_store_width(*precision)?)
            }
            OpKind::FSqrt {
                dst,
                src,
                precision,
            }
            | OpKind::FAbs {
                dst,
                src,
                precision,
            }
            | OpKind::FNeg {
                dst,
                src,
                precision,
            } => {
                let prec_code =
                    encode_fp_precision(*precision).ok_or_else(|| LowerError::UnsupportedOp {
                        op: format!("AArch64 scalar FP unary precision {precision:?}"),
                    })?;
                let opcode = match kind {
                    OpKind::FSqrt { .. } => A64FpOpCode::FSqrt,
                    OpKind::FAbs { .. } => A64FpOpCode::FAbs,
                    OpKind::FNeg { .. } => A64FpOpCode::FNeg,
                    _ => unreachable!(),
                };
                let desc = pack_fp_desc(opcode, prec_code, 0, 0, false);
                self.emit_fp_helper_call(guest_pc, desc, *src, None, None)?;
                self.store_reg_to(*dst, ACC, Self::fp_store_width(*precision)?)
            }
            OpKind::FCmp {
                src1,
                src2,
                precision,
            } => {
                let prec_code =
                    encode_fp_precision(*precision).ok_or_else(|| LowerError::UnsupportedOp {
                        op: format!("AArch64 FCmp precision {precision:?}"),
                    })?;
                let desc = pack_fp_desc(A64FpOpCode::FCmp, prec_code, 0, 0, false);
                self.emit_fp_helper_call(guest_pc, desc, *src1, Some(*src2), None)
            }
            OpKind::FConvert { dst, src, from, to } => {
                let from_code =
                    encode_fp_precision(*from).ok_or_else(|| LowerError::UnsupportedOp {
                        op: format!("AArch64 FConvert source precision {from:?}"),
                    })?;
                let to_code =
                    encode_fp_precision(*to).ok_or_else(|| LowerError::UnsupportedOp {
                        op: format!("AArch64 FConvert dest precision {to:?}"),
                    })?;
                let desc = pack_fp_desc(A64FpOpCode::FConvert, from_code, to_code, 0, false);
                self.emit_fp_helper_call(guest_pc, desc, *src, None, None)?;
                self.store_reg_to(*dst, ACC, Self::fp_store_width(*to)?)
            }
            OpKind::IntToFp {
                dst,
                src,
                int_width,
                fp_precision,
                signed,
            } => {
                let prec_code = encode_fp_precision(*fp_precision).ok_or_else(|| {
                    LowerError::UnsupportedOp {
                        op: format!("AArch64 IntToFp precision {fp_precision:?}"),
                    }
                })?;
                let int_code =
                    encode_int_width(*int_width).ok_or_else(|| LowerError::UnsupportedOp {
                        op: format!("AArch64 IntToFp int_width {int_width:?}"),
                    })?;
                let desc = pack_fp_desc(A64FpOpCode::IntToFp, prec_code, int_code, 0, *signed);
                self.emit_fp_helper_call(guest_pc, desc, *src, None, None)?;
                self.store_reg_to(*dst, ACC, Self::fp_store_width(*fp_precision)?)
            }
            OpKind::FpToInt {
                dst,
                src,
                fp_precision,
                int_width,
                signed,
                round,
            } => {
                let prec_code = encode_fp_precision(*fp_precision).ok_or_else(|| {
                    LowerError::UnsupportedOp {
                        op: format!("AArch64 FpToInt precision {fp_precision:?}"),
                    }
                })?;
                let int_code =
                    encode_int_width(*int_width).ok_or_else(|| LowerError::UnsupportedOp {
                        op: format!("AArch64 FpToInt int_width {int_width:?}"),
                    })?;
                let rmode = encode_round_mode(*round);
                let desc = pack_fp_desc(A64FpOpCode::FpToInt, prec_code, int_code, rmode, *signed);
                self.emit_fp_helper_call(guest_pc, desc, *src, None, None)?;
                self.store_reg_to(*dst, ACC, *int_width)
            }
            OpKind::FRound {
                dst,
                src,
                precision,
                mode,
            } => {
                let prec_code =
                    encode_fp_precision(*precision).ok_or_else(|| LowerError::UnsupportedOp {
                        op: format!("AArch64 FRound precision {precision:?}"),
                    })?;
                let rmode = encode_round_mode(*mode);
                let desc = pack_fp_desc(A64FpOpCode::FRound, prec_code, 0, rmode, false);
                self.emit_fp_helper_call(guest_pc, desc, *src, None, None)?;
                self.store_reg_to(*dst, ACC, Self::fp_store_width(*precision)?)
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 scalar FP op {other:?}"),
            }),
        }
    }
}
