//! State-backed x86 GPR (`RSP`, `RBP`, `R16..R31`) lowering for `Select`,
//! vector/MMX-to-GPR transfers (`X86MovMask`, `X86MovdQ`), and scalar
//! FP↔integer conversions (`X86FpToInt`, `X86IntToFp`, `IntToFp`, `FpToInt`,
//! `X86ScalarFpToIntSat`).

use crate::smir::ir::ops::{OpKind, SmirOp, X86OpHint, X86SsePrefix, X86VecMap};
use crate::smir::ir::types::{
    ArchReg, FpPrecision, FpRoundMode, OpWidth, VReg, VecElementType, VecWidth, X86Reg,
};
use crate::smir::lower::LowerError;
use crate::smir::lower::regalloc::PhysReg;

use super::avx10::Avx10Lowerer;
use super::{
    VecEncoding, VecEncodingKind, X86_64Lowerer, X86Cond, X86Emitter, x86_state_backed_arch_gpr,
};

fn is_arch_gpr(reg: &VReg) -> bool {
    matches!(reg, VReg::Arch(ArchReg::X86(x86)) if x86.gpr_index().is_some())
}

pub(crate) fn x86_state_backed_gpr_select_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Select {
            dst,
            cond,
            src_true,
            src_false,
            ..
        } if [dst, cond, src_true, src_false]
            .into_iter()
            .any(x86_state_backed_arch_gpr)
    )
}

pub(crate) fn x86_state_backed_gpr_select_valid(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::Select {
            dst,
            cond,
            src_true,
            src_false,
            width: OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
        } if x86_state_backed_gpr_select_candidate(op)
            && op.x86_hint.is_none()
            && is_arch_gpr(dst)
            && is_arch_gpr(cond)
            && is_arch_gpr(src_true)
            && is_arch_gpr(src_false)
    )
}

pub(crate) fn x86_state_backed_gpr_mov_mask_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::X86MovMask { dst, .. } if x86_state_backed_arch_gpr(dst)
    )
}

pub(crate) fn x86_state_backed_gpr_mov_mask_valid(op: &SmirOp) -> bool {
    let OpKind::X86MovMask {
        dst,
        src,
        elem,
        lanes,
        dst_width,
    } = &op.kind
    else {
        return false;
    };
    if !x86_state_backed_arch_gpr(dst)
        || !is_arch_gpr(dst)
        || !matches!(dst_width, OpWidth::W32 | OpWidth::W64)
    {
        return false;
    }
    if matches!(src, VReg::Arch(ArchReg::X86(X86Reg::Mm(0..=7)))) {
        return *elem == VecElementType::I8
            && *lanes == 8
            && matches!(
                op.x86_hint,
                Some(X86OpHint::SseOp {
                    prefix: X86SsePrefix::None,
                    opcode: 0xD7,
                })
            );
    }
    let width = match (elem, lanes, src) {
        (VecElementType::I8, 16, VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15))))
        | (VecElementType::F32, 4, VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15))))
        | (VecElementType::F64, 2, VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15)))) => VecWidth::V128,
        (VecElementType::I8, 32, VReg::Arch(ArchReg::X86(X86Reg::Ymm(0..=15))))
        | (VecElementType::F32, 8, VReg::Arch(ArchReg::X86(X86Reg::Ymm(0..=15))))
        | (VecElementType::F64, 4, VReg::Arch(ArchReg::X86(X86Reg::Ymm(0..=15)))) => VecWidth::V256,
        _ => return false,
    };
    let encoding_matches = |opcode: u8, pp: X86SsePrefix| {
        matches!(
            (opcode, pp, elem),
            (0x50, X86SsePrefix::None, VecElementType::F32)
                | (0x50, X86SsePrefix::OpSize, VecElementType::F64)
                | (0xD7, X86SsePrefix::OpSize, VecElementType::I8)
        )
    };
    match op.x86_hint {
        Some(X86OpHint::SseOp { prefix, opcode }) => {
            width == VecWidth::V128 && encoding_matches(opcode, prefix)
        }
        Some(X86OpHint::VexOp {
            map: X86VecMap::Map0F,
            pp,
            opcode,
            width: encoded_width,
            ..
        }) => {
            *dst_width == OpWidth::W32
                && encoded_width == width
                && width != VecWidth::V512
                && encoding_matches(opcode, pp)
        }
        _ => false,
    }
}

pub(crate) fn x86_state_backed_gpr_movd_q_candidate(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::X86MovdQ { dst, src, .. }
            if x86_state_backed_arch_gpr(dst) || x86_state_backed_arch_gpr(src)
    )
}

pub(crate) fn x86_state_backed_gpr_movd_q_valid(op: &SmirOp) -> bool {
    let OpKind::X86MovdQ {
        dst,
        src,
        width,
        zero_upper,
    } = &op.kind
    else {
        return false;
    };
    if !x86_state_backed_gpr_movd_q_candidate(op) || !matches!(width, OpWidth::W32 | OpWidth::W64) {
        return false;
    }
    let is_mm = |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::X86(X86Reg::Mm(0..=7))));
    if is_mm(dst) && is_arch_gpr(src) {
        return !*zero_upper
            && matches!(
                op.x86_hint,
                Some(X86OpHint::SseOp {
                    prefix: X86SsePrefix::None,
                    opcode: 0x6E,
                })
            );
    }
    if is_arch_gpr(dst) && is_mm(src) {
        return !*zero_upper
            && matches!(
                op.x86_hint,
                Some(X86OpHint::SseOp {
                    prefix: X86SsePrefix::None,
                    opcode: 0x7E,
                })
            );
    }
    let xmm_index = |reg: &VReg| match reg {
        VReg::Arch(ArchReg::X86(X86Reg::Xmm(i @ 0..=31))) => Some(*i),
        _ => None,
    };
    let (xmm, vector_dst) = match (xmm_index(dst), xmm_index(src)) {
        (Some(idx), None) if is_arch_gpr(src) => (idx, true),
        (None, Some(idx)) if is_arch_gpr(dst) => (idx, false),
        _ => return false,
    };
    let expected_opcode = if vector_dst { 0x6E } else { 0x7E };
    match op.x86_hint {
        Some(X86OpHint::SseOp { prefix, opcode }) => {
            prefix == X86SsePrefix::OpSize && opcode == expected_opcode && xmm < 16 && !*zero_upper
        }
        Some(X86OpHint::VexOp {
            map: X86VecMap::Map0F,
            pp: X86SsePrefix::OpSize,
            opcode,
            width: VecWidth::V128,
            w,
        }) => {
            opcode == expected_opcode
                && w == (*width == OpWidth::W64)
                && xmm < 16
                && *zero_upper == vector_dst
        }
        Some(X86OpHint::EvexOp {
            map: X86VecMap::Map0F,
            pp: X86SsePrefix::OpSize,
            opcode,
            width: VecWidth::V128,
            w,
        }) => {
            opcode == expected_opcode && w == (*width == OpWidth::W64) && *zero_upper == vector_dst
        }
        _ => false,
    }
}

pub(crate) fn x86_state_backed_gpr_scalar_fp_int_candidate(op: &SmirOp) -> bool {
    match &op.kind {
        OpKind::X86FpToInt { dst, .. }
        | OpKind::FpToInt { dst, .. }
        | OpKind::X86ScalarFpToIntSat { dst, .. } => x86_state_backed_arch_gpr(dst),
        OpKind::X86IntToFp { src, .. } | OpKind::IntToFp { src, .. } => {
            x86_state_backed_arch_gpr(src)
        }
        _ => false,
    }
}

pub(crate) fn x86_state_backed_gpr_scalar_fp_int_valid(op: &SmirOp) -> bool {
    match &op.kind {
        OpKind::X86FpToInt {
            dst,
            src,
            elem,
            int_width,
            signed,
            truncate,
            round,
            suppress_exceptions,
        } => {
            x86_state_backed_arch_gpr(dst)
                && is_arch_gpr(dst)
                && matches!(src, VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15))))
                && matches!(elem, VecElementType::F32 | VecElementType::F64)
                && matches!(int_width, OpWidth::W32 | OpWidth::W64)
                && *signed
                && !*suppress_exceptions
                && ((*truncate && *round == FpRoundMode::RoundTowardZero)
                    || (!*truncate && *round == FpRoundMode::Dynamic))
        }
        OpKind::X86IntToFp {
            dst,
            merge,
            src,
            elem,
            int_width,
            signed,
            round,
            suppress_exceptions,
            zero_upper,
        } => {
            x86_state_backed_arch_gpr(src)
                && is_arch_gpr(src)
                && dst == merge
                && matches!(dst, VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15))))
                && matches!(elem, VecElementType::F32 | VecElementType::F64)
                && matches!(int_width, OpWidth::W32 | OpWidth::W64)
                && *signed
                && *round == FpRoundMode::Dynamic
                && !*suppress_exceptions
                && !*zero_upper
        }
        OpKind::IntToFp {
            dst,
            src,
            int_width,
            fp_precision,
            ..
        } => {
            x86_state_backed_arch_gpr(src)
                && is_arch_gpr(src)
                && matches!(dst, VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15))))
                && matches!(
                    fp_precision,
                    FpPrecision::F16 | FpPrecision::F32 | FpPrecision::F64
                )
                && matches!(
                    int_width,
                    OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64
                )
        }
        OpKind::FpToInt {
            dst,
            src,
            fp_precision,
            int_width,
            ..
        } => {
            x86_state_backed_arch_gpr(dst)
                && is_arch_gpr(dst)
                && matches!(src, VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15))))
                && matches!(
                    fp_precision,
                    FpPrecision::F16 | FpPrecision::F32 | FpPrecision::F64
                )
                && matches!(
                    int_width,
                    OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64
                )
        }
        OpKind::X86ScalarFpToIntSat {
            dst,
            src,
            elem,
            int_width,
            ..
        } => {
            x86_state_backed_arch_gpr(dst)
                && is_arch_gpr(dst)
                && matches!(src, VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=31))))
                && matches!(elem, VecElementType::F32 | VecElementType::F64)
                && matches!(int_width, OpWidth::W32 | OpWidth::W64)
        }
        _ => false,
    }
}

impl X86_64Lowerer {
    fn emit_commit_rdx_to_state_gpr(
        &mut self,
        dst_idx: u8,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        self.emit_store_gpr_slot_from_reg(dst_idx, PhysReg::Rdx, width)?;
        if dst_idx == 5 {
            let commit_width = match width {
                OpWidth::W8 | OpWidth::W16 => width,
                _ => OpWidth::W64,
            };
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_mr(PhysReg::Rbp, 0, PhysReg::Rdx, commit_width);
        }
        Ok(())
    }

    fn emit_finish_state_backed_gpr(&mut self) {
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rr(PhysReg::Rcx, PhysReg::Rax, OpWidth::W64);
        }
        self.emit_reload_all(PhysReg::Rcx);
        self.emit_flag_preserving_stack_pop8();
    }

    pub(crate) fn lower_state_backed_gpr_select(
        &mut self,
        dst: VReg,
        cond: VReg,
        src_true: VReg,
        src_false: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let dst_idx = Self::x86_gpr_index(dst).ok_or_else(|| LowerError::InvalidOperand {
            op: "state-backed Select".to_string(),
            operand: "dst is not an architectural x86 GPR".to_string(),
        })?;
        let cond_idx = Self::x86_gpr_index(cond).ok_or_else(|| LowerError::InvalidOperand {
            op: "state-backed Select".to_string(),
            operand: "cond is not an architectural x86 GPR".to_string(),
        })?;
        let true_idx = Self::x86_gpr_index(src_true).ok_or_else(|| LowerError::InvalidOperand {
            op: "state-backed Select".to_string(),
            operand: "src_true is not an architectural x86 GPR".to_string(),
        })?;
        let false_idx =
            Self::x86_gpr_index(src_false).ok_or_else(|| LowerError::InvalidOperand {
                op: "state-backed Select".to_string(),
                operand: "src_false is not an architectural x86 GPR".to_string(),
            })?;
        if !matches!(
            width,
            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64
        ) {
            return Err(LowerError::UnsupportedOp {
                op: format!("state-backed Select width {width:?}"),
            });
        }

        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.emit_spill_legacy_gprs_to_state_from_rax(0);
        self.code.emit_u8(0x9C); // pushfq
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            let op_w = if width == OpWidth::W32 {
                OpWidth::W32
            } else {
                OpWidth::W64
            };
            emitter.emit_mov_rm(
                PhysReg::Rcx,
                PhysReg::Rax,
                i32::from(cond_idx) * 8,
                OpWidth::W64,
            );
            emitter.emit_mov_rm(PhysReg::Rdx, PhysReg::Rax, i32::from(false_idx) * 8, op_w);
            emitter.emit_mov_rm(PhysReg::Rdi, PhysReg::Rax, i32::from(true_idx) * 8, op_w);
            emitter.emit_test_rr(PhysReg::Rcx, PhysReg::Rcx, OpWidth::W64);
            emitter.emit_cmovcc(X86Cond::Ne, PhysReg::Rdx, PhysReg::Rdi, op_w);
        }
        self.code.emit_u8(0x9D); // popfq
        self.emit_commit_rdx_to_state_gpr(dst_idx, width)?;
        self.emit_finish_state_backed_gpr();
        Ok(())
    }

    pub(crate) fn lower_state_backed_gpr_mov_mask(
        &mut self,
        op: &SmirOp,
    ) -> Result<(), LowerError> {
        if !x86_state_backed_gpr_mov_mask_valid(op) {
            return Err(LowerError::InvalidOperand {
                op: "state-backed X86MovMask".to_string(),
                operand: "requires a valid architectural GPR destination and XMM/YMM/MM source"
                    .to_string(),
            });
        }
        let OpKind::X86MovMask {
            dst,
            src,
            elem,
            lanes,
            dst_width,
        } = &op.kind
        else {
            unreachable!();
        };
        let dst_idx = Self::x86_gpr_index(*dst).unwrap();
        let src_reg = self.get_reg(*src)?;

        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.emit_spill_legacy_gprs_to_state_from_rax(0);

        if matches!(src_reg, PhysReg::Mm(_)) {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_sse_mov_mask_rr(
                None,
                0xD7,
                PhysReg::Rdx,
                src_reg,
                *dst_width == OpWidth::W64,
            );
        } else {
            let width = self.vec_width_from_lanes(*elem, *lanes).unwrap();
            match op.x86_hint {
                Some(X86OpHint::SseOp { prefix, opcode }) => {
                    let legacy_prefix = match prefix {
                        X86SsePrefix::None => None,
                        X86SsePrefix::OpSize => Some(0x66),
                        _ => unreachable!("validated MOVMSK legacy prefix"),
                    };
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_sse_mov_mask_rr(
                        legacy_prefix,
                        opcode,
                        PhysReg::Rdx,
                        src_reg,
                        *dst_width == OpWidth::W64,
                    );
                }
                Some(X86OpHint::VexOp {
                    map: X86VecMap::Map0F,
                    pp,
                    opcode,
                    ..
                }) => {
                    self.emit_vec_rr(
                        VecEncoding {
                            kind: VecEncodingKind::Vex,
                            map: X86VecMap::Map0F,
                            pp,
                            opcode,
                            width,
                            w: false,
                        },
                        PhysReg::Rdx,
                        src_reg,
                        0,
                    );
                }
                _ => unreachable!("validated X86MovMask hint"),
            }
        }

        // MOVMSK/PMOVMSKB zero-extend the bitmask in EDX/RDX to 64 bits.
        self.emit_commit_rdx_to_state_gpr(dst_idx, OpWidth::W64)?;
        self.emit_finish_state_backed_gpr();
        Ok(())
    }

    pub(crate) fn lower_state_backed_gpr_movd_q(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        if !x86_state_backed_gpr_movd_q_valid(op) {
            return Err(LowerError::InvalidOperand {
                op: "state-backed X86MovdQ".to_string(),
                operand: "requires a valid architectural GPR and XMM/MM register encoding"
                    .to_string(),
            });
        }
        let OpKind::X86MovdQ {
            dst, src, width, ..
        } = &op.kind
        else {
            unreachable!();
        };

        let (vec_vreg, gpr_vreg, vector_dst) = if Self::x86_gpr_index(*src).is_some() {
            (*dst, *src, true)
        } else {
            (*src, *dst, false)
        };
        let gpr_idx = Self::x86_gpr_index(gpr_vreg).unwrap();
        let vec_reg = self.get_reg(vec_vreg)?;

        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.emit_spill_legacy_gprs_to_state_from_rax(0);

        if vector_dst {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(
                PhysReg::Rdx,
                PhysReg::Rax,
                i32::from(gpr_idx) * 8,
                OpWidth::W64,
            );
        }

        if matches!(vec_reg, PhysReg::Mm(_)) {
            let opcode = if vector_dst { 0x6E } else { 0x7E };
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mmx_movd_q_rr(opcode, vec_reg, PhysReg::Rdx, *width);
        } else {
            match op.x86_hint {
                Some(X86OpHint::SseOp { opcode, .. }) => {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_sse_movd_q_rr(opcode, vec_reg, PhysReg::Rdx, *width);
                }
                Some(X86OpHint::VexOp {
                    map,
                    pp,
                    opcode,
                    width: enc_width,
                    w,
                }) => {
                    self.emit_vec_rr(
                        VecEncoding {
                            kind: VecEncodingKind::Vex,
                            map,
                            pp,
                            opcode,
                            width: enc_width,
                            w,
                        },
                        vec_reg,
                        PhysReg::Rdx,
                        0,
                    );
                }
                Some(X86OpHint::EvexOp {
                    map,
                    pp,
                    opcode,
                    width: enc_width,
                    w,
                }) => {
                    self.emit_vec_rr(
                        VecEncoding {
                            kind: VecEncodingKind::Evex,
                            map,
                            pp,
                            opcode,
                            width: enc_width,
                            w,
                        },
                        vec_reg,
                        PhysReg::Rdx,
                        0,
                    );
                }
                _ => unreachable!("validated X86MovdQ hint"),
            }
        }

        if !vector_dst {
            self.emit_commit_rdx_to_state_gpr(gpr_idx, *width)?;
        }
        self.emit_finish_state_backed_gpr();
        Ok(())
    }

    pub(crate) fn lower_state_backed_gpr_x86_fp_to_int(
        &mut self,
        op: &SmirOp,
    ) -> Result<(), LowerError> {
        if !x86_state_backed_gpr_scalar_fp_int_valid(op) {
            return Err(LowerError::UnsupportedOp {
                op: "state-backed X86FpToInt".to_string(),
            });
        }
        let OpKind::X86FpToInt {
            dst,
            src,
            elem,
            int_width,
            truncate,
            ..
        } = &op.kind
        else {
            unreachable!();
        };
        let dst_idx = Self::x86_gpr_index(*dst).unwrap();
        let src_reg = self.get_reg(*src)?;
        let prefix = match elem {
            VecElementType::F32 => 0xF3,
            VecElementType::F64 => 0xF2,
            _ => unreachable!(),
        };
        let opcode = if *truncate { 0x2C } else { 0x2D };

        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.emit_spill_legacy_gprs_to_state_from_rax(0);
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_sse_fp_to_int_rr(prefix, opcode, PhysReg::Rdx, src_reg, *int_width);
        }
        self.emit_commit_rdx_to_state_gpr(dst_idx, *int_width)?;
        self.emit_finish_state_backed_gpr();
        Ok(())
    }

    pub(crate) fn lower_state_backed_gpr_x86_int_to_fp(
        &mut self,
        op: &SmirOp,
    ) -> Result<(), LowerError> {
        if !x86_state_backed_gpr_scalar_fp_int_valid(op) {
            return Err(LowerError::UnsupportedOp {
                op: "state-backed X86IntToFp".to_string(),
            });
        }
        let OpKind::X86IntToFp {
            dst,
            src,
            elem,
            int_width,
            ..
        } = &op.kind
        else {
            unreachable!();
        };
        let src_idx = Self::x86_gpr_index(*src).unwrap();
        let dst_reg = self.get_dst_reg(*dst)?;
        let prefix = match elem {
            VecElementType::F32 => 0xF3,
            VecElementType::F64 => 0xF2,
            _ => unreachable!(),
        };

        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.emit_spill_legacy_gprs_to_state_from_rax(0);
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(
                PhysReg::Rdx,
                PhysReg::Rax,
                i32::from(src_idx) * 8,
                OpWidth::W64,
            );
            emitter.emit_sse_fp_to_int_rr(prefix, 0x2A, dst_reg, PhysReg::Rdx, *int_width);
        }
        self.emit_finish_state_backed_gpr();
        Ok(())
    }

    pub(crate) fn lower_state_backed_gpr_int_to_fp(
        &mut self,
        dst: VReg,
        src: VReg,
        int_width: OpWidth,
        fp_precision: FpPrecision,
        signed: bool,
    ) -> Result<(), LowerError> {
        let src_idx = Self::x86_gpr_index(src).ok_or_else(|| LowerError::InvalidOperand {
            op: "state-backed IntToFp".to_string(),
            operand: "source is not an architectural x86 GPR".to_string(),
        })?;
        let dst_reg = Self::require_legacy_xmm("IntToFp", self.get_dst_reg(dst)?)?;

        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.emit_spill_legacy_gprs_to_state_from_rax(0);
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(
                PhysReg::Rdx,
                PhysReg::Rax,
                i32::from(src_idx) * 8,
                OpWidth::W64,
            );
        }
        self.lower_int_to_fp_regs(dst_reg, PhysReg::Rdx, int_width, fp_precision, signed)?;
        self.emit_load_state_ptr_rax();
        self.emit_finish_state_backed_gpr();
        Ok(())
    }

    pub(crate) fn lower_state_backed_gpr_fp_to_int(
        &mut self,
        dst: VReg,
        src: VReg,
        fp_precision: FpPrecision,
        int_width: OpWidth,
        signed: bool,
        round: FpRoundMode,
    ) -> Result<(), LowerError> {
        let dst_idx = Self::x86_gpr_index(dst).ok_or_else(|| LowerError::InvalidOperand {
            op: "state-backed FpToInt".to_string(),
            operand: "destination is not an architectural x86 GPR".to_string(),
        })?;
        let src_reg = Self::require_legacy_xmm("FpToInt", self.get_reg(src)?)?;

        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.emit_spill_legacy_gprs_to_state_from_rax(0);
        self.lower_fp_to_int_regs(
            PhysReg::Rdx,
            src_reg,
            fp_precision,
            int_width,
            signed,
            round,
        )?;
        self.emit_load_state_ptr_rax();
        self.emit_commit_rdx_to_state_gpr(dst_idx, int_width)?;
        self.emit_finish_state_backed_gpr();
        Ok(())
    }

    pub(crate) fn lower_state_backed_gpr_scalar_fp_to_int_sat(
        &mut self,
        op: &SmirOp,
    ) -> Result<(), LowerError> {
        if !x86_state_backed_gpr_scalar_fp_int_valid(op) {
            return Err(LowerError::InvalidOperand {
                op: "state-backed X86ScalarFpToIntSat".to_string(),
                operand: "requires a valid architectural GPR destination and XMM0..31 source"
                    .to_string(),
            });
        }
        let OpKind::X86ScalarFpToIntSat {
            dst,
            src,
            elem,
            int_width,
            signed,
            suppress_exceptions,
        } = &op.kind
        else {
            unreachable!();
        };
        let dst_idx = Self::x86_gpr_index(*dst).unwrap();
        let scratch_op = OpKind::X86ScalarFpToIntSat {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Rdx)),
            src: *src,
            elem: *elem,
            int_width: *int_width,
            signed: *signed,
            suppress_exceptions: *suppress_exceptions,
        };

        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.emit_spill_legacy_gprs_to_state_from_rax(0);
        Avx10Lowerer::new()
            .try_lower(&scratch_op, &mut self.code)
            .ok_or_else(|| LowerError::UnsupportedOp {
                op: "state-backed X86ScalarFpToIntSat".to_string(),
            })??;
        self.emit_commit_rdx_to_state_gpr(dst_idx, *int_width)?;
        self.emit_finish_state_backed_gpr();
        Ok(())
    }
}

#[cfg(all(test, target_arch = "x86_64", feature = "smir-jit"))]
mod tests {
    use super::*;
    use crate::smir::ir::types::{BlockId, FunctionId, OpId};
    use crate::smir::ir::{SmirBlock, SmirFunction, Terminator};
    use crate::smir::lower::SmirLowerer;
    use crate::smir::lower::runtime::{ExecMem, GuestRegs, X86_VECTOR_STATE_XMM16};

    fn gpr(reg: X86Reg) -> VReg {
        VReg::Arch(ArchReg::X86(reg))
    }

    fn xmm(index: u8) -> VReg {
        VReg::Arch(ArchReg::X86(X86Reg::Xmm(index)))
    }

    fn run_single_op(op: SmirOp, state: &mut GuestRegs) {
        let mut block = SmirBlock::new(BlockId(0), 0x1000);
        block.ops.push(op);
        block.set_terminator(Terminator::Return { values: vec![] });
        let mut func = SmirFunction::new(FunctionId(0), block.id, 0x1000);
        func.add_block(block);

        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_native_vector_state_active(state.vector_active != 0);
        let res = lowerer
            .lower_function(&func)
            .expect("lower state_vec_gpr op");
        let bytes = lowerer.finalize().expect("finalize");
        let mem = ExecMem::new(&bytes).expect("alloc exec mem");
        mem.run(res.entry_offset, state);
    }

    #[test]
    fn state_backed_select_preserves_flags_and_handles_all_widths_and_state_gprs() {
        for (dst, cond, t_reg, f_reg, width, cond_val, init_dst, t_val, f_val, expected) in [
            (
                X86Reg::Rsp,
                X86Reg::R16,
                X86Reg::Rbp,
                X86Reg::R17,
                OpWidth::W64,
                1u64,
                0x1111u64,
                0xAAAA_BBBB_CCCC_DDDDu64,
                0x2222_3333_4444_5555u64,
                0xAAAA_BBBB_CCCC_DDDDu64,
            ),
            (
                X86Reg::Rbp,
                X86Reg::Rsp,
                X86Reg::R18,
                X86Reg::R19,
                OpWidth::W32,
                0u64,
                0xFFFF_FFFF_1111_2222u64,
                0xDEAD_BEEF_1234_5678u64,
                0xCAFE_BABE_8765_4321u64,
                0x0000_0000_8765_4321u64,
            ),
            (
                X86Reg::R20,
                X86Reg::Rbp,
                X86Reg::Rsp,
                X86Reg::Rax,
                OpWidth::W16,
                5u64,
                0x1122_3344_5566_7788u64,
                0x99AA_BBCC_DDEE_F00Du64,
                0x0000_0000_0000_1234u64,
                0x1122_3344_5566_F00Du64,
            ),
            (
                X86Reg::Rbp,
                X86Reg::R31,
                X86Reg::R16,
                X86Reg::R17,
                OpWidth::W8,
                1u64,
                0x1122_3344_5566_7788u64,
                0x0000_0000_0000_00ABu64,
                0x0000_0000_0000_00CDu64,
                0x1122_3344_5566_77ABu64,
            ),
        ] {
            let mut state = GuestRegs::default();
            state.rflags = 0x2 | 0x8D5; // CF/PF/AF/ZF/SF/OF all set
            state.gpr[dst.gpr_index().unwrap() as usize] = init_dst;
            state.gpr[cond.gpr_index().unwrap() as usize] = cond_val;
            state.gpr[t_reg.gpr_index().unwrap() as usize] = t_val;
            state.gpr[f_reg.gpr_index().unwrap() as usize] = f_val;
            let op = SmirOp::new(
                OpId(0),
                0x1000,
                OpKind::Select {
                    dst: gpr(dst),
                    cond: gpr(cond),
                    src_true: gpr(t_reg),
                    src_false: gpr(f_reg),
                    width,
                },
            );
            run_single_op(op, &mut state);
            assert_eq!(
                state.gpr[dst.gpr_index().unwrap() as usize],
                expected,
                "Select {dst:?} {width:?}"
            );
            assert_eq!(state.rflags, 0x2 | 0x8D5, "Select must preserve RFLAGS");
        }
    }

    #[test]
    fn state_backed_movmask_movdq_and_fp_int_conversions_execute_natively() {
        // 1. X86MovMask (PMOVMSKB) -> RSP, RBP, R16
        for dst in [X86Reg::Rsp, X86Reg::Rbp, X86Reg::R16] {
            let mut state = GuestRegs::default();
            state.vector_active = X86_VECTOR_STATE_XMM16;
            state.zmm[2][0] = 0x80_00_80_00_00_80_00_80;
            state.zmm[2][1] = 0x00_80_00_80_80_00_80_00;
            state.gpr[dst.gpr_index().unwrap() as usize] = u64::MAX;
            let mut op = SmirOp::new(
                OpId(0),
                0x1000,
                OpKind::X86MovMask {
                    dst: gpr(dst),
                    src: xmm(2),
                    elem: VecElementType::I8,
                    lanes: 16,
                    dst_width: OpWidth::W32,
                },
            );
            op.x86_hint = Some(X86OpHint::SseOp {
                prefix: X86SsePrefix::OpSize,
                opcode: 0xD7,
            });
            run_single_op(op, &mut state);
            assert_eq!(
                state.gpr[dst.gpr_index().unwrap() as usize],
                0b0101_1010_1010_0101,
                "PMOVMSKB -> {dst:?}"
            );
        }

        // 2. X86MovdQ GPR <-> XMM (RSP, RBP, R21)
        for reg in [X86Reg::Rsp, X86Reg::Rbp, X86Reg::R21] {
            let mut state = GuestRegs::default();
            state.vector_active = X86_VECTOR_STATE_XMM16;
            state.gpr[reg.gpr_index().unwrap() as usize] = 0x1122_3344_5566_7788;
            let mut to_xmm = SmirOp::new(
                OpId(0),
                0x1000,
                OpKind::X86MovdQ {
                    dst: xmm(3),
                    src: gpr(reg),
                    width: OpWidth::W64,
                    zero_upper: false,
                },
            );
            to_xmm.x86_hint = Some(X86OpHint::SseOp {
                prefix: X86SsePrefix::OpSize,
                opcode: 0x6E,
            });
            run_single_op(to_xmm, &mut state);
            assert_eq!(state.zmm[3][0], 0x1122_3344_5566_7788, "MOVQ xmm3, {reg:?}");

            state.gpr[reg.gpr_index().unwrap() as usize] = 0xFFFF_FFFF_FFFF_FFFF;
            let mut from_xmm = SmirOp::new(
                OpId(0),
                0x1000,
                OpKind::X86MovdQ {
                    dst: gpr(reg),
                    src: xmm(3),
                    width: OpWidth::W32,
                    zero_upper: false,
                },
            );
            from_xmm.x86_hint = Some(X86OpHint::SseOp {
                prefix: X86SsePrefix::OpSize,
                opcode: 0x7E,
            });
            run_single_op(from_xmm, &mut state);
            assert_eq!(
                state.gpr[reg.gpr_index().unwrap() as usize],
                0x5566_7788,
                "MOVD {reg:?}, xmm3 zero-extends"
            );
        }

        // 3. X86IntToFp / X86FpToInt / IntToFp (unsigned W64) / FpToInt (unsigned W64)
        for reg in [X86Reg::Rsp, X86Reg::Rbp, X86Reg::R19] {
            let mut state = GuestRegs::default();
            state.vector_active = X86_VECTOR_STATE_XMM16;
            state.mxcsr = 0x1F80;
            state.gpr[reg.gpr_index().unwrap() as usize] = (-42i64) as u64;
            run_single_op(
                SmirOp::new(
                    OpId(0),
                    0x1000,
                    OpKind::X86IntToFp {
                        dst: xmm(1),
                        merge: xmm(1),
                        src: gpr(reg),
                        elem: VecElementType::F64,
                        int_width: OpWidth::W64,
                        signed: true,
                        round: FpRoundMode::Dynamic,
                        suppress_exceptions: false,
                        zero_upper: false,
                    },
                ),
                &mut state,
            );
            assert_eq!(f64::from_bits(state.zmm[1][0]), -42.0, "X86IntToFp {reg:?}");

            state.gpr[reg.gpr_index().unwrap() as usize] = 0;
            run_single_op(
                SmirOp::new(
                    OpId(0),
                    0x1000,
                    OpKind::X86FpToInt {
                        dst: gpr(reg),
                        src: xmm(1),
                        elem: VecElementType::F64,
                        int_width: OpWidth::W64,
                        signed: true,
                        truncate: true,
                        round: FpRoundMode::RoundTowardZero,
                        suppress_exceptions: false,
                    },
                ),
                &mut state,
            );
            assert_eq!(
                state.gpr[reg.gpr_index().unwrap() as usize] as i64,
                -42,
                "X86FpToInt {reg:?}"
            );

            // Generic unsigned W64 IntToFp -> FpToInt round-trip with bit 63 set
            // (2^63 + 2048 is exact in IEEE-754 f64, whose ULP at 2^63 is 2^11 = 2048).
            let big = (1u64 << 63) + 2048;
            state.gpr[reg.gpr_index().unwrap() as usize] = big;
            run_single_op(
                SmirOp::new(
                    OpId(0),
                    0x1000,
                    OpKind::IntToFp {
                        dst: xmm(4),
                        src: gpr(reg),
                        int_width: OpWidth::W64,
                        fp_precision: FpPrecision::F64,
                        signed: false,
                    },
                ),
                &mut state,
            );
            assert_eq!(
                f64::from_bits(state.zmm[4][0]),
                big as f64,
                "IntToFp u64 {reg:?}"
            );

            state.gpr[reg.gpr_index().unwrap() as usize] = 0;
            run_single_op(
                SmirOp::new(
                    OpId(0),
                    0x1000,
                    OpKind::FpToInt {
                        dst: gpr(reg),
                        src: xmm(4),
                        fp_precision: FpPrecision::F64,
                        int_width: OpWidth::W64,
                        signed: false,
                        round: FpRoundMode::RoundTowardZero,
                    },
                ),
                &mut state,
            );
            assert_eq!(
                state.gpr[reg.gpr_index().unwrap() as usize],
                big,
                "FpToInt u64 {reg:?}"
            );
        }

        // 4. X86ScalarFpToIntSat emits EVEX into RDX + state-slot commit for RSP/RBP/R31.
        for dst in [X86Reg::Rsp, X86Reg::Rbp, X86Reg::R31] {
            let mut block = SmirBlock::new(BlockId(0), 0x1000);
            block.ops.push(SmirOp::new(
                OpId(0),
                0x1000,
                OpKind::X86ScalarFpToIntSat {
                    dst: gpr(dst),
                    src: xmm(18),
                    elem: VecElementType::F64,
                    int_width: OpWidth::W64,
                    signed: true,
                    suppress_exceptions: true,
                },
            ));
            block.set_terminator(Terminator::Return { values: vec![] });
            let mut func = SmirFunction::new(FunctionId(0), block.id, 0x1000);
            func.add_block(block);
            let mut lowerer = X86_64Lowerer::new();
            lowerer
                .lower_function(&func)
                .expect("lower state-backed X86ScalarFpToIntSat");
            let code = lowerer.finalize().expect("finalize");
            // Verify EVEX vcvttsd2sis rdx, xmm18, {sae}: 62 B5 FF 18 6D D2 (verified via llvm-mc -mattr=+avx10.2)
            assert!(
                code.windows(6)
                    .any(|w| w == [0x62, 0xB5, 0xFF, 0x18, 0x6D, 0xD2]),
                "missing RDX-bridged EVEX bytes for {dst:?}: {code:02X?}"
            );
        }
    }
}
