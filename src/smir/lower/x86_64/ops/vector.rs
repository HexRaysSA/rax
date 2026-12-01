//! Tier-1 generic SIMD lowering (`VMin`, `VFma`, `VUnary`, `VShift`).

use crate::smir::ir::ops::{OpKind, SmirOp, X86OpHint, X86SsePrefix, X86VecMap};
use crate::smir::ir::types::{ShiftOp, SrcOperand, VReg, VecElementType, VecUnaryOp, VecWidth};
use crate::smir::lower::LowerError;
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::{VecEncoding, VecEncodingKind, X86_64Lowerer, X86Emitter};

impl X86_64Lowerer {
    /// Choose a low vector scratch register (`0..=2`) distinct from `a` and `b`.
    pub(super) fn pick_vec_scratch(width: VecWidth, a: PhysReg, b: PhysReg) -> PhysReg {
        let a_idx = a.encoding();
        let b_idx = b.encoding();
        let idx = (0u8..=2)
            .find(|&cand| cand != a_idx && cand != b_idx)
            .unwrap_or(2);
        match width {
            VecWidth::V128 => PhysReg::Xmm(idx),
            VecWidth::V256 => PhysReg::Ymm(idx),
            VecWidth::V512 => PhysReg::Zmm(idx),
            VecWidth::V64 => PhysReg::Xmm(idx),
        }
    }

    /// Save a low vector register (`idx < 8`) onto the stack without touching RFLAGS.
    /// Returns the number of stack bytes reserved (16 for SSE, 32 for VEX, 64 for EVEX).
    pub(super) fn emit_vec_scratch_push(
        &mut self,
        reg: PhysReg,
        use_evex: bool,
        use_vex: bool,
    ) -> i8 {
        let idx = reg.encoding();
        debug_assert!(idx < 8);
        let modrm = (idx << 3) | 0x04; // mod=00, reg=idx, rm=100 (SIB)
        if use_evex {
            // lea rsp, [rsp - 64]
            self.code.emit_bytes(&[0x48, 0x8D, 0x64, 0x24, 0xC0]);
            // vmovdqu64 [rsp], zmm{idx}
            self.code
                .emit_bytes(&[0x62, 0xF1, 0xFE, 0x48, 0x7F, modrm, 0x24]);
            64
        } else if use_vex {
            // lea rsp, [rsp - 32]
            self.code.emit_bytes(&[0x48, 0x8D, 0x64, 0x24, 0xE0]);
            // vmovdqu [rsp], ymm{idx}
            self.code.emit_bytes(&[0xC5, 0xFE, 0x7F, modrm, 0x24]);
            32
        } else {
            // lea rsp, [rsp - 16]
            self.code.emit_bytes(&[0x48, 0x8D, 0x64, 0x24, 0xF0]);
            // movdqu [rsp], xmm{idx}
            self.code.emit_bytes(&[0xF3, 0x0F, 0x7F, modrm, 0x24]);
            16
        }
    }

    /// Restore a previously pushed low vector register (`idx < 8`) without touching RFLAGS.
    pub(super) fn emit_vec_scratch_pop(&mut self, reg: PhysReg, bytes: i8) {
        let idx = reg.encoding();
        debug_assert!(idx < 8);
        let modrm = (idx << 3) | 0x04;
        match bytes {
            64 => {
                // vmovdqu64 zmm{idx}, [rsp]
                self.code
                    .emit_bytes(&[0x62, 0xF1, 0xFE, 0x48, 0x6F, modrm, 0x24]);
                // lea rsp, [rsp + 64]
                self.code.emit_bytes(&[0x48, 0x8D, 0x64, 0x24, 0x40]);
            }
            32 => {
                // vmovdqu ymm{idx}, [rsp]
                self.code.emit_bytes(&[0xC5, 0xFE, 0x6F, modrm, 0x24]);
                // lea rsp, [rsp + 32]
                self.code.emit_bytes(&[0x48, 0x8D, 0x64, 0x24, 0x20]);
            }
            _ => {
                // movdqu xmm{idx}, [rsp]
                self.code.emit_bytes(&[0xF3, 0x0F, 0x6F, modrm, 0x24]);
                // lea rsp, [rsp + 16]
                self.code.emit_bytes(&[0x48, 0x8D, 0x64, 0x24, 0x10]);
            }
        }
    }

    /// Emit `OpKind::VMin` across FP (`F32`/`F64`) and signed/unsigned integer
    /// (`I8`/`I16`/`I32`/`I64`) elements for 128/256/512-bit vectors.
    pub(crate) fn lower_op_vmin(
        &mut self,
        op: &SmirOp,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        lanes: u8,
        signed: bool,
    ) -> Result<(), LowerError> {
        let width =
            self.vec_width_from_lanes(elem, lanes)
                .ok_or_else(|| LowerError::UnsupportedOp {
                    op: format!("VMin {:?}x{} (signed={})", elem, lanes, signed),
                })?;
        let dst_reg = self.get_dst_reg(dst)?;
        let src1_reg = self.get_reg(src1)?;
        let src2_reg = self.get_reg(src2)?;
        if !dst_reg.is_vec() || !src1_reg.is_vec() || !src2_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "VMin".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }

        if let Some(enc_hint) = self.vec_hint(op.x86_hint) {
            let enc = self.coerce_vec_encoding(
                VecEncoding { width, ..enc_hint },
                &[dst_reg, src1_reg, src2_reg],
            );
            self.emit_vec_rrr(enc, dst_reg, src1_reg, src2_reg);
            return Ok(());
        }

        let (map, pp, opcode, evex_only, evex_w) = match (elem, signed) {
            (VecElementType::F32, _) => (X86VecMap::Map0F, X86SsePrefix::None, 0x5D, false, false),
            (VecElementType::F64, _) => (X86VecMap::Map0F, X86SsePrefix::OpSize, 0x5D, false, true),
            (VecElementType::I8, true) => {
                (X86VecMap::Map0F38, X86SsePrefix::OpSize, 0x38, false, false)
            }
            (VecElementType::I8, false) => {
                (X86VecMap::Map0F, X86SsePrefix::OpSize, 0xDA, false, false)
            }
            (VecElementType::I16, true) => {
                (X86VecMap::Map0F, X86SsePrefix::OpSize, 0xEA, false, false)
            }
            (VecElementType::I16, false) => {
                (X86VecMap::Map0F38, X86SsePrefix::OpSize, 0x3A, false, false)
            }
            (VecElementType::I32, true) => {
                (X86VecMap::Map0F38, X86SsePrefix::OpSize, 0x39, false, false)
            }
            (VecElementType::I32, false) => {
                (X86VecMap::Map0F38, X86SsePrefix::OpSize, 0x3B, false, false)
            }
            (VecElementType::I64, true) => {
                (X86VecMap::Map0F38, X86SsePrefix::OpSize, 0x39, true, true)
            }
            (VecElementType::I64, false) => {
                (X86VecMap::Map0F38, X86SsePrefix::OpSize, 0x3B, true, true)
            }
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("VMin {:?}x{} (signed={})", elem, lanes, signed),
                });
            }
        };

        let needs_evex = evex_only || self.vec_requires_evex(width, &[dst_reg, src1_reg, src2_reg]);
        // For FP MINPS/MINPD when dst aliases src2 (and not src1), use 3-operand VEX
        // so source order (and unordered-select-src2 tie-breaking) is preserved cleanly.
        let fp_alias_needs_vex = matches!(elem, VecElementType::F32 | VecElementType::F64)
            && dst_reg.encoding() == src2_reg.encoding()
            && dst_reg.encoding() != src1_reg.encoding();
        let needs_vex = width != VecWidth::V128
            || self.vec_requires_vex(&[dst_reg, src1_reg, src2_reg])
            || fp_alias_needs_vex;

        if needs_evex || needs_vex {
            let kind = if needs_evex {
                VecEncodingKind::Evex
            } else {
                VecEncodingKind::Vex
            };
            let enc = VecEncoding {
                kind,
                map,
                pp,
                opcode,
                width,
                w: needs_evex && evex_w,
            };
            self.emit_vec_rrr(enc, dst_reg, src1_reg, src2_reg);
            return Ok(());
        }

        // Legacy 128-bit SSE path. Integer MIN is commutative, so if dst == src2
        // we can swap inputs to avoid clobbering src2 before the operation.
        let (lhs, rhs) = if dst_reg.encoding() == src2_reg.encoding()
            && dst_reg.encoding() != src1_reg.encoding()
        {
            (src2_reg, src1_reg)
        } else {
            (src1_reg, src2_reg)
        };
        let prefix = match pp {
            X86SsePrefix::None => None,
            X86SsePrefix::OpSize => Some(0x66),
            X86SsePrefix::Rep => Some(0xF3),
            X86SsePrefix::Repne => Some(0xF2),
        };
        if dst_reg.encoding() != lhs.encoding() {
            let mut emitter = X86Emitter::new(&mut self.code);
            let mov_opcode = if prefix.is_none() { 0x28 } else { 0x6F };
            emitter.emit_sse_mov_rr(prefix, mov_opcode, dst_reg, lhs);
        }
        let mut emitter = X86Emitter::new(&mut self.code);
        match map {
            X86VecMap::Map0F => emitter.emit_sse_mov_rr(prefix, opcode, dst_reg, rhs),
            X86VecMap::Map0F38 => emitter.emit_sse_op38_rr(prefix, opcode, dst_reg, rhs),
            X86VecMap::Map0F3A | X86VecMap::Map5 | X86VecMap::Map6 => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("VMin map {:?}", map),
                });
            }
        }
        Ok(())
    }

    /// Emit `OpKind::VFma` (`dst = (±src1 * src2) ± acc`) using FMA3 (`VFMADD`/`VFMSUB`/
    /// `VFNMADD`/`VFNMSUB`) across 128/256/512-bit vectors, preserving every operand
    /// aliasing pattern without clobbering any register or flag.
    pub(crate) fn lower_op_vfma(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        acc: VReg,
        elem: VecElementType,
        lanes: u8,
        negate_product: bool,
        negate_acc: bool,
    ) -> Result<(), LowerError> {
        if !matches!(elem, VecElementType::F32 | VecElementType::F64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("VFma {:?}x{}", elem, lanes),
            });
        }
        let width =
            self.vec_width_from_lanes(elem, lanes)
                .ok_or_else(|| LowerError::UnsupportedOp {
                    op: format!("VFma {:?}x{}", elem, lanes),
                })?;
        let dst_reg = self.get_dst_reg(dst)?;
        let src1_reg = self.get_reg(src1)?;
        let src2_reg = self.get_reg(src2)?;
        let acc_reg = self.get_reg(acc)?;
        if !dst_reg.is_vec() || !src1_reg.is_vec() || !src2_reg.is_vec() || !acc_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "VFma".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }

        let kind = if self.vec_requires_evex(width, &[dst_reg, src1_reg, src2_reg, acc_reg]) {
            VecEncodingKind::Evex
        } else {
            VecEncodingKind::Vex
        };
        let w = elem == VecElementType::F64;

        // Choose FMA3 operand order to avoid extra moves whenever dst aliases an input:
        //   231 (0xB8/BA/BC/BE): dst = ±(vvvv * rm) ± dst  -> handles dst == acc
        //   213 (0xA8/AA/AC/AE): dst = ±(vvvv * dst) ± rm  -> handles dst == src1 or dst == src2
        //   All distinct: copy acc into dst, then emit 231(dst, src1, src2).
        let (opcode, vvvv_reg, rm_reg) = if dst_reg.encoding() == acc_reg.encoding() {
            let op231 = match (negate_product, negate_acc) {
                (false, false) => 0xB8, // VFMADD231PS/PD
                (false, true) => 0xBA,  // VFMSUB231PS/PD
                (true, false) => 0xBC,  // VFNMADD231PS/PD
                (true, true) => 0xBE,   // VFNMSUB231PS/PD
            };
            (op231, src1_reg, src2_reg)
        } else if dst_reg.encoding() == src1_reg.encoding() {
            let op213 = match (negate_product, negate_acc) {
                (false, false) => 0xA8, // VFMADD213PS/PD
                (false, true) => 0xAA,  // VFMSUB213PS/PD
                (true, false) => 0xAC,  // VFNMADD213PS/PD
                (true, true) => 0xAE,   // VFNMSUB213PS/PD
            };
            (op213, src2_reg, acc_reg)
        } else if dst_reg.encoding() == src2_reg.encoding() {
            let op213 = match (negate_product, negate_acc) {
                (false, false) => 0xA8,
                (false, true) => 0xAA,
                (true, false) => 0xAC,
                (true, true) => 0xAE,
            };
            (op213, src1_reg, acc_reg)
        } else {
            // Move acc -> dst using VMOVAPS/VMOVAPD (non-flag-modifying, full width).
            let mov_enc = VecEncoding {
                kind,
                map: X86VecMap::Map0F,
                pp: if w {
                    X86SsePrefix::OpSize
                } else {
                    X86SsePrefix::None
                },
                opcode: 0x28,
                width,
                w: matches!(kind, VecEncodingKind::Evex) && w,
            };
            self.emit_vec_rr(mov_enc, dst_reg, acc_reg, 0);
            let op231 = match (negate_product, negate_acc) {
                (false, false) => 0xB8,
                (false, true) => 0xBA,
                (true, false) => 0xBC,
                (true, true) => 0xBE,
            };
            (op231, src1_reg, src2_reg)
        };

        let fma_enc = VecEncoding {
            kind,
            map: X86VecMap::Map0F38,
            pp: X86SsePrefix::OpSize,
            opcode,
            width,
            w,
        };
        self.emit_vec_rrr(fma_enc, dst_reg, vvvv_reg, rm_reg);
        Ok(())
    }

    /// Emit `OpKind::VUnary` (`Abs`, `Neg`, `FSqrt`, `FRecipEstimate`, `FRsqrtEstimate`,
    /// `FAbs`, `FNeg`) across 128/256/512-bit vectors.
    pub(crate) fn lower_op_vunary(
        &mut self,
        op: &SmirOp,
        dst: VReg,
        src: VReg,
        elem: VecElementType,
        lanes: u8,
        unary: VecUnaryOp,
    ) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        let src_reg = self.get_reg(src)?;
        if !dst_reg.is_vec() || !src_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: format!("VUnary {:?}", unary),
                operand: "requires vector registers".to_string(),
            });
        }
        if matches!(
            unary,
            VecUnaryOp::Not
                | VecUnaryOp::Cnt
                | VecUnaryOp::Clz
                | VecUnaryOp::Cls
                | VecUnaryOp::Rbit
                | VecUnaryOp::Rev16
                | VecUnaryOp::Rev32
                | VecUnaryOp::Rev64
        ) {
            return self.lower_op_vunary_ext(dst_reg, src_reg, elem, lanes, unary);
        }
        let width =
            self.vec_width_from_lanes(elem, lanes)
                .ok_or_else(|| LowerError::UnsupportedOp {
                    op: format!("VUnary {:?} {:?}x{} (x86)", unary, elem, lanes),
                })?;

        match unary {
            VecUnaryOp::Abs
                if matches!(
                    elem,
                    VecElementType::I8
                        | VecElementType::I16
                        | VecElementType::I32
                        | VecElementType::I64
                ) =>
            {
                if let Some(enc) = self.vec_hint(op.x86_hint) {
                    self.emit_vec_rr(VecEncoding { width, ..enc }, dst_reg, src_reg, 0);
                    return Ok(());
                }
                if matches!(op.x86_hint, Some(X86OpHint::SseOp { .. })) {
                    if elem == VecElementType::I64 || width != VecWidth::V128 {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("legacy VUnary Abs {:?}x{}", elem, lanes),
                        });
                    }
                    let prefix = self.sse_prefix(op.x86_hint).or(Some(0x66));
                    let opcode = self.sse_opcode(
                        op.x86_hint,
                        match elem {
                            VecElementType::I8 => 0x1C,
                            VecElementType::I16 => 0x1D,
                            VecElementType::I32 => 0x1E,
                            _ => unreachable!(),
                        },
                    );
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_sse_op38_rr(prefix, opcode, dst_reg, src_reg);
                    return Ok(());
                }

                let (opcode, evex_only, evex_w) = match elem {
                    VecElementType::I8 => (0x1C, false, false),
                    VecElementType::I16 => (0x1D, false, false),
                    VecElementType::I32 => (0x1E, false, false),
                    VecElementType::I64 => (0x1F, true, true),
                    _ => unreachable!(),
                };
                let needs_evex = evex_only || self.vec_requires_evex(width, &[dst_reg, src_reg]);
                if needs_evex
                    || width != VecWidth::V128
                    || self.vec_requires_vex(&[dst_reg, src_reg])
                {
                    let enc = VecEncoding {
                        kind: if needs_evex {
                            VecEncodingKind::Evex
                        } else {
                            VecEncodingKind::Vex
                        },
                        map: X86VecMap::Map0F38,
                        pp: X86SsePrefix::OpSize,
                        opcode,
                        width,
                        w: needs_evex && evex_w,
                    };
                    self.emit_vec_rr(enc, dst_reg, src_reg, 0);
                } else {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_sse_op38_rr(Some(0x66), opcode, dst_reg, src_reg);
                }
                Ok(())
            }

            VecUnaryOp::FSqrt if matches!(elem, VecElementType::F32 | VecElementType::F64) => {
                if let Some(enc) = self.vec_hint(op.x86_hint) {
                    self.emit_vec_rr(VecEncoding { width, ..enc }, dst_reg, src_reg, 0);
                    return Ok(());
                }
                let is_f64 = elem == VecElementType::F64;
                let needs_evex = self.vec_requires_evex(width, &[dst_reg, src_reg]);
                if needs_evex
                    || width != VecWidth::V128
                    || self.vec_requires_vex(&[dst_reg, src_reg])
                {
                    let enc = VecEncoding {
                        kind: if needs_evex {
                            VecEncodingKind::Evex
                        } else {
                            VecEncodingKind::Vex
                        },
                        map: X86VecMap::Map0F,
                        pp: if is_f64 {
                            X86SsePrefix::OpSize
                        } else {
                            X86SsePrefix::None
                        },
                        opcode: 0x51,
                        width,
                        w: needs_evex && is_f64,
                    };
                    self.emit_vec_rr(enc, dst_reg, src_reg, 0);
                } else {
                    let prefix = if is_f64 { Some(0x66) } else { None };
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_sse_mov_rr(prefix, 0x51, dst_reg, src_reg);
                }
                Ok(())
            }

            VecUnaryOp::FRecipEstimate | VecUnaryOp::FRsqrtEstimate
                if elem == VecElementType::F32
                    && matches!(width, VecWidth::V128 | VecWidth::V256)
                    && !self.vec_requires_evex(width, &[dst_reg, src_reg]) =>
            {
                let opcode = if unary == VecUnaryOp::FRecipEstimate {
                    0x53 // RCPPS / VRCPPS
                } else {
                    0x52 // RSQRTPS / VRSQRTPS
                };
                if width != VecWidth::V128 || self.vec_requires_vex(&[dst_reg, src_reg]) {
                    let enc = VecEncoding {
                        kind: VecEncodingKind::Vex,
                        map: X86VecMap::Map0F,
                        pp: X86SsePrefix::None,
                        opcode,
                        width,
                        w: false,
                    };
                    self.emit_vec_rr(enc, dst_reg, src_reg, 0);
                } else {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_sse_mov_rr(None, opcode, dst_reg, src_reg);
                }
                Ok(())
            }

            VecUnaryOp::Neg
                if matches!(
                    elem,
                    VecElementType::I8
                        | VecElementType::I16
                        | VecElementType::I32
                        | VecElementType::I64
                ) =>
            {
                let sub_opcode = match elem {
                    VecElementType::I8 => 0xF8,
                    VecElementType::I16 => 0xF9,
                    VecElementType::I32 => 0xFA,
                    VecElementType::I64 => 0xFB,
                    _ => unreachable!(),
                };
                let needs_evex = self.vec_requires_evex(width, &[dst_reg, src_reg]);
                let needs_vex =
                    width != VecWidth::V128 || self.vec_requires_vex(&[dst_reg, src_reg]);
                let aliased = dst_reg.encoding() == src_reg.encoding();

                let (zero_reg, saved_bytes) = if aliased {
                    let tmp = Self::pick_vec_scratch(width, dst_reg, src_reg);
                    let bytes = self.emit_vec_scratch_push(tmp, needs_evex, needs_vex);
                    (tmp, Some(bytes))
                } else {
                    (dst_reg, None)
                };

                if needs_evex {
                    // VPXORD zero_reg, zero_reg, zero_reg
                    let xor_enc = VecEncoding {
                        kind: VecEncodingKind::Evex,
                        map: X86VecMap::Map0F,
                        pp: X86SsePrefix::OpSize,
                        opcode: 0xEF,
                        width,
                        w: false,
                    };
                    self.emit_vec_rrr(xor_enc, zero_reg, zero_reg, zero_reg);
                    let sub_enc = VecEncoding {
                        kind: VecEncodingKind::Evex,
                        map: X86VecMap::Map0F,
                        pp: X86SsePrefix::OpSize,
                        opcode: sub_opcode,
                        width,
                        w: elem == VecElementType::I64,
                    };
                    self.emit_vec_rrr(sub_enc, dst_reg, zero_reg, src_reg);
                } else if needs_vex {
                    let xor_enc = VecEncoding {
                        kind: VecEncodingKind::Vex,
                        map: X86VecMap::Map0F,
                        pp: X86SsePrefix::OpSize,
                        opcode: 0xEF,
                        width,
                        w: false,
                    };
                    self.emit_vec_rrr(xor_enc, zero_reg, zero_reg, zero_reg);
                    let sub_enc = VecEncoding {
                        kind: VecEncodingKind::Vex,
                        map: X86VecMap::Map0F,
                        pp: X86SsePrefix::OpSize,
                        opcode: sub_opcode,
                        width,
                        w: false,
                    };
                    self.emit_vec_rrr(sub_enc, dst_reg, zero_reg, src_reg);
                } else {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    // pxor zero_reg, zero_reg
                    emitter.emit_sse_mov_rr(Some(0x66), 0xEF, zero_reg, zero_reg);
                    // psub{b,w,d,q} zero_reg, src_reg
                    emitter.emit_sse_mov_rr(Some(0x66), sub_opcode, zero_reg, src_reg);
                    if aliased {
                        // movdqa dst_reg, zero_reg
                        emitter.emit_sse_mov_rr(Some(0x66), 0x6F, dst_reg, zero_reg);
                    }
                }

                if let Some(bytes) = saved_bytes {
                    self.emit_vec_scratch_pop(zero_reg, bytes);
                }
                Ok(())
            }

            VecUnaryOp::FAbs | VecUnaryOp::FNeg
                if matches!(elem, VecElementType::F32 | VecElementType::F64) =>
            {
                let is_f64 = elem == VecElementType::F64;
                let is_abs = unary == VecUnaryOp::FAbs;
                let needs_evex = self.vec_requires_evex(width, &[dst_reg, src_reg]);
                let needs_vex =
                    width != VecWidth::V128 || self.vec_requires_vex(&[dst_reg, src_reg]);
                let tmp = Self::pick_vec_scratch(width, dst_reg, src_reg);
                let saved_bytes = self.emit_vec_scratch_push(tmp, needs_evex, needs_vex);

                // Shift parameters to synthesize per-lane mask from all-ones:
                //   FAbs F32: SRLD 1  -> 0x7FFF_FFFF
                //   FNeg F32: SLLD 31 -> 0x8000_0000
                //   FAbs F64: SRLQ 1  -> 0x7FFF_FFFF_FFFF_FFFF
                //   FNeg F64: SLLQ 63 -> 0x8000_0000_0000_0000
                let (shift_opcode, shift_digit, shift_imm) = match (is_f64, is_abs) {
                    (false, true) => (0x72u8, 2u8, 1u8),
                    (false, false) => (0x72u8, 6u8, 31u8),
                    (true, true) => (0x73u8, 2u8, 1u8),
                    (true, false) => (0x73u8, 6u8, 63u8),
                };

                if needs_evex {
                    // VPTERNLOGD tmp, tmp, tmp, 0xFF (all-ones across full vector width)
                    let ones_enc = VecEncoding {
                        kind: VecEncodingKind::Evex,
                        map: X86VecMap::Map0F3A,
                        pp: X86SsePrefix::OpSize,
                        opcode: 0x25,
                        width,
                        w: false,
                    };
                    self.emit_vec_rrr_imm(ones_enc, tmp, tmp, tmp, 0xFF);
                    let shift_enc = VecEncoding {
                        kind: VecEncodingKind::Evex,
                        map: X86VecMap::Map0F,
                        pp: X86SsePrefix::OpSize,
                        opcode: shift_opcode,
                        width,
                        w: is_f64,
                    };
                    self.emit_vec_shift_imm_digit(shift_enc, tmp, tmp, shift_digit, shift_imm);
                    // VPANDD/VPANDQ (0xDB) or VPXORD/VPXORQ (0xEF)
                    let logic_enc = VecEncoding {
                        kind: VecEncodingKind::Evex,
                        map: X86VecMap::Map0F,
                        pp: X86SsePrefix::OpSize,
                        opcode: if is_abs { 0xDB } else { 0xEF },
                        width,
                        w: is_f64,
                    };
                    self.emit_vec_rrr(logic_enc, dst_reg, src_reg, tmp);
                } else if needs_vex {
                    // VPCMPEQD tmp, tmp, tmp (all-ones across full 128/256-bit vector)
                    let ones_enc = VecEncoding {
                        kind: VecEncodingKind::Vex,
                        map: X86VecMap::Map0F,
                        pp: X86SsePrefix::OpSize,
                        opcode: 0x76,
                        width,
                        w: false,
                    };
                    self.emit_vec_rrr(ones_enc, tmp, tmp, tmp);
                    let shift_enc = VecEncoding {
                        kind: VecEncodingKind::Vex,
                        map: X86VecMap::Map0F,
                        pp: X86SsePrefix::OpSize,
                        opcode: shift_opcode,
                        width,
                        w: false,
                    };
                    self.emit_vec_shift_imm_digit(shift_enc, tmp, tmp, shift_digit, shift_imm);
                    let logic_enc = VecEncoding {
                        kind: VecEncodingKind::Vex,
                        map: X86VecMap::Map0F,
                        pp: if is_f64 {
                            X86SsePrefix::OpSize
                        } else {
                            X86SsePrefix::None
                        },
                        opcode: if is_abs { 0x54 } else { 0x57 }, // VANDPS/PD or VXORPS/PD
                        width,
                        w: false,
                    };
                    self.emit_vec_rrr(logic_enc, dst_reg, src_reg, tmp);
                } else {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    // pcmpeqd tmp, tmp
                    emitter.emit_sse_mov_rr(Some(0x66), 0x76, tmp, tmp);
                    // psrl{d,q}/psll{d,q} tmp, imm
                    emitter.code.emit_u8(0x66);
                    emitter.code.emit_u8(0x0F);
                    emitter.code.emit_u8(shift_opcode);
                    emitter.emit_modrm_digit(0b11, shift_digit, tmp);
                    emitter.code.emit_u8(shift_imm);
                    let fp_prefix = if is_f64 { Some(0x66) } else { None };
                    if dst_reg != src_reg {
                        emitter.emit_sse_mov_rr(fp_prefix, 0x28, dst_reg, src_reg);
                    }
                    emitter.emit_sse_mov_rr(
                        fp_prefix,
                        if is_abs { 0x54 } else { 0x57 },
                        dst_reg,
                        tmp,
                    );
                }

                self.emit_vec_scratch_pop(tmp, saved_bytes);
                Ok(())
            }

            _ => Err(LowerError::UnsupportedOp {
                op: format!("VUnary {:?} {:?}x{} (x86)", unary, elem, lanes),
            }),
        }
    }

    /// Emit `OpKind::VShift` (`Lsl`, `Lsr`, `Asr`) across `I16`, `I32`, and `I64`
    /// elements for 128/256/512-bit vectors.
    pub(crate) fn lower_op_vshift(
        &mut self,
        op: &SmirOp,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        shift: ShiftOp,
        elem: VecElementType,
        lanes: u8,
    ) -> Result<(), LowerError> {
        if elem == VecElementType::I8 || matches!(amount, SrcOperand::Reg(_)) {
            let dst_reg = self.get_dst_reg(dst)?;
            let src_reg = self.get_reg(src)?;
            if !dst_reg.is_vec() || !src_reg.is_vec() {
                return Err(LowerError::InvalidOperand {
                    op: "VShift".to_string(),
                    operand: "requires vector registers".to_string(),
                });
            }
            return self.lower_op_vshift_ext(dst_reg, src_reg, amount, shift, elem, lanes, false);
        }
        let (opcode, digit, evex_only, evex_w) = match (elem, shift) {
            (VecElementType::I16, ShiftOp::Lsl) => (0x71, 6, false, false),
            (VecElementType::I16, ShiftOp::Lsr) => (0x71, 2, false, false),
            (VecElementType::I16, ShiftOp::Asr) => (0x71, 4, false, false),
            (VecElementType::I32, ShiftOp::Lsl) => (0x72, 6, false, false),
            (VecElementType::I32, ShiftOp::Lsr) => (0x72, 2, false, false),
            (VecElementType::I32, ShiftOp::Asr) => (0x72, 4, false, false),
            (VecElementType::I64, ShiftOp::Lsl) => (0x73, 6, false, true),
            (VecElementType::I64, ShiftOp::Lsr) => (0x73, 2, false, true),
            (VecElementType::I64, ShiftOp::Asr) => (0x72, 4, true, true), // EVEX VPSRAQ
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("VShift {:?} {:?}x{}", shift, elem, lanes),
                });
            }
        };

        let raw_imm = match amount {
            SrcOperand::Imm(val) => {
                if *val < 0 || *val > u8::MAX as i64 {
                    return Err(LowerError::InvalidOperand {
                        op: "VShift".to_string(),
                        operand: "imm out of range".to_string(),
                    });
                }
                *val as u8
            }
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: "VShift with non-imm".to_string(),
                });
            }
        };

        let width =
            self.vec_width_from_lanes(elem, lanes)
                .ok_or_else(|| LowerError::UnsupportedOp {
                    op: format!("VShift {:?}x{}", elem, lanes),
                })?;
        let dst_reg = self.get_dst_reg(dst)?;
        let src_reg = self.get_reg(src)?;
        if !dst_reg.is_vec() || !src_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "VShift".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }

        // Preserve exact immediate for hinted x86 encodings; for generic unhinted
        // SMIR VShift, reduce modulo element width to match interpreter semantics.
        let elem_bits = elem.bytes() * 8;
        let imm = if op.x86_hint.is_some() {
            raw_imm
        } else {
            (u32::from(raw_imm) % elem_bits) as u8
        };

        if let Some(enc_hint) = self.vec_hint(op.x86_hint) {
            let enc =
                self.coerce_vec_encoding(VecEncoding { width, ..enc_hint }, &[dst_reg, src_reg]);
            self.emit_vec_shift_imm_digit(enc, dst_reg, src_reg, digit, imm);
            return Ok(());
        }

        let needs_evex = evex_only || self.vec_requires_evex(width, &[dst_reg, src_reg]);
        if needs_evex || width != VecWidth::V128 || self.vec_requires_vex(&[dst_reg, src_reg]) {
            let kind = if needs_evex {
                VecEncodingKind::Evex
            } else {
                VecEncodingKind::Vex
            };
            let enc = VecEncoding {
                kind,
                map: X86VecMap::Map0F,
                pp: X86SsePrefix::OpSize,
                opcode,
                width,
                w: needs_evex && evex_w,
            };
            self.emit_vec_shift_imm_digit(enc, dst_reg, src_reg, digit, imm);
        } else {
            if dst_reg != src_reg {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_sse_mov_rr(Some(0x66), 0x6F, dst_reg, src_reg);
            }
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.code.emit_u8(0x66);
            emitter.emit_rex_for_xmm(PhysReg::Xmm(0), dst_reg);
            emitter.code.emit_u8(0x0F);
            emitter.code.emit_u8(opcode);
            emitter.emit_modrm_digit(0b11, digit, dst_reg);
            emitter.code.emit_u8(imm);
        }
        Ok(())
    }
}
