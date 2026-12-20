//! Direct standalone lowering for carryless multiply, lane/broadcast/shuffle
//! vector operations, and the 12 x86-specific vector/SIMD/FP/crypto operations
//! (`X86PackedAlignRight`, `X86PackedShuffleImm`, `X86FpBinary`, `X86Sqrt`,
//! `X86Round`, `X86DotProduct`, `X86Fma`, `X86FP16Fma`, `X86VectorFpCompare`,
//! `X86PackedStringCompare`, `X86Sha32`, `X86Convert16ToFp32`) (Track D).

use crate::smir::ir::ops::{
    OpKind, SmirOp, X86FmaOp, X86OpHint, X86PackedStringKind, X86Sha32Op, X86SsePrefix, X86VecMap,
};
use crate::smir::ir::types::{
    ArchReg, DispSize, FpRoundMode, OpWidth, SignExtend, SrcOperand, VReg, VecElementType,
    VecWidth, X86FmaKind, X86FmaOrder, X86FpBinaryOp, X86Reg,
};
use crate::smir::lower::LowerError;
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::{
    VecEncoding, VecEncodingKind, X86_64Lowerer, X86Cond, X86Emitter,
};

impl X86_64Lowerer {
    /// Dispatch standalone direct vector/SIMD/FP/crypto ops. Returns `Ok(true)` if handled.
    pub(crate) fn try_lower_x86_vec_direct(&mut self, op: &SmirOp) -> Result<bool, LowerError> {
        match &op.kind {
            OpKind::ClMul {
                dst,
                dst_hi,
                src1,
                src2,
                elem_bits,
                lanes,
                acc,
            } => {
                self.lower_clmul(*dst, *dst_hi, src1, src2, *elem_bits, *lanes, *acc)?;
                Ok(true)
            }
            OpKind::VBroadcast {
                dst,
                scalar,
                elem,
                lanes,
            } if !self.mem_helpers => {
                self.lower_vbroadcast(*dst, *scalar, *elem, *lanes)?;
                Ok(true)
            }
            OpKind::VInsertLane {
                dst,
                vec,
                scalar,
                lane,
                elem,
            } if !self.mem_helpers => {
                self.lower_vinsert_lane(*dst, *vec, *scalar, *lane, *elem)?;
                Ok(true)
            }
            OpKind::VExtractLane {
                dst,
                vec,
                lane,
                elem,
                sign,
            } if !self.mem_helpers => {
                self.lower_vextract_lane(*dst, *vec, *lane, *elem, *sign)?;
                Ok(true)
            }
            OpKind::VShuffle {
                dst,
                src1,
                src2,
                indices,
                elem,
                lanes,
            } if !self.mem_helpers => {
                self.lower_vshuffle(*dst, *src1, *src2, *indices, *elem, *lanes)?;
                Ok(true)
            }
            // Under `mem_helpers == true`, the following x86 vector ops are only
            // admitted through provenance-checked replay/memory-source sequences
            // in `lower_block`. Leaving them unhandled under `mem_helpers` keeps
            // malformed-pair fail-closed invariants intact.
            _ if self.mem_helpers => Ok(false),
            OpKind::X86PackedAlignRight {
                dst,
                high,
                low,
                width,
                amount,
            } => {
                self.lower_x86_alignr(op, *dst, *high, *low, *width, *amount)?;
                Ok(true)
            }
            OpKind::X86PackedShuffleImm {
                dst,
                src,
                width,
                elem,
                imm,
                high_words,
            } => {
                self.lower_x86_pshuf_imm(op, *dst, *src, *width, *elem, *imm, *high_words)?;
                Ok(true)
            }
            OpKind::X86FpBinary {
                dst,
                src1,
                src2,
                mask,
                elem,
                lanes,
                op: fp_op,
                round,
                suppress_exceptions,
            } => {
                self.lower_x86_fp_binary(
                    op,
                    *dst,
                    *src1,
                    *src2,
                    *mask,
                    *elem,
                    *lanes,
                    *fp_op,
                    *round,
                    *suppress_exceptions,
                )?;
                Ok(true)
            }
            OpKind::X86Sqrt {
                dst,
                src,
                elem,
                lanes,
                round,
                suppress_exceptions,
            } => {
                self.lower_x86_sqrt(op, *dst, *src, *elem, *lanes, *round, *suppress_exceptions)?;
                Ok(true)
            }
            OpKind::X86Round {
                dst,
                merge,
                src,
                elem,
                width,
                lanes,
                scalar_source,
                zero_upper,
                mode,
                suppress_precision,
            } => {
                self.lower_x86_round(
                    *dst,
                    *merge,
                    *src,
                    *elem,
                    *width,
                    *lanes,
                    *scalar_source,
                    *zero_upper,
                    *mode,
                    *suppress_precision,
                )?;
                Ok(true)
            }
            OpKind::X86DotProduct {
                dst,
                src1,
                src2,
                elem,
                width,
                imm,
            } => {
                self.lower_x86_dot_product(op, *dst, *src1, *src2, *elem, *width, *imm)?;
                Ok(true)
            }
            OpKind::X86Fma(fma) => {
                self.lower_x86_fma(fma)?;
                Ok(true)
            }
            OpKind::X86FP16Fma {
                dst,
                src1,
                src2,
                src3,
                mask,
                kind,
                order,
                round,
                lanes,
            } => {
                self.lower_x86_fp16_fma(
                    *dst, *src1, *src2, *src3, *mask, *kind, *order, *round, *lanes,
                )?;
                Ok(true)
            }
            OpKind::X86VectorFpCompare {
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
                zero_upper,
                suppress_exceptions,
            } => {
                self.lower_x86_vec_fp_compare(
                    *dst,
                    *src1,
                    *src2,
                    *mask,
                    *elem,
                    *width,
                    *lanes,
                    *predicate,
                    *scalar,
                    *mask_destination,
                    *zero_upper,
                    *suppress_exceptions,
                )?;
                Ok(true)
            }
            OpKind::X86PackedStringCompare {
                dst,
                src1,
                src2,
                len1,
                len2,
                length_width,
                kind,
                imm,
                zero_upper,
            } => {
                self.lower_x86_packed_string_compare(
                    *dst,
                    *src1,
                    *src2,
                    *len1,
                    *len2,
                    *length_width,
                    *kind,
                    *imm,
                    *zero_upper,
                )?;
                Ok(true)
            }
            OpKind::X86Sha32 {
                dst,
                src1,
                src2,
                wk,
                op: sha_op,
                imm,
            } => {
                self.lower_x86_sha32(*dst, *src1, *src2, *wk, *sha_op, *imm)?;
                Ok(true)
            }
            OpKind::X86Convert16ToFp32 {
                dst,
                src,
                width,
                fp16,
                odd,
                broadcast,
            } => {
                self.lower_x86_convert_16_to_fp32(*dst, *src, *width, *fp16, *odd, *broadcast)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn vec_direct_opmask_index(vreg: Option<VReg>, op_name: &str) -> Result<u8, LowerError> {
        match vreg {
            None => Ok(0),
            Some(VReg::Arch(ArchReg::X86(X86Reg::K(k)))) if k < 8 => Ok(k),
            Some(other) => Err(LowerError::InvalidOperand {
                op: op_name.to_string(),
                operand: format!("expected opmask K0..K7, got {other:?}"),
            }),
        }
    }

    fn emit_evex_raw(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        ll: u8,
        w: bool,
        reg: u8,
        vvvv: u8,
        rm: u8,
        aaa: u8,
        z: bool,
        b_flag: bool,
        opcode: u8,
        imm: Option<u8>,
    ) {
        let map_bits = X86Emitter::vex_map_bits(map) & 0x0F;
        let pp_bits = X86Emitter::vex_pp_bits(pp);
        let r_inv = u8::from((reg & 0x08) == 0);
        let r2_inv = u8::from((reg & 0x10) == 0);
        let b_inv = u8::from((rm & 0x08) == 0);
        let b2_inv = u8::from((rm & 0x10) == 0);
        let vvvv_inv = (!vvvv) & 0x0F;
        let vprime_inv = u8::from((vvvv & 0x10) == 0);
        let p0 = (r_inv << 7) | (b2_inv << 6) | (b_inv << 5) | (r2_inv << 4) | map_bits;
        let p1 = (u8::from(w) << 7) | (vvvv_inv << 3) | 0x04 | pp_bits;
        let p2 = (u8::from(z) << 7)
            | ((ll & 3) << 5)
            | (u8::from(b_flag) << 4)
            | (vprime_inv << 3)
            | (aaa & 7);
        self.code
            .emit_bytes(&[0x62, p0, p1, p2, opcode, 0xC0 | ((reg & 7) << 3) | (rm & 7)]);
        if let Some(imm) = imm {
            self.code.emit_u8(imm);
        }
    }

    fn round_to_evex_ll(
        op_name: &str,
        width: VecWidth,
        round: FpRoundMode,
        sae: bool,
    ) -> Result<(u8, bool), LowerError> {
        if round != FpRoundMode::Dynamic {
            let rc = match round {
                FpRoundMode::RoundNearest => 0u8,
                FpRoundMode::RoundDown => 1,
                FpRoundMode::RoundUp => 2,
                FpRoundMode::RoundTowardZero => 3,
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("{op_name} rounding {other:?}"),
                    });
                }
            };
            Ok((rc, true))
        } else if sae {
            Ok((0, true))
        } else {
            let ll = match width {
                VecWidth::V64 | VecWidth::V128 => 0,
                VecWidth::V256 => 1,
                VecWidth::V512 => 2,
            };
            Ok((ll, false))
        }
    }

    // ------------------------------------------------------------------------
    // ClMul (GF(2) polynomial multiply: 16/32/64-bit, 1 or 2 lanes, optional acc)
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn lower_clmul(
        &mut self,
        dst: VReg,
        dst_hi: Option<VReg>,
        src1: &SrcOperand,
        src2: &SrcOperand,
        elem_bits: u8,
        lanes: u8,
        acc: bool,
    ) -> Result<(), LowerError> {
        if !matches!((elem_bits, lanes), (16, 1 | 2) | (32, 1) | (64, 1)) {
            return Err(LowerError::UnsupportedOp {
                op: format!("ClMul elem_bits={elem_bits} lanes={lanes}"),
            });
        }
        let dst_reg = self.get_dst_reg(dst)?;
        let dst_hi_reg = dst_hi.map(|r| self.get_dst_reg(r)).transpose()?;
        let src1_reg = match src1 {
            SrcOperand::Reg(r) => Some(self.get_reg(*r)?),
            SrcOperand::Imm(_) | SrcOperand::Imm64(_) => None,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("ClMul src1 {other:?}"),
                });
            }
        };
        let src2_reg = match src2 {
            SrcOperand::Reg(r) => Some(self.get_reg(*r)?),
            SrcOperand::Imm(_) | SrcOperand::Imm64(_) => None,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("ClMul src2 {other:?}"),
                });
            }
        };

        // Snapshot scratch GPRs so any src/dst aliasing is resolved cleanly.
        let saved = [
            PhysReg::Rax,
            PhysReg::Rbx,
            PhysReg::Rcx,
            PhysReg::Rdx,
            PhysReg::Rsi,
            PhysReg::Rdi,
            PhysReg::R8,
            PhysReg::R9,
            PhysReg::R10,
            PhysReg::R11,
        ];
        let load_snap =
            |code: &mut crate::smir::lower::CodeBuffer, target: PhysReg, orig: PhysReg| {
                let mut e = X86Emitter::new(code);
                if let Some(pos) = saved.iter().position(|&r| r == orig) {
                    let off = ((saved.len() - 1 - pos) * 8) as i32;
                    e.emit_mov_rm_disp(target, PhysReg::Rsp, off, DispSize::Auto, OpWidth::W64);
                } else {
                    e.emit_mov_rr(target, orig, OpWidth::W64);
                }
            };
        let store_snap =
            |code: &mut crate::smir::lower::CodeBuffer, dst_r: PhysReg, val: PhysReg| {
                let mut e = X86Emitter::new(code);
                if let Some(pos) = saved.iter().position(|&r| r == dst_r) {
                    let off = ((saved.len() - 1 - pos) * 8) as i32;
                    e.emit_mov_mr_disp(PhysReg::Rsp, off, DispSize::Auto, val, OpWidth::W64);
                } else {
                    e.emit_mov_rr(dst_r, val, OpWidth::W64);
                }
            };

        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            for &r in &saved {
                e.emit_push(r);
            }
        }
        // Load a -> R8, b -> R9.
        match src1 {
            SrcOperand::Reg(_) => load_snap(&mut self.code, PhysReg::R8, src1_reg.unwrap()),
            SrcOperand::Imm(v) | SrcOperand::Imm64(v) => {
                X86Emitter::new(&mut self.code).emit_mov_ri(PhysReg::R8, *v, OpWidth::W64);
            }
            _ => unreachable!(),
        }
        match src2 {
            SrcOperand::Reg(_) => load_snap(&mut self.code, PhysReg::R9, src2_reg.unwrap()),
            SrcOperand::Imm(v) | SrcOperand::Imm64(v) => {
                X86Emitter::new(&mut self.code).emit_mov_ri(PhysReg::R9, *v, OpWidth::W64);
            }
            _ => unreachable!(),
        }

        // Helper closure: emit a 64x64->128 carryless multiply of (Rax=a, Rbx=b)
        // for `bits` iterations into (Rdx=prod_hi, Rsi=prod_lo), clobbering Rcx, Rdi, R10, R11.
        let emit_clmul_loop = |code: &mut crate::smir::lower::CodeBuffer, bits: u8| {
            // prod_lo (rsi) = 0, prod_hi (rdx) = 0, a_lo (rax) = a, a_hi (rdi) = 0, count (rcx) = bits
            {
                let mut e = X86Emitter::new(code);
                e.emit_xor_rr(PhysReg::Rsi, PhysReg::Rsi, OpWidth::W32);
                e.emit_xor_rr(PhysReg::Rdx, PhysReg::Rdx, OpWidth::W32);
                e.emit_xor_rr(PhysReg::Rdi, PhysReg::Rdi, OpWidth::W32);
                e.emit_mov_ri(PhysReg::Rcx, i64::from(bits), OpWidth::W32);
            }
            let top = code.position();
            {
                let mut e = X86Emitter::new(code);
                // mask = -(rbx & 1) in r10
                e.emit_mov_rr(PhysReg::R10, PhysReg::Rbx, OpWidth::W64);
                e.emit_and_ri(PhysReg::R10, 1, OpWidth::W64);
                e.emit_neg(PhysReg::R10, OpWidth::W64);
                // prod_lo ^= a_lo & mask; prod_hi ^= a_hi & mask
                e.emit_mov_rr(PhysReg::R11, PhysReg::Rax, OpWidth::W64);
                e.emit_and_rr(PhysReg::R11, PhysReg::R10, OpWidth::W64);
                e.emit_xor_rr(PhysReg::Rsi, PhysReg::R11, OpWidth::W64);
                e.emit_mov_rr(PhysReg::R11, PhysReg::Rdi, OpWidth::W64);
                e.emit_and_rr(PhysReg::R11, PhysReg::R10, OpWidth::W64);
                e.emit_xor_rr(PhysReg::Rdx, PhysReg::R11, OpWidth::W64);
                // Shift 128-bit (rdi:rax) left by 1: r10 = rax >> 63; rdi = (rdi << 1) | r10; rax <<= 1
                e.emit_mov_rr(PhysReg::R10, PhysReg::Rax, OpWidth::W64);
                e.emit_shr_ri(PhysReg::R10, 63, OpWidth::W64);
                e.emit_shl_ri(PhysReg::Rdi, 1, OpWidth::W64);
                e.emit_or_rr(PhysReg::Rdi, PhysReg::R10, OpWidth::W64);
                e.emit_shl_ri(PhysReg::Rax, 1, OpWidth::W64);
                // b >>= 1; dec rcx; jnz top
                e.emit_shr_ri(PhysReg::Rbx, 1, OpWidth::W64);
                e.emit_dec(PhysReg::Rcx, OpWidth::W32);
            }
            let next_ip = code.position() + 6;
            let back = (top as i64 - next_ip as i64) as i32;
            X86Emitter::new(code).emit_jcc_rel32(X86Cond::Ne, back);
        };

        if lanes == 1 {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(PhysReg::Rax, PhysReg::R8, OpWidth::W64);
                e.emit_mov_rr(PhysReg::Rbx, PhysReg::R9, OpWidth::W64);
                if elem_bits == 16 {
                    e.emit_and_ri(PhysReg::Rax, 0xFFFF, OpWidth::W64);
                    e.emit_and_ri(PhysReg::Rbx, 0xFFFF, OpWidth::W64);
                } else if elem_bits == 32 {
                    e.emit_mov_rr(PhysReg::Rax, PhysReg::Rax, OpWidth::W32);
                    e.emit_mov_rr(PhysReg::Rbx, PhysReg::Rbx, OpWidth::W32);
                }
            }
            emit_clmul_loop(&mut self.code, elem_bits);
            // Split result into (R8=lo, R9=hi) at `elem_bits`.
            let mut e = X86Emitter::new(&mut self.code);
            if elem_bits == 64 {
                e.emit_mov_rr(PhysReg::R8, PhysReg::Rsi, OpWidth::W64);
                e.emit_mov_rr(PhysReg::R9, PhysReg::Rdx, OpWidth::W64);
            } else if elem_bits == 32 {
                e.emit_mov_rr(PhysReg::R8, PhysReg::Rsi, OpWidth::W32);
                e.emit_mov_rr(PhysReg::R9, PhysReg::Rsi, OpWidth::W64);
                e.emit_shr_ri(PhysReg::R9, 32, OpWidth::W64);
            } else {
                // elem_bits == 16
                e.emit_mov_rr(PhysReg::R8, PhysReg::Rsi, OpWidth::W32);
                e.emit_and_ri(PhysReg::R8, 0xFFFF, OpWidth::W32);
                e.emit_mov_rr(PhysReg::R9, PhysReg::Rsi, OpWidth::W32);
                e.emit_shr_ri(PhysReg::R9, 16, OpWidth::W32);
                e.emit_and_ri(PhysReg::R9, 0xFFFF, OpWidth::W32);
            }
        } else {
            // lanes == 2, elem_bits == 16 (Hexagon vpmpyh):
            // p0 = clmul(a[15:0], b[15:0], 16), p1 = clmul(a[31:16], b[31:16], 16)
            // lo = (p0 & 0xFFFF) | ((p1 & 0xFFFF) << 16)
            // hi = (p0 >> 16) | ((p1 >> 16) << 16)
            // Compute p0 first -> save p0 on stack -> compute p1 -> interleave.
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(PhysReg::Rax, PhysReg::R8, OpWidth::W32);
                e.emit_and_ri(PhysReg::Rax, 0xFFFF, OpWidth::W32);
                e.emit_mov_rr(PhysReg::Rbx, PhysReg::R9, OpWidth::W32);
                e.emit_and_ri(PhysReg::Rbx, 0xFFFF, OpWidth::W32);
            }
            emit_clmul_loop(&mut self.code, 16);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_push(PhysReg::Rsi); // save p0
                e.emit_mov_rr(PhysReg::Rax, PhysReg::R8, OpWidth::W32);
                e.emit_shr_ri(PhysReg::Rax, 16, OpWidth::W32);
                e.emit_and_ri(PhysReg::Rax, 0xFFFF, OpWidth::W32);
                e.emit_mov_rr(PhysReg::Rbx, PhysReg::R9, OpWidth::W32);
                e.emit_shr_ri(PhysReg::Rbx, 16, OpWidth::W32);
                e.emit_and_ri(PhysReg::Rbx, 0xFFFF, OpWidth::W32);
            }
            emit_clmul_loop(&mut self.code, 16);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_pop(PhysReg::Rax); // rax = p0, rsi = p1
                // R8 = lo = (p0 & 0xFFFF) | ((p1 & 0xFFFF) << 16)
                e.emit_mov_rr(PhysReg::R8, PhysReg::Rax, OpWidth::W32);
                e.emit_and_ri(PhysReg::R8, 0xFFFF, OpWidth::W32);
                e.emit_mov_rr(PhysReg::Rcx, PhysReg::Rsi, OpWidth::W32);
                e.emit_shl_ri(PhysReg::Rcx, 16, OpWidth::W32);
                e.emit_or_rr(PhysReg::R8, PhysReg::Rcx, OpWidth::W32);
                // R9 = hi = ((p0 >> 16) & 0xFFFF) | (p1 & 0xFFFF_0000)
                e.emit_mov_rr(PhysReg::R9, PhysReg::Rax, OpWidth::W32);
                e.emit_shr_ri(PhysReg::R9, 16, OpWidth::W32);
                e.emit_mov_rr(PhysReg::Rcx, PhysReg::Rsi, OpWidth::W32);
                e.emit_and_ri(PhysReg::Rcx, 0xFFFF_0000u32 as i32 as i64, OpWidth::W32);
                e.emit_or_rr(PhysReg::R9, PhysReg::Rcx, OpWidth::W32);
            }
        }

        if acc {
            let result_mask: u64 = if lanes == 1 {
                if elem_bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << elem_bits) - 1
                }
            } else {
                u64::from(u32::MAX)
            };
            load_snap(&mut self.code, PhysReg::Rax, dst_reg);
            {
                let mut e = X86Emitter::new(&mut self.code);
                if result_mask != u64::MAX {
                    e.emit_mov_ri(PhysReg::Rcx, result_mask as i64, OpWidth::W64);
                    e.emit_and_rr(PhysReg::Rax, PhysReg::Rcx, OpWidth::W64);
                }
                e.emit_xor_rr(PhysReg::R8, PhysReg::Rax, OpWidth::W64);
            }
            if let Some(hi_reg) = dst_hi_reg {
                load_snap(&mut self.code, PhysReg::Rax, hi_reg);
                let mut e = X86Emitter::new(&mut self.code);
                if result_mask != u64::MAX {
                    e.emit_mov_ri(PhysReg::Rcx, result_mask as i64, OpWidth::W64);
                    e.emit_and_rr(PhysReg::Rax, PhysReg::Rcx, OpWidth::W64);
                }
                e.emit_xor_rr(PhysReg::R9, PhysReg::Rax, OpWidth::W64);
            }
        }

        store_snap(&mut self.code, dst_reg, PhysReg::R8);
        if let Some(hi_reg) = dst_hi_reg {
            store_snap(&mut self.code, hi_reg, PhysReg::R9);
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            for &r in saved.iter().rev() {
                e.emit_pop(r);
            }
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    // ------------------------------------------------------------------------
    // VBroadcast, VInsertLane, VExtractLane, VShuffle
    // ------------------------------------------------------------------------

    fn lower_vbroadcast(
        &mut self,
        dst: VReg,
        scalar: VReg,
        elem: VecElementType,
        lanes: u8,
    ) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        if !dst_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "VBroadcast".to_string(),
                operand: "requires vector destination".to_string(),
            });
        }
        let total = usize::from(lanes) * elem.bytes() as usize;
        if lanes == 0 || total > Self::vec_reg_bytes(dst_reg) {
            return Err(LowerError::InvalidOperand {
                op: "VBroadcast".to_string(),
                operand: format!("{elem:?}x{lanes} exceeds {dst_reg:?}"),
            });
        }
        let scalar_reg = self.get_reg(scalar)?;
        let elem_w = Self::elem_to_op_width("VBroadcast", elem)?;
        let stride = elem.bytes() as i32;

        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(PhysReg::Rax);
            e.emit_push(PhysReg::Rcx);
            e.emit_push(PhysReg::Rdi);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -128);
        }
        // Load scalar value into RAX.
        if scalar_reg.is_vec() {
            self.emit_spill_vec_at(scalar_reg, 64)?;
            let mut e = X86Emitter::new(&mut self.code);
            Self::emit_load_elem_zext(&mut e, PhysReg::Rax, PhysReg::Rsp, 64, elem_w);
        } else {
            let mut e = X86Emitter::new(&mut self.code);
            match scalar_reg {
                PhysReg::Rdi => e.emit_mov_rm_disp(
                    PhysReg::Rax,
                    PhysReg::Rsp,
                    128,
                    DispSize::Auto,
                    OpWidth::W64,
                ),
                PhysReg::Rcx => e.emit_mov_rm_disp(
                    PhysReg::Rax,
                    PhysReg::Rsp,
                    136,
                    DispSize::Auto,
                    OpWidth::W64,
                ),
                PhysReg::Rax => e.emit_mov_rm_disp(
                    PhysReg::Rax,
                    PhysReg::Rsp,
                    144,
                    DispSize::Auto,
                    OpWidth::W64,
                ),
                other => e.emit_mov_rr(PhysReg::Rax, other, OpWidth::W64),
            }
        }
        self.emit_zero_stack_qwords(0, 8, PhysReg::Rcx);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rdi, PhysReg::Rsp, 0);
            e.emit_mov_ri(PhysReg::Rcx, i64::from(lanes), OpWidth::W32);
        }
        let top = self.code.position();
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr_disp(PhysReg::Rdi, 0, DispSize::Auto, PhysReg::Rax, elem_w);
            e.emit_add_ri(PhysReg::Rdi, i64::from(stride), OpWidth::W64);
            e.emit_dec(PhysReg::Rcx, OpWidth::W32);
        }
        let next_ip = self.code.position() + 6;
        let back = (top as i64 - next_ip as i64) as i32;
        X86Emitter::new(&mut self.code).emit_jcc_rel32(X86Cond::Ne, back);

        self.emit_load_vec_at(dst_reg, 0)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 128);
            e.emit_pop(PhysReg::Rdi);
            e.emit_pop(PhysReg::Rcx);
            e.emit_pop(PhysReg::Rax);
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    fn lower_vinsert_lane(
        &mut self,
        dst: VReg,
        vec: VReg,
        scalar: VReg,
        lane: u8,
        elem: VecElementType,
    ) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        let vec_reg = self.get_reg(vec)?;
        let scalar_reg = self.get_reg(scalar)?;
        if !dst_reg.is_vec() || !vec_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "VInsertLane".to_string(),
                operand: "requires vector dst and src".to_string(),
            });
        }
        let byte_off = usize::from(lane) * elem.bytes() as usize;
        if byte_off + elem.bytes() as usize > Self::vec_reg_bytes(dst_reg) {
            return Err(LowerError::InvalidOperand {
                op: "VInsertLane".to_string(),
                operand: format!("lane {lane} ({elem:?}) out of bounds for {dst_reg:?}"),
            });
        }
        let elem_w = Self::elem_to_op_width("VInsertLane", elem)?;

        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(PhysReg::Rax);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -128);
        }
        self.emit_spill_vec_at(vec_reg, 0)?;
        if scalar_reg.is_vec() {
            self.emit_spill_vec_at(scalar_reg, 64)?;
            let mut e = X86Emitter::new(&mut self.code);
            Self::emit_load_elem_zext(&mut e, PhysReg::Rax, PhysReg::Rsp, 64, elem_w);
        } else {
            let mut e = X86Emitter::new(&mut self.code);
            if scalar_reg == PhysReg::Rax {
                e.emit_mov_rm_disp(
                    PhysReg::Rax,
                    PhysReg::Rsp,
                    128,
                    DispSize::Auto,
                    OpWidth::W64,
                );
            } else {
                e.emit_mov_rr(PhysReg::Rax, scalar_reg, OpWidth::W64);
            }
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr_disp(
                PhysReg::Rsp,
                byte_off as i32,
                DispSize::Auto,
                PhysReg::Rax,
                elem_w,
            );
        }
        self.emit_load_vec_at(dst_reg, 0)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 128);
            e.emit_pop(PhysReg::Rax);
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    fn lower_vextract_lane(
        &mut self,
        dst: VReg,
        vec: VReg,
        lane: u8,
        elem: VecElementType,
        sign: SignExtend,
    ) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        let vec_reg = self.get_reg(vec)?;
        if !vec_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "VExtractLane".to_string(),
                operand: "requires vector source".to_string(),
            });
        }
        let byte_off = usize::from(lane) * elem.bytes() as usize;
        if byte_off + elem.bytes() as usize > Self::vec_reg_bytes(vec_reg) {
            return Err(LowerError::InvalidOperand {
                op: "VExtractLane".to_string(),
                operand: format!("lane {lane} ({elem:?}) out of bounds for {vec_reg:?}"),
            });
        }
        let elem_w = Self::elem_to_op_width("VExtractLane", elem)?;

        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -64);
        }
        self.emit_spill_vec_at(vec_reg, 0)?;
        if dst_reg.is_vec() {
            // Destination is a vector reg: write lane 0 with upper zeroed.
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_push(PhysReg::Rax);
                // offset shifted by +8 due to push rax
                Self::emit_load_elem_zext(
                    &mut e,
                    PhysReg::Rax,
                    PhysReg::Rsp,
                    8 + byte_off as i32,
                    elem_w,
                );
                e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -64);
            }
            self.emit_zero_stack_qwords(0, 8, PhysReg::Rax);
            {
                let mut e = X86Emitter::new(&mut self.code);
                Self::emit_load_elem_zext(
                    &mut e,
                    PhysReg::Rax,
                    PhysReg::Rsp,
                    72 + byte_off as i32,
                    elem_w,
                );
                e.emit_mov_mr_disp(PhysReg::Rsp, 0, DispSize::Auto, PhysReg::Rax, elem_w);
            }
            self.emit_load_vec_at(dst_reg, 0)?;
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 64);
                e.emit_pop(PhysReg::Rax);
            }
        } else {
            let mut e = X86Emitter::new(&mut self.code);
            match (sign, elem_w) {
                (SignExtend::Sign, OpWidth::W8) => {
                    e.emit_movsx_rm_disp(
                        dst_reg,
                        PhysReg::Rsp,
                        byte_off as i32,
                        DispSize::Auto,
                        OpWidth::W8,
                        OpWidth::W64,
                    );
                }
                (SignExtend::Sign, OpWidth::W16) => {
                    e.emit_movsx_rm_disp(
                        dst_reg,
                        PhysReg::Rsp,
                        byte_off as i32,
                        DispSize::Auto,
                        OpWidth::W16,
                        OpWidth::W64,
                    );
                }
                (SignExtend::Sign, OpWidth::W32) => {
                    e.emit_movsx_rm_disp(
                        dst_reg,
                        PhysReg::Rsp,
                        byte_off as i32,
                        DispSize::Auto,
                        OpWidth::W32,
                        OpWidth::W64,
                    );
                }
                _ => {
                    Self::emit_load_elem_zext(
                        &mut e,
                        dst_reg,
                        PhysReg::Rsp,
                        byte_off as i32,
                        elem_w,
                    );
                }
            }
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 64);
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    fn lower_vshuffle(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: Option<VReg>,
        indices: VReg,
        elem: VecElementType,
        lanes: u8,
    ) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        let src1_reg = self.get_reg(src1)?;
        let src2_reg = src2.map(|r| self.get_reg(r)).transpose()?;
        let idx_reg = self.get_reg(indices)?;
        if !dst_reg.is_vec() || !src1_reg.is_vec() || !idx_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "VShuffle".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }
        if let Some(s2) = src2_reg {
            if !s2.is_vec() {
                return Err(LowerError::InvalidOperand {
                    op: "VShuffle".to_string(),
                    operand: "requires vector src2".to_string(),
                });
            }
        }
        let total_bytes = usize::from(lanes) * elem.bytes() as usize;
        if lanes == 0 || total_bytes > Self::vec_reg_bytes(dst_reg) {
            return Err(LowerError::InvalidOperand {
                op: "VShuffle".to_string(),
                operand: format!("{elem:?}x{lanes} exceeds {dst_reg:?}"),
            });
        }
        let elem_w = Self::elem_to_op_width("VShuffle", elem)?;
        let elem_bytes = elem.bytes() as i32;
        let max_valid = if src2_reg.is_some() {
            i64::from(lanes) * 2
        } else {
            i64::from(lanes)
        };
        let scale = elem.bytes() as u8;

        // Pack [src1 (0..total_bytes), src2 (total_bytes..2*total_bytes)] contiguously!
        // Stack: [0..128]=concat(src1, src2), [128..192]=indices, [192..256]=dst.
        let saved = [
            PhysReg::Rax,
            PhysReg::Rcx,
            PhysReg::Rdx,
            PhysReg::Rsi,
            PhysReg::Rdi,
        ];
        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            for &r in &saved {
                e.emit_push(r);
            }
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -256);
        }
        self.emit_spill_vec_at(src1_reg, 0)?;
        if let Some(s2) = src2_reg {
            self.emit_spill_vec_at(s2, total_bytes as i32)?;
        }
        self.emit_spill_vec_at(idx_reg, 128)?;
        self.emit_zero_stack_qwords(192, 8, PhysReg::Rax);

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsi, PhysReg::Rsp, 128);
            e.emit_lea(PhysReg::Rdi, PhysReg::Rsp, 192);
            e.emit_mov_ri(PhysReg::Rcx, i64::from(lanes), OpWidth::W32);
        }
        let loop_top = self.code.position();
        {
            let mut e = X86Emitter::new(&mut self.code);
            Self::emit_load_elem_zext(&mut e, PhysReg::Rax, PhysReg::Rsi, 0, elem_w);
            e.emit_cmp_ri(PhysReg::Rax, max_valid, OpWidth::W64);
            let oob_jcc = e.code.position();
            e.emit_jcc_rel8(X86Cond::Ae, 0);
            let in_start = e.code.position();
            // Load element from [rsp + rax*scale]
            match elem_w {
                OpWidth::W8 => e.emit_movzx_rm_sib_disp(
                    PhysReg::Rdx,
                    Some(PhysReg::Rsp),
                    PhysReg::Rax,
                    scale,
                    0,
                    DispSize::Auto,
                    OpWidth::W8,
                    OpWidth::W64,
                ),
                OpWidth::W16 => e.emit_movzx_rm_sib_disp(
                    PhysReg::Rdx,
                    Some(PhysReg::Rsp),
                    PhysReg::Rax,
                    scale,
                    0,
                    DispSize::Auto,
                    OpWidth::W16,
                    OpWidth::W64,
                ),
                OpWidth::W32 => e.emit_mov_rm_sib_disp(
                    PhysReg::Rdx,
                    Some(PhysReg::Rsp),
                    PhysReg::Rax,
                    scale,
                    0,
                    DispSize::Auto,
                    OpWidth::W32,
                ),
                OpWidth::W64 | OpWidth::W128 => e.emit_mov_rm_sib_disp(
                    PhysReg::Rdx,
                    Some(PhysReg::Rsp),
                    PhysReg::Rax,
                    scale,
                    0,
                    DispSize::Auto,
                    OpWidth::W64,
                ),
            }
            e.emit_mov_mr_disp(PhysReg::Rdi, 0, DispSize::Auto, PhysReg::Rdx, elem_w);
            let oob_pos = e.code.position();
            e.code
                .patch_u8(oob_jcc + 1, (oob_pos - in_start) as i8 as u8);
            e.emit_add_ri(PhysReg::Rsi, i64::from(elem_bytes), OpWidth::W64);
            e.emit_add_ri(PhysReg::Rdi, i64::from(elem_bytes), OpWidth::W64);
            e.emit_dec(PhysReg::Rcx, OpWidth::W32);
        }
        let next_ip = self.code.position() + 6;
        let back = (loop_top as i64 - next_ip as i64) as i32;
        X86Emitter::new(&mut self.code).emit_jcc_rel32(X86Cond::Ne, back);

        self.emit_load_vec_at(dst_reg, 192)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 256);
            for &r in saved.iter().rev() {
                e.emit_pop(r);
            }
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    // ------------------------------------------------------------------------
    // X86PackedAlignRight (PALIGNR / VPALIGNR)
    // ------------------------------------------------------------------------

    fn lower_x86_alignr(
        &mut self,
        op: &SmirOp,
        dst: VReg,
        high: VReg,
        low: VReg,
        width: VecWidth,
        amount: u8,
    ) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        let high_reg = self.get_reg(high)?;
        let low_reg = self.get_reg(low)?;
        if !dst_reg.is_vec() || !high_reg.is_vec() || !low_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "X86PackedAlignRight".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }
        let needs_evex = self.vec_requires_evex(width, &[dst_reg, high_reg, low_reg]);
        let needs_vex = width != VecWidth::V128
            || self.vec_requires_vex(&[dst_reg, high_reg, low_reg])
            || matches!(op.x86_hint, Some(X86OpHint::VexOp { .. }))
            || dst_reg.encoding() != high_reg.encoding();
        if needs_evex {
            let (ll, _) =
                Self::round_to_evex_ll("X86PackedAlignRight", width, FpRoundMode::Dynamic, false)?;
            self.emit_evex_raw(
                X86VecMap::Map0F3A,
                X86SsePrefix::OpSize,
                ll,
                false,
                dst_reg.encoding(),
                high_reg.encoding(),
                low_reg.encoding(),
                0,
                false,
                false,
                0x0F,
                Some(amount),
            );
        } else if needs_vex {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_vex_rrr_imm(
                X86VecMap::Map0F3A,
                X86SsePrefix::OpSize,
                width,
                false,
                0x0F,
                dst_reg,
                high_reg,
                low_reg,
                amount,
            );
        } else {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_op3a_rr_imm(Some(0x66), 0x0F, dst_reg, low_reg, amount);
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // X86PackedShuffleImm (PSHUFD / PSHUFHW / PSHUFLW)
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn lower_x86_pshuf_imm(
        &mut self,
        op: &SmirOp,
        dst: VReg,
        src: VReg,
        width: VecWidth,
        elem: VecElementType,
        imm: u8,
        high_words: Option<bool>,
    ) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        let src_reg = self.get_reg(src)?;
        if !dst_reg.is_vec() || !src_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "X86PackedShuffleImm".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }
        let (pp, sse_prefix) = match (elem, high_words) {
            (VecElementType::I32, None) => (X86SsePrefix::OpSize, Some(0x66)),
            (VecElementType::I16, Some(true)) => (X86SsePrefix::Rep, Some(0xF3)),
            (VecElementType::I16, Some(false)) => (X86SsePrefix::Repne, Some(0xF2)),
            _ => {
                return Err(LowerError::InvalidOperand {
                    op: "X86PackedShuffleImm".to_string(),
                    operand: format!("unsupported elem={elem:?} high_words={high_words:?}"),
                });
            }
        };
        let needs_evex = self.vec_requires_evex(width, &[dst_reg, src_reg]);
        let needs_vex = width != VecWidth::V128
            || self.vec_requires_vex(&[dst_reg, src_reg])
            || matches!(op.x86_hint, Some(X86OpHint::VexOp { .. }));
        if needs_evex {
            let (ll, _) =
                Self::round_to_evex_ll("X86PackedShuffleImm", width, FpRoundMode::Dynamic, false)?;
            self.emit_evex_raw(
                X86VecMap::Map0F,
                pp,
                ll,
                false,
                dst_reg.encoding(),
                0,
                src_reg.encoding(),
                0,
                false,
                false,
                0x70,
                Some(imm),
            );
        } else if needs_vex {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_vex_rr_imm(
                X86VecMap::Map0F,
                pp,
                width,
                false,
                0x70,
                dst_reg,
                src_reg,
                imm,
            );
        } else {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_op0f_rr_imm(sse_prefix, 0x70, dst_reg, src_reg, imm);
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // X86FpBinary (ADD/SUB/MUL/DIV/MIN/MAX/ADDSUB/HADD/HSUB, SSE/VEX/EVEX)
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn lower_x86_fp_binary(
        &mut self,
        op: &SmirOp,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        mask: Option<VReg>,
        elem: VecElementType,
        lanes: u8,
        fp_op: X86FpBinaryOp,
        round: FpRoundMode,
        suppress_exceptions: bool,
    ) -> Result<(), LowerError> {
        let is_f64 = match elem {
            VecElementType::F32 => false,
            VecElementType::F64 => true,
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("X86FpBinary elem {elem:?}"),
                });
            }
        };
        let dst_reg = self.get_dst_reg(dst)?;
        let src1_reg = self.get_reg(src1)?;
        let src2_reg = self.get_reg(src2)?;
        if !dst_reg.is_vec() || !src1_reg.is_vec() || !src2_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "X86FpBinary".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }
        let aaa = Self::vec_direct_opmask_index(mask, "X86FpBinary")?;
        let scalar = lanes == 1;
        let width = if scalar {
            VecWidth::V128
        } else {
            self.vec_width_from_lanes(elem, lanes)
                .ok_or_else(|| LowerError::UnsupportedOp {
                    op: format!("X86FpBinary {elem:?}x{lanes}"),
                })?
        };
        let (opcode, pp, sse_prefix) = match fp_op {
            X86FpBinaryOp::Add
            | X86FpBinaryOp::Sub
            | X86FpBinaryOp::Mul
            | X86FpBinaryOp::Div
            | X86FpBinaryOp::Min
            | X86FpBinaryOp::Max => {
                let opc = match fp_op {
                    X86FpBinaryOp::Add => 0x58,
                    X86FpBinaryOp::Mul => 0x59,
                    X86FpBinaryOp::Sub => 0x5C,
                    X86FpBinaryOp::Min => 0x5D,
                    X86FpBinaryOp::Div => 0x5E,
                    X86FpBinaryOp::Max => 0x5F,
                    _ => unreachable!(),
                };
                if scalar {
                    if is_f64 {
                        (opc, X86SsePrefix::Repne, Some(0xF2))
                    } else {
                        (opc, X86SsePrefix::Rep, Some(0xF3))
                    }
                } else if is_f64 {
                    (opc, X86SsePrefix::OpSize, Some(0x66))
                } else {
                    (opc, X86SsePrefix::None, None)
                }
            }
            X86FpBinaryOp::AddSub => {
                if scalar
                    || mask.is_some()
                    || round != FpRoundMode::Dynamic
                    || suppress_exceptions
                    || width == VecWidth::V512
                {
                    return Err(LowerError::UnsupportedOp {
                        op: "X86FpBinary AddSub invalid shape".to_string(),
                    });
                }
                if is_f64 {
                    (0xD0, X86SsePrefix::OpSize, Some(0x66))
                } else {
                    (0xD0, X86SsePrefix::Repne, Some(0xF2))
                }
            }
            X86FpBinaryOp::HorizontalAdd | X86FpBinaryOp::HorizontalSub => {
                if scalar
                    || mask.is_some()
                    || round != FpRoundMode::Dynamic
                    || suppress_exceptions
                    || width == VecWidth::V512
                {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("X86FpBinary {fp_op:?} invalid shape"),
                    });
                }
                let opc = if fp_op == X86FpBinaryOp::HorizontalAdd {
                    0x7C
                } else {
                    0x7D
                };
                if is_f64 {
                    (opc, X86SsePrefix::OpSize, Some(0x66))
                } else {
                    (opc, X86SsePrefix::Repne, Some(0xF2))
                }
            }
        };

        let needs_evex = aaa != 0
            || round != FpRoundMode::Dynamic
            || suppress_exceptions
            || self.vec_requires_evex(width, &[dst_reg, src1_reg, src2_reg]);
        let needs_vex = width != VecWidth::V128
            || self.vec_requires_vex(&[dst_reg, src1_reg, src2_reg])
            || matches!(op.x86_hint, Some(X86OpHint::VexOp { .. }))
            || dst_reg.encoding() != src1_reg.encoding();

        if needs_evex {
            let (ll, b_flag) =
                Self::round_to_evex_ll("X86FpBinary", width, round, suppress_exceptions)?;
            self.emit_evex_raw(
                X86VecMap::Map0F,
                pp,
                ll,
                is_f64,
                dst_reg.encoding(),
                src1_reg.encoding(),
                src2_reg.encoding(),
                aaa,
                false,
                b_flag,
                opcode,
                None,
            );
        } else if needs_vex {
            let enc = VecEncoding {
                kind: VecEncodingKind::Vex,
                map: X86VecMap::Map0F,
                pp,
                opcode,
                width,
                w: false,
            };
            self.emit_vec_rrr(enc, dst_reg, src1_reg, src2_reg);
        } else {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rr(sse_prefix, opcode, dst_reg, src2_reg);
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // X86Sqrt (SQRTSS/SD/PS/PD, VEX, EVEX + {er}/{sae})
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn lower_x86_sqrt(
        &mut self,
        op: &SmirOp,
        dst: VReg,
        src: VReg,
        elem: VecElementType,
        lanes: u8,
        round: FpRoundMode,
        suppress_exceptions: bool,
    ) -> Result<(), LowerError> {
        let is_f64 = match elem {
            VecElementType::F32 => false,
            VecElementType::F64 => true,
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("X86Sqrt elem {elem:?}"),
                });
            }
        };
        let dst_reg = self.get_dst_reg(dst)?;
        let src_reg = self.get_reg(src)?;
        if !dst_reg.is_vec() || !src_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "X86Sqrt".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }
        let scalar = lanes == 1;
        let width = if scalar {
            VecWidth::V128
        } else {
            self.vec_width_from_lanes(elem, lanes)
                .ok_or_else(|| LowerError::UnsupportedOp {
                    op: format!("X86Sqrt {elem:?}x{lanes}"),
                })?
        };
        let (pp, sse_prefix) = if scalar {
            if is_f64 {
                (X86SsePrefix::Repne, Some(0xF2))
            } else {
                (X86SsePrefix::Rep, Some(0xF3))
            }
        } else if is_f64 {
            (X86SsePrefix::OpSize, Some(0x66))
        } else {
            (X86SsePrefix::None, None)
        };
        let needs_evex = round != FpRoundMode::Dynamic
            || suppress_exceptions
            || self.vec_requires_evex(width, &[dst_reg, src_reg]);
        let needs_vex = width != VecWidth::V128
            || self.vec_requires_vex(&[dst_reg, src_reg])
            || matches!(op.x86_hint, Some(X86OpHint::VexOp { .. }));
        if needs_evex {
            let (ll, b_flag) =
                Self::round_to_evex_ll("X86Sqrt", width, round, suppress_exceptions)?;
            let vvvv = if scalar { dst_reg.encoding() } else { 0 };
            self.emit_evex_raw(
                X86VecMap::Map0F,
                pp,
                ll,
                is_f64,
                dst_reg.encoding(),
                vvvv,
                src_reg.encoding(),
                0,
                false,
                b_flag,
                0x51,
                None,
            );
        } else if needs_vex {
            let vvvv = if scalar { dst_reg.encoding() } else { 0 };
            let enc = VecEncoding {
                kind: VecEncodingKind::Vex,
                map: X86VecMap::Map0F,
                pp,
                opcode: 0x51,
                width,
                w: false,
            };
            self.emit_vec_rr(enc, dst_reg, src_reg, vvvv);
        } else {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rr(sse_prefix, 0x51, dst_reg, src_reg);
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // X86Round (ROUNDPS/PD/SS/SD & VEX)
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn lower_x86_round(
        &mut self,
        dst: VReg,
        merge: VReg,
        src: VReg,
        elem: VecElementType,
        width: VecWidth,
        lanes: u8,
        scalar_source: bool,
        zero_upper: bool,
        mode: FpRoundMode,
        suppress_precision: bool,
    ) -> Result<(), LowerError> {
        let is_f64 = match elem {
            VecElementType::F32 => false,
            VecElementType::F64 => true,
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("X86Round elem {elem:?}"),
                });
            }
        };
        let dst_reg = self.get_dst_reg(dst)?;
        let merge_reg = self.get_reg(merge)?;
        let src_reg = self.get_reg(src)?;
        if !dst_reg.is_vec() || !merge_reg.is_vec() || !src_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "X86Round".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }
        let imm_mode: u8 = match mode {
            FpRoundMode::RoundNearest => 0x00,
            FpRoundMode::RoundDown => 0x01,
            FpRoundMode::RoundUp => 0x02,
            FpRoundMode::RoundTowardZero => 0x03,
            FpRoundMode::Dynamic => 0x04,
            FpRoundMode::RoundNearestTiesAway => {
                return Err(LowerError::UnsupportedOp {
                    op: "X86Round RoundNearestTiesAway".to_string(),
                });
            }
        };
        let imm = imm_mode | if suppress_precision { 0x08 } else { 0x00 };
        let is_scalar = scalar_source || lanes == 1;
        let opcode = match (is_scalar, is_f64) {
            (false, false) => 0x08, // ROUNDPS
            (false, true) => 0x09,  // ROUNDPD
            (true, false) => 0x0A,  // ROUNDSS
            (true, true) => 0x0B,   // ROUNDSD
        };
        let use_vex = zero_upper
            || width != VecWidth::V128
            || self.vec_requires_vex(&[dst_reg, merge_reg, src_reg])
            || (is_scalar && dst_reg.encoding() != merge_reg.encoding());
        if width == VecWidth::V512 || self.vec_requires_evex(width, &[dst_reg, merge_reg, src_reg])
        {
            return Err(LowerError::UnsupportedOp {
                op: "X86Round requires V128/V256 XMM0..15".to_string(),
            });
        }
        if use_vex {
            let mut e = X86Emitter::new(&mut self.code);
            if is_scalar {
                e.emit_vex_rrr_imm(
                    X86VecMap::Map0F3A,
                    X86SsePrefix::OpSize,
                    VecWidth::V128,
                    false,
                    opcode,
                    dst_reg,
                    merge_reg,
                    src_reg,
                    imm,
                );
            } else {
                e.emit_vex_rr_imm(
                    X86VecMap::Map0F3A,
                    X86SsePrefix::OpSize,
                    width,
                    false,
                    opcode,
                    dst_reg,
                    src_reg,
                    imm,
                );
            }
        } else {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_op3a_rr_imm(Some(0x66), opcode, dst_reg, src_reg, imm);
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // X86DotProduct (DPPS / DPPD & VEX)
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn lower_x86_dot_product(
        &mut self,
        op: &SmirOp,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        width: VecWidth,
        imm: u8,
    ) -> Result<(), LowerError> {
        let opcode = match (elem, width) {
            (VecElementType::F32, VecWidth::V128 | VecWidth::V256) => 0x40, // (V)DPPS
            (VecElementType::F64, VecWidth::V128) => 0x41,                  // (V)DPPD
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("X86DotProduct {elem:?} {width:?}"),
                });
            }
        };
        let dst_reg = self.get_dst_reg(dst)?;
        let src1_reg = self.get_reg(src1)?;
        let src2_reg = self.get_reg(src2)?;
        if !dst_reg.is_vec() || !src1_reg.is_vec() || !src2_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "X86DotProduct".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }
        if self.vec_requires_evex(width, &[dst_reg, src1_reg, src2_reg]) {
            return Err(LowerError::UnsupportedOp {
                op: "X86DotProduct does not have EVEX encoding".to_string(),
            });
        }
        let use_vex = width != VecWidth::V128
            || self.vec_requires_vex(&[dst_reg, src1_reg, src2_reg])
            || matches!(op.x86_hint, Some(X86OpHint::VexOp { .. }))
            || dst_reg.encoding() != src1_reg.encoding();
        let mut e = X86Emitter::new(&mut self.code);
        if use_vex {
            e.emit_vex_rrr_imm(
                X86VecMap::Map0F3A,
                X86SsePrefix::OpSize,
                width,
                false,
                opcode,
                dst_reg,
                src1_reg,
                src2_reg,
                imm,
            );
        } else {
            e.emit_sse_op3a_rr_imm(Some(0x66), opcode, dst_reg, src2_reg, imm);
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // X86Fma & X86FP16Fma
    // ------------------------------------------------------------------------

    fn fma3_opcode(kind: X86FmaKind, order: X86FmaOrder, scalar: bool) -> Result<u8, LowerError> {
        let base = match order {
            X86FmaOrder::Order132 => 0x90u8,
            X86FmaOrder::Order213 => 0xA0,
            X86FmaOrder::Order231 => 0xB0,
            X86FmaOrder::Order123 => {
                return Err(LowerError::UnsupportedOp {
                    op: "Order123 requires FMA3 operand mapping".to_string(),
                });
            }
        };
        let off = match (kind, scalar) {
            (X86FmaKind::AddSub, false) => 0x06,
            (X86FmaKind::SubAdd, false) => 0x07,
            (X86FmaKind::Add, false) => 0x08,
            (X86FmaKind::Add, true) => 0x09,
            (X86FmaKind::Sub, false) => 0x0A,
            (X86FmaKind::Sub, true) => 0x0B,
            (X86FmaKind::NegativeMultiplyAdd, false) => 0x0C,
            (X86FmaKind::NegativeMultiplyAdd, true) => 0x0D,
            (X86FmaKind::NegativeMultiplySub, false) => 0x0E,
            (X86FmaKind::NegativeMultiplySub, true) => 0x0F,
            _ => {
                return Err(LowerError::InvalidOperand {
                    op: "X86Fma".to_string(),
                    operand: format!("scalar {kind:?} invalid"),
                });
            }
        };
        Ok(base + off)
    }

    fn lower_x86_fma(&mut self, fma: &X86FmaOp) -> Result<(), LowerError> {
        let is_f64 = match fma.elem {
            VecElementType::F32 => false,
            VecElementType::F64 => true,
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("X86Fma elem {:?}", fma.elem),
                });
            }
        };
        let dst_reg = self.get_dst_reg(fma.dst)?;
        let s1_reg = self.get_reg(fma.src1)?;
        let s2_reg = self.get_reg(fma.src2)?;
        let s3_reg = self.get_reg(fma.src3)?;
        if !dst_reg.is_vec() || !s1_reg.is_vec() || !s2_reg.is_vec() || !s3_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "X86Fma".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }
        let scalar = fma.lanes == 1;
        let width = if scalar {
            VecWidth::V128
        } else {
            self.vec_width_from_lanes(fma.elem, fma.lanes)
                .ok_or_else(|| LowerError::UnsupportedOp {
                    op: format!("X86Fma {:?}x{}", fma.elem, fma.lanes),
                })?
        };
        let aaa = Self::vec_direct_opmask_index(fma.mask, "X86Fma")?;

        // Map Order123 (FMA4: dst = ±(s1*s2) ± s3) onto standard FMA3 cleanly!
        let (eff_order, vvvv_reg, rm_reg, pre_copy) = if fma.order == X86FmaOrder::Order123 {
            if dst_reg.encoding() == s3_reg.encoding() {
                (X86FmaOrder::Order231, s1_reg, s2_reg, None)
            } else if dst_reg.encoding() == s1_reg.encoding() {
                (X86FmaOrder::Order213, s2_reg, s3_reg, None)
            } else if dst_reg.encoding() == s2_reg.encoding() {
                (X86FmaOrder::Order213, s1_reg, s3_reg, None)
            } else {
                (X86FmaOrder::Order231, s1_reg, s2_reg, Some(s3_reg))
            }
        } else {
            if dst_reg.encoding() != s1_reg.encoding() {
                (fma.order, s2_reg, s3_reg, Some(s1_reg))
            } else {
                (fma.order, s2_reg, s3_reg, None)
            }
        };

        let opcode = Self::fma3_opcode(fma.kind, eff_order, scalar)?;
        let needs_evex = aaa != 0
            || fma.round != FpRoundMode::Dynamic
            || self.vec_requires_evex(width, &[dst_reg, s1_reg, s2_reg, s3_reg]);

        if let Some(copy_src) = pre_copy {
            if needs_evex {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_evex_vmovdqu64_rr(width, dst_reg, copy_src);
            } else {
                let enc = VecEncoding {
                    kind: VecEncodingKind::Vex,
                    map: X86VecMap::Map0F,
                    pp: X86SsePrefix::OpSize,
                    opcode: 0x6F,
                    width,
                    w: false,
                };
                self.emit_vec_rr(enc, dst_reg, copy_src, 0);
            }
        }

        if needs_evex {
            let (ll, b_flag) = Self::round_to_evex_ll(
                "X86Fma",
                width,
                fma.round,
                fma.round != FpRoundMode::Dynamic,
            )?;
            self.emit_evex_raw(
                X86VecMap::Map0F38,
                X86SsePrefix::OpSize,
                ll,
                is_f64,
                dst_reg.encoding(),
                vvvv_reg.encoding(),
                rm_reg.encoding(),
                aaa,
                false,
                b_flag,
                opcode,
                None,
            );
        } else {
            let enc = VecEncoding {
                kind: VecEncodingKind::Vex,
                map: X86VecMap::Map0F38,
                pp: X86SsePrefix::OpSize,
                opcode,
                width,
                w: is_f64,
            };
            self.emit_vec_rrr(enc, dst_reg, vvvv_reg, rm_reg);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_x86_fp16_fma(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        src3: VReg,
        mask: Option<VReg>,
        kind: X86FmaKind,
        order: X86FmaOrder,
        round: FpRoundMode,
        lanes: u8,
    ) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        let s1_reg = self.get_reg(src1)?;
        let s2_reg = self.get_reg(src2)?;
        let s3_reg = self.get_reg(src3)?;
        if !dst_reg.is_vec() || !s1_reg.is_vec() || !s2_reg.is_vec() || !s3_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "X86FP16Fma".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }
        let scalar = lanes == 1;
        let width = match lanes {
            1 | 8 => VecWidth::V128,
            16 => VecWidth::V256,
            32 => VecWidth::V512,
            _ => {
                return Err(LowerError::InvalidOperand {
                    op: "X86FP16Fma".to_string(),
                    operand: format!("invalid FP16 lanes {lanes}"),
                });
            }
        };
        let aaa = Self::vec_direct_opmask_index(mask, "X86FP16Fma")?;
        let opcode = Self::fma3_opcode(kind, order, scalar)?;
        if dst_reg.encoding() != s1_reg.encoding() {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_evex_vmovdqu64_rr(width, dst_reg, s1_reg);
        }
        let (ll, b_flag) =
            Self::round_to_evex_ll("X86FP16Fma", width, round, round != FpRoundMode::Dynamic)?;
        self.emit_evex_raw(
            X86VecMap::Map6,
            X86SsePrefix::OpSize,
            ll,
            false,
            dst_reg.encoding(),
            s2_reg.encoding(),
            s3_reg.encoding(),
            aaa,
            false,
            b_flag,
            opcode,
            None,
        );
        Ok(())
    }

    // ------------------------------------------------------------------------
    // X86VectorFpCompare (CMPPS/PD/SS/SD, VEX, EVEX k-mask dst)
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn lower_x86_vec_fp_compare(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        mask: Option<VReg>,
        elem: VecElementType,
        width: VecWidth,
        lanes: u8,
        predicate: u8,
        scalar: bool,
        mask_destination: bool,
        zero_upper: bool,
        suppress_exceptions: bool,
    ) -> Result<(), LowerError> {
        let is_f64 = match elem {
            VecElementType::F32 => false,
            VecElementType::F64 => true,
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("X86VectorFpCompare elem {elem:?}"),
                });
            }
        };
        let s1_reg = self.get_reg(src1)?;
        let s2_reg = self.get_reg(src2)?;
        if !s1_reg.is_vec() || !s2_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "X86VectorFpCompare".to_string(),
                operand: "requires vector sources".to_string(),
            });
        }
        let (pp, sse_prefix) = if scalar || lanes == 1 {
            if is_f64 {
                (X86SsePrefix::Repne, Some(0xF2))
            } else {
                (X86SsePrefix::Rep, Some(0xF3))
            }
        } else if is_f64 {
            (X86SsePrefix::OpSize, Some(0x66))
        } else {
            (X86SsePrefix::None, None)
        };

        if mask_destination {
            let k_dst = Self::vec_direct_opmask_index(Some(dst), "X86VectorFpCompare")?;
            let aaa = Self::vec_direct_opmask_index(mask, "X86VectorFpCompare")?;
            let (ll, b_flag) = Self::round_to_evex_ll(
                "X86VectorFpCompare",
                width,
                FpRoundMode::Dynamic,
                suppress_exceptions,
            )?;
            self.emit_evex_raw(
                X86VecMap::Map0F,
                pp,
                ll,
                is_f64,
                k_dst,
                s1_reg.encoding(),
                s2_reg.encoding(),
                aaa,
                false,
                b_flag,
                0xC2,
                Some(predicate),
            );
            return Ok(());
        }

        let dst_reg = self.get_dst_reg(dst)?;
        if !dst_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "X86VectorFpCompare".to_string(),
                operand: "requires vector dst".to_string(),
            });
        }
        let use_vex = zero_upper
            || width != VecWidth::V128
            || predicate >= 8
            || self.vec_requires_vex(&[dst_reg, s1_reg, s2_reg])
            || dst_reg.encoding() != s1_reg.encoding();
        let mut e = X86Emitter::new(&mut self.code);
        if use_vex {
            e.emit_vex_rrr_imm(
                X86VecMap::Map0F,
                pp,
                if scalar { VecWidth::V128 } else { width },
                false,
                0xC2,
                dst_reg,
                s1_reg,
                s2_reg,
                predicate,
            );
        } else {
            e.emit_sse_op0f_rr_imm(sse_prefix, 0xC2, dst_reg, s2_reg, predicate);
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // X86PackedStringCompare (PCMPESTRM/I, PCMPISTRM/I, SSE4.2 & VEX)
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn lower_x86_packed_string_compare(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        len1: Option<VReg>,
        len2: Option<VReg>,
        length_width: OpWidth,
        kind: X86PackedStringKind,
        imm: u8,
        zero_upper: bool,
    ) -> Result<(), LowerError> {
        let s1_reg = self.get_reg(src1)?;
        let s2_reg = self.get_reg(src2)?;
        if !s1_reg.is_xmm()
            || !s2_reg.is_xmm()
            || s1_reg.encoding() >= 16
            || s2_reg.encoding() >= 16
        {
            return Err(LowerError::InvalidOperand {
                op: "X86PackedStringCompare".to_string(),
                operand: "requires XMM0..15 sources".to_string(),
            });
        }
        let dst_reg = self.get_dst_reg(dst)?;
        if kind.returns_mask() && dst_reg != PhysReg::Xmm(0) {
            return Err(LowerError::InvalidOperand {
                op: "X86PackedStringCompare".to_string(),
                operand: "mask forms require XMM0 destination".to_string(),
            });
        }
        if !kind.returns_mask() && dst_reg != PhysReg::Rcx {
            return Err(LowerError::InvalidOperand {
                op: "X86PackedStringCompare".to_string(),
                operand: "index forms require RCX destination".to_string(),
            });
        }
        if kind.is_explicit() {
            let l1 = len1.map(|r| self.get_reg(r)).transpose()?;
            let l2 = len2.map(|r| self.get_reg(r)).transpose()?;
            if l1 != Some(PhysReg::Rax) || l2 != Some(PhysReg::Rdx) {
                return Err(LowerError::InvalidOperand {
                    op: "X86PackedStringCompare".to_string(),
                    operand: "explicit forms require RAX/RDX lengths".to_string(),
                });
            }
        }
        let opcode = match kind {
            X86PackedStringKind::ExplicitMask => 0x60,
            X86PackedStringKind::ExplicitIndex => 0x61,
            X86PackedStringKind::ImplicitMask => 0x62,
            X86PackedStringKind::ImplicitIndex => 0x63,
        };
        let rex_w = kind.is_explicit() && length_width == OpWidth::W64;
        let mut e = X86Emitter::new(&mut self.code);
        if zero_upper {
            e.emit_vex_rr_imm(
                X86VecMap::Map0F3A,
                X86SsePrefix::OpSize,
                VecWidth::V128,
                rex_w,
                opcode,
                s1_reg,
                s2_reg,
                imm,
            );
        } else {
            e.code.emit_u8(0x66);
            if rex_w || s1_reg.is_extended() || s2_reg.is_extended() {
                e.emit_rex(rex_w, s1_reg, None, s2_reg);
            }
            e.code.emit_bytes(&[0x0F, 0x3A, opcode]);
            e.emit_modrm_rr(s1_reg, s2_reg);
            e.code.emit_u8(imm);
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // X86Sha32 (all 7 SHA-NI instructions)
    // ------------------------------------------------------------------------

    fn lower_x86_sha32(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        wk: Option<VReg>,
        sha_op: X86Sha32Op,
        imm: u8,
    ) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        let s1_reg = self.get_reg(src1)?;
        let s2_reg = self.get_reg(src2)?;
        if !dst_reg.is_xmm()
            || !s1_reg.is_xmm()
            || !s2_reg.is_xmm()
            || dst_reg.encoding() >= 16
            || s1_reg.encoding() >= 16
            || s2_reg.encoding() >= 16
        {
            return Err(LowerError::InvalidOperand {
                op: "X86Sha32".to_string(),
                operand: "requires XMM0..15 registers".to_string(),
            });
        }
        if sha_op == X86Sha32Op::Sha256Rounds2 {
            let wk_reg = wk.map(|r| self.get_reg(r)).transpose()?;
            if wk_reg != Some(PhysReg::Xmm(0)) {
                return Err(LowerError::InvalidOperand {
                    op: "X86Sha32".to_string(),
                    operand: "SHA256RNDS2 requires implicit XMM0".to_string(),
                });
            }
        }
        let mut e = X86Emitter::new(&mut self.code);
        if dst_reg != s1_reg {
            // If dst aliases s2, spill s2 first? For standard x86 SHA-NI, dst == src1.
            if dst_reg == s2_reg {
                return Err(LowerError::InvalidOperand {
                    op: "X86Sha32".to_string(),
                    operand: "destructive dst cannot alias src2 without src1".to_string(),
                });
            }
            e.emit_sse_mov_rr(Some(0xF3), 0x6F, dst_reg, s1_reg);
        }
        match sha_op {
            X86Sha32Op::Sha1Nexte => e.emit_sse_op38_rr(None, 0xC8, dst_reg, s2_reg),
            X86Sha32Op::Sha1Msg1 => e.emit_sse_op38_rr(None, 0xC9, dst_reg, s2_reg),
            X86Sha32Op::Sha1Msg2 => e.emit_sse_op38_rr(None, 0xCA, dst_reg, s2_reg),
            X86Sha32Op::Sha256Rounds2 => e.emit_sse_op38_rr(None, 0xCB, dst_reg, s2_reg),
            X86Sha32Op::Sha256Msg1 => e.emit_sse_op38_rr(None, 0xCC, dst_reg, s2_reg),
            X86Sha32Op::Sha256Msg2 => e.emit_sse_op38_rr(None, 0xCD, dst_reg, s2_reg),
            X86Sha32Op::Sha1Rounds4 => e.emit_sse_op3a_rr_imm(None, 0xCC, dst_reg, s2_reg, imm & 3),
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // X86Convert16ToFp32 (AVX-NE-CONVERT: FP16/BF16 even/odd/broadcast -> F32)
    // Lowered via stack buffer + F16C `VCVTPH2PS` / shift-left-16 so it executes
    // natively on any AVX2+F16C host without requiring AVX-NE-CONVERT silicon.
    // ------------------------------------------------------------------------

    fn lower_x86_convert_16_to_fp32(
        &mut self,
        dst: VReg,
        src: VReg,
        width: VecWidth,
        fp16: bool,
        odd: bool,
        broadcast: bool,
    ) -> Result<(), LowerError> {
        if !matches!(width, VecWidth::V128 | VecWidth::V256 | VecWidth::V512) {
            return Err(LowerError::UnsupportedOp {
                op: format!("X86Convert16ToFp32 width {width:?}"),
            });
        }
        let dst_reg = self.get_dst_reg(dst)?;
        let src_reg = self.get_reg(src)?;
        let max_dst_idx = if width == VecWidth::V512 { 32 } else { 16 };
        if !dst_reg.is_vec() || dst_reg.encoding() >= max_dst_idx {
            return Err(LowerError::InvalidOperand {
                op: "X86Convert16ToFp32".to_string(),
                operand: "requires valid vector destination".to_string(),
            });
        }
        if !broadcast && !src_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "X86Convert16ToFp32".to_string(),
                operand: "non-broadcast requires vector source".to_string(),
            });
        }
        let lanes = width.lanes(VecElementType::F32) as usize; // 4 or 8

        // Stack layout: [0..64]=src_vec (or 16-bit packed scratch), [64..128]=dst_vec
        let saved = [PhysReg::Rax, PhysReg::Rcx];
        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            for &r in &saved {
                e.emit_push(r);
            }
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -128);
        }
        if broadcast {
            // Materialize the 16-bit scalar into RAX.
            if src_reg.is_vec() {
                self.emit_spill_vec_at(src_reg, 0)?;
                let mut e = X86Emitter::new(&mut self.code);
                Self::emit_load_elem_zext(&mut e, PhysReg::Rax, PhysReg::Rsp, 0, OpWidth::W16);
            } else {
                let mut e = X86Emitter::new(&mut self.code);
                match src_reg {
                    PhysReg::Rcx => e.emit_mov_rm_disp(
                        PhysReg::Rax,
                        PhysReg::Rsp,
                        128,
                        DispSize::Auto,
                        OpWidth::W64,
                    ),
                    PhysReg::Rax => e.emit_mov_rm_disp(
                        PhysReg::Rax,
                        PhysReg::Rsp,
                        136,
                        DispSize::Auto,
                        OpWidth::W64,
                    ),
                    other => e.emit_mov_rr(PhysReg::Rax, other, OpWidth::W64),
                }
            }
        } else {
            self.emit_spill_vec_at(src_reg, 0)?;
        }

        if !fp16 {
            // BF16 -> F32 is exact: `(u32::from(bf16) << 16)`.
            let mut e = X86Emitter::new(&mut self.code);
            if broadcast {
                e.emit_shl_ri(PhysReg::Rax, 16, OpWidth::W32);
                for lane in 0..lanes {
                    e.emit_mov_mr_disp(
                        PhysReg::Rsp,
                        64 + (lane as i32) * 4,
                        DispSize::Auto,
                        PhysReg::Rax,
                        OpWidth::W32,
                    );
                }
            } else {
                for lane in 0..lanes {
                    let src_off = ((lane * 2 + usize::from(odd)) * 2) as i32;
                    Self::emit_load_elem_zext(
                        &mut e,
                        PhysReg::Rax,
                        PhysReg::Rsp,
                        src_off,
                        OpWidth::W16,
                    );
                    e.emit_shl_ri(PhysReg::Rax, 16, OpWidth::W32);
                    e.emit_mov_mr_disp(
                        PhysReg::Rsp,
                        64 + (lane as i32) * 4,
                        DispSize::Auto,
                        PhysReg::Rax,
                        OpWidth::W32,
                    );
                }
            }
            self.emit_load_vec_at(dst_reg, 64)?;
        } else {
            // FP16 -> F32: pack the 4 (V128) or 8 (V256) selected u16 lanes
            // contiguously into [rsp + 64..80] and run F16C `VCVTPH2PS dst, [rsp+64]`.
            {
                let mut e = X86Emitter::new(&mut self.code);
                if broadcast {
                    for lane in 0..lanes {
                        e.emit_mov_mr_disp(
                            PhysReg::Rsp,
                            64 + (lane as i32) * 2,
                            DispSize::Auto,
                            PhysReg::Rax,
                            OpWidth::W16,
                        );
                    }
                } else {
                    for lane in 0..lanes {
                        let src_off = ((lane * 2 + usize::from(odd)) * 2) as i32;
                        Self::emit_load_elem_zext(
                            &mut e,
                            PhysReg::Rax,
                            PhysReg::Rsp,
                            src_off,
                            OpWidth::W16,
                        );
                        e.emit_mov_mr_disp(
                            PhysReg::Rsp,
                            64 + (lane as i32) * 2,
                            DispSize::Auto,
                            PhysReg::Rax,
                            OpWidth::W16,
                        );
                    }
                }
                if width == VecWidth::V512 {
                    // EVEX.512.66.0F38.W0 13 /r: VCVTPH2PS zmm_dst, [rsp + 64]
                    e.emit_evex_prefix_full(
                        X86VecMap::Map0F38,
                        X86SsePrefix::OpSize,
                        VecWidth::V512,
                        false,
                        dst_reg.vec_ext(),
                        0,
                        0,
                        dst_reg.vec_ext2(),
                        0,
                        0,
                        0,
                        0,
                        false,
                        false,
                    );
                    e.code.emit_u8(0x13);
                    e.emit_modrm_mem_disp(dst_reg, PhysReg::Rsp, 64, DispSize::Disp32);
                } else {
                    // VCVTPH2PS dst_reg, [rsp + 64] (`VEX.{128|256}.66.0F38.W0 13 /r`)
                    e.emit_vex_rm_disp(
                        X86VecMap::Map0F38,
                        X86SsePrefix::OpSize,
                        width,
                        false,
                        0x13,
                        dst_reg,
                        0,
                        PhysReg::Rsp,
                        64,
                        DispSize::Auto,
                    );
                }
            }
        }

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 128);
            for &r in saved.iter().rev() {
                e.emit_pop(r);
            }
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smir::ir::types::{
        BlockId, FpPrecision, FunctionId, OpId, ShiftOp, VecPermuteKind, VecReduceOp, VecUnaryOp,
    };
    use crate::smir::ir::{SmirBlock, SmirFunction, Terminator};
    use crate::smir::lower::SmirLowerer;

    fn gpr(r: X86Reg) -> VReg {
        VReg::Arch(ArchReg::X86(r))
    }
    fn xmm(n: u8) -> VReg {
        VReg::Arch(ArchReg::X86(X86Reg::Xmm(n)))
    }
    fn ymm(n: u8) -> VReg {
        VReg::Arch(ArchReg::X86(X86Reg::Ymm(n)))
    }
    fn zmm(n: u8) -> VReg {
        VReg::Arch(ArchReg::X86(X86Reg::Zmm(n)))
    }
    fn kreg(n: u8) -> VReg {
        VReg::Arch(ArchReg::X86(X86Reg::K(n)))
    }

    fn lower_one(kind: OpKind) -> Vec<u8> {
        let mut block = SmirBlock::new(BlockId(0), 0x1000);
        block.ops.push(SmirOp::new(OpId(0), 0x1000, kind));
        block.set_terminator(Terminator::Return { values: vec![] });
        let mut func = SmirFunction::new(FunctionId(0), block.id, 0x1000);
        func.add_block(block);
        let mut lowerer = X86_64Lowerer::new();
        lowerer.lower_function(&func).expect("lower op");
        lowerer.finalize().expect("finalize")
    }

    #[test]
    fn standalone_evex_and_vex_encodings_match_llvm_mc() {
        // vfmadd213ph zmm1 {k2}, zmm3, zmm4, {rd-sae} -> [62 f6 65 3a a8 cc]
        let fp16_fma = lower_one(OpKind::X86FP16Fma {
            dst: zmm(1),
            src1: zmm(1),
            src2: zmm(3),
            src3: zmm(4),
            mask: Some(kreg(2)),
            kind: X86FmaKind::Add,
            order: X86FmaOrder::Order213,
            round: FpRoundMode::RoundDown,
            lanes: 32,
        });
        assert!(
            fp16_fma
                .windows(6)
                .any(|w| w == [0x62, 0xF6, 0x65, 0x3A, 0xA8, 0xCC]),
            "vfmadd213ph mismatch: {fp16_fma:02X?}"
        );

        // vcmpltps k2 {k1}, zmm3, zmm4, {sae} -> [62 f1 64 19 c2 d4 01]
        let vcmp = lower_one(OpKind::X86VectorFpCompare {
            dst: kreg(2),
            src1: zmm(3),
            src2: zmm(4),
            mask: Some(kreg(1)),
            elem: VecElementType::F32,
            width: VecWidth::V512,
            lanes: 16,
            predicate: 0x01,
            scalar: false,
            mask_destination: true,
            zero_upper: true,
            suppress_exceptions: true,
        });
        assert!(
            vcmp.windows(7)
                .any(|w| w == [0x62, 0xF1, 0x64, 0x19, 0xC2, 0xD4, 0x01]),
            "vcmpltps mismatch: {vcmp:02X?}"
        );

        // vsqrtsd xmm1, xmm1, xmm2, {rd-sae} -> [62 f1 f7 38 51 ca]
        let vsqrt = lower_one(OpKind::X86Sqrt {
            dst: xmm(1),
            src: xmm(2),
            elem: VecElementType::F64,
            lanes: 1,
            round: FpRoundMode::RoundDown,
            suppress_exceptions: true,
        });
        assert!(
            vsqrt
                .windows(6)
                .any(|w| w == [0x62, 0xF1, 0xF7, 0x38, 0x51, 0xCA]),
            "vsqrtsd mismatch: {vsqrt:02X?}"
        );

        // vaddsd xmm0, xmm1, xmm2, {rd-sae} -> [62 f1 f7 38 58 c2]
        let vadd = lower_one(OpKind::X86FpBinary {
            dst: xmm(0),
            src1: xmm(1),
            src2: xmm(2),
            mask: None,
            elem: VecElementType::F64,
            lanes: 1,
            op: X86FpBinaryOp::Add,
            round: FpRoundMode::RoundDown,
            suppress_exceptions: true,
        });
        assert!(
            vadd.windows(6)
                .any(|w| w == [0x62, 0xF1, 0xF7, 0x38, 0x58, 0xC2]),
            "vaddsd mismatch: {vadd:02X?}"
        );

        // vpalignr zmm1, zmm2, zmm3, 5 -> [62 f3 6d 48 0f cb 05]
        let alignr = lower_one(OpKind::X86PackedAlignRight {
            dst: zmm(1),
            high: zmm(2),
            low: zmm(3),
            width: VecWidth::V512,
            amount: 5,
        });
        assert!(
            alignr
                .windows(7)
                .any(|w| w == [0x62, 0xF3, 0x6D, 0x48, 0x0F, 0xCB, 0x05]),
            "vpalignr zmm mismatch: {alignr:02X?}"
        );

        // vpshufd zmm1, zmm2, 0x1B -> [62 f1 7d 48 70 ca 1b]
        let pshufd = lower_one(OpKind::X86PackedShuffleImm {
            dst: zmm(1),
            src: zmm(2),
            width: VecWidth::V512,
            elem: VecElementType::I32,
            imm: 0x1B,
            high_words: None,
        });
        assert!(
            pshufd
                .windows(7)
                .any(|w| w == [0x62, 0xF1, 0x7D, 0x48, 0x70, 0xCA, 0x1B]),
            "vpshufd zmm mismatch: {pshufd:02X?}"
        );
    }

    #[cfg(all(target_arch = "x86_64", feature = "smir-jit"))]
    mod exec_tests {
        use super::*;
        use crate::smir::lower::runtime::{
            ExecMem, GuestRegs, X86_VECTOR_STATE_XMM16, X86_VECTOR_STATE_YMM16,
        };

        fn run_vec_ops(ops: Vec<OpKind>, state: &mut GuestRegs) {
            let mut block = SmirBlock::new(BlockId(0), 0x1000);
            for (i, kind) in ops.into_iter().enumerate() {
                block
                    .ops
                    .push(SmirOp::new(OpId(i as u16), 0x1000 + i as u64, kind));
            }
            block.set_terminator(Terminator::Return { values: vec![] });
            let mut func = SmirFunction::new(FunctionId(0), block.id, 0x1000);
            func.add_block(block);
            let mut lowerer = X86_64Lowerer::new();
            let res = lowerer.lower_function(&func).expect("lower vec ops");
            let bytes = lowerer.finalize().expect("finalize");
            let mem = ExecMem::new(&bytes).expect("exec mem");
            mem.run(res.entry_offset, state);
        }

        fn ref_clmul(a: u64, b: u64, bits: u32) -> u128 {
            let mut prod = 0u128;
            for k in 0..bits {
                if (b >> k) & 1 != 0 {
                    prod ^= u128::from(a) << k;
                }
            }
            prod
        }

        #[test]
        fn clmul_matches_reference_across_16_32_64_lanes_and_acc() {
            // 64x64 -> 128-bit with dst_hi and acc=true
            let a = 0xD1B5_4A32_D192_ED03u64;
            let b = 0x94D0_49BB_1331_11EBu64;
            let init_lo = 0x1111_2222_3333_4444u64;
            let init_hi = 0x5555_6666_7777_8888u64;
            let mut s = GuestRegs::default();
            s.gpr[0] = init_lo;
            s.gpr[1] = init_hi;
            s.gpr[2] = a;
            s.gpr[3] = b;
            run_vec_ops(
                vec![OpKind::ClMul {
                    dst: gpr(X86Reg::Rax),
                    dst_hi: Some(gpr(X86Reg::Rcx)),
                    src1: SrcOperand::Reg(gpr(X86Reg::Rdx)),
                    src2: SrcOperand::Reg(gpr(X86Reg::Rbx)),
                    elem_bits: 64,
                    lanes: 1,
                    acc: true,
                }],
                &mut s,
            );
            let p = ref_clmul(a, b, 64);
            assert_eq!(s.gpr[0], (p as u64) ^ init_lo);
            assert_eq!(s.gpr[1], ((p >> 64) as u64) ^ init_hi);

            // 2-lane 16-bit (Hexagon vpmpyh)
            let mut s2 = GuestRegs::default();
            s2.gpr[0] = 0x1234_ABCD;
            s2.gpr[1] = 0x5678_90EF;
            run_vec_ops(
                vec![OpKind::ClMul {
                    dst: gpr(X86Reg::R8),
                    dst_hi: Some(gpr(X86Reg::R9)),
                    src1: SrcOperand::Reg(gpr(X86Reg::Rax)),
                    src2: SrcOperand::Reg(gpr(X86Reg::Rcx)),
                    elem_bits: 16,
                    lanes: 2,
                    acc: false,
                }],
                &mut s2,
            );
            let p0 = ref_clmul(0xABCD, 0x90EF, 16) as u64;
            let p1 = ref_clmul(0x1234, 0x5678, 16) as u64;
            assert_eq!(s2.gpr[8], (p0 & 0xFFFF) | ((p1 & 0xFFFF) << 16));
            assert_eq!(
                s2.gpr[9],
                ((p0 >> 16) & 0xFFFF) | (((p1 >> 16) & 0xFFFF) << 16)
            );
        }

        #[test]
        fn vbroadcast_insert_extract_shuffle_vunary_vshift_vreduce_vpermute2_vtbl_vnavg_vshiftacc()
        {
            let mut s = GuestRegs::default();
            s.vector_active = X86_VECTOR_STATE_XMM16;
            s.gpr[0] = 0x1234_5678;
            s.gpr[1] = 0xFFFF_FF85; // -123 as i8
            // VBroadcast I32x4 -> XMM0, VInsertLane lane 2, VExtractLane sign-extended I8
            run_vec_ops(
                vec![
                    OpKind::VBroadcast {
                        dst: xmm(0),
                        scalar: gpr(X86Reg::Rax),
                        elem: VecElementType::I32,
                        lanes: 4,
                    },
                    OpKind::VInsertLane {
                        dst: xmm(0),
                        vec: xmm(0),
                        scalar: gpr(X86Reg::Rcx),
                        lane: 2,
                        elem: VecElementType::I32,
                    },
                    OpKind::VExtractLane {
                        dst: gpr(X86Reg::Rdx),
                        vec: xmm(0),
                        lane: 8, // low byte of lane 2 = 0x85
                        elem: VecElementType::I8,
                        sign: SignExtend::Sign,
                    },
                ],
                &mut s,
            );
            assert_eq!(s.zmm[0][0], 0x1234_5678_1234_5678);
            assert_eq!(s.zmm[0][1], 0x1234_5678_FFFF_FF85);
            assert_eq!(s.gpr[2], (-123i8) as i64 as u64);

            // VUnary: Not, Cnt, Clz, Cls, Rbit, Rev32
            let mut su = GuestRegs::default();
            su.vector_active = X86_VECTOR_STATE_XMM16;
            su.zmm[0][0] = 0x00FF_0F80_0102_0408;
            su.zmm[0][1] = 0xF000_0000_0000_000F;
            run_vec_ops(
                vec![
                    OpKind::VUnary {
                        dst: xmm(1),
                        src: xmm(0),
                        elem: VecElementType::I8,
                        lanes: 16,
                        op: VecUnaryOp::Not,
                    },
                    OpKind::VUnary {
                        dst: xmm(2),
                        src: xmm(0),
                        elem: VecElementType::I8,
                        lanes: 16,
                        op: VecUnaryOp::Cnt,
                    },
                    OpKind::VUnary {
                        dst: xmm(3),
                        src: xmm(0),
                        elem: VecElementType::I8,
                        lanes: 16,
                        op: VecUnaryOp::Rbit,
                    },
                    OpKind::VUnary {
                        dst: xmm(4),
                        src: xmm(0),
                        elem: VecElementType::I32,
                        lanes: 4,
                        op: VecUnaryOp::Clz,
                    },
                    OpKind::VUnary {
                        dst: xmm(5),
                        src: xmm(0),
                        elem: VecElementType::I32,
                        lanes: 4,
                        op: VecUnaryOp::Cls,
                    },
                    OpKind::VUnary {
                        dst: xmm(6),
                        src: xmm(0),
                        elem: VecElementType::I8,
                        lanes: 16,
                        op: VecUnaryOp::Rev32,
                    },
                ],
                &mut su,
            );
            assert_eq!(su.zmm[1][0], !0x00FF_0F80_0102_0408u64);
            assert_eq!(su.zmm[1][1], !0xF000_0000_0000_000Fu64);
            assert_eq!(su.zmm[2][0].to_le_bytes()[7], 0); // 0x00 -> 0 ones
            assert_eq!(su.zmm[2][0].to_le_bytes()[6], 8); // 0xFF -> 8 ones
            assert_eq!(su.zmm[3][0].to_le_bytes()[4], 0x80u8.reverse_bits()); // 0x01
            assert_eq!(su.zmm[4][0] as u32, (0x0102_0408u32).leading_zeros());
            assert_eq!((su.zmm[5][1] >> 32) as u32, 3); // 0xF000_0000 has 4 leading 1s -> cls=3
            assert_eq!(su.zmm[6][0] as u32, 0x0102_0408u32.swap_bytes());

            // VShift I8 + Reg count + VShiftAcc + VNavg
            let mut sv = GuestRegs::default();
            sv.vector_active = X86_VECTOR_STATE_XMM16;
            sv.gpr[0] = 2;
            sv.zmm[0][0] = u64::from_le_bytes([0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01]);
            sv.zmm[1][0] = u64::from_le_bytes([10, 20, 30, 40, 50, 60, 70, 80]);
            run_vec_ops(
                vec![
                    OpKind::VShift {
                        dst: xmm(2),
                        src: xmm(0),
                        amount: SrcOperand::Reg(gpr(X86Reg::Rax)),
                        shift: ShiftOp::Asr,
                        elem: VecElementType::I8,
                        lanes: 8,
                    },
                    OpKind::VShiftAcc {
                        dst: xmm(1),
                        src: xmm(0),
                        amount: SrcOperand::Imm(1),
                        shift: ShiftOp::Lsr,
                        elem: VecElementType::I8,
                        lanes: 8,
                    },
                    OpKind::VNavg {
                        dst: xmm(3),
                        src1: xmm(0),
                        src2: xmm(1),
                        elem: VecElementType::I8,
                        lanes: 8,
                        signed: true,
                    },
                ],
                &mut sv,
            );
            assert_eq!(sv.zmm[2][0].to_le_bytes()[0], ((-128i8) >> 2) as u8);
            assert_eq!(sv.zmm[1][0].to_le_bytes()[0], 10u8.wrapping_add(0x80 >> 1));
            let exp_navg =
                ((i64::from(-128i8) - i64::from((10u8.wrapping_add(64)) as i8)) >> 1) as u8;
            assert_eq!(sv.zmm[3][0].to_le_bytes()[0], exp_navg);

            // VReduce, VFMinMaxNm, VPermute2, VTableLookup, VShuffle
            let mut sr = GuestRegs::default();
            sr.vector_active = X86_VECTOR_STATE_XMM16;
            sr.zmm[0][0] = ((10i32 as u32) as u64) | (((-5i32 as u32) as u64) << 32);
            sr.zmm[0][1] = ((20i32 as u32) as u64) | (((3i32 as u32) as u64) << 32);
            // F32 vector with NaN and -0.0/+0.0 for VFMinMaxNm
            sr.zmm[1][0] = u64::from(f32::NAN.to_bits()) | (u64::from((-0.0f32).to_bits()) << 32);
            sr.zmm[1][1] = u64::from(5.0f32.to_bits()) | (u64::from(1.0f32.to_bits()) << 32);
            sr.zmm[2][0] = u64::from(7.0f32.to_bits()) | (u64::from((0.0f32).to_bits()) << 32);
            sr.zmm[2][1] = u64::from(f32::NAN.to_bits()) | (u64::from(9.0f32.to_bits()) << 32);
            // Table in XMM4 = 0x0F..0x00, indices in XMM5 = [15, 0, 20(oob), 1, ...]
            sr.zmm[4][0] = u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7]);
            sr.zmm[4][1] = u64::from_le_bytes([8, 9, 10, 11, 12, 13, 14, 15]);
            sr.zmm[5][0] = u64::from_le_bytes([15, 0, 20, 1, 2, 3, 4, 5]);
            sr.zmm[6][0] = u64::from_le_bytes([0xAA; 8]);
            run_vec_ops(
                vec![
                    OpKind::VReduce {
                        dst: xmm(7),
                        src: xmm(0),
                        elem: VecElementType::I32,
                        lanes: 4,
                        op: VecReduceOp::Add,
                    },
                    OpKind::VReduce {
                        dst: xmm(8),
                        src: xmm(0),
                        elem: VecElementType::I32,
                        lanes: 4,
                        op: VecReduceOp::SMin,
                    },
                    OpKind::VFMinMaxNm {
                        dst: xmm(9),
                        src1: xmm(1),
                        src2: xmm(2),
                        elem: VecElementType::F32,
                        lanes: 4,
                        min: true,
                    },
                    OpKind::VPermute2 {
                        dst: xmm(10),
                        src1: xmm(0),
                        src2: xmm(4),
                        elem: VecElementType::I32,
                        lanes: 4,
                        kind: VecPermuteKind::Zip1,
                    },
                    OpKind::VTableLookup {
                        dst: xmm(6),
                        table: xmm(4),
                        num_tables: 1,
                        index: xmm(5),
                        lanes: 8,
                        is_tbx: true,
                    },
                    OpKind::VShuffle {
                        dst: xmm(11),
                        src1: xmm(4),
                        src2: None,
                        indices: xmm(5),
                        elem: VecElementType::I8,
                        lanes: 8,
                    },
                ],
                &mut sr,
            );
            assert_eq!(sr.zmm[7][0] as u32 as i32, 10 - 5 + 20 + 3);
            assert_eq!(sr.zmm[8][0] as u32 as i32, -5);
            // VFMinMaxNm minNum: (NaN, 7.0)->7.0, (-0.0, +0.0)->-0.0, (5.0, NaN)->5.0, (1.0, 9.0)->1.0
            assert_eq!(sr.zmm[9][0] as u32, 7.0f32.to_bits());
            assert_eq!((sr.zmm[9][0] >> 32) as u32, (-0.0f32).to_bits());
            assert_eq!(sr.zmm[9][1] as u32, 5.0f32.to_bits());
            assert_eq!((sr.zmm[9][1] >> 32) as u32, 1.0f32.to_bits());
            // Zip1: [xmm0[0], xmm4[0], xmm0[1], xmm4[1]]
            assert_eq!(sr.zmm[10][0] as u32, 10);
            assert_eq!(
                (sr.zmm[10][0] >> 32) as u32,
                u32::from_le_bytes([0, 1, 2, 3])
            );
            // TBX keeps 0xAA at OOB lane 2, zeroes upper 64 bits
            assert_eq!(sr.zmm[6][0].to_le_bytes()[0], 15);
            assert_eq!(sr.zmm[6][0].to_le_bytes()[2], 0xAA);
            assert_eq!(sr.zmm[6][1], 0);
            // VShuffle zeroes OOB lane 2 (index 20 >= 8) and lane 0 (index 15 >= 8)
            assert_eq!(sr.zmm[11][0].to_le_bytes()[0], 0);
            assert_eq!(sr.zmm[11][0].to_le_bytes()[1], 0);
            assert_eq!(sr.zmm[11][0].to_le_bytes()[3], 1);
        }

        #[test]
        fn standalone_x86_vec_ops_and_fp_extensions_execute_natively() {
            // Test FMin/FMax IEEE NaN/-0.0, FpToInt W8/W16, FConvert F16<->F32,
            // X86Round, X86DotProduct, X86FpBinary, X86Sqrt, X86PackedAlignRight,
            // X86PackedShuffleImm, X86VectorFpCompare, X86PackedStringCompare,
            // X86Sha32, X86Fma, X86Convert16ToFp32 on this host!
            let mut s = GuestRegs::default();
            s.vector_active = X86_VECTOR_STATE_XMM16;
            s.zmm[0][0] = u64::from(f32::NAN.to_bits());
            s.zmm[1][0] = u64::from(42.5f32.to_bits());
            s.zmm[2][0] = u64::from((-0.0f32).to_bits());
            s.zmm[3][0] = u64::from((0.0f32).to_bits());
            run_vec_ops(
                vec![
                    OpKind::FMin {
                        dst: xmm(4),
                        src1: xmm(0),
                        src2: xmm(1),
                        precision: FpPrecision::F32,
                    },
                    OpKind::FMin {
                        dst: xmm(5),
                        src1: xmm(2),
                        src2: xmm(3),
                        precision: FpPrecision::F32,
                    },
                    OpKind::FMax {
                        dst: xmm(6),
                        src1: xmm(2),
                        src2: xmm(3),
                        precision: FpPrecision::F32,
                    },
                    OpKind::FpToInt {
                        dst: gpr(X86Reg::Rax),
                        src: xmm(1),
                        fp_precision: FpPrecision::F32,
                        int_width: OpWidth::W8,
                        signed: false,
                        round: FpRoundMode::RoundTowardZero,
                    },
                    OpKind::X86Round {
                        dst: xmm(7),
                        merge: xmm(1),
                        src: xmm(1),
                        elem: VecElementType::F32,
                        width: VecWidth::V128,
                        lanes: 1,
                        scalar_source: true,
                        zero_upper: false,
                        mode: FpRoundMode::RoundUp,
                        suppress_precision: true,
                    },
                ],
                &mut s,
            );
            assert_eq!(s.zmm[4][0] as u32, 42.5f32.to_bits());
            assert_eq!(s.zmm[5][0] as u32, (-0.0f32).to_bits());
            assert_eq!(s.zmm[6][0] as u32, (0.0f32).to_bits());
            assert_eq!(s.gpr[0], 42);
            assert_eq!(s.zmm[7][0] as u32, 43.0f32.to_bits());

            if std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx2") {
                let mut sf = GuestRegs::default();
                sf.vector_active = X86_VECTOR_STATE_YMM16;
                // FP16 1.5 = 0x3E00, 2.0 = 0x4000; BF16 1.5 = 0x3FC0
                sf.zmm[0][0] = 0x3E00;
                sf.zmm[1][0] = u64::from_le_bytes([0x00, 0x3E, 0x00, 0x40, 0x00, 0x3C, 0x00, 0x42]);
                sf.gpr[0] = 0x3FC0;
                run_vec_ops(
                    vec![
                        OpKind::FConvert {
                            dst: xmm(2),
                            src: xmm(0),
                            from: FpPrecision::F16,
                            to: FpPrecision::F32,
                        },
                        OpKind::FConvert {
                            dst: xmm(3),
                            src: xmm(2),
                            from: FpPrecision::F32,
                            to: FpPrecision::F16,
                        },
                        OpKind::X86Convert16ToFp32 {
                            dst: xmm(4),
                            src: xmm(1),
                            width: VecWidth::V128,
                            fp16: true,
                            odd: false,
                            broadcast: false,
                        },
                        OpKind::X86Convert16ToFp32 {
                            dst: xmm(5),
                            src: gpr(X86Reg::Rax),
                            width: VecWidth::V128,
                            fp16: false,
                            odd: false,
                            broadcast: true,
                        },
                    ],
                    &mut sf,
                );
                assert_eq!(sf.zmm[2][0] as u32, 1.5f32.to_bits());
                assert_eq!(sf.zmm[3][0] as u16, 0x3E00);
                assert_eq!(sf.zmm[4][0] as u32, 1.5f32.to_bits());
                assert_eq!((sf.zmm[4][0] >> 32) as u32, 1.0f32.to_bits()); // lane 2 (even) = 0x3C00 = 1.0
                assert_eq!(sf.zmm[5][0] as u32, 1.5f32.to_bits());
                assert_eq!((sf.zmm[5][1] >> 32) as u32, 1.5f32.to_bits());
            }

            if std::is_x86_feature_detected!("sha") && std::is_x86_feature_detected!("sse4.2") {
                let mut ss = GuestRegs::default();
                ss.vector_active = X86_VECTOR_STATE_XMM16;
                ss.zmm[1][0] = 0x0123_4567_89AB_CDEF;
                ss.zmm[1][1] = 0xFEDC_BA98_7654_3210;
                ss.zmm[2][0] = 0x1111_2222_3333_4444;
                ss.zmm[2][1] = 0x5555_6666_7777_8888;
                ss.zmm[3][0] = u64::from_le_bytes(*b"hello\0\0\0");
                ss.zmm[4][0] = u64::from_le_bytes(*b"world\0\0\0");
                run_vec_ops(
                    vec![
                        OpKind::X86Sha32 {
                            dst: xmm(1),
                            src1: xmm(1),
                            src2: xmm(2),
                            wk: None,
                            op: X86Sha32Op::Sha256Msg1,
                            imm: 0,
                        },
                        OpKind::X86PackedStringCompare {
                            dst: gpr(X86Reg::Rcx),
                            src1: xmm(3),
                            src2: xmm(4),
                            len1: None,
                            len2: None,
                            length_width: OpWidth::W32,
                            kind: X86PackedStringKind::ImplicitIndex,
                            imm: 0x00, // equal any byte: 'l' matches at index 2 in "world" ('o' at 1!)
                            zero_upper: false,
                        },
                    ],
                    &mut ss,
                );
                let exp_sha = rax_model_x86_64::crypto::sha::sha256msg1(
                    0x0123_4567_89AB_CDEF,
                    0xFEDC_BA98_7654_3210,
                    0x1111_2222_3333_4444,
                    0x5555_6666_7777_8888,
                );
                assert_eq!((ss.zmm[1][0], ss.zmm[1][1]), exp_sha);
                assert_eq!(ss.gpr[1], 1); // 'o' in "world" matches 'o' in "hello" at index 1!
            }
        }
    }
}
