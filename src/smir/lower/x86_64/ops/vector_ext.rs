//! Extended generic SIMD lowering (`VUnary` extensions, `VShift` I8/reg-count,
//! `VReduce`, `VFMinMaxNm`, `VPermute2`, `VTableLookup`, `VNavg`, `VShiftAcc`)
//! for the standalone `X86_64Lowerer` (Track D).

use crate::smir::ir::ops::{OpKind, SmirOp, X86SsePrefix, X86VecMap};
use crate::smir::ir::types::{
    ArchReg, DispSize, OpWidth, ShiftOp, SrcOperand, VReg, VecElementType, VecPermuteKind,
    VecReduceOp, VecUnaryOp, VecWidth, X86Reg,
};
use crate::smir::lower::LowerError;
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::{
    VecEncoding, VecEncodingKind, X86_64Lowerer, X86Cond, X86Emitter,
};

impl X86_64Lowerer {
    /// Store any architectural vector register (`Xmm`/`Ymm`/`Zmm` `0..=31`) into
    /// `[rsp + disp]` (up to 64 bytes) without modifying RFLAGS.
    pub(crate) fn emit_spill_vec_at(&mut self, reg: PhysReg, disp: i32) -> Result<(), LowerError> {
        let mut e = X86Emitter::new(&mut self.code);
        match reg {
            PhysReg::Xmm(n) if n < 16 => {
                e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, reg, PhysReg::Rsp, disp, DispSize::Auto);
            }
            PhysReg::Xmm(n) if n < 32 => {
                e.emit_evex_vmovdqu64_mr_disp32(VecWidth::V128, PhysReg::Rsp, disp, reg);
            }
            PhysReg::Ymm(n) if n < 16 => {
                e.emit_vex_rm_disp(
                    X86VecMap::Map0F,
                    X86SsePrefix::Rep,
                    VecWidth::V256,
                    false,
                    0x7F,
                    reg,
                    0,
                    PhysReg::Rsp,
                    disp,
                    DispSize::Auto,
                );
            }
            PhysReg::Ymm(n) if n < 32 => {
                e.emit_evex_vmovdqu64_mr_disp32(VecWidth::V256, PhysReg::Rsp, disp, reg);
            }
            PhysReg::Zmm(n) if n < 32 => {
                e.emit_evex_vmovdqu64_mr_disp32(VecWidth::V512, PhysReg::Rsp, disp, reg);
            }
            other => {
                return Err(LowerError::InvalidOperand {
                    op: "vector spill".to_string(),
                    operand: format!("expected XMM/YMM/ZMM, got {other:?}"),
                });
            }
        }
        Ok(())
    }

    /// Load any architectural vector register (`Xmm`/`Ymm`/`Zmm` `0..=31`) from
    /// `[rsp + disp]` without modifying RFLAGS.
    pub(crate) fn emit_load_vec_at(&mut self, reg: PhysReg, disp: i32) -> Result<(), LowerError> {
        let mut e = X86Emitter::new(&mut self.code);
        match reg {
            PhysReg::Xmm(n) if n < 16 => {
                e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, reg, PhysReg::Rsp, disp, DispSize::Auto);
            }
            PhysReg::Xmm(n) if n < 32 => {
                e.emit_evex_vmovdqu64_rm_disp32(VecWidth::V128, reg, PhysReg::Rsp, disp);
            }
            PhysReg::Ymm(n) if n < 16 => {
                e.emit_vex_rm_disp(
                    X86VecMap::Map0F,
                    X86SsePrefix::Rep,
                    VecWidth::V256,
                    false,
                    0x6F,
                    reg,
                    0,
                    PhysReg::Rsp,
                    disp,
                    DispSize::Auto,
                );
            }
            PhysReg::Ymm(n) if n < 32 => {
                e.emit_evex_vmovdqu64_rm_disp32(VecWidth::V256, reg, PhysReg::Rsp, disp);
            }
            PhysReg::Zmm(n) if n < 32 => {
                e.emit_evex_vmovdqu64_rm_disp32(VecWidth::V512, reg, PhysReg::Rsp, disp);
            }
            other => {
                return Err(LowerError::InvalidOperand {
                    op: "vector reload".to_string(),
                    operand: format!("expected XMM/YMM/ZMM, got {other:?}"),
                });
            }
        }
        Ok(())
    }

    pub(crate) fn vec_reg_bytes(reg: PhysReg) -> usize {
        match reg {
            PhysReg::Xmm(_) => 16,
            PhysReg::Ymm(_) => 32,
            PhysReg::Zmm(_) => 64,
            _ => 8,
        }
    }

    pub(crate) fn elem_to_op_width(
        op_name: &str,
        elem: VecElementType,
    ) -> Result<OpWidth, LowerError> {
        match elem {
            VecElementType::I8 => Ok(OpWidth::W8),
            VecElementType::I16 | VecElementType::F16 => Ok(OpWidth::W16),
            VecElementType::I32 | VecElementType::F32 => Ok(OpWidth::W32),
            VecElementType::I64 | VecElementType::F64 => Ok(OpWidth::W64),
        }
    }

    /// Zero `qwords * 8` bytes starting at `[rsp + base_off]` using `zero_reg`.
    pub(crate) fn emit_zero_stack_qwords(
        &mut self,
        base_off: i32,
        qwords: usize,
        zero_reg: PhysReg,
    ) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_xor_rr(zero_reg, zero_reg, OpWidth::W32);
        for i in 0..qwords {
            e.emit_mov_mr_disp(
                PhysReg::Rsp,
                base_off + (i * 8) as i32,
                DispSize::Auto,
                zero_reg,
                OpWidth::W64,
            );
        }
    }

    /// Load a single element at `[base + disp]` into `dst` (zero-extended to 64 bits).
    pub(crate) fn emit_load_elem_zext(
        e: &mut X86Emitter<'_>,
        dst: PhysReg,
        base: PhysReg,
        disp: i32,
        w: OpWidth,
    ) {
        match w {
            OpWidth::W8 => {
                e.emit_movzx_rm_disp(dst, base, disp, DispSize::Auto, OpWidth::W8, OpWidth::W64)
            }
            OpWidth::W16 => {
                e.emit_movzx_rm_disp(dst, base, disp, DispSize::Auto, OpWidth::W16, OpWidth::W64)
            }
            OpWidth::W32 => e.emit_mov_rm_disp(dst, base, disp, DispSize::Auto, OpWidth::W32),
            OpWidth::W64 | OpWidth::W128 => {
                e.emit_mov_rm_disp(dst, base, disp, DispSize::Auto, OpWidth::W64)
            }
        }
    }

    /// Load a single element at `[base + disp]` into `dst` (sign-extended to 64 bits).
    fn emit_load_elem_sext(
        e: &mut X86Emitter<'_>,
        dst: PhysReg,
        base: PhysReg,
        disp: i32,
        w: OpWidth,
    ) {
        match w {
            OpWidth::W8 => {
                e.emit_movsx_rm_disp(dst, base, disp, DispSize::Auto, OpWidth::W8, OpWidth::W64)
            }
            OpWidth::W16 => {
                e.emit_movsx_rm_disp(dst, base, disp, DispSize::Auto, OpWidth::W16, OpWidth::W64)
            }
            OpWidth::W32 => {
                e.emit_movsx_rm_disp(dst, base, disp, DispSize::Auto, OpWidth::W32, OpWidth::W64)
            }
            OpWidth::W64 | OpWidth::W128 => {
                e.emit_mov_rm_disp(dst, base, disp, DispSize::Auto, OpWidth::W64)
            }
        }
    }

    /// Validate lane count fits inside the physical vector register.
    fn check_vec_lanes(
        op_name: &str,
        elem: VecElementType,
        lanes: u8,
        reg: PhysReg,
    ) -> Result<usize, LowerError> {
        let total = usize::from(lanes) * elem.bytes() as usize;
        if lanes == 0 || total > Self::vec_reg_bytes(reg) {
            return Err(LowerError::InvalidOperand {
                op: op_name.to_string(),
                operand: format!("{elem:?}x{lanes} ({total}B) exceeds {reg:?}"),
            });
        }
        Ok(total)
    }

    // ------------------------------------------------------------------------
    // Extended VUnary (`Not`, `Cnt`, `Clz`, `Cls`, `Rbit`, `Rev16/32/64`)
    // ------------------------------------------------------------------------

    pub(crate) fn lower_op_vunary_ext(
        &mut self,
        dst_reg: PhysReg,
        src_reg: PhysReg,
        elem: VecElementType,
        lanes: u8,
        unary: VecUnaryOp,
    ) -> Result<(), LowerError> {
        // `Not`, `Cnt`, and `Rbit` operate per-byte in `SmirInterpreter` over `lanes` bytes.
        let effective_elem = match unary {
            VecUnaryOp::Not | VecUnaryOp::Cnt | VecUnaryOp::Rbit => VecElementType::I8,
            _ => elem,
        };
        let total_bytes = Self::check_vec_lanes("VUnary", effective_elem, lanes, dst_reg)?;
        Self::check_vec_lanes("VUnary", effective_elem, lanes, src_reg)?;

        // Fast native path for full-width `VUnary::Not` (`V128`/`V256`/`V512`).
        if unary == VecUnaryOp::Not && total_bytes == Self::vec_reg_bytes(dst_reg) {
            let width = match total_bytes {
                16 => VecWidth::V128,
                32 => VecWidth::V256,
                64 => VecWidth::V512,
                _ => VecWidth::V128,
            };
            let needs_evex = self.vec_requires_evex(width, &[dst_reg, src_reg]);
            let needs_vex = width != VecWidth::V128 || self.vec_requires_vex(&[dst_reg, src_reg]);
            if needs_evex {
                // VPTERNLOGD dst, src, src, 0x55 -> ~src
                let enc = VecEncoding {
                    kind: VecEncodingKind::Evex,
                    map: X86VecMap::Map0F3A,
                    pp: X86SsePrefix::OpSize,
                    opcode: 0x25,
                    width,
                    w: false,
                };
                self.emit_vec_rrr_imm(enc, dst_reg, src_reg, src_reg, 0x55);
                return Ok(());
            }
            let tmp = Self::pick_vec_scratch(width, dst_reg, src_reg);
            let saved_bytes = self.emit_vec_scratch_push(tmp, false, needs_vex);
            if needs_vex {
                let ones = VecEncoding {
                    kind: VecEncodingKind::Vex,
                    map: X86VecMap::Map0F,
                    pp: X86SsePrefix::OpSize,
                    opcode: 0x76,
                    width,
                    w: false,
                };
                self.emit_vec_rrr(ones, tmp, tmp, tmp);
                let xor_enc = VecEncoding {
                    kind: VecEncodingKind::Vex,
                    map: X86VecMap::Map0F,
                    pp: X86SsePrefix::OpSize,
                    opcode: 0xEF,
                    width,
                    w: false,
                };
                self.emit_vec_rrr(xor_enc, dst_reg, src_reg, tmp);
            } else {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_mov_rr(Some(0x66), 0x76, tmp, tmp);
                if dst_reg != src_reg {
                    e.emit_sse_mov_rr(Some(0x66), 0x6F, dst_reg, src_reg);
                }
                e.emit_sse_mov_rr(Some(0x66), 0xEF, dst_reg, tmp);
            }
            self.emit_vec_scratch_pop(tmp, saved_bytes);
            return Ok(());
        }

        // Stack layout: [rsp + 0..64] = src, [rsp + 64..128] = dst (zeroed).
        let elem_w = Self::elem_to_op_width("VUnary", effective_elem)?;
        let elem_bytes = effective_elem.bytes() as i32;
        let elem_bits = (effective_elem.bytes() * 8) as u8;

        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            for r in [
                PhysReg::Rax,
                PhysReg::Rcx,
                PhysReg::Rdx,
                PhysReg::Rsi,
                PhysReg::Rdi,
                PhysReg::R8,
            ] {
                e.emit_push(r);
            }
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -128);
        }
        self.emit_spill_vec_at(src_reg, 0)?;
        self.emit_zero_stack_qwords(64, 8, PhysReg::Rax);

        match unary {
            VecUnaryOp::Rev16 | VecUnaryOp::Rev32 | VecUnaryOp::Rev64 => {
                let container_bits = match unary {
                    VecUnaryOp::Rev16 => 16u32,
                    VecUnaryOp::Rev32 => 32,
                    _ => 64,
                };
                let per = (container_bits / (effective_elem.bytes() * 8)).max(1) as usize;
                let mut e = X86Emitter::new(&mut self.code);
                for lane in 0..usize::from(lanes) {
                    let container = lane / per;
                    let within = lane % per;
                    let dst_lane = container * per + (per - 1 - within);
                    Self::emit_load_elem_zext(
                        &mut e,
                        PhysReg::Rax,
                        PhysReg::Rsp,
                        (lane as i32) * elem_bytes,
                        elem_w,
                    );
                    e.emit_mov_mr_disp(
                        PhysReg::Rsp,
                        64 + (dst_lane as i32) * elem_bytes,
                        DispSize::Auto,
                        PhysReg::Rax,
                        elem_w,
                    );
                }
            }
            VecUnaryOp::Not
            | VecUnaryOp::Cnt
            | VecUnaryOp::Rbit
            | VecUnaryOp::Clz
            | VecUnaryOp::Cls => {
                // Runtime loop: rsi = &src[0], rdi = &dst[0], rcx = lanes.
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_lea(PhysReg::Rsi, PhysReg::Rsp, 0);
                    e.emit_lea(PhysReg::Rdi, PhysReg::Rsp, 64);
                    e.emit_mov_ri(PhysReg::Rcx, i64::from(lanes), OpWidth::W32);
                }
                let loop_top = self.code.position();
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    Self::emit_load_elem_zext(&mut e, PhysReg::Rax, PhysReg::Rsi, 0, elem_w);
                    match unary {
                        VecUnaryOp::Not => {
                            e.emit_not(PhysReg::Rax, OpWidth::W8);
                        }
                        VecUnaryOp::Cnt => {
                            // Software 8-bit popcount in RAX using RDX scratch (baseline x86-64).
                            e.emit_mov_rr(PhysReg::Rdx, PhysReg::Rax, OpWidth::W32);
                            e.emit_shr_ri(PhysReg::Rdx, 1, OpWidth::W32);
                            e.emit_and_ri(PhysReg::Rdx, 0x55, OpWidth::W32);
                            e.emit_sub_rr(PhysReg::Rax, PhysReg::Rdx, OpWidth::W32);

                            e.emit_mov_rr(PhysReg::Rdx, PhysReg::Rax, OpWidth::W32);
                            e.emit_and_ri(PhysReg::Rax, 0x33, OpWidth::W32);
                            e.emit_shr_ri(PhysReg::Rdx, 2, OpWidth::W32);
                            e.emit_and_ri(PhysReg::Rdx, 0x33, OpWidth::W32);
                            e.emit_add_rr(PhysReg::Rax, PhysReg::Rdx, OpWidth::W32);

                            e.emit_mov_rr(PhysReg::Rdx, PhysReg::Rax, OpWidth::W32);
                            e.emit_shr_ri(PhysReg::Rdx, 4, OpWidth::W32);
                            e.emit_add_rr(PhysReg::Rax, PhysReg::Rdx, OpWidth::W32);
                            e.emit_and_ri(PhysReg::Rax, 0x0F, OpWidth::W32);
                        }
                        VecUnaryOp::Rbit => {
                            // 8-bit reverse: nibble swap, pair swap, bit swap.
                            for &(mask, shift) in &[(0x0Fi64, 4u8), (0x33, 2), (0x55, 1)] {
                                e.emit_mov_rr(PhysReg::Rdx, PhysReg::Rax, OpWidth::W32);
                                e.emit_and_ri(PhysReg::Rax, mask, OpWidth::W32);
                                e.emit_shl_ri(PhysReg::Rax, shift, OpWidth::W32);
                                e.emit_shr_ri(PhysReg::Rdx, shift, OpWidth::W32);
                                e.emit_and_ri(PhysReg::Rdx, mask, OpWidth::W32);
                                e.emit_or_rr(PhysReg::Rax, PhysReg::Rdx, OpWidth::W32);
                            }
                        }
                        VecUnaryOp::Clz => {
                            // Baseline x86-64 CLZ using BSR: if val == 0 -> elem_bits else (elem_bits - 1) - bsr(val).
                            e.emit_test_rr(PhysReg::Rax, PhysReg::Rax, OpWidth::W64);
                            let zero_jcc = e.code.position();
                            e.emit_jcc_rel8(X86Cond::E, 0);
                            let nz_start = e.code.position();
                            e.emit_bsr(PhysReg::Rdx, PhysReg::Rax, OpWidth::W64);
                            e.emit_mov_ri(PhysReg::Rax, i64::from(elem_bits - 1), OpWidth::W64);
                            e.emit_sub_rr(PhysReg::Rax, PhysReg::Rdx, OpWidth::W64);
                            let done_jmp = e.code.position();
                            e.emit_jmp_rel8(0);
                            let zero_pos = e.code.position();
                            e.code
                                .patch_u8(zero_jcc + 1, (zero_pos - nz_start) as i8 as u8);
                            e.emit_mov_ri(PhysReg::Rax, i64::from(elem_bits), OpWidth::W64);
                            let end_pos = e.code.position();
                            e.code
                                .patch_u8(done_jmp + 1, (end_pos - zero_pos) as i8 as u8);
                        }
                        VecUnaryOp::Cls => {
                            // Count consecutive bits below MSB equal to MSB:
                            // if sign bit is 1, invert bits (within elem_bits) so sign becomes 0;
                            // then `cls(v) = clz(norm & mask) - 1`, or `elem_bits - 1` if norm == 0.
                            e.emit_mov_rr(PhysReg::Rdx, PhysReg::Rax, OpWidth::W64);
                            e.emit_shr_ri(PhysReg::Rdx, elem_bits - 1, OpWidth::W64);
                            e.emit_and_ri(PhysReg::Rdx, 1, OpWidth::W64);
                            e.emit_neg(PhysReg::Rdx, OpWidth::W64); // 0 if sign==0, -1 if sign==1
                            e.emit_xor_rr(PhysReg::Rax, PhysReg::Rdx, OpWidth::W64);
                            if elem_bits < 64 {
                                let mask = (1u64 << elem_bits) - 1;
                                e.emit_mov_ri(PhysReg::R8, mask as i64, OpWidth::W64);
                                e.emit_and_rr(PhysReg::Rax, PhysReg::R8, OpWidth::W64);
                            }
                            e.emit_test_rr(PhysReg::Rax, PhysReg::Rax, OpWidth::W64);
                            let zero_jcc = e.code.position();
                            e.emit_jcc_rel8(X86Cond::E, 0);
                            let nz_start = e.code.position();
                            e.emit_bsr(PhysReg::Rdx, PhysReg::Rax, OpWidth::W64);
                            e.emit_mov_ri(PhysReg::Rax, i64::from(elem_bits - 2), OpWidth::W64);
                            e.emit_sub_rr(PhysReg::Rax, PhysReg::Rdx, OpWidth::W64);
                            let done_jmp = e.code.position();
                            e.emit_jmp_rel8(0);
                            let zero_pos = e.code.position();
                            e.code
                                .patch_u8(zero_jcc + 1, (zero_pos - nz_start) as i8 as u8);
                            e.emit_mov_ri(PhysReg::Rax, i64::from(elem_bits - 1), OpWidth::W64);
                            let end_pos = e.code.position();
                            e.code
                                .patch_u8(done_jmp + 1, (end_pos - zero_pos) as i8 as u8);
                        }
                        _ => {}
                    }
                    e.emit_mov_mr_disp(PhysReg::Rdi, 0, DispSize::Auto, PhysReg::Rax, elem_w);
                    e.emit_add_ri(PhysReg::Rsi, i64::from(elem_bytes), OpWidth::W64);
                    e.emit_add_ri(PhysReg::Rdi, i64::from(elem_bytes), OpWidth::W64);
                    e.emit_dec(PhysReg::Rcx, OpWidth::W32);
                }
                let next_ip = self.code.position() + 6;
                let back = (loop_top as i64 - next_ip as i64) as i32;
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_jcc_rel32(X86Cond::Ne, back);
            }
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("VUnary {unary:?} {elem:?}x{lanes}"),
                });
            }
        }

        self.emit_load_vec_at(dst_reg, 64)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 128);
            for r in [
                PhysReg::R8,
                PhysReg::Rdi,
                PhysReg::Rsi,
                PhysReg::Rdx,
                PhysReg::Rcx,
                PhysReg::Rax,
            ] {
                e.emit_pop(r);
            }
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Extended VShift (I8 elements and SrcOperand::Reg shift counts)
    // ------------------------------------------------------------------------

    pub(crate) fn lower_op_vshift_ext(
        &mut self,
        dst_reg: PhysReg,
        src_reg: PhysReg,
        amount: &SrcOperand,
        shift: ShiftOp,
        elem: VecElementType,
        lanes: u8,
        accumulate_into_dst: bool,
    ) -> Result<(), LowerError> {
        if !matches!(shift, ShiftOp::Lsl | ShiftOp::Lsr | ShiftOp::Asr) {
            return Err(LowerError::UnsupportedOp {
                op: format!("VShift {shift:?}"),
            });
        }
        if !matches!(
            elem,
            VecElementType::I8 | VecElementType::I16 | VecElementType::I32 | VecElementType::I64
        ) {
            return Err(LowerError::UnsupportedOp {
                op: format!("VShift element {elem:?}"),
            });
        }
        Self::check_vec_lanes("VShift", elem, lanes, dst_reg)?;
        Self::check_vec_lanes("VShift", elem, lanes, src_reg)?;

        let amount_reg = match amount {
            SrcOperand::Reg(r) => Some(self.get_reg(*r)?),
            SrcOperand::Imm(_) | SrcOperand::Imm64(_) => None,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("VShift amount {other:?}"),
                });
            }
        };

        let elem_w = Self::elem_to_op_width("VShift", elem)?;
        let elem_bytes = elem.bytes() as i32;
        let elem_bits = elem.bytes() * 8;

        // Saved GPRs (pushed in order -> RCX will hold the shift amount during the loop).
        let saved = [
            PhysReg::Rax,
            PhysReg::Rcx,
            PhysReg::Rdx,
            PhysReg::Rsi,
            PhysReg::Rdi,
            PhysReg::R8,
        ];
        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            for &r in &saved {
                e.emit_push(r);
            }
        }
        // Resolve shift count into R8 before allocating the 128-byte vector stack buffer.
        match amount {
            SrcOperand::Imm(v) | SrcOperand::Imm64(v) => {
                let sh = (*v as u32) % elem_bits;
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_ri(PhysReg::R8, i64::from(sh), OpWidth::W32);
            }
            SrcOperand::Reg(_) => {
                let r = amount_reg.unwrap();
                let mut e = X86Emitter::new(&mut self.code);
                if let Some(pos) = saved.iter().position(|&s| s == r) {
                    let off = ((saved.len() - 1 - pos) * 8) as i32;
                    e.emit_mov_rm_disp(
                        PhysReg::R8,
                        PhysReg::Rsp,
                        off,
                        DispSize::Auto,
                        OpWidth::W32,
                    );
                } else {
                    e.emit_mov_rr(PhysReg::R8, r, OpWidth::W32);
                }
                // elem_bits is always a power of two (8, 16, 32, 64).
                e.emit_and_ri(PhysReg::R8, i64::from(elem_bits - 1), OpWidth::W32);
            }
            _ => unreachable!(),
        }

        // Stack buffer: [rsp + 0..64] = src, [rsp + 64..128] = dst.
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -128);
        }
        self.emit_spill_vec_at(src_reg, 0)?;
        if accumulate_into_dst {
            self.emit_spill_vec_at(dst_reg, 64)?;
        } else {
            self.emit_zero_stack_qwords(64, 8, PhysReg::Rax);
        }

        // Loop: rdx = lanes remaining, rcx = shift amount (low byte CL), rsi = &src, rdi = &dst.
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsi, PhysReg::Rsp, 0);
            e.emit_lea(PhysReg::Rdi, PhysReg::Rsp, 64);
            e.emit_mov_rr(PhysReg::Rcx, PhysReg::R8, OpWidth::W32);
            e.emit_mov_ri(PhysReg::Rdx, i64::from(lanes), OpWidth::W32);
        }
        let loop_top = self.code.position();
        {
            let mut e = X86Emitter::new(&mut self.code);
            if shift == ShiftOp::Asr {
                Self::emit_load_elem_sext(&mut e, PhysReg::Rax, PhysReg::Rsi, 0, elem_w);
                e.emit_sar_cl(PhysReg::Rax, OpWidth::W64);
            } else {
                Self::emit_load_elem_zext(&mut e, PhysReg::Rax, PhysReg::Rsi, 0, elem_w);
                match shift {
                    ShiftOp::Lsl => e.emit_shl_cl(PhysReg::Rax, OpWidth::W64),
                    ShiftOp::Lsr => e.emit_shr_cl(PhysReg::Rax, OpWidth::W64),
                    _ => unreachable!(),
                }
            }
            if accumulate_into_dst {
                // dst_lane = (dst_lane + shifted) & mask
                Self::emit_load_elem_zext(&mut e, PhysReg::R8, PhysReg::Rdi, 0, elem_w);
                e.emit_add_rr(PhysReg::Rax, PhysReg::R8, OpWidth::W64);
            }
            e.emit_mov_mr_disp(PhysReg::Rdi, 0, DispSize::Auto, PhysReg::Rax, elem_w);
            e.emit_add_ri(PhysReg::Rsi, i64::from(elem_bytes), OpWidth::W64);
            e.emit_add_ri(PhysReg::Rdi, i64::from(elem_bytes), OpWidth::W64);
            e.emit_dec(PhysReg::Rdx, OpWidth::W32);
        }
        let next_ip = self.code.position() + 6;
        let back = (loop_top as i64 - next_ip as i64) as i32;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jcc_rel32(X86Cond::Ne, back);
        }

        self.emit_load_vec_at(dst_reg, 64)?;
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

    // ------------------------------------------------------------------------
    // VReduce
    // ------------------------------------------------------------------------

    pub(crate) fn lower_op_vreduce(
        &mut self,
        dst: VReg,
        src: VReg,
        elem: VecElementType,
        lanes: u8,
        op: VecReduceOp,
    ) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        let src_reg = self.get_reg(src)?;
        if !dst_reg.is_vec() || !src_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "VReduce".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }
        Self::check_vec_lanes("VReduce", elem, lanes, src_reg)?;

        let is_fp = matches!(
            op,
            VecReduceOp::FMax | VecReduceOp::FMin | VecReduceOp::FMaxNm | VecReduceOp::FMinNm
        );
        if is_fp {
            if !matches!(elem, VecElementType::F32 | VecElementType::F64) {
                return Err(LowerError::InvalidOperand {
                    op: "VReduce".to_string(),
                    operand: format!("FP reduction requires F32/F64, got {elem:?}"),
                });
            }
            let is_f64 = elem == VecElementType::F64;
            let prefix = if is_f64 { 0xF2u8 } else { 0xF3u8 };
            let cmp_prefix = if is_f64 { Some(0x66u8) } else { None };
            let stride = elem.bytes() as i32;
            let nm = matches!(op, VecReduceOp::FMaxNm | VecReduceOp::FMinNm);
            let is_min = matches!(op, VecReduceOp::FMin | VecReduceOp::FMinNm);
            let minmax_op = if is_min { 0x5D } else { 0x5F };
            let combine_op = if is_min { 0x56 } else { 0x54 };

            // Use 2 stack-saved low XMM regs (`t0`, `t1`) + 128B stack buffer ([0..64]=src, [64..128]=dst).
            let t0 = PhysReg::Xmm(0);
            let t1 = PhysReg::Xmm(1);
            let saved_gprs = [PhysReg::Rax, PhysReg::Rcx, PhysReg::Rsi];
            self.code.emit_u8(0x9C); // pushfq
            {
                let mut e = X86Emitter::new(&mut self.code);
                for &r in &saved_gprs {
                    e.emit_push(r);
                }
                // [rsp+0..64]=src, [rsp+64..128]=dst, [rsp+128..144]=saved t0, [rsp+144..160]=saved t1, [rsp+160..176]=scratch
                e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -176);
                e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, t0, PhysReg::Rsp, 128, DispSize::Auto);
                e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, t1, PhysReg::Rsp, 144, DispSize::Auto);
            }
            self.emit_spill_vec_at(src_reg, 0)?;
            self.emit_zero_stack_qwords(64, 8, PhysReg::Rax);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_mov_rm_disp(Some(prefix), 0x10, t0, PhysReg::Rsp, 0, DispSize::Auto);
            }
            if lanes > 1 {
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_lea(PhysReg::Rsi, PhysReg::Rsp, stride);
                    e.emit_mov_ri(PhysReg::Rcx, i64::from(lanes - 1), OpWidth::W32);
                }
                let loop_top = self.code.position();
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_sse_mov_rm_disp(Some(prefix), 0x10, t1, PhysReg::Rsi, 0, DispSize::Auto);
                    // Check if t0 (acc) is NaN
                    e.emit_sse_mov_rr(cmp_prefix, 0x2E, t0, t0);
                }
                let t0_nan = self.emit_jcc_placeholder(X86Cond::P);
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    // Check if t1 (lane) is NaN
                    e.emit_sse_mov_rr(cmp_prefix, 0x2E, t1, t1);
                }
                let t1_nan = self.emit_jcc_placeholder(X86Cond::P);
                // Neither is NaN: symmetric minmax
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_sse_mov_rm_disp(
                        Some(prefix),
                        0x11,
                        t0,
                        PhysReg::Rsp,
                        160,
                        DispSize::Auto,
                    );
                    e.emit_sse_mov_rr(Some(prefix), minmax_op, t0, t1);
                    e.emit_sse_mov_rm_disp(
                        Some(prefix),
                        minmax_op,
                        t1,
                        PhysReg::Rsp,
                        160,
                        DispSize::Auto,
                    );
                    e.emit_sse_mov_rr(cmp_prefix, combine_op, t0, t1);
                }
                let iter_done_1 = {
                    let off = self.code.position();
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_jmp_rel32(0);
                    off + 1
                };

                // t0 is NaN: if nm -> t0 = t1 (quiet); else canonical NaN
                self.patch_rel32_to_current(t0_nan)?;
                if nm {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_sse_mov_rr(Some(prefix), 0x10, t0, t1);
                } else {
                    self.emit_load_canonical_nan(&t0, is_f64);
                }
                let iter_done_2 = {
                    let off = self.code.position();
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_jmp_rel32(0);
                    off + 1
                };

                // t1 is NaN (t0 numeric): if nm -> keep t0; else canonical NaN
                self.patch_rel32_to_current(t1_nan)?;
                if !nm {
                    self.emit_load_canonical_nan(&t0, is_f64);
                }

                self.patch_rel32_to_current(iter_done_1)?;
                self.patch_rel32_to_current(iter_done_2)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_add_ri(PhysReg::Rsi, i64::from(stride), OpWidth::W64);
                    e.emit_dec(PhysReg::Rcx, OpWidth::W32);
                }
                let next_ip = self.code.position() + 6;
                let back = (loop_top as i64 - next_ip as i64) as i32;
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_jcc_rel32(X86Cond::Ne, back);
            }

            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_mov_rm_disp(Some(prefix), 0x11, t0, PhysReg::Rsp, 64, DispSize::Auto);
                e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, t1, PhysReg::Rsp, 144, DispSize::Auto);
                e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, t0, PhysReg::Rsp, 128, DispSize::Auto);
            }
            self.emit_load_vec_at(dst_reg, 64)?;
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 176);
                for &r in saved_gprs.iter().rev() {
                    e.emit_pop(r);
                }
            }
            self.code.emit_u8(0x9D); // popfq
            return Ok(());
        }

        // Integer reductions (`Add`, `SMax`, `SMin`, `UMax`, `UMin`, `SAddLong`, `UAddLong`).
        let elem_w = Self::elem_to_op_width("VReduce", elem)?;
        let elem_bytes = elem.bytes() as i32;
        let signed = matches!(
            op,
            VecReduceOp::SMax | VecReduceOp::SMin | VecReduceOp::SAddLong
        );
        let result_w = if matches!(op, VecReduceOp::SAddLong | VecReduceOp::UAddLong) {
            match elem_w {
                OpWidth::W8 => OpWidth::W16,
                OpWidth::W16 => OpWidth::W32,
                _ => OpWidth::W64,
            }
        } else {
            elem_w
        };

        let saved_gprs = [PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx, PhysReg::Rsi];
        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            for &r in &saved_gprs {
                e.emit_push(r);
            }
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -128);
        }
        self.emit_spill_vec_at(src_reg, 0)?;
        self.emit_zero_stack_qwords(64, 8, PhysReg::Rax);

        {
            let mut e = X86Emitter::new(&mut self.code);
            if signed {
                Self::emit_load_elem_sext(&mut e, PhysReg::Rax, PhysReg::Rsp, 0, elem_w);
            } else {
                Self::emit_load_elem_zext(&mut e, PhysReg::Rax, PhysReg::Rsp, 0, elem_w);
            }
        }
        if lanes > 1 {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_lea(PhysReg::Rsi, PhysReg::Rsp, elem_bytes);
                e.emit_mov_ri(PhysReg::Rcx, i64::from(lanes - 1), OpWidth::W32);
            }
            let loop_top = self.code.position();
            {
                let mut e = X86Emitter::new(&mut self.code);
                if signed {
                    Self::emit_load_elem_sext(&mut e, PhysReg::Rdx, PhysReg::Rsi, 0, elem_w);
                } else {
                    Self::emit_load_elem_zext(&mut e, PhysReg::Rdx, PhysReg::Rsi, 0, elem_w);
                }
                match op {
                    VecReduceOp::Add | VecReduceOp::SAddLong | VecReduceOp::UAddLong => {
                        e.emit_add_rr(PhysReg::Rax, PhysReg::Rdx, OpWidth::W64);
                    }
                    VecReduceOp::SMax
                    | VecReduceOp::SMin
                    | VecReduceOp::UMax
                    | VecReduceOp::UMin => {
                        e.emit_cmp_rr(PhysReg::Rax, PhysReg::Rdx, OpWidth::W64);
                        let keep = match op {
                            VecReduceOp::SMax => X86Cond::Ge,
                            VecReduceOp::SMin => X86Cond::Le,
                            VecReduceOp::UMax => X86Cond::Ae,
                            VecReduceOp::UMin => X86Cond::Be,
                            _ => unreachable!(),
                        };
                        let jcc = e.code.position();
                        e.emit_jcc_rel8(keep, 0);
                        let mv_start = e.code.position();
                        e.emit_mov_rr(PhysReg::Rax, PhysReg::Rdx, OpWidth::W64);
                        e.code
                            .patch_u8(jcc + 1, (e.code.position() - mv_start) as i8 as u8);
                    }
                    _ => unreachable!(),
                }
                e.emit_add_ri(PhysReg::Rsi, i64::from(elem_bytes), OpWidth::W64);
                e.emit_dec(PhysReg::Rcx, OpWidth::W32);
            }
            let next_ip = self.code.position() + 6;
            let back = (loop_top as i64 - next_ip as i64) as i32;
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jcc_rel32(X86Cond::Ne, back);
        }

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr_disp(PhysReg::Rsp, 64, DispSize::Auto, PhysReg::Rax, result_w);
        }
        self.emit_load_vec_at(dst_reg, 64)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 128);
            for &r in saved_gprs.iter().rev() {
                e.emit_pop(r);
            }
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    fn emit_load_canonical_nan(&mut self, reg: &PhysReg, is_f64: bool) {
        let mut e = X86Emitter::new(&mut self.code);
        if is_f64 {
            e.emit_mov_mi_disp(PhysReg::Rsp, 160, DispSize::Auto, 0, OpWidth::W32);
            e.emit_mov_mi_disp(
                PhysReg::Rsp,
                164,
                DispSize::Auto,
                0x7FF8_0000u32 as i32 as i64,
                OpWidth::W32,
            );
            e.emit_sse_mov_rm_disp(Some(0xF2), 0x10, *reg, PhysReg::Rsp, 160, DispSize::Auto);
        } else {
            e.emit_mov_mi_disp(
                PhysReg::Rsp,
                160,
                DispSize::Auto,
                0x7FC0_0000u32 as i32 as i64,
                OpWidth::W32,
            );
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x10, *reg, PhysReg::Rsp, 160, DispSize::Auto);
        }
    }

    // ------------------------------------------------------------------------
    // VFMinMaxNm (IEEE 754 minNum / maxNum across vector lanes)
    // ------------------------------------------------------------------------

    pub(crate) fn lower_op_vfminmaxnm(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        lanes: u8,
        min: bool,
    ) -> Result<(), LowerError> {
        if !matches!(elem, VecElementType::F32 | VecElementType::F64) {
            return Err(LowerError::InvalidOperand {
                op: "VFMinMaxNm".to_string(),
                operand: format!("requires F32/F64, got {elem:?}"),
            });
        }
        let dst_reg = self.get_dst_reg(dst)?;
        let src1_reg = self.get_reg(src1)?;
        let src2_reg = self.get_reg(src2)?;
        if !dst_reg.is_vec() || !src1_reg.is_vec() || !src2_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "VFMinMaxNm".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }
        Self::check_vec_lanes("VFMinMaxNm", elem, lanes, dst_reg)?;
        Self::check_vec_lanes("VFMinMaxNm", elem, lanes, src1_reg)?;
        Self::check_vec_lanes("VFMinMaxNm", elem, lanes, src2_reg)?;

        let is_f64 = elem == VecElementType::F64;
        let prefix = if is_f64 { 0xF2u8 } else { 0xF3u8 };
        let cmp_prefix = if is_f64 { Some(0x66u8) } else { None };
        let stride = elem.bytes() as i32;
        let minmax_op = if min { 0x5D } else { 0x5F };
        let combine_op = if min { 0x56 } else { 0x54 };

        let t0 = PhysReg::Xmm(0);
        let t1 = PhysReg::Xmm(1);
        let saved_gprs = [
            PhysReg::Rax,
            PhysReg::Rcx,
            PhysReg::Rsi,
            PhysReg::Rdi,
            PhysReg::R8,
        ];
        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            for &r in &saved_gprs {
                e.emit_push(r);
            }
            // [0..64]=src1, [64..128]=src2, [128..192]=dst, [192..208]=t0, [208..224]=t1, [224..240]=tmp
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -240);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, t0, PhysReg::Rsp, 192, DispSize::Auto);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, t1, PhysReg::Rsp, 208, DispSize::Auto);
        }
        self.emit_spill_vec_at(src1_reg, 0)?;
        self.emit_spill_vec_at(src2_reg, 64)?;
        self.emit_zero_stack_qwords(128, 8, PhysReg::Rax);

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsi, PhysReg::Rsp, 0);
            e.emit_lea(PhysReg::R8, PhysReg::Rsp, 64);
            e.emit_lea(PhysReg::Rdi, PhysReg::Rsp, 128);
            e.emit_mov_ri(PhysReg::Rcx, i64::from(lanes), OpWidth::W32);
        }
        let loop_top = self.code.position();
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rm_disp(Some(prefix), 0x10, t0, PhysReg::Rsi, 0, DispSize::Auto);
            e.emit_sse_mov_rm_disp(Some(prefix), 0x10, t1, PhysReg::R8, 0, DispSize::Auto);
            e.emit_sse_mov_rr(cmp_prefix, 0x2E, t0, t0);
        }
        let a_nan = self.emit_jcc_placeholder(X86Cond::P);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rr(cmp_prefix, 0x2E, t1, t1);
        }
        let b_nan = self.emit_jcc_placeholder(X86Cond::P);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rm_disp(Some(prefix), 0x11, t0, PhysReg::Rsp, 224, DispSize::Auto);
            e.emit_sse_mov_rr(Some(prefix), minmax_op, t0, t1);
            e.emit_sse_mov_rm_disp(
                Some(prefix),
                minmax_op,
                t1,
                PhysReg::Rsp,
                224,
                DispSize::Auto,
            );
            e.emit_sse_mov_rr(cmp_prefix, combine_op, t0, t1);
        }
        let done = {
            let off = self.code.position();
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jmp_rel32(0);
            off + 1
        };
        self.patch_rel32_to_current(a_nan)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rr(Some(prefix), 0x10, t0, t1);
        }
        self.patch_rel32_to_current(b_nan)?;
        self.patch_rel32_to_current(done)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rm_disp(Some(prefix), 0x11, t0, PhysReg::Rdi, 0, DispSize::Auto);
            e.emit_add_ri(PhysReg::Rsi, i64::from(stride), OpWidth::W64);
            e.emit_add_ri(PhysReg::R8, i64::from(stride), OpWidth::W64);
            e.emit_add_ri(PhysReg::Rdi, i64::from(stride), OpWidth::W64);
            e.emit_dec(PhysReg::Rcx, OpWidth::W32);
        }
        let next_ip = self.code.position() + 6;
        let back = (loop_top as i64 - next_ip as i64) as i32;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jcc_rel32(X86Cond::Ne, back);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, t1, PhysReg::Rsp, 208, DispSize::Auto);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, t0, PhysReg::Rsp, 192, DispSize::Auto);
        }
        self.emit_load_vec_at(dst_reg, 128)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 240);
            for &r in saved_gprs.iter().rev() {
                e.emit_pop(r);
            }
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    // ------------------------------------------------------------------------
    // VPermute2 (ZIP1/2, UZP1/2, TRN1/2)
    // ------------------------------------------------------------------------

    pub(crate) fn lower_op_vpermute2(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        lanes: u8,
        kind: VecPermuteKind,
    ) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        let src1_reg = self.get_reg(src1)?;
        let src2_reg = self.get_reg(src2)?;
        if !dst_reg.is_vec() || !src1_reg.is_vec() || !src2_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "VPermute2".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }
        if lanes < 2 || lanes % 2 != 0 {
            return Err(LowerError::InvalidOperand {
                op: "VPermute2".to_string(),
                operand: format!("lanes {lanes} must be even and >= 2"),
            });
        }
        Self::check_vec_lanes("VPermute2", elem, lanes, dst_reg)?;
        Self::check_vec_lanes("VPermute2", elem, lanes, src1_reg)?;
        Self::check_vec_lanes("VPermute2", elem, lanes, src2_reg)?;

        let elem_w = Self::elem_to_op_width("VPermute2", elem)?;
        let elem_bytes = elem.bytes() as i32;
        let n = usize::from(lanes);
        let half = n / 2;

        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(PhysReg::Rax);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -192);
        }
        self.emit_spill_vec_at(src1_reg, 0)?;
        self.emit_spill_vec_at(src2_reg, 64)?;
        self.emit_zero_stack_qwords(128, 8, PhysReg::Rax);

        {
            let mut e = X86Emitter::new(&mut self.code);
            for d in 0..n {
                let (from_second, src_lane) = match kind {
                    VecPermuteKind::Zip1 => (d % 2 == 1, d / 2),
                    VecPermuteKind::Zip2 => (d % 2 == 1, half + d / 2),
                    VecPermuteKind::Uzp1 => {
                        let idx = 2 * d;
                        if idx < n {
                            (false, idx)
                        } else {
                            (true, idx - n)
                        }
                    }
                    VecPermuteKind::Uzp2 => {
                        let idx = 2 * d + 1;
                        if idx < n {
                            (false, idx)
                        } else {
                            (true, idx - n)
                        }
                    }
                    VecPermuteKind::Trn1 => {
                        if d % 2 == 0 {
                            (false, d)
                        } else {
                            (true, d - 1)
                        }
                    }
                    VecPermuteKind::Trn2 => {
                        if d % 2 == 0 {
                            (false, d + 1)
                        } else {
                            (true, d)
                        }
                    }
                };
                let src_base = if from_second { 64 } else { 0 };
                Self::emit_load_elem_zext(
                    &mut e,
                    PhysReg::Rax,
                    PhysReg::Rsp,
                    src_base + (src_lane as i32) * elem_bytes,
                    elem_w,
                );
                e.emit_mov_mr_disp(
                    PhysReg::Rsp,
                    128 + (d as i32) * elem_bytes,
                    DispSize::Auto,
                    PhysReg::Rax,
                    elem_w,
                );
            }
        }

        self.emit_load_vec_at(dst_reg, 128)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 192);
            e.emit_pop(PhysReg::Rax);
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    // ------------------------------------------------------------------------
    // VTableLookup (AArch64 TBL / TBX, 1..=4 consecutive XMM table regs)
    // ------------------------------------------------------------------------

    pub(crate) fn lower_op_vtable_lookup(
        &mut self,
        dst: VReg,
        table: VReg,
        num_tables: u8,
        index: VReg,
        lanes: u8,
        is_tbx: bool,
    ) -> Result<(), LowerError> {
        if !(1..=4).contains(&num_tables) || !matches!(lanes, 8 | 16) {
            return Err(LowerError::InvalidOperand {
                op: "VTableLookup".to_string(),
                operand: format!("num_tables={num_tables} lanes={lanes}"),
            });
        }
        let dst_reg = self.get_dst_reg(dst)?;
        let idx_reg = self.get_reg(index)?;
        if !dst_reg.is_xmm() || !idx_reg.is_xmm() {
            return Err(LowerError::InvalidOperand {
                op: "VTableLookup".to_string(),
                operand: "requires XMM dst and index".to_string(),
            });
        }
        let table_base = match table {
            VReg::Arch(ArchReg::X86(X86Reg::Xmm(n))) if n < 32 => n,
            other => {
                return Err(LowerError::InvalidOperand {
                    op: "VTableLookup".to_string(),
                    operand: format!("requires XMM base table register, got {other:?}"),
                });
            }
        };
        let wrap = if table_base < 16 { 16u8 } else { 32u8 };
        let table_size = i64::from(num_tables) * 16;

        let saved_gprs = [
            PhysReg::Rax,
            PhysReg::Rcx,
            PhysReg::Rdx,
            PhysReg::Rsi,
            PhysReg::Rdi,
        ];
        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            for &r in &saved_gprs {
                e.emit_push(r);
            }
            // [0..64]=table(up to 4x16B), [64..80]=index, [80..96]=dst
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -96);
        }
        for t in 0..num_tables {
            let reg = PhysReg::Xmm((table_base + t) % wrap);
            self.emit_spill_vec_at(reg, i32::from(t) * 16)?;
        }
        self.emit_spill_vec_at(idx_reg, 64)?;
        if is_tbx {
            self.emit_spill_vec_at(dst_reg, 80)?;
            if lanes == 8 {
                self.emit_zero_stack_qwords(88, 1, PhysReg::Rax);
            }
        } else {
            self.emit_zero_stack_qwords(80, 2, PhysReg::Rax);
        }

        // Runtime byte loop: rcx = 0..lanes
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsi, PhysReg::Rsp, 64);
            e.emit_lea(PhysReg::Rdi, PhysReg::Rsp, 80);
            e.emit_mov_ri(PhysReg::Rcx, i64::from(lanes), OpWidth::W32);
        }
        let loop_top = self.code.position();
        {
            let mut e = X86Emitter::new(&mut self.code);
            Self::emit_load_elem_zext(&mut e, PhysReg::Rax, PhysReg::Rsi, 0, OpWidth::W8);
            e.emit_cmp_ri(PhysReg::Rax, table_size, OpWidth::W32);
            let oob_jcc = e.code.position();
            e.emit_jcc_rel8(X86Cond::Ae, 0);
            let in_start = e.code.position();
            // movzx edx, byte [rsp + rax]
            e.emit_movzx_rm_sib_disp(
                PhysReg::Rdx,
                Some(PhysReg::Rsp),
                PhysReg::Rax,
                1,
                0,
                DispSize::Auto,
                OpWidth::W8,
                OpWidth::W64,
            );
            e.emit_mov_mr_disp(PhysReg::Rdi, 0, DispSize::Auto, PhysReg::Rdx, OpWidth::W8);
            let oob_pos = e.code.position();
            e.code
                .patch_u8(oob_jcc + 1, (oob_pos - in_start) as i8 as u8);
            // On OOB: TBL already zeroed dst buffer; TBX already kept dst byte!
            e.emit_inc(PhysReg::Rsi, OpWidth::W64);
            e.emit_inc(PhysReg::Rdi, OpWidth::W64);
            e.emit_dec(PhysReg::Rcx, OpWidth::W32);
        }
        let next_ip = self.code.position() + 6;
        let back = (loop_top as i64 - next_ip as i64) as i32;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jcc_rel32(X86Cond::Ne, back);
        }

        self.emit_load_vec_at(dst_reg, 80)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 96);
            for &r in saved_gprs.iter().rev() {
                e.emit_pop(r);
            }
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    // ------------------------------------------------------------------------
    // VNavg: (ext(a) - ext(b)) >> 1 (arithmetic)
    // ------------------------------------------------------------------------

    pub(crate) fn lower_op_vnavg(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        lanes: u8,
        signed: bool,
    ) -> Result<(), LowerError> {
        if !matches!(
            elem,
            VecElementType::I8 | VecElementType::I16 | VecElementType::I32 | VecElementType::I64
        ) {
            return Err(LowerError::InvalidOperand {
                op: "VNavg".to_string(),
                operand: format!("requires integer element, got {elem:?}"),
            });
        }
        let dst_reg = self.get_dst_reg(dst)?;
        let src1_reg = self.get_reg(src1)?;
        let src2_reg = self.get_reg(src2)?;
        if !dst_reg.is_vec() || !src1_reg.is_vec() || !src2_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "VNavg".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }
        Self::check_vec_lanes("VNavg", elem, lanes, dst_reg)?;
        Self::check_vec_lanes("VNavg", elem, lanes, src1_reg)?;
        Self::check_vec_lanes("VNavg", elem, lanes, src2_reg)?;

        let elem_w = Self::elem_to_op_width("VNavg", elem)?;
        let elem_bytes = elem.bytes() as i32;
        let saved_gprs = [
            PhysReg::Rax,
            PhysReg::Rcx,
            PhysReg::Rdx,
            PhysReg::Rsi,
            PhysReg::Rdi,
            PhysReg::R8,
        ];

        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            for &r in &saved_gprs {
                e.emit_push(r);
            }
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -192);
        }
        self.emit_spill_vec_at(src1_reg, 0)?;
        self.emit_spill_vec_at(src2_reg, 64)?;
        self.emit_zero_stack_qwords(128, 8, PhysReg::Rax);

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsi, PhysReg::Rsp, 0);
            e.emit_lea(PhysReg::R8, PhysReg::Rsp, 64);
            e.emit_lea(PhysReg::Rdi, PhysReg::Rsp, 128);
            e.emit_mov_ri(PhysReg::Rcx, i64::from(lanes), OpWidth::W32);
        }
        let loop_top = self.code.position();
        {
            let mut e = X86Emitter::new(&mut self.code);
            if signed {
                Self::emit_load_elem_sext(&mut e, PhysReg::Rax, PhysReg::Rsi, 0, elem_w);
                Self::emit_load_elem_sext(&mut e, PhysReg::Rdx, PhysReg::R8, 0, elem_w);
            } else {
                Self::emit_load_elem_zext(&mut e, PhysReg::Rax, PhysReg::Rsi, 0, elem_w);
                Self::emit_load_elem_zext(&mut e, PhysReg::Rdx, PhysReg::R8, 0, elem_w);
            }
            e.emit_sub_rr(PhysReg::Rax, PhysReg::Rdx, OpWidth::W64);
            e.emit_sar_ri(PhysReg::Rax, 1, OpWidth::W64);
            e.emit_mov_mr_disp(PhysReg::Rdi, 0, DispSize::Auto, PhysReg::Rax, elem_w);
            e.emit_add_ri(PhysReg::Rsi, i64::from(elem_bytes), OpWidth::W64);
            e.emit_add_ri(PhysReg::R8, i64::from(elem_bytes), OpWidth::W64);
            e.emit_add_ri(PhysReg::Rdi, i64::from(elem_bytes), OpWidth::W64);
            e.emit_dec(PhysReg::Rcx, OpWidth::W32);
        }
        let next_ip = self.code.position() + 6;
        let back = (loop_top as i64 - next_ip as i64) as i32;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jcc_rel32(X86Cond::Ne, back);
        }

        self.emit_load_vec_at(dst_reg, 128)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 192);
            for &r in saved_gprs.iter().rev() {
                e.emit_pop(r);
            }
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    // ------------------------------------------------------------------------
    // VShiftAcc: dst_lane += shift(src_lane, amount)
    // ------------------------------------------------------------------------

    pub(crate) fn lower_op_vshift_acc(
        &mut self,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        shift: ShiftOp,
        elem: VecElementType,
        lanes: u8,
    ) -> Result<(), LowerError> {
        let dst_reg = self.get_dst_reg(dst)?;
        let src_reg = self.get_reg(src)?;
        if !dst_reg.is_vec() || !src_reg.is_vec() {
            return Err(LowerError::InvalidOperand {
                op: "VShiftAcc".to_string(),
                operand: "requires vector registers".to_string(),
            });
        }
        self.lower_op_vshift_ext(dst_reg, src_reg, amount, shift, elem, lanes, true)
    }

    /// Dispatch `VNavg` and `VShiftAcc` (called from `lower_op_misc`).
    pub(crate) fn try_lower_vector_ext(&mut self, op: &SmirOp) -> Result<bool, LowerError> {
        match &op.kind {
            OpKind::VNavg {
                dst,
                src1,
                src2,
                elem,
                lanes,
                signed,
            } => {
                self.lower_op_vnavg(*dst, *src1, *src2, *elem, *lanes, *signed)?;
                Ok(true)
            }
            OpKind::VShiftAcc {
                dst,
                src,
                amount,
                shift,
                elem,
                lanes,
            } => {
                self.lower_op_vshift_acc(*dst, *src, amount, *shift, *elem, *lanes)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}
