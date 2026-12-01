//! State-backed GPR software lowering for `OpKind::X86Opmask` on hosts
//! without AVX-512 opmask silicon (or under `SseXmm16`/`AvxYmm16` bridges).
//!
//! Operates directly on `GuestRegs.k[0..8]` using baseline x86-64 GPR
//! instructions. Every non-test op preserves all guest GPRs and `RFLAGS`;
//! `KORTEST`/`KTEST` update `ZF` and `CF` and clear `OF/SF/AF/PF` while
//! preserving every other flag bit.

use crate::smir::ir::ops::{
    X86OpmaskBinaryKind, X86OpmaskMoveDestination, X86OpmaskMoveSource, X86OpmaskOp,
    X86OpmaskShiftKind, X86OpmaskTestKind,
};
use crate::smir::ir::types::{OpWidth, SignExtend};
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::{LowerError, X86_GUEST_K_OFFSET};

use super::{X86_64Lowerer, X86Cond, X86Emitter};

impl X86_64Lowerer {
    /// Zero-extend `reg` to `width` (`W8`/`W16`/`W32`/`W64`) without modifying
    /// `RFLAGS`.
    fn emit_opmask_sw_mask_width(emitter: &mut X86Emitter<'_>, reg: PhysReg, width: OpWidth) {
        match width {
            OpWidth::W8 => emitter.emit_movzx(reg, reg, OpWidth::W8, OpWidth::W32),
            OpWidth::W16 => emitter.emit_movzx(reg, reg, OpWidth::W16, OpWidth::W32),
            OpWidth::W32 => emitter.emit_mov_rr(reg, reg, OpWidth::W32),
            OpWidth::W64 => {}
            _ => {}
        }
    }

    fn emit_opmask_sw_load_k(emitter: &mut X86Emitter<'_>, dst: PhysReg, k_idx: u8) {
        emitter.emit_mov_rm(
            dst,
            PhysReg::Rax,
            X86_GUEST_K_OFFSET + i32::from(k_idx) * 8,
            OpWidth::W64,
        );
    }

    fn emit_opmask_sw_store_k(emitter: &mut X86Emitter<'_>, k_idx: u8, src: PhysReg) {
        emitter.emit_mov_mr(
            PhysReg::Rax,
            X86_GUEST_K_OFFSET + i32::from(k_idx) * 8,
            src,
            OpWidth::W64,
        );
    }

    /// Lower one validated `X86OpmaskOp` directly against `GuestRegs.k[]` using
    /// baseline x86-64 GPR instructions (zero AVX-512 instructions emitted).
    pub(crate) fn lower_opmask_software(
        &mut self,
        guest_pc: u64,
        opmask: &X86OpmaskOp,
    ) -> Result<(), LowerError> {
        match opmask {
            X86OpmaskOp::MoveToMask { dst, src, width } => {
                let dst_k = Self::opmask_index(*dst).unwrap();
                match src {
                    X86OpmaskMoveSource::Mask(src) => {
                        let src_k = Self::opmask_index(*src).unwrap();
                        self.code.emit_u8(0x50); // push guest RAX
                        self.code.emit_u8(0x52); // push guest RDX
                        self.emit_load_state_ptr_rax();
                        {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            Self::emit_opmask_sw_load_k(&mut emitter, PhysReg::Rdx, src_k);
                            Self::emit_opmask_sw_mask_width(&mut emitter, PhysReg::Rdx, *width);
                            Self::emit_opmask_sw_store_k(&mut emitter, dst_k, PhysReg::Rdx);
                        }
                        self.code.emit_u8(0x5A); // pop guest RDX
                        self.code.emit_u8(0x58); // pop guest RAX
                    }
                    X86OpmaskMoveSource::Gpr(src_vreg) => {
                        let gpr_idx = Self::x86_gpr_index(*src_vreg).unwrap();
                        self.code.emit_u8(0x50); // push guest RAX ([rsp+8])
                        self.code.emit_u8(0x52); // push guest RDX ([rsp+0])
                        self.emit_load_state_ptr_rax();
                        {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            match gpr_idx {
                                0 => {
                                    emitter.emit_mov_rm(PhysReg::Rdx, PhysReg::Rsp, 8, OpWidth::W64)
                                }
                                2 => {
                                    emitter.emit_mov_rm(PhysReg::Rdx, PhysReg::Rsp, 0, OpWidth::W64)
                                }
                                4 | 5 => emitter.emit_mov_rm(
                                    PhysReg::Rdx,
                                    PhysReg::Rax,
                                    i32::from(gpr_idx) * 8,
                                    OpWidth::W64,
                                ),
                                other => {
                                    let phys = Self::x86_legacy_gpr_phys(other)?;
                                    emitter.emit_mov_rr(PhysReg::Rdx, phys, OpWidth::W64);
                                }
                            }
                            Self::emit_opmask_sw_mask_width(&mut emitter, PhysReg::Rdx, *width);
                            Self::emit_opmask_sw_store_k(&mut emitter, dst_k, PhysReg::Rdx);
                        }
                        self.code.emit_u8(0x5A); // pop guest RDX
                        self.code.emit_u8(0x58); // pop guest RAX
                    }
                    X86OpmaskMoveSource::Memory(addr) => {
                        if !self.mem_helpers {
                            return Err(LowerError::UnsupportedOp {
                                op: "software KMOV memory form requires JIT memory helpers"
                                    .to_string(),
                            });
                        }
                        {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
                        }
                        self.emit_jit_mem_op(
                            guest_pc,
                            true,
                            None,
                            Some(16),
                            None,
                            None,
                            None,
                            addr,
                            width.to_mem_width(),
                            SignExtend::Zero,
                            16,
                        )?;
                        self.code.emit_u8(0x50); // push guest RAX
                        self.code.emit_u8(0x52); // push guest RDX ([rsp+16] = loaded slot)
                        self.emit_load_state_ptr_rax();
                        {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            emitter.emit_mov_rm(PhysReg::Rdx, PhysReg::Rsp, 16, OpWidth::W64);
                            Self::emit_opmask_sw_mask_width(&mut emitter, PhysReg::Rdx, *width);
                            Self::emit_opmask_sw_store_k(&mut emitter, dst_k, PhysReg::Rdx);
                        }
                        self.code.emit_u8(0x5A); // pop guest RDX
                        self.code.emit_u8(0x58); // pop guest RAX
                        {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
                        }
                    }
                }
            }
            X86OpmaskOp::MoveFromMask { dst, src, width } => {
                let src_k = Self::opmask_index(*src).unwrap();
                match dst {
                    X86OpmaskMoveDestination::Gpr(dst_vreg) => {
                        let gpr_idx = Self::x86_gpr_index(*dst_vreg).unwrap();
                        if matches!(gpr_idx, 4 | 5) {
                            self.code.emit_u8(0x50); // push guest RAX
                            self.code.emit_u8(0x52); // push guest RDX
                            self.emit_load_state_ptr_rax();
                            {
                                let mut emitter = X86Emitter::new(&mut self.code);
                                Self::emit_opmask_sw_load_k(&mut emitter, PhysReg::Rdx, src_k);
                                Self::emit_opmask_sw_mask_width(&mut emitter, PhysReg::Rdx, *width);
                                emitter.emit_mov_mr(
                                    PhysReg::Rax,
                                    i32::from(gpr_idx) * 8,
                                    PhysReg::Rdx,
                                    OpWidth::W64,
                                );
                                if gpr_idx == 5 {
                                    emitter.emit_mov_mr(
                                        PhysReg::Rbp,
                                        0,
                                        PhysReg::Rdx,
                                        OpWidth::W64,
                                    );
                                }
                            }
                            self.code.emit_u8(0x5A); // pop guest RDX
                            self.code.emit_u8(0x58); // pop guest RAX
                        } else if gpr_idx == 0 {
                            self.emit_load_state_ptr_rax();
                            let mut emitter = X86Emitter::new(&mut self.code);
                            Self::emit_opmask_sw_load_k(&mut emitter, PhysReg::Rax, src_k);
                            Self::emit_opmask_sw_mask_width(&mut emitter, PhysReg::Rax, *width);
                        } else {
                            let phys = Self::x86_legacy_gpr_phys(gpr_idx)?;
                            self.code.emit_u8(0x50); // push guest RAX
                            self.emit_load_state_ptr_rax();
                            {
                                let mut emitter = X86Emitter::new(&mut self.code);
                                Self::emit_opmask_sw_load_k(&mut emitter, phys, src_k);
                                Self::emit_opmask_sw_mask_width(&mut emitter, phys, *width);
                            }
                            self.code.emit_u8(0x58); // pop guest RAX
                        }
                    }
                    X86OpmaskMoveDestination::Memory(addr) => {
                        if !self.mem_helpers {
                            return Err(LowerError::UnsupportedOp {
                                op: "software KMOV memory form requires JIT memory helpers"
                                    .to_string(),
                            });
                        }
                        {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
                        }
                        self.code.emit_u8(0x50); // push guest RAX
                        self.code.emit_u8(0x52); // push guest RDX
                        self.emit_load_state_ptr_rax();
                        {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            Self::emit_opmask_sw_load_k(&mut emitter, PhysReg::Rdx, src_k);
                            Self::emit_opmask_sw_mask_width(&mut emitter, PhysReg::Rdx, *width);
                            emitter.emit_mov_mr(PhysReg::Rsp, 16, PhysReg::Rdx, OpWidth::W64);
                        }
                        self.code.emit_u8(0x5A); // pop guest RDX
                        self.code.emit_u8(0x58); // pop guest RAX
                        self.emit_jit_mem_op(
                            guest_pc,
                            false,
                            None,
                            None,
                            None,
                            None,
                            Some(16),
                            addr,
                            width.to_mem_width(),
                            SignExtend::Zero,
                            16,
                        )?;
                        {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
                        }
                    }
                }
            }
            X86OpmaskOp::Not { dst, src, width } => {
                let dst_k = Self::opmask_index(*dst).unwrap();
                let src_k = Self::opmask_index(*src).unwrap();
                self.code.emit_u8(0x50); // push guest RAX (NOT does not touch RFLAGS!)
                self.code.emit_u8(0x52); // push guest RDX
                self.emit_load_state_ptr_rax();
                {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    Self::emit_opmask_sw_load_k(&mut emitter, PhysReg::Rdx, src_k);
                    emitter.emit_not(PhysReg::Rdx, OpWidth::W64);
                    Self::emit_opmask_sw_mask_width(&mut emitter, PhysReg::Rdx, *width);
                    Self::emit_opmask_sw_store_k(&mut emitter, dst_k, PhysReg::Rdx);
                }
                self.code.emit_u8(0x5A); // pop guest RDX
                self.code.emit_u8(0x58); // pop guest RAX
            }
            X86OpmaskOp::Binary {
                kind,
                dst,
                src1,
                src2,
                width,
            } => {
                let dst_k = Self::opmask_index(*dst).unwrap();
                let src1_k = Self::opmask_index(*src1).unwrap();
                let src2_k = Self::opmask_index(*src2).unwrap();
                self.code.emit_u8(0x9C); // pushfq
                self.code.emit_u8(0x50); // push guest RAX
                self.code.emit_u8(0x51); // push guest RCX
                self.code.emit_u8(0x52); // push guest RDX
                self.emit_load_state_ptr_rax();
                {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    Self::emit_opmask_sw_load_k(&mut emitter, PhysReg::Rdx, src1_k);
                    Self::emit_opmask_sw_load_k(&mut emitter, PhysReg::Rcx, src2_k);
                    match kind {
                        X86OpmaskBinaryKind::And => {
                            emitter.emit_and_rr(PhysReg::Rdx, PhysReg::Rcx, OpWidth::W64);
                        }
                        X86OpmaskBinaryKind::AndNot => {
                            emitter.emit_not(PhysReg::Rdx, OpWidth::W64);
                            emitter.emit_and_rr(PhysReg::Rdx, PhysReg::Rcx, OpWidth::W64);
                        }
                        X86OpmaskBinaryKind::Or => {
                            emitter.emit_or_rr(PhysReg::Rdx, PhysReg::Rcx, OpWidth::W64);
                        }
                        X86OpmaskBinaryKind::Xor => {
                            emitter.emit_xor_rr(PhysReg::Rdx, PhysReg::Rcx, OpWidth::W64);
                        }
                        X86OpmaskBinaryKind::Xnor => {
                            emitter.emit_xor_rr(PhysReg::Rdx, PhysReg::Rcx, OpWidth::W64);
                            emitter.emit_not(PhysReg::Rdx, OpWidth::W64);
                        }
                        X86OpmaskBinaryKind::Add => {
                            emitter.emit_add_rr(PhysReg::Rdx, PhysReg::Rcx, OpWidth::W64);
                        }
                    }
                    Self::emit_opmask_sw_mask_width(&mut emitter, PhysReg::Rdx, *width);
                    Self::emit_opmask_sw_store_k(&mut emitter, dst_k, PhysReg::Rdx);
                }
                self.code.emit_u8(0x5A); // pop guest RDX
                self.code.emit_u8(0x59); // pop guest RCX
                self.code.emit_u8(0x58); // pop guest RAX
                self.code.emit_u8(0x9D); // popfq
            }
            X86OpmaskOp::Unpack {
                dst,
                src1,
                src2,
                width,
            } => {
                let dst_k = Self::opmask_index(*dst).unwrap();
                let src1_k = Self::opmask_index(*src1).unwrap();
                let src2_k = Self::opmask_index(*src2).unwrap();
                let (half_w, shift) = match width {
                    OpWidth::W16 => (OpWidth::W8, 8u8),
                    OpWidth::W32 => (OpWidth::W16, 16u8),
                    OpWidth::W64 => (OpWidth::W32, 32u8),
                    _ => {
                        return Err(LowerError::InvalidOperand {
                            op: "X86Opmask Unpack".to_string(),
                            operand: format!("invalid KUNPCK width {width:?}"),
                        });
                    }
                };
                self.code.emit_u8(0x9C); // pushfq
                self.code.emit_u8(0x50); // push guest RAX
                self.code.emit_u8(0x51); // push guest RCX
                self.code.emit_u8(0x52); // push guest RDX
                self.emit_load_state_ptr_rax();
                {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    Self::emit_opmask_sw_load_k(&mut emitter, PhysReg::Rdx, src1_k);
                    Self::emit_opmask_sw_mask_width(&mut emitter, PhysReg::Rdx, half_w);
                    emitter.emit_shl_ri(PhysReg::Rdx, shift, OpWidth::W64);
                    Self::emit_opmask_sw_load_k(&mut emitter, PhysReg::Rcx, src2_k);
                    Self::emit_opmask_sw_mask_width(&mut emitter, PhysReg::Rcx, half_w);
                    emitter.emit_or_rr(PhysReg::Rdx, PhysReg::Rcx, OpWidth::W64);
                    Self::emit_opmask_sw_store_k(&mut emitter, dst_k, PhysReg::Rdx);
                }
                self.code.emit_u8(0x5A); // pop guest RDX
                self.code.emit_u8(0x59); // pop guest RCX
                self.code.emit_u8(0x58); // pop guest RAX
                self.code.emit_u8(0x9D); // popfq
            }
            X86OpmaskOp::Shift {
                kind,
                dst,
                src,
                width,
                count,
            } => {
                let dst_k = Self::opmask_index(*dst).unwrap();
                let src_k = Self::opmask_index(*src).unwrap();
                self.code.emit_u8(0x9C); // pushfq
                self.code.emit_u8(0x50); // push guest RAX
                self.code.emit_u8(0x52); // push guest RDX
                self.emit_load_state_ptr_rax();
                {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    if u32::from(*count) >= width.bits() {
                        emitter.emit_xor_rr(PhysReg::Rdx, PhysReg::Rdx, OpWidth::W32);
                    } else {
                        Self::emit_opmask_sw_load_k(&mut emitter, PhysReg::Rdx, src_k);
                        Self::emit_opmask_sw_mask_width(&mut emitter, PhysReg::Rdx, *width);
                        if *count != 0 {
                            match kind {
                                X86OpmaskShiftKind::Left => {
                                    emitter.emit_shl_ri(PhysReg::Rdx, *count, OpWidth::W64);
                                    Self::emit_opmask_sw_mask_width(
                                        &mut emitter,
                                        PhysReg::Rdx,
                                        *width,
                                    );
                                }
                                X86OpmaskShiftKind::Right => {
                                    emitter.emit_shr_ri(PhysReg::Rdx, *count, OpWidth::W64);
                                }
                            }
                        }
                    }
                    Self::emit_opmask_sw_store_k(&mut emitter, dst_k, PhysReg::Rdx);
                }
                self.code.emit_u8(0x5A); // pop guest RDX
                self.code.emit_u8(0x58); // pop guest RAX
                self.code.emit_u8(0x9D); // popfq
            }
            X86OpmaskOp::Test {
                kind,
                src1,
                src2,
                width,
            } => {
                let src1_k = Self::opmask_index(*src1).unwrap();
                let src2_k = Self::opmask_index(*src2).unwrap();
                // Stack: [rsp+0]=RDX, [rsp+8]=RCX, [rsp+16]=RAX, [rsp+24]=RFLAGS
                self.code.emit_u8(0x9C); // pushfq
                self.code.emit_u8(0x50); // push guest RAX
                self.code.emit_u8(0x51); // push guest RCX
                self.code.emit_u8(0x52); // push guest RDX
                self.emit_load_state_ptr_rax();
                {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    Self::emit_opmask_sw_load_k(&mut emitter, PhysReg::Rdx, src1_k);
                    Self::emit_opmask_sw_mask_width(&mut emitter, PhysReg::Rdx, *width);
                    Self::emit_opmask_sw_load_k(&mut emitter, PhysReg::Rcx, src2_k);
                    Self::emit_opmask_sw_mask_width(&mut emitter, PhysReg::Rcx, *width);
                }
                // Clear OF|SF|ZF|AF|PF|CF (0x8D5) in saved RFLAGS at [rsp+24]:
                // and qword ptr [rsp+24], 0xFFFF_FFFF_FFFF_F72A
                self.code
                    .emit_bytes(&[0x48, 0x81, 0x64, 0x24, 0x18, 0x2A, 0xF7, 0xFF, 0xFF]);

                match kind {
                    X86OpmaskTestKind::Or => {
                        {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            // rdx = (lhs | rhs) & mask; ZF = (rdx == 0)
                            emitter.emit_or_rr(PhysReg::Rdx, PhysReg::Rcx, OpWidth::W64);
                            emitter.emit_setcc(X86Cond::E, PhysReg::Rax);
                            emitter.emit_movzx(
                                PhysReg::Rax,
                                PhysReg::Rax,
                                OpWidth::W8,
                                OpWidth::W32,
                            );
                            emitter.emit_shl_ri(PhysReg::Rax, 6, OpWidth::W32);
                        }
                        // or qword ptr [rsp+24], rax (ZF -> bit 6)
                        self.code.emit_bytes(&[0x48, 0x09, 0x44, 0x24, 0x18]);
                        {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            // movabs rcx, width.mask(); cmp rdx, rcx -> ZF = (rdx == mask)
                            emitter.emit_mov_ri(PhysReg::Rcx, width.mask() as i64, OpWidth::W64);
                            emitter.emit_cmp_rr(PhysReg::Rdx, PhysReg::Rcx, OpWidth::W64);
                            emitter.emit_setcc(X86Cond::E, PhysReg::Rax);
                            emitter.emit_movzx(
                                PhysReg::Rax,
                                PhysReg::Rax,
                                OpWidth::W8,
                                OpWidth::W32,
                            );
                        }
                        // or qword ptr [rsp+24], rax (CF -> bit 0)
                        self.code.emit_bytes(&[0x48, 0x09, 0x44, 0x24, 0x18]);
                    }
                    X86OpmaskTestKind::And => {
                        {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            // test rdx, rcx -> ZF = ((lhs & rhs) == 0)
                            emitter.emit_test_rr(PhysReg::Rdx, PhysReg::Rcx, OpWidth::W64);
                            emitter.emit_setcc(X86Cond::E, PhysReg::Rax);
                            emitter.emit_movzx(
                                PhysReg::Rax,
                                PhysReg::Rax,
                                OpWidth::W8,
                                OpWidth::W32,
                            );
                            emitter.emit_shl_ri(PhysReg::Rax, 6, OpWidth::W32);
                        }
                        // or qword ptr [rsp+24], rax (ZF -> bit 6)
                        self.code.emit_bytes(&[0x48, 0x09, 0x44, 0x24, 0x18]);
                        {
                            let mut emitter = X86Emitter::new(&mut self.code);
                            // rdx = (!lhs) & mask; test rdx, rcx -> ZF = (((!lhs) & rhs) == 0)
                            emitter.emit_not(PhysReg::Rdx, OpWidth::W64);
                            Self::emit_opmask_sw_mask_width(&mut emitter, PhysReg::Rdx, *width);
                            emitter.emit_test_rr(PhysReg::Rdx, PhysReg::Rcx, OpWidth::W64);
                            emitter.emit_setcc(X86Cond::E, PhysReg::Rax);
                            emitter.emit_movzx(
                                PhysReg::Rax,
                                PhysReg::Rax,
                                OpWidth::W8,
                                OpWidth::W32,
                            );
                        }
                        // or qword ptr [rsp+24], rax (CF -> bit 0)
                        self.code.emit_bytes(&[0x48, 0x09, 0x44, 0x24, 0x18]);
                    }
                }
                self.code.emit_u8(0x5A); // pop guest RDX
                self.code.emit_u8(0x59); // pop guest RCX
                self.code.emit_u8(0x58); // pop guest RAX
                self.code.emit_u8(0x9D); // popfq
            }
        }
        Ok(())
    }

    fn x86_legacy_gpr_phys(index: u8) -> Result<PhysReg, LowerError> {
        match index {
            0 => Ok(PhysReg::Rax),
            1 => Ok(PhysReg::Rcx),
            2 => Ok(PhysReg::Rdx),
            3 => Ok(PhysReg::Rbx),
            6 => Ok(PhysReg::Rsi),
            7 => Ok(PhysReg::Rdi),
            8 => Ok(PhysReg::R8),
            9 => Ok(PhysReg::R9),
            10 => Ok(PhysReg::R10),
            11 => Ok(PhysReg::R11),
            12 => Ok(PhysReg::R12),
            13 => Ok(PhysReg::R13),
            14 => Ok(PhysReg::R14),
            15 => Ok(PhysReg::R15),
            _ => Err(LowerError::InvalidRegister(format!(
                "invalid legacy GPR index {index} in software opmask"
            ))),
        }
    }
}
