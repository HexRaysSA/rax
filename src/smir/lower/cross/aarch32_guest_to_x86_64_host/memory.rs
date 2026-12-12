//! Modulo-2^32 helper-backed memory lowering (`Load`, `Store`, `LoadPair`,
//! `StorePair`) for `Aarch32X86_64Lowerer`.

use crate::smir::ir::types::{Address, MemWidth, OpWidth, SignExtend, VReg};
use crate::smir::lower::LowerError;
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::{X86Cond, X86Emitter};

use super::{
    A64_CTX_OFFSET, A64_LOAD_FN_OFFSET, A64_READ_TLB_PTR_OFFSET, A64_STORE_FN_OFFSET,
    A64_WRITE_TLB_PTR_OFFSET, ACC, ADDR, Aarch32X86_64Lowerer, B0, B1, B2, B3, HI, RHS, STATE,
};

impl Aarch32X86_64Lowerer {
    fn mem_width_bytes(width: MemWidth) -> Result<i64, LowerError> {
        match width {
            MemWidth::B1 => Ok(1),
            MemWidth::B2 => Ok(2),
            MemWidth::B4 => Ok(4),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch32 memory width {other:?}"),
            }),
        }
    }

    /// Compute a modulo-2^32 effective address into `dst` (zero-extended to 64 bits).
    /// Clobbers `B0`.
    pub(super) fn load_addr_w32(&mut self, addr: &Address, dst: PhysReg) -> Result<(), LowerError> {
        match addr {
            Address::Direct(base) => self.load_vreg_w32(*base, dst),
            Address::BaseOffset { base, offset, .. } => {
                self.load_vreg_w32(*base, dst)?;
                let off32 = *offset as i32;
                if off32 != 0 {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_add_ri(dst, i64::from(off32), OpWidth::W32);
                }
                Ok(())
            }
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => {
                let shift = match scale {
                    1 => 0u8,
                    2 => 1,
                    4 => 2,
                    8 => 3,
                    other => {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("AArch32 address scale {other}"),
                        });
                    }
                };
                if let Some(b) = base {
                    self.load_vreg_w32(*b, dst)?;
                } else {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_xor_rr(dst, dst, OpWidth::W32);
                }
                self.load_vreg_w32(*index, B0)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    if shift != 0 {
                        e.emit_shl_ri(B0, shift, OpWidth::W32);
                    }
                    e.emit_add_rr(dst, B0, OpWidth::W32);
                    if *disp != 0 {
                        e.emit_add_ri(dst, i64::from(*disp), OpWidth::W32);
                    }
                }
                Ok(())
            }
            Address::Absolute(address) => {
                if *address > u64::from(u32::MAX) {
                    return Err(LowerError::InvalidOperand {
                        op: "AArch32 W32 absolute address".into(),
                        operand: format!("{address:#x}"),
                    });
                }
                self.emit_mov_imm32(dst, *address as u32);
                Ok(())
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch32 address form {other:?}"),
            }),
        }
    }

    /// Invoke a `ctx`-first memory callback with `STATE` saved across the call.
    fn emit_ctx_helper_call(&mut self, target: PhysReg, returns_pair: bool) {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(STATE);
            e.emit_sub_ri(PhysReg::Rsp, 8, OpWidth::W64);
            e.emit_mov_rm(STATE, STATE, A64_CTX_OFFSET, OpWidth::W64);
        }
        crate::smir::lower::x86_64::helper_abi::emit_host_c_call(
            &mut self.code,
            target,
            returns_pair,
        );
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_add_ri(PhysReg::Rsp, 8, OpWidth::W64);
            e.emit_pop(STATE);
        }
    }

    /// Call `load_fn(ctx, ADDR, size, signed) -> A64LoadRet { value: RAX, ok: RDX }`.
    /// Bails cleanly at `guest_pc` on null callback or `ok == 0`.
    fn emit_checked_load(
        &mut self,
        guest_pc: u64,
        size: i64,
        signed: bool,
    ) -> Result<(), LowerError> {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B3, STATE, A64_LOAD_FN_OFFSET, OpWidth::W64);
            e.emit_mov_ri(HI, size, OpWidth::W64);
            e.emit_mov_ri(RHS, i64::from(signed), OpWidth::W64);
            e.emit_test_rr(B3, B3, OpWidth::W64);
        }
        let null_fn = self.emit_jcc_placeholder(X86Cond::E);
        self.emit_ctx_helper_call(B3, true);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(HI, HI, OpWidth::W64);
        }
        let ok = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_rel32_to_current(null_fn)?;
        self.emit_exit_to_guest_addr(guest_pc);
        self.patch_rel32_to_current(ok)
    }

    /// Call `store_fn(ctx, ADDR, HI, size) -> ok: RAX`.
    /// Bails cleanly at `guest_pc` on null callback or `ok == 0`.
    fn emit_checked_store(&mut self, guest_pc: u64, size: i64) -> Result<(), LowerError> {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B3, STATE, A64_STORE_FN_OFFSET, OpWidth::W64);
            e.emit_mov_ri(RHS, size, OpWidth::W64);
            e.emit_test_rr(B3, B3, OpWidth::W64);
        }
        let null_fn = self.emit_jcc_placeholder(X86Cond::E);
        self.emit_ctx_helper_call(B3, false);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
        }
        let ok = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_rel32_to_current(null_fn)?;
        self.emit_exit_to_guest_addr(guest_pc);
        self.patch_rel32_to_current(ok)
    }

    pub(super) fn lower_load(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        sign: SignExtend,
    ) -> Result<(), LowerError> {
        if !self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "AArch32 Load requires mem_helpers".into(),
            });
        }
        let size = Self::mem_width_bytes(width)?;
        if width == MemWidth::B4 && sign == SignExtend::Sign {
            return Err(LowerError::UnsupportedOp {
                op: "AArch32 signed B4 Load".into(),
            });
        }
        self.load_addr_w32(addr, ADDR)?;
        let mut done_jmp = None;
        if self.fast_tlb {
            let mut slow = Vec::with_capacity(3);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(B3, STATE, A64_READ_TLB_PTR_OFFSET, OpWidth::W64);
                e.emit_test_rr(B3, B3, OpWidth::W64);
            }
            slow.push(self.emit_jcc_placeholder(X86Cond::E));
            if size > 1 {
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_rr(B0, ADDR, OpWidth::W32);
                    e.emit_and_ri(B0, 0xfff, OpWidth::W32);
                    e.emit_cmp_ri(B0, 4096 - size, OpWidth::W32);
                }
                slow.push(self.emit_jcc_placeholder(X86Cond::A));
            }
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(B1, ADDR, OpWidth::W64);
                e.emit_and_ri(B1, -4096, OpWidth::W64);
                e.emit_mov_rr(B2, ADDR, OpWidth::W64);
                e.emit_shr_ri(B2, 12, OpWidth::W64);
                e.emit_and_ri(B2, 1023, OpWidth::W32);
                e.emit_shl_ri(B2, 4, OpWidth::W32);
                e.emit_add_rr(B3, B2, OpWidth::W64);
                e.emit_mov_rm(ACC, B3, 0, OpWidth::W64);
                e.emit_cmp_rr(ACC, B1, OpWidth::W64);
            }
            slow.push(self.emit_jcc_placeholder(X86Cond::Ne));
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(B3, B3, 8, OpWidth::W64);
                e.emit_add_rr(B3, ADDR, OpWidth::W64);
                match (width, sign) {
                    (MemWidth::B1, SignExtend::Zero) => {
                        e.emit_mov_rm(ACC, B3, 0, OpWidth::W8);
                        e.emit_movzx(ACC, ACC, OpWidth::W8, OpWidth::W32);
                    }
                    (MemWidth::B1, SignExtend::Sign) => {
                        e.emit_mov_rm(ACC, B3, 0, OpWidth::W8);
                        e.emit_movsx(ACC, ACC, OpWidth::W8, OpWidth::W32);
                    }
                    (MemWidth::B2, SignExtend::Zero) => {
                        e.emit_mov_rm(ACC, B3, 0, OpWidth::W16);
                        e.emit_movzx(ACC, ACC, OpWidth::W16, OpWidth::W32);
                    }
                    (MemWidth::B2, SignExtend::Sign) => {
                        e.emit_mov_rm(ACC, B3, 0, OpWidth::W16);
                        e.emit_movsx(ACC, ACC, OpWidth::W16, OpWidth::W32);
                    }
                    (MemWidth::B4, _) => {
                        e.emit_mov_rm(ACC, B3, 0, OpWidth::W32);
                    }
                    _ => unreachable!("guarded by mem_width_bytes"),
                }
            }
            done_jmp = Some(self.emit_jmp_placeholder());
            for patch in slow {
                self.patch_rel32_to_current(patch)?;
            }
        }
        self.emit_checked_load(guest_pc, size, sign == SignExtend::Sign)?;
        if let Some(done) = done_jmp {
            self.patch_rel32_to_current(done)?;
        }
        // Canonicalize signed B1/B2 helper sign-extended 64-bit returns to W32
        // zero-extended form inside `store_reg_w32`.
        self.store_reg_w32(dst, ACC)
    }

    pub(super) fn lower_store(
        &mut self,
        guest_pc: u64,
        src: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        if !self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "AArch32 Store requires mem_helpers".into(),
            });
        }
        let size = Self::mem_width_bytes(width)?;
        if matches!(addr, Address::Absolute(_)) {
            return Err(LowerError::UnsupportedOp {
                op: "AArch32 absolute Store".into(),
            });
        }
        self.load_addr_w32(addr, ADDR)?;
        self.load_vreg_w32(src, HI)?;
        let mut done_jmp = None;
        if self.fast_tlb {
            let mut slow = Vec::with_capacity(3);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(B3, STATE, A64_WRITE_TLB_PTR_OFFSET, OpWidth::W64);
                e.emit_test_rr(B3, B3, OpWidth::W64);
            }
            slow.push(self.emit_jcc_placeholder(X86Cond::E));
            if size > 1 {
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_rr(B0, ADDR, OpWidth::W32);
                    e.emit_and_ri(B0, 0xfff, OpWidth::W32);
                    e.emit_cmp_ri(B0, 4096 - size, OpWidth::W32);
                }
                slow.push(self.emit_jcc_placeholder(X86Cond::A));
            }
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(B1, ADDR, OpWidth::W64);
                e.emit_and_ri(B1, -4096, OpWidth::W64);
                e.emit_mov_rr(B2, ADDR, OpWidth::W64);
                e.emit_shr_ri(B2, 12, OpWidth::W64);
                e.emit_and_ri(B2, 1023, OpWidth::W32);
                e.emit_shl_ri(B2, 4, OpWidth::W32);
                e.emit_add_rr(B3, B2, OpWidth::W64);
                e.emit_mov_rm(ACC, B3, 0, OpWidth::W64);
                e.emit_cmp_rr(ACC, B1, OpWidth::W64);
            }
            slow.push(self.emit_jcc_placeholder(X86Cond::Ne));
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(B3, B3, 8, OpWidth::W64);
                e.emit_add_rr(B3, ADDR, OpWidth::W64);
                match width {
                    MemWidth::B1 => e.emit_mov_mr(B3, 0, HI, OpWidth::W8),
                    MemWidth::B2 => e.emit_mov_mr(B3, 0, HI, OpWidth::W16),
                    MemWidth::B4 => e.emit_mov_mr(B3, 0, HI, OpWidth::W32),
                    _ => unreachable!("guarded by mem_width_bytes"),
                }
            }
            done_jmp = Some(self.emit_jmp_placeholder());
            for patch in slow {
                self.patch_rel32_to_current(patch)?;
            }
        }
        self.emit_checked_store(guest_pc, size)?;
        if let Some(done) = done_jmp {
            self.patch_rel32_to_current(done)?;
        }
        Ok(())
    }

    pub(super) fn lower_load_pair(
        &mut self,
        guest_pc: u64,
        dst1: VReg,
        dst2: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        if !self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "AArch32 LoadPair requires mem_helpers".into(),
            });
        }
        if width != MemWidth::B4 {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch32 LoadPair width {width:?}"),
            });
        }
        if dst1 == dst2 {
            return Err(LowerError::InvalidOperand {
                op: "AArch32 LoadPair".into(),
                operand: "dst1 and dst2 must be distinct".into(),
            });
        }
        if matches!(addr, Address::Absolute(_)) {
            return Err(LowerError::UnsupportedOp {
                op: "AArch32 absolute LoadPair".into(),
            });
        }

        // Compute base address into ADDR; optionally enforce 4-byte MemA alignment.
        self.load_addr_w32(addr, ADDR)?;
        if self.require_word_aligned_pairs {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_test_ri(ADDR, 3, OpWidth::W32);
            }
            let aligned = self.emit_jcc_placeholder(X86Cond::E);
            self.emit_exit_to_guest_addr(guest_pc);
            self.patch_rel32_to_current(aligned)?;
        }

        // Save addr across first call on 16-byte stack frame: [RSP]=addr, [RSP+8]=val1.
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sub_ri(PhysReg::Rsp, 16, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rsp, 0, ADDR, OpWidth::W64);
        }
        self.emit_checked_load(guest_pc, 4, false)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(PhysReg::Rsp, 8, ACC, OpWidth::W64);
            e.emit_mov_rm(ADDR, PhysReg::Rsp, 0, OpWidth::W32);
            e.emit_add_ri(ADDR, 4, OpWidth::W32); // wraps modulo 2^32
        }
        self.emit_checked_load(guest_pc, 4, false)?;
        // Both words succeeded: commit dst2, then dst1.
        self.store_reg_w32(dst2, ACC)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(ACC, PhysReg::Rsp, 8, OpWidth::W32);
            e.emit_add_ri(PhysReg::Rsp, 16, OpWidth::W64);
        }
        self.store_reg_w32(dst1, ACC)
    }

    pub(super) fn lower_store_pair(
        &mut self,
        guest_pc: u64,
        src1: VReg,
        src2: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        if !self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "AArch32 StorePair requires mem_helpers".into(),
            });
        }
        if width != MemWidth::B4 {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch32 StorePair width {width:?}"),
            });
        }
        if matches!(addr, Address::Absolute(_)) {
            return Err(LowerError::UnsupportedOp {
                op: "AArch32 absolute StorePair".into(),
            });
        }

        self.load_addr_w32(addr, ADDR)?;
        if self.require_word_aligned_pairs {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_test_ri(ADDR, 3, OpWidth::W32);
            }
            let aligned = self.emit_jcc_placeholder(X86Cond::E);
            self.emit_exit_to_guest_addr(guest_pc);
            self.patch_rel32_to_current(aligned)?;
        }

        // Save addr and src2 on stack before first store helper call.
        self.load_vreg_w32(src2, B0)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sub_ri(PhysReg::Rsp, 16, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rsp, 0, ADDR, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rsp, 8, B0, OpWidth::W64);
        }
        self.load_vreg_w32(src1, HI)?;
        self.emit_checked_store(guest_pc, 4)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(ADDR, PhysReg::Rsp, 0, OpWidth::W32);
            e.emit_add_ri(ADDR, 4, OpWidth::W32); // wraps modulo 2^32
            e.emit_mov_rm(HI, PhysReg::Rsp, 8, OpWidth::W32);
            e.emit_add_ri(PhysReg::Rsp, 16, OpWidth::W64);
        }
        self.emit_checked_store(guest_pc, 4)
    }
}
