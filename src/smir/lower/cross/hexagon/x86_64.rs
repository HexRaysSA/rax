//! System V AMD64 leaf. RDI holds the frame. Only RAX, RCX, RDX, R8 and
//! flags are clobbered. No stack adjustment or host feature above baseline.
use super::*;
use crate::smir::lower::regalloc::PhysReg::{self, R8, Rax, Rcx, Rdi, Rdx};
use crate::smir::lower::x86_64::X86Cond;
pub(super) use crate::smir::lower::x86_64::X86Emitter as Emitter;
use OpWidth::{W32, W64};

fn scratch(reg: Reg) -> PhysReg {
    match reg {
        A => Rax,
        B => Rcx,
        C => Rdx,
    }
}

impl Host for Emitter<'_> {
    fn load(&mut self, reg: Reg, cell: usize) {
        self.emit_mov_rm(scratch(reg), Rdi, (cell * 8) as i32, W64);
    }
    fn store(&mut self, cell: usize, reg: Reg) {
        self.emit_mov_mr(Rdi, (cell * 8) as i32, scratch(reg), W64);
    }
    fn immediate(&mut self, reg: Reg, value: u64) {
        self.emit_mov_ri(
            scratch(reg),
            value as i64,
            if value <= u32::MAX as u64 { W32 } else { W64 },
        );
    }
    fn copy(&mut self, dst: Reg, src: Reg, width: OpWidth) {
        self.emit_mov_rr(scratch(dst), scratch(src), width);
    }
    fn binary(&mut self, op: Binary, w: OpWidth) {
        match op {
            Add => self.emit_add_rr(Rax, Rcx, w),
            Sub => self.emit_sub_rr(Rax, Rcx, w),
            And => self.emit_and_rr(Rax, Rcx, w),
            Or => self.emit_or_rr(Rax, Rcx, w),
            Xor => self.emit_xor_rr(Rax, Rcx, w),
            Mul => self.emit_imul_rr(Rax, Rcx, w),
            Shl => self.emit_shl_cl(Rax, w),
            Shr => self.emit_shr_cl(Rax, w),
            Sar => self.emit_sar_cl(Rax, w),
            Rol => self.emit_rol_cl(Rax, w),
            Ror => self.emit_ror_cl(Rax, w),
        }
    }
    fn compare(&mut self, cond: Condition, w: OpWidth) -> Option<()> {
        self.emit_cmp_rr(Rax, Rcx, w);
        self.emit_setcc(X86Cond::from_condition(cond), Rax);
        self.emit_movzx(Rax, Rax, OpWidth::W8, W32);
        Some(())
    }
    fn select(&mut self) {
        self.emit_test_rr(Rdx, Rdx, W64);
        self.emit_cmovcc(X86Cond::E, Rax, Rcx, W64);
    }
    fn count_zeros(&mut self, leading: bool, width: OpWidth) {
        // BSF/BSR leave the destination undefined on zero. Replace it
        // using ZF before consuming any result. BSR returns an index, so
        // flip its low 5 or 6 bits to obtain the leading-zero count.
        let bits = i64::from(width.bits());
        self.emit_mov_ri(Rcx, if leading { 2 * bits - 1 } else { bits }, W32);
        if leading {
            self.emit_bsr(Rax, Rax, width);
        } else {
            self.emit_bsf(Rax, Rax, width);
        }
        self.emit_cmovcc(X86Cond::E, Rax, Rcx, width);
        if leading {
            self.emit_xor_ri(Rax, bits - 1, width);
        }
    }

    fn byte_reverse(&mut self, width: OpWidth) {
        self.emit_bswap(Rax, width);
    }

    fn cabac_row(&mut self) {
        self.emit_and_ri(Rax, 63, W32);
        self.emit_mov_rm_sib(Rax, Some(Rdi), Rax, 8, (FIRST_TEMP * 8) as i32, W64);
    }

    fn indexed_chunk(&mut self, base: usize) {
        self.emit_and_ri(Rax, 15, W32);
        self.emit_mov_rm_sib(Rax, Some(Rdi), Rax, 8, (base * 8) as i32, W64);
    }

    fn load_bin(&mut self, bins: vectors::Bins) {
        self.emit_and_ri(Rax, 511, W32);
        self.emit_mov_rm_sib(Rax, Some(Rdi), Rax, 8, (bins.base() * 8) as i32, W64);
    }

    fn store_bin(&mut self, bins: vectors::Bins) {
        self.emit_and_ri(Rcx, 511, W32);
        self.emit_mov_mr_sib(Some(Rdi), Rcx, 8, (bins.base() * 8) as i32, Rax, W64);
    }

    fn begin_chunks(&mut self) -> usize {
        self.emit_xor_rr(R8, R8, W32);
        self.position()
    }
    fn chunk_index(&mut self, reg: Reg) {
        self.emit_mov_rr(scratch(reg), R8, W64);
    }
    fn load_chunk(&mut self, reg: Reg, base: usize) {
        self.emit_mov_rm_sib(scratch(reg), Some(Rdi), R8, 8, (base * 8) as i32, W64);
    }
    fn store_chunk(&mut self, base: usize, reg: Reg) {
        self.emit_mov_mr_sib(Some(Rdi), R8, 8, (base * 8) as i32, scratch(reg), W64);
    }
    fn end_chunks(&mut self, start: usize, count: usize) -> Option<()> {
        self.emit_add_ri(R8, 1, W64);
        self.emit_cmp_ri(R8, count as i64, W64);
        // JB rel32 is six bytes. The displacement is from its end.
        let distance = self.position().checked_add(6)?.checked_sub(start)?;
        self.emit_jcc_rel32(X86Cond::B, -i32::try_from(distance).ok()?);
        Some(())
    }

    fn fence(&mut self) {
        self.emit_mfence();
    }

    fn finish(&mut self) -> usize {
        self.emit_ret();
        self.position()
    }
}
