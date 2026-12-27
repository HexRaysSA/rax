//! Inline form of `CMPccXADD`.

use super::super::{X86_64Lowerer, X86Cond, X86Emitter};
use super::fast_tlb::host_supports_lahf_lm;
use crate::admission::X86JitCmpccxadd;
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_GUEST_APX_ENABLED_OFFSET};
use rax_smir::ir::types::{DispSize, OpWidth};

impl X86_64Lowerer {
    /// Perform the instruction on the host address of the inline TLB. Returns
    /// the `rel32` field of the jump behind the instruction, or nothing if there
    /// is no inline form. The code of a miss follows, with all registers and
    /// flags as they were.
    ///
    /// A misaligned address misses. It raises `#GP(0)` or `#SS(0)` in the form
    /// with an EVEX prefix, and can raise `#AC(0)` in the one with a VEX prefix.
    pub(in super::super) fn emit_inline_cmpccxadd(
        &mut self,
        sequence: &X86JitCmpccxadd<'_>,
    ) -> Result<Option<usize>, LowerError> {
        if !self.in_lower_function {
            return Ok(None);
        }
        let Some(fast_addr) = self.classify_fast_tlb_addr(sequence.addr) else {
            return Ok(None);
        };
        let encoding = &sequence.encoding;
        let size = encoding.width.bytes() as i32;
        let width = if size == 4 {
            OpWidth::W32
        } else {
            OpWidth::W64
        };
        let use_lahf = host_supports_lahf_lm();
        let miss = self.emit_fast_tlb_probe(fast_addr, false, size, size, 0, use_lahf);

        let (rax, rcx, rdx) = (PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx);
        let (rsp, rsi, rdi) = (PhysReg::Rsp, PhysReg::Rsi, PhysReg::Rdi);
        self.emit_load_state_ptr_rdi();
        let disabled = if sequence.requires_apx {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(rax, rdi, X86_GUEST_APX_ENABLED_OFFSET, OpWidth::W64);
            emitter.emit_test_rr(rax, rax, OpWidth::W64);
            Some(self.emit_jcc_placeholder(X86Cond::E))
        } else {
            None
        };

        // RCX is the comparison operand and RDX the addend. Either can be the
        // guest value of the other one.
        self.emit_fast_tlb_read_guest_gpr(rax, encoding.add, rdi);
        self.emit_fast_tlb_read_guest_gpr(rdi, encoding.cmp, rdi);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(rcx);
        emitter.emit_push(rdx);
        emitter.emit_mov_rr(rcx, rdi, OpWidth::W64);
        emitter.emit_mov_rr(rdx, rax, OpWidth::W64);

        // The instruction writes the operand under a lock in any case. If the
        // condition is false, it writes the previous value (Intel SDM Vol. 2A,
        // CMPccXADD). A failed exchange leaves the current one in RAX.
        emitter.emit_mov_rm(rax, rsi, 0, width);
        let retry = self.code.position();
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_cmp_rr(rax, rcx, width);
        emitter.emit_lea_sib(rdi, Some(rax), rdx, 1, 0);
        // cmovcc rdi, rax with the inverted condition
        emitter
            .code
            .emit_bytes(&[0x48, 0x0F, 0x40 | (encoding.condition_code ^ 1), 0xF8]);
        emitter.emit_lock_prefix();
        emitter.emit_cmpxchg_mr_disp(rsi, 0, DispSize::Auto, rdi, width);
        self.emit_jump_back(&[0x0F, 0x85], retry)?; // jnz

        // Nothing behind the comparison changes a flag.
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_cmp_rr(rax, rcx, width);
        emitter.emit_pop(rdx);
        emitter.emit_pop(rcx);
        self.emit_load_state_ptr_rdi();
        self.emit_fast_tlb_write_guest_gpr(encoding.cmp, rax, rdi);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_lea(rsp, rsp, 8);
        emitter.emit_pop(rdi);
        emitter.emit_pop(rsi);
        emitter.emit_pop(rax);
        self.code.emit_u8(0xE9); // jmp done
        let done = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(miss)?;
        if let Some(disabled) = disabled {
            self.patch_rel32_to_current(disabled)?;
        }
        self.emit_fast_tlb_slow_restore(use_lahf);
        Ok(Some(done))
    }
}
