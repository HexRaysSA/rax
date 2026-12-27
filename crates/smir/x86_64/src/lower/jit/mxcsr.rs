//! LDMXCSR and STMXCSR on a page of the inline TLB.

use super::super::{X86_64Lowerer, X86Cond, X86Emitter};
use super::fast_tlb::host_supports_lahf_lm;
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_GUEST_CR0_OFFSET, X86_GUEST_MXCSR_OFFSET};
use rax_model_x86_64::MXCSR_SUPPORTED_MASK;
use rax_smir::ir::types::{Address, DispSize, OpWidth};

const CR0_TS: i64 = 1 << 3;
/// Exception masks of MXCSR.
pub(in super::super) const MXCSR_EXCEPTION_MASKS: u32 = 0x3F << 7;

/// Transfer between MXCSR and guest memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum MxcsrTransfer {
    Store,
    /// The masks of the exceptions have to stay as they are, because the other
    /// regions depend on them.
    Load,
    /// All exceptions have to be masked before and behind the load.
    LoadMasked,
}

impl X86_64Lowerer {
    /// Complete the instruction without a helper call, unless it misses the TLB,
    /// CR0.TS is set, or the value of a load needs more than a transfer. The
    /// general code has to follow, with all registers and flags as in front of
    /// the instruction. Returns the `rel32` field of the jump over it, or `None`
    /// without code.
    pub(in super::super) fn emit_inline_mxcsr_transfer(
        &mut self,
        addr: &Address,
        transfer: MxcsrTransfer,
    ) -> Result<Option<usize>, LowerError> {
        let Some(address) = self.classify_fast_tlb_addr(addr) else {
            return Ok(None);
        };
        let (rax, rsi, rdi) = (PhysReg::Rax, PhysReg::Rsi, PhysReg::Rdi);
        let is_load = transfer != MxcsrTransfer::Store;
        // The host has the guest MXCSR in a region with vector registers.
        let is_live = self.preserve_vector_mem_helpers;
        let use_lahf = host_supports_lahf_lm();
        let miss = self.emit_fast_tlb_probe(address, is_load, 4, 1, 0, use_lahf);
        let mut refusals = vec![miss];
        self.emit_load_state_ptr_rdi();
        X86Emitter::new(&mut self.code).emit_test_mi_disp(
            rdi,
            X86_GUEST_CR0_OFFSET,
            DispSize::Auto,
            CR0_TS,
            OpWidth::W32,
        );
        refusals.push(self.emit_jcc_placeholder(X86Cond::Ne));
        if is_load {
            X86Emitter::new(&mut self.code).emit_mov_rm(rax, rsi, 0, OpWidth::W32);
            self.code.emit_u8(0xA9); // test eax, imm32
            self.code.emit_u32(!MXCSR_SUPPORTED_MASK);
            refusals.push(self.emit_jcc_placeholder(X86Cond::Ne));
            self.code.emit_bytes(&[0x89, 0xC6]); // mov esi, eax
            if transfer == MxcsrTransfer::LoadMasked {
                self.code.emit_bytes(&[0xF7, 0xD6]); // not esi
            } else {
                self.code.emit_bytes(&[0x33, 0xB7]); // xor esi, [rdi + disp32]
                self.code.emit_i32(X86_GUEST_MXCSR_OFFSET);
            }
            self.code.emit_bytes(&[0xF7, 0xC6]); // test esi, imm32
            self.code.emit_u32(MXCSR_EXCEPTION_MASKS);
            refusals.push(self.emit_jcc_placeholder(X86Cond::Ne));
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_mr(rdi, X86_GUEST_MXCSR_OFFSET, rax, OpWidth::W32);
            if is_live {
                self.code.emit_bytes(&[0x0F, 0xAE, 0x97]); // ldmxcsr [rdi + disp32]
                self.code.emit_i32(X86_GUEST_MXCSR_OFFSET);
            }
        } else if is_live {
            self.code.emit_bytes(&[0x0F, 0xAE, 0x1E]); // stmxcsr [rsi]
        } else {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(rax, rdi, X86_GUEST_MXCSR_OFFSET, OpWidth::W32);
            emitter.emit_mov_mr(rsi, 0, rax, OpWidth::W32);
        }
        self.emit_fast_tlb_release(use_lahf);
        self.code.emit_u8(0xE9); // jmp .done
        let done = self.code.position();
        self.code.emit_u32(0);
        for refusal in refusals {
            self.patch_rel32_to_current(refusal)?;
        }
        self.emit_fast_tlb_slow_restore(use_lahf);
        Ok(Some(done))
    }
}
