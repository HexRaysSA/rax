//! Inline form of `CMPXCHG8B` and `CMPXCHG16B`.

use super::super::{X86_64Lowerer, X86Emitter};
use super::fast_tlb::host_supports_lahf_lm;
use crate::LowerError;
use crate::regalloc::PhysReg;
use rax_smir::ir::types::{Address, DispSize, OpWidth};

impl X86_64Lowerer {
    /// Perform the instruction on the host address of the inline TLB. Returns
    /// the `rel32` field of the jump behind the instruction, or nothing if there
    /// is no inline form. The code of a miss follows, with all registers and
    /// flags as they were.
    ///
    /// Every host of the x86-64-v3 baseline has `CMPXCHG16B`. A misaligned
    /// address misses. It raises `#GP(0)` for 16 bytes, and the helper performs
    /// the access to 8 bytes under a lock of the emulator, which an instruction
    /// of the host does not observe.
    pub(in super::super) fn emit_inline_compare_exchange_pair(
        &mut self,
        addr: &Address,
        wide: bool,
    ) -> Result<Option<usize>, LowerError> {
        if !self.in_lower_function {
            return Ok(None);
        }
        let Some(fast_addr) = self.classify_fast_tlb_addr(addr) else {
            return Ok(None);
        };
        let size = if wide { 16 } else { 8 };
        let use_lahf = host_supports_lahf_lm();
        let miss = self.emit_fast_tlb_probe(fast_addr, false, size, size, 0, use_lahf);

        // RSI is the host address. RDX, RCX and RBX hold their guest values, and
        // the instruction changes no flag except ZF.
        let (rax, rsp, rsi) = (PhysReg::Rax, PhysReg::Rsp, PhysReg::Rsi);
        self.emit_restore_status_flags(use_lahf);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(rax, rsp, 16, OpWidth::W64);
        emitter.emit_lock_prefix();
        if wide {
            emitter.emit_cmpxchg16b_disp(rsi, 0, DispSize::Auto);
        } else {
            emitter.code.emit_bytes(&[0x0F, 0xC7, 0x0E]); // cmpxchg8b [rsi]
        }
        emitter.emit_pop(PhysReg::Rdi);
        emitter.emit_pop(rsi);
        emitter.emit_lea(rsp, rsp, 8);
        self.code.emit_u8(0xE9); // jmp .done
        let done = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(miss)?;
        self.emit_fast_tlb_slow_restore(use_lahf);
        Ok(Some(done))
    }
}
