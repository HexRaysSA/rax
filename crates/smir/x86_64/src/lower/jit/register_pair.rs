//! `PUSH2` and `POP2` of APX.
//!
//! If the 16 bytes on the stack lie in a page of the inline TLB, native code
//! transfers both registers itself. The operand is aligned, so it lies in one
//! page, and none of its bytes can fault once the page has been found. A helper
//! runs all other cases behind the hot code. It refuses a misaligned stack and a
//! guest without APX, and the interpreter then raises the exception.

use super::super::{X86_64Lowerer, X86Cond, X86Emitter};
use super::fast_tlb::host_supports_lahf_lm;
use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_APX_ENABLED_OFFSET, X86_GUEST_PAIR_LOAD_FN_OFFSET,
    X86_GUEST_PAIR_STORE_FN_OFFSET, X86_STATE_PTR_AT_RBP,
};
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{Address, ArchReg, OpWidth, VReg, X86Reg};

const PAIR_BYTES: i32 = 16;
const RSP: u8 = 4;
const RBP: u8 = 5;
/// Offset of RSP in the guest state.
const RSP_SLOT: u8 = RSP * 8;

#[derive(Clone, Copy)]
struct RegisterPair {
    guest_pc: u64,
    is_load: bool,
    /// Number of the register of the lower eight bytes.
    low: u8,
    high: u8,
}

/// Code of an instruction whose stack is not in the inline TLB, emitted behind
/// the hot code of the function.
pub(in super::super) struct DeferredRegisterPair {
    jumps: [usize; 2],
    resume: usize,
    /// Completed instructions in front of the instruction that no code has
    /// counted.
    retired: i32,
    pair: RegisterPair,
}

/// Number of operations at `index` that only check the alignment of the stack
/// for the operations of a register pair behind them. The code of the pair does
/// that itself.
pub(super) fn pair_alignment_checks(ops: &[SmirOp], index: usize) -> usize {
    let stack = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let [check, next, ..] = ops.get(index..).unwrap_or_default() else {
        return 0;
    };
    let is_check = matches!(
        &check.kind,
        OpKind::X86CheckAlignment {
            addr: Address::Direct(base),
            alignment: 16,
        } if *base == stack
    );
    usize::from(is_check && check.guest_pc == next.guest_pc)
}

impl X86_64Lowerer {
    /// Pop or push two registers. `low` has the lower address.
    pub(crate) fn emit_jit_pair_op(
        &mut self,
        guest_pc: u64,
        is_load: bool,
        low: VReg,
        high: VReg,
    ) -> Result<(), LowerError> {
        let pair = RegisterPair {
            guest_pc,
            is_load,
            low: self.jit_arch_enc(low)?,
            high: self.jit_arch_enc(high)?,
        };
        if [pair.low, pair.high].contains(&RSP) || (is_load && pair.low == pair.high) {
            return Err(LowerError::InvalidOperand {
                op: if is_load { "APX POP2" } else { "APX PUSH2" }.to_string(),
                operand: "RSP operands and duplicate POP2 destinations are invalid".to_string(),
            });
        }
        if self.in_lower_function {
            self.emit_inline_register_pair(pair)
        } else {
            self.emit_register_pair_helper(pair)
        }
    }

    fn emit_inline_register_pair(&mut self, pair: RegisterPair) -> Result<(), LowerError> {
        let (rax, rsi, rdi) = (PhysReg::Rax, PhysReg::Rsi, PhysReg::Rdi);
        let RegisterPair { low, high, .. } = pair;
        let stack = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
        let address = if pair.is_load {
            Address::Direct(stack)
        } else {
            Address::base_off(stack, -i64::from(PAIR_BYTES))
        };
        let fast_addr =
            self.classify_fast_tlb_addr(&address)
                .ok_or_else(|| LowerError::InvalidOperand {
                    op: "register pair".to_string(),
                    operand: "stack address".to_string(),
                })?;
        let use_lahf = host_supports_lahf_lm();
        let is_load = pair.is_load;
        let miss =
            self.emit_fast_tlb_probe(fast_addr, is_load, PAIR_BYTES, PAIR_BYTES, 0, use_lahf);

        self.emit_load_state_ptr_rdi();
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(rax, rdi, X86_GUEST_APX_ENABLED_OFFSET, OpWidth::W64);
        emitter.emit_test_rr(rax, rax, OpWidth::W64);
        let disabled = self.emit_jcc_placeholder(X86Cond::E);

        if is_load {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(rax, rsi, 0, OpWidth::W64);
            emitter.emit_mov_rm(rsi, rsi, 8, OpWidth::W64);
            self.emit_fast_tlb_write_guest_gpr(low, rax, rdi);
            self.emit_fast_tlb_write_guest_gpr(high, rsi, rdi);
        } else {
            for (register, offset) in [(low, 0), (high, 8)] {
                self.emit_fast_tlb_read_guest_gpr(rax, register, rdi);
                X86Emitter::new(&mut self.code).emit_mov_mr(rsi, offset, rax, OpWidth::W64);
            }
        }
        // add or sub qword [rdi + RSP_SLOT], 16
        let modrm = if is_load { 0x47 } else { 0x6F };
        self.code
            .emit_bytes(&[0x48, 0x83, modrm, RSP_SLOT, PAIR_BYTES as u8]);
        self.emit_fast_tlb_release(use_lahf);

        self.deferred_register_pairs.push(DeferredRegisterPair {
            jumps: [miss, disabled],
            resume: self.code.position(),
            retired: self.unpublished_retirement,
            pair,
        });
        Ok(())
    }

    /// Emit the helper calls behind the hot code of the function.
    pub(in super::super) fn emit_deferred_register_pairs(&mut self) -> Result<(), LowerError> {
        for deferred in std::mem::take(&mut self.deferred_register_pairs) {
            for jump in deferred.jumps {
                self.patch_rel32_to_current(jump)?;
            }
            self.unpublished_retirement = deferred.retired;
            // The slot of parked flags keeps its value for the code behind the
            // instruction.
            self.begin_unparked_code();
            self.emit_fast_tlb_slow_restore(host_supports_lahf_lm());
            self.emit_register_pair_helper(deferred.pair)?;
            self.emit_jump_back(&[0xE9], deferred.resume)?; // jmp
        }
        self.unpublished_retirement = 0;
        Ok(())
    }

    /// Call the helper, which works on the registers in the state and completes
    /// the instruction or changes nothing.
    fn emit_register_pair_helper(&mut self, pair: RegisterPair) -> Result<(), LowerError> {
        let (rax, rcx, rdx) = (PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx);
        let (rsi, rdi, rbp) = (PhysReg::Rsi, PhysReg::Rdi, PhysReg::Rbp);
        self.emit_access_frame();
        self.emit_spill_legacy_gprs_to_state_from_rax(8);
        self.emit_helper_call_state(rax, true, self.preserve_vector_mem_helpers);

        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rr(rdi, rax, OpWidth::W64);
        emitter.emit_mov_ri(rsi, i64::from(pair.low), OpWidth::W32);
        emitter.emit_mov_ri(rdx, i64::from(pair.high), OpWidth::W32);
        self.emit_host_c_helper_call(if pair.is_load {
            X86_GUEST_PAIR_LOAD_FN_OFFSET as u32
        } else {
            X86_GUEST_PAIR_STORE_FN_OFFSET as u32
        });

        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(rcx, rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
        emitter.emit_test_rr(rax, rax, OpWidth::W64);
        let refused = self.emit_jcc_placeholder(X86Cond::E);

        self.emit_helper_call_state(rcx, false, self.preserve_vector_mem_helpers);
        if pair.is_load && [pair.low, pair.high].contains(&RBP) {
            self.emit_sync_saved_rbp_from_state(rcx);
        }
        self.emit_reload_all(rcx);
        self.code.emit_u8(0x9D); // popfq
        self.emit_flag_preserving_stack_pop8();
        self.code.emit_u8(0xE9); // jmp done
        let done = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(refused)?;
        self.emit_helper_call_state(rcx, false, self.preserve_vector_mem_helpers);
        self.emit_reload_all(rcx);
        self.code.emit_u8(0x9D); // popfq
        self.emit_flag_preserving_stack_pop8();
        self.emit_native_exit(pair.guest_pc);
        self.patch_rel32_to_current(done)
    }
}
