//! Fault-precise guest CALL lowering for the lift-through-calls JIT path.

use super::super::*;
use super::callout::{GuestCall, GuestCallTarget};
use super::chained_call::HELD_TARGET_BYTES;
use super::shared::SharedCode;

/// Validate the exact terminal encoding of a near CALL.
///
/// The callout ABI pushes 8 bytes in 64-bit code and 4 bytes otherwise. The
/// lifter emits `Terminator::Call` for those widths only: a 64-bit code segment
/// forces 64 bits for every near CALL, also under a `0x66` prefix (Intel SDM
/// Vol. 1 §6.4.7), and calls with a 16-bit operand size lift to explicit stack
/// operations. Malformed provenance fails closed.
fn jit_call_instruction_is_near_call(instruction: &X86InstructionBytes) -> bool {
    let bytes = instruction.as_slice();
    let mut cursor = 0usize;
    let mut lock = false;
    loop {
        let Some(&byte) = bytes.get(cursor) else {
            return false;
        };
        match byte {
            0xF0 => {
                lock = true;
                cursor += 1;
            }
            0x66 | 0xF2 | 0xF3 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 | 0x67 | 0x40..=0x4F => {
                cursor += 1;
            }
            // APX REX2 is a two-byte prefix. Skip its already-decoded payload
            // rather than interpreting payload bits as another prefix/opcode.
            0xD5 => {
                if bytes.get(cursor + 1).is_none() {
                    return false;
                }
                cursor += 2;
            }
            _ => break,
        }
    }
    if lock {
        return false;
    }
    match bytes.get(cursor..).unwrap_or_default() {
        [0xE8, _, _, _, _, ..] => true,
        [0xFF, modrm, ..] => (modrm >> 3) & 7 == 2,
        _ => false,
    }
}

impl X86_64Lowerer {
    /// Recover the guest PC of the terminal CALL from exact instruction
    /// provenance. The continuation is its architectural return address, so
    /// only the instruction ending at that PC is a valid call site.
    pub(crate) fn jit_call_site_pc(
        &self,
        source: BlockId,
        continuation: BlockId,
    ) -> Result<GuestAddr, LowerError> {
        let return_pc = self.call_return_pc(continuation)?;
        let mut candidates =
            self.x86_instruction_bytes
                .iter()
                .filter_map(|(&(block, pc), instruction)| {
                    (block == source
                        && pc.checked_add(instruction.as_slice().len() as u64) == Some(return_pc))
                    .then_some((pc, instruction))
                });
        let (call_pc, instruction) =
            candidates.next().ok_or_else(|| LowerError::UnsupportedOp {
                op: format!(
                    "jit-call: no instruction in {source:?} ends at continuation {return_pc:#x}"
                ),
            })?;
        if candidates.next().is_some() {
            return Err(LowerError::UnsupportedOp {
                op: format!(
                    "jit-call: ambiguous instruction provenance in {source:?} at continuation {return_pc:#x}"
                ),
            });
        }
        if !jit_call_instruction_is_near_call(instruction) {
            return Err(LowerError::UnsupportedOp {
                op: format!("jit-call: unsupported terminal encoding at {call_pc:#x}"),
            });
        }
        Ok(call_pc)
    }

    /// Lower a guest `CALL` as a runtime call-out (lift-through-calls). Spills
    /// all guest registers and RFLAGS to `GuestRegs`, then calls `call_fn` with
    /// `(gr_ptr, target_pc, return_pc, call_pc)`. The helper runs the callee in
    /// the interpreter until it returns to `return_pc`.
    ///
    /// A memory-indirect target is read through the guest MMU before the CALL's
    /// stack push. The 8-byte target is held in a fixed 16-byte host-stack slot;
    /// a target-read fault exits at `call_pc` without changing guest RSP. On a
    /// clean target read, the regular callout helper performs the architectural
    /// return-address push and can independently deopt a stack fault at the same
    /// instruction boundary.
    pub(crate) fn emit_jit_call_op(
        &mut self,
        target: &CallTarget,
        continuation: BlockId,
        call_pc: GuestAddr,
    ) -> Result<(), LowerError> {
        let return_pc = self.call_return_pc(continuation)?;

        enum TargetSource {
            Direct(u64),
            Reg(u8),
            Stack,
        }

        let held = self.emit_memory_call_target(target, call_pc)?;
        let (target_source, caller_stack_bytes) = match target {
            CallTarget::GuestAddr(address) => (TargetSource::Direct(*address), 0),
            CallTarget::Indirect(reg) => (TargetSource::Reg(self.jit_arch_enc(*reg)?), 0),
            _ => {
                debug_assert!(held, "every other target is in memory");
                (TargetSource::Stack, HELD_TARGET_BYTES)
            }
        };

        let shared_target = match target_source {
            TargetSource::Direct(address) => (address >> 32 == return_pc >> 32)
                .then_some((GuestCallTarget::Direct, address as u32)),
            TargetSource::Reg(register) => Some((GuestCallTarget::Register, register.into())),
            TargetSource::Stack => Some((GuestCallTarget::Stack, 0)),
        };
        if let Some((target, operand)) = shared_target
            && self.try_emit_shared_guest_call(&GuestCall {
                target,
                operand,
                return_pc,
                call_pc,
                continuation,
            })?
        {
            return Ok(());
        }

        // --- spill: push rax; rax=state ptr; pushfq; spill GPRs + RAX ---
        self.code.emit_u8(0x50);
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x8B);
        self.code.emit_u8(0x45);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8);
        self.code.emit_u8(0x9C);
        self.emit_spill_legacy_gprs_to_state_from_rax(8);
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x8B);
        self.code.emit_u8(0x0C);
        self.code.emit_u8(0x24);
        self.emit_struct_mov(PhysReg::Rax, 1, X86_GUEST_RFLAGS_OFFSET, true);
        self.publish_retirement_for_helper(PhysReg::Rax);

        self.emit_helper_call_state(PhysReg::Rax, true, self.preserve_vector_call_helpers);

        // SysV args: RDI=GuestRegs, RSI=target, RDX=return PC, RCX=call PC.
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x89);
        self.code.emit_u8(0xC7);
        match target_source {
            TargetSource::Direct(address) => self.emit_movabs(6, address),
            TargetSource::Reg(enc) => {
                self.emit_struct_mov(PhysReg::Rax, 6, (enc as i32) * 8, false)
            }
            TargetSource::Stack => {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_rm(PhysReg::Rsi, PhysReg::Rsp, 16, OpWidth::W64);
            }
        }
        self.emit_movabs(2, return_pc);
        self.emit_movabs(1, call_pc);

        self.emit_host_c_helper_call(X86_GUEST_CALL_FN_OFFSET as u32);
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x8B);
        self.code.emit_u8(0x4D);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8);
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x85);
        self.code.emit_u8(0xC0);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x84);
        let jz_pos = self.code.position();
        self.code.emit_u32(0);

        // --- success: restore post-callee state and resume continuation ---
        let restore = SharedCode::RestoreState {
            vectors: self.preserve_vector_call_helpers,
        };
        self.emit_shared_call(restore);
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16 + caller_stack_bytes);
        }
        self.code.emit_u8(0xE9);
        let jmp_off = self.code.position();
        self.code.emit_u32(0);
        self.pending_jumps
            .push((jmp_off, continuation, RelocKind::PcRel32));

        // --- bailout: helper published exit_pc; restore and return ---
        let bail = self.code.position();
        self.code
            .patch_i32(jz_pos, (bail as i64 - (jz_pos as i64 + 4)) as i32);
        self.emit_shared_call(restore);
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16 + caller_stack_bytes);
        }
        self.emit_epilogue_with_ret(None);
        Ok(())
    }
}
