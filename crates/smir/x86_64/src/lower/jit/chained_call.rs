//! Guest CALLs that end the region.
//!
//! The CALL stores its return address and leaves the region at its target, like
//! a jump. The callee runs in its own region. The caller has another entry
//! behind every such CALL, where it continues after the RET of the callee.

use std::collections::HashMap;

use super::super::{X86_64Lowerer, X86Emitter};
use super::memory_address::make_x86_stack_address;
use crate::regalloc::PhysReg;
use crate::{LowerError, RelocKind};
use rax_smir::ir::types::{BlockId, GuestAddr, MemWidth, OpWidth, SignExtend, VReg};
use rax_smir::ir::{CallTarget, SmirFunction, Terminator, X86LiftMode};

/// Bytes on the host stack that hold the target of a memory-indirect CALL.
pub(super) const HELD_TARGET_BYTES: i32 = 16;

/// Whether the blocks of `func` outside `exits` exchange values through guest
/// registers and guest memory only. The region can then leave at each of its
/// CALLs and continue behind it with another stack frame.
pub fn x86_calls_can_end_region(func: &SmirFunction, exits: &HashMap<BlockId, u64>) -> bool {
    let mut owners = HashMap::new();
    let mut is_local = |register: VReg, block: BlockId| match register {
        VReg::Virtual(id) => *owners.entry(id).or_insert(block) == block,
        _ => true,
    };
    func.blocks
        .iter()
        .filter(|block| !exits.contains_key(&block.id))
        .all(|block| {
            block.phis.is_empty()
                && block.ops.iter().all(|op| {
                    let registers = op.kind.dests().into_iter().chain(op.kind.source_vregs());
                    registers
                        .into_iter()
                        .all(|register| is_local(register, block.id))
                })
        })
}

impl X86_64Lowerer {
    /// End the region at every guest CALL instead of running the callee through
    /// a helper. Takes effect together with
    /// [`set_call_helpers`](Self::set_call_helpers), and requires
    /// [`x86_calls_can_end_region`].
    pub fn set_chained_calls(&mut self, on: bool) {
        self.chained_calls = on;
    }

    /// Guest PC and code offset of the entries behind the CALLs of the last
    /// lowered function.
    pub fn continuation_entries(&self) -> &[(GuestAddr, usize)] {
        &self.continuation_entries
    }

    /// Return address of a CALL that continues in `continuation`.
    pub(super) fn call_return_pc(&self, continuation: BlockId) -> Result<GuestAddr, LowerError> {
        self.block_guest_pcs
            .get(&continuation)
            .copied()
            .ok_or_else(|| LowerError::UnsupportedOp {
                op: "jit-call: continuation guest_pc unknown".to_string(),
            })
    }

    /// Read the target of a memory-indirect CALL through the guest MMU, before
    /// the CALL stores its return address. The target is then the lower word of
    /// [`HELD_TARGET_BYTES`] on the host stack. A fault releases them and leaves
    /// the region at `call_pc`. Returns whether the CALL has such a target.
    pub(super) fn emit_memory_call_target(
        &mut self,
        target: &CallTarget,
        call_pc: GuestAddr,
    ) -> Result<bool, LowerError> {
        let width = match self.x86_lift_mode() {
            X86LiftMode::Mode64 => MemWidth::B8,
            X86LiftMode::Mode32 | X86LiftMode::Mode16 => MemWidth::B4,
        };
        let (addr, addr32) = match target {
            CallTarget::IndirectMem(addr)
                if self.mem_helpers && addr.is_x86_state_backed_shape() =>
            {
                (addr, false)
            }
            // The offset is evaluated modulo 2^32 before an FS or GS base is
            // added.
            CallTarget::X86IndirectMemAddr32(addr)
                if self.mem_helpers && addr.is_x86_addr32_state_backed_shape() =>
            {
                (addr, true)
            }
            CallTarget::GuestAddr(_) | CallTarget::Indirect(_) => return Ok(false),
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("jit-call target {target:?}"),
                });
            }
        };
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -HELD_TARGET_BYTES);
        let emit = if addr32 {
            Self::emit_jit_mem_op_addr32
        } else {
            Self::emit_jit_mem_op
        };
        // The two pushes of the access lie between its stack pointer and the
        // held target.
        emit(
            self,
            call_pc,
            true,
            None,
            Some(16),
            None,
            None,
            None,
            addr,
            width,
            SignExtend::Zero,
            HELD_TARGET_BYTES,
        )?;
        Ok(true)
    }

    /// Lower the CALL at `call_pc` as the end of the region.
    ///
    /// The target is read and checked first, then the return address is stored,
    /// and only then RSP changes. A fault of either access and a target that
    /// raises #GP leave the region at `call_pc` with every guest register as it
    /// was.
    pub(crate) fn emit_jit_chained_call(
        &mut self,
        target: &CallTarget,
        continuation: BlockId,
        call_pc: GuestAddr,
    ) -> Result<(), LowerError> {
        let return_pc = self.call_return_pc(continuation)?;
        let wide = self.x86_lift_mode() == X86LiftMode::Mode64;
        let (width, stack_width) = if wide {
            (MemWidth::B8, OpWidth::W64)
        } else if self.x86_stack16 {
            (MemWidth::B4, OpWidth::W16)
        } else {
            (MemWidth::B4, OpWidth::W32)
        };
        if self.has_stack_links(width, stack_width) {
            let CallTarget::GuestAddr(target) = *target else {
                return self.emit_indirect_call_link(target, return_pc, call_pc);
            };
            let pin = self.take_transfer_pin();
            if !self.emit_local_call(target, return_pc, width.bytes() as u8, pin) {
                self.emit_call_link(target, return_pc, call_pc, pin);
            }
            return Ok(());
        }
        let size = width.bytes() as i32;
        let held = if self.emit_memory_call_target(target, call_pc)? {
            HELD_TARGET_BYTES
        } else {
            0
        };

        if !matches!(target, CallTarget::GuestAddr(_)) {
            self.save_near_control_scratch();
            self.emit_load_call_target(target)?;
            self.emit_check_near_target(call_pc, held)?;
        }

        let slot = make_x86_stack_address(stack_width, self.x86_segmented, i64::from(-size));
        self.emit_jit_mem_op(
            call_pc,
            false,
            None,
            None,
            None,
            Some(return_pc as i64),
            None,
            &slot,
            width,
            SignExtend::Zero,
            held,
        )?;

        self.save_near_control_scratch();
        self.emit_load_call_target(target)?;
        self.emit_adjust_guest_rsp(stack_width, -size);
        self.emit_leave_at_near_target(held);
        Ok(())
    }

    /// Load the state pointer into RAX and the target of a CALL into RDX. The
    /// near control scratch is on the stack, with a held target above it.
    fn emit_load_call_target(&mut self, target: &CallTarget) -> Result<(), LowerError> {
        self.emit_load_state_ptr_rax();
        match target {
            CallTarget::GuestAddr(address) => self.emit_movabs(PhysReg::Rdx.encoding(), *address),
            CallTarget::Indirect(register) => {
                self.emit_load_near_target_register(*register)?;
                if self.x86_lift_mode() != X86LiftMode::Mode64 {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_mov_rr(PhysReg::Rdx, PhysReg::Rdx, OpWidth::W32);
                }
            }
            _ => self.emit_load_held_near_target(),
        }
        Ok(())
    }

    /// Emit an entry for every guest PC behind a CALL. It allocates the frame
    /// of the region and continues in the block at this PC. Returns the
    /// positions of the frame sizes.
    pub(in super::super) fn emit_continuation_entries(
        &mut self,
        func: &SmirFunction,
    ) -> Result<Vec<usize>, LowerError> {
        self.continuation_entries.clear();
        let mut frames = Vec::new();
        if !self.chained_calls {
            return Ok(frames);
        }
        for block in &func.blocks {
            let Terminator::Call { continuation, .. } = block.terminator else {
                continue;
            };
            let resumes = !self.native_exits.contains_key(&block.id)
                && !self.native_exits.contains_key(&continuation);
            let return_pc = self.call_return_pc(continuation)?;
            let known = self
                .continuation_entries
                .iter()
                .any(|&(pc, _)| pc == return_pc);
            if !resumes || known {
                continue;
            }
            self.continuation_entries
                .push((return_pc, self.code.position()));
            frames.push(self.emit_region_prologue());
            if self.has_links() && !self.parked_entries.contains(&continuation) {
                self.begin_parked_code();
                self.emit_unpark_flags();
            }
            self.code.emit_u8(0xE9); // jmp .continuation
            let field = self.code.position();
            self.code.emit_u32(0);
            self.pending_jumps
                .push((field, continuation, RelocKind::PcRel32));
        }
        Ok(frames)
    }
}
