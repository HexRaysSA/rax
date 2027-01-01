//! Code that a region contains once and all of its uses share.
//!
//! The transfer of the guest registers around a helper call and the exit to the
//! run loop are the same at every place of a region. `lower_function` emits
//! each of them once behind the code of the region, and a use calls it or jumps
//! to it. Code outside `lower_function` contains the sequence itself.

use super::super::{X86_64Lowerer, X86Emitter};
use super::access_helper::AccessHelper;
use super::callout::GuestCallTarget;
use super::chain::Link;
use super::compact::CalledAccess;
use super::host_operand::HostTranslation;
use super::status_flags::AccessFlags;
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_GUEST_EXIT_PC_OFFSET, X86_STATE_PTR_AT_RBP};
use rax_smir::ir::ops::{X86X87ControlKind, X86X87DataKind};
use rax_smir::ir::types::{DispSize, OpWidth};

/// A sequence that does not depend on the place of its use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum SharedCode {
    /// Load the guest registers that live in host registers from the state in
    /// `base`.
    ReloadRegisters { base: PhysReg },
    /// Store the guest registers to the state in RAX. The guest RAX is the word
    /// at `saved_rax` above the stack pointer of the use.
    SpillRegisters { saved_rax: i32 },
    /// Store or load the vector and MMX registers around a helper call.
    HelperState {
        base: PhysReg,
        store: bool,
        vectors: bool,
    },
    /// Perform the access of a TLB probe that has missed through a memory
    /// helper. The frame of the probe is on the stack, and RSI holds the linear
    /// address. ZF is set if the helper has refused the access.
    Access(AccessHelper),
    /// The same for the scalar access of a [`SharedCode::Link`] or a
    /// [`SharedCode::LinkedCall`]. The guest vector and MMX registers are in the
    /// state, and the host has others.
    LinkAccess(AccessHelper),
    /// Perform a scalar access, with the probe. RSI holds the linear address and
    /// RDI the value of a store or, behind it, of a load. The guest RDI and RSI
    /// are on the stack. Everything else but the flags stays as it is.
    CalledAccess {
        helper: AccessHelper,
        flags: AccessFlags,
    },
    /// Replace a linear address with the host address of its element. Behind a
    /// miss of an instruction that writes the element, it returns to the place
    /// that the NOP behind the call names.
    HostAddress(HostTranslation),
    /// Replace the linear address of a probe that has missed with the address of
    /// a copy of the element.
    HostElement(HostTranslation),
    /// Write the copy of an element back. The stack has the guest value of
    /// `saved`.
    HostStore { saved: Option<PhysReg>, size: u8 },
    /// Use both pages of a vector operand that crosses into the next page (see
    /// `jit/page_crossings.rs`).
    OperandInTwoPages { is_load: bool, size: u8 },
    /// Run an x87 data instruction on the FPU of the host. The frame of a TLB
    /// probe is on the stack.
    X87 { kind: X86X87DataKind, st: u8 },
    /// Load or store a word of the x87 environment, with the same stack.
    X87Control { kind: X86X87ControlKind },
    /// Count this number of completed instructions.
    Retire { count: i32 },
    /// Let a loop that has reached its limit go on, if it may (see `edges.rs`).
    RaiseLoopLimit { pending: i32, keeps_flags: bool },
    /// Find out behind a helper whether the runtime has a request.
    LookForRequest,
    /// Store the vector registers of the region to the state, or load them, with
    /// MXCSR if this exchanges it.
    VectorFrame { store: bool, mxcsr: bool },
    /// Store MM0 to MM7 to the state, or load them.
    MmxFrame { store: bool },
    /// Calculate a fused operation whose operands the arithmetic of a host without
    /// FMA cannot process (see `split/sse/fused.rs`).
    FusedLanes,
    /// Load every register and the flags from the state in RCX, behind a helper
    /// that has changed the state.
    RestoreState { vectors: bool },
    /// Run a guest CALL through its helper and return to the site, which
    /// continues behind the CALL. The operands are on the stack. `high` is the
    /// high half of the return PC.
    GuestCall { target: GuestCallTarget, high: u32 },
    /// Leave the region behind a helper that has set the PC to resume at. RCX
    /// holds the state pointer.
    StateExit { vectors: bool },
    /// Continue in another region, or leave if none starts at the target (see
    /// `jit/chain.rs`).
    Link(Link),
    /// Store the return address of a CALL with operands of `size` bytes and
    /// continue as above. `checks` its target first, which raises #GP if it is not
    /// valid.
    LinkedCall { size: u8, checks: bool },
    /// Leave the region at a CALL or a RET whose access is refused.
    LinkRefused,
    /// Return from a [`SharedCode::Link`] to the entry trampoline.
    LinkLeave,
    /// Leave the region behind a refused [`SharedCode::CalledAccess`].
    CalledFault,
    /// Leave the region. EAX holds the low half of the guest PC to resume at,
    /// and the guest RAX is on the stack. The state does not count `retired`
    /// completed instructions yet. Another region can follow if it is `chained`.
    NativeExit {
        high: u32,
        retired: i32,
        chained: bool,
    },
    /// Leave the region behind a memory helper that has refused the access. EAX
    /// is as above, RCX holds the state pointer, and the stack holds the guest
    /// flags, a stale RAX and `cleanup` bytes of the use.
    HelperFault {
        high: u32,
        retired: i32,
        cleanup: i32,
    },
    /// Leave the region behind a refused [`SharedCode::Access`]. EAX is as
    /// above, and the stack holds the frame of the probe and `cleanup` bytes of
    /// the use.
    AccessFault {
        high: u32,
        retired: i32,
        cleanup: i32,
    },
}

impl SharedCode {
    /// Whether the use continues behind the sequence.
    fn returns(self) -> bool {
        !matches!(
            self,
            Self::NativeExit { .. }
                | Self::HelperFault { .. }
                | Self::AccessFault { .. }
                | Self::CalledFault
                | Self::Link(_)
                | Self::LinkedCall { .. }
                | Self::LinkRefused
                | Self::LinkLeave
                | Self::StateExit { .. }
        )
    }
}

/// The places of a region that use shared code.
#[derive(Default)]
pub(in super::super) struct SharedCodeUses {
    /// Position of the `rel32` field of a call or jump, with its target.
    uses: Vec<(usize, SharedCode)>,
    /// Calls of the shared probe, in the order of the table.
    pub(super) accesses: Vec<CalledAccess>,
    /// Position of the `rel32` field that refers to the table.
    pub(super) table_field: Option<usize>,
}

impl X86_64Lowerer {
    /// Collect the uses of shared code from here on.
    pub(in super::super) fn begin_shared_code(&mut self) {
        #[cfg(test)]
        if self.inline_shared_code {
            return;
        }
        self.shared_code = Some(SharedCodeUses::default());
    }

    /// Whether every use contains its code.
    #[cfg(test)]
    pub(crate) fn set_inline_shared_code(&mut self, on: bool) {
        self.inline_shared_code = on;
    }

    /// Execute `code` at this place. It returns with the stack as it was, and
    /// neither the call nor the return changes a flag.
    pub(in super::super) fn emit_shared_call(&mut self, code: SharedCode) {
        debug_assert!(code.returns());
        if self.shared_code.is_some() {
            self.emit_shared_branch(&[0xE8], code);
        } else if matches!(code, SharedCode::Access(_) | SharedCode::LinkAccess(_)) {
            // The stack alignment of the body counts a return address.
            X86Emitter::new(&mut self.code).emit_lea(PhysReg::Rsp, PhysReg::Rsp, -8);
            self.emit_shared_body(code, 8);
            X86Emitter::new(&mut self.code).emit_lea(PhysReg::Rsp, PhysReg::Rsp, 8);
        } else {
            self.emit_shared_body(code, 0);
        }
    }

    /// Continue with `code`, which leaves the region.
    pub(super) fn emit_shared_jump(&mut self, code: SharedCode) {
        debug_assert!(!code.returns());
        if self.shared_code.is_some() {
            self.emit_shared_branch(&[0xE9], code);
        } else {
            self.emit_shared_body(code, 0);
        }
    }

    /// Refer to `code` with a `rel32` behind `opcode`.
    pub(super) fn emit_shared_branch(&mut self, opcode: &[u8], code: SharedCode) {
        self.code.emit_bytes(opcode);
        let field = self.code.position();
        self.code.emit_u32(0);
        if let Some(shared) = &mut self.shared_code {
            shared.uses.push((field, code));
        }
    }

    /// Emit every sequence that the region uses, and point the uses to it. A
    /// sequence can itself use others.
    pub(in super::super) fn emit_shared_code(&mut self) -> Result<(), LowerError> {
        let result = self.emit_used_shared_code();
        self.shared_code = None;
        result
    }

    fn emit_used_shared_code(&mut self) -> Result<(), LowerError> {
        let mut bodies: Vec<(SharedCode, usize)> = Vec::new();
        while let Some((field, code)) = self
            .shared_code
            .as_mut()
            .and_then(|shared| shared.uses.pop())
        {
            let known = bodies.iter().find(|&&(known, _)| known == code);
            let body = match known {
                Some(&(_, body)) => body,
                None => {
                    let body = self.code.position();
                    bodies.push((code, body));
                    // A called sequence sees its return address on the stack.
                    self.emit_shared_body(code, if code.returns() { 8 } else { 0 });
                    if code.returns() {
                        self.code.emit_u8(0xC3); // ret
                    }
                    body
                }
            };
            self.patch_rel32(field, body)?;
        }
        self.emit_called_access_table()
    }

    /// `depth` bytes lie between the stack pointer of the use and the one here.
    fn emit_shared_body(&mut self, code: SharedCode, depth: i32) {
        match code {
            SharedCode::ReloadRegisters { base } => {
                debug_assert_eq!(base, PhysReg::Rcx, "RCX is the last register to load");
                for register in [0u8, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 1] {
                    self.emit_struct_mov(base, register, i32::from(register) * 8, false);
                }
            }
            SharedCode::SpillRegisters { saved_rax } => {
                for register in [1u8, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
                    self.emit_struct_mov(PhysReg::Rax, register, i32::from(register) * 8, true);
                }
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_rm(PhysReg::Rcx, PhysReg::Rsp, saved_rax + depth, OpWidth::W64);
                emitter.emit_mov_mr(PhysReg::Rax, 0, PhysReg::Rcx, OpWidth::W64);
            }
            SharedCode::HelperState {
                base,
                store,
                vectors,
            } => self.emit_helper_register_state(base, store, vectors),
            SharedCode::Access(helper) => {
                debug_assert_eq!(depth, 8, "the stack alignment counts the return address");
                self.emit_access_helper_call(helper, self.preserve_vector_mem_helpers);
            }
            SharedCode::LinkAccess(helper) => {
                debug_assert_eq!(depth, 8, "the stack alignment counts the return address");
                // The region does not count in its frame any more.
                let looks = std::mem::take(&mut self.looks_for_requests);
                let has_mmx = std::mem::take(&mut self.preserve_mmx_helpers);
                self.emit_link_mxcsr(true);
                self.emit_access_helper_call(helper, false);
                self.emit_link_mxcsr(false);
                self.looks_for_requests = looks;
                self.preserve_mmx_helpers = has_mmx;
            }
            SharedCode::CalledAccess { helper, flags } => {
                self.emit_called_access_body(helper, flags);
            }
            SharedCode::HostAddress(translation) => self.emit_host_translation_body(translation),
            SharedCode::HostElement(translation) => {
                self.emit_host_element_body(translation, false);
            }
            SharedCode::HostStore { saved, size } => self.emit_host_store_body(saved, size),
            SharedCode::OperandInTwoPages { is_load, size } => {
                self.emit_two_pages_body(is_load, size);
            }
            SharedCode::X87 { kind, st } => self.emit_x87_body(kind, st),
            SharedCode::X87Control { kind } => self.emit_x87_control_body(kind),
            SharedCode::Retire { count } => self.emit_retirement_update(count),
            SharedCode::RaiseLoopLimit {
                pending,
                keeps_flags,
            } => self.emit_raise_loop_limit(pending, keeps_flags),
            SharedCode::LookForRequest => self.emit_look_for_request(),
            SharedCode::VectorFrame { store, mxcsr } => {
                self.emit_vector_frame_transfer(store, mxcsr);
            }
            SharedCode::MmxFrame { store } => self.emit_mmx_frame_transfer(store),
            SharedCode::FusedLanes => self.emit_fused_body(),
            SharedCode::Link(link) => self.emit_link_body(link),
            SharedCode::LinkedCall { size, checks } => self.emit_linked_call_body(size, checks),
            SharedCode::LinkRefused => self.emit_link_refused_body(),
            SharedCode::LinkLeave => self.emit_link_leave_body(),
            SharedCode::CalledFault => self.emit_called_fault_exit(),
            SharedCode::RestoreState { vectors } => self.emit_restore_state_body(vectors),
            SharedCode::GuestCall { target, high } => self.emit_guest_call_body(target, high),
            SharedCode::StateExit { vectors } => self.emit_state_exit_body(vectors),
            SharedCode::NativeExit {
                high,
                retired,
                chained,
            } => {
                if retired != 0 {
                    // The flags are those of the guest.
                    self.emit_retirement_update(retired);
                    self.emit_shared_jump(SharedCode::NativeExit {
                        high,
                        retired: 0,
                        chained,
                    });
                    return;
                }
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_push(PhysReg::Rcx);
                emitter.emit_mov_rm(
                    PhysReg::Rcx,
                    PhysReg::Rbp,
                    X86_STATE_PTR_AT_RBP,
                    OpWidth::W64,
                );
                self.emit_shared_exit_pc(PhysReg::Rcx, high);
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_pop(PhysReg::Rcx);
                emitter.emit_pop(PhysReg::Rax);
                if chained {
                    self.emit_chained_epilogue();
                } else {
                    self.emit_epilogue_with_ret(None);
                }
            }
            SharedCode::HelperFault {
                high,
                retired,
                cleanup,
            } => {
                if retired != 0 {
                    self.emit_add_retired_count(PhysReg::Rcx, retired);
                    self.emit_shared_jump(SharedCode::HelperFault {
                        high,
                        retired: 0,
                        cleanup,
                    });
                    return;
                }
                self.emit_shared_exit_pc(PhysReg::Rcx, high);
                self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
                self.emit_reload_all(PhysReg::Rcx);
                self.code.emit_u8(0x9D); // popfq
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 8);
                if cleanup != 0 {
                    emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, cleanup);
                }
                self.emit_epilogue_with_ret(None);
            }
            SharedCode::AccessFault {
                high,
                retired,
                cleanup,
            } => self.emit_access_fault_exit(high, retired, cleanup),
        }
    }

    /// Set `exit_pc` of the state in `base` to `high` and EAX.
    pub(super) fn emit_shared_exit_pc(&mut self, base: PhysReg, high: u32) {
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_mr(base, X86_GUEST_EXIT_PC_OFFSET, PhysReg::Rax, OpWidth::W32);
        emitter.emit_mov_mi_disp(
            base,
            X86_GUEST_EXIT_PC_OFFSET + 4,
            DispSize::Auto,
            i64::from(high),
            OpWidth::W32,
        );
    }

    /// Point the `rel32` at `field` to `target`.
    pub(super) fn patch_rel32(&mut self, field: usize, target: usize) -> Result<(), LowerError> {
        let displacement = target as i64 - (field as i64 + 4);
        let displacement =
            i32::try_from(displacement).map_err(|_| LowerError::RelocationOutOfRange {
                offset: field,
                target,
            })?;
        self.code.patch_i32(field, displacement);
        Ok(())
    }

    /// Load all guest registers that live in host registers from the state in
    /// `base`, which is RCX. RSP and RBP stay in the state.
    pub(crate) fn emit_reload_all(&mut self, base: PhysReg) {
        self.emit_shared_call(SharedCode::ReloadRegisters { base });
    }

    /// Store the guest registers that live in host registers to the state in
    /// RAX. The guest RAX is the stack word at `saved_rax`. RCX is free behind
    /// this.
    pub(crate) fn emit_spill_legacy_gprs_to_state_from_rax(&mut self, saved_rax: i32) {
        self.emit_shared_call(SharedCode::SpillRegisters { saved_rax });
    }

    /// Leave the region and resume at `resume_pc`, with every guest register,
    /// the flags and the stack pointer of the block as they are now.
    pub(crate) fn emit_native_exit(&mut self, resume_pc: u64) {
        self.code.emit_u8(0x50); // push rax
        self.emit_exit_pc_low(resume_pc);
        self.emit_shared_jump(SharedCode::NativeExit {
            high: (resume_pc >> 32) as u32,
            retired: self.unpublished_retirement,
            chained: false,
        });
    }

    /// `mov eax, imm32` with the low half of `pc`.
    pub(super) fn emit_exit_pc_low(&mut self, pc: u64) {
        self.code.emit_u8(0xB8);
        self.code.emit_u32(pc as u32);
    }
}
