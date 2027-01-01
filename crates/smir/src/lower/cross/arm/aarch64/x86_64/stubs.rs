//! Entry, exits and code that all exits or all slow paths of a function share.
//!
//! Exits and slow paths rarely run, so they jump to or call one copy of the code
//! that moves registers. The copies follow the last slow path.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::recent_pages::A64FastTlbTable;
use crate::ir::types::{DispSize, OpWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::{X86Cond, helper_abi};

use super::asm::Mem;
use super::tlb::TlbTable;
use super::{
    A64_CTX_OFFSET, A64_FPSR_OFFSET, A64_PC_OFFSET, ACC, Aarch64X86_64Lowerer, HI, RHS, STATE,
};

/// The exceptions of MXCSR that have a cumulative bit in FPSR: invalid
/// operation, division by zero, overflow, underflow and inexact. The remaining
/// one reports a subnormal operand. FPSR.IDC does that only with FPCR.FZ set, for
/// which [`super::float_environment`] keeps it out of MXCSR.
const MXCSR_EXCEPTIONS: i64 = 0x3D;

/// Stands in for a TLB that the runtime does not provide, so that every probe
/// misses.
static EMPTY_TLB: A64FastTlbTable = A64FastTlbTable::EMPTY;
/// Stands in for a missing exit request.
static NO_EXIT_REQUEST: u32 = 0;

/// Code shared by all exits or slow paths of a function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stub {
    /// Store what a callback may destroy.
    Spill,
    /// Load it again.
    Reload,
    /// Leave at the guest address in `ACC` for the reason in `RHS`.
    Exit,
    /// Continue at the guest address in `ACC` in another region, after a branch
    /// that sets this PSTATE.BTYPE.
    Link(u8),
    /// Publish the guest registers and return to the caller.
    Return,
    /// Return from an entry of a linked region that must not start it.
    Refuse,
    /// Publish the exceptions that another linked region has left in MXCSR.
    TakeMxcsr,
    /// Raise the limit of the retirement count, see
    /// [`retirement_limit`](super::retirement_limit).
    RaiseLimit,
    /// Pass an armed exclusive monitor on to the runtime.
    HandOffMonitor,
    /// Look for both pages of an access with a missing entry, see
    /// [`page_crossings`](super::page_crossings).
    LookUpTwoPages { bytes: u8, writes: bool },
    /// Move the operand of a store of this many bytes from the call block to its pages.
    StoreToTwoPages(u8),
}

/// A stub may use those that follow it.
const STUBS: [Stub; 18] = [
    Stub::Spill,
    Stub::Reload,
    Stub::Exit,
    Stub::Link(0),
    Stub::Link(1),
    Stub::Link(2),
    Stub::Link(3),
    Stub::Return,
    Stub::Refuse,
    Stub::TakeMxcsr,
    Stub::RaiseLimit,
    Stub::HandOffMonitor,
    lookup_stub(16, false),
    lookup_stub(16, true),
    lookup_stub(32, false),
    lookup_stub(32, true),
    Stub::StoreToTwoPages(16),
    Stub::StoreToTwoPages(32),
];

const fn lookup_stub(bytes: u8, writes: bool) -> Stub {
    Stub::LookUpTwoPages { bytes, writes }
}

/// Frame slots of pointers that native code reads on hot paths. None of them is
/// null, unlike the fields of the guest state they come from.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PointerSlots {
    /// In the order of [`TlbTable::ALL`].
    pub(super) tlbs: [Option<i32>; TlbTable::ALL.len()],
    pub(super) exit_request: Option<i32>,
}

impl Aarch64X86_64Lowerer {
    /// Reserve `bytes` of the frame and return their offset from `RBP`, aligned
    /// to the size.
    pub(super) fn frame_slot(&mut self, bytes: usize) -> i32 {
        debug_assert!(!self.omit_frame && bytes.is_power_of_two());
        self.frame_size = (self.frame_size + bytes).next_multiple_of(bytes);
        -(self.frame_size as i32)
    }

    /// Move `RSP` from the start to the end of the frame. Lowering the blocks
    /// adds slots to it, so its size follows later.
    pub(super) fn emit_reserve_frame(&mut self) {
        // SUB RSP, imm32
        self.code.emit_bytes(&[0x48, 0x81, 0xEC]);
        self.frame_size_patches.push(self.code.position());
        self.code.emit_u32(0);
    }

    pub(super) fn emit_prologue(&mut self) {
        if self.omit_frame {
            return;
        }
        {
            let mut e = self.asm();
            e.emit_push(PhysReg::Rbp);
            e.emit_mov_rr(PhysReg::Rbp, PhysReg::Rsp, OpWidth::W64);
        }
        self.emit_reserve_frame();
        self.emit_save_host_registers();
        self.emit_linked_entry();
        self.emit_load_pointers();
        self.emit_reset_monitor();
        if self.uses_host_fp {
            self.mxcsr_slot = self.frame_slot(8);
            if !self.shares_mxcsr() {
                self.emit_load_controls();
            }
        }
        self.emit_load_guest_registers(true);
    }

    /// Complete the prologue once the size of the frame is known.
    pub(super) fn finish_frame(&mut self) {
        if !self.omit_frame {
            self.frame_size = self.frame_size.next_multiple_of(16);
            for &position in &self.frame_size_patches {
                self.code.patch_i32(position, self.frame_size as i32);
            }
        }
    }

    /// Copy the pointers in [`PointerSlots`] to the frame. A callback with
    /// access to the guest state may change them.
    pub(super) fn emit_load_pointers(&mut self) {
        let PointerSlots { tlbs, exit_request } = self.pointers;
        let empty = EMPTY_TLB.address();
        let request = (
            exit_request,
            Aarch64GuestRegs::EXIT_REQUEST_PTR_OFFSET,
            &raw const NO_EXIT_REQUEST as u64,
        );
        let pointers = TlbTable::ALL
            .into_iter()
            .zip(tlbs)
            .map(|(table, slot)| (slot, table.pointer(), empty))
            .chain([request]);
        for (slot, field, substitute) in pointers {
            let Some(slot) = slot else { continue };
            let mut e = self.asm();
            e.emit_mov_rm(ACC, STATE, field, OpWidth::W64);
            e.emit_mov_ri_imm64(RHS, substitute as i64);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
            e.emit_cmovcc(X86Cond::E, ACC, RHS, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rbp, slot, ACC, OpWidth::W64);
        }
    }

    /// Publish the guest registers and return to the caller.
    pub(super) fn emit_epilogue(&mut self) {
        let jump = self.emit_jmp_placeholder();
        self.stub_uses.push((Stub::Return, jump));
    }

    /// Leave at `addr`, giving `reason`. NZCV is already published.
    pub(super) fn emit_exit_to_guest_addr_with_reason(&mut self, addr: u64, reason: u64) {
        self.emit_mov_imm(ACC, addr as i64, OpWidth::W64);
        self.emit_exit_to_acc_with_reason(reason, 0);
    }

    /// Leave at the guest address in `ACC`, giving `reason`. The exit is a branch
    /// that sets PSTATE.BTYPE to `branch_type`.
    pub(super) fn emit_exit_to_acc_with_reason(&mut self, reason: u64, branch_type: u8) {
        let stub = if self.is_linked_exit(reason) {
            Stub::Link(branch_type)
        } else {
            self.emit_mov_imm(RHS, reason as i64, OpWidth::W64);
            Stub::Exit
        };
        let jump = self.emit_jmp_placeholder();
        self.stub_uses.push((stub, jump));
    }

    /// Leave at an instruction that native code does not continue with.
    pub(super) fn emit_exit_to_guest_addr(&mut self, addr: u64) {
        self.emit_exit_to_guest_addr_with_reason(addr, Aarch64GuestRegs::EXIT_REASON_FRONTIER);
    }

    /// Leave at `guest_pc` because its instruction faults or a callback is
    /// missing. The caller of the native code runs it in the interpreter.
    /// It adds the instructions of the block before it to those that have been
    /// counted, unless a linked region does.
    pub(super) fn emit_fault_bail(&mut self, guest_pc: u64) -> Result<(), LowerError> {
        self.publish_nzcv_before_exit()?;
        if self.linked.is_some() {
            self.emit_count_instructions(self.position(guest_pc).completed);
        }
        self.emit_exit_to_guest_addr_with_reason(guest_pc, Aarch64GuestRegs::EXIT_REASON_FAULT);
        Ok(())
    }

    pub(super) fn emit_stub_call(&mut self, stub: Stub) {
        self.asm().emit_call_rel32(0);
        let displacement = self.code.position() - 4;
        self.stub_uses.push((stub, displacement));
    }

    /// Emit the stubs that the function uses. Their callbacks belong to exits and to
    /// other callbacks.
    pub(super) fn emit_stubs(&mut self) -> Result<(), LowerError> {
        self.emitting_cold_path = true;
        let result = self.emit_used_stubs();
        self.emitting_cold_path = false;
        result
    }

    fn emit_used_stubs(&mut self) -> Result<(), LowerError> {
        for stub in STUBS {
            let uses: Vec<usize> = self
                .stub_uses
                .iter()
                .filter(|(used, _)| *used == stub)
                .map(|&(_, displacement)| displacement)
                .collect();
            if uses.is_empty() {
                continue;
            }
            for displacement in uses {
                self.patch_rel32_to_current(displacement)?;
            }
            match stub {
                Stub::Spill => self.emit_spill_stub(),
                Stub::Reload => self.emit_reload_stub(),
                Stub::Exit => self.emit_exit_stub(),
                Stub::Link(branch_type) => self.emit_link_stub(branch_type),
                Stub::Return => self.emit_return_stub(),
                Stub::Refuse => self.emit_refuse_stub(),
                Stub::TakeMxcsr => self.emit_take_mxcsr_stub(),
                Stub::RaiseLimit => self.emit_raise_stub(),
                Stub::HandOffMonitor => self.emit_hand_off_stub()?,
                Stub::LookUpTwoPages { bytes, writes } => {
                    self.emit_two_page_lookup_stub(bytes, writes)?
                }
                Stub::StoreToTwoPages(bytes) => self.emit_split_store_stub(bytes)?,
            }
        }
        self.stub_uses.clear();
        Ok(())
    }

    fn emit_spill_stub(&mut self) {
        self.emit_store_guest_registers(false);
        if self.uses_host_fp {
            // R9 to R11 have been stored, so they are free here.
            self.emit_publish_exceptions(PhysReg::R9, PhysReg::R10);
            self.emit_reset_controls();
        }
        self.asm().emit_ret();
    }

    fn emit_reload_stub(&mut self) {
        if self.uses_host_fp {
            self.emit_load_controls();
        }
        self.emit_request_after_callback();
        self.emit_load_guest_registers(false);
        self.asm().emit_ret();
    }

    fn emit_exit_stub(&mut self) {
        self.emit_store_exit();
        self.emit_epilogue();
    }

    /// Record an exit at the guest address in `ACC` for the reason in `RHS`.
    pub(super) fn emit_store_exit(&mut self) {
        let mut e = self.asm();
        e.emit_mov_mr(STATE, A64_PC_OFFSET, ACC, OpWidth::W64);
        e.emit_mov_mr(
            STATE,
            Aarch64GuestRegs::EXIT_REASON_OFFSET,
            RHS,
            OpWidth::W64,
        );
        e.emit_alu_mi_disp(
            1, // OR
            STATE,
            Aarch64GuestRegs::EXIT_FLAGS_OFFSET,
            DispSize::Auto,
            Aarch64GuestRegs::EXIT_VALID as i64,
            OpWidth::W64,
        );
    }

    fn emit_return_stub(&mut self) {
        self.emit_publish_at_exit();
        self.emit_publish_nzcv(ACC);
        self.emit_leave();
    }

    /// Bring the guest state up to date for the code after this function. Only
    /// native code can use NZCV before [`Self::emit_publish_nzcv`].
    pub(super) fn emit_publish_at_exit(&mut self) {
        self.emit_publish_mxcsr();
        self.emit_store_guest_registers(true);
        self.emit_hand_off_monitor();
    }

    /// End the use of MXCSR by this function. Uses `ACC` and `RHS`.
    pub(super) fn emit_publish_mxcsr(&mut self) {
        if self.uses_host_fp {
            self.emit_publish_exceptions(ACC, RHS);
            self.emit_reset_controls();
        }
    }

    /// Return to the caller, whose registers are in the frame.
    pub(super) fn emit_leave(&mut self) {
        if !self.omit_frame {
            self.emit_restore_host_registers();
            let mut e = self.asm();
            e.emit_mov_rr(PhysReg::Rsp, PhysReg::Rbp, OpWidth::W64);
            e.emit_pop(PhysReg::Rbp);
        }
        self.asm().emit_ret();
    }

    /// Add the floating-point exceptions that MXCSR has recorded to FPSR.
    fn emit_publish_exceptions(&mut self, first: PhysReg, second: PhysReg) {
        let slot = self.mxcsr_slot;
        self.emit_store_mxcsr(slot);
        self.asm()
            .emit_mov_rm(first, PhysReg::Rbp, slot, OpWidth::W32);
        self.emit_add_exceptions(first, second);
    }

    /// Add the exceptions of the MXCSR in `value` to FPSR, which has IOC, DZC, OFC,
    /// UFC and IXC in bits 0 to 4. MXCSR has the last four one bit further up. Changes
    /// `value` and `scratch`.
    pub(super) fn emit_add_exceptions(&mut self, value: PhysReg, scratch: PhysReg) {
        let mut e = self.asm();
        e.emit_and_ri(value, MXCSR_EXCEPTIONS, OpWidth::W32);
        e.emit_mov_rr(scratch, value, OpWidth::W32);
        e.emit_and_ri(value, 1, OpWidth::W32);
        e.emit_shr_ri(scratch, 1, OpWidth::W32);
        e.emit_or_rr(value, scratch, OpWidth::W32);
        e.emit_alu_mem_disp(
            0x08, // OR [mem], reg
            value,
            STATE,
            A64_FPSR_OFFSET,
            DispSize::Auto,
            OpWidth::W32,
            crate::ir::ops::X86AluEncoding::RmReg,
        );
    }

    /// Move the recorded exceptions to FPSR, for an operation that accesses it.
    pub(super) fn emit_synchronize_fpsr(&mut self) {
        if self.uses_host_fp {
            self.emit_publish_exceptions(ACC, RHS);
            self.emit_load_controls();
        }
    }

    /// Call `target(STATE, ...)`. The arguments are in the System V registers.
    /// `STATE` keeps its value; [`Self::emit_spill`] saves everything else.
    pub(super) fn emit_state_helper_call(&mut self, target: PhysReg, returns_pair: bool) {
        self.emit_helper_call(target, returns_pair, false);
    }

    /// Call `target(state.ctx, ...)`, a memory callback. A pair of results is
    /// returned in `ACC` and `HI` on every host.
    pub(super) fn emit_ctx_helper_call(&mut self, target: PhysReg, returns_pair: bool) {
        self.emit_helper_call(target, returns_pair, true);
    }

    fn emit_helper_call(&mut self, target: PhysReg, returns_pair: bool, context: bool) {
        self.hot_helper_calls += usize::from(!self.emitting_cold_path);
        {
            let mut e = self.asm();
            e.emit_push(STATE);
            e.emit_sub_ri(PhysReg::Rsp, 8, OpWidth::W64);
            if context {
                e.emit_mov_rm(STATE, STATE, A64_CTX_OFFSET, OpWidth::W64);
            }
        }
        helper_abi::emit_host_c_call(&mut self.code, target, returns_pair);
        let mut e = self.asm();
        e.emit_add_ri(PhysReg::Rsp, 8, OpWidth::W64);
        e.emit_pop(STATE);
    }

    /// Copy guest registers to and from their slots around a callback that may
    /// read and change all of the guest state.
    pub(super) fn emit_publish_guest_state(&mut self) {
        self.emit_publish_at_exit();
        self.emit_publish_nzcv(ACC);
    }

    /// Undo [`Self::emit_publish_guest_state`]. The result in `ACC` stays.
    pub(super) fn emit_reload_guest_state(&mut self) {
        self.emit_accept_nzcv(HI);
        self.emit_load_pointers_preserving_result();
        if self.uses_host_fp {
            self.emit_load_controls();
        }
        self.emit_request_after_callback();
        self.emit_load_guest_registers(true);
        self.emit_forget_translations();
    }

    fn emit_load_pointers_preserving_result(&mut self) {
        let PointerSlots { tlbs, exit_request } = self.pointers;
        if tlbs.iter().chain([&exit_request]).all(Option::is_none) {
            return;
        }
        self.asm().emit_mov_rr(HI, ACC, OpWidth::W64);
        self.emit_load_pointers();
        self.asm().emit_mov_rr(ACC, HI, OpWidth::W64);
    }

    /// The memory operand of a frame slot.
    pub(super) fn frame_mem(slot: i32) -> Mem {
        Mem::at(PhysReg::Rbp, slot)
    }
}
