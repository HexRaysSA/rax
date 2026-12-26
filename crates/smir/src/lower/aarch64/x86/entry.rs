//! Entries of a region and the transfer of vector state at its borders.
//!
//! A region with vector code keeps XMM0 to XMM15 in V0 to V15 and the guest's
//! floating-point control state in FPCR and FPSR. Other regions leave all of it
//! in the register file, where their callbacks cannot change it. Each region has
//! one entry for the trampoline and two for other regions: control that comes
//! from a region of the other kind first moves the state.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_guest::{X86A64ExtState, X86A64JumpEntry};

use super::asm::{Label, Logic, SP};
use super::{
    RETIRED, RegionEmitter, S0, S1, S2, STATE, TEMPS, X86_CALLOUT_NO_SUCCESSOR,
    X86_CALLOUT_PLANNED, frame,
};

/// Number of vector registers that hold guest state between instructions.
const XMM_REGISTERS: u8 = 16;

const GUEST_FPCR: usize = Aarch64GuestRegs::FPCR_OFFSET as usize;
const GUEST_FPSR: usize = Aarch64GuestRegs::FPSR_OFFSET as usize;
const HOST_FPCR: usize = Aarch64GuestRegs::HOST_FPCR_OFFSET as usize;

/// Offset from the register file of a field of [`X86A64ExtState`].
pub(super) const fn extension(offset: i32) -> usize {
    X86A64ExtState::DISTANCE + offset as usize
}

/// Offsets of the entries in the code of a region.
pub(super) struct Entries {
    pub trampoline: usize,
    /// For control from a region of the other kind.
    pub crossing: usize,
}

impl RegionEmitter<'_> {
    /// Emit the entries in front of the code at `body`, which expects the
    /// canonical register assignment and the region frame.
    pub(super) fn emit_entries(&mut self, body: Label) -> Entries {
        let trampoline = self.asm.position();
        let encoded = self
            .asm
            .try_addsub_imm(true, true, false, SP, SP, frame::SIZE as u64);
        debug_assert!(encoded);
        self.asm.str(3, S2, SP, frame::LINK);
        if !self.uses_vectors {
            self.asm.b(body);
        }

        let crossing = self.asm.position();
        if self.uses_vectors {
            let load = self.asm.label();
            let present = extension(X86A64ExtState::VECTORS_ACTIVE_OFFSET);
            self.asm.ldr(3, S0, STATE, present);
            self.asm.cbnz(true, S0, load);
            self.emit_fetch_vectors();
            self.asm.bind(load);
            self.emit_load_guest_fp(S0);
            self.emit_xmm_registers(false);
        } else {
            self.emit_xmm_registers(true);
            self.emit_store_guest_fp(S0);
        }
        self.asm.b(body);
        Entries {
            trampoline,
            crossing,
        }
    }

    /// Move the vector state to the register file before a vector region
    /// returns to the trampoline.
    pub(super) fn emit_release_vectors(&mut self) {
        if self.uses_vectors {
            self.emit_xmm_registers(true);
            self.emit_store_guest_fp(S0);
        }
    }

    /// Call the runtime, which has the vector state of the guest.
    fn emit_fetch_vectors(&mut self) {
        self.emit_save_flags();
        self.emit_save_general();
        let function = extension(X86A64ExtState::ENTER_VECTORS_FN_OFFSET);
        self.asm.mov(true, 0, STATE);
        self.asm.ldr(3, S0, STATE, function);
        self.asm.blr(S0);
        self.asm.ldr(3, 0, SP, frame::NZCV);
        self.asm.msr_nzcv(0);
        self.emit_restore_general();
    }

    fn emit_xmm_registers(&mut self, store: bool) {
        for reg in (0..XMM_REGISTERS).step_by(2) {
            let offset = Aarch64GuestRegs::V_OFFSET as usize + 16 * usize::from(reg);
            if store {
                self.asm.stp_q(reg, reg + 1, STATE, offset);
            } else {
                self.asm.ldp_q(reg, reg + 1, STATE, offset);
            }
        }
    }

    /// Exchange the guest and host floating-point control state.
    pub(super) fn emit_store_guest_fp(&mut self, scratch: u8) {
        let asm = &mut self.asm;
        asm.mrs_fpcr(scratch);
        asm.str(3, scratch, STATE, GUEST_FPCR);
        asm.mrs_fpsr(scratch);
        asm.str(3, scratch, STATE, GUEST_FPSR);
        asm.ldr(3, scratch, STATE, HOST_FPCR);
        asm.msr_fpcr(scratch);
    }

    /// Reverse of [`Self::emit_store_guest_fp`].
    pub(super) fn emit_load_guest_fp(&mut self, scratch: u8) {
        let asm = &mut self.asm;
        asm.ldr(3, scratch, STATE, GUEST_FPCR);
        asm.msr_fpcr(scratch);
        asm.ldr(3, scratch, STATE, GUEST_FPSR);
        asm.msr_fpsr(scratch);
    }

    /// Continue in the region that the jump table has for the guest PC in `S0`,
    /// or fall through. Keeps `S1`.
    pub(super) fn emit_jump_table_lookup(&mut self) {
        let [entry, tag, ..] = TEMPS;
        let kind = usize::from(self.uses_vectors);
        let table = extension(X86A64ExtState::JUMP_TABLES_OFFSET) + 8 * kind;
        let asm = &mut self.asm;
        let shift = X86A64JumpEntry::SIZE.trailing_zeros();
        asm.ldr(3, entry, STATE, table);
        asm.ubfx(true, tag, S0, 0, X86A64JumpEntry::INDEX_BITS);
        asm.addsub(true, false, false, entry, entry, tag, shift);
        for way in 0..X86A64JumpEntry::WAYS {
            if way != 0 {
                let distance = (way ^ (way - 1)) * X86A64JumpEntry::SIZE;
                let encoded = asm.try_logic_imm(true, Logic::Eor, entry, entry, distance as u64);
                debug_assert!(encoded);
            }
            let next = asm.label();
            asm.ldp(tag, S2, entry, 0);
            asm.eor(true, tag, tag, S0);
            asm.cbnz(true, tag, next);
            asm.br(S2);
            asm.bind(next);
        }
    }

    /// Continue in the region that the runtime finds for the guest PC in `S0`,
    /// or fall through. Keeps `S1`. If the CPU cannot fetch the instruction
    /// there, the interpreter call for it leads to the handler of the fault.
    pub(super) fn emit_region_search(&mut self) {
        // A C function keeps these registers.
        let [guest_pc, reason, ..] = TEMPS;
        self.asm.mov(true, guest_pc, S0);
        self.asm.mov(true, reason, S1);
        self.emit_save_flags();
        self.emit_save_general();
        if self.uses_vectors {
            self.emit_xmm_registers(true);
            self.emit_store_guest_fp(0);
        }
        let asm = &mut self.asm;
        let retired = Aarch64GuestRegs::X0_OFFSET as usize + 8 * usize::from(RETIRED);
        asm.str(3, RETIRED, STATE, retired);
        asm.mov(true, 0, STATE);
        asm.mov(true, 1, guest_pc);
        asm.movi(2, u64::from(self.uses_vectors));
        let function = extension(X86A64ExtState::FIND_REGION_FN_OFFSET);
        asm.ldr(3, S0, STATE, function);
        asm.blr(S0);
        asm.mov(true, S2, 0);
        if self.uses_vectors {
            self.emit_load_guest_fp(0);
            self.emit_xmm_registers(false);
        }
        self.asm.ldr(3, 0, SP, frame::NZCV);
        self.asm.msr_nzcv(0);
        self.emit_restore_general();
        let callout = self.thunks.callout(&mut self.asm);
        let asm = &mut self.asm;
        let none = asm.label();
        let found = asm.label();
        asm.cbz(true, S2, none);
        const { assert!(X86A64ExtState::REGION_UNREADABLE == 1) };
        asm.tbz_near(S2, 0, found);
        asm.movi(S0, X86_CALLOUT_NO_SUCCESSOR | X86_CALLOUT_PLANNED);
        asm.str(3, S0, SP, frame::ARG2);
        asm.mov(true, S0, guest_pc);
        // Without a successor, the thunk does not return.
        asm.b(callout);
        asm.bind(found);
        asm.br(S2);
        asm.bind(none);
        asm.mov(true, S0, guest_pc);
        asm.mov(true, S1, reason);
    }
}
