//! Entry of a region, the transfer of vector state, and the ways to other
//! regions.
//!
//! Vector code keeps XMM0 to XMM15 in V0 to V15 and the guest's floating-point
//! control state in FPCR and FPSR. `vectors_live` tells all regions that these
//! registers hold the state of the guest. They leave it there for the next vector
//! instruction, wherever that is, and move it to the register file if they leave
//! native code. The [checks](super::vector_checks) load it again.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_guest::{X86A64ExtState, X86A64JumpEntry, X86A64ReturnEntry};

use super::asm::{Label, Logic, SP, ZR};
use super::system::RSP;
use super::{
    ColdKind, RegionEmitter, S0, S1, S2, STATE, TEMPS, X86_CALLOUT_NO_SUCCESSOR,
    X86_CALLOUT_PLANNED, frame,
};

/// Number of vector registers that hold guest state between instructions.
const XMM_REGISTERS: u8 = 16;

const GUEST_FPCR: usize = Aarch64GuestRegs::FPCR_OFFSET as usize;
const GUEST_FPSR: usize = Aarch64GuestRegs::FPSR_OFFSET as usize;
const HOST_FPCR: usize = Aarch64GuestRegs::HOST_FPCR_OFFSET as usize;
pub(super) const VECTORS_LIVE: usize = extension(X86A64ExtState::VECTORS_LIVE_OFFSET);

/// Offset from the register file of a field of [`X86A64ExtState`].
pub(super) const fn extension(offset: i32) -> usize {
    X86A64ExtState::DISTANCE + offset as usize
}

impl RegionEmitter<'_> {
    /// Emit the entry for the trampoline in front of the code at `body`, which
    /// expects the canonical register assignment and the region frame. Returns
    /// its offset.
    pub(super) fn emit_trampoline_entry(&mut self, body: Label) -> usize {
        let entry = self.asm.position();
        let encoded = self
            .asm
            .try_addsub_imm(true, true, false, SP, SP, frame::SIZE as u64);
        debug_assert!(encoded);
        self.asm.str(3, S2, SP, frame::LINK);
        self.emit_convert_count(S0);
        self.asm.b(body);
        entry
    }

    /// Make sure that host registers hold the vector state. Writes the scratch
    /// registers only, except for V0 to V31 if they do not hold it.
    pub(super) fn emit_vector_check(&mut self) {
        let resume = self.asm.label();
        let missing = self.cold_stub(ColdKind::MissingVectors { resume });
        self.asm.ldr(3, S0, STATE, VECTORS_LIVE);
        self.asm.cbz(true, S0, missing);
        self.asm.bind(resume);
    }

    /// Let host registers hold the vector state, which the register file or the
    /// runtime has.
    pub(super) fn emit_vector_thunk(&mut self) {
        let load = self.asm.label();
        let present = extension(X86A64ExtState::VECTORS_ACTIVE_OFFSET);
        self.asm.ldr(3, S0, STATE, present);
        self.asm.cbnz(true, S0, load);
        self.asm.str(3, S2, SP, frame::THUNK_LINK);
        self.emit_fetch_vectors();
        self.asm.ldr(3, S2, SP, frame::THUNK_LINK);
        self.asm.bind(load);
        self.emit_load_guest_fp(S0);
        self.emit_xmm_registers(false);
        self.asm.movi(S0, 1);
        self.asm.str(3, S0, STATE, VECTORS_LIVE);
        self.asm.ret();
    }

    /// Move the vector state to the register file if host registers hold it,
    /// before other code may write them. Writes `scratch`.
    pub(super) fn emit_release_vectors(&mut self, scratch: u8) {
        let released = self.asm.label();
        self.asm.ldr(3, scratch, STATE, VECTORS_LIVE);
        self.asm.cbz(true, scratch, released);
        self.emit_xmm_registers(true);
        self.emit_store_guest_fp(scratch);
        self.asm.str(3, ZR, STATE, VECTORS_LIVE);
        self.asm.bind(released);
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

    /// Store the floating-point control state of the guest and use that of the
    /// host.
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

    /// Address of the first jump table entry for the guest PC in `pc`. Writes
    /// `scratch`.
    fn emit_table_entry(&mut self, pc: u8, entry: u8, scratch: u8) {
        let table = extension(X86A64ExtState::JUMP_TABLE_OFFSET);
        let asm = &mut self.asm;
        let shift = X86A64JumpEntry::SIZE.trailing_zeros();
        asm.ldr(3, entry, STATE, table);
        asm.ubfx(true, scratch, pc, 0, X86A64JumpEntry::INDEX_BITS);
        asm.addsub(true, false, false, entry, entry, scratch, shift);
    }

    /// Address of the return table entry for the stack slot at RSP. Writes
    /// `scratch`.
    fn emit_return_entry(&mut self, entry: u8, scratch: u8) {
        let asm = &mut self.asm;
        let shift = X86A64ReturnEntry::SIZE.trailing_zeros();
        asm.ldr(
            3,
            entry,
            STATE,
            extension(X86A64ExtState::RETURN_TABLE_OFFSET),
        );
        asm.ubfx(
            true,
            scratch,
            RSP,
            X86A64ReturnEntry::INDEX_SHIFT,
            X86A64ReturnEntry::INDEX_BITS,
        );
        asm.addsub(true, false, false, entry, entry, scratch, shift);
    }

    /// Let the near return with the return address at RSP, which is also in
    /// `return_pc`, continue at `behind`. Writes `S0` and `S1`.
    pub(super) fn emit_record_return(&mut self, return_pc: u8, behind: Label) {
        self.emit_return_entry(S0, S1);
        self.asm.adr(S1, behind);
        self.asm.stp(return_pc, S1, S0, 0);
    }

    /// Find the code behind the call that has left the return address in `pc` at
    /// RSP. `registers` are the one that receives the host address and a scratch
    /// register. Branches to `other` if the entry is that of another call.
    pub(super) fn emit_return_lookup(&mut self, pc: u8, registers: [u8; 2], other: Label) {
        let [host, tag] = registers;
        self.emit_return_entry(host, tag);
        self.asm.ldp(tag, host, host, 0);
        self.asm.eor(true, tag, tag, pc);
        self.asm.cbnz(true, tag, other);
    }

    /// Find where the region at the guest PC in `pc` expects control. `registers`
    /// are the one that receives this address and two scratch registers.
    /// Branches to `other` if the first entry of the jump table is not that of
    /// the PC.
    pub(super) fn emit_quick_lookup(&mut self, pc: u8, registers: [u8; 3], other: Label) {
        let [host, entry, tag] = registers;
        self.emit_table_entry(pc, entry, tag);
        self.asm.ldp(tag, host, entry, 0);
        self.asm.eor(true, tag, tag, pc);
        self.asm.cbnz(true, tag, other);
    }

    /// Continue in the region that the jump table has for the guest PC in `S0`,
    /// or fall through. Keeps `S1`.
    pub(super) fn emit_jump_table_lookup(&mut self) {
        let [entry, tag, ..] = TEMPS;
        self.emit_table_entry(S0, entry, tag);
        let asm = &mut self.asm;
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
        self.emit_release_vectors(0);
        // As in the region, for the interpreter call.
        self.emit_take_pass();
        self.emit_store_count(0);
        let asm = &mut self.asm;
        asm.mov(true, 0, STATE);
        asm.mov(true, 1, guest_pc);
        let function = extension(X86A64ExtState::FIND_REGION_FN_OFFSET);
        asm.ldr(3, S0, STATE, function);
        asm.blr(S0);
        asm.mov(true, S2, 0);
        asm.ldr(3, 0, SP, frame::NZCV);
        asm.msr_nzcv(0);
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
        self.emit_give_pass();
        self.asm.br(S2);
        self.asm.bind(none);
        self.emit_give_pass();
        self.asm.mov(true, S0, guest_pc);
        self.asm.mov(true, S1, reason);
    }
}
