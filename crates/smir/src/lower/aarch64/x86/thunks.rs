//! Shared code at the end of a region that calls the runtime or leaves.
//!
//! Every thunk expects the canonical register assignment and the region frame.
//! `BL` enters the thunks that return, and the callers keep nothing in the
//! scratch registers across them.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_guest::X86A64ExtState;

use super::asm::{Asm, AsmMark, Label, SP, ZR};
use super::entry::{VECTORS_LIVE, extension};
use super::{
    AF_HOME, PF_HOME, READ_TLB, REMAINING, RegionEmitter, S0, S1, S2, STATE, WRITE_TLB, frame,
};

/// Where [`Thunks::transfer`] finds the guest PC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TransferPc {
    /// In `S0`.
    Scratch,
    /// In [`frame::TARGET`].
    Frame,
}

/// Labels of the thunks that the region uses.
pub(super) struct Thunks {
    exit: Label,
    transfers: Vec<(TransferPc, u64, Label)>,
    chain: Option<Label>,
    callout: Option<Label>,
    load: Option<Label>,
    store: Option<Label>,
    host_address: Option<Label>,
    vectors: Option<Label>,
    refill: Option<Label>,
}

impl Thunks {
    pub(super) fn new(asm: &mut Asm) -> Self {
        Self {
            exit: asm.label(),
            transfers: Vec::new(),
            chain: None,
            callout: None,
            load: None,
            store: None,
            host_address: None,
            vectors: None,
            refill: None,
        }
    }

    /// Drop the labels that a rollback to `mark` has removed.
    pub(super) fn forget_labels_after(&mut self, mark: &AsmMark) {
        self.transfers.retain(|(.., label)| mark.has_label(*label));
        for label in [
            &mut self.chain,
            &mut self.callout,
            &mut self.load,
            &mut self.store,
            &mut self.host_address,
            &mut self.vectors,
            &mut self.refill,
        ] {
            if label.is_some_and(|label| !mark.has_label(label)) {
                *label = None;
            }
        }
    }

    /// Return to the dispatcher with the guest PC in `S0` and the exit reason
    /// in `S1`.
    pub(super) fn exit(&self) -> Label {
        self.exit
    }

    /// Like [`Self::exit`], but continue in the region that the jump cache or
    /// the runtime has for the guest PC.
    pub(super) fn chain(&mut self, asm: &mut Asm) -> Label {
        *self.chain.get_or_insert_with(|| asm.label())
    }

    /// Like [`Self::chain`] with a fixed exit reason and the guest PC at `pc`.
    pub(super) fn transfer(&mut self, asm: &mut Asm, pc: TransferPc, reason: u64) -> Label {
        let mut known = self.transfers.iter();
        if let Some((.., label)) = known.find(|(place, why, _)| (*place, *why) == (pc, reason)) {
            return *label;
        }
        let label = asm.label();
        self.transfers.push((pc, reason, label));
        label
    }

    /// Run the instruction at `S0` through the interpreter. `S1` holds the next
    /// PC, and the frame arguments hold the operand address, the alternative PC
    /// and the information word. Returns the number of the successor in `S0`.
    pub(super) fn callout(&mut self, asm: &mut Asm) -> Label {
        *self.callout.get_or_insert_with(|| asm.label())
    }

    /// Load from the guest address in `S0`. `S1` holds the size in bytes, plus
    /// 256 for sign extension. Returns the value in `S0` and zero in `S1` if the
    /// runtime declines.
    pub(super) fn load(&mut self, asm: &mut Asm) -> Label {
        *self.load.get_or_insert_with(|| asm.label())
    }

    /// Store `S1` to the guest address in `S0`. The first frame argument holds
    /// the size in bytes. Returns zero in `S0` if the runtime declines.
    pub(super) fn store(&mut self, asm: &mut Asm) -> Label {
        *self.store.get_or_insert_with(|| asm.label())
    }

    /// Translate the guest address in `S0` for an operand whose size in bytes is
    /// in `S1`, below its `X86_HOST_ADDRESS_*` bits from bit 8 on. Returns the
    /// host address in `S0`, or zero if the runtime declines.
    pub(super) fn host_address(&mut self, asm: &mut Asm) -> Label {
        *self.host_address.get_or_insert_with(|| asm.label())
    }

    /// Let host registers hold the vector state of the guest.
    pub(super) fn vectors(&mut self, asm: &mut Asm) -> Label {
        *self.vectors.get_or_insert_with(|| asm.label())
    }

    /// Raise the limit of retired instructions. Returns zero in `S0` if the region
    /// can go on.
    pub(super) fn refill(&mut self, asm: &mut Asm) -> Label {
        *self.refill.get_or_insert_with(|| asm.label())
    }
}

const fn offset(value: i32) -> usize {
    value as usize
}

const NZCV: usize = offset(Aarch64GuestRegs::NZCV_OFFSET);
const PC: usize = offset(Aarch64GuestRegs::PC_OFFSET);
const REASON: usize = offset(Aarch64GuestRegs::EXIT_REASON_OFFSET);
const READ_TABLE: usize = offset(Aarch64GuestRegs::READ_TLB_PTR_OFFSET);
const WRITE_TABLE: usize = offset(Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET);

/// State offset of the slot for a host register.
const fn slot(reg: u8) -> usize {
    offset(Aarch64GuestRegs::X0_OFFSET) + 8 * reg as usize
}

impl RegionEmitter<'_> {
    pub(super) fn emit_thunks(&mut self) {
        for (pc, reason, label) in std::mem::take(&mut self.thunks.transfers) {
            let chain = self.thunks.chain(&mut self.asm);
            self.asm.bind(label);
            if pc == TransferPc::Frame {
                self.asm.ldr(3, S0, SP, frame::TARGET);
            }
            self.asm.movi(S1, reason);
            self.asm.b(chain);
        }
        // The chain thunk falls into the exit thunk.
        if let Some(label) = self.thunks.chain {
            self.asm.bind(label);
            self.emit_jump_table_lookup();
            self.emit_region_search();
        }
        let exit = self.thunks.exit;
        self.asm.bind(exit);
        self.asm.str(3, S0, STATE, PC);
        self.asm.str(3, S1, STATE, REASON);
        self.emit_release_vectors(S0);
        self.emit_leave();

        if let Some(label) = self.thunks.callout {
            self.asm.bind(label);
            self.emit_callout_thunk();
        }
        if let Some(label) = self.thunks.load {
            self.asm.bind(label);
            self.emit_load_thunk();
        }
        if let Some(label) = self.thunks.store {
            self.asm.bind(label);
            self.emit_store_thunk();
        }
        if let Some(label) = self.thunks.host_address {
            self.asm.bind(label);
            self.emit_host_address_thunk();
        }
        if let Some(label) = self.thunks.vectors {
            self.asm.bind(label);
            self.emit_vector_thunk();
        }
        if let Some(label) = self.thunks.refill {
            self.asm.bind(label);
            self.emit_refill_thunk();
        }
    }

    /// Release the frame and return to the trampoline.
    fn emit_leave(&mut self) {
        self.emit_convert_count(S2);
        self.asm.ldr(3, S2, SP, frame::LINK);
        let encoded = self
            .asm
            .try_addsub_imm(true, false, false, SP, SP, frame::SIZE as u64);
        debug_assert!(encoded);
        self.asm.ret();
    }

    /// Store the general-purpose registers that a C function may overwrite.
    pub(super) fn emit_save_general(&mut self) {
        for reg in (0..16).step_by(2) {
            self.asm.stp(reg, reg + 1, STATE, slot(reg));
        }
    }

    /// Reverse of [`Self::emit_save_general`]. Keeps `S0` and `S1`.
    pub(super) fn emit_restore_general(&mut self) {
        for reg in (0..16).step_by(2) {
            self.asm.ldp(reg, reg + 1, STATE, slot(reg));
        }
    }

    /// Store what a C function may overwrite. If the host registers hold the
    /// vector state, [`Self::emit_restore_vectors`] can load it again, but regions
    /// without vector code leave it in memory.
    fn emit_save(&mut self) {
        self.asm.str(3, S2, SP, frame::THUNK_LINK);
        self.emit_save_general();
        if !self.uses_vectors {
            self.emit_release_vectors(S2);
            return;
        }
        let saved = self.asm.label();
        self.asm.ldr(3, S2, STATE, VECTORS_LIVE);
        self.asm.cbz(true, S2, saved);
        // V16 to V31 can hold values of vector instructions.
        for reg in (0..32u8).step_by(2) {
            let offset = offset(Aarch64GuestRegs::V_OFFSET) + 16 * reg as usize;
            self.asm.stp_q(reg, reg + 1, STATE, offset);
        }
        self.emit_store_guest_fp(S2);
        self.asm.bind(saved);
    }

    /// Reverse of [`Self::emit_save`] for the vector state. Writes `scratch`.
    fn emit_restore_vectors(&mut self, scratch: u8) {
        if !self.uses_vectors {
            return;
        }
        let restored = self.asm.label();
        self.asm.ldr(3, scratch, STATE, VECTORS_LIVE);
        self.asm.cbz(true, scratch, restored);
        for reg in (0..32u8).step_by(2) {
            let offset = offset(Aarch64GuestRegs::V_OFFSET) + 16 * reg as usize;
            self.asm.ldp_q(reg, reg + 1, STATE, offset);
        }
        self.emit_load_guest_fp(scratch);
        self.asm.bind(restored);
    }

    fn emit_callout_thunk(&mut self) {
        self.emit_save();
        self.emit_store_count(0);
        let asm = &mut self.asm;
        asm.stp(AF_HOME, PF_HOME, STATE, slot(AF_HOME));
        asm.mrs_nzcv(0);
        asm.str(3, 0, STATE, NZCV);
        asm.mov(true, 0, STATE);
        asm.mov(true, 1, S0);
        asm.mov(true, 2, S1);
        asm.ldr(3, 3, SP, frame::ARG1);
        asm.ldr(3, 4, SP, frame::ARG2);
        asm.ldr(3, 5, SP, frame::ARG0);
        asm.ldr(
            3,
            S0,
            STATE,
            offset(Aarch64GuestRegs::INSN_FALLBACK_FN_OFFSET),
        );
        asm.blr(S0);
        asm.mov(true, S0, 0);
        asm.ldr(3, 0, STATE, NZCV);
        asm.msr_nzcv(0);
        asm.ldp(AF_HOME, PF_HOME, STATE, slot(AF_HOME));
        // The runtime can change the budget, too.
        asm.ldr(3, REMAINING, STATE, slot(REMAINING));
        self.emit_convert_count(0);
        self.emit_load_tables();
        self.emit_restore_general();
        // The runtime has the vector state if the region ends.
        let leave = self.asm.label();
        self.asm.cbz(true, S0, leave);
        self.emit_take_pass();
        self.emit_restore_vectors(S2);
        self.asm.ldr(3, S2, SP, frame::THUNK_LINK);
        self.asm.ret();
        self.asm.bind(leave);
        if self.uses_vectors {
            self.asm.str(3, ZR, STATE, VECTORS_LIVE);
        }
        let end = self.asm.label();
        let continuation = extension(X86A64ExtState::CONTINUATION_OFFSET);
        self.asm.ldr(3, S0, STATE, continuation);
        self.asm.cbz(true, S0, end);
        self.asm.br(S0);
        self.asm.bind(end);
        self.emit_leave();
    }

    /// Load the addresses of the translation tables, which the runtime changes.
    pub(super) fn emit_load_tables(&mut self) {
        self.asm.ldr(3, READ_TLB, STATE, READ_TABLE);
        self.asm.ldr(3, WRITE_TLB, STATE, WRITE_TABLE);
    }

    /// Reverse of [`Self::emit_load_tables`] for code that selects other tables.
    pub(super) fn emit_store_tables(&mut self) {
        self.asm.str(3, READ_TLB, STATE, READ_TABLE);
        self.asm.str(3, WRITE_TLB, STATE, WRITE_TABLE);
    }

    fn emit_load_thunk(&mut self) {
        self.emit_save_flags();
        self.emit_save();
        let asm = &mut self.asm;
        asm.mov(true, 0, STATE);
        asm.mov(true, 1, S0);
        asm.ubfx(true, 2, S1, 0, 8);
        asm.lsr_imm(true, 3, S1, 8);
        asm.ldr(3, S0, STATE, offset(Aarch64GuestRegs::LOAD_FN_OFFSET));
        asm.blr(S0);
        asm.mov(true, S0, 0);
        asm.mov(true, S1, 1);
        self.emit_return_from_helper();
    }

    fn emit_store_thunk(&mut self) {
        self.emit_save_flags();
        self.emit_save();
        let asm = &mut self.asm;
        asm.mov(true, 0, STATE);
        asm.mov(true, 1, S0);
        asm.mov(true, 2, S1);
        asm.ldr(3, 3, SP, frame::ARG0);
        asm.ldr(3, S0, STATE, offset(Aarch64GuestRegs::STORE_FN_OFFSET));
        asm.blr(S0);
        asm.mov(true, S0, 0);
        self.emit_return_from_helper();
    }

    fn emit_host_address_thunk(&mut self) {
        self.emit_save_flags();
        self.emit_save();
        let asm = &mut self.asm;
        asm.mov(true, 0, STATE);
        asm.mov(true, 1, S0);
        asm.ubfx(true, 2, S1, 0, 8);
        asm.lsr_imm(true, 3, S1, 8);
        let function = extension(X86A64ExtState::HOST_ADDRESS_FN_OFFSET);
        asm.ldr(3, S0, STATE, function);
        asm.blr(S0);
        asm.mov(true, S0, 0);
        self.emit_return_from_helper();
    }

    /// Keep NZCV in the frame while a helper runs. The scratch value in `S2`
    /// is the thunk's return address, so X0 is spilled around the read.
    pub(super) fn emit_save_flags(&mut self) {
        let asm = &mut self.asm;
        asm.str(3, 0, SP, frame::ARG2);
        asm.mrs_nzcv(0);
        asm.str(3, 0, SP, frame::NZCV);
        asm.ldr(3, 0, SP, frame::ARG2);
    }

    fn emit_return_from_helper(&mut self) {
        self.asm.ldr(3, 0, SP, frame::NZCV);
        self.asm.msr_nzcv(0);
        self.emit_restore_general();
        self.emit_restore_vectors(S2);
        self.asm.ldr(3, S2, SP, frame::THUNK_LINK);
        self.asm.ret();
    }
}
