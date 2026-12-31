//! Execution of an instruction whose element the inline TLB does not have.
//!
//! The instruction works on a copy of its element in the frame of the region. A
//! load helper fills the copy, and a store helper writes it back. An instruction
//! that only reads continues in the hot code with the address of the copy. For
//! the others, the end of the region has the instruction once more, in front of
//! the call that writes the copy back. If a helper refuses the access, the
//! region leaves with the registers and flags from in front of the instruction.
//!
//! A translation that is called returns to this second instruction instead of
//! the first one. The NOP behind the call contains the distance.

use super::super::super::{X86_64Lowerer, X86Emitter};
use super::super::access_helper::AccessHelper;
use super::super::shared::SharedCode;
use super::super::status_flags::{AccessFlags, KnownFlags};
use super::HostAccess;
use super::probe::{HostProbe, HostTranslation, Miss};
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_STATE_PTR_AT_RBP};
use rax_smir::ir::types::{DispSize, OpWidth};

/// NOP with a displacement of 32 bits, and the position of that displacement.
pub(super) const NOP_WITH_FIELD: [u8; 7] = [0x0F, 0x1F, 0x80, 0, 0, 0, 0];
const NOP_FIELD: i32 = 3;

/// Displacements of the words of a miss from the frame pointer.
#[derive(Clone, Copy)]
pub(super) struct ElementSlots {
    /// The copy.
    pub(super) element: i32,
    /// Linear address of the element.
    pub(super) address: i32,
    /// Return address that names the instruction in the table of the accesses.
    pub(super) site: i32,
}

/// An instruction that needs code at the end of the region.
pub(in super::super::super) struct HostMiss {
    pub(super) access: HostAccess,
    pub(super) probe: HostProbe,
    /// Hot code behind the instruction, which releases the address register.
    pub(super) resume: usize,
    /// Completed instructions in front of it that no code has counted.
    pub(super) retired: i32,
}

impl X86_64Lowerer {
    fn element_slots(&self) -> ElementSlots {
        self.host_operands
            .slots
            .expect("a region with such an instruction has the slots")
    }

    /// Emit the code of a miss at the end of the region.
    pub(in super::super::super) fn emit_host_miss(
        &mut self,
        miss: &HostMiss,
    ) -> Result<(), LowerError> {
        let mut translation = miss.probe.translation;
        if !translation.element.writes() {
            // The hot code restores the flags.
            translation.flags = AccessFlags::Park;
        }
        match miss.probe.miss {
            Miss::Jump { field, hit } => {
                self.patch_rel32_to_current(field)?;
                self.emit_missed_flags(&miss.probe.known, &translation.registers);
                self.emit_shared_call(SharedCode::HostElement(translation));
                self.unpublished_retirement = miss.retired;
                self.record_access_site(miss.access.guest_pc);
                if !translation.element.writes() {
                    return self.emit_jump_back(&[0xE9], hit);
                }
            }
            Miss::Call(return_address) => {
                let target = self.code.position();
                let distance = i32::try_from(target - return_address).map_err(|_| {
                    LowerError::RelocationOutOfRange {
                        offset: return_address,
                        target,
                    }
                })?;
                self.code
                    .patch_i32(return_address + NOP_FIELD as usize, distance);
            }
        }
        self.emit_host_instruction(&miss.access, &translation.registers);
        let registers = translation.registers;
        self.emit_shared_call(SharedCode::HostStore {
            saved: registers.saves_address().then_some(registers.address),
            size: translation.size,
        });
        self.emit_jump_back(&[0xE9], miss.resume)
    }

    /// Replace the linear address with the address of the copy, inside the frame
    /// of the probe. The return address is above this frame if the translation
    /// `is_called`, and below it otherwise.
    ///
    /// For an instruction that writes its element, this returns behind the frame
    /// with the flags where the instruction expects them. For the others, a hit
    /// continues in the same way.
    pub(in super::super) fn emit_host_element_body(
        &mut self,
        translation: HostTranslation,
        is_called: bool,
    ) {
        let HostTranslation {
            registers,
            element,
            size,
            ..
        } = translation;
        let slots = self.element_slots();
        let (rsp, rbp) = (PhysReg::Rsp, PhysReg::Rbp);
        let frame = 8 * (i32::from(registers.saves_entry()) + i32::from(registers.saves_tag()));
        let return_address = if is_called { frame } else { 0 };

        let refused = element.reads().then(|| {
            // The frame and the return address, and the address register above.
            let depth = frame + 8 + 8 * i32::from(registers.saves_address());
            self.emit_element_transfer(size, Some(registers.address), depth);
            self.emit_short_jump(0x74) // jz .refused
        });
        let mut emitter = X86Emitter::new(&mut self.code);
        if element.writes() {
            let (entry, tag) = (registers.entry, registers.tag);
            emitter.emit_mov_mr(rbp, slots.address, registers.address, OpWidth::W64);
            emitter.emit_mov_rm(entry, rsp, return_address, OpWidth::W64);
            emitter.emit_mov_mr(rbp, slots.site, entry, OpWidth::W64);
            if is_called {
                let near = DispSize::Auto;
                let (from, to) = (OpWidth::W32, OpWidth::W64);
                emitter.emit_movsx_rm_disp(tag, entry, NOP_FIELD, near, from, to);
                emitter.emit_add_rr(entry, tag, OpWidth::W64);
                emitter.emit_mov_mr(rsp, return_address, entry, OpWidth::W64);
            }
        }
        emitter.emit_lea(registers.address, rbp, slots.element);
        // The flags are in the slot.
        let known = KnownFlags::default();
        if is_called {
            self.emit_host_release(&translation, &known);
        } else if element.writes() {
            X86Emitter::new(&mut self.code).emit_lea(rsp, rsp, 8);
            self.emit_host_release(&translation, &known);
            self.emit_push_frame_word(slots.site);
        }
        self.code.emit_u8(0xC3); // ret

        let Some(refused) = refused else {
            return;
        };
        self.patch_short_jump(refused);
        let below_frame = if is_called { 0 } else { 8 };
        let mut emitter = X86Emitter::new(&mut self.code);
        if registers.saves_entry() {
            let offset = below_frame + 8 * i32::from(registers.saves_tag());
            emitter.emit_mov_rm(registers.entry, rsp, offset, OpWidth::W64);
        }
        if registers.saves_tag() {
            emitter.emit_mov_rm(registers.tag, rsp, below_frame, OpWidth::W64);
        }
        if registers.saves_address() {
            emitter.emit_mov_rm(registers.address, rsp, frame + 8, OpWidth::W64);
        }
        emitter.emit_push(PhysReg::Rsi);
        emitter.emit_push(PhysReg::Rdi);
        self.emit_push_stack_word(16 + return_address);
        self.emit_host_fault();
    }

    /// Body of [`SharedCode::HostStore`]. Write the copy back. Every guest
    /// register but the one of the address is live. The host has the flags of
    /// the instruction, or none of the guest.
    pub(in super::super) fn emit_host_store_body(&mut self, saved: Option<PhysReg>, size: u8) {
        const FLAGS: i32 = 8;
        let slots = self.element_slots();
        self.code.emit_u8(0x9C); // pushfq
        // Above the flags are the return address and the address register.
        let depth = FLAGS + 8 + 8 * i32::from(saved.is_some());
        self.emit_element_transfer(size, None, depth);
        let refused = self.emit_short_jump(0x74); // jz .refused
        self.code.emit_u8(0x9D); // popfq
        self.code.emit_u8(0xC3); // ret

        // The instruction has changed no register, and the slot has the flags
        // from in front of it.
        self.patch_short_jump(refused);
        let mut emitter = X86Emitter::new(&mut self.code);
        if let Some(address) = saved {
            emitter.emit_mov_rm(address, PhysReg::Rsp, FLAGS + 8, OpWidth::W64);
        }
        emitter.emit_push(PhysReg::Rsi);
        emitter.emit_push(PhysReg::Rdi);
        self.emit_push_frame_word(slots.site);
        self.emit_host_fault();
    }

    /// Leave the region. The stack has the guest RSI and RDI and the address
    /// that names the instruction. All other guest registers are live.
    fn emit_host_fault(&mut self) {
        X86Emitter::new(&mut self.code).emit_push(PhysReg::Rax);
        self.emit_push_frame_word(self.flags_slot());
        self.emit_shared_jump(SharedCode::CalledFault);
    }

    /// Load the copy from the linear address in `source`, or write it back to
    /// the one in its slot. `depth` bytes of the region are on the stack. ZF is
    /// set if the helper refuses the access. No register changes.
    fn emit_element_transfer(&mut self, size: u8, source: Option<PhysReg>, depth: i32) {
        let slots = self.element_slots();
        let (rax, rsi, rdi, rsp, rbp) = (
            PhysReg::Rax,
            PhysReg::Rsi,
            PhysReg::Rdi,
            PhysReg::Rsp,
            PhysReg::Rbp,
        );
        // The call expects a stack pointer that is a multiple of 16.
        let padding = (depth + 3 * 8) & 8;
        let mut emitter = X86Emitter::new(&mut self.code);
        for register in [rax, rsi, rdi] {
            emitter.emit_push(register);
        }
        let helper = if let Some(source) = source {
            emitter.emit_mov_rr(rsi, source, OpWidth::W64);
            let signed = false;
            AccessHelper::Load { size, signed }
        } else {
            emitter.emit_mov_rm(rsi, rbp, slots.address, OpWidth::W64);
            emitter.emit_mov_rm(rax, rbp, slots.element, OpWidth::W64);
            AccessHelper::Store { size }
        };
        if padding != 0 {
            emitter.emit_lea(rsp, rsp, -padding);
        }
        self.emit_shared_call(SharedCode::Access(helper));
        let mut emitter = X86Emitter::new(&mut self.code);
        if padding != 0 {
            emitter.emit_lea(rsp, rsp, padding);
        }
        if source.is_some() {
            emitter.emit_mov_mr(rbp, slots.element, rax, OpWidth::W64);
        }
        for register in [rdi, rsi, rax] {
            emitter.emit_pop(register);
        }
    }

    /// `push [rsp + offset]`
    fn emit_push_stack_word(&mut self, offset: i32) {
        self.code.emit_bytes(&[0xFF, 0x74, 0x24, offset as u8]);
    }
}
