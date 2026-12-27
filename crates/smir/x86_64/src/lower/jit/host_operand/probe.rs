//! Translation of a guest address to the host address of its element.
//!
//! The probe uses the borrowed registers of the region first. It saves guest
//! registers for the ones that are missing, and it returns all but the address
//! before the instruction executes. A block outside of loops calls the
//! translation.

use super::super::super::{X86_64Lowerer, X86Emitter};
use super::super::compact::resident;
use super::super::fast_tlb::{AddressParts, NarrowOffset};
use super::super::shared::SharedCode;
use super::super::status_flags::AccessFlags;
use super::miss::NOP_WITH_FIELD;
use crate::regalloc::PhysReg;
use crate::{X86_GUEST_READ_TLB_OFFSET, X86_GUEST_WRITE_TLB_OFFSET, X86_STATE_PTR_AT_RBP};
use rax_smir::ir::ops::X86AluEncoding;
use rax_smir::ir::types::{DispSize, OpWidth};

/// Registers of a probe. The first `borrowed` ones hold no guest register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct ProbeRegisters {
    /// The linear address, and behind a hit the host address.
    pub(super) address: PhysReg,
    /// The entry of the table.
    pub(super) entry: PhysReg,
    /// The page of the last byte. This is RAX unless it is borrowed.
    pub(super) tag: PhysReg,
    /// The state pointer in the whole region.
    state: Option<PhysReg>,
    borrowed: u8,
}

impl ProbeRegisters {
    pub(super) fn saves_address(&self) -> bool {
        self.borrowed < 1
    }

    pub(super) fn saves_entry(&self) -> bool {
        self.borrowed < 2
    }

    pub(super) fn saves_tag(&self) -> bool {
        self.borrowed < 3
    }

    /// A register that is free in front of the probe and behind it.
    pub(super) fn scratch(&self) -> Option<PhysReg> {
        (!self.saves_tag()).then_some(self.entry)
    }

    pub(super) fn expect_scratch(&self) -> PhysReg {
        self.scratch()
            .expect("only an access with borrowed registers has such an operand")
    }
}

/// What an instruction does with its element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ElementUse {
    Read,
    Write,
    /// It writes a value that depends on the old one.
    Update,
}

impl ElementUse {
    pub(super) fn reads(self) -> bool {
        self != Self::Write
    }

    pub(super) fn writes(self) -> bool {
        self != Self::Read
    }
}

/// A translation that a region contains once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct HostTranslation {
    pub(super) registers: ProbeRegisters,
    pub(super) element: ElementUse,
    pub(super) size: u8,
    pub(super) flags: AccessFlags,
}

/// A probe, with what the code of its miss needs.
pub(super) struct HostProbe {
    pub(super) translation: HostTranslation,
    pub(super) miss: Miss,
}

impl HostProbe {
    /// Whether the end of the region has code for a miss. A called translation
    /// of an element that the instruction only reads handles it alone.
    pub(super) fn needs_code(&self) -> bool {
        matches!(self.miss, Miss::Jump { .. }) || self.translation.element.writes()
    }
}

#[derive(Clone, Copy)]
pub(super) enum Miss {
    /// `rel32` field of a jump inside the frame of the probe, and the code of a
    /// hit that releases this frame.
    Jump { field: usize, hit: usize },
    /// Return address of the called translation. The NOP of an instruction that
    /// writes its element is there.
    Call(usize),
}

impl X86_64Lowerer {
    /// Registers for a probe of an instruction with the `involved` ones.
    pub(super) fn probe_registers(&self, involved: impl Fn(PhysReg) -> bool) -> ProbeRegisters {
        const CANDIDATES: [PhysReg; 5] = [
            PhysReg::Rsi,
            PhysReg::Rdi,
            PhysReg::Rdx,
            PhysReg::Rbx,
            PhysReg::Rcx,
        ];
        let borrowed = self.host_operands.borrowed.registers();
        // An instruction has at most three registers.
        let address = borrowed.first().copied().unwrap_or_else(|| {
            CANDIDATES
                .into_iter()
                .find(|&candidate| !involved(candidate))
                .unwrap_or(PhysReg::Rcx)
        });
        let entry = borrowed.get(1).copied().unwrap_or(match address {
            PhysReg::Rdi => PhysReg::Rsi,
            _ => PhysReg::Rdi,
        });
        ProbeRegisters {
            address,
            entry,
            tag: borrowed.get(2).copied().unwrap_or(PhysReg::Rax),
            state: borrowed.get(3).copied(),
            borrowed: borrowed.len().min(3) as u8,
        }
    }

    /// Whether [`Self::emit_host_address`] has code for the address.
    pub(super) fn can_form_host_address(
        &self,
        address: &AddressParts,
        registers: &ProbeRegisters,
    ) -> bool {
        let is_absolute =
            address.segment.is_none() && address.base.is_none() && address.index.is_none();
        if !is_absolute && address.bits.is_none() && i32::try_from(address.displacement).is_err() {
            return false;
        }
        if registers.scratch().is_some() {
            return true;
        }
        let in_state = |register: Option<u8>| register.is_some_and(|r| resident(r).is_none());
        let base_in_state = in_state(address.base);
        let index_in_state = in_state(address.index.map(|(register, _)| register));
        if address.segment.is_some() {
            return address.bits.is_none()
                && !self.has_narrow_linear_addresses()
                && !base_in_state
                && !index_in_state;
        }
        !(base_in_state && index_in_state)
    }

    fn has_narrow_linear_addresses(&self) -> bool {
        self.x86_mode32 || self.x86_mode16
    }

    /// Load a word of the state. No flag changes.
    pub(super) fn emit_host_load_state(
        &mut self,
        to: PhysReg,
        offset: i32,
        width: OpWidth,
        registers: &ProbeRegisters,
    ) {
        let mut emitter = X86Emitter::new(&mut self.code);
        let base = registers.state.unwrap_or_else(|| {
            emitter.emit_mov_rm(to, PhysReg::Rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
            to
        });
        emitter.emit_mov_rm(to, base, offset, width);
    }

    /// Register with the state pointer behind a probe with borrowed registers.
    pub(super) fn emit_host_state_pointer(&mut self, registers: &ProbeRegisters) -> PhysReg {
        registers.state.unwrap_or_else(|| {
            X86Emitter::new(&mut self.code).emit_mov_rm(
                registers.tag,
                PhysReg::Rbp,
                X86_STATE_PTR_AT_RBP,
                OpWidth::W64,
            );
            registers.tag
        })
    }

    /// Compute the linear address. All guest registers but the one that the
    /// address replaces are live, and no flag changes.
    fn emit_host_address(&mut self, address: &AddressParts, registers: &ProbeRegisters) {
        let to = registers.address;
        let near = DispSize::Auto;
        let displacement = address.displacement as i32;
        let linear_width = if self.has_narrow_linear_addresses() {
            OpWidth::W32
        } else {
            OpWidth::W64
        };

        if let (Some(segment), None) = (address.segment, registers.scratch()) {
            self.emit_host_load_state(to, segment, OpWidth::W64, registers);
            let base = address.base.and_then(resident);
            let index = address
                .index
                .and_then(|(register, shift)| Some((resident(register)?, 1u8 << shift)));
            let mut emitter = X86Emitter::new(&mut self.code);
            match (base, index) {
                (Some(base), Some((index, scale))) => {
                    emitter.emit_lea_sib(to, Some(to), base, 1, 0);
                    emitter.emit_lea_sib(to, Some(to), index, scale, displacement);
                }
                (Some(base), None) => emitter.emit_lea_sib(to, Some(to), base, 1, displacement),
                (None, Some((index, scale))) => {
                    emitter.emit_lea_sib(to, Some(to), index, scale, displacement);
                }
                (None, None) if displacement != 0 => emitter.emit_lea(to, to, displacement),
                (None, None) => {}
            }
            return;
        }

        // An operation of 32 bits wraps the offset, and clears the upper half.
        let width = match address.bits {
            Some(_) => OpWidth::W32,
            None => linear_width,
        };
        let base = address.base.map(|register| {
            resident(register).unwrap_or_else(|| {
                self.emit_host_load_state(to, i32::from(register) * 8, width, registers);
                to
            })
        });
        let index = address.index.map(|(register, shift)| {
            let host = resident(register).unwrap_or_else(|| {
                let free = if base == Some(to) {
                    registers.expect_scratch()
                } else {
                    to
                };
                self.emit_host_load_state(free, i32::from(register) * 8, width, registers);
                free
            });
            (host, 1u8 << shift)
        });
        let mut emitter = X86Emitter::new(&mut self.code);
        match (base, index) {
            (None, None) => {
                let absolute = match width {
                    OpWidth::W32 => u64::from(address.displacement as u32),
                    _ => address.displacement as u64,
                };
                self.emit_movabs(to.encoding(), absolute);
            }
            (Some(base), None) if displacement == 0 => {
                if base != to {
                    emitter.emit_mov_rr(to, base, width);
                }
            }
            (Some(base), None) => emitter.emit_lea_disp_width(to, base, displacement, near, width),
            (base, Some((index, scale))) => {
                emitter.emit_lea_sib_disp_width(to, base, index, scale, displacement, near, width);
            }
        }
        if address.bits == Some(NarrowOffset::Bits16) {
            X86Emitter::new(&mut self.code).emit_movzx(to, to, OpWidth::W16, OpWidth::W32);
        }
        if let Some(segment) = address.segment {
            let scratch = registers.expect_scratch();
            self.emit_host_load_state(scratch, segment, OpWidth::W64, registers);
            X86Emitter::new(&mut self.code).emit_lea_sib_disp_width(
                to,
                Some(to),
                scratch,
                1,
                0,
                near,
                linear_width,
            );
        }
    }

    /// Translate the address of the element of the instruction at `guest_pc`.
    /// Behind this, the register of the address has its host address, and every
    /// other guest register is live. The flags are those of the guest unless
    /// the block leaves them in their slot.
    pub(super) fn emit_host_probe(
        &mut self,
        registers: ProbeRegisters,
        address: &AddressParts,
        element: ElementUse,
        size: u8,
        guest_pc: u64,
    ) -> HostProbe {
        if registers.saves_address() {
            X86Emitter::new(&mut self.code).emit_push(registers.address);
        }
        self.emit_host_address(address, &registers);
        let translation = HostTranslation {
            registers,
            element,
            size,
            flags: self.shared_access_flags(),
        };
        let miss = if self.compact_block {
            self.emit_shared_call(SharedCode::HostAddress(translation));
            self.record_access_site(guest_pc);
            let return_address = self.code.position();
            if element.writes() {
                self.code.emit_bytes(&NOP_WITH_FIELD);
            }
            Miss::Call(return_address)
        } else {
            let field = self.emit_host_translation(translation);
            let hit = self.code.position();
            self.emit_host_release(&translation);
            Miss::Jump { field, hit }
        };
        HostProbe { translation, miss }
    }

    /// Return the register of the address to the guest, behind the instruction.
    pub(super) fn emit_host_probe_end(&mut self, registers: &ProbeRegisters) {
        if registers.saves_address() {
            X86Emitter::new(&mut self.code).emit_pop(registers.address);
        }
    }

    /// Replace the linear address with the host address, or leave through the
    /// jump whose `rel32` field this returns. The frame is on the stack in both
    /// cases, and the flags of the guest are in their slot.
    fn emit_host_translation(&mut self, translation: HostTranslation) -> usize {
        let HostTranslation {
            registers,
            element,
            size,
            flags,
        } = translation;
        let ProbeRegisters {
            address,
            entry,
            tag,
            ..
        } = registers;
        // A page that permits stores permits loads as well.
        let table = if element.writes() {
            X86_GUEST_WRITE_TLB_OFFSET
        } else {
            X86_GUEST_READ_TLB_OFFSET
        };
        let mut emitter = X86Emitter::new(&mut self.code);
        if registers.saves_entry() {
            emitter.emit_push(entry);
        }
        if registers.saves_tag() {
            emitter.emit_push(tag);
        }
        if matches!(flags, AccessFlags::Restore | AccessFlags::Park) {
            self.emit_host_save_flags(&registers);
        }

        // `emit_tlb_lookup` explains why the comparison of the last page also
        // finds an access that crosses into the next one.
        let (near, width, encoding) = (DispSize::Auto, OpWidth::W64, X86AluEncoding::RegRm);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rr(entry, address, OpWidth::W32);
        emitter.emit_shr_ri(entry, 8, OpWidth::W32);
        emitter.emit_and_ri(entry, 0x3FF0, OpWidth::W32);
        let state = self.emit_host_state_pointer(&registers);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_alu_mem_disp(0x00, entry, state, table, near, width, encoding);
        if size > 1 {
            emitter.emit_lea(tag, address, i32::from(size) - 1);
        } else {
            emitter.emit_mov_rr(tag, address, width);
        }
        emitter.emit_and_ri(tag, -0x1000, width);
        emitter.emit_alu_mem_disp(0x38, tag, entry, 0, near, width, encoding);
        self.code.emit_bytes(&[0x0F, 0x85]); // jne .miss
        let miss = self.code.position();
        self.code.emit_u32(0);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_alu_mem_disp(0x00, address, entry, 8, near, width, encoding);
        miss
    }

    /// Body of [`SharedCode::HostAddress`], in front of the code for a miss.
    pub(in super::super) fn emit_host_translation_body(&mut self, translation: HostTranslation) {
        let miss = self.emit_host_translation(translation);
        self.emit_host_release(&translation);
        self.code.emit_u8(0xC3); // ret
        self.patch_jump_to_current(miss);
        self.emit_host_element_body(translation, true);
    }

    /// Leave the translation with the flags where the instruction expects them.
    pub(super) fn emit_host_release(&mut self, translation: &HostTranslation) {
        let HostTranslation {
            registers, flags, ..
        } = translation;
        if matches!(flags, AccessFlags::Restore | AccessFlags::Unpark) {
            self.emit_host_restore_flags(registers);
        }
        let mut emitter = X86Emitter::new(&mut self.code);
        if registers.saves_tag() {
            emitter.emit_pop(registers.tag);
        }
        if registers.saves_entry() {
            emitter.emit_pop(registers.entry);
        }
    }

    /// Store the flags of the guest in their slot. RAX is free if the frame has
    /// it, and otherwise moves to the register of the entry.
    fn emit_host_save_flags(&mut self, registers: &ProbeRegisters) {
        let slot = self.flags_slot();
        let rax = PhysReg::Rax;
        if !registers.saves_tag() {
            X86Emitter::new(&mut self.code).emit_mov_rr(registers.entry, rax, OpWidth::W64);
        }
        self.code.emit_u8(0x9F); // lahf        (AH = SF:ZF:0:AF:0:PF:1:CF)
        self.code.emit_bytes(&[0x0F, 0x90, 0xC0]); // seto al  (AL = OF)
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_mr(PhysReg::Rbp, slot, rax, OpWidth::W64);
        if !registers.saves_tag() {
            emitter.emit_mov_rr(rax, registers.entry, OpWidth::W64);
        }
    }

    /// Load the flags of the guest from their slot, with the same registers.
    fn emit_host_restore_flags(&mut self, registers: &ProbeRegisters) {
        let slot = self.flags_slot();
        let rax = PhysReg::Rax;
        let mut emitter = X86Emitter::new(&mut self.code);
        if !registers.saves_tag() {
            emitter.emit_mov_rr(registers.entry, rax, OpWidth::W64);
        }
        emitter.emit_mov_rm(rax, PhysReg::Rbp, slot, OpWidth::W64);
        self.code.emit_bytes(&[0x04, 0x7F]); // add al, 0x7F
        self.code.emit_u8(0x9E); // sahf
        if !registers.saves_tag() {
            X86Emitter::new(&mut self.code).emit_mov_rr(rax, registers.entry, OpWidth::W64);
        }
    }
}
