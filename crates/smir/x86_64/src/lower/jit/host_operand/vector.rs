//! Vector instructions on the host address of their memory operand.
//!
//! In a region with borrowed registers, or with a translation in the frame, an
//! instruction needs no frame of its own around the probe. A miss builds the
//! frame that the shared helper call expects, transfers the operand between
//! guest memory and `GuestRegs.vector_scratch`, and lets the instruction use
//! that slot. Regions without these registers have the form of
//! `jit/vector_operand.rs`.

use super::super::super::{X86_64Lowerer, X86Emitter};
use super::super::compact::resident;
use super::super::fast_tlb::host_supports_lahf_lm;
use super::super::fast_tlb_vector::VectorMemAccess;
use super::super::shared_pages::PageRole;
use super::super::status_flags::KnownFlags;
use super::super::vector_operand::{OperandInstruction, OperandResult, with_operand};
use super::borrowed::names_vector;
use super::probe::{ElementUse, HostTranslation, ProbeRegisters};
use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_VECTOR_SCRATCH_OFFSET, X86_GUEST_ZMM_OFFSET, X86_STATE_PTR_AT_RBP,
};
use rax_smir::ir::types::{Address, BlockId, DispSize, OpWidth};
use rax_smir::ir::{SmirBlock, X86InstructionBytes};

/// What the code of an access executes.
#[derive(Clone, Copy)]
enum VectorWork {
    Instruction {
        instruction: X86InstructionBytes,
        narrow_leaf: bool,
        result: OperandResult,
    },
    /// Move between memory and the `resident` bytes that a host register has of
    /// the guest register.
    Move {
        access: VectorMemAccess,
        resident: u32,
    },
}

/// A vector instruction with one memory operand.
#[derive(Clone, Copy)]
pub(in super::super) struct VectorHostAccess {
    guest_pc: u64,
    is_load: bool,
    size: u32,
    /// As in [`OperandInstruction`].
    alignment: u8,
    work: VectorWork,
}

/// The code of a miss, which the end of the region contains.
pub(super) struct VectorMiss {
    access: VectorHostAccess,
    translation: HostTranslation,
    known: KnownFlags,
    /// `rel32` field of the jump to this code.
    field: usize,
    /// Hot code of a hit in front of the instruction, and behind it.
    hit: usize,
    resume: usize,
    /// Completed instructions in front of the access that no code has counted.
    retired: i32,
}

impl VectorHostAccess {
    pub(in super::super) fn of(operand: &OperandInstruction) -> Self {
        Self {
            guest_pc: operand.guest_pc,
            is_load: operand.is_load,
            size: operand.size,
            alignment: operand.alignment,
            work: VectorWork::Instruction {
                instruction: operand.instruction,
                narrow_leaf: operand.narrow_leaf,
                result: operand.result,
            },
        }
    }

    pub(in super::super) fn of_move(access: VectorMemAccess, resident: u32) -> Self {
        Self {
            guest_pc: access.guest_pc,
            is_load: access.is_load,
            size: access.size,
            alignment: access.alignment,
            work: VectorWork::Move { access, resident },
        }
    }

    /// Guest general-purpose register that the instruction writes.
    fn destination(&self) -> Option<u8> {
        match self.work {
            VectorWork::Instruction {
                result: OperandResult::Register(register),
                ..
            } => Some(register),
            _ => None,
        }
    }
}

impl VectorWork {
    /// The same work on the operand at `base`. A guest register in the state
    /// receives its result through `destination`.
    fn at(self, base: PhysReg, destination: Option<PhysReg>) -> Option<Self> {
        match self {
            Self::Instruction {
                instruction,
                narrow_leaf,
                result,
            } => Some(Self::Instruction {
                instruction: with_operand(&instruction, base, destination)?,
                narrow_leaf,
                result,
            }),
            work => Some(work),
        }
    }
}

impl X86_64Lowerer {
    /// Whether the memory operand of the only instruction of the block can use
    /// the form of this module.
    pub(super) fn is_vector_operand(&self, block: &SmirBlock) -> bool {
        self.has_vector_operands()
            && self
                .x86_instruction_bytes
                .get(&(block.id, block.guest_pc))
                .is_some_and(|bytes| {
                    names_vector(bytes.as_slice())
                        && with_operand(bytes, PhysReg::Rsi, None).is_some()
                })
    }

    fn has_vector_operands(&self) -> bool {
        !self.host_operands.is_disabled
            && host_supports_lahf_lm()
            && self.resident_vector_bytes(true).is_some()
    }

    /// Let the vector access or the transfer of a block share its translation, if it
    /// has a role in that.
    pub(in super::super::super) fn begin_operand_role(&mut self, role: Option<PageRole>) {
        self.host_operands.operand_role = role;
    }

    /// Slot of the frame with the translation for the transfer of the block.
    pub(in super::super::super) fn take_transfer_pin(&mut self) -> Option<i32> {
        match self.host_operands.operand_role {
            Some(PageRole::Follow(pin)) => {
                self.host_operands.operand_role = None;
                Some(pin)
            }
            _ => None,
        }
    }

    /// Refuse a block that has used another form in spite of its role. The code
    /// around it expects that it uses the translation of another block, or that it
    /// has left its own. The next attempt does without this block.
    pub(in super::super::super) fn end_operand_role(
        &mut self,
        block: BlockId,
    ) -> Result<(), LowerError> {
        if self.host_operands.operand_role.take().is_none() {
            return Ok(());
        }
        let block = self.original_block(block);
        self.host_operands.refused_pins.insert(block);
        Err(LowerError::UnsupportedOp {
            op: "memory operand that cannot share its translation".to_string(),
        })
    }

    /// Emit the access in the form of this module. Returns false without any code
    /// if it has none.
    pub(in super::super) fn try_emit_vector_host_access(
        &mut self,
        access: &VectorHostAccess,
        addr: &Address,
    ) -> Result<bool, LowerError> {
        let role = self.host_operands.operand_role;
        let is_pinned = matches!(role, Some(PageRole::Follow(_)));
        if !self.has_vector_operands()
            || self.shared_code.is_none()
            || !self.in_lower_function
            || role.is_none() && self.compact_block
            || matches!(
                access.work,
                VectorWork::Instruction {
                    result: OperandResult::TestFlags,
                    ..
                }
            )
        {
            return Ok(false);
        }
        let Some(address) = self.classify_fast_tlb_addr(addr) else {
            return Ok(false);
        };
        let address = address.parts();
        let index = address.index.map(|(register, _)| register);
        let involved = [address.base, index, access.destination()];
        let registers = self.probe_registers(|register| {
            let guest = involved.iter().flatten();
            guest.copied().filter_map(resident).any(|r| r == register)
        });
        let scratch = registers.scratch();
        let in_state = access
            .destination()
            .is_some_and(|register| resident(register).is_none());
        if !self.can_form_host_address(&address, &registers)
            || scratch.is_none() && (!is_pinned || in_state)
        {
            return Ok(false);
        }
        let destination = scratch.filter(|_| in_state);
        let Some(work) = access.work.at(registers.address, destination) else {
            return Ok(false);
        };
        let access = VectorHostAccess { work, ..*access };

        match self.host_operands.operand_role.take() {
            Some(PageRole::Follow(pin)) => {
                self.emit_pinned_address(&registers, &address, pin);
                self.emit_vector_work(&access, &registers)?;
                self.emit_vector_result(&access, &registers);
                self.emit_host_probe_end(&registers);
                return Ok(true);
            }
            Some(PageRole::Lead(lead)) => {
                let lookup = self.emit_leading_lookup(&address, &lead)?;
                self.emit_lent_release(&lookup);
                self.emit_vector_work(&access, &registers)?;
                self.emit_vector_result(&access, &registers);
                return Ok(true);
            }
            None => {}
        }
        self.emit_host_address(&address, &registers);
        let (flags, known) = self.inline_access_flags(scratch.is_some());
        let translation = HostTranslation {
            registers,
            element: if access.is_load {
                ElementUse::Read
            } else {
                ElementUse::Write
            },
            size: access.size as u8,
            alignment: access.alignment,
            flags,
        };
        let field = self.emit_host_translation(translation, &known, None);
        let hit = self.code.position();
        self.emit_host_release(&translation, &known);
        self.emit_vector_work(&access, &registers)?;
        let resume = self.code.position();
        self.emit_vector_result(&access, &registers);
        self.host_operands.vector_misses.push(VectorMiss {
            access,
            translation,
            known,
            field,
            hit,
            resume,
            retired: self.unpublished_retirement,
        });
        Ok(true)
    }

    /// Emit the instruction with the operand at `registers.address`.
    fn emit_vector_work(
        &mut self,
        access: &VectorHostAccess,
        registers: &ProbeRegisters,
    ) -> Result<(), LowerError> {
        match access.work {
            VectorWork::Instruction {
                instruction,
                narrow_leaf,
                ..
            } => self.emit_rewritten_operand(narrow_leaf, &instruction),
            VectorWork::Move { access, resident } => {
                self.emit_resident_vector_move(&access, resident, registers.address);
                Ok(())
            }
        }
    }

    /// Complete the state of the guest behind the instruction. The register of
    /// the address is free. No flag changes.
    fn emit_vector_result(&mut self, access: &VectorHostAccess, registers: &ProbeRegisters) {
        if let Some(destination) = access.destination()
            && resident(destination).is_none()
        {
            self.emit_end_host_result(destination, registers.expect_scratch(), registers);
        }
        let VectorWork::Move { access, resident } = access.work else {
            return;
        };
        if !access.is_load || !access.zero_upper {
            return;
        }
        let state = registers.state.unwrap_or(registers.address);
        let mut emitter = X86Emitter::new(&mut self.code);
        if registers.state.is_none() {
            emitter.emit_mov_rm(state, PhysReg::Rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
        }
        let slot = X86_GUEST_ZMM_OFFSET + i32::from(access.index) * 64;
        for offset in (slot + resident as i32..slot + 64).step_by(8) {
            emitter.emit_mov_mi_disp(state, offset, DispSize::Auto, 0, OpWidth::W64);
        }
    }

    /// Emit the misses of the region.
    pub(in super::super) fn emit_vector_misses(&mut self) -> Result<(), LowerError> {
        for miss in std::mem::take(&mut self.host_operands.vector_misses) {
            self.patch_rel32_to_current(miss.field)?;
            self.unpublished_retirement = miss.retired;
            self.emit_vector_miss(&miss)?;
        }
        Ok(())
    }

    /// The register of the address has the linear address.
    fn emit_vector_miss(&mut self, miss: &VectorMiss) -> Result<(), LowerError> {
        const FRAME: [PhysReg; 3] = [PhysReg::Rax, PhysReg::Rsi, PhysReg::Rdi];
        let VectorMiss {
            access,
            translation,
            known,
            ..
        } = miss;
        let registers = &translation.registers;
        let (address, width) = (registers.address, OpWidth::W64);
        self.emit_missed_flags(known, registers);
        let mut emitter = X86Emitter::new(&mut self.code);
        for register in FRAME {
            emitter.emit_push(register);
        }
        self.emit_push_frame_word(self.flags_slot());
        X86Emitter::new(&mut self.code).emit_mov_rr(PhysReg::Rsi, address, width);
        let misaligned = self.emit_operand_alignment_test(access.alignment);

        // The slot holds no guest state. A load reads its operand there or, behind the
        // lookup of two pages, at the address in RSI.
        let slot = X86_GUEST_VECTOR_SCRATCH_OFFSET;
        if !access.is_load {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(address, PhysReg::Rbp, X86_STATE_PTR_AT_RBP, width);
            emitter.emit_lea(address, address, slot);
            self.emit_vector_work(access, registers)?;
        }
        let in_two_pages = self.emit_operand_in_two_pages(access.is_load, access.size);
        let refused = self.emit_operand_transfer(access.is_load, access.size);
        if access.is_load {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(PhysReg::Rsi, PhysReg::Rbp, X86_STATE_PTR_AT_RBP, width);
            emitter.emit_lea(PhysReg::Rsi, PhysReg::Rsi, slot);
        }
        if let Some(jump) = in_two_pages {
            self.patch_short_jump(jump);
        }
        let mut emitter = X86Emitter::new(&mut self.code);
        if access.is_load {
            emitter.emit_mov_rr(address, PhysReg::Rsi, width);
        }
        emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 8);
        for register in FRAME.into_iter().rev() {
            emitter.emit_pop(register);
        }
        if access.is_load {
            self.emit_jump_back(&[0xE9], miss.hit)?;
        } else {
            self.emit_host_release(translation, &KnownFlags::default());
            self.emit_jump_back(&[0xE9], miss.resume)?;
        }

        self.patch_short_jump(refused);
        if let Some(jump) = misaligned {
            self.patch_short_jump(jump);
        }
        self.emit_access_fault(access.guest_pc, 0);
        Ok(())
    }
}
