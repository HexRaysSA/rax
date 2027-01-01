//! Exits that can continue in another region without the run loop.
//!
//! A region that counts its instructions looks for the next one itself, and
//! continues there with the frame of the entry trampoline (see
//! `abi/x86_64/chain_link.rs` in `rax-smir`). A CALL, a RET, a jump and an exit
//! each have one sequence for this, which all of their places in the region share.
//!
//! The entry trampoline also keeps an address for exits on the host stack (see
//! `runtime/x86_64/chain.rs` in `rax-smir`). Other regions leave through it. The
//! code there continues in the region that starts at `exit_pc`, or returns to the
//! run loop.
//!
//! An exit takes one of these ways only if the region has completed an
//! instruction since its entry. A region that resumes where it has started would
//! otherwise repeat forever.

use std::collections::{HashMap, HashSet};
use std::mem::offset_of;

use super::super::{
    X86_64Lowerer, X86Cond, X86Emitter, X86VectorFrame, x86_near_return_terminal_shape_valid,
};
use super::access_helper::AccessHelper;
use super::fast_tlb::fast_tlb_live_phys_reg;
use super::host_operand::LentElement;
use super::host_supports_lahf_lm;
use super::shared::SharedCode;
use crate::LowerError;
use crate::regalloc::PhysReg;
use crate::{
    X86_GUEST_CR4_OFFSET, X86_GUEST_EXIT_PC_OFFSET, X86_GUEST_NEAR_TARGET_LIMIT_OFFSET,
    X86_GUEST_READ_TLB_OFFSET, X86_GUEST_WRITE_TLB_OFFSET,
};
use rax_smir::abi::x86_64::{
    GuestRegs, X86_CHAIN_SLOT_FACTOR, X86_CHAIN_SLOT_SHIFT, X86_LINK_ENTRY_AT_RBP,
    X86_LINK_FLAGS_AT_RBP, X86_LINK_PC_AT_RBP, X86_LINK_RETURN_AT_RBP, X86_LINK_SAVED_AT_RBP,
    X86_LINK_TARGET_AT_RBP, X86ChainEntry, X86LinkedEntry,
};
use rax_smir::ir::types::{Address, BlockId, DispSize, MemWidth, OpWidth, VReg};
use rax_smir::ir::{CallTarget, SmirBlock, SmirFunction, Terminator, X86LiftMode};

/// Bytes from the entry of a region for the trampoline to the one for a region
/// that keeps its frame.
const LINKED_ENTRY_DISTANCE: usize = 20;
/// Bytes from there to the entry for a region that leaves the guest MXCSR in the
/// host.
const MXCSR_LOAD_BYTES: usize = 19;

/// Registers of the sequences. The guest values are in the words at
/// [`X86_LINK_SAVED_AT_RBP`], in this order.
const LINK_REGISTERS: [PhysReg; 3] = [PhysReg::Rax, PhysReg::Rsi, PhysReg::Rdi];

const RAX: PhysReg = PhysReg::Rax;
const RSI: PhysReg = PhysReg::Rsi;
const RDI: PhysReg = PhysReg::Rdi;
const RBP: PhysReg = PhysReg::Rbp;
const W64: OpWidth = OpWidth::W64;

/// Offset of the guest RSP in the state.
const GUEST_RSP: i32 = 4 * 8;

/// Bytes of an entry of `GuestRegs::chain_table`.
const ENTRY_SIZE: usize = size_of::<X86ChainEntry>();

/// A place where the registers of a region change hands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Boundary {
    /// The region starts.
    Entry,
    /// The region ends, and the host gets its registers back.
    Exit,
    /// Another region follows, which can take over the guest MXCSR.
    Link,
}

/// What a sequence does besides the search for the region at its target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Link {
    /// Nothing. The transfer has no other effect, and no code starts at a target
    /// that it could not continue at.
    Exit,
    /// Check a computed target that no region starts at.
    Jump,
    /// Load the target from the guest stack and check it as above.
    Return { size: u8 },
    /// The same if the region has loaded the target.
    LoadedReturn { size: u8 },
}

/// Load of a return address from a page without an entry in the inline table.
struct MissedReturnAddress {
    size: u8,
    /// Position of the `rel32` field of the jump that leaves for it.
    miss: usize,
    /// Where it continues with the value in RSI.
    resume: usize,
}

impl X86_64Lowerer {
    /// Permit the region to continue in another one where it ends at a branch.
    /// The caller has to enter it through the trampoline of `ExecMem` and to set
    /// `GuestRegs::chain_limit`. A host without LAHF returns to the run loop.
    pub fn set_native_chaining(&mut self, on: bool) {
        self.native_chaining = on && host_supports_lahf_lm();
    }

    /// Exits that resume at the instruction that branches to them, because the
    /// native code cannot complete it.
    pub(in super::super) fn find_refusal_exits(
        func: &SmirFunction,
        exits: &HashMap<BlockId, u64>,
    ) -> HashSet<BlockId> {
        func.blocks
            .iter()
            .filter(|block| !exits.contains_key(&block.id))
            .flat_map(|block| {
                let targets = block.successors().into_iter();
                targets.filter(|target| exits.get(target) == Some(&block.guest_pc))
            })
            .collect()
    }

    /// Whether the region looks for the next one itself. No vector register of
    /// the host has a guest value there. Such a region has a
    /// [`Self::linked_entry`] behind each of its entries.
    pub fn has_links(&self) -> bool {
        self.native_chaining && self.x86_instruction_retirement && !self.exits_with_vectors()
    }

    /// Whether the host has the guest MXCSR between this region and another one that
    /// uses it.
    pub(in super::super) fn links_with_mxcsr(&self) -> bool {
        let uses_mxcsr = |frame: X86VectorFrame| frame.uses_mxcsr();
        self.has_links() && self.vector_frame.is_some_and(uses_mxcsr)
    }

    /// Where another region that keeps its frame continues, from each entry of this
    /// region on.
    pub fn linked_entry(&self) -> Option<X86LinkedEntry> {
        self.has_links().then(|| X86LinkedEntry {
            linked: LINKED_ENTRY_DISTANCE,
            with_mxcsr: self
                .links_with_mxcsr()
                .then_some(LINKED_ENTRY_DISTANCE + MXCSR_LOAD_BYTES),
        })
    }

    /// Whether the sequences for CALL and RET apply to a guest stack of this
    /// width and to operands of `width`.
    pub(in super::super) fn has_stack_links(&self, width: MemWidth, stack_width: OpWidth) -> bool {
        let widths = match self.x86_lift_mode() {
            X86LiftMode::Mode64 => (MemWidth::B8, OpWidth::W64),
            X86LiftMode::Mode32 if !self.x86_segmented => (MemWidth::B4, OpWidth::W32),
            X86LiftMode::Mode32 | X86LiftMode::Mode16 => return false,
        };
        self.has_links() && (width, stack_width) == widths
    }

    /// Save what the frame of a linked region does not have yet, in front of its
    /// second entry. Behind that one, load the guest MXCSR for the third entry.
    pub(in super::super) fn emit_linked_entry(&mut self) {
        let start = self.code.position();
        let [saved, ..] = X86_LINK_SAVED_AT_RBP;
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(RBP);
        emitter.emit_mov_rr(RBP, PhysReg::Rsp, W64);
        emitter.emit_mov_mr(RBP, saved, RAX, W64);
        self.emit_store_link_flags();
        X86Emitter::new(&mut self.code).emit_mov_rm(RAX, RBP, saved, W64);
        debug_assert_eq!(self.code.position() - start, LINKED_ENTRY_DISTANCE);

        if self.links_with_mxcsr() {
            let start = self.code.position();
            X86Emitter::new(&mut self.code).emit_mov_mr(RBP, saved, RAX, W64);
            self.emit_load_state_ptr_rax();
            self.emit_mxcsr_state(RAX, false);
            X86Emitter::new(&mut self.code).emit_mov_rm(RAX, RBP, saved, W64);
            debug_assert_eq!(self.code.position() - start, MXCSR_LOAD_BYTES);
        }
    }

    /// Store the status flags of the guest where the next region finds them. This
    /// changes RAX.
    fn emit_store_link_flags(&mut self) {
        self.code.emit_u8(0x9F); // lahf
        self.code.emit_bytes(&[0x0F, 0x90, 0xC0]); // seto al
        X86Emitter::new(&mut self.code).emit_mov_mr(RBP, X86_LINK_FLAGS_AT_RBP, RAX, W64);
    }

    /// Return the registers that the region has borrowed, and free those of the
    /// sequences. A count in the frame stays there up to the sequence.
    fn begin_link(&mut self) {
        let [_, saved, _] = X86_LINK_SAVED_AT_RBP;
        X86Emitter::new(&mut self.code).emit_mov_mr(RBP, saved, RSI, W64);
        self.begin_link_with_target();
    }

    /// The same where RSI is saved and has the target.
    fn begin_link_with_target(&mut self) {
        self.emit_region_registers(Boundary::Link);
        let [rax, _, rdi] = X86_LINK_SAVED_AT_RBP;
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_mr(RBP, rax, RAX, W64);
        emitter.emit_mov_mr(RBP, rdi, RDI, W64);
        if self.take_flags_for_link() {
            return;
        }
        match self.known_flag_setter() {
            Some(setter) => self.emit_link_recipe(&setter),
            None => self.emit_store_link_flags(),
        }
    }

    /// Continue at the guest PC in RSI. `retired` instructions are not counted
    /// yet.
    fn emit_link(&mut self, link: Link, retired: i32) {
        self.emit_movabs(RDI.encoding(), retired as u64);
        self.emit_shared_jump(SharedCode::Link(link));
    }

    /// Set the guest PC of the transfer. This changes RAX.
    fn emit_link_pc(&mut self, guest_pc: u64) {
        self.emit_movabs(RAX.encoding(), guest_pc);
        X86Emitter::new(&mut self.code).emit_mov_mr(RBP, X86_LINK_PC_AT_RBP, RAX, W64);
    }

    /// CALL from `call_pc` to `target`, which returns to `return_pc`. Requires
    /// [`Self::has_stack_links`]. `pin` is as in
    /// [`Self::emit_transfer_element`].
    pub(super) fn emit_call_link(
        &mut self,
        target: u64,
        return_pc: u64,
        call_pc: u64,
        pin: Option<i32>,
    ) {
        let size = self.near_operand_size();
        if let Some(element) = self.emit_link_element(-i32::from(size), size, true, pin) {
            self.emit_push_return_address(&element, return_pc, size);
            self.emit_exit_link(target, self.unpublished_retirement + 1);
            let Some(miss) = element.miss else {
                return;
            };
            self.patch_jump_to_current(miss);
            self.begin_parked_code();
        }
        self.begin_link();
        self.emit_movabs(RSI.encoding(), target);
        self.emit_linked_call(return_pc, call_pc, false);
    }

    /// Continue the CALL at `call_pc` to the guest PC in RSI behind the beginning of
    /// a link. `checks` whether this is a valid target.
    fn emit_linked_call(&mut self, return_pc: u64, call_pc: u64, checks: bool) {
        self.emit_link_pc(call_pc);
        self.emit_movabs(RAX.encoding(), return_pc);
        self.emit_movabs(RDI.encoding(), self.unpublished_retirement as u64 + 1);
        let size = self.near_operand_size();
        self.emit_shared_jump(SharedCode::LinkedCall { size, checks });
    }

    /// CALL from `call_pc` to the target in a register or in memory, which returns to
    /// `return_pc`. Requires [`Self::has_stack_links`]. The target is read and checked
    /// first, then the return address is stored, and only then RSP changes. A refused
    /// access and a target that raises #GP leave the region at `call_pc`.
    pub(super) fn emit_indirect_call_link(
        &mut self,
        target: &CallTarget,
        return_pc: u64,
        call_pc: u64,
    ) -> Result<(), LowerError> {
        let width = pointer_width(self.near_operand_size());
        if let CallTarget::Indirect(register) = *target {
            self.begin_link();
            self.emit_link_register(register)?;
            if width == OpWidth::W32 {
                X86Emitter::new(&mut self.code).emit_mov_rr(RSI, RSI, width);
            }
            self.emit_linked_call(return_pc, call_pc, true);
            return Ok(());
        }
        if let CallTarget::IndirectMem(address) = target
            && let Some(address) = self.classify_fast_tlb_addr(address)
        {
            let pin = self.take_transfer_pin();
            let size = self.near_operand_size();
            if let Some(element) = self.emit_transfer_element(&address.parts(), size, false, pin) {
                self.begin_link_with_loaded_target(&element, width);
                self.emit_linked_call(return_pc, call_pc, true);
                let Some(miss) = element.miss else {
                    return Ok(());
                };
                self.patch_jump_to_current(miss);
                self.begin_parked_code();
            }
        }
        self.emit_memory_call_target(target, call_pc)?;
        self.begin_link();
        X86Emitter::new(&mut self.code).emit_mov_rm(RSI, PhysReg::Rsp, 0, W64);
        self.emit_linked_call(return_pc, call_pc, true);
        Ok(())
    }

    /// Load the register of the guest into RSI behind the beginning of a link. This
    /// can change RAX.
    fn emit_link_register(&mut self, register: VReg) -> Result<(), LowerError> {
        let index = self.jit_arch_enc(register)?;
        let source = match LINK_REGISTERS.iter().position(|r| r.encoding() == index) {
            Some(place) => (RBP, X86_LINK_SAVED_AT_RBP[place]),
            None => {
                if let Some(register) = fast_tlb_live_phys_reg(index) {
                    X86Emitter::new(&mut self.code).emit_mov_rr(RSI, register, W64);
                    return Ok(());
                }
                self.emit_load_state_ptr_rax();
                (RAX, i32::from(index) * 8)
            }
        };
        X86Emitter::new(&mut self.code).emit_mov_rm(RSI, source.0, source.1, W64);
        Ok(())
    }

    /// RET at `guest_pc` without an immediate. Requires
    /// [`Self::has_stack_links`]. `pin` is as in
    /// [`Self::emit_transfer_element`].
    pub(in super::super) fn emit_return_link(&mut self, guest_pc: u64, pin: Option<i32>) {
        let size = self.near_operand_size();
        if let Some(element) = self.emit_link_element(0, size, false, pin) {
            self.begin_link_with_loaded_target(&element, pointer_width(size));
            self.emit_link_pc(guest_pc);
            let link = Link::LoadedReturn { size };
            self.emit_link(link, self.unpublished_retirement + 1);
            let Some(miss) = element.miss else {
                return;
            };
            self.patch_jump_to_current(miss);
            self.begin_parked_code();
        }
        self.begin_link();
        self.emit_link_pc(guest_pc);
        self.emit_link(Link::Return { size }, self.unpublished_retirement + 1);
    }

    /// Find the stack element of a CALL or a RET with the registers that the
    /// region lends, in code that runs more than once.
    fn emit_link_element(
        &mut self,
        offset: i32,
        size: u8,
        writes: bool,
        pin: Option<i32>,
    ) -> Option<LentElement> {
        if pin.is_none() && self.compact_block {
            return None;
        }
        self.use_stack_home();
        self.emit_lent_stack_element(offset, size, writes, pin)
    }

    /// Load the target of `width` from the element, and return the registers that
    /// the region has borrowed. RSI has the target behind this.
    fn begin_link_with_loaded_target(&mut self, element: &LentElement, width: OpWidth) {
        // The word for RSI has its value before the region returns its registers.
        let [_, saved, _] = X86_LINK_SAVED_AT_RBP;
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_mr(RBP, saved, RSI, W64);
        if width == OpWidth::W16 {
            let (near, to) = (DispSize::Auto, OpWidth::W32);
            emitter.emit_movzx_rm_disp(RSI, element.address, 0, near, width, to);
        } else {
            emitter.emit_mov_rm(RSI, element.address, 0, width);
        }
        self.begin_link_with_target();
    }

    /// JMP at `guest_pc` to the low `width` of a guest register. Requires
    /// [`Self::has_links`].
    pub(in super::super) fn emit_register_jump_link(
        &mut self,
        guest_pc: u64,
        target: VReg,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        self.begin_link();
        self.emit_link_register(target)?;
        self.emit_link_to_jump_target(guest_pc, width);
        Ok(())
    }

    /// JMP at `guest_pc` to the target of `width` at `address`, if the region has
    /// lent registers and the inline table has an entry for the page. `pin` is as
    /// in [`Self::emit_transfer_element`]. The code behind this has to complete the
    /// JMP if this returns `false`. Requires [`Self::has_links`].
    pub(in super::super) fn emit_lent_jump_link(
        &mut self,
        guest_pc: u64,
        address: &Address,
        width: MemWidth,
        pin: Option<i32>,
    ) -> bool {
        let Some(address) = self.classify_fast_tlb_addr(address) else {
            return false;
        };
        let size = width.bytes() as u8;
        let Some(element) = self.emit_transfer_element(&address.parts(), size, false, pin) else {
            return false;
        };
        let width = match width {
            MemWidth::B2 => OpWidth::W16,
            MemWidth::B4 => OpWidth::W32,
            _ => W64,
        };
        self.begin_link_with_loaded_target(&element, width);
        self.emit_link_to_jump_target(guest_pc, MemWidth::B8);
        let Some(miss) = element.miss else {
            return true;
        };
        self.patch_jump_to_current(miss);
        self.begin_parked_code();
        false
    }

    /// JMP at `guest_pc` to the target that a memory access has left in the lowest
    /// word of the stack. Requires [`Self::has_links`].
    pub(in super::super) fn emit_held_jump_link(&mut self, guest_pc: u64) {
        self.begin_link();
        X86Emitter::new(&mut self.code).emit_mov_rm(RSI, PhysReg::Rsp, 0, W64);
        self.emit_link_to_jump_target(guest_pc, MemWidth::B8);
    }

    /// JMP at `guest_pc` to the low `width` of RSI.
    fn emit_link_to_jump_target(&mut self, guest_pc: u64, width: MemWidth) {
        match width {
            MemWidth::B2 => self.code.emit_bytes(&[0x0F, 0xB7, 0xF6]), // movzx esi, si
            MemWidth::B4 => self.code.emit_bytes(&[0x89, 0xF6]),       // mov esi, esi
            _ => {}
        }
        self.emit_link_pc(guest_pc);
        self.emit_link(Link::Jump, self.unpublished_retirement + 1);
    }

    /// Bytes that a near CALL or RET transfers with its default operand size.
    fn near_operand_size(&self) -> u8 {
        match self.x86_lift_mode() {
            X86LiftMode::Mode64 => 8,
            X86LiftMode::Mode32 | X86LiftMode::Mode16 => 4,
        }
    }

    /// Complete a transfer to the valid target in RDX, which counts `retired`
    /// instructions. RAX holds the state pointer, and the near control scratch is
    /// on the stack. Returns false without any code if the region returns to its
    /// caller.
    pub(in super::super) fn emit_jump_link(&mut self, retired: i32) -> bool {
        if !self.has_links() {
            return false;
        }
        self.emit_region_registers(Boundary::Link);
        let [rax, rsi, rdi] = X86_LINK_SAVED_AT_RBP;
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_mr(RBP, rsi, RSI, W64);
        emitter.emit_mov_mr(RBP, rdi, RDI, W64);
        emitter.emit_mov_rr(RSI, PhysReg::Rdx, W64);
        emitter.emit_pop(PhysReg::Rdx);
        emitter.emit_pop(PhysReg::Rcx);
        for word in [X86_LINK_FLAGS_AT_RBP, rax] {
            self.code.emit_bytes(&[0x8F, 0x45, word as u8]); // pop [rbp + disp8]
        }
        self.emit_link(Link::Exit, retired);
        true
    }

    /// Continue at `guest_pc`. `retired` instructions are not counted yet.
    /// Requires [`Self::has_links`].
    pub(super) fn emit_exit_link(&mut self, guest_pc: u64, retired: i32) {
        self.begin_link();
        self.emit_movabs(RSI.encoding(), guest_pc);
        self.emit_link(Link::Exit, retired);
    }

    /// Lower an exit block, which resumes at `resume_pc`.
    pub(in super::super) fn emit_exit_block(&mut self, block: BlockId, resume_pc: u64) {
        if self.is_link_exit(block) {
            self.emit_exit_link(resume_pc, self.unpublished_retirement);
            return;
        }
        self.code.emit_u8(0x50); // push rax
        self.emit_exit_pc_low(resume_pc);
        self.emit_shared_jump(SharedCode::NativeExit {
            high: (resume_pc >> 32) as u32,
            retired: self.unpublished_retirement,
            chained: self.native_chaining && !self.refusal_exits.contains(&block),
        });
    }

    /// Whether the exit block continues in another region from its own frame.
    pub(in super::super) fn is_link_exit(&self, block: BlockId) -> bool {
        self.has_links()
            && self.native_exits.contains_key(&block)
            && !self.refusal_exits.contains(&block)
    }

    /// Leave the region at a transfer that has completed. `exit_pc` and the
    /// retirement count are up to date.
    pub(in super::super) fn emit_chained_epilogue(&mut self) {
        if !self.native_chaining {
            self.emit_epilogue_with_ret(None);
            return;
        }
        self.publish_frame_retirement();
        self.emit_region_registers(Boundary::Exit);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_lea_disp(PhysReg::Rsp, PhysReg::Rsp, 0, DispSize::Disp32);
        self.epilogue_stack_patches.push(self.code.position() - 4);
        X86Emitter::new(&mut self.code).emit_pop(PhysReg::Rbp);
        self.code.emit_bytes(&[0xFF, 0x64, 0x24, 0x18]); // jmp [rsp + 24]
    }

    /// `opcode register, [rax + offset]`, for a register below R8.
    fn emit_state_operand(&mut self, opcode: u8, register: PhysReg, offset: usize) {
        self.code
            .emit_bytes(&[0x48, opcode, 0x80 | register.encoding() << 3]);
        self.code.emit_u32(offset as u32);
    }

    /// `opcode register, [base]`, for registers below RSP or above RBP.
    fn emit_plain_operand(&mut self, opcode: u8, register: PhysReg, base: PhysReg) {
        self.code
            .emit_bytes(&[0x48, opcode, register.encoding() << 3 | base.encoding()]);
    }

    /// Jump with a `rel32` behind `opcode` to `target` in the same sequence.
    fn emit_local_jump_back(&mut self, opcode: &[u8], target: usize) {
        self.code.emit_bytes(opcode);
        let distance = self.code.position() + 4 - target;
        self.code.emit_i32(-(distance as i32));
    }

    /// Body of [`SharedCode::Link`]. RSI is the target of a transfer that is not
    /// a [`Link::Return`], and RDI the number of instructions to count.
    pub(super) fn emit_link_body(&mut self, link: Link) {
        const MOV_LOAD: u8 = 0x8B;
        const ADD: u8 = 0x03;
        const CMP: u8 = 0x3B;

        let missed = match link {
            Link::Return { size } => Some(self.emit_load_return_address(size)),
            Link::Exit | Link::Jump | Link::LoadedReturn { .. } => None,
        };
        let returns = match link {
            Link::Return { size } | Link::LoadedReturn { size } => Some(size),
            Link::Exit | Link::Jump => None,
        };
        self.emit_load_state_ptr_rax();
        let retired = offset_of!(GuestRegs, retired_count);
        self.emit_linked_count(RAX, RDI);
        self.emit_state_operand(CMP, RDI, offset_of!(GuestRegs, chain_limit));
        let at_limit = self.emit_jcc_placeholder(X86Cond::Ae);
        self.emit_state_operand(MOV_LOAD, RDI, offset_of!(GuestRegs, chain_stop));
        self.code.emit_bytes(&[0x48, 0x83, 0x3F, 0]); // cmp qword [rdi], 0
        let stopped = self.emit_jcc_placeholder(X86Cond::Ne);

        // `x86_chain_slot`
        const _: () = assert!(ENTRY_SIZE == 1 << 6 && offset_of!(X86ChainEntry, guest_pc) == 0);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_imul_rri(RDI, RSI, X86_CHAIN_SLOT_FACTOR as i32, OpWidth::W32);
        emitter.emit_shr_ri(RDI, X86_CHAIN_SLOT_SHIFT as u8, OpWidth::W32);
        emitter.emit_shl_ri(RDI, 6, OpWidth::W32);
        self.emit_state_operand(ADD, RDI, offset_of!(GuestRegs, chain_table));
        self.emit_plain_operand(CMP, RSI, RDI);
        let first_differs = self.emit_short_jump(0x75); // jne

        let found = self.code.position();
        if let Some(size) = returns {
            self.emit_release_return_address(size);
        }
        let address = if self.links_with_mxcsr() {
            offset_of!(X86ChainEntry, mxcsr_address)
        } else {
            offset_of!(X86ChainEntry, linked_address)
        };
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_mr(RBP, X86_LINK_ENTRY_AT_RBP, RDI, W64);
        emitter.emit_mov_rm(RDI, RDI, address as i32, W64);
        emitter.emit_mov_mr(RBP, X86_LINK_TARGET_AT_RBP, RDI, W64);
        for (register, word) in LINK_REGISTERS.into_iter().zip(X86_LINK_SAVED_AT_RBP) {
            emitter.emit_mov_rm(register, RBP, word, W64);
        }
        self.code
            .emit_bytes(&[0xFF, 0x65, X86_LINK_TARGET_AT_RBP as u8]); // jmp [rbp + disp8]

        self.patch_short_jump(first_differs);
        X86Emitter::new(&mut self.code).emit_add_ri(RDI, ENTRY_SIZE as i64, W64);
        self.emit_plain_operand(CMP, RSI, RDI);
        self.emit_local_jump_back(&[0x0F, 0x84], found); // je
        self.patch_jump_to_current(at_limit);
        self.patch_jump_to_current(stopped);
        if link != Link::Exit {
            let refused = self.emit_link_target_check();
            if let Some(size) = returns {
                self.emit_release_return_address(size);
            }
            self.emit_shared_jump(SharedCode::LinkLeave);
            self.patch_jump_to_current(refused);
            // This transfer has not completed.
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_alu_mi_disp(5, RAX, retired as i32, DispSize::Auto, 1, W64); // sub
            emitter.emit_mov_rm(RSI, RBP, X86_LINK_PC_AT_RBP, W64);
        }
        self.emit_shared_jump(SharedCode::LinkLeave);
        if let Some(missed) = missed {
            self.emit_missed_return_address(missed);
        }
    }

    /// Check the target in RSI. It has to be canonical in 64-bit code and within
    /// the limit of CS elsewhere, or the transfer itself raises #GP. RAX holds the
    /// state pointer. Changes RDI. Returns the `rel32` position of the jump for a
    /// target that is refused.
    fn emit_link_target_check(&mut self) -> usize {
        const LA57: i64 = 1 << 12;
        if self.x86_lift_mode() != X86LiftMode::Mode64 {
            let limit = X86_GUEST_NEAR_TARGET_LIMIT_OFFSET as usize;
            self.emit_state_operand(0x3B, RSI, limit); // cmp
            return self.emit_jcc_placeholder(X86Cond::A);
        }
        // Bits 63:47 or 63:56 are equal exactly if they are 0 or -1.
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rr(RDI, RSI, W64);
        emitter.emit_sar_ri(RDI, 47, W64);
        let cr4 = X86_GUEST_CR4_OFFSET;
        emitter.emit_test_mi_disp(RAX, cr4, DispSize::Auto, LA57, OpWidth::W32);
        let has_four_levels = self.emit_short_jump(0x74); // jz
        X86Emitter::new(&mut self.code).emit_sar_ri(RDI, 56 - 47, W64);
        self.patch_short_jump(has_four_levels);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_inc(RDI, W64);
        emitter.emit_cmp_ri(RDI, 1, W64);
        self.emit_jcc_placeholder(X86Cond::A)
    }

    /// Load the address of the stack element that starts `offset` bytes behind the
    /// guest RSP into RSI, and translate it. RAX becomes the state pointer.
    /// Returns the `rel32` position of the jump for a page without an entry.
    fn emit_stack_element(&mut self, table: i32, offset: i32, size: u8) -> usize {
        self.emit_load_state_ptr_rax();
        let mut emitter = X86Emitter::new(&mut self.code);
        let width = pointer_width(size);
        emitter.emit_mov_rm(RSI, RAX, GUEST_RSP, width);
        if offset != 0 {
            emitter.emit_add_ri(RSI, i64::from(offset), width);
        }
        self.emit_tlb_lookup(table, i32::from(size), 1)
    }

    /// Load the target of a RET into RSI, and keep RDI. The result has to go to
    /// [`Self::emit_missed_return_address`].
    fn emit_load_return_address(&mut self, size: u8) -> MissedReturnAddress {
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_mr(RBP, X86_LINK_ENTRY_AT_RBP, RDI, W64);
        let miss = self.emit_stack_element(X86_GUEST_READ_TLB_OFFSET, 0, size);
        X86Emitter::new(&mut self.code).emit_mov_rm(RSI, RSI, 0, pointer_width(size));
        let resume = self.code.position();
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(RDI, RBP, X86_LINK_ENTRY_AT_RBP, W64);
        MissedReturnAddress { size, miss, resume }
    }

    /// Load the target of a RET through the memory helper. A refused access leaves
    /// the region.
    fn emit_missed_return_address(&mut self, missed: MissedReturnAddress) {
        self.patch_jump_to_current(missed.miss);
        self.emit_shared_call(SharedCode::LinkAccess(AccessHelper::Load {
            size: missed.size,
            signed: false,
        }));
        X86Emitter::new(&mut self.code).emit_mov_rr(RSI, RAX, W64);
        self.emit_local_jump_back(&[0x0F, 0x85], missed.resume); // jnz
        self.emit_shared_jump(SharedCode::LinkRefused);
    }

    /// Complete the effect of a RET on the guest RSP. RAX holds the state pointer.
    fn emit_release_return_address(&mut self, size: u8) {
        let width = pointer_width(size);
        let size = i64::from(size);
        X86Emitter::new(&mut self.code).emit_alu_mi_disp(
            0, // add
            RAX,
            GUEST_RSP,
            DispSize::Auto,
            size,
            width,
        );
    }

    /// Give the guest MXCSR back for a runtime function, or load it again behind
    /// that. No register and no flag changes.
    pub(super) fn emit_link_mxcsr(&mut self, store: bool) {
        if !self.links_with_mxcsr() {
            return;
        }
        X86Emitter::new(&mut self.code).emit_push(RAX);
        self.emit_load_state_ptr_rax();
        self.emit_mxcsr_state(RAX, store);
        X86Emitter::new(&mut self.code).emit_pop(RAX);
    }

    /// Body of [`SharedCode::LinkedCall`]. RAX is the return address, RSI the
    /// target and RDI the number of instructions to count.
    pub(super) fn emit_linked_call_body(&mut self, size: u8, checks: bool) {
        let width = pointer_width(size);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_mr(RBP, X86_LINK_RETURN_AT_RBP, RAX, W64);
        emitter.emit_mov_mr(RBP, X86_LINK_TARGET_AT_RBP, RSI, W64);
        emitter.emit_mov_mr(RBP, X86_LINK_ENTRY_AT_RBP, RDI, W64);
        let refused = checks.then(|| {
            self.emit_load_state_ptr_rax();
            self.emit_link_target_check()
        });
        let missing = self.emit_stack_element(X86_GUEST_WRITE_TLB_OFFSET, -i32::from(size), size);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(RAX, RBP, X86_LINK_RETURN_AT_RBP, W64);
        emitter.emit_mov_mr(RSI, 0, RAX, width);
        let stored = self.code.position();
        self.emit_load_state_ptr_rax();
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_alu_mi_disp(
            5, // sub
            RAX,
            GUEST_RSP,
            DispSize::Auto,
            i64::from(size),
            width,
        );
        emitter.emit_mov_rm(RSI, RBP, X86_LINK_TARGET_AT_RBP, W64);
        emitter.emit_mov_rm(RDI, RBP, X86_LINK_ENTRY_AT_RBP, W64);
        self.emit_shared_jump(SharedCode::Link(Link::Exit));

        self.patch_jump_to_current(missing);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(RAX, RBP, X86_LINK_RETURN_AT_RBP, W64);
        self.emit_shared_call(SharedCode::LinkAccess(AccessHelper::Store { size }));
        self.emit_local_jump_back(&[0x0F, 0x85], stored); // jnz
        if let Some(refused) = refused {
            self.patch_jump_to_current(refused);
        }
        self.emit_shared_jump(SharedCode::LinkRefused);
    }

    /// Body of [`SharedCode::LinkRefused`]. The memory helper has refused the
    /// access of a CALL or a RET, or the target of a CALL is not valid. Its count is
    /// in the word of the entry.
    pub(super) fn emit_link_refused_body(&mut self) {
        self.emit_load_state_ptr_rax();
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(RDI, RBP, X86_LINK_ENTRY_AT_RBP, W64);
        emitter.emit_lea(RDI, RDI, -1);
        emitter.emit_mov_rm(RSI, RBP, X86_LINK_PC_AT_RBP, W64);
        self.emit_linked_count(RAX, RDI);
        self.emit_shared_jump(SharedCode::LinkLeave);
    }

    /// Body of [`SharedCode::LinkLeave`]. Return to the trampoline with the guest
    /// PC in RSI. RAX holds the state pointer.
    pub(super) fn emit_link_leave_body(&mut self) {
        if self.links_with_mxcsr() {
            self.emit_mxcsr_state(RAX, true);
        }
        self.emit_state_operand(0x89, RSI, X86_GUEST_EXIT_PC_OFFSET as usize); // mov
        self.emit_settle_flags();
        X86Emitter::new(&mut self.code).emit_mov_rm(RAX, RBP, X86_LINK_FLAGS_AT_RBP, W64);
        self.code.emit_bytes(&[0x04, 0x7F, 0x9E]); // add al, 127; sahf
        let mut emitter = X86Emitter::new(&mut self.code);
        for (register, word) in LINK_REGISTERS.into_iter().zip(X86_LINK_SAVED_AT_RBP) {
            emitter.emit_mov_rm(register, RBP, word, W64);
        }
        emitter.emit_mov_rr(PhysReg::Rsp, RBP, W64);
        emitter.emit_pop(RBP);
        emitter.emit_ret();
    }

    /// Whether the block is one CALL, RET or near JMP that continues in another
    /// region from this frame. The code of these knows the parked flags.
    pub(in super::super) fn leaves_through_link(&self, block: &SmirBlock) -> bool {
        if !self.has_links() || !self.jit_fault_deopt_guards || !self.mem_helpers {
            return false;
        }
        if !block.phis.is_empty() {
            return false;
        }
        match block.terminator {
            Terminator::Return { .. } => x86_near_return_terminal_shape_valid(
                block,
                &self.x86_instruction_bytes,
                self.x86_lift_mode(),
            )
            .is_some_and(|shape| !shape.requires_apx),
            Terminator::Call { .. } => {
                block.ops.is_empty() && self.call_helpers && self.chained_calls
            }
            Terminator::IndirectBranch { .. } | Terminator::IndirectBranchMem { .. } => {
                block.ops.is_empty()
            }
            _ => false,
        }
    }
}

/// Width of a stack pointer whose elements have `size` bytes.
pub(super) fn pointer_width(size: u8) -> OpWidth {
    if size == 8 { W64 } else { OpWidth::W32 }
}
