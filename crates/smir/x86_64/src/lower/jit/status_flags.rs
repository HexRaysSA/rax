//! Guest status flags around the probes of the inline TLB.
//!
//! A probe changes the flags of the host, so it saves those of the guest and
//! restores them behind the access. Most of these restores have no use. The flags
//! stay in a stack slot of the region instead, as long as the code behind the
//! access permits it (see `jit/flag_places.rs`): until the next access has used
//! the same copy, or an instruction has replaced all of them. An access restores
//! them if an instruction that reads them comes first, or one that is not known
//! here.
//!
//! In a region with linked transfers (see `jit/chain.rs`) the slot is a word of
//! the entry trampoline. The flags are in it when another region continues here,
//! and stay there across a transfer. It can also have a recipe for them there
//! (see `jit/flag_setters.rs`). Such an unsettled slot is settled in front of
//! the code that reads it. The slot is stale if nothing has been stored, because
//! every place that needs the flags can repeat the instruction that has set them.

use super::super::{X86_64Lowerer, X86Emitter};
use super::fast_tlb::host_supports_lahf_lm;
use super::flag_places::{FlagPlace, FlagUse, SlotNeed};
use super::flag_setters::FlagSetter;
use super::host_operand::ProbeRegisters;
use crate::LowerError;
use crate::regalloc::PhysReg;
use rax_smir::abi::x86_64::X86_LINK_FLAGS_AT_RBP;
use rax_smir::ir::SmirBlock;
use rax_smir::ir::types::OpWidth;

/// What the slot has while the flags are parked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum SlotContent {
    #[default]
    Flags,
    /// The flags, or a recipe for them.
    Unsettled,
    /// Neither of these. The instruction that has set the flags can set them
    /// again.
    Stale,
}

/// Where the code at the current position finds the status flags of the guest.
#[derive(Default)]
pub(in super::super) struct ParkedFlags {
    /// Displacement of the stack slot from the frame pointer.
    slot: Option<i32>,
    /// The slot stands for them. Those of the host have no meaning.
    parked: bool,
    content: SlotContent,
    /// The instruction that has set the flags in front of the current code, if
    /// its operands are still there.
    setter: Option<FlagSetter>,
    /// The same behind the accesses of this code.
    setter_behind: Option<FlagSetter>,
    /// The access that follows can leave them in the slot.
    park: bool,
    /// What the slot has to have then.
    need: SlotNeed,
    /// Code of the block has asked where they are.
    located: bool,
    /// The block started with parked flags.
    entered_parked: bool,
    /// Code has needed the flags where nothing has them.
    is_lost: bool,
}

/// How a shared access handles the status flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum AccessFlags {
    /// Save them, and restore them at the end.
    Restore,
    /// Save them to the slot of the region.
    Park,
    /// They are in the slot, and stay there.
    Parked,
    /// They are in the slot. Restore them at the end.
    Unpark,
}

/// How a probe in the code of its access avoids to save and to restore the
/// flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct KnownFlags {
    /// The instruction that has set the flags, if the slot is stale or gets its
    /// recipe from this probe. The code of a miss repeats it for a stale slot.
    pub(super) setter: Option<FlagSetter>,
    /// The instruction that sets the flags again behind the access.
    pub(super) repeated: Option<FlagSetter>,
    /// What the slot has behind the probe.
    pub(super) content: SlotContent,
}

impl X86_64Lowerer {
    /// Reserve the slot if one of the blocks parks the flags, or if the region
    /// executes instructions on the host address of their operands.
    pub(in super::super) fn begin_parked_flags(&mut self, places: &[FlagPlace]) {
        let uses_slot = places.iter().any(|place| place.parks)
            || !self.host_operands.is_empty()
            || self.lends_state_pointer();
        let slot = if self.has_links() {
            Some(X86_LINK_FLAGS_AT_RBP)
        } else if uses_slot && host_supports_lahf_lm() {
            Some(self.regalloc.alloc_stack_slot())
        } else {
            None
        };
        self.parked_flags = ParkedFlags {
            slot,
            ..ParkedFlags::default()
        };
    }

    /// Start with code that another region or an entry of this one reaches with
    /// the flags in the slot.
    pub(in super::super) fn begin_parked_code(&mut self) {
        self.parked_flags.parked = true;
        self.parked_flags.content = if self.has_links() {
            SlotContent::Unsettled
        } else {
            SlotContent::Flags
        };
    }

    /// Start with a block that has another way in than the one in front of it in
    /// the layout. Either all of these ways have the flags in the host, or no code
    /// needs them.
    pub(in super::super) fn begin_joined_code(&mut self) {
        self.parked_flags.parked = false;
    }

    /// Whether the region has code that needs the flags where nothing has them.
    pub(in super::super) fn has_lost_flags(&self) -> bool {
        self.parked_flags.is_lost
    }

    /// Replace a recipe in the slot with the flags. The flags of the host are
    /// free, and no register changes.
    fn settle_parked_flags(&mut self) {
        if self.parked_flags.content == SlotContent::Unsettled {
            self.emit_settle_flags();
            self.parked_flags.content = SlotContent::Flags;
        }
    }

    /// Whether the flags are in the slot. The code that follows takes them from
    /// there, and those of the host are free. Every guest register is in its
    /// place.
    pub(in super::super) fn take_parked_flags(&mut self) -> bool {
        self.recall_stale_flags();
        self.parked_flags.located = true;
        std::mem::take(&mut self.parked_flags.parked)
    }

    /// The same for code that ends with a transfer. It stores the recipe of the
    /// instruction that has set the flags if this returns `false` and there is
    /// one.
    pub(super) fn take_flags_for_link(&mut self) -> bool {
        let flags = &mut self.parked_flags;
        flags.located = true;
        let is_stale = flags.content == SlotContent::Stale;
        let parked = std::mem::take(&mut flags.parked);
        let has_recipe = self.known_flag_setter().is_some();
        self.parked_flags.is_lost |= parked && is_stale && !has_recipe;
        parked && !is_stale
    }

    /// Start with the access of a transfer, whose sequence takes the flags from
    /// their slot. The place of the block does not say so if it has other
    /// operations, such as the check of an extension.
    pub(super) fn begin_transfer_access(&mut self) {
        self.parked_flags.park = self.parked_flags.slot.is_some();
        self.parked_flags.need = SlotNeed::Rarely;
    }

    /// Set the flags in the host again if nothing has stored them.
    fn recall_stale_flags(&mut self) {
        let flags = &self.parked_flags;
        if !flags.parked || flags.content != SlotContent::Stale {
            return;
        }
        let setter = flags.setter.filter(|setter| self.can_repeat(setter));
        self.parked_flags.parked = false;
        match setter {
            Some(setter) => self.emit_flags_again(&setter),
            None => self.parked_flags.is_lost = true,
        }
    }

    /// Start with a block. `place` is its result of
    /// [`parking_blocks`](super::parking_blocks).
    pub(in super::super) fn begin_block_flags(
        &mut self,
        block: &SmirBlock,
        flag_use: FlagUse,
        place: FlagPlace,
    ) {
        if flag_use == FlagUse::Reads {
            self.begin_known_flags(self.flag_setters.before(block.id), None);
            self.emit_unpark_known_flags();
        }
        // An instruction executes behind the probe of its operand.
        let setter = self.setter_at_accesses(block);
        self.begin_known_flags(setter, setter);
        if self.compact_block && flag_use.accesses() {
            // The shared code of an access has other registers.
            self.recall_stale_flags();
        }
        self.begin_accesses(place);
    }

    /// Start with blocks that translate their addresses at once, from `first` to
    /// `last`. `place` is the result of the last one.
    pub(in super::super) fn begin_run_flags(
        &mut self,
        first: &SmirBlock,
        last: &SmirBlock,
        place: FlagPlace,
    ) {
        let setter = self.flag_setters.before(first.id);
        let behind = self.flag_setters.behind(last.id);
        self.begin_known_flags(setter, behind);
        self.begin_accesses(place);
    }

    /// Continue behind the operations of a block.
    pub(in super::super) fn begin_terminator_flags(&mut self, block: &SmirBlock) {
        let setter = self.flag_setters.behind(block.id);
        self.begin_known_flags(setter, None);
    }

    /// Set what the code that follows knows about the instruction that has set the
    /// flags, in front of its accesses and behind them.
    pub(in super::super) fn begin_known_flags(
        &mut self,
        setter: Option<FlagSetter>,
        behind: Option<FlagSetter>,
    ) {
        self.parked_flags.setter = setter;
        self.parked_flags.setter_behind = behind;
    }

    /// The instruction that has set the flags, if their slot can have its recipe.
    pub(super) fn known_flag_setter(&self) -> Option<FlagSetter> {
        self.parked_flags.setter.filter(|_| self.has_links())
    }

    fn begin_accesses(&mut self, place: FlagPlace) {
        self.parked_flags.park = place.parks && self.parked_flags.slot.is_some();
        self.parked_flags.need = place.need;
        self.parked_flags.entered_parked = self.parked_flags.parked;
        self.parked_flags.located = false;
    }

    /// End a block. An access whose code has not asked for the parked flags is
    /// refused: it can have taken those of the host for the ones of the guest,
    /// for example in front of a helper.
    pub(in super::super) fn end_block_flags(
        &mut self,
        flag_use: FlagUse,
    ) -> Result<(), LowerError> {
        self.begin_known_flags(None, None);
        let flags = &mut self.parked_flags;
        flags.park = false;
        if flag_use.accesses() && flags.entered_parked && !flags.located {
            return Err(LowerError::UnsupportedOp {
                op: "memory access that does not know the parked flags".to_string(),
            });
        }
        // The code behind a block that leaves the region has another way in.
        if flag_use.replaces() || flag_use == FlagUse::Leaves {
            flags.parked = false;
        }
        Ok(())
    }

    /// Open the frame of a helper call for a memory access. The stack has the
    /// status flags of the guest and its RAX above them, 16 bytes. RAX becomes
    /// the state pointer.
    ///
    /// Code of an access must not save the flags in another way, because the
    /// host does not have them while they are parked.
    pub(in super::super) fn emit_access_frame(&mut self) {
        self.emit_unpark_flags();
        self.code.emit_u8(0x50); // push rax
        self.emit_load_state_ptr_rax();
        self.code.emit_u8(0x9C); // pushfq
    }

    /// Restore parked flags in front of code that does not know the slot. No
    /// register changes, and every guest register is in its place.
    pub(in super::super) fn emit_unpark_flags(&mut self) {
        if !self.take_parked_flags() {
            return;
        }
        X86Emitter::new(&mut self.code).emit_push(PhysReg::Rax);
        self.emit_push_parked_flags();
        self.emit_restore_status_flags(true);
        X86Emitter::new(&mut self.code).emit_pop(PhysReg::Rax);
    }

    /// The same where an instruction that sets the flags again costs less than
    /// the slot.
    pub(super) fn emit_unpark_known_flags(&mut self) {
        let setter = self.parked_flags.setter;
        match setter.filter(|setter| self.can_repeat(setter)) {
            Some(setter) if self.parked_flags.parked => {
                self.parked_flags.parked = false;
                self.parked_flags.located = true;
                self.emit_flags_again(&setter);
            }
            _ => self.emit_unpark_flags(),
        }
    }

    /// Displacement of the slot from the frame pointer, in a region that has one.
    pub(super) fn flags_slot(&self) -> i32 {
        self.parked_flags.slot.expect("parked flags have a slot")
    }

    /// `push [slot]`, with the flags in the slot.
    pub(in super::super) fn emit_push_parked_flags(&mut self) {
        self.settle_parked_flags();
        self.emit_push_frame_word(self.flags_slot());
    }

    /// `push [rbp + slot]`
    pub(super) fn emit_push_frame_word(&mut self, slot: i32) {
        if let Ok(slot) = i8::try_from(slot) {
            self.code.emit_bytes(&[0xFF, 0x75, slot as u8]);
        } else {
            self.code.emit_bytes(&[0xFF, 0xB5]);
            self.code.emit_i32(slot);
        }
    }

    /// Kind of the shared access that the block calls at this place. Its code
    /// finds the flags in the slot if they are there. No register changes.
    pub(super) fn called_access_flags(&mut self) -> AccessFlags {
        if self.parked_flags.parked {
            self.parked_flags.is_lost |= self.parked_flags.content == SlotContent::Stale;
            self.settle_parked_flags();
        }
        self.parked_flags.content = SlotContent::Flags;
        self.next_access_flags()
    }

    /// Kind of an access whose probe is in the code of the block, and how it
    /// avoids work with the flags. It can only do so if the region has `lent` it
    /// all of its registers.
    pub(super) fn inline_access_flags(&mut self, lent: bool) -> (AccessFlags, KnownFlags) {
        let ParkedFlags {
            parked,
            content,
            park,
            need,
            ..
        } = self.parked_flags;
        let repeatable =
            |setter: Option<FlagSetter>| setter.filter(|setter| lent && self.can_repeat(setter));
        let setter = repeatable(self.parked_flags.setter);
        let repeated = repeatable(self.parked_flags.setter_behind).filter(|_| !park);
        let recipe = self.known_flag_setter().filter(|_| lent);
        let is_stale = parked && content == SlotContent::Stale;

        let flags = self.next_access_flags();
        let (flags, known) = if parked && !is_stale {
            let known = KnownFlags {
                setter: None,
                repeated,
                content,
            };
            (flags, known)
        } else if setter.is_some() && (repeated.is_some() || park && need == SlotNeed::Nothing) {
            let known = KnownFlags {
                setter,
                repeated,
                content: SlotContent::Stale,
            };
            (flags, known)
        } else if park && need <= SlotNeed::Rarely && recipe.is_some() {
            // The recipe of an instruction that can be repeated has no part of the
            // flags, which the host does not have for a stale slot.
            self.parked_flags.is_lost |= is_stale && setter.is_none();
            let known = KnownFlags {
                setter: recipe,
                repeated: None,
                content: SlotContent::Unsettled,
            };
            (AccessFlags::Park, known)
        } else {
            self.parked_flags.is_lost |= is_stale;
            let known = KnownFlags {
                setter: None,
                repeated,
                content: SlotContent::Flags,
            };
            (flags, known)
        };
        self.parked_flags.content = known.content;
        (flags, known)
    }

    fn next_access_flags(&mut self) -> AccessFlags {
        let ParkedFlags { park, parked, .. } = self.parked_flags;
        self.parked_flags.parked = park;
        self.parked_flags.located = true;
        match (parked, park) {
            (false, false) => AccessFlags::Restore,
            (false, true) => AccessFlags::Park,
            (true, true) => AccessFlags::Parked,
            (true, false) => AccessFlags::Unpark,
        }
    }

    /// Start with the body of a shared access.
    pub(super) fn begin_shared_access_flags(&mut self, flags: AccessFlags) {
        self.parked_flags.park = matches!(flags, AccessFlags::Park | AccessFlags::Parked);
        self.parked_flags.parked = matches!(flags, AccessFlags::Parked | AccessFlags::Unpark);
        self.parked_flags.content = SlotContent::Flags;
    }

    /// Start with code that finds the guest flags in those of the host, and that
    /// has to leave them there.
    pub(super) fn begin_unparked_code(&mut self) {
        self.parked_flags.park = false;
        self.parked_flags.parked = false;
    }

    /// Whether code that follows the current position can read the flags from the
    /// slot. Otherwise it finds them in the host, or sets them again.
    pub(super) fn has_flags_in_slot(&self) -> bool {
        self.parked_flags.parked && self.parked_flags.content != SlotContent::Stale
    }

    /// Start with the code of a miss behind a probe with `known` flags that can
    /// find them in the host or in the slot. The probe has lent registers, and all
    /// of the guest are in their places.
    pub(super) fn begin_missed_code(&mut self, known: &KnownFlags) {
        match known.setter {
            Some(setter) if known.content == SlotContent::Stale => {
                self.emit_flags_again(&setter);
                self.begin_unparked_code();
            }
            _ => {
                self.begin_parked_code();
                self.parked_flags.content = known.content;
            }
        }
    }

    /// Start with the code of a miss behind a probe with `known` flags. The slot
    /// has the flags behind this, and no other register but those of the probe has
    /// changed.
    pub(super) fn emit_missed_flags(&mut self, known: &KnownFlags, registers: &ProbeRegisters) {
        match (known.content, known.setter) {
            (SlotContent::Stale, Some(setter)) => {
                self.emit_flags_again(&setter);
                self.emit_host_save_flags(registers);
            }
            (SlotContent::Stale, None) => self.parked_flags.is_lost = true,
            (SlotContent::Unsettled, _) => self.emit_settle_flags(),
            (SlotContent::Flags, _) => {}
        }
    }

    /// Push the status flags of the guest. RAX is free behind this if `use_lahf`
    /// is set, and has to be free before. Every guest register is in its place.
    pub(super) fn emit_save_status_flags(&mut self, use_lahf: bool) {
        self.recall_stale_flags();
        self.parked_flags.located = true;
        if self.parked_flags.parked {
            self.emit_push_parked_flags();
            return;
        }
        if !use_lahf {
            self.code.emit_u8(0x9C); // pushfq
            return;
        }
        self.code.emit_u8(0x9F); // lahf        (AH = SF:ZF:0:AF:0:PF:1:CF)
        self.code.emit_bytes(&[0x0F, 0x90, 0xC0]); // seto al  (AL = OF)
        let rax = PhysReg::Rax;
        if self.parked_flags.park
            && let Some(slot) = self.parked_flags.slot
        {
            X86Emitter::new(&mut self.code).emit_mov_mr(PhysReg::Rbp, slot, rax, OpWidth::W64);
            self.parked_flags.content = SlotContent::Flags;
        }
        X86Emitter::new(&mut self.code).emit_push(rax);
    }

    /// Pop the status flags of [`Self::emit_save_status_flags`], which can
    /// change RAX.
    pub(super) fn emit_restore_status_flags(&mut self, use_lahf: bool) {
        if use_lahf {
            self.code.emit_u8(0x58); // pop rax
            self.code.emit_bytes(&[0x04, 0x7F]); // add al, 0x7F
            self.code.emit_u8(0x9E); // sahf
        } else {
            self.code.emit_u8(0x9D); // popfq
        }
    }

    /// Release the flags of a probe behind the access. They return to the host
    /// or stay in the slot. This can change RAX.
    pub(super) fn emit_release_status_flags(&mut self, use_lahf: bool) {
        self.parked_flags.parked = self.parked_flags.park;
        if self.parked_flags.park {
            X86Emitter::new(&mut self.code).emit_pop(PhysReg::Rax);
        } else {
            self.emit_restore_status_flags(use_lahf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::types::BlockId;

    /// Lowerer in a block that starts with parked flags.
    fn parked(flag_use: FlagUse, parks: bool) -> X86_64Lowerer {
        let mut lowerer = X86_64Lowerer::new();
        lowerer.parked_flags.slot = Some(-8);
        lowerer.parked_flags.parked = true;
        lowerer.begin_block_flags(&block(), flag_use, place(parks));
        lowerer
    }

    fn block() -> SmirBlock {
        SmirBlock::new(BlockId(0), 0)
    }

    fn place(parks: bool) -> FlagPlace {
        FlagPlace {
            parks,
            need: SlotNeed::Flags,
            accepts: true,
            ignores: false,
        }
    }

    #[test]
    fn an_access_has_to_ask_for_parked_flags() {
        for flag_use in [FlagUse::Access, FlagUse::AccessThenReplaces] {
            for parks in [false, true] {
                // PUSHFQ stores the flags of the probe in front of the block.
                let mut lowerer = parked(flag_use, parks);
                lowerer.code.emit_u8(0x9C);
                assert!(lowerer.end_block_flags(flag_use).is_err());

                let mut lowerer = parked(flag_use, parks);
                lowerer.emit_access_frame();
                assert!(!lowerer.parked_flags.parked);
                assert!(lowerer.end_block_flags(flag_use).is_ok());

                let mut lowerer = parked(flag_use, parks);
                lowerer.emit_save_status_flags(true);
                assert!(lowerer.end_block_flags(flag_use).is_ok());
            }
            // The flags are in the host.
            let mut lowerer = X86_64Lowerer::new();
            lowerer.begin_block_flags(&block(), flag_use, place(false));
            lowerer.code.emit_u8(0x9C);
            assert!(lowerer.end_block_flags(flag_use).is_ok());
        }
        // Moves can save and restore whatever the host has.
        let mut lowerer = parked(FlagUse::None, false);
        lowerer.code.emit_u8(0x9C);
        assert!(lowerer.end_block_flags(FlagUse::None).is_ok());
        assert!(lowerer.parked_flags.parked);
    }

    #[test]
    fn code_behind_an_exit_starts_with_the_flags_in_the_host() {
        let mut lowerer = parked(FlagUse::Leaves, true);
        assert!(lowerer.end_block_flags(FlagUse::Leaves).is_err());
        let mut lowerer = parked(FlagUse::Leaves, true);
        assert!(lowerer.take_parked_flags());
        assert!(!lowerer.take_parked_flags());
        assert!(lowerer.end_block_flags(FlagUse::Leaves).is_ok());
        assert!(!lowerer.parked_flags.parked);
    }

    #[test]
    fn a_stale_slot_without_an_instruction_loses_the_flags() {
        let uses: [fn(&mut X86_64Lowerer); 6] = [
            |lowerer| lowerer.emit_unpark_flags(),
            |lowerer| lowerer.emit_unpark_known_flags(),
            |lowerer| lowerer.emit_save_status_flags(true),
            |lowerer| assert!(!lowerer.take_flags_for_link()),
            |lowerer| assert_eq!(lowerer.called_access_flags(), AccessFlags::Parked),
            |lowerer| assert_eq!(lowerer.inline_access_flags(true).0, AccessFlags::Parked),
        ];
        for find in uses {
            let mut lowerer = parked(FlagUse::Access, true);
            lowerer.parked_flags.content = SlotContent::Stale;
            assert!(!lowerer.has_lost_flags());
            find(&mut lowerer);
            assert!(lowerer.has_lost_flags());
        }
    }
}
