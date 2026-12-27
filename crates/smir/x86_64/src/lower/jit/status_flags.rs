//! Guest status flags around the probes of the inline TLB.
//!
//! A probe changes the flags of the host, so it saves those of the guest and
//! restores them behind the access. In a run of instructions that enters only at
//! its start, most of these restores have no use. The flags stay in a stack slot
//! of the region instead, until the next access of the run has used the same
//! copy, or an instruction has replaced all of them. An access restores them if
//! the first of these to come is an instruction that reads the flags, one that
//! is not known here, or the end of the run.

use super::super::{X86_64Lowerer, X86Emitter};
use super::fast_tlb::host_supports_lahf_lm;
use crate::LowerError;
use crate::regalloc::PhysReg;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::OpWidth;
use rax_smir::ir::{SmirBlock, Terminator};

/// Where the code at the current position finds the status flags of the guest.
#[derive(Default)]
pub(in super::super) struct ParkedFlags {
    /// Displacement of the stack slot from the frame pointer.
    slot: Option<i32>,
    /// The slot has them. Those of the host have no meaning.
    parked: bool,
    /// The access that follows can leave them in the slot.
    park: bool,
    /// Code of the block has asked where they are.
    located: bool,
    /// The block started with parked flags.
    entered_parked: bool,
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

/// What an instruction does with the status flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum FlagUse {
    /// It reads them, changes a part of them, or is not known.
    Reads,
    /// It neither uses nor changes them.
    None,
    /// It accesses memory through probes, and changes no flag.
    Access,
    /// It replaces all of them.
    Replaces,
    /// It accesses memory, and replaces all of them behind that.
    AccessThenReplaces,
    /// It accesses memory, and reads them or changes a part of them behind that.
    AccessThenReads,
}

impl FlagUse {
    pub(in super::super) fn of(block: &SmirBlock) -> Self {
        if !block.phis.is_empty() || !matches!(block.terminator, Terminator::Branch { .. }) {
            return Self::Reads;
        }
        let mut result = Self::None;
        for op in &block.ops {
            result = match (result, Self::of_operation(&op.kind)) {
                (_, Self::Reads) => return Self::Reads,
                // This one would have to save the new flags.
                (Self::Replaces | Self::AccessThenReplaces, Self::Access) => return Self::Reads,
                (Self::Access, Self::Replaces) => Self::AccessThenReplaces,
                (known, Self::None) => known,
                (Self::AccessThenReplaces, _) => Self::AccessThenReplaces,
                (_, next) => next,
            };
        }
        result
    }

    fn of_operation(kind: &OpKind) -> Self {
        match kind {
            OpKind::Nop
            | OpKind::Mov { .. }
            | OpKind::Not { .. }
            | OpKind::Bswap { .. }
            | OpKind::ZeroExtend { .. }
            | OpKind::SignExtend { .. }
            | OpKind::Truncate { .. }
            | OpKind::Cwd { .. }
            | OpKind::Lea { .. }
            | OpKind::X86Lea { .. }
            | OpKind::VMov { .. }
            | OpKind::VAnd { .. }
            | OpKind::VAndNot { .. }
            | OpKind::VOr { .. }
            | OpKind::VXor { .. }
            | OpKind::VAdd { .. }
            | OpKind::VSub { .. }
            | OpKind::VMul { .. }
            | OpKind::VDiv { .. }
            | OpKind::VMax { .. }
            | OpKind::VMin { .. }
            | OpKind::VCmp { .. }
            | OpKind::VShift { .. }
            | OpKind::VInterleave { .. }
            | OpKind::VShuffle { .. }
            | OpKind::VByteShuffle { .. }
            | OpKind::VBroadcast { .. }
            | OpKind::VInsertLane { .. }
            | OpKind::VExtractLane { .. }
            | OpKind::X86MovMask { .. }
            | OpKind::X86MovdQ { .. } => Self::None,
            OpKind::Load { .. }
            | OpKind::Store { .. }
            | OpKind::VLoad { .. }
            | OpKind::VStore { .. }
            | OpKind::X86CheckAlignment { .. } => Self::Access,
            OpKind::Cmp { .. } | OpKind::Test { .. } => Self::Replaces,
            OpKind::Add { flags, .. }
            | OpKind::Sub { flags, .. }
            | OpKind::And { flags, .. }
            | OpKind::Or { flags, .. }
            | OpKind::Xor { flags, .. } => match flags {
                FlagUpdate::All => Self::Replaces,
                FlagUpdate::None => Self::None,
                FlagUpdate::Specific(_) => Self::Reads,
            },
            _ => Self::Reads,
        }
    }

    fn replaces(self) -> bool {
        matches!(self, Self::Replaces | Self::AccessThenReplaces)
    }

    fn accesses(self) -> bool {
        matches!(
            self,
            Self::Access | Self::AccessThenReplaces | Self::AccessThenReads
        )
    }
}

/// For each block, whether its last access can leave the flags in the slot.
/// `continues` says whether a block is the only way into the next one.
pub(in super::super) fn parking_blocks(uses: &[FlagUse], continues: &[bool]) -> Vec<bool> {
    let mut parks = vec![false; uses.len()];
    // Whether the code behind the block can start with parked flags.
    let mut next_accepts = false;
    for (index, &flag_use) in uses.iter().enumerate().rev() {
        let accepts = continues[index] && next_accepts;
        parks[index] = match flag_use {
            FlagUse::Access => accepts,
            FlagUse::AccessThenReplaces => true,
            FlagUse::Reads | FlagUse::None | FlagUse::Replaces | FlagUse::AccessThenReads => false,
        };
        next_accepts = match flag_use {
            FlagUse::Reads => false,
            FlagUse::None => accepts,
            FlagUse::Access
            | FlagUse::Replaces
            | FlagUse::AccessThenReplaces
            | FlagUse::AccessThenReads => true,
        };
    }
    parks
}

impl X86_64Lowerer {
    /// Reserve the slot if one of the blocks parks the flags, or if the region
    /// executes an instruction on the host address of its operand.
    pub(in super::super) fn begin_parked_flags(&mut self, parks: &[bool]) {
        let uses_slot = parks.contains(&true) || !self.host_operands.is_empty();
        let uses_slot = uses_slot && host_supports_lahf_lm();
        let slot = uses_slot.then(|| self.regalloc.alloc_stack_slot());
        self.parked_flags = ParkedFlags {
            slot,
            ..ParkedFlags::default()
        };
    }

    /// Start with a block. `parks` is its result of [`parking_blocks`].
    pub(in super::super) fn begin_block_flags(&mut self, flag_use: FlagUse, parks: bool) {
        if flag_use == FlagUse::Reads {
            self.emit_unpark_flags();
        }
        self.parked_flags.park = parks && self.parked_flags.slot.is_some();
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
        let flags = &mut self.parked_flags;
        flags.park = false;
        if flag_use.accesses() && flags.entered_parked && !flags.located {
            return Err(LowerError::UnsupportedOp {
                op: "memory access that does not know the parked flags".to_string(),
            });
        }
        if flag_use.replaces() {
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
    /// register changes.
    pub(in super::super) fn emit_unpark_flags(&mut self) {
        self.parked_flags.located = true;
        if !std::mem::take(&mut self.parked_flags.parked) {
            return;
        }
        X86Emitter::new(&mut self.code).emit_push(PhysReg::Rax);
        self.emit_push_parked_flags();
        self.emit_restore_status_flags(true);
        X86Emitter::new(&mut self.code).emit_pop(PhysReg::Rax);
    }

    /// Displacement of the slot from the frame pointer, in a region that has one.
    pub(super) fn flags_slot(&self) -> i32 {
        self.parked_flags.slot.expect("parked flags have a slot")
    }

    /// `push [slot]`
    fn emit_push_parked_flags(&mut self) {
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

    /// Kind of the shared access that the block calls at this place.
    pub(super) fn shared_access_flags(&mut self) -> AccessFlags {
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
    }

    /// Start with code that finds the guest flags in those of the host, and that
    /// has to leave them there.
    pub(super) fn begin_unparked_code(&mut self) {
        self.parked_flags.park = false;
        self.parked_flags.parked = false;
    }

    /// Push the status flags of the guest. RAX is free behind this if `use_lahf`
    /// is set, and has to be free before.
    pub(super) fn emit_save_status_flags(&mut self, use_lahf: bool) {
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

    /// Lowerer in a block that starts with parked flags.
    fn parked(flag_use: FlagUse, parks: bool) -> X86_64Lowerer {
        let mut lowerer = X86_64Lowerer::new();
        lowerer.parked_flags.slot = Some(-8);
        lowerer.parked_flags.parked = true;
        lowerer.begin_block_flags(flag_use, parks);
        lowerer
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
            lowerer.begin_block_flags(flag_use, false);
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
    fn flags_stay_parked_up_to_their_last_use() {
        use FlagUse::{Access, AccessThenReads, AccessThenReplaces, None, Reads, Replaces};
        let cases: [(&[FlagUse], &[bool]); 8] = [
            (&[Access, AccessThenReads, None], &[true, false, false]),
            (&[Access, Access, Reads], &[true, false, false]),
            (&[Access, None, Replaces], &[true, false, false]),
            (&[Access, None, Reads], &[false, false, false]),
            (&[AccessThenReplaces, Reads], &[true, false]),
            (&[Access, AccessThenReplaces, Reads], &[true, true, false]),
            (&[Replaces, Access, None], &[false, false, false]),
            (&[Access], &[false]),
        ];
        for (uses, parks) in cases {
            let mut continues = vec![true; uses.len()];
            if let Some(last) = continues.last_mut() {
                *last = false;
            }
            assert_eq!(parking_blocks(uses, &continues), parks, "{uses:?}");
        }
        // Another way leads to the second access.
        let uses = [Access, Access, Replaces];
        assert_eq!(
            parking_blocks(&uses, &[false, true, false]),
            [false, true, false]
        );
    }
}
