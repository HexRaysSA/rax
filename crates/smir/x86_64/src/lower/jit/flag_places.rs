//! Where the status flags of the guest are at each access and each border of the
//! blocks of a region (see `jit/status_flags.rs`).
//!
//! An access can leave the flags in their slot if nothing needs them in the host
//! behind it. That is so for one of two reasons:
//!
//! - The next block of the layout is the only one that follows, and it accepts
//!   the slot.
//! - No code needs them any more, because every way behind the access replaces
//!   them before an instruction reads them and before the region can leave.
//!
//! The slot itself can stay empty as long as each place that needs the flags can
//! repeat the instruction that has set them (see `jit/flag_setters.rs`).

use rax_smir::hash::FastHashMap;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{BlockId, OpWidth, SrcOperand};
use rax_smir::ir::{SmirBlock, Terminator};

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
    /// It leaves the region with the flags in the slot. It can access memory
    /// before that.
    Leaves,
}

/// A block, for [`parking_blocks`].
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct BlockFlags {
    pub(in super::super) flag_use: FlagUse,
    /// The block is the only way into the next one of the layout.
    pub(in super::super) continues: bool,
    /// No code behind the block needs the flags, as [`unused_flags`] finds it.
    pub(in super::super) unused: bool,
    /// The start of the block and each of its accesses can repeat the instruction
    /// that has set the flags.
    pub(in super::super) repeats: bool,
    /// The same behind an access that changes no flag.
    pub(in super::super) repeats_behind: bool,
}

/// What the code behind an access needs from the slot, if the access leaves the
/// flags there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(in super::super) enum SlotNeed {
    /// Every place that needs the flags repeats the instruction that has set
    /// them.
    #[default]
    Nothing,
    /// Only the code of a miss and another region can read it. A recipe costs
    /// less than the flags.
    Rarely,
    /// The flags return from it to the host.
    Flags,
}

/// Where the flags can be in a block of a layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in super::super) struct FlagPlace {
    /// Whether the last access of the block can leave the flags in the slot.
    pub(in super::super) parks: bool,
    /// What the slot has to have then.
    pub(in super::super) need: SlotNeed,
    /// Whether the block can start with the flags in the slot without having to
    /// restore them for the next one.
    pub(in super::super) accepts: bool,
    /// Whether no code needs the flags from in front of the block.
    pub(in super::super) ignores: bool,
}

/// What the operation does with the flags if it replaces them for `flags`.
fn update_of(flags: FlagUpdate) -> FlagUse {
    match flags {
        FlagUpdate::All => FlagUse::Replaces,
        FlagUpdate::None => FlagUse::None,
        FlagUpdate::Specific(_) => FlagUse::Reads,
    }
}

/// The same for a shift, which changes no flag if its count is 0.
fn shift_of(amount: &SrcOperand, width: OpWidth, flags: FlagUpdate) -> FlagUse {
    let mask = if width == OpWidth::W64 { 63 } else { 31 };
    match amount.as_imm() {
        Some(amount) if amount & mask != 0 => update_of(flags),
        _ => FlagUse::Reads,
    }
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

    /// A flag that the architecture leaves undefined counts as replaced.
    pub(super) fn of_operation(kind: &OpKind) -> Self {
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
            | OpKind::X86MovdQ { .. }
            | OpKind::X86FpBinary { .. }
            | OpKind::X86FpConvert { .. }
            | OpKind::X86IntToFp { .. }
            | OpKind::X86FpToInt { .. }
            | OpKind::X86Sqrt { .. }
            | OpKind::VX86MinMax { .. } => Self::None,
            OpKind::Load { .. }
            | OpKind::Store { .. }
            | OpKind::VLoad { .. }
            | OpKind::VStore { .. }
            | OpKind::X86CheckAlignment { .. } => Self::Access,
            OpKind::Cmp { .. } | OpKind::Test { .. } | OpKind::X86FpCompare { .. } => {
                Self::Replaces
            }
            OpKind::Add { flags, .. }
            | OpKind::Sub { flags, .. }
            | OpKind::And { flags, .. }
            | OpKind::Or { flags, .. }
            | OpKind::Xor { flags, .. }
            | OpKind::Neg { flags, .. }
            | OpKind::MulS { flags, .. }
            | OpKind::MulU { flags, .. } => update_of(*flags),
            OpKind::Shl {
                amount,
                width,
                flags,
                ..
            }
            | OpKind::Shr {
                amount,
                width,
                flags,
                ..
            }
            | OpKind::Sar {
                amount,
                width,
                flags,
                ..
            } => shift_of(amount, *width, *flags),
            _ => Self::Reads,
        }
    }

    /// The same for an instruction whose access changes no flag of the host.
    pub(in super::super) fn without_probe(self) -> Self {
        match self {
            Self::Access => Self::None,
            Self::AccessThenReplaces => Self::Replaces,
            Self::AccessThenReads => Self::Reads,
            other => other,
        }
    }

    pub(super) fn replaces(self) -> bool {
        matches!(self, Self::Replaces | Self::AccessThenReplaces)
    }

    pub(super) fn accesses(self) -> bool {
        matches!(
            self,
            Self::Access | Self::AccessThenReplaces | Self::AccessThenReads | Self::Leaves
        )
    }
}

/// For each block, whether every way behind it replaces the flags before
/// anything needs them. `leaves` says whether an edge can leave the region. An
/// access needs the flags, because it can fault.
pub(in super::super) fn unused_flags(
    blocks: &[&SmirBlock],
    uses: &[FlagUse],
    leaves: impl Fn(BlockId, BlockId) -> bool,
) -> Vec<bool> {
    let needs = |flag_use| match flag_use {
        FlagUse::Replaces => Some(false),
        FlagUse::None => None,
        _ => Some(true),
    };
    let needed = needed_flags(blocks, uses, needs, true, leaves);
    needed.into_iter().map(|needed| !needed).collect()
}

/// For each block, whether one of the ways behind it reaches a probe with the
/// same flags inside of the region.
pub(in super::super) fn probed_flags(blocks: &[&SmirBlock], uses: &[FlagUse]) -> Vec<bool> {
    let needs = |flag_use| match flag_use {
        FlagUse::Replaces | FlagUse::Leaves => Some(false),
        FlagUse::None | FlagUse::Reads => None,
        FlagUse::Access | FlagUse::AccessThenReplaces | FlagUse::AccessThenReads => Some(true),
    };
    needed_flags(blocks, uses, needs, false, |_, _| false)
}

/// For each block, whether the flags are needed behind it. `needs` says it for
/// the start of a block, or is `None` if that is the same as behind it. Each way
/// that `leaves` the region has the result `outside`.
fn needed_flags(
    blocks: &[&SmirBlock],
    uses: &[FlagUse],
    needs: impl Fn(FlagUse) -> Option<bool>,
    outside: bool,
    leaves: impl Fn(BlockId, BlockId) -> bool,
) -> Vec<bool> {
    let indices: FastHashMap<BlockId, usize> = blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.id, index))
        .collect();
    // Blocks of the layout behind each one, and whether another way leads out.
    let successors: Vec<(Vec<usize>, bool)> = blocks
        .iter()
        .map(|block| {
            let targets = block.terminator.successors();
            let is_inside = |target: &BlockId| !leaves(block.id, *target);
            let inside: Vec<usize> = targets
                .iter()
                .filter(|target| is_inside(target))
                .filter_map(|target| indices.get(target).copied())
                .collect();
            let has_exit = targets.is_empty() || inside.len() != targets.len();
            (inside, has_exit)
        })
        .collect();
    let mut needed = vec![false; blocks.len()];
    let is_needed_behind = |needed: &[bool], index: usize| {
        let (targets, has_exit) = &successors[index];
        *has_exit && outside || targets.iter().any(|&target| needed[target])
    };
    // Each pass but the last one finds a block that needs them.
    loop {
        let mut changes = false;
        for index in (0..blocks.len()).rev() {
            let needs = needs(uses[index]).unwrap_or_else(|| is_needed_behind(&needed, index));
            changes |= needs != needed[index];
            needed[index] = needs;
        }
        if !changes {
            break;
        }
    }
    (0..blocks.len())
        .map(|index| is_needed_behind(&needed, index))
        .collect()
}

/// Find where the flags can be in the blocks of a layout.
pub(in super::super) fn parking_blocks(blocks: &[BlockFlags]) -> Vec<FlagPlace> {
    let mut places = vec![FlagPlace::default(); blocks.len()];
    // Whether the code behind the block can start with parked flags, and what it
    // needs from the slot then.
    let mut next = (false, SlotNeed::Nothing);
    for (place, block) in places.iter_mut().zip(blocks).rev() {
        let BlockFlags {
            flag_use,
            continues,
            unused,
            repeats,
            repeats_behind,
        } = *block;
        let (next_accepts, next_need) = next;
        let stays = unused || continues && next_accepts;
        let need_behind = if unused { SlotNeed::Nothing } else { next_need };
        let or_repeats = |need: SlotNeed| if repeats { SlotNeed::Nothing } else { need };
        let need;
        (*place, need) = match flag_use {
            FlagUse::Reads => (FlagPlace::default(), or_repeats(SlotNeed::Flags)),
            FlagUse::None => {
                let place = FlagPlace {
                    accepts: stays,
                    ignores: unused,
                    ..FlagPlace::default()
                };
                (place, need_behind)
            }
            FlagUse::Replaces => {
                let place = FlagPlace {
                    accepts: true,
                    ignores: true,
                    ..FlagPlace::default()
                };
                (place, SlotNeed::Nothing)
            }
            FlagUse::Access if stays => {
                let place = FlagPlace {
                    parks: true,
                    need: need_behind,
                    accepts: true,
                    ignores: false,
                };
                (place, or_repeats(SlotNeed::Rarely).max(need_behind))
            }
            // The flags return to the host behind the access.
            FlagUse::Access | FlagUse::AccessThenReads => {
                let place = FlagPlace {
                    accepts: true,
                    ..FlagPlace::default()
                };
                let need = if flag_use == FlagUse::AccessThenReads || repeats_behind {
                    or_repeats(SlotNeed::Flags)
                } else {
                    SlotNeed::Flags
                };
                (place, need)
            }
            FlagUse::AccessThenReplaces => {
                let place = FlagPlace {
                    parks: true,
                    need: SlotNeed::Nothing,
                    accepts: true,
                    ignores: false,
                };
                (place, or_repeats(SlotNeed::Rarely))
            }
            FlagUse::Leaves => {
                let place = FlagPlace {
                    parks: true,
                    need: SlotNeed::Rarely,
                    accepts: true,
                    ignores: false,
                };
                (place, or_repeats(SlotNeed::Rarely))
            }
        };
        next = (place.accepts, need);
    }
    places
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::types::{ArchReg, VReg, X86Reg};

    /// Places of blocks that continue in the next one. No block can repeat an
    /// instruction, and the flags have a use behind each.
    fn chain(uses: &[FlagUse]) -> Vec<BlockFlags> {
        let count = uses.len();
        let block = |(index, &flag_use)| BlockFlags {
            flag_use,
            continues: index + 1 < count,
            unused: false,
            repeats: false,
            repeats_behind: true,
        };
        uses.iter().enumerate().map(block).collect()
    }

    fn parks(blocks: &[BlockFlags]) -> Vec<bool> {
        let places = parking_blocks(blocks);
        places.iter().map(|place| place.parks).collect()
    }

    fn accepts(blocks: &[BlockFlags]) -> Vec<bool> {
        let places = parking_blocks(blocks);
        places.iter().map(|place| place.accepts).collect()
    }

    #[test]
    fn flags_stay_parked_up_to_their_last_use() {
        use FlagUse::{Access, AccessThenReads, AccessThenReplaces, Leaves, None, Reads, Replaces};
        let cases: [(&[FlagUse], &[bool]); 11] = [
            (&[Access, AccessThenReads, None], &[true, false, false]),
            (&[Access, Access, Reads], &[true, false, false]),
            (&[Access, None, Replaces], &[true, false, false]),
            (&[Access, None, Reads], &[false, false, false]),
            (&[AccessThenReplaces, Reads], &[true, false]),
            (&[Access, AccessThenReplaces, Reads], &[true, true, false]),
            (&[Replaces, Access, None], &[false, false, false]),
            (&[Access], &[false]),
            (&[Access, None, Leaves], &[true, false, true]),
            (&[Access, Reads, Leaves], &[false, false, true]),
            (&[Leaves, Access], &[true, false]),
        ];
        for (uses, expected) in cases {
            assert_eq!(parks(&chain(uses)), expected, "{uses:?}");
        }
        // Another way leads to the second access.
        let mut blocks = chain(&[Access, Access, Replaces]);
        blocks[0].continues = false;
        assert_eq!(parks(&blocks), [false, true, false]);
    }

    #[test]
    fn an_entry_accepts_parked_flags_up_to_their_first_use() {
        use FlagUse::{Access, AccessThenReads, Leaves, None, Reads, Replaces};
        let cases: [(&[FlagUse], &[bool]); 6] = [
            (&[None, None, Access], &[true, true, true]),
            (&[None, Reads, Access], &[false, false, true]),
            (&[None, Leaves], &[true, true]),
            (&[Replaces, None], &[true, false]),
            (&[AccessThenReads, Reads], &[true, false]),
            (&[None], &[false]),
        ];
        for (uses, expected) in cases {
            assert_eq!(accepts(&chain(uses)), expected, "{uses:?}");
        }
        // The flags of the other way into the access are in the host.
        let mut blocks = chain(&[None, Access]);
        blocks[0].continues = false;
        assert_eq!(accepts(&blocks), [false, true]);
    }

    #[test]
    fn flags_without_a_use_do_not_return() {
        use FlagUse::{Access, None};
        let mut blocks = chain(&[Access, None, Access]);
        blocks[0].continues = false;
        blocks[0].unused = true;
        blocks[1].unused = true;
        let places = parking_blocks(&blocks);
        assert!(places[0].parks && places[1].accepts);
        assert!(!places[0].ignores && places[1].ignores && !places[2].ignores);
        assert_eq!(places[0].need, SlotNeed::Nothing);
        assert!(!places[2].parks);
    }

    #[test]
    fn the_slot_has_what_later_code_reads() {
        use FlagUse::{Access, AccessThenReplaces, Leaves, None, Reads, Replaces};
        let need = |uses: &[FlagUse], repeats: &[bool]| {
            let mut blocks = chain(uses);
            for (block, &repeats) in blocks.iter_mut().zip(repeats) {
                block.repeats = repeats;
            }
            let places = parking_blocks(&blocks);
            assert!(places[0].parks, "{uses:?}");
            places[0].need
        };
        assert_eq!(need(&[Access, Replaces], &[false; 2]), SlotNeed::Nothing);
        for (repeats, expected) in [(true, SlotNeed::Nothing), (false, SlotNeed::Rarely)] {
            let uses = [Access, None, AccessThenReplaces];
            assert_eq!(need(&uses, &[true, false, repeats]), expected);
            assert_eq!(need(&[Access, Leaves], &[true, repeats]), expected);
        }
        for (repeats, expected) in [(true, SlotNeed::Nothing), (false, SlotNeed::Flags)] {
            let uses = [Access, Access, Reads];
            assert_eq!(need(&uses, &[true, repeats, true]), expected);
        }
        // The second access loads an operand of the instruction.
        let mut blocks = chain(&[Access, Access, Reads]);
        blocks[1].repeats = true;
        blocks[1].repeats_behind = false;
        assert_eq!(parking_blocks(&blocks)[0].need, SlotNeed::Flags);
        // Another region reads it behind the access of the exit.
        assert_eq!(need(&[Leaves], &[true]), SlotNeed::Rarely);
    }

    fn block(id: u32, terminator: Terminator) -> SmirBlock {
        let mut block = SmirBlock::new(BlockId(id), u64::from(id));
        block.terminator = terminator;
        block
    }

    fn go(target: u32) -> Terminator {
        Terminator::Branch {
            target: BlockId(target),
        }
    }

    #[test]
    fn a_way_without_a_use_ends_at_the_next_result() {
        use FlagUse::{Access, None, Reads, Replaces};
        let either = Terminator::CondBranch {
            cond: VReg::Arch(ArchReg::X86(X86Reg::Rcx)),
            true_target: BlockId(1),
            false_target: BlockId(2),
        };
        // 0 -> 1 or 2, 1 -> 3, 2 -> 3, 3 -> 3
        let blocks = [
            block(0, either),
            block(1, go(3)),
            block(2, go(3)),
            block(3, go(3)),
        ];
        let blocks: Vec<&SmirBlock> = blocks.iter().collect();
        let unused = |uses: [FlagUse; 4]| unused_flags(&blocks, &uses, |_, _| false);
        assert_eq!(unused([Reads, None, None, Replaces]), [true; 4]);
        assert_eq!(
            unused([Reads, None, Access, Replaces]),
            [false, true, true, true]
        );
        assert_eq!(unused([Reads, None, None, Reads]), [false; 4]);
        assert_eq!(
            unused([Reads, Replaces, Replaces, Access]),
            [true, false, false, false]
        );
        // The region can leave on the edge from 1 to 3.
        let uses = [Reads, None, None, Replaces];
        let unused = unused_flags(&blocks, &uses, |from, _| from == BlockId(1));
        assert_eq!(unused, [false, false, true, true]);
        // Block 3 is not in the layout, and an exit has no successor.
        let exits = [block(0, go(3)), block(1, Terminator::Unreachable)];
        let exits: Vec<&SmirBlock> = exits.iter().collect();
        let unused = unused_flags(&exits, &[None, Replaces], |_, _| false);
        assert_eq!(unused, [false, false]);
        assert_eq!(probed_flags(&exits, &[None, Replaces]), [false, false]);
        // A probe on one of the ways, and none behind the next result.
        let probed = |uses: [FlagUse; 4]| probed_flags(&blocks, &uses);
        let expected = [true, false, false, false];
        assert_eq!(probed([Replaces, None, Access, Replaces]), expected);
        assert_eq!(probed([Reads, None, None, Access]), [true; 4]);
        assert_eq!(probed([Reads, None, None, FlagUse::Leaves]), [false; 4]);
    }
}
