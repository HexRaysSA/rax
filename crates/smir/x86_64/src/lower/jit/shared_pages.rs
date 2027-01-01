//! Paths whose accesses share lookups of the inline TLB.
//!
//! [`rax_smir::optimize::shared_pages`] finds the accesses at a constant distance
//! from an earlier one of the same straight path. The lookup of that one, the
//! leader, checks the bytes of all of them, and leaves the distance between guest
//! and host addresses in a slot of the frame. The others add it to their address.
//! They cannot fault and change no flag. The same instructions as for the loops of
//! `page_loops.rs` keep a translation valid.
//!
//! A lookup fails if the bytes lie in two pages. Code at the end of the region then
//! looks for both of them, and returns if they have the same distance to the host,
//! as the pages of a contiguous range of memory do. Otherwise the rest of the path
//! executes in a second copy there, where every access has its own lookup. That copy
//! keeps the flags in the host between its blocks and counts like the hot code. It
//! returns behind the last access that shares a translation. One copy serves all
//! leaders whose accesses overlap:
//!
//! ```text
//! hot:   leader A   leader B   use of A   use of B   rest
//!           |          |                              ^
//!         (miss)     (miss)                           |
//!           v          v                              |
//! cold:  access A   access B   access A   access B ---+
//! ```

use super::super::{X86_64Lowerer, page_loops, x86_near_return_terminal_shape_valid};
use super::access_run::AccessRun;
use super::fast_tlb::AddressParts;
use super::flag_places::{FlagPlace, FlagUse};
use super::host_operand::LentElement;
use super::status_flags::KnownFlags;
use crate::LowerError;
use rax_smir::hash::FastHashMap;
use rax_smir::ir::types::{Address, ArchReg, BlockId, DispSize, MemWidth, OpWidth, VReg, X86Reg};
use rax_smir::ir::{CallTarget, SmirBlock, Terminator};
use rax_smir::optimize::shared_pages::{PathUnit, SharedPage, SharedPageRules, shared_pages};

/// Which accesses share a translation. A second copy of a long path costs more
/// than the lookups of the first one, and a wide range of bytes often lies in two
/// pages.
const RULES: SharedPageRules = SharedPageRules {
    span: 256,
    distance: 16,
    slots: 4,
};

/// What the lookup of a leader checks and where it leaves the translation.
/// Distances start at the first byte of its own access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PageLead {
    /// Distance of the first byte of all accesses.
    pub(super) first: i32,
    /// Distance of a byte in the page of the last one. Its address has to be a
    /// multiple of `alignment`.
    pub(super) last: i32,
    pub(super) alignment: u8,
    pub(super) writes: bool,
    /// Slot of the frame for the translation.
    pub(super) pin: i32,
}

/// How an access shares its translation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum PageRole {
    Lead(PageLead),
    /// The translation is in this slot of the frame.
    Follow(i32),
}

/// The lookup of a leader, for the code behind a failure.
struct LeadMiss {
    /// Number of its first block in the layout.
    block: usize,
    lookup: LentElement,
    lead: PageLead,
}

/// Blocks `first` to `last` of the layout, from a leader to the last access that
/// uses its translation or one of a leader in between.
struct SharedPath {
    first: usize,
    last: usize,
    misses: Vec<LeadMiss>,
    /// The hot code behind the path can read the flags from their slot.
    flags_in_slot: bool,
}

/// The accesses of a region that share translations.
#[derive(Default)]
pub(in super::super) struct SharedPages {
    /// Roles of the following blocks, and of the first one of each leader.
    roles: FastHashMap<BlockId, PageRole>,
    /// In the order of the layout.
    paths: Vec<SharedPath>,
    /// The last lookup of a leader.
    miss: Option<(LentElement, PageLead)>,
    /// Slots of the frame.
    pins: Vec<i32>,
    /// The current code is a second copy of a path.
    is_apart: bool,
    /// Every access has its own lookup.
    is_disabled: bool,
    /// The same for the current function, whose code cannot do otherwise.
    is_refused: bool,
}

impl PageLead {
    fn of(page: &SharedPage, pin: i32) -> Option<Self> {
        let end = page.bytes.end;
        let (alignment, distance) = page
            .alignment
            .map_or((1, 0), |needed| (needed.bytes, needed.distance));
        // The last byte that has the alignment is in the page of the last one.
        let behind = (end - 1).wrapping_sub(distance) & (i64::from(alignment) - 1);
        Some(Self {
            first: i32::try_from(page.bytes.start).ok()?,
            last: i32::try_from(end - 1 - behind).ok()?,
            alignment,
            writes: page.writes,
            pin,
        })
    }
}

impl SharedPages {
    /// Slot with the translation for the block.
    pub(in super::super) fn pin(&self, block: BlockId) -> Option<i32> {
        match self.role(block)? {
            PageRole::Follow(pin) => Some(pin),
            PageRole::Lead(_) => None,
        }
    }

    fn role(&self, block: BlockId) -> Option<PageRole> {
        self.roles.get(&block).copied().filter(|_| !self.is_apart)
    }
}

impl X86_64Lowerer {
    /// Let accesses of a straight path share their lookups, which is the default.
    pub fn set_shared_pages(&mut self, on: bool) {
        self.shared_pages.is_disabled = !on;
    }

    /// Set whether the code of the next attempt to lower a function can have
    /// shared lookups.
    pub(in super::super) fn permit_shared_pages(&mut self, permitted: bool) {
        self.shared_pages.is_refused = !permitted;
    }

    /// Whether the last attempt had shared lookups.
    pub(in super::super) fn has_shared_pages(&self) -> bool {
        !self.shared_pages.roles.is_empty()
    }

    /// How the memory operand of the block shares its translation, in a loop with
    /// two copies or on a path.
    pub(in super::super) fn access_role(&self, block: BlockId) -> Option<PageRole> {
        let pin = self.operand_pin(block).map(PageRole::Follow);
        pin.or_else(|| self.shared_pages.role(block))
    }

    /// Start with a function in which every access has its own lookup.
    pub(in super::super) fn forget_shared_pages(&mut self) {
        let SharedPages {
            is_disabled,
            is_refused,
            ..
        } = self.shared_pages;
        self.shared_pages = SharedPages {
            is_disabled,
            is_refused,
            ..SharedPages::default()
        };
    }

    /// Find the paths of the region behind [`Self::forget_shared_pages`].
    /// `continues` tells whether a block is the only way into the next one of the
    /// layout and leaves its count to it. `runs` has the runs of accesses by their
    /// first blocks.
    pub(in super::super) fn find_shared_pages(
        &mut self,
        blocks: &[&SmirBlock],
        flag_uses: &[FlagUse],
        continues: &[bool],
        runs: &[Option<AccessRun>],
    ) {
        if self.shared_pages.is_disabled
            || self.shared_pages.is_refused
            || runs.is_empty()
            || !self.lends_state_pointer()
            || !self.lowers_mode64()
            || self.has_compact_blocks()
        {
            return;
        }
        let mut start = 0;
        while start < blocks.len() {
            let mut units = Vec::new();
            let mut index = start;
            while index < blocks.len() {
                let is_first = index == start;
                if !is_first && !continues[index - 1] {
                    break;
                }
                let run = runs[index].as_ref();
                let end = index + run.map_or(1, AccessRun::len);
                let members = &blocks[index..end];
                if !members.iter().all(|block| self.is_path_block(block)) {
                    break;
                }
                let block = blocks[index];
                let has_pin = members.iter().any(|b| self.operand_pin(b.id).is_some());
                let shares = !has_pin
                    && (run.is_some() || flag_uses[index].accesses() && self.can_lead_page(block));
                units.push(PathUnit {
                    blocks: index - start..end - start,
                    leads: shares,
                    follows: shares || !has_pin && self.has_pinned_transfer(block),
                    transfer: transfer_access(&block.terminator),
                });
                index = end;
            }
            if units.len() > 1 {
                self.add_shared_pages(blocks, start, &units);
            }
            start = index.max(start + 1);
        }
    }

    /// Whether the block is a transfer in 64-bit code whose sequence can find its
    /// memory with the translation of another access.
    fn has_pinned_transfer(&self, block: &SmirBlock) -> bool {
        if !self.leaves_through_link(block) || self.refuses_role(block.id) {
            return false;
        }
        match &block.terminator {
            Terminator::Return { .. } => {
                let bytes = &self.x86_instruction_bytes;
                x86_near_return_terminal_shape_valid(block, bytes, self.x86_lift_mode())
                    .is_some_and(|shape| {
                        shape.pop_total as u32 == shape.width.bytes()
                            && self.has_stack_links(shape.width, shape.stack_width)
                    })
            }
            Terminator::Call {
                target: CallTarget::GuestAddr(_),
                ..
            } => self.has_stack_links(MemWidth::B8, OpWidth::W64),
            Terminator::IndirectBranchMem { addr, .. }
            | Terminator::Call {
                target: CallTarget::IndirectMem(addr),
                ..
            } => {
                let registers = self.probe_registers(|_| false);
                self.classify_fast_tlb_addr(addr)
                    .is_some_and(|addr| self.can_form_host_address(&addr.parts(), &registers))
            }
            _ => false,
        }
    }

    /// Whether the translations of the inline TLB stay valid behind the block, and
    /// whether the region can contain its code twice. Lookups in the slow copy of a
    /// loop fail too often for a path.
    fn is_path_block(&self, block: &SmirBlock) -> bool {
        (self.lowers_operations(block.id) || self.split_blocks.contains(&block.id))
            && self.page_role(block.id).is_none()
            && !self.is_in_slow_copy(block.id)
            && block
                .ops
                .iter()
                .all(|op| page_loops::keeps_translations(&op.kind))
    }

    /// Find the leaders of the path whose first block is at `start`.
    fn add_shared_pages(&mut self, blocks: &[&SmirBlock], start: usize, units: &[PathUnit]) {
        let end = units.last().map_or(0, |unit| unit.blocks.end);
        let path = &blocks[start..start + end];
        for page in shared_pages(path, units, &RULES) {
            while self.shared_pages.pins.len() <= page.slot {
                let slot = self.regalloc.alloc_stack_slot();
                self.shared_pages.pins.push(slot);
            }
            let pin = self.shared_pages.pins[page.slot];
            let Some(lead) = PageLead::of(&page, pin) else {
                continue;
            };
            let first = start + units[page.leader].blocks.start;
            let shared = &mut self.shared_pages;
            let mut last = first;
            for &follower in &page.followers {
                let unit = &units[follower].blocks;
                for block in &path[unit.clone()] {
                    shared.roles.insert(block.id, PageRole::Follow(pin));
                }
                last = start + unit.end - 1;
            }
            shared.roles.insert(blocks[first].id, PageRole::Lead(lead));
            // The leaders have the order of the layout.
            match shared.paths.last_mut() {
                Some(path) if first <= path.last => path.last = path.last.max(last),
                _ => shared.paths.push(SharedPath {
                    first,
                    last,
                    misses: Vec::new(),
                    flags_in_slot: false,
                }),
            }
        }
    }

    /// The lookup of a leader. Behind a hit, the registers of the result are as
    /// after [`Self::emit_lent_translation`].
    pub(super) fn emit_leading_lookup(
        &mut self,
        address: &AddressParts,
        lead: &PageLead,
    ) -> Result<LentElement, LowerError> {
        let lookup = self
            .emit_lent_translation(address, 1, lead.writes, Some(lead))
            .ok_or_else(|| LowerError::UnsupportedOp {
                op: "shared translation without lent registers".to_string(),
            })?;
        self.shared_pages.miss = Some((lookup, *lead));
        Ok(lookup)
    }

    /// Continue behind the hot code of the blocks `first` to `last` of the layout.
    pub(in super::super) fn end_shared_blocks(&mut self, first: usize, last: usize) {
        let flags_in_slot = self.has_flags_in_slot();
        let miss = self.shared_pages.miss.take();
        let paths = &mut self.shared_pages.paths;
        let Some(path) = paths
            .iter_mut()
            .find(|path| (path.first..=path.last).contains(&first))
        else {
            debug_assert!(miss.is_none());
            return;
        };
        path.misses.extend(miss.map(|(lookup, lead)| LeadMiss {
            block: first,
            lookup,
            lead,
        }));
        if last == path.last {
            path.flags_in_slot = flags_in_slot;
        }
    }

    /// Emit the second copies of the paths. `lower` emits one block of the layout,
    /// whose code finds the flags in the host and leaves them there.
    pub(in super::super) fn emit_paths_apart(
        &mut self,
        blocks: &[&SmirBlock],
        continues: &[bool],
        mut lower: impl FnMut(&mut Self, usize) -> Result<(), LowerError>,
    ) -> Result<(), LowerError> {
        self.shared_pages.is_apart = true;
        for path in std::mem::take(&mut self.shared_pages.paths) {
            self.compact_block = true;
            let members = path.first..=path.last;
            let hot_code: Vec<(BlockId, usize)> = blocks[members.clone()]
                .iter()
                .filter_map(|block| Some((block.id, *self.block_offsets.get(&block.id)?)))
                .collect();
            let mut misses = path.misses.iter();
            let first = misses.next().filter(|miss| miss.block == path.first);
            let first = first.ok_or_else(|| {
                LowerError::Internal("path without the lookup of its first access".into())
            })?;
            self.begin_apart(first)?;
            let mut starts = Vec::new();
            for index in members {
                starts.push(self.code.position());
                let is_last = index == path.last;
                let next = blocks.get(index + 1).filter(|_| continues[index]);
                self.next_layout_block = next.map(|next| next.id);
                lower(self, index)?;
                if let Some(next) = next.filter(|_| is_last) {
                    if path.flags_in_slot {
                        let registers = self.probe_registers(|_| false);
                        self.emit_host_save_flags(&registers);
                    }
                    self.emit_jump_to_block(next.id);
                }
            }
            for miss in misses {
                self.begin_apart(miss)?;
                self.code.emit_u8(0xE9); // jmp .start
                let field = self.code.position() as i64;
                let start = starts[miss.block - path.first] as i64;
                self.code.emit_i32((start - (field + 4)) as i32);
            }
            // Jumps lead to the hot code.
            self.block_offsets.extend(hot_code);
        }
        self.shared_pages.is_apart = false;
        self.compact_block = false;
        Ok(())
    }

    /// Start with the code behind a failed lookup, and return the flags to the
    /// host.
    fn begin_apart(&mut self, miss: &LeadMiss) -> Result<(), LowerError> {
        let field = miss.lookup.miss.ok_or_else(|| {
            LowerError::Internal("leader without a lookup of its own".to_string())
        })?;
        self.patch_rel32_to_current(field)?;
        for failure in self.emit_lookup_of_two_pages(&miss.lookup, &miss.lead, field) {
            self.patch_rel32_to_current(failure)?;
        }
        self.begin_missed_code(&miss.lookup.known);
        self.emit_unpark_flags();
        self.begin_unparked_code();
        Ok(())
    }
}

/// The access of a transfer in 64-bit code that has no operation of its own.
fn transfer_access(terminator: &Terminator) -> Option<(Address, u32, bool)> {
    const SIZE: u32 = 8;
    match terminator {
        Terminator::Call {
            target: CallTarget::IndirectMem(addr),
            ..
        } => Some((addr.clone(), SIZE, false)),
        Terminator::Call { .. } => {
            let element = Address::BaseOffset {
                base: VReg::Arch(ArchReg::X86(X86Reg::Rsp)),
                offset: -i64::from(SIZE),
                disp_size: DispSize::Auto,
            };
            Some((element, SIZE, true))
        }
        Terminator::IndirectBranchMem { addr, .. } => Some((addr.clone(), SIZE, false)),
        _ => None,
    }
}

/// Where the flags are around the blocks of a second copy.
pub(in super::super) const FLAGS_APART: FlagPlace = FlagPlace {
    parks: false,
    need: super::flag_places::SlotNeed::Nothing,
    accepts: false,
    ignores: false,
};
