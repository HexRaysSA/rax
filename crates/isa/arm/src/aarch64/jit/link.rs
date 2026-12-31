//! The regions that native code branches to without returning to the runtime.
//!
//! Where a linked region ends, it looks up the guest PC in a table and branches
//! to the region it finds there. The runtime enters every region at least once
//! before that: it makes all checks of an entry and then adds the region to the
//! table. What it has checked holds until the table is invalidated:
//!
//! - A table belongs to one exception level and has one [`JitModeTag`], which
//!   covers the FP access controls and the SP alignment check, and one range of
//!   permitted PCs. The exception level may use another one in the next burst.
//! - EL1 has other tables while it uses the stack pointer of EL0. An `SVC` selects
//!   its own one and continues in the tables for that, whatever ran at EL1 before;
//!   see [`super::levels`].
//! - Each level has other tables in streaming mode, which a program enters and leaves
//!   often; see [`super::streaming`].
//! - A branch only finds a region that the runtime entered with the same
//!   PSTATE.BTYPE.
//! - A changed mapping, changed code and cache maintenance empty the tables, so
//!   that the next exit returns to the runtime. The tables of EL0 belong to one
//!   address space and are exchanged with it, see [`super::address_spaces`].
//!
//! The regions check the rest themselves: the instruction budget, exit requests
//! and the alignment of SP.
//!
//! There are separate tables for native code with the FP and SIMD state of the
//! guest and without it, because the runtime only provides that state once a
//! region needs it. The tables with it hold all regions that the runtime entered
//! with it: those that do not use the state preserve it. On AArch64 hosts, it is
//! in the host registers then; see `Aarch64GuestRegs::vectors_live`.

use std::sync::Arc;

use super::address_spaces::Half;
use super::compile::MultiBlockRegion;
use super::*;
use rax_smir::abi::aarch64::jump_table::A64JumpTables;
use rax_smir::hash::FastHashMap;

/// The regions of one exception level, with or without FP and SIMD state.
struct LinkTable {
    jumps: A64JumpTables,
    /// The regions whose code is in `jumps`, by their slot.
    regions: FastHashMap<usize, Arc<MultiBlockRegion>>,
    /// Whether a region in the [`Half`] was added since all were removed.
    used: [bool; 2],
    mode: JitModeTag,
    pc_bounds: Option<(u64, u64)>,
}

impl LinkTable {
    /// Move the regions in `half` of the address space, or all without one, to
    /// `removed`.
    fn invalidate(&mut self, removed: &mut Vec<Arc<MultiBlockRegion>>, half: Option<Half>) {
        let concerned = |other| half.is_none_or(|half| half == other);
        let used = &mut self.used;
        let stale = Half::BOTH.map(|half| concerned(half) && used[half as usize]);
        if stale == [false; 2] {
            return;
        }
        let jumps = &mut self.jumps;
        self.regions.retain(|&slot, region| {
            let stale = concerned(Half::of(region.entry_pc));
            if stale {
                jumps.remove(slot);
                removed.push(Arc::clone(region));
            }
            !stale
        });
        for (used, stale) in used.iter_mut().zip(stale) {
            *used &= !stale;
        }
    }

    fn insert(&mut self, slot: usize, region: &Arc<MultiBlockRegion>, code: u64) {
        self.jumps.insert(slot, region.entry_pc, code);
        self.regions.insert(slot, Arc::clone(region));
        self.used[Half::of(region.entry_pc) as usize] = true;
    }
}

/// Tables of an exception level: with FP and SIMD state or without it, and in
/// streaming mode or outside of it.
const TABLES_OF_LEVEL: usize = 4;

/// Exception levels with own tables. EL1 has others while it uses the stack pointer
/// of EL0.
pub(super) const LINKED_LEVELS: usize = 5;

/// The number of the exception level `el` among the [`LINKED_LEVELS`].
pub(super) fn linked_level(el: u8, has_own_stack: bool) -> usize {
    const EL1_WITH_USER_STACK: usize = 4;

    if el == 1 && !has_own_stack {
        EL1_WITH_USER_STACK
    } else {
        usize::from(el & 3)
    }
}

/// The place in [`RegionLinks::tables`] of the table for `el` and `mode`. The table
/// `with_fp` follows the one without FP and SIMD state, and those of EL0 come first.
fn table_index(el: u8, with_fp: bool, mode: JitModeTag) -> usize {
    TABLES_OF_LEVEL * linked_level(el, mode.has_own_stack())
        + 2 * usize::from(mode.streaming)
        + usize::from(with_fp)
}

/// The tables of EL0 for one address space.
#[derive(Default)]
pub(super) struct UserLinks([Option<Box<LinkTable>>; TABLES_OF_LEVEL]);

/// All tables of a CPU for the current address space.
#[derive(Default)]
pub(crate) struct RegionLinks {
    /// The tables of each exception level, see [`table_index`].
    tables: [Option<Box<LinkTable>>; LINKED_LEVELS * TABLES_OF_LEVEL],
    /// Tables without regions, for native code that returns at every exit.
    no_links: Option<Box<A64JumpTables>>,
    /// Regions that native code may still execute, although no table has them.
    removed: Vec<Arc<MultiBlockRegion>>,
}

impl RegionLinks {
    /// Drop the regions that were removed while native code was running. The
    /// caller is not in a region.
    pub(super) fn start_burst(&mut self) {
        self.removed.clear();
    }

    /// `Aarch64GuestRegs::jump_table_ptr` for a region that must not branch to
    /// others.
    pub(super) fn no_links(&mut self) -> u64 {
        self.no_links.get_or_insert_default().address()
    }

    /// Remove the regions in `half` of the address space, or all without one.
    /// [`Aarch64JitState::unlink_regions`] includes the other address spaces.
    pub(super) fn invalidate(&mut self, half: Option<Half>) {
        for table in self.tables.iter_mut().flatten() {
            table.invalidate(&mut self.removed, half);
        }
    }

    /// As [`Self::invalidate`] for tables that were set aside. Native code may
    /// still execute their regions.
    pub(super) fn invalidate_user(&mut self, links: &mut UserLinks, half: Option<Half>) {
        for table in links.0.iter_mut().flatten() {
            table.invalidate(&mut self.removed, half);
        }
    }

    /// Remove the regions in the lower half that run above EL0.
    pub(super) fn invalidate_kernel_lower_half(&mut self) {
        for table in self.tables[TABLES_OF_LEVEL..].iter_mut().flatten() {
            table.invalidate(&mut self.removed, Some(Half::Lower));
        }
    }

    /// Exchange the tables of EL0, which is not running.
    pub(super) fn swap_user(&mut self, other: &mut UserLinks) {
        self.tables[..TABLES_OF_LEVEL].swap_with_slice(&mut other.0);
    }

    /// `Aarch64GuestRegs::jump_table_ptr` for the regions of [`Self::table`].
    pub(super) fn address(
        &mut self,
        el: u8,
        with_fp: bool,
        mode: JitModeTag,
        pc_bounds: Option<(u64, u64)>,
    ) -> u64 {
        self.table(el, with_fp, mode, pc_bounds).jumps.address()
    }

    /// The table for regions that run at `el` under these conditions, `with_fp`
    /// if the runtime has provided the FP and SIMD state.
    fn table(
        &mut self,
        el: u8,
        with_fp: bool,
        mode: JitModeTag,
        pc_bounds: Option<(u64, u64)>,
    ) -> &mut LinkTable {
        let slot = &mut self.tables[table_index(el, with_fp, mode)];
        let table = slot.get_or_insert_with(|| {
            Box::new(LinkTable {
                jumps: Default::default(),
                regions: Default::default(),
                used: [false; 2],
                mode,
                pc_bounds,
            })
        });
        if table.mode != mode || table.pc_bounds != pc_bounds {
            table.invalidate(&mut self.removed, None);
            table.mode = mode;
            table.pc_bounds = pc_bounds;
        }
        table
    }
}

impl AArch64Cpu {
    /// Let other regions branch to `region`, which the caller is about to enter
    /// and has checked for the current state, whose tag is `mode`. `with_fp`
    /// tells whether the caller has provided the FP and SIMD state. Returns
    /// `Aarch64GuestRegs::jump_table_ptr` for it.
    pub(super) fn jit_link_region(
        &mut self,
        region: &Arc<MultiBlockRegion>,
        with_fp: bool,
        mode: JitModeTag,
    ) -> u64 {
        let Some(code) = region.linked_entry() else {
            return 0;
        };
        let pc = region.entry_pc;
        let slot = A64JumpTables::slot(pc, self.btype);
        let (el, pc_bounds) = (self.current_el, self.pc_bounds);
        let table = self.jit.links.table(el, with_fp, mode, pc_bounds);
        let address = table.jumps.address();
        let known = table.jumps.pc(slot) == pc;
        if !known && !self.jit.stale_code.is_pending() && self.jit_branch_may_land(pc) {
            let table = self.jit.links.table(el, with_fp, mode, pc_bounds);
            table.insert(slot, region, code);
        }
        address
    }
}
