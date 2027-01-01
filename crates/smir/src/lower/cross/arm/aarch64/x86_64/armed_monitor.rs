//! What comes between a load-exclusive and its store-exclusive.
//!
//! The monitor in the frame compares values, so a store of an equal value by another
//! CPU does not fail the store-exclusive. If this CPU has not accessed memory since the
//! load-exclusive, nothing can tell that from a load immediately before the
//! store-exclusive: the load may be that late, and has the same value there. With another
//! access in between, the load would have to come before that one. An example is a list
//! whose first element is replaced by the second one, which is read from the first.
//!
//! A CPU with peers therefore has two ways to make a load-exclusive:
//!
//! - If the function has a path to a store-exclusive with another access on it, the
//!   load-exclusive needs an open granule, whose version changes with every store, see
//!   `open_granule`. Otherwise the runtime makes both accesses. Its monitor notices all
//!   stores.
//! - The others compare values. If another access comes behind them on the way to an exit,
//!   the CPU passes the armed monitor on to the runtime before that access. The runtime
//!   loads again and compares the values, which counts as the load-exclusive for the same
//!   reason. The compiler finds where such a monitor may be armed, and only the accesses
//!   there test it.
//!
//! The calls that let the CPU execute an instruction and the exits pass every monitor on,
//! see `emit_publish_at_exit`.

use crate::hash::FastHashMap;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::BlockId;
use crate::ir::{SmirBlock, SmirFunction};
use crate::lower::LowerError;
use crate::optimize::page_loops::Role;

use super::Aarch64X86_64Lowerer;
use super::exclusive::{exclusive_load_size, is_exclusive_store, uses_monitor};

/// The position of an operation: its block and its index there.
pub(super) type Position = (BlockId, usize);

/// What lies between a position and the store-exclusives that follow it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Ahead {
    /// There is a path to a store-exclusive without another access.
    store: bool,
    /// There is a path to a store-exclusive with another access.
    access_and_store: bool,
}

impl Ahead {
    fn or(self, other: Self) -> Self {
        Self {
            store: self.store || other.store,
            access_and_store: self.access_and_store || other.access_and_store,
        }
    }

    /// What is ahead of an access that comes before `self`.
    fn behind_access(self) -> Self {
        Self {
            store: false,
            access_and_store: self.store || self.access_and_store,
        }
    }
}

impl Aarch64X86_64Lowerer {
    /// Whether another CPU can notice how `kind` is ordered with a load-exclusive.
    fn is_other_access(&self, kind: &OpKind) -> bool {
        self.shared_memory && !uses_monitor(kind) && (kind.reads_memory() || kind.writes_memory())
    }

    /// Whether a load-exclusive at `position` of this function needs an open granule.
    pub(super) fn needs_open_granule(&self, position: Position) -> bool {
        self.open_loads.contains(&position)
    }

    /// Whether a monitor that compares values may be armed behind the operation `kind` at
    /// `position`, if it may be before it as `armed` says.
    fn is_armed_behind(&self, position: Position, kind: &OpKind, armed: bool) -> bool {
        if !uses_monitor(kind) {
            return armed && !self.is_other_access(kind);
        }
        exclusive_load_size(kind).is_some() && !self.needs_open_granule(position)
    }

    /// Find the load-exclusives that need an open granule and the blocks at whose start a
    /// monitor that compares values may be armed. Both sets are empty.
    pub(super) fn find_armed_monitors(&mut self, func: &SmirFunction) {
        if self.monitor.is_none() {
            return;
        }
        // The tables of the runtime have the granules. Tags would have to be compared.
        if self.shared_memory && self.recent_pages && self.tagged_memory.is_none() {
            self.find_open_loads(func);
        }
        self.find_armed_blocks(func);
    }

    /// The position in front of `op`, for which `ahead` is what lies behind it.
    fn ahead_of(&self, op: &SmirOp, ahead: Ahead) -> Ahead {
        if uses_monitor(&op.kind) {
            Ahead {
                store: is_exclusive_store(&op.kind),
                access_and_store: false,
            }
        } else if self.is_other_access(&op.kind) {
            ahead.behind_access()
        } else {
            ahead
        }
    }

    /// What is ahead at the end of `block`, where `starts` has the starts of the blocks.
    fn ahead_at_end(&self, block: &SmirBlock, starts: &FastHashMap<BlockId, Ahead>) -> Ahead {
        let successors = block.successors().into_iter();
        successors
            .filter_map(|successor| starts.get(&successor).copied())
            .fold(Ahead::default(), Ahead::or)
    }

    fn find_open_loads(&mut self, func: &SmirFunction) {
        let is_load = |op: &SmirOp| exclusive_load_size(&op.kind).is_some();
        let mut ops = func.blocks.iter().flat_map(|block| &block.ops);
        if !ops.any(is_load) {
            return;
        }
        let mut starts = FastHashMap::default();
        loop {
            let mut changed = false;
            for block in func.blocks.iter().rev() {
                let end = self.ahead_at_end(block, &starts);
                let start = if self.guards_shared_memory(block.id) {
                    end.behind_access()
                } else if self.keeps_monitor(block.id) {
                    let ops = block.ops.iter().rev();
                    ops.fold(end, |ahead, op| self.ahead_of(op, ahead))
                } else {
                    Ahead::default()
                };
                changed |= starts.insert(block.id, start).unwrap_or_default() != start;
            }
            if !changed {
                break;
            }
        }
        for block in &func.blocks {
            let mut ahead = self.ahead_at_end(block, &starts);
            for (index, op) in block.ops.iter().enumerate().rev() {
                // A pair of doublewords has no single store.
                let fits = exclusive_load_size(&op.kind).is_some_and(|size| size <= 8);
                if fits && ahead.access_and_store {
                    self.open_loads.insert((block.id, index));
                }
                ahead = self.ahead_of(op, ahead);
            }
        }
    }

    fn find_armed_blocks(&mut self, func: &SmirFunction) {
        let mut pending: Vec<_> = func.blocks.iter().collect();
        while let Some(block) = pending.pop() {
            if !self.keeps_monitor(block.id) {
                continue;
            }
            let entry = self.armed_blocks.contains(&block.id);
            let ops = block.ops.iter().enumerate();
            let is_armed = ops.fold(entry, |armed, (index, op)| {
                self.is_armed_behind((block.id, index), &op.kind, armed)
            });
            if !is_armed {
                continue;
            }
            for successor in block.successors() {
                if self.armed_blocks.insert(successor) {
                    pending.extend(func.get_block(successor));
                }
            }
        }
    }

    /// Whether `block` is the guard of a loop, which looks up the pages of its accesses.
    pub(super) fn guards_shared_memory(&self, block: BlockId) -> bool {
        self.shared_memory && matches!(self.page_role(block), Some(Role::Guard(_)))
    }

    /// Whether the monitor in the frame can still be armed at the end of `block`. An
    /// exit and the code around the interpreter pass it on.
    fn keeps_monitor(&self, block: BlockId) -> bool {
        !self.guards_shared_memory(block)
            && !self.native_exits.contains_key(&block)
            && !self.fallback_blocks.contains_key(&block)
    }

    /// Pass the monitor on before the current operation `kind` if that needs it.
    pub(super) fn emit_hand_off_before(&mut self, kind: &OpKind) {
        if self.monitor_may_be_armed && self.is_other_access(kind) {
            self.emit_tested_hand_off();
        }
        let position = (self.block, self.operation);
        self.monitor_may_be_armed = self.is_armed_behind(position, kind, self.monitor_may_be_armed);
    }

    /// Pass the monitor in the frame on to the runtime if it is armed. RFLAGS does not
    /// hold NZCV.
    pub(super) fn emit_tested_hand_off(&mut self) {
        let Some(armed) = self.emit_test_monitor() else {
            return;
        };
        self.monitor_may_be_armed = false;
        self.emit_cold_path(vec![armed], |s| s.emit_spilled_hand_off());
    }

    /// Pass the monitor in the frame on to the runtime between other operations.
    pub(super) fn emit_spilled_hand_off(&mut self) -> Result<(), LowerError> {
        let live = self.homes.live_temporaries(self.operation);
        self.emit_spill(&live)?;
        self.emit_hand_off_monitor();
        self.emit_reload(&live)
    }
}
