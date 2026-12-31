//! What comes between a load-exclusive and its store-exclusive.
//!
//! The monitor in the frame compares values, so a store of an equal value by another
//! CPU does not fail the store-exclusive. If this CPU has not accessed memory since the
//! load-exclusive, nothing can tell that from a load immediately before the
//! store-exclusive: the load may be that late, and has the same value there. With another
//! access in between, the load would have to come before that one. An example is a list
//! whose first element is replaced by the second one, which is read from the first.
//!
//! So a CPU with peers passes an armed monitor on to the runtime before every other
//! access. The runtime loads again and compares the values, which counts as the
//! load-exclusive for the same reason, and its monitor notices all stores from then on.
//! The compiler finds where the monitor in the frame may be armed, and only the accesses
//! there test it. The calls that let the CPU execute an instruction and the exits pass
//! the monitor on for every CPU, see `emit_publish_at_exit`.

use crate::ir::SmirFunction;
use crate::ir::ops::OpKind;
use crate::ir::types::BlockId;
use crate::optimize::page_loops::Role;

use super::Aarch64X86_64Lowerer;
use super::exclusive::uses_monitor;

/// Whether the monitor in the frame may be armed behind `kind`, or `None` if `kind` leaves
/// it alone.
fn arms_monitor(kind: &OpKind) -> Option<bool> {
    uses_monitor(kind).then(|| match kind {
        OpKind::LoadExclusive { .. } => true,
        OpKind::ArmHostAccess(_) => !kind.writes_memory(),
        _ => false,
    })
}

impl Aarch64X86_64Lowerer {
    /// Whether the runtime has to know the reservation before `kind` executes.
    fn needs_runtime_monitor(&self, kind: &OpKind) -> bool {
        self.shared_memory && !uses_monitor(kind) && (kind.reads_memory() || kind.writes_memory())
    }

    /// Whether the monitor may be armed behind `kind`, if it may be before it as `armed` says.
    pub(super) fn is_armed_behind(&self, kind: &OpKind, armed: bool) -> bool {
        arms_monitor(kind).unwrap_or(armed && !self.needs_runtime_monitor(kind))
    }

    /// Find the blocks at whose start the monitor in the frame may be armed.
    pub(super) fn find_armed_blocks(&mut self, func: &SmirFunction) {
        self.armed_blocks.clear();
        if self.monitor.is_none() {
            return;
        }
        let mut pending: Vec<_> = func.blocks.iter().collect();
        while let Some(block) = pending.pop() {
            if !self.keeps_monitor(block.id) {
                continue;
            }
            let entry = self.armed_blocks.contains(&block.id);
            let is_armed = block
                .ops
                .iter()
                .fold(entry, |armed, op| self.is_armed_behind(&op.kind, armed));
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
    /// They need the runtime monitor.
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

    /// Pass the monitor on before `kind` if that needs it.
    pub(super) fn emit_hand_off_before(&mut self, kind: &OpKind) {
        if self.monitor_may_be_armed && self.needs_runtime_monitor(kind) {
            self.emit_tested_hand_off();
        }
    }

    /// Pass the monitor in the frame on to the runtime if it is armed. RFLAGS does not
    /// hold NZCV.
    pub(super) fn emit_tested_hand_off(&mut self) {
        let Some(armed) = self.emit_test_monitor() else {
            return;
        };
        self.monitor_may_be_armed = false;
        self.emit_cold_path(vec![armed], |s| {
            let live = s.homes.live_temporaries(s.operation);
            s.emit_spill(&live)?;
            s.emit_hand_off_monitor();
            s.emit_reload(&live)
        });
    }
}
