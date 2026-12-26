//! Register and flag effects of the operations of a function, as numbers of a
//! [`RegisterTable`].

use crate::ir::flags::FlagSet;
use crate::ir::ops::OpKind;
use crate::ir::types::VReg;
use crate::ir::{FunctionAttrs, SmirBlock};
use crate::optimize::liveness::{op_exit_observes_state, op_fully_defines};

use super::registers::{RegisterTable, has_implicit_readers, holds_status_flags};

/// Flags that `kind` reads, including a read through a register name.
///
/// `sources` are the source registers of `kind`.
pub(in crate::optimize) fn flags_read(kind: &OpKind, sources: &[VReg]) -> FlagSet {
    let direct = kind.flags_read();
    if sources.iter().any(|&source| holds_status_flags(source)) {
        direct.union(FlagSet::ALL_X86)
    } else {
        direct
    }
}

/// Effects of one operation.
#[derive(Clone, Copy, Default)]
pub(in crate::optimize) struct OpEffects {
    /// The source registers start here in the number list of the block, and the
    /// destinations follow them.
    first: u32,
    sources: u16,
    destinations: u16,
    pub(in crate::optimize) flags_read: FlagSet,
    pub(in crate::optimize) flags_written: FlagSet,
    pub(in crate::optimize) flags_must_write: FlagSet,
    /// The operation overwrites all of every destination.
    pub(in crate::optimize) defines_fully: bool,
    /// The operation needs the old values of its destinations even when nothing
    /// reads the new ones. A predicated load does not: it accesses memory for
    /// an unused result, too, but only passes the old value on.
    pub(in crate::optimize) reads_destinations: bool,
    /// The interpreter can take over at this operation and then observes every
    /// architectural register and flag from before it.
    pub(in crate::optimize) exit_observes: bool,
    /// Removing the operation is observable even when nothing reads a result.
    pub(in crate::optimize) required: bool,
}

/// Effects of the operations of one block.
#[derive(Default)]
pub(in crate::optimize) struct BlockEffects {
    ops: Vec<OpEffects>,
    numbers: Vec<u32>,
}

impl BlockEffects {
    /// Record the effects of `block`, reusing the memory of `self`.
    pub(in crate::optimize) fn collect(
        &mut self,
        block: &SmirBlock,
        attrs: &FunctionAttrs,
        table: &mut RegisterTable,
    ) {
        self.ops.clear();
        self.numbers.clear();
        for op in &block.ops {
            let first = self.numbers.len();
            let sources = op.kind.source_vregs();
            self.numbers
                .extend(sources.iter().filter_map(|&source| table.intern(source)));
            let middle = self.numbers.len();
            let destinations = op.kind.dests();
            self.numbers.extend(
                destinations
                    .iter()
                    .filter_map(|&destination| table.intern(destination)),
            );
            let nop = matches!(op.kind, OpKind::Nop);
            let defines_fully = op_fully_defines(&op.kind);
            let is_predicated_load =
                matches!(op.kind, OpKind::PredLoad { .. } | OpKind::PredVLoad { .. });
            self.ops.push(OpEffects {
                first: first as u32,
                sources: (middle - first) as u16,
                destinations: (self.numbers.len() - middle) as u16,
                flags_read: flags_read(&op.kind, &sources),
                flags_written: op.kind.flags_written(),
                flags_must_write: op.kind.flags_must_write(),
                defines_fully,
                reads_destinations: !defines_fully && !is_predicated_load,
                exit_observes: op_exit_observes_state(&op.kind, attrs),
                // An operation without a destination exists for an effect that
                // the metadata does not describe, unless an earlier pass left
                // it as a no-operation.
                required: op.kind.has_side_effects()
                    || (destinations.is_empty() && !nop)
                    || destinations.iter().copied().any(has_implicit_readers),
            });
        }
    }

    pub(in crate::optimize) fn ops(&self) -> &[OpEffects] {
        &self.ops
    }

    pub(in crate::optimize) fn sources(&self, op: &OpEffects) -> &[u32] {
        let first = op.first as usize;
        &self.numbers[first..first + op.sources as usize]
    }

    pub(in crate::optimize) fn destinations(&self, op: &OpEffects) -> &[u32] {
        let first = op.first as usize + op.sources as usize;
        &self.numbers[first..first + op.destinations as usize]
    }
}
