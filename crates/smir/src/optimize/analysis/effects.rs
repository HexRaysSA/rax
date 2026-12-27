//! Register and flag effects of the operations of a function, as numbers of a
//! [`RegisterTable`].

use std::ops::Range;

use crate::ir::flags::FlagSet;
use crate::ir::ops::OpKind;
use crate::ir::types::{ArchReg, OpWidth, VReg};
use crate::ir::{FunctionAttrs, SmirBlock};
use crate::optimize::liveness::{fully_defines, op_exit_observes_state};
use crate::optimize::local::operands::for_each_scalar_source;
use crate::optimize::local::transfer::scalar_result;

use super::registers::{RegisterTable, has_implicit_readers, holds_status_flags};

/// Flags that `kind` reads, including a read through a register name.
pub(in crate::optimize) fn flags_read_by(kind: &OpKind) -> FlagSet {
    let mut names_flags = false;
    // The operations of the scalar subset need no list of their operands.
    if !for_each_scalar_source(kind, |&source| names_flags |= holds_status_flags(source)) {
        names_flags = kind.source_vregs().into_iter().any(holds_status_flags);
    }
    flags_read(kind, names_flags)
}

/// [`flags_read_by`], when it is known whether `kind` names the flags.
fn flags_read(kind: &OpKind, names_flags: bool) -> FlagSet {
    let direct = kind.flags_read();
    if names_flags {
        direct.union(FlagSet::ALL_X86)
    } else {
        direct
    }
}

/// Effects of one operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::optimize) struct OpEffects {
    /// The source registers start here in the number list of the function, and
    /// the destinations follow them.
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

impl OpEffects {
    /// Effects of `kind` with these registers, without their numbers.
    fn of(kind: &OpKind, sources: &[VReg], destinations: &[VReg], attrs: &FunctionAttrs) -> Self {
        let defines_fully = fully_defines(kind, destinations);
        let is_predicated_load = matches!(kind, OpKind::PredLoad { .. } | OpKind::PredVLoad { .. });
        Self {
            flags_read: flags_read(kind, sources.iter().copied().any(holds_status_flags)),
            flags_written: kind.flags_written(),
            flags_must_write: kind.flags_must_write(),
            defines_fully,
            reads_destinations: !defines_fully && !is_predicated_load,
            exit_observes: op_exit_observes_state(kind, attrs),
            // An operation without a destination exists for an effect that the
            // metadata does not describe, unless an earlier pass left it as a
            // no-operation.
            required: kind.has_side_effects()
                || (destinations.is_empty() && !matches!(kind, OpKind::Nop))
                || destinations.iter().copied().any(has_implicit_readers),
            ..Self::default()
        }
    }

    /// [`Self::of`] an operation with the scalar result `destination` of
    /// [`scalar_result`]. Most operations of a function are of this kind. None
    /// of them accesses memory, exits or has an effect besides the result and
    /// the flags.
    fn of_scalar(kind: &OpKind, names_flags: bool, destination: VReg) -> Self {
        let flags_written = kind.flags_written();
        let flags_must_write = if flags_written.is_empty() {
            FlagSet::EMPTY
        } else {
            kind.flags_must_write()
        };
        let defines_fully = match destination {
            VReg::Virtual(_)
            | VReg::Arch(ArchReg::Arm(_) | ArchReg::RiscV(_) | ArchReg::Ebpf(_)) => true,
            _ => fully_defines(kind, &[destination]),
        };
        Self {
            flags_read: flags_read(kind, names_flags),
            flags_written,
            flags_must_write,
            defines_fully,
            reads_destinations: !defines_fully,
            exit_observes: false,
            required: has_implicit_readers(destination),
            ..Self::default()
        }
    }
}

/// Effects of the operations of a function, by block.
#[derive(Default)]
pub(in crate::optimize) struct Effects {
    ops: Vec<OpEffects>,
    numbers: Vec<u32>,
    /// Place of each block in `ops`. A block that is collected again leaves its
    /// old place unused.
    blocks: Vec<Range<u32>>,
    /// Memory for the registers of one operation.
    registers: Vec<VReg>,
}

impl Effects {
    /// Forget all effects and make room for `blocks` blocks with `ops`
    /// operations.
    pub(in crate::optimize) fn reset(&mut self, blocks: usize, ops: usize) {
        self.ops.clear();
        self.ops.reserve(ops);
        self.numbers.clear();
        self.numbers.reserve(ops * 3);
        self.blocks.clear();
        self.blocks.resize(blocks, 0..0);
    }

    /// Record the effects of `block`, the one at `index`.
    pub(in crate::optimize) fn collect(
        &mut self,
        index: usize,
        block: &SmirBlock,
        attrs: &FunctionAttrs,
        table: &mut RegisterTable,
    ) {
        let start = self.ops.len() as u32;
        for op in &block.ops {
            let effects = match self.scalar_operation(&op.kind, table) {
                Some(effects) => effects,
                None => self.operation(&op.kind, attrs, table),
            };
            debug_assert_eq!(
                effects,
                OpEffects {
                    first: effects.first,
                    sources: effects.sources,
                    destinations: effects.destinations,
                    ..OpEffects::of(&op.kind, &op.kind.source_vregs(), &op.kind.dests(), attrs)
                },
                "{:?}",
                op.kind
            );
            self.ops.push(effects);
        }
        self.blocks[index] = start..self.ops.len() as u32;
    }

    fn operation(
        &mut self,
        kind: &OpKind,
        attrs: &FunctionAttrs,
        table: &mut RegisterTable,
    ) -> OpEffects {
        self.registers.clear();
        kind.append_source_vregs(&mut self.registers);
        let source_count = self.registers.len();
        kind.append_dests(&mut self.registers);
        let (sources, destinations) = self.registers.split_at(source_count);

        let first = self.numbers.len();
        self.numbers
            .extend(sources.iter().filter_map(|&source| table.intern(source)));
        let middle = self.numbers.len();
        self.numbers.extend(
            destinations
                .iter()
                .filter_map(|&destination| table.intern(destination)),
        );
        OpEffects {
            first: first as u32,
            sources: (middle - first) as u16,
            destinations: (self.numbers.len() - middle) as u16,
            ..OpEffects::of(kind, sources, destinations, attrs)
        }
    }

    /// [`Self::operation`] for the scalar subset, which needs no list of the
    /// registers. `None` for the other operations.
    fn scalar_operation(&mut self, kind: &OpKind, table: &mut RegisterTable) -> Option<OpEffects> {
        let (destination, _) = scalar_result(kind)?;
        let first = self.numbers.len();
        let mut names_flags = false;
        let is_scalar = for_each_scalar_source(kind, |&source| {
            names_flags |= holds_status_flags(source);
            self.numbers.extend(table.intern(source));
        });
        if !is_scalar {
            return None;
        }
        let middle = self.numbers.len();
        self.numbers.extend(table.intern(destination));
        Some(OpEffects {
            first: first as u32,
            sources: (middle - first) as u16,
            destinations: (self.numbers.len() - middle) as u16,
            ..OpEffects::of_scalar(kind, names_flags, destination)
        })
    }

    pub(in crate::optimize) fn block(&self, index: usize) -> BlockEffects<'_> {
        let Range { start, end } = self.blocks[index];
        BlockEffects {
            ops: &self.ops[start as usize..end as usize],
            numbers: &self.numbers,
        }
    }
}

/// Effects of the operations of one block.
#[derive(Clone, Copy)]
pub(in crate::optimize) struct BlockEffects<'a> {
    ops: &'a [OpEffects],
    numbers: &'a [u32],
}

impl<'a> BlockEffects<'a> {
    pub(in crate::optimize) fn ops(self) -> &'a [OpEffects] {
        self.ops
    }

    pub(in crate::optimize) fn sources(self, op: &OpEffects) -> &'a [u32] {
        let first = op.first as usize;
        &self.numbers[first..first + op.sources as usize]
    }

    pub(in crate::optimize) fn destinations(self, op: &OpEffects) -> &'a [u32] {
        let first = op.first as usize + op.sources as usize;
        &self.numbers[first..first + op.destinations as usize]
    }
}
