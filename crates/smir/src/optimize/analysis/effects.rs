//! Register and flag effects of the operations of a function, as numbers of a
//! [`RegisterTable`].

use std::ops::Range;

use crate::ir::flags::FlagSet;
use crate::ir::ops::OpKind;
use crate::ir::ops::contract::{Contract, Inspection};
use crate::ir::types::VReg;
use crate::ir::{FunctionAttrs, SmirBlock};
use crate::optimize::liveness::fully_defines;

use super::registers::{RegisterTable, has_implicit_readers, holds_status_flags};

/// Flags that `kind` reads, including a read through a register name.
pub(in crate::optimize) fn flags_read_by(kind: &OpKind) -> FlagSet {
    let mut names_flags = false;
    kind.visit_sources(|source| names_flags |= holds_status_flags(source));
    flags_read(kind.flags_read(), names_flags)
}

fn flags_read(direct: FlagSet, names_flags: bool) -> FlagSet {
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
    fn of(
        kind: &OpKind,
        contract: Contract,
        names_flags: bool,
        destinations: &[VReg],
        attrs: &FunctionAttrs,
    ) -> Self {
        let defines_fully = fully_defines(kind, contract, destinations);
        let is_predicated_load = matches!(kind, OpKind::PredLoad { .. } | OpKind::PredVLoad { .. });
        Self {
            flags_read: flags_read(contract.read, names_flags),
            flags_written: contract.written,
            flags_must_write: contract.must_write,
            defines_fully,
            reads_destinations: !defines_fully && !is_predicated_load,
            exit_observes: contract.exit_observes_state(attrs.precise_memory_exits),
            // An operation without a destination exists for an effect that the
            // metadata does not describe, unless an earlier pass left it as a
            // no-operation.
            required: contract.has_side_effects()
                || (destinations.is_empty() && !matches!(kind, OpKind::Nop))
                || destinations.iter().copied().any(has_implicit_readers),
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
    /// Reusable storage for the destinations of one operation.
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
            let effects = self.operation(&op.kind, attrs, table);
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
        let first = self.numbers.len();
        let mut names_flags = false;
        self.registers.clear();
        let contract = kind.inspect(Inspection::Analyze, |reg, write| {
            if write {
                self.registers.push(reg);
            } else {
                names_flags |= holds_status_flags(reg);
                self.numbers.extend(table.intern(reg));
            }
        });
        let middle = self.numbers.len();
        self.numbers
            .extend(self.registers.iter().filter_map(|&reg| table.intern(reg)));
        OpEffects {
            first: first as u32,
            sources: (middle - first) as u16,
            destinations: (self.numbers.len() - middle) as u16,
            ..OpEffects::of(kind, contract, names_flags, &self.registers, attrs)
        }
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
