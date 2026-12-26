//! Registration list of the local, flag, memory and vector passes.
//!
//! The pipeline in [`super::pipeline`] runs its own global passes and every
//! pass of [`PASSES`]. To add a pass, add its module to `mod.rs` and one entry
//! here:
//!
//! - `stage` places the pass in the pipeline,
//! - `level` is the lowest optimization level that runs it. A pass that is not
//!   ready for the pipeline uses `None`: the tests still run it,
//! - `counter` names the [`OptStats`] field that receives the number of
//!   changes. The pipeline repeats its rounds until no pass reports a change,
//!   so a pass returns zero when it left the function as it was.
//!
//! A block pass may only read registers that the block already reads, or that
//! it defines itself before the read: the live sets of the other blocks stay as
//! they are.
//!
//! The random-program tests of `rax-smir-interpreter` run every entry alone and
//! as part of the pipeline, through [`super::pass_names`] and
//! [`super::run_passes`].

use crate::ir::flags::FlagSet;
use crate::ir::types::VReg;
use crate::ir::{FunctionAttrs, SmirBlock, SmirFunction};

use super::analysis::registers::{RegisterTable, contains};
use super::{OptLevel, OptStats};

/// Facts about the code around a block that a block pass may rely on.
///
/// Both live-out sets are upper bounds: they contain everything that a
/// successor, a region exit or the interpreter can observe after the block.
pub(super) struct BlockContext<'a> {
    pub(super) attrs: &'a FunctionAttrs,
    /// Status flags observable after the block.
    pub(super) flags_out: FlagSet,
    table: &'a RegisterTable,
    registers_out: &'a [u64],
}

impl<'a> BlockContext<'a> {
    pub(super) fn new(
        attrs: &'a FunctionAttrs,
        flags_out: FlagSet,
        table: &'a RegisterTable,
        registers_out: &'a [u64],
    ) -> Self {
        Self {
            attrs,
            flags_out,
            table,
            registers_out,
        }
    }

    /// Whether `register` is observable after the block, including by the
    /// terminator.
    pub(super) fn register_observed_after(&self, register: VReg) -> bool {
        match self.table.number(register) {
            Some(number) => contains(self.registers_out, number),
            // Nothing named the register when the live sets were computed.
            None => matches!(register, VReg::Arch(_)),
        }
    }
}

/// Position of a pass in the pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    /// Every round, before dead-code elimination of the next round.
    Round,
    /// Once, after the last round. Passes that select operation shapes for the
    /// lowerers belong here, because no later pass takes the shapes apart.
    Final,
}

/// Entry point of a pass. It returns the number of changes it made.
#[derive(Clone, Copy)]
pub(super) enum PassBody {
    Block(fn(&mut SmirBlock, &BlockContext<'_>) -> usize),
    Function(fn(&mut SmirFunction) -> usize),
}

/// One registered pass.
pub(super) struct Pass {
    pub(super) name: &'static str,
    pub(super) stage: Stage,
    pub(super) level: Option<OptLevel>,
    pub(super) counter: fn(&mut OptStats) -> &mut usize,
    pub(super) body: PassBody,
}

impl Pass {
    /// Whether the pipeline runs this pass at `level`.
    pub(super) fn enabled(&self, level: OptLevel) -> bool {
        match self.level {
            None | Some(OptLevel::O0) => false,
            Some(OptLevel::O1) => level != OptLevel::O0,
            Some(OptLevel::O2) => level == OptLevel::O2,
        }
    }
}

/// Registered passes in execution order within their stage.
pub(super) const PASSES: &[Pass] = &[
    Pass {
        name: "constant-folding",
        stage: Stage::Round,
        level: Some(OptLevel::O2),
        counter: |stats| &mut stats.expressions_folded,
        body: PassBody::Block(|block, _| super::constant_folding(block)),
    },
    Pass {
        name: "strength-reduction",
        stage: Stage::Round,
        level: Some(OptLevel::O2),
        counter: |stats| &mut stats.strength_reductions,
        body: PassBody::Block(|block, _| super::strength_reduction(block)),
    },
    Pass {
        name: "scalar-simplification",
        stage: Stage::Round,
        level: Some(OptLevel::O2),
        counter: |stats| &mut stats.local_rewrites,
        body: PassBody::Block(super::local::simplify_scalars_in),
    },
    Pass {
        name: "redundant-compares",
        stage: Stage::Round,
        level: Some(OptLevel::O2),
        counter: |stats| &mut stats.flag_rewrites,
        body: PassBody::Block(super::flags::remove_compares),
    },
    Pass {
        name: "forwarded-conditions",
        stage: Stage::Round,
        level: Some(OptLevel::O2),
        counter: |stats| &mut stats.flag_rewrites,
        body: PassBody::Function(super::flags::forward_conditions),
    },
    Pass {
        name: "folded-addresses",
        stage: Stage::Round,
        level: Some(OptLevel::O2),
        counter: |stats| &mut stats.memory_rewrites,
        body: PassBody::Block(super::memory::fold_addresses),
    },
    Pass {
        name: "redundant-loads",
        stage: Stage::Round,
        level: Some(OptLevel::O2),
        counter: |stats| &mut stats.redundant_loads_eliminated,
        body: PassBody::Function(super::redundant_load_elimination),
    },
    Pass {
        name: "absorbed-definitions",
        stage: Stage::Final,
        level: Some(OptLevel::O2),
        counter: |stats| &mut stats.local_rewrites,
        body: PassBody::Block(super::local::absorb_definitions),
    },
    // Local proof pass for generic, unhinted vector moves. Source encoding
    // hints and provenance-covered operations remain unchanged.
    Pass {
        name: "vector-alignment",
        stage: Stage::Final,
        level: Some(OptLevel::O2),
        counter: |stats| &mut stats.vector_alignments_inferred,
        body: PassBody::Function(super::vector_alignment_inference),
    },
];
