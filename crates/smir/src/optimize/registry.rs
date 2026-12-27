//! Registration list of the local and memory passes.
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
//!   so a pass returns zero when it left the block as it was.
//!
//! A pass may only read registers and flags that the block already reads before
//! it writes them, or that it defines itself before the read: the live sets of
//! the other blocks stay as they are.
//!
//! The random-program tests of `rax-smir-interpreter` run every entry alone and
//! as part of the pipeline, through [`super::pass_names`] and
//! [`super::run_passes`].

use crate::ir::types::VReg;
use crate::ir::{FunctionAttrs, SmirBlock};

use super::analysis::registers::{RegisterTable, contains};
use super::local::facts::Facts;
use super::local::guest::Guest;
use super::{OptLevel, OptStats};

/// Facts about the code around a block that a pass may rely on.
///
/// The live-out set is an upper bound: it contains everything that a successor,
/// a region exit or the interpreter can observe after the block.
pub(super) struct BlockContext<'a> {
    pub(super) attrs: &'a FunctionAttrs,
    /// Guest of the function.
    pub(super) guest: Guest,
    table: &'a RegisterTable,
    registers_out: &'a [u64],
}

impl<'a> BlockContext<'a> {
    pub(super) fn new(
        attrs: &'a FunctionAttrs,
        guest: Guest,
        table: &'a RegisterTable,
        registers_out: &'a [u64],
    ) -> Self {
        Self {
            attrs,
            guest,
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
    /// Every round. The passes repeat on each block, together with dead-code
    /// elimination, until none of them changes it.
    Round,
    /// Once, after the last round. Passes that select operation shapes for the
    /// lowerers belong here, because no later pass takes the shapes apart.
    Final,
}

/// One registered pass.
pub(super) struct Pass {
    pub(super) name: &'static str,
    pub(super) stage: Stage,
    pub(super) level: Option<OptLevel>,
    pub(super) counter: fn(&mut OptStats) -> &mut usize,
    /// Entry point of the pass. It returns the number of changes it made. The
    /// facts are memory that all passes share, with arbitrary contents.
    pub(super) run: fn(&mut SmirBlock, &BlockContext<'_>, &mut Facts) -> usize,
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
        name: "scalar-simplification",
        stage: Stage::Round,
        level: Some(OptLevel::O2),
        counter: |stats| &mut stats.local_rewrites,
        run: super::local::simplify_scalars_in,
    },
    Pass {
        name: "folded-addresses",
        stage: Stage::Round,
        level: Some(OptLevel::O2),
        counter: |stats| &mut stats.memory_rewrites,
        run: super::memory::fold_addresses,
    },
    Pass {
        name: "absorbed-definitions",
        stage: Stage::Final,
        level: Some(OptLevel::O2),
        counter: |stats| &mut stats.local_rewrites,
        run: super::local::absorb_definitions,
    },
];
