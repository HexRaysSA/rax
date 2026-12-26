//! Pass order, rounds and statistics.
//!
//! The pipeline simplifies the control-flow graph first, because longer blocks
//! give every block pass more to work with. It then repeats rounds of
//! dead-code elimination and simplification until a round changes nothing or
//! [`MAX_ROUNDS`] is reached. A pass skips the blocks that did not change since
//! it last left them alone, so the closing rounds cost little.

use std::collections::HashSet;
use std::hash::Hasher;

use crate::hash::FastHasher;
use crate::ir::SmirFunction;
use crate::ir::types::BlockId;
use crate::ir::validate::{FunctionShape, validate};

use super::analysis::graph::Graph;
use super::cfg::{YieldingBlocks, fold_equal_targets, merge_blocks};
use super::dead_code::eliminate_dead;
use super::global::values::simplify_values;
use super::liveness::Liveness;
use super::registry::{BlockContext, PASSES, Pass, PassBody, Stage};
use super::{OptLevel, OptStats, branch_folding, constant_propagation, copy_propagation};

/// Limit on the rounds of one function. Every pass moves toward a simpler
/// function, so the limit only bounds the compile time of unusual inputs.
const MAX_ROUNDS: usize = 8;

/// Limit on the walks over the whole function between the rounds.
const MAX_WALKS: usize = 2;

/// Passes that the pipeline runs itself, in the order of their first use.
const BUILTIN: [&str; 6] = [
    "branch-folding",
    "block-merging",
    "dead-code",
    "constant-propagation",
    "copy-propagation",
    "value-numbering",
];

/// How native code will run a function, beyond its
/// [`FunctionAttrs`](crate::ir::FunctionAttrs).
///
/// The default promises nothing: every block may be entered from outside, so
/// that no fact about a register crosses a block boundary, and blocks may be
/// merged and removed.
#[derive(Clone, Copy, Debug, Default)]
pub struct RegionContract<'a> {
    /// Control enters the function at its entry block only.
    pub single_entry: bool,
    /// Empty blocks in whose place the interpreter runs guest code. It reads
    /// and writes the complete state and continues at the targets of the
    /// terminator, or leaves the function.
    pub callouts: Option<&'a HashSet<BlockId>>,
    /// Blocks after which native code can stop, for example on the edges that
    /// close a loop. The interpreter then observes the complete state. Backward
    /// edges need no entry when
    /// [`yield_backward_edges`](crate::ir::FunctionAttrs) is set.
    pub stops_after: Option<&'a HashSet<BlockId>>,
    /// Keep the list of blocks: the native code counts retired instructions by
    /// block. Conditional branches may still become unconditional.
    pub keep_blocks: bool,
}

impl RegionContract<'_> {
    pub(super) fn is_callout(&self, block: BlockId) -> bool {
        self.callouts
            .is_some_and(|callouts| callouts.contains(&block))
    }
}

/// State of the block passes for one block.
#[derive(Clone, Copy, Default)]
struct BlockState {
    /// The operations changed after `liveness` read them.
    changed: bool,
    /// Fingerprint of the block passes that last ran without a change, and of
    /// the live sets that they saw. A later change of the operations clears it.
    settled: Option<u64>,
}

struct Pipeline<'a> {
    function: &'a mut SmirFunction,
    contract: RegionContract<'a>,
    stats: OptStats,
    graph: Graph,
    yielding: YieldingBlocks,
    liveness: Liveness,
    blocks: Vec<BlockState>,
    /// The graph or the operations changed since the last liveness update.
    stale: bool,
    /// What every pass must keep. `None` turns the checks off.
    shape: Option<FunctionShape>,
}

impl<'a> Pipeline<'a> {
    /// A pipeline that checks the function after every pass in builds with
    /// debug assertions. A function that is not valid to begin with is the
    /// caller's affair and stays unchecked.
    fn new(function: &'a mut SmirFunction, contract: RegionContract<'a>) -> Self {
        let checked = cfg!(debug_assertions) && validate(function).is_ok();
        let shape = checked.then(|| FunctionShape::of(function));
        Self {
            shape,
            ..Self::unchecked(function, contract)
        }
    }

    fn unchecked(function: &'a mut SmirFunction, contract: RegionContract<'a>) -> Self {
        let mut yielding = YieldingBlocks::of(function);
        yielding.extend(contract.stops_after.into_iter().flatten().copied());
        Self {
            blocks: vec![BlockState::default(); function.blocks.len()],
            stats: OptStats::new(),
            graph: region_graph(function, &contract),
            yielding,
            function,
            contract,
            liveness: Liveness::default(),
            stale: true,
            shape: None,
        }
    }

    /// Check the function after the passes called `name`.
    fn verify(&self, name: &str) {
        if let Some(shape) = &self.shape
            && let Err(message) = shape.check(self.function)
        {
            panic!("invalid SMIR after {name}: {message}");
        }
    }

    fn block_changed(&mut self, index: usize) {
        self.blocks[index] = BlockState {
            changed: true,
            settled: None,
        };
        self.stale = true;
    }

    /// Account for a pass that may have changed any block or edge.
    fn function_changed(&mut self) {
        self.graph = region_graph(self.function, &self.contract);
        self.blocks.clear();
        self.blocks.resize(
            self.function.blocks.len(),
            BlockState {
                changed: true,
                settled: None,
            },
        );
        self.stale = true;
    }

    fn update_liveness(&mut self) {
        if !self.stale {
            return;
        }
        let changed: Vec<bool> = self.blocks.iter().map(|block| block.changed).collect();
        self.liveness
            .update(self.function, &self.graph, &self.yielding, &changed);
        for block in &mut self.blocks {
            block.changed = false;
        }
        self.stale = false;
    }

    fn fold_branches(&mut self) -> usize {
        if self.contract.keep_blocks {
            fold_equal_targets(self.function)
        } else {
            branch_folding(self.function)
        }
    }

    fn merge_blocks(&mut self) -> usize {
        if self.contract.keep_blocks {
            return 0;
        }
        let contract = &self.contract;
        merge_blocks(self.function, &mut self.yielding, &|block| {
            contract.is_callout(block)
        })
    }

    /// Unreachable blocks and unconditional edges.
    fn simplify_graph(&mut self) -> usize {
        let folded = self.fold_branches();
        let merged = self.merge_blocks();
        self.stats.branches_folded += folded;
        self.stats.blocks_merged += merged;
        if folded + merged > 0 {
            self.function_changed();
            self.verify("branch-folding, block-merging");
        }
        folded + merged
    }

    fn eliminate_dead(&mut self) -> usize {
        self.update_liveness();
        let mut total = 0;
        let mut live = Vec::new();
        let replayed = !self.function.x86_instruction_bytes.is_empty();
        for index in 0..self.function.blocks.len() {
            live.clear();
            live.extend_from_slice(self.liveness.registers_out(index));
            let removed = eliminate_dead(
                &mut self.function.blocks[index],
                self.liveness.effects(index),
                self.liveness.table(),
                &mut live,
                self.liveness.flags_out(index),
                self.liveness.architectural(),
                replayed,
            );
            if removed.total() > 0 {
                self.stats.dead_flags_eliminated += removed.flags;
                self.stats.dead_ops_eliminated += removed.ops;
                total += removed.total();
                self.block_changed(index);
            }
        }
        if total > 0 {
            self.verify("dead-code");
        }
        total
    }

    /// Run consecutive block passes, block by block.
    fn run_block_passes(&mut self, passes: &[&Pass], constants_and_copies: bool) -> usize {
        self.update_liveness();
        // A block that these passes leave alone can still change in others.
        let mut group = FastHasher::default();
        group.write_u8(u8::from(constants_and_copies));
        for pass in passes {
            group.write(pass.name.as_bytes());
        }
        let group = group.finish();
        let mut total = 0;
        for index in 0..self.function.blocks.len() {
            let registers_out = self.liveness.registers_out(index);
            let flags_out = self.liveness.flags_out(index);
            let mut fingerprint = FastHasher::default();
            fingerprint.write_u64(group);
            fingerprint.write_u8(flags_out.0);
            for &word in registers_out {
                fingerprint.write_u64(word);
            }
            let fingerprint = fingerprint.finish();
            if self.blocks[index].settled == Some(fingerprint) {
                continue;
            }

            let block = &mut self.function.blocks[index];
            let mut changes = 0;
            if constants_and_copies {
                let constants = constant_propagation(block);
                let copies = copy_propagation(block);
                self.stats.constants_propagated += constants;
                self.stats.copies_propagated += copies;
                changes += constants + copies;
            }
            let context = BlockContext::new(
                &self.function.attrs,
                flags_out,
                self.liveness.table(),
                registers_out,
            );
            for pass in passes {
                if let PassBody::Block(run) = pass.body {
                    let changed = run(block, &context);
                    *(pass.counter)(&mut self.stats) += changed;
                    changes += changed;
                }
            }
            if changes > 0 {
                total += changes;
                self.block_changed(index);
            } else {
                self.blocks[index].settled = Some(fingerprint);
            }
        }
        if total > 0 && self.shape.is_some() {
            let mut names: Vec<&str> = passes.iter().map(|pass| pass.name).collect();
            if constants_and_copies {
                names.insert(0, "constant-propagation, copy-propagation");
            }
            self.verify(&names.join(", "));
        }
        total
    }

    /// Number the values of the function and use what that tells.
    fn number_values(&mut self) -> usize {
        self.update_liveness();
        let before = self.stats.total();
        let changed = simplify_values(
            self.function,
            &self.graph,
            &self.liveness,
            &self.contract,
            &mut self.stats,
        );
        if changed.is_empty() {
            return 0;
        }
        // The walk keeps the blocks but may drop edges between them.
        self.graph = region_graph(self.function, &self.contract);
        for index in changed {
            self.block_changed(index);
        }
        self.verify("value-numbering");
        self.stats.total() - before
    }

    fn run_function_pass(&mut self, pass: &Pass) -> usize {
        let PassBody::Function(run) = pass.body else {
            return 0;
        };
        let changes = run(self.function);
        *(pass.counter)(&mut self.stats) += changes;
        if changes > 0 {
            self.function_changed();
            self.verify(pass.name);
        }
        changes
    }

    /// Run the registered passes of `stage` at `level`: the block passes
    /// together, then the function passes.
    fn run_registered(&mut self, stage: Stage, level: OptLevel, propagate: bool) -> usize {
        let passes: Vec<&Pass> = PASSES
            .iter()
            .filter(|pass| pass.stage == stage && pass.enabled(level))
            .collect();
        let (block_passes, function_passes): (Vec<&Pass>, Vec<&Pass>) = passes
            .into_iter()
            .partition(|pass| matches!(pass.body, PassBody::Block(_)));
        let mut changes = 0;
        if propagate || !block_passes.is_empty() {
            changes += self.run_block_passes(&block_passes, propagate);
        }
        for pass in function_passes {
            changes += self.run_function_pass(pass);
        }
        changes
    }

    fn run(&mut self, level: OptLevel) {
        if level == OptLevel::O2 {
            self.simplify_graph();
        }
        let mut walks = if level == OptLevel::O2 { MAX_WALKS } else { 0 };
        for _ in 0..MAX_ROUNDS {
            let mut changes = self.eliminate_dead();
            changes += self.run_registered(Stage::Round, level, true);
            if changes == 0 {
                // The blocks are as simple as their own operations allow.
                if walks == 0 || self.number_values() == 0 {
                    break;
                }
                walks -= 1;
            }
            if level == OptLevel::O2 {
                self.simplify_graph();
            }
        }
        self.run_registered(Stage::Final, level, false);
    }

    /// Run the pass called `name`. An unknown name returns `None`.
    fn run_named(&mut self, name: &str) -> Option<usize> {
        let block_pass = match name {
            "branch-folding" => {
                let folded = self.fold_branches();
                self.function_changed();
                return Some(folded);
            }
            "block-merging" => {
                let merged = self.merge_blocks();
                self.function_changed();
                return Some(merged);
            }
            "dead-code" => return Some(self.eliminate_dead()),
            "value-numbering" => return Some(self.number_values()),
            "constant-propagation" => constant_propagation,
            "copy-propagation" => copy_propagation,
            _ => {
                let pass = PASSES.iter().find(|pass| pass.name == name)?;
                return Some(match pass.body {
                    PassBody::Block(_) => self.run_block_passes(&[pass], false),
                    PassBody::Function(_) => self.run_function_pass(pass),
                });
            }
        };
        let changes = self.function.blocks.iter_mut().map(block_pass).sum();
        self.function_changed();
        self.verify(name);
        Some(changes)
    }
}

/// Run the optimization pipeline on a function.
pub fn optimize_function(function: &mut SmirFunction, level: OptLevel) -> OptStats {
    optimize_function_with_stats(function, level)
}

/// Run the optimization pipeline on a function, returning statistics.
///
/// Block-level passes are run to a fixpoint (they enable one another and change
/// liveness); liveness is brought up to date before each use, so dead-flag and
/// dead-code elimination always see correct, frontier-aware live-out sets. This
/// is the only entry point that is safe to use on JIT regions / against KVM —
/// the bare per-block passes assume a caller-supplied live-out and must not be
/// used directly on architectural regions.
pub fn optimize_function_with_stats(function: &mut SmirFunction, level: OptLevel) -> OptStats {
    optimize_region(function, level, &RegionContract::default())
}

/// Run the optimization pipeline on a function whose native code follows
/// `contract`.
///
/// A callout block with operations breaks the contract and leaves the function
/// as it is.
pub fn optimize_region(
    function: &mut SmirFunction,
    level: OptLevel,
    contract: &RegionContract<'_>,
) -> OptStats {
    if level == OptLevel::O0 || !callouts_are_empty(function, contract) {
        return OptStats::new();
    }
    let mut pipeline = Pipeline::new(function, *contract);
    pipeline.run(level);
    pipeline.stats
}

fn callouts_are_empty(function: &SmirFunction, contract: &RegionContract<'_>) -> bool {
    function
        .blocks
        .iter()
        .all(|block| block.ops.is_empty() || !contract.is_callout(block.id))
}

/// Edges of `function`. The interpreter can also take over in a callout.
fn region_graph(function: &SmirFunction, contract: &RegionContract<'_>) -> Graph {
    let mut graph = Graph::new(function);
    for &block in contract.callouts.into_iter().flatten() {
        graph.add_exit(block);
    }
    graph
}

/// [`optimize_region`] without the checks of debug builds, for measurements of
/// the passes themselves.
#[cfg(test)]
pub(super) fn optimize_unchecked(
    function: &mut SmirFunction,
    level: OptLevel,
    contract: &RegionContract<'_>,
) -> OptStats {
    let mut pipeline = Pipeline::unchecked(function, *contract);
    pipeline.run(level);
    pipeline.stats
}

/// Names of the passes that [`run_passes`] accepts, including the ones that no
/// optimization level runs yet.
pub fn pass_names() -> Vec<&'static str> {
    BUILTIN
        .into_iter()
        .chain(PASSES.iter().map(|pass| pass.name))
        .collect()
}

/// Run the passes called `names` in this order, with the live sets that the
/// pipeline would give them, and return the number of their changes. `None`
/// means that a name is unknown; the passes before it have run.
///
/// Passes that follow each other belong into one call. A later call no longer
/// knows the original addresses of merged blocks, which decide where native
/// code may yield.
pub fn run_passes(
    function: &mut SmirFunction,
    names: &[&str],
    contract: &RegionContract<'_>,
) -> Option<usize> {
    if !callouts_are_empty(function, contract) {
        return Some(0);
    }
    let mut pipeline = Pipeline::new(function, *contract);
    let mut changes = 0;
    for name in names {
        changes += pipeline.run_named(name)?;
    }
    Some(changes)
}
