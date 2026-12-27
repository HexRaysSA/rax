//! Pass order, rounds and statistics.
//!
//! The pipeline simplifies the control-flow graph first, because longer blocks
//! give every block pass more to work with. It then repeats rounds until one
//! changes nothing or [`MAX_ROUNDS`] is reached. A round computes the live sets
//! once and takes each block in turn through dead-code elimination and the
//! block passes until none of them changes it. A block is left out while its
//! operations and the live sets after it are what they were when the passes
//! last had nothing to do, so the closing rounds cost little.
//!
//! The live sets stay valid while the blocks of a round change. A block pass
//! reads only registers whose value the block has read or defined before, so a
//! block never needs more from the blocks before it than it did at the start of
//! the round. The next round computes the smaller sets.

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
use super::local::facts::Facts;
use super::local::guest::Guest;
use super::registry::{BlockContext, PASSES, Pass, Stage};
use super::{OptLevel, OptStats, branch_folding, constant_propagation, copy_propagation};

/// Limit on the rounds of one function. Every pass moves toward a simpler
/// function, so the limit only bounds the compile time of unusual inputs.
const MAX_ROUNDS: usize = 8;

/// Limit on the runs of each pass on one block in one round.
const MAX_BLOCK_ROUNDS: usize = 8;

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

/// One pass over a block.
#[derive(Clone, Copy)]
enum Step {
    DeadCode,
    Constants,
    Copies,
    Registered(&'static Pass),
}

/// State of the passes for one block.
#[derive(Clone, Copy, Default)]
struct BlockState {
    /// The operations changed after `liveness` read them.
    changed: bool,
    /// Fingerprint of the live sets after the block with which every step of a
    /// round last left it as it was. A later change of the operations clears
    /// it.
    settled: Option<u64>,
}

struct Pipeline<'a> {
    function: &'a mut SmirFunction,
    contract: RegionContract<'a>,
    guest: Guest,
    stats: OptStats,
    graph: Graph,
    yielding: YieldingBlocks,
    liveness: Liveness,
    blocks: Vec<BlockState>,
    /// The graph or the operations changed since the last liveness update.
    stale: bool,
    /// The graph changed since the last liveness update.
    graph_changed: bool,
    /// Memory for the working set of dead-code elimination.
    live: Vec<u64>,
    /// Memory for the facts of the registered passes.
    facts: Facts,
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
        let mut graph = Graph::new(function);
        let mut yielding = YieldingBlocks::of(function, &graph);
        yielding.extend(contract.stops_after.into_iter().flatten().copied());
        add_exits(&mut graph, &contract, &yielding);
        let guest = Guest::of(function);
        Self {
            blocks: vec![BlockState::default(); function.blocks.len()],
            guest,
            stats: OptStats::new(),
            graph,
            yielding,
            function,
            contract,
            liveness: Liveness::default(),
            stale: true,
            graph_changed: true,
            live: Vec::new(),
            facts: Facts::default(),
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

    /// Account for a pass that may have changed any edge.
    fn edges_changed(&mut self) {
        self.graph = Graph::new(self.function);
        add_exits(&mut self.graph, &self.contract, &self.yielding);
        self.stale = true;
        self.graph_changed = true;
    }

    /// Account for a pass that may have changed any block or edge.
    fn function_changed(&mut self) {
        self.edges_changed();
        self.blocks.clear();
        self.blocks.resize(
            self.function.blocks.len(),
            BlockState {
                changed: true,
                settled: None,
            },
        );
    }

    fn update_liveness(&mut self) {
        if !self.stale {
            return;
        }
        let changed: Vec<bool> = self.blocks.iter().map(|block| block.changed).collect();
        self.liveness
            .update(self.function, &self.graph, self.graph_changed, &changed);
        for block in &mut self.blocks {
            block.changed = false;
        }
        self.stale = false;
        self.graph_changed = false;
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

    /// Remove what nothing observes in the block at `index`. `None` means that
    /// the live sets do not cover the registers of the block.
    fn eliminate_dead(&mut self, index: usize) -> Option<usize> {
        if std::mem::take(&mut self.blocks[index].changed) {
            let block = &self.function.blocks[index];
            if !self.liveness.refresh(index, block, &self.function.attrs) {
                return None;
            }
        }
        self.live.clear();
        self.live
            .extend_from_slice(self.liveness.registers_out(index));
        let replayed = !self.function.x86_instruction_bytes.is_empty();
        let removed = eliminate_dead(
            &mut self.function.blocks[index],
            self.liveness.effects(index),
            self.liveness.table(),
            &mut self.live,
            self.liveness.flags_out(index),
            self.liveness.architectural(),
            replayed,
        );
        self.stats.dead_flags_eliminated += removed.flags;
        self.stats.dead_ops_eliminated += removed.ops;
        Some(removed.total())
    }

    /// Run `step` on the block at `index`. Returns the number of changes, or
    /// `None` when the live sets do not cover the registers of the block.
    fn run_step(&mut self, index: usize, step: Step) -> Option<usize> {
        let changes = match step {
            Step::DeadCode => self.eliminate_dead(index)?,
            Step::Constants => {
                let constants = constant_propagation(&mut self.function.blocks[index]);
                self.stats.constants_propagated += constants;
                constants
            }
            Step::Copies => {
                let copies = copy_propagation(&mut self.function.blocks[index]);
                self.stats.copies_propagated += copies;
                copies
            }
            Step::Registered(pass) => {
                let context = BlockContext::new(
                    &self.function.attrs,
                    self.guest,
                    self.liveness.table(),
                    self.liveness.registers_out(index),
                );
                let block = &mut self.function.blocks[index];
                let changes = (pass.run)(block, &context, &mut self.facts);
                *(pass.counter)(&mut self.stats) += changes;
                changes
            }
        };
        if changes > 0 {
            self.block_changed(index);
        }
        Some(changes)
    }

    /// Repeat `steps` on the block at `index` until none of them changes it.
    fn simplify_block(&mut self, index: usize, steps: &[Step]) -> usize {
        let mut fingerprint = FastHasher::default();
        fingerprint.write_u8(self.liveness.flags_out(index).0);
        for &word in self.liveness.registers_out(index) {
            fingerprint.write_u64(word);
        }
        let fingerprint = Some(fingerprint.finish());
        if self.blocks[index].settled == fingerprint {
            return 0;
        }

        let mut total = 0;
        let mut unchanged = 0;
        for &step in steps.iter().cycle().take(MAX_BLOCK_ROUNDS * steps.len()) {
            let Some(changes) = self.run_step(index, step) else {
                break;
            };
            total += changes;
            unchanged = if changes > 0 { 0 } else { unchanged + 1 };
            if unchanged == steps.len() {
                self.blocks[index].settled = fingerprint;
                break;
            }
        }
        total
    }

    /// Take every block through `steps`.
    fn simplify_blocks(&mut self, steps: &[Step]) -> usize {
        self.update_liveness();
        let changes = (0..self.function.blocks.len())
            .map(|index| self.simplify_block(index, steps))
            .sum();
        if changes > 0 {
            self.verify("dead-code and the block passes");
        }
        changes
    }

    /// Run `step` once on every block.
    fn run_on_blocks(&mut self, name: &str, step: Step) -> usize {
        self.update_liveness();
        let changes = (0..self.function.blocks.len())
            .filter_map(|index| self.run_step(index, step))
            .sum();
        if changes > 0 {
            self.verify(name);
        }
        changes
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
        self.edges_changed();
        for index in changed {
            self.block_changed(index);
        }
        self.verify("value-numbering");
        self.stats.total() - before
    }

    /// Run the passes of `level` except those called `without`. Only
    /// measurements leave out a pass.
    fn run(&mut self, level: OptLevel, without: &[&str]) {
        let enabled = |stage: Stage| {
            PASSES.iter().filter(move |pass| {
                pass.stage == stage && pass.enabled(level) && !without.contains(&pass.name)
            })
        };
        // Two passes cost more than they gain for some guests, as the
        // measurements in the specification show. Scalar simplification finds
        // most constants of RISC-V, and only Arm code repeats enough values.
        let propagates_constants = level == OptLevel::O1 || self.guest != Guest::RiscV;
        let mut numbers_values = level == OptLevel::O2
            && self.guest == Guest::Arm
            && !without.contains(&"value-numbering");
        let builtin = [
            ("dead-code", Step::DeadCode, true),
            (
                "constant-propagation",
                Step::Constants,
                propagates_constants,
            ),
            ("copy-propagation", Step::Copies, true),
        ];
        let steps: Vec<Step> = builtin
            .into_iter()
            .filter(|(name, _, runs)| *runs && !without.contains(name))
            .map(|(_, step, _)| step)
            .chain(enabled(Stage::Round).map(Step::Registered))
            .collect();

        if level == OptLevel::O2 {
            self.simplify_graph();
        }
        for _ in 0..MAX_ROUNDS {
            if self.simplify_blocks(&steps) == 0 {
                // The blocks are as simple as their own operations allow. One
                // walk over the function finds what more it can: a second one
                // changed no region of the measured programs.
                if !std::mem::take(&mut numbers_values) || self.number_values() == 0 {
                    break;
                }
            }
            if level == OptLevel::O2 {
                self.simplify_graph();
            }
        }
        for pass in enabled(Stage::Final) {
            self.run_on_blocks(pass.name, Step::Registered(pass));
        }
    }

    /// Run the pass called `name`. An unknown name returns `None`.
    fn run_named(&mut self, name: &str) -> Option<usize> {
        let step = match name {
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
            "value-numbering" => return Some(self.number_values()),
            "dead-code" => Step::DeadCode,
            "constant-propagation" => Step::Constants,
            "copy-propagation" => Step::Copies,
            _ => Step::Registered(PASSES.iter().find(|pass| pass.name == name)?),
        };
        Some(self.run_on_blocks(name, step))
    }
}

/// Run the optimization pipeline on a function.
pub fn optimize_function(function: &mut SmirFunction, level: OptLevel) -> OptStats {
    optimize_function_with_stats(function, level)
}

/// Run the optimization pipeline on a function, returning statistics.
///
/// Block-level passes are run to a fixpoint (they enable one another and change
/// liveness), always with live-out sets that hold everything a successor, an
/// exit or the interpreter can observe. This is the only entry point that is
/// safe to use on JIT regions / against KVM — the bare per-block passes assume a
/// caller-supplied live-out and must not be used directly on architectural
/// regions.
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
    pipeline.run(level, &[]);
    pipeline.stats
}

fn callouts_are_empty(function: &SmirFunction, contract: &RegionContract<'_>) -> bool {
    function
        .blocks
        .iter()
        .all(|block| block.ops.is_empty() || !contract.is_callout(block.id))
}

/// Record in `graph` where the interpreter can take over between two blocks.
fn add_exits(graph: &mut Graph, contract: &RegionContract<'_>, yielding: &YieldingBlocks) {
    for &block in contract.callouts.into_iter().flatten() {
        graph.add_exit(block);
    }
    yielding.add_exits(graph);
}

/// [`optimize_region`] without the checks of debug builds and without the
/// passes called `without`, for measurements of the passes themselves.
#[cfg(test)]
pub(super) fn optimize_unchecked(
    function: &mut SmirFunction,
    level: OptLevel,
    contract: &RegionContract<'_>,
    without: &[&str],
) -> OptStats {
    let mut pipeline = Pipeline::unchecked(function, *contract);
    pipeline.run(level, without);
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
