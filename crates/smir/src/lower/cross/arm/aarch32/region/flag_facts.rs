//! What the [plan of the condition flags](super::flag_plan) has to know about a region.

use super::budget::BudgetPlan;
use super::emit::{
    HostEmitter, RuntimeUse, always_calls_runtime, block_at, keeps_translations, service_kind,
    targets,
};
use super::flag_plan::{FlagPlan, PieceFacts, Start};
use super::layout::{Layout, Piece, Role};
use super::op::{Insn, Op};
use super::pairs::ExclusivePair;
use super::windows::{self, Segment};
use super::{Block, Region, ServiceKind};

/// A region and how its code uses the budget and exclusive accesses.
pub(super) struct FlagFacts<'a, E> {
    pub region: &'a Region,
    /// The blocks that can follow each block.
    pub successors: &'a [Vec<usize>],
    pub budget: &'a BudgetPlan,
    pub pairs: &'a [ExclusivePair],
    pub emitter: &'a E,
}

impl<E: HostEmitter> FlagFacts<'_, E> {
    /// Plans the flags. Gives a loop a [first iteration](Role::First) or a
    /// [check](Role::Check) of its own if the other iterations have flags elsewhere than in
    /// memory at their start.
    pub fn plan(&self, layout: &mut Layout) -> FlagPlan {
        if !E::DELAYS_FLAGS {
            return FlagPlan::without_delays(layout.pieces.len());
        }
        let loops = self.loops(layout);
        if loops.is_empty() {
            return FlagPlan::new(&self.pieces(layout));
        }
        let undivided = layout.pieces.clone();
        let all: Vec<_> = loops.iter().map(|&block| (block, Role::First)).collect();
        layout.split_starts(&all);
        let plan = FlagPlan::new(&self.pieces(layout));
        let start = |&block: &usize| {
            let later = layout.piece(block, Role::Only);
            let role = if plan.needs_origins(later) {
                Role::First
            } else {
                Role::Check
            };
            plan.relies_on_origins(later).then_some((block, role))
        };
        let starts: Vec<_> = loops.iter().filter_map(start).collect();
        layout.pieces = undivided;
        layout.split_starts(&starts);
        FlagPlan::new(&self.pieces(layout))
    }

    /// The first blocks of the loops that have no fast copy.
    fn loops(&self, layout: &Layout) -> Vec<usize> {
        let is_only = |block: usize| layout.pieces[layout.entry(block)].role == Role::Only;
        let is_loop = |&block: &usize| {
            let mut later = block..self.region.blocks.len();
            is_only(block)
                && !self.is_in_pair(block)
                && later.any(|from| is_only(from) && self.successors[from].contains(&block))
        };
        (0..self.region.blocks.len()).filter(is_loop).collect()
    }

    /// Whether the block has code between two exclusive accesses in different blocks. A
    /// copy of this code goes on in the middle of the last one.
    fn is_in_pair(&self, block: usize) -> bool {
        let is_part =
            |pair: &ExclusivePair| pair.load.0 == block || pair.following.contains(&block);
        let mut pairs = self.pairs.iter();
        pairs.any(|pair| !pair.following.is_empty() && is_part(pair))
    }

    fn pieces(&self, layout: &Layout) -> Vec<PieceFacts<'_>> {
        // The code stores the flags before it leaves the first round of a fast copy at its
        // start.
        let ways = layout.behind_ends(self.successors);
        let pieces = layout.pieces.iter().zip(ways);
        pieces
            .map(|(piece, ways)| self.piece(layout, piece, ways))
            .collect()
    }

    fn piece(
        &self,
        layout: &Layout,
        &Piece {
            block: number,
            role,
        }: &Piece,
        ways: Vec<usize>,
    ) -> PieceFacts<'_> {
        let block = &self.region.blocks[number];
        let mut facts = PieceFacts {
            insns: &block.insns,
            runtime: Vec::new(),
            ways: ways.into_iter().map(Some).collect(),
            start: Start::Entered { is_checked: true },
            can_delay: false,
        };
        match role {
            Role::Guard(_) | Role::Wait(_) | Role::Check => {
                facts.insns = &[];
                // The next piece has no flags elsewhere, or the code goes on behind the
                // start of that piece.
                facts.ways.clear();
                return facts;
            }
            // The fast copy goes on in the middle of a block of the slow one.
            Role::Slow(_) => {}
            Role::First => facts.can_delay = true,
            Role::Only if self.is_in_pair(number) => {}
            Role::Only => {
                let has_first = layout.pieces[layout.entry(number)].role == Role::First;
                facts.start = match (self.budget.is_head(number), has_first) {
                    (false, _) => Start::Inner,
                    (true, false) => Start::Checked,
                    (true, true) => Start::Repeated,
                };
                facts.can_delay = true;
            }
            Role::Fast(which, round) => {
                facts.start = match (layout.loops[which].head() == number, round) {
                    (false, _) => Start::Inner,
                    (true, 0) => Start::Checked,
                    // The first round goes on here if the budget does not last for all.
                    (true, _) => Start::Entered { is_checked: false },
                };
                facts.can_delay = true;
            }
        }
        // The code that calls the runtime for the accesses in a window finds the flags where
        // the other code has them. So the windows do not count.
        facts.runtime = match role {
            Role::Fast(which, _) => {
                let found = &layout.loops[which];
                let is_pinned = |position| found.pin((number, position)).is_some();
                let segments = segments(block, found.free_slots(), is_pinned, self.emitter);
                runtime_uses(block, &segments, is_pinned, self.emitter)
            }
            _ => runtime_uses(block, &[], |_| false, self.emitter),
        };
        if targets(block).any(|target| block_at(self.region, target).is_none()) {
            facts.ways.push(None);
        }
        facts
    }
}

/// The segments of a block with at most `slots` windows at a time. The accesses at the
/// positions for which `is_pinned` holds need no window.
pub(super) fn segments<E: HostEmitter>(
    block: &Block,
    slots: usize,
    is_pinned: impl Fn(usize) -> bool,
    emitter: &E,
) -> Vec<Segment> {
    windows::plan(
        block,
        slots,
        |op| keeps_translations(op, emitter),
        is_pinned,
    )
}

/// When the runtime or code outside of the region sees the state in front of each
/// instruction, in the copy of the block that contains `segments`. `is_pinned` tells which
/// positions have an access without a check.
///
/// An access in a window has no service. It needs the state only where the window is
/// opened, because the code can go on in the other copy there.
pub(super) fn runtime_uses<E: HostEmitter>(
    block: &Block,
    segments: &[Segment],
    is_pinned: impl Fn(usize) -> bool,
    emitter: &E,
) -> Vec<RuntimeUse> {
    let mut opens = vec![false; block.insns.len()];
    let mut is_covered: Vec<bool> = (0..block.insns.len()).map(is_pinned).collect();
    for segment in segments {
        for (position, window) in (segment.first..).zip(&segment.uses) {
            is_covered[position] |= window.is_some();
        }
        for window in &segment.windows {
            opens[window.opened] = true;
        }
    }
    let of_insn = |(position, insn): (usize, &Insn)| {
        let own = runtime_use(&insn.op, emitter);
        match own {
            RuntimeUse::Sometimes if is_covered[position] && !opens[position] => RuntimeUse::Never,
            RuntimeUse::Never if opens[position] => RuntimeUse::Sometimes,
            _ => own,
        }
    };
    block.insns.iter().enumerate().map(of_insn).collect()
}

/// When the runtime or code outside of the region sees the state in front of an operation
/// whose memory access has a check.
fn runtime_use<E: HostEmitter>(op: &Op, emitter: &E) -> RuntimeUse {
    let is_direct = matches!(op, Op::Branch { .. } | Op::CompareBranch { .. });
    if op.is_control() && !is_direct || op.is_served() || always_calls_runtime(op, emitter) {
        return RuntimeUse::Always;
    }
    match service_kind(op, emitter) {
        // These can change the flags.
        Some(ServiceKind::System | ServiceKind::Raise | ServiceKind::Callout) => RuntimeUse::Always,
        Some(_) => RuntimeUse::Sometimes,
        None => RuntimeUse::Never,
    }
}
