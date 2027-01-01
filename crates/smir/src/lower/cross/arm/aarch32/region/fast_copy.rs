//! Emission of a [loop with two copies](super::page_loops).
//!
//! The driver emits the slow copy like every other block. This part emits the
//! guard, the fast copy and the ways from one to the other.
//!
//! In the fast copy, the budget is what the guard has allowed. The code puts the
//! rest back wherever it leaves the copy. An instruction that needs the runtime
//! leaves it before it has done anything, and the slow copy runs it.
//!
//! The first of several rounds takes the budget for all of them. If it does not last,
//! the code goes on in the round from which it does.

use super::Block;
use super::emit::{Driver, Emission, HostEmitter, Label, Route, block_at, branch_target};
use super::flag_facts::{runtime_uses, segments};
use super::flag_sources::FlagSources;
use super::layout::{Piece, Role};
use super::op::{Insn, Op};
use super::page_loops::{PageLoop, Pin, Refusal};
use super::pairs::Position;
use super::placement::Exchanges;
use super::recent_pages::Lookup;
use super::windows::Segment;

/// The labels to which a guard goes if the fast copy cannot run.
pub(super) struct Refusals(Vec<(Refusal, Label)>);

impl Refusals {
    /// The label for a refusal that [`PageLoop::refusals`] lists.
    pub fn label(&self, refusal: Refusal) -> Label {
        let found = self.0.iter().find(|(known, _)| *known == refusal);
        found.expect("the loop lists the refusal").1
    }
}

/// Code that follows a fast copy.
enum Exit {
    /// The guard of the loop with this number does not allow all rounds. The first one
    /// has charged them.
    Used { number: usize, flags: FlagSources },
    /// A branch leaves the loop. The budget has been charged for `ahead` instructions
    /// that do not run.
    Target {
        target: u64,
        ahead: u32,
        flags: FlagSources,
        exchanges: Exchanges,
    },
    /// The guard has not let the fast copy run.
    Refused { refusal: Refusal, slow: Label },
}

/// The way from an instruction of a fast copy to the same one of the slow copy.
struct Return {
    /// The piece of the fast copy.
    piece: usize,
    at: Position,
    from: Label,
    to: Option<Label>,
}

/// What the driver has to emit for the fast copies so far.
#[derive(Default)]
pub(super) struct FastCopies {
    exits: Vec<(Label, Exit)>,
    returns: Vec<Return>,
}

/// Whether only the slow copy has the code of an instruction that ends a block.
fn is_left_to_slow_copy(op: &Op) -> bool {
    let stays = matches!(op, Op::Branch { link: None, .. } | Op::CompareBranch { .. });
    op.is_control() && !stays
}

impl<'a, E: HostEmitter> Driver<'a, E> {
    /// The loop whose fast copy the current piece belongs to.
    pub(super) fn fast_loop(&self) -> Option<&'a PageLoop> {
        match self.layout.pieces[self.piece].role {
            Role::Fast(index, _) => Some(&self.layout.loops[index]),
            _ => None,
        }
    }

    /// The instructions behind the block of `piece` for which the fast copy has charged
    /// the budget.
    fn taken_ahead(&self, piece: usize) -> u32 {
        match self.layout.pieces[piece] {
            Piece {
                block,
                role: Role::Fast(index, round),
            } => self.layout.loops[index].taken_behind(block, round),
            _ => 0,
        }
    }

    /// Emits the guard of a loop, which runs into the fast copy.
    pub(super) fn guard(&mut self, index: usize) {
        let page_loop = &self.layout.loops[index];
        let slow = self.layout.piece(page_loop.head(), Role::Slow(index));
        let slow = self.labels[slow];
        let refusals: Vec<_> = page_loop
            .refusals()
            .map(|refusal| (refusal, self.emitter.new_label()))
            .collect();
        for &(refusal, label) in &refusals {
            self.fast
                .exits
                .push((label, Exit::Refused { refusal, slow }));
        }
        self.emitter.guard(page_loop, &Refusals(refusals));
        // The first round can expect the flags elsewhere than they are here.
        let first = self.layout.piece(page_loop.head(), Role::Fast(index, 0));
        if let Some(body) = self.bodies[first] {
            self.take_all_rounds(index, FlagSources::default());
            self.emitter.jump(body);
        }
    }

    /// Takes all rounds of the loop `number` from what the guard has allowed.
    fn take_all_rounds(&mut self, number: usize, flags: FlagSources) {
        let page_loop = &self.layout.loops[number];
        let end = self.emitter.new_label();
        self.fast.exits.push((end, Exit::Used { number, flags }));
        self.emitter
            .enter_iteration(page_loop.rounds * page_loop.charge(), end);
    }

    /// Emits the start of an iteration of the slow copy that follows another one.
    pub(super) fn wait(&mut self, index: usize) {
        let head = self.layout.loops[index].head();
        let guard = self.layout.piece(head, Role::Guard(index));
        self.emitter.wait(self.labels[guard]);
    }

    /// Emits a block of the fast copy of the loop `number`.
    pub(super) fn fast_block(&mut self, (number, round): (usize, u32), index: usize) {
        let page_loop = &self.layout.loops[number];
        let block = &self.region.blocks[index];
        if page_loop.head() == index {
            if round == 0 {
                self.take_all_rounds(number, self.flags.start(self.piece));
            }
            if let Some(body) = self.bodies[self.piece] {
                self.emitter.bind(body);
            }
            for stream in &page_loop.streams {
                if let Some(step) = stream.host_step.filter(|&step| step != 0) {
                    self.emitter.move_host_address(stream.slot, step);
                }
            }
        } else if !page_loop.is_even() {
            self.emitter.charge(block.insns.len() as u32);
        }

        let is_pinned = |position| page_loop.pin((index, position)).is_some();
        let segments = segments(block, page_loop.free_slots(), is_pinned, &self.emitter);
        let runtime = runtime_uses(block, &segments, is_pinned, &self.emitter);
        let live = self.live_flags(block, &runtime);
        for (position, insn) in block.insns.iter().enumerate() {
            self.note_instruction(insn.pc);
            if is_left_to_slow_copy(&insn.op) {
                self.enter_group(insn.condition);
                let retreat = self.retreat((index, position));
                self.emitter.jump(retreat);
                self.close_group();
                continue;
            }
            if self.branch_to_next_piece(block, insn) {
                return;
            }
            let pin = page_loop.pin((index, position));
            self.fast_route((index, position), &segments, pin);
            self.instruction(block, position, live[position], Emission::Ordinary);
            self.record_accesses(insn);
        }
        self.emitter.set_route(Route::default());
        self.close_group();

        if !block.is_closed() {
            let next = block.next_start();
            self.settle(next);
            if self.target(next) == Some(self.piece + 1) && !self.emitter.stubs_due() {
                return;
            }
            self.go_to(next);
        }
        let following = self.layout.pieces.get(self.piece + 1);
        let is_last = following.is_none_or(|next| !matches!(next.role, Role::Fast(..)));
        if is_last || self.emitter.stubs_due() {
            self.flush();
        }
    }

    /// Emits the last instruction of `block` if it is a branch to the next piece, which
    /// needs no jump. The code branches to the other place, if there is one. Tells
    /// whether that was possible.
    pub(super) fn branch_to_next_piece(&mut self, block: &Block, insn: &Insn) -> bool {
        let (target, register) = match insn.op {
            Op::Branch {
                target,
                thumb,
                link: None,
            } => (branch_target(target, thumb), None),
            Op::CompareBranch {
                rn,
                nonzero,
                target,
            } if insn.condition.is_none() => {
                (branch_target(target, block.thumb), Some((rn, nonzero)))
            }
            _ => return false,
        };
        if self.target(target) != Some(self.piece + 1) || self.emitter.stubs_due() {
            return false;
        }
        self.emitter.set_route(Route::default());
        self.close_group();
        if insn.condition.is_some() || register.is_some() {
            let other = block.next_start();
            let label = match self.internal(other) {
                Some(label) => Some(self.settle_aside(other, label)),
                None => self.exit_of_fast_copy(other),
            };
            let Some(label) = label else {
                return false;
            };
            match (insn.condition, register) {
                (_, Some((rn, nonzero))) => self.emitter.jump_if_register(rn, !nonzero, label),
                (Some(condition), None) => self.emitter.jump_if(condition.invert(), label),
                (None, None) => {}
            }
        }
        self.settle(target);
        true
    }

    /// Opens the windows for the instruction at `at` of a fast copy and tells the
    /// emitter what to do when it needs the runtime.
    fn fast_route(&mut self, at: Position, segments: &[Segment], pin: Option<Pin>) {
        let position = at.1;
        let segment = segments
            .iter()
            .find(|segment| (segment.first..=segment.last()).contains(&position));
        if let Some(segment) = segment {
            let windows = segment.windows.iter();
            for window in windows.filter(|window| window.opened == position) {
                self.close_group();
                let retreat = self.retreat(at);
                self.open_window(at.0, segment, window, retreat);
            }
        }
        let (window, pin) = match pin {
            Some(Pin::Difference(slot)) => (None, Some(slot)),
            Some(Pin::Address(window)) => (Some(window), None),
            None => {
                let window = segment.and_then(|segment| segment.window_at(position));
                (window, None)
            }
        };
        let insn = &self.region.blocks[at.0].insns[position];
        let is_located = pin.is_some() || window.is_some();
        let needs_runtime = !is_located && self.service_kind(&insn.op).is_some();
        let retreat = needs_runtime.then(|| self.retreat(at));
        let lookup = if is_located {
            Lookup::default()
        } else {
            self.lookup(at, insn)
        };
        self.emitter.set_route(Route {
            retreat,
            window,
            pin,
            lookup,
        });
    }

    /// Where the fast copy goes to have the slow one run the instruction at `at`.
    fn retreat(&mut self, at: Position) -> Label {
        let piece = self.piece;
        let mut known = self.fast.returns.iter();
        if let Some(known) = known.find(|known| (known.piece, known.at) == (piece, at)) {
            return known.from;
        }
        let from = self.emitter.new_label();
        self.fast.returns.push(Return {
            piece,
            at,
            from,
            to: None,
        });
        from
    }

    /// Places the label at which the slow copy goes on for the fast one, in front
    /// of the instruction at `at`.
    pub(super) fn return_from_fast_copy(&mut self, at: Position) {
        if !self.fast.returns.iter().any(|known| known.at == at) {
            return;
        }
        // No window is open for code that comes from elsewhere.
        let to = self.segment_retreat(at.1).unwrap_or_else(|| {
            self.close_other_group(&self.region.blocks[at.0].insns[at.1]);
            let label = self.emitter.new_label();
            self.emitter.bind(label);
            label
        });
        let returns = self.fast.returns.iter_mut();
        for known in returns.filter(|known| known.at == at) {
            known.to = Some(to);
        }
    }

    /// The label for a conditional branch out of the fast copy to `target`, if the
    /// current piece belongs to one.
    pub(super) fn exit_of_fast_copy(&mut self, target: u64) -> Option<Label> {
        self.fast_loop()?;
        let label = self.emitter.new_label();
        let exit = Exit::Target {
            target,
            ahead: self.taken_ahead(self.piece),
            flags: self.flags_behind(),
            exchanges: self.exchanges(),
        };
        self.fast.exits.push((label, exit));
        Some(label)
    }

    /// Goes on at `target` outside of the loop of the current fast copy. The flags are in
    /// memory.
    pub(super) fn leave_fast_copy(&mut self, target: u64) {
        self.leave_loop_for(target, self.taken_ahead(self.piece));
    }

    fn leave_loop_for(&mut self, target: u64, ahead: u32) {
        if let Some(exchanges) = self.exchanges_at(target) {
            self.emitter.exchange_registers(exchanges);
        }
        self.emitter.leave_loop(ahead);
        match block_at(self.region, target) {
            Some(block) => self.emitter.jump(self.labels[self.layout.entry(block)]),
            None => self.emitter.leave(target),
        }
    }

    /// Emits the code to which the fast copies so far branch at their ends. The
    /// preceding code must not fall through.
    pub(super) fn exits_of_fast_copies(&mut self) {
        for (label, exit) in std::mem::take(&mut self.fast.exits) {
            self.emitter.bind(label);
            match exit {
                Exit::Used { number, flags } => {
                    let found = &self.layout.loops[number];
                    self.emitter.set_exchanges(self.placement.of(found.head()));
                    self.emitter.set_flag_sources(flags);
                    self.emitter.store_flags(flags.missing());
                    for round in 1..found.rounds {
                        let next = self.layout.piece(found.head(), Role::Fast(number, round));
                        let next = self.labels[next];
                        self.emitter.enter_round(found.charge(), next);
                    }
                    self.emitter.leave_loop(found.charge());
                    let guard = self.layout.entry(found.head());
                    self.emitter.jump(self.labels[guard]);
                }
                Exit::Target {
                    target,
                    ahead,
                    flags,
                    exchanges,
                } => {
                    self.emitter.set_exchanges(exchanges);
                    self.emitter.set_flag_sources(flags);
                    self.emitter.store_flags(flags.missing());
                    self.leave_loop_for(target, ahead);
                }
                Exit::Refused { refusal, slow } => {
                    self.emitter.set_wait(refusal.wait());
                    self.emitter.jump(slow);
                }
            }
        }
    }

    /// Emits the ways from the fast copies to the instructions of the slow ones.
    /// They provide the copies of extension registers that the code there relies
    /// on, so it comes first.
    pub(super) fn returns_to_slow_copies(&mut self) {
        for Return {
            piece,
            at,
            from,
            to,
        } in std::mem::take(&mut self.fast.returns)
        {
            self.emitter.bind(from);
            self.emitter.set_exchanges(self.placement.of(at.0));
            let flags = self.flags.sources(piece, at.1);
            self.emitter.set_flag_sources(flags);
            self.emitter.store_flags(flags.missing());
            self.emitter.leave_loop(self.taken_ahead(piece));
            let to = to.expect("the slow copy has every instruction of the loop");
            self.emitter.jump(to);
        }
    }
}
