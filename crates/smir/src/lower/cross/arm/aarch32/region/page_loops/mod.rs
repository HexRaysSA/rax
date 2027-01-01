//! Loops that translate the pages they walk through once.
//!
//! Most accesses of an inner loop are at addresses that change by the same
//! number of bytes in each iteration, or not at all. Such accesses are a
//! [`Stream`]. The compiler emits a second copy of the loop, the fast one, in
//! which they have no check, and a guard in front of it. The guard translates the
//! page of each stream and computes for how many iterations all streams stay in
//! their pages and the budget lasts. The fast copy runs for this many iterations,
//! which it counts in the budget, and goes back to the guard then.
//!
//! If each iteration has the same number of instructions, the fast copy takes them out
//! of the budget at once. It has several short iterations one after another, the rounds,
//! and looks at the budget and jumps back only once for all of them.
//!
//! The original code of the loop is the slow copy. It runs where a stream goes
//! from one page to the next, where a translation is missing, and at the end of
//! the budget. Another access of the fast copy that needs the runtime goes on at
//! the same instruction of the slow copy. So the fast copy never calls the
//! runtime, and the translations of the guard stay valid in it.
//!
//! [`find`] looks for the loops. It follows the core registers through an
//! iteration as [sums](forms) of their values at its start.

mod forms;

use super::Region;
use super::op::{Insn, Op};
use super::pairs::Position;
use super::windows::WindowUse;
use crate::abi::aarch32::region::{A32_PAGE_SHIFT, A32_WINDOWS};
use forms::{Access, Factors, Form, Forms, lowest_bit};

/// Most instructions and blocks of a loop with two copies.
const MOST_INSTRUCTIONS: usize = 128;
const MOST_BLOCKS: usize = 16;
/// Bytes that a stream can cover in one iteration if it moves.
const MOST_MOVING_SPAN: i32 = 1024;
/// Bytes of a table: at most two pages, both of which the guard translates.
const MOST_TABLE_SPAN: i32 = 1 << A32_PAGE_SHIFT;
/// Largest change of an address in an iteration. A page has to last for a few of
/// them.
const MOST_STEP: i64 = 1024;
/// Largest table that has to be in one page. Few of them lie in two.
const MOST_UNSPLIT_SPAN: u32 = 64;
/// Iterations of the fast copy after the first one if no stream moves.
pub(super) const MOST_ITERATIONS: u32 = 1023;
/// Instructions up to which the fast copy has several iterations one after another, and
/// the most iterations.
const MOST_REPEATED: u32 = 48;
const MOST_ROUNDS: u32 = 4;

/// Why the guard does not let the fast copy run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    /// A translation is missing, a page ends, or the budget does.
    Now,
    /// The last page of a table has no translation. The loop may hardly ever use
    /// it.
    Unused,
    /// This will hardly change: an address is not aligned, or a table lies in
    /// pages that do not follow each other in host memory.
    Always,
}

impl Refusal {
    /// The iterations of the slow copy until the guard looks again, less one.
    pub fn wait(self) -> u32 {
        match self {
            Refusal::Now => 0,
            Refusal::Unused => 31,
            Refusal::Always => 1023,
        }
    }
}

/// How an address changes in an iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    None,
    /// By at most `1 << log2` bytes.
    Up {
        log2: u8,
    },
    Down {
        log2: u8,
    },
}

impl Step {
    /// The bytes that a stream with this step can cover.
    fn most_span(self) -> i32 {
        match self {
            Step::None => MOST_TABLE_SPAN,
            Step::Up { .. } | Step::Down { .. } => MOST_MOVING_SPAN,
        }
    }
}

/// What the two kinds of [`Pin`] cost on a host, in instructions.
#[derive(Clone, Copy, Debug)]
pub(super) struct AddressCosts {
    /// For an access whose guest address is in a register, to add the difference.
    pub last_sum: u32,
    /// To move a host address in each iteration.
    pub step: u32,
}

/// How an access of the fast copy finds its host address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pin {
    /// The slot holds what turns a guest address into a host address.
    Difference(usize),
    /// The slot holds the host address of the stream.
    Address(WindowUse),
}

/// Accesses at constant distances from an address that changes regularly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Stream {
    /// The host location for the translation, one of the
    /// [windows](super::windows).
    pub slot: usize,
    /// How much the host address in `slot` changes in an iteration. `None` if
    /// `slot` holds the difference between the host and the guest addresses.
    pub host_step: Option<i32>,
    /// The lowest address of the next iteration is the sum of these multiples of
    /// R0-R14 and `low`.
    factors: Factors,
    pub low: u32,
    /// Bytes from there to the end of the highest access.
    pub span: u32,
    pub step: Step,
    /// Some access is a store.
    pub is_store: bool,
    /// Address bits of the start that must be zero.
    pub align_mask: u8,
}

impl Stream {
    /// The registers in the address with their factors.
    pub fn terms(&self) -> impl Iterator<Item = (u8, u32)> {
        (0..15).zip(self.factors).filter(|&(_, factor)| factor != 0)
    }

    /// Whether the guard also translates the last byte, because the stream can lie
    /// in two pages.
    pub fn can_be_split(&self) -> bool {
        self.step == Step::None && self.span > MOST_UNSPLIT_SPAN
    }

    /// Whether the guard can refuse a stream for this reason.
    fn can_be_refused(&self, refusal: Refusal) -> bool {
        match refusal {
            Refusal::Now => true,
            Refusal::Unused => self.can_be_split(),
            Refusal::Always => self.align_mask != 0 || self.step == Step::None && self.span > 1,
        }
    }
}

/// A loop with two copies.
#[derive(Clone, Debug)]
pub(super) struct PageLoop {
    /// The blocks in the order of the fast copy. The first one is the target of all
    /// backward jumps.
    pub blocks: Vec<usize>,
    pub streams: Vec<Stream>,
    /// The accesses of the streams.
    pins: Vec<(Position, Pin)>,
    /// Instructions of the first block.
    pub head_length: u32,
    /// Instructions of the shortest iteration, and those of the longest way through
    /// the loop.
    pub shortest: u32,
    pub longest: u32,
    /// The iterations that the fast copy has one after another. The first of these rounds
    /// takes the instructions of all out of the budget.
    pub rounds: u32,
    /// For each of `blocks`, the instructions of an iteration behind it. `None` if the
    /// iterations have different lengths. Each block then takes its own instructions.
    behind: Option<Vec<u32>>,
}

impl PageLoop {
    pub fn head(&self) -> usize {
        self.blocks[0]
    }

    /// Whether the start of an iteration takes all of its instructions out of the budget.
    pub fn is_even(&self) -> bool {
        self.behind.is_some()
    }

    /// The instructions that the start of an iteration takes out of the budget.
    pub fn charge(&self) -> u32 {
        if self.is_even() {
            self.longest
        } else {
            self.head_length
        }
    }

    /// The instructions behind `block` that are taken out of the budget when it runs in
    /// a round of the fast copy.
    pub fn taken_behind(&self, block: usize, round: u32) -> u32 {
        let index = self.blocks.iter().position(|&member| member == block);
        let (Some(behind), Some(index)) = (&self.behind, index) else {
            return 0;
        };
        behind[index] + (self.rounds - 1 - round) * self.longest
    }

    /// How the access at `position` uses the translation of its stream, if it
    /// belongs to one.
    pub fn pin(&self, position: Position) -> Option<Pin> {
        let pin = self.pins.iter().find(|(member, _)| *member == position);
        pin.map(|&(_, pin)| pin)
    }

    /// The reasons for which the guard can refuse the fast copy.
    pub fn refusals(&self) -> impl Iterator<Item = Refusal> {
        [Refusal::Now, Refusal::Unused, Refusal::Always]
            .into_iter()
            .filter(|&refusal| {
                let mut streams = self.streams.iter();
                streams.any(|stream| stream.can_be_refused(refusal))
            })
    }

    /// The slots that remain for the windows of the fast copy: those below this
    /// number.
    pub fn free_slots(&self) -> usize {
        A32_WINDOWS - self.streams.len()
    }
}

/// The innermost loops of a region that gain from a second copy. `successors` are
/// the blocks that can follow each block. `is_plain` tells whether an operation
/// needs no runtime as long as its operands and translations allow that.
pub(super) fn find(
    region: &Region,
    successors: &[Vec<usize>],
    is_plain: impl Fn(&Op) -> bool,
    costs: AddressCosts,
) -> Vec<PageLoop> {
    let mut loops: Vec<PageLoop> = Vec::new();
    for head in 0..region.blocks.len() {
        let Some(body) = Body::find(head, successors) else {
            continue;
        };
        let is_taken = |block: &usize| loops.iter().any(|found| found.blocks.contains(block));
        let fits = body.blocks.iter().all(|&block| {
            let insns = &region.blocks[block].insns;
            !insns.is_empty() && insns.iter().all(|insn| is_plain(&insn.op))
        });
        let length: usize = body
            .blocks
            .iter()
            .map(|&block| region.blocks[block].insns.len())
            .sum();
        if fits
            && length <= MOST_INSTRUCTIONS
            && !body.blocks.iter().any(is_taken)
            && !body.has_call(region)
        {
            loops.extend(body.into_loop(region, costs));
        }
    }
    loops
}

/// The blocks of an innermost loop.
struct Body {
    /// In an order in which each block follows those that lead to it.
    blocks: Vec<usize>,
    /// Those that jump back to the first one.
    ends: Vec<usize>,
    /// The blocks in front of each of `blocks`, without those of the iteration
    /// before.
    previous: Vec<Vec<usize>>,
}

impl Body {
    /// The loop that starts at `head`, if there is one and no other loop is in it.
    fn find(head: usize, successors: &[Vec<usize>]) -> Option<Self> {
        let next = |block: usize| {
            let following = successors[block].iter().copied();
            following.filter(move |&following| following != head)
        };
        let reached = closure(head, next);
        // A block that runs forward into the head belongs to a loop around it.
        let ends: Vec<usize> = reached
            .iter()
            .copied()
            .filter(|&block| block >= head && successors[block].contains(&head))
            .collect();
        let leads_to = |target: usize| {
            let sources = reached.iter().copied();
            sources.filter(move |&source| target != head && successors[source].contains(&target))
        };
        let mut members: Vec<usize> = Vec::new();
        for &end in &ends {
            for block in closure(end, leads_to) {
                if !members.contains(&block) {
                    members.push(block);
                }
            }
        }
        if members.is_empty() || members.len() > MOST_BLOCKS {
            return None;
        }

        // The rest of a region is in the order of the addresses.
        members.sort_unstable_by_key(|&block| (block < head, block));
        let mut blocks: Vec<usize> = Vec::new();
        while blocks.len() < members.len() {
            let is_next = |&&block: &&usize| {
                !blocks.contains(&block)
                    && leads_to(block)
                        .all(|source| blocks.contains(&source) || !members.contains(&source))
            };
            // Without such a block there is another loop.
            blocks.push(*members.iter().find(is_next)?);
        }
        let previous = blocks
            .iter()
            .map(|&block| {
                leads_to(block)
                    .filter(|source| members.contains(source))
                    .collect()
            })
            .collect();
        Some(Body {
            blocks,
            ends,
            previous,
        })
    }

    /// Whether a call leads from one block of the loop to another one.
    fn has_call(&self, region: &Region) -> bool {
        self.blocks.iter().any(|&block| {
            let block = &region.blocks[block];
            let last = block.insns.last();
            let is_call =
                last.is_some_and(|insn| matches!(insn.op, Op::Branch { link: Some(_), .. }));
            is_call && block.is_closed()
        })
    }

    /// Whether each iteration that goes back to the start runs `block`.
    fn is_certain(&self, block: usize) -> bool {
        // The blocks that an iteration can reach around it.
        let mut around = Vec::new();
        for (&member, previous) in self.blocks.iter().zip(&self.previous) {
            let is_start = member == self.blocks[0];
            if member != block && (is_start || previous.iter().any(|from| around.contains(from))) {
                around.push(member);
            }
        }
        !self.ends.iter().any(|end| around.contains(end))
    }

    /// The least and the most instructions up to the end of each block.
    fn lengths(&self, region: &Region) -> Vec<(u32, u32)> {
        let mut lengths: Vec<(u32, u32)> = Vec::new();
        for (&block, previous) in self.blocks.iter().zip(&self.previous) {
            let before = previous
                .iter()
                .filter_map(|from| self.blocks.iter().position(|member| member == from))
                .map(|from| lengths[from])
                .reduce(|(least, most), (other_least, other_most)| {
                    (least.min(other_least), most.max(other_most))
                });
            let (least, most) = before.unwrap_or_default();
            let length = region.blocks[block].insns.len() as u32;
            lengths.push((least + length, most + length));
        }
        lengths
    }

    fn into_loop(self, region: &Region, costs: AddressCosts) -> Option<PageLoop> {
        let Iteration { accesses, gains } = Iteration::follow(&self, region);
        let mut groups: Vec<Group> = Vec::new();
        for access in accesses.iter().filter(|access| access.is_certain) {
            let Some(change) = Change::of(&access.access.address, &gains) else {
                continue;
            };
            if groups.iter_mut().any(|group| group.accept(access)) {
                continue;
            }
            groups.extend(Group::new(access, change));
        }
        for access in accesses.iter().filter(|access| !access.is_certain) {
            // A page to which the loop seldom stores may not be writable yet.
            groups
                .iter_mut()
                .filter(|group| group.is_store || !access.access.is_store)
                .any(|group| group.accept(access));
        }
        groups.sort_by_key(|group| std::cmp::Reverse(group.members.len()));
        groups.truncate(A32_WINDOWS);
        if groups.is_empty() {
            return None;
        }

        let lengths = self.lengths(region);
        let of_block = |block: &usize| {
            let index = self.blocks.iter().position(|member| member == block)?;
            Some(lengths[index])
        };
        let ends = || self.ends.iter().filter_map(of_block);
        let shortest = ends().map(|(least, _)| least).min()?;
        let longest = lengths.iter().map(|&(_, most)| most).max()?;
        let is_even = shortest == longest && lengths.iter().all(|(least, most)| least == most);
        let rounds = if is_even {
            (MOST_REPEATED / longest).clamp(1, MOST_ROUNDS)
        } else {
            1
        };
        let mut pins = Vec::new();
        let mut streams = Vec::new();
        for (index, group) in groups.into_iter().enumerate() {
            let slot = A32_WINDOWS - 1 - index;
            let stream = group.stream(slot, costs);
            pins.extend(group.pins(&stream));
            streams.push(stream);
        }
        let head = self.blocks[0];
        let mut blocks = self.blocks.clone();
        blocks.sort_unstable_by_key(|&block| (block < head, block));
        let behind = is_even.then(|| {
            let lengths = blocks.iter().filter_map(of_block);
            lengths.map(|(length, _)| longest - length).collect()
        });
        Some(PageLoop {
            head_length: region.blocks[head].insns.len() as u32,
            blocks,
            streams,
            pins,
            shortest,
            longest,
            rounds,
            behind,
        })
    }
}

/// What `next` reaches from `start`, which is a part of it.
fn closure<I: Iterator<Item = usize>>(start: usize, next: impl Fn(usize) -> I) -> Vec<usize> {
    let mut reached = vec![start];
    let mut index = 0;
    while index < reached.len() {
        for block in next(reached[index]) {
            if !reached.contains(&block) {
                reached.push(block);
            }
        }
        index += 1;
    }
    reached
}

/// An access of an iteration.
struct LoopAccess {
    position: Position,
    access: Access,
    /// Whether every iteration makes it that goes back to the start.
    is_certain: bool,
}

/// What an iteration does with the core registers and the memory.
struct Iteration {
    accesses: Vec<LoopAccess>,
    /// What each register gains.
    gains: [Option<Form>; 15],
}

impl Iteration {
    fn follow(body: &Body, region: &Region) -> Self {
        let mut accesses = Vec::new();
        let mut after: Vec<(usize, Forms)> = Vec::new();
        for (&block, previous) in body.blocks.iter().zip(&body.previous) {
            let mut forms = after
                .iter()
                .filter(|(from, _)| previous.contains(from))
                .map(|&(_, forms)| forms)
                .reduce(|forms, other| forms.joined(&other))
                .unwrap_or_else(Forms::at_start);
            let is_certain = body.is_certain(block);
            for (position, insn) in region.blocks[block].insns.iter().enumerate() {
                let Insn { op, condition, .. } = insn;
                // The slow copy runs a transfer that ends the loop.
                if let Some(access) = forms.access(op).filter(|_| !op.is_control()) {
                    accesses.push(LoopAccess {
                        position: (block, position),
                        access,
                        is_certain: is_certain && condition.is_none(),
                    });
                }
                forms.advance(insn);
            }
            after.push((block, forms));
        }
        let last = after
            .iter()
            .filter(|(block, _)| body.ends.contains(block))
            .map(|&(_, forms)| forms)
            .reduce(|forms, other| forms.joined(&other));
        Iteration {
            accesses,
            gains: std::array::from_fn(|register| last.as_ref()?.gain(register)),
        }
    }
}

/// The change of an address in an iteration.
#[derive(Clone, Copy)]
struct Change {
    step: Step,
    /// The number of bytes, if it is the same in each iteration.
    exact: Option<i32>,
    /// The change is a multiple of this power of two.
    unit: u32,
}

impl Change {
    fn of(address: &Form, gains: &[Option<Form>; 15]) -> Option<Self> {
        let (mut least, mut most) = (0i64, 0i64);
        let mut unit = lowest_bit(0);
        for (&factor, gain) in address.factors.iter().zip(gains) {
            if factor == 0 {
                continue;
            }
            let gain = gain.as_ref()?;
            let factor = i64::from(factor as i32);
            let low = i64::from(gain.low as i32);
            let ends = [low, low + i64::from(gain.spread)].map(|gain| factor.checked_mul(gain));
            let [Some(first), Some(last)] = ends else {
                return None;
            };
            least = least.checked_add(first.min(last))?;
            most = most.checked_add(first.max(last))?;
            let grain = if gain.spread == 0 {
                unit
            } else {
                gain.grain.saturating_mul(lowest_bit(factor as u32))
            };
            unit = unit.min(lowest_bit(first as u32)).min(grain);
        }
        if least < -MOST_STEP || most > MOST_STEP {
            return None;
        }
        let log2 = |change: i64| change.unsigned_abs().next_power_of_two().ilog2() as u8;
        let step = match (least, most) {
            (0, 0) => Step::None,
            (0.., _) => Step::Up { log2: log2(most) },
            (_, ..=0) => Step::Down { log2: log2(least) },
            _ => return None,
        };
        Some(Change {
            step,
            exact: (least == most).then_some(least as i32),
            unit,
        })
    }
}

/// Accesses that become a stream.
struct Group {
    factors: Factors,
    change: Change,
    /// The first byte of the first access.
    start: u32,
    /// The bytes covered so far, relative to `start`.
    low: i32,
    high: i32,
    is_store: bool,
    /// The strictest alignment of an access, and the distance of an access that has
    /// one.
    align_mask: u8,
    anchor: i32,
    members: Vec<Member>,
}

/// An access of a [`Group`].
struct Member {
    position: Position,
    /// Bytes from the first access of the group.
    distance: i32,
    /// [`Access::sums`] if the access can use a host address at a constant
    /// distance.
    sums: Option<u32>,
}

impl Member {
    fn new(member: &LoopAccess, distance: i32) -> Self {
        let access = &member.access;
        Member {
            position: member.position,
            distance,
            sums: access.sums.filter(|_| access.address.spread == 0),
        }
    }
}

impl Group {
    /// A group with one access, unless its alignment can change or it covers too
    /// much.
    fn new(first: &LoopAccess, change: Change) -> Option<Self> {
        let access = &first.access;
        let mask = u32::from(access.align_mask);
        if !keeps_alignment(access) || mask != 0 && change.unit <= mask {
            return None;
        }
        let high = (access.address.spread + access.size) as i32;
        if high > change.step.most_span() {
            return None;
        }
        Some(Group {
            factors: access.address.factors,
            change,
            start: access.address.low,
            low: 0,
            high,
            is_store: access.is_store,
            align_mask: access.align_mask,
            anchor: 0,
            members: vec![Member::new(first, 0)],
        })
    }

    /// Adds an access if it is close enough and can have the same alignment.
    fn accept(&mut self, added: &LoopAccess) -> bool {
        let access = &added.access;
        if access.address.factors != self.factors || !keeps_alignment(access) {
            return false;
        }
        let distance = access.address.low.wrapping_sub(self.start) as i32;
        let most_span = self.change.step.most_span();
        if distance.unsigned_abs() > most_span as u32 {
            return false;
        }
        let low = self.low.min(distance);
        let end = distance + (access.address.spread + access.size) as i32;
        let high = self.high.max(end);
        if high - low > most_span {
            return false;
        }
        if access.align_mask != 0 {
            let both = i32::from(self.align_mask & access.align_mask);
            if (distance - self.anchor) & both != 0
                || self.change.unit <= u32::from(access.align_mask)
            {
                return false;
            }
            if access.align_mask > self.align_mask {
                self.align_mask = access.align_mask;
                self.anchor = distance;
            }
        }
        (self.low, self.high) = (low, high);
        self.is_store |= access.is_store;
        self.members.push(Member::new(added, distance));
        true
    }

    fn stream(&self, slot: usize, costs: AddressCosts) -> Stream {
        // The start is aligned if the accesses are.
        let low = self.low - ((self.low - self.anchor) & i32::from(self.align_mask));
        let sums = self.members.iter().map(|member| member.sums);
        let sums: Option<u32> = sums.map(|sums| Some(sums? + costs.last_sum)).sum();
        let host_step = self.change.exact.filter(|&step| {
            let cost = if step == 0 { 0 } else { costs.step };
            sums.is_some_and(|sums| sums > cost)
        });
        Stream {
            slot,
            host_step,
            factors: self.factors,
            low: self.start.wrapping_add(low as u32),
            span: (self.high - low) as u32,
            step: self.change.step,
            is_store: self.is_store,
            align_mask: self.align_mask,
        }
    }

    /// How the accesses use the translation of the `stream` that they became.
    fn pins(&self, stream: &Stream) -> impl Iterator<Item = (Position, Pin)> {
        let distance_to_stream = self.start.wrapping_sub(stream.low);
        let Stream {
            slot, host_step, ..
        } = *stream;
        self.members.iter().map(move |member| {
            let offset = distance_to_stream.wrapping_add(member.distance as u32);
            let pin = match host_step {
                Some(_) => Pin::Address(WindowUse { slot, offset }),
                None => Pin::Difference(slot),
            };
            (member.position, pin)
        })
    }
}

/// Whether an access is aligned for each value of its address if it is for one.
fn keeps_alignment(access: &Access) -> bool {
    access.address.spread == 0 || access.address.grain > u32::from(access.align_mask)
}

#[cfg(test)]
mod tests;
