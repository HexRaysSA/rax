//! Which condition flags the code of a region stores and which ones it computes later.
//!
//! An instruction can leave out the store of a flag if there is another
//! [origin](super::flag_sources::Origin) for it. That is worth it if, on the way that runs
//! most often, another instruction replaces the flag before the code needs it in memory
//! or changes a register of the origin.
//!
//! The plan has the sources of the flags at each point of the code. Where ways join, only
//! the origins that all of them have remain. The code stores the other flags on its way
//! there.
//!
//! Where the code looks at the budget, it can leave the region, and then it needs all
//! flags. Most blocks replace them without reading any. Such a block can rely on the
//! origins that the code in front of it has, and the code that comes from elsewhere looks
//! at the budget itself.
//!
//! The code that starts a loop has other flags than the last iteration. If the first block
//! of the loop needs them, it has a copy for the [first
//! iteration](super::layout::Role::First), and the loop can rely on the origins that its
//! other ways have.

use super::emit::RuntimeUse;
use super::flag_sources::{FlagSources, Origin, single_flags};
use super::op::{Insn, Op, Operand2, flags};

/// How the code comes to the start of a piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Start {
    /// Code without a plan leads there too, so all flags have to be in memory.
    Entered {
        /// Whether the code can leave the region there.
        is_checked: bool,
    },
    /// The piece looks at the budget, and other code does so elsewhere. That code leaves
    /// all flags in memory, and goes on behind the check of the piece.
    Checked,
    /// The piece looks at the budget, and only those with a way to it lead there.
    Repeated,
    /// Only the pieces with a way to this one lead there.
    Inner,
}

impl Start {
    fn is_checked(self) -> bool {
        match self {
            Start::Entered { is_checked } => is_checked,
            Start::Checked | Start::Repeated => true,
            Start::Inner => false,
        }
    }
}

/// What the plan has to know about a [piece](super::layout::Piece) of code.
pub(super) struct PieceFacts<'a> {
    pub insns: &'a [Insn],
    /// When the runtime or code outside of the region sees the state in front of each
    /// instruction.
    pub runtime: Vec<RuntimeUse>,
    /// The pieces that can follow. `None` stands for code outside of the region.
    pub ways: Vec<Option<usize>>,
    pub start: Start,
    /// Whether instructions can leave out stores.
    pub can_delay: bool,
}

#[derive(Clone, Debug)]
struct PiecePlan {
    /// The flags with a reader behind the start and behind the end.
    live: u8,
    live_behind: u8,
    /// Where the flags are at the start.
    start: FlagSources,
    /// Where they are in front of each instruction and behind the last one. Empty if they
    /// are in memory everywhere.
    sources: Vec<FlagSources>,
    /// Whether code from elsewhere has to look at the budget itself.
    has_own_check: bool,
}

/// The flags of each piece of a region.
#[derive(Debug, Default)]
pub(super) struct FlagPlan(Vec<PiecePlan>);

impl FlagPlan {
    /// The plan of a host that keeps the flags itself.
    pub fn without_delays(pieces: usize) -> Self {
        let plan = PiecePlan {
            live: flags::ALL,
            live_behind: flags::ALL,
            start: FlagSources::default(),
            sources: Vec::new(),
            has_own_check: false,
        };
        FlagPlan(vec![plan; pieces])
    }

    pub fn new(pieces: &[PieceFacts]) -> Self {
        let (live, live_behind) = liveness(pieces);
        let (after, read) = pieces
            .iter()
            .zip(&live_behind)
            .map(|(piece, &behind)| live_flags(piece.insns, &piece.runtime, behind))
            .unzip();
        let stored = |piece: &PieceFacts| {
            matches!(piece.start, Start::Entered { .. }).then(FlagSources::default)
        };
        let mut planner = Planner {
            pieces,
            starts: pieces.iter().map(stored).collect(),
            live,
            read,
            after,
        };
        let sources = loop {
            let sources = planner.sources();
            if !planner.join(&sources) {
                break sources;
            }
        };
        let plans = sources.into_iter().enumerate().map(|(index, sources)| {
            let has_delays = sources.iter().any(|sources| !sources.is_empty());
            let start = planner.starts[index].unwrap_or_default();
            PiecePlan {
                live: planner.live[index],
                live_behind: live_behind[index],
                start,
                sources: if has_delays { sources } else { Vec::new() },
                has_own_check: pieces[index].start == Start::Checked && !start.is_empty(),
            }
        });
        FlagPlan(plans.collect())
    }

    /// The flags that code behind the end of the piece reads before it writes them.
    pub fn live_behind(&self, piece: usize) -> u8 {
        self.0[piece].live_behind
    }

    /// Where the flags are at the start of a piece, where it can look at the budget.
    pub fn start(&self, piece: usize) -> FlagSources {
        self.0[piece].start
    }

    /// Where the flags are in front of the instruction at `position`, or behind the last
    /// one.
    pub fn sources(&self, piece: usize, position: usize) -> FlagSources {
        let sources = self.0[piece].sources.get(position);
        sources.copied().unwrap_or_default()
    }

    /// Whether the code at the start of a piece expects a flag elsewhere than in memory.
    pub fn relies_on_origins(&self, piece: usize) -> bool {
        !self.start(piece).is_empty()
    }

    /// Whether the instructions of a piece do so.
    pub fn needs_origins(&self, piece: usize) -> bool {
        !self.sources(piece, 0).is_empty()
    }

    /// Whether code that comes to a piece from elsewhere has to look at the budget itself
    /// and go on behind the check of the piece.
    pub fn has_own_check(&self, piece: usize) -> bool {
        self.0[piece].has_own_check
    }

    /// The flags that the code has to store on its way from the end of a piece to another
    /// one, or out of the region.
    pub fn stored_on_way(&self, from: usize, to: Option<usize>) -> u8 {
        let sources = self.0[from].sources.last().copied().unwrap_or_default();
        match to {
            Some(to) => sources.missing_in(&self.start(to)) & self.0[to].live,
            None => sources.missing(),
        }
    }
}

/// The flags that each instruction has to leave behind, and those with a reader behind the
/// start, if the flags `live` have a reader behind the last instruction.
pub(super) fn live_flags(insns: &[Insn], runtime: &[RuntimeUse], mut live: u8) -> (Vec<u8>, u8) {
    let mut result = vec![0; insns.len()];
    for (position, insn) in insns.iter().enumerate().rev() {
        result[position] = live;
        if runtime[position] != RuntimeUse::Never {
            live = flags::ALL;
            continue;
        }
        if insn.condition.is_none() {
            live &= !insn.op.flags_written();
        }
        live |= insn.op.flags_read();
        if let Some(condition) = insn.condition {
            live |= flags::read_by(condition);
        }
    }
    (result, live)
}

/// The flags with a reader behind the start and behind the end of each piece.
fn liveness(pieces: &[PieceFacts]) -> (Vec<u8>, Vec<u8>) {
    let mut live = vec![0; pieces.len()];
    let mut behind = vec![0; pieces.len()];
    loop {
        let mut has_changed = false;
        for (index, piece) in pieces.iter().enumerate().rev() {
            let of_way = |way: &Option<usize>| way.map_or(flags::ALL, |next| live[next]);
            behind[index] = piece.ways.iter().map(of_way).fold(0, |a, b| a | b);
            let start = if piece.start.is_checked() {
                flags::ALL
            } else {
                live_flags(piece.insns, &piece.runtime, behind[index]).1
            };
            has_changed |= start != live[index];
            live[index] = start;
        }
        if !has_changed {
            return (live, behind);
        }
    }
}

/// What becomes of the store of a flag that an instruction leaves out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fate {
    /// Nothing reads the flag any more.
    Unused,
    /// Something in the piece needs the flag in memory or changes its origin.
    Needed,
    /// Neither.
    Open,
}

struct Planner<'a> {
    pieces: &'a [PieceFacts<'a>],
    /// Where the flags are at the start of each piece, as far as that is known.
    starts: Vec<Option<FlagSources>>,
    /// The flags with a reader behind the start of each piece, those that its instructions
    /// or the code behind them read, and those with a reader behind each instruction.
    live: Vec<u8>,
    read: Vec<u8>,
    after: Vec<Vec<u8>>,
}

impl Planner<'_> {
    /// Follows a flag through a piece from the instruction at `position`. The flags have the
    /// `origins`.
    fn fate(&self, piece: usize, position: usize, flag: u8, origins: &FlagSources) -> Fate {
        let Some(origin) = origins.get(flag) else {
            return Fate::Needed;
        };
        let PieceFacts { insns, runtime, .. } = &self.pieces[piece];
        for (position, insn) in insns.iter().enumerate().skip(position) {
            let op = &insn.op;
            let is_written = op.flags_written() & flag != 0;
            let tested = insn.condition.map_or(0, flags::read_by);
            if runtime[position] == RuntimeUse::Always
                || is_read_in_memory(op, flag, &origin)
                || tested & flag != 0 && origins.comparison(tested).is_none()
                || is_written && insn.condition.is_some()
            {
                return Fate::Needed;
            }
            if is_written || self.after[piece][position] & flag == 0 {
                return Fate::Unused;
            }
            if op.registers_written() & origin.registers() != 0 {
                return Fate::Needed;
            }
        }
        Fate::Open
    }

    /// Whether code can go on at the start of a piece without the flag in memory.
    fn accepts(&self, piece: usize, flag: u8, origins: &FlagSources) -> bool {
        if self.live[piece] & flag == 0 {
            return true;
        }
        match &self.starts[piece] {
            Some(sources) => sources.get(flag) == origins.get(flag),
            None => self.can_start_without(piece, flag, origins),
        }
    }

    /// Whether the code of a piece works with the `origins` of a flag at its start.
    fn can_start_without(&self, piece: usize, flag: u8, origins: &FlagSources) -> bool {
        self.read[piece] & flag == 0
            || self.pieces[piece].start != Start::Checked
                && self.fate(piece, 0, flag, origins) != Fate::Needed
    }

    /// Whether the instruction in front of `position` should leave out the store of a flag.
    fn is_worth_a_delay(
        &self,
        (piece, position): (usize, usize),
        flag: u8,
        origins: &FlagSources,
    ) -> bool {
        match self.fate(piece, position, flag, origins) {
            Fate::Unused => return true,
            Fate::Needed => return false,
            Fate::Open => {}
        }
        let ways = &self.pieces[piece].ways;
        let accepts = |way: &Option<usize>| way.is_some_and(|to| self.accepts(to, flag, origins));
        // The way back to the start of a loop runs more often than the way out.
        let is_likely = |way: &Option<usize>| way.is_some_and(|to| to <= piece);
        let is_refused_by_loop = ways.iter().any(|way| is_likely(way) && !accepts(way));
        ways.iter().any(accepts) && !is_refused_by_loop
    }

    /// The origins of the flags that the instruction at `position` does not store.
    fn delays(&self, piece: usize, position: usize) -> FlagSources {
        let insn = &self.pieces[piece].insns[position];
        let mut origins = FlagSources::default();
        if !self.pieces[piece].can_delay || insn.condition.is_some() {
            return origins;
        }
        for flag in single_flags(self.after[piece][position] & insn.op.flags_written()) {
            origins.set(flag, Origin::of(&insn.op, flag));
        }
        let delayed = single_flags(origins.missing())
            .filter(|&flag| self.is_worth_a_delay((piece, position + 1), flag, &origins))
            .fold(0, |set, flag| set | flag);
        origins.only(delayed)
    }

    /// Where the flags are at each point of the code.
    fn sources(&self) -> Vec<Vec<FlagSources>> {
        let mut result: Vec<Vec<FlagSources>> = Vec::with_capacity(self.pieces.len());
        for (index, piece) in self.pieces.iter().enumerate() {
            let start = self.starts[index].unwrap_or_else(|| self.joined(index, &result));
            let mut sources = Vec::with_capacity(piece.insns.len() + 1);
            let mut current = start.only(self.read[index]);
            sources.push(current);
            for (position, insn) in piece.insns.iter().enumerate() {
                let is_kept = self.after[index][position] & !insn.op.flags_written();
                let delays = self.delays(index, position);
                current = current.only(is_kept);
                for flag in single_flags(delays.missing()) {
                    current.set(flag, delays.get(flag));
                }
                sources.push(current);
            }
            result.push(sources);
        }
        result
    }

    /// The origins that all ways to a piece have and that its code can use, where `sources`
    /// are those of the first pieces.
    fn joined(&self, piece: usize, sources: &[Vec<FlagSources>]) -> FlagSources {
        let common = self
            .pieces
            .iter()
            .zip(sources)
            .filter(|(from, _)| from.ways.contains(&Some(piece)))
            .filter_map(|(_, sources)| sources.last().copied())
            .reduce(|a, b| a.common(&b))
            .unwrap_or_default();
        let used = single_flags(common.missing() & self.live[piece])
            .filter(|&flag| self.can_start_without(piece, flag, &common))
            .fold(0, |set, flag| set | flag);
        common.only(used)
    }

    /// Reduces what the starts of the pieces rely on to what the code before them has, and
    /// tells whether that has changed something.
    fn join(&mut self, sources: &[Vec<FlagSources>]) -> bool {
        let mut has_changed = false;
        for index in 0..self.pieces.len() {
            if matches!(self.pieces[index].start, Start::Entered { .. }) {
                continue;
            }
            let joined = self.joined(index, sources);
            let start = Some(match &self.starts[index] {
                Some(known) => known.common(&joined),
                None => joined,
            });
            has_changed |= start != self.starts[index];
            self.starts[index] = start;
        }
        has_changed
    }
}

/// Whether the code of an operation reads a flag in memory. The carry for a sum or a
/// difference can come from its origin.
fn is_read_in_memory(op: &Op, flag: u8, origin: &Origin) -> bool {
    if op.flags_read() & flag == 0 {
        return false;
    }
    match op {
        Op::Alu { kind, operand2, .. }
            if kind.reads_carry() && !matches!(operand2, Operand2::Rrx { .. }) =>
        {
            matches!(origin, Origin::Subtracted { .. })
        }
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::cross::arm::aarch32::region::Block;
    use crate::lower::cross::arm::aarch32::region::tests::{a32_block, config};
    use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

    const N: u8 = flags::N;
    const Z: u8 = flags::Z;
    const C: u8 = flags::C;
    const V: u8 = flags::V;
    const ALL: u8 = flags::ALL;

    fn block(words: &[u32]) -> Block {
        let config = config(Aarch32CoreProfile::cortex_a32_v8a32());
        a32_block(&config, 0x8000, words)
    }

    const ENTERED: Start = Start::Entered { is_checked: true };

    /// A piece whose loads and stores can call the runtime.
    fn piece<'a>(block: &'a Block, start: Start, ways: &[Option<usize>]) -> PieceFacts<'a> {
        let runtime = |insn: &Insn| match insn.op {
            Op::Load { .. } | Op::Store { .. } => RuntimeUse::Sometimes,
            Op::BranchRegister { .. } => RuntimeUse::Always,
            _ => RuntimeUse::Never,
        };
        PieceFacts {
            insns: &block.insns,
            runtime: block.insns.iter().map(runtime).collect(),
            ways: ways.to_vec(),
            start,
            can_delay: true,
        }
    }

    fn plan(pieces: &[PieceFacts]) -> FlagPlan {
        FlagPlan::new(pieces)
    }

    /// The flags that are missing in memory at each point of a piece.
    fn missing(plan: &FlagPlan, pieces: &[PieceFacts], piece: usize) -> Vec<u8> {
        (0..=pieces[piece].insns.len())
            .map(|position| plan.sources(piece, position).missing())
            .collect()
    }

    /// The same for the only piece of a region.
    fn missing_in_block(words: &[u32]) -> Vec<u8> {
        let block = block(words);
        let pieces = [piece(&block, ENTERED, &[None])];
        missing(&plan(&pieces), &pieces, 0)
    }

    #[test]
    fn flags_without_a_reader_are_dead_in_the_next_piece() {
        // cmp r0, #1; beq
        let first = block(&[0xe350_0001, 0x0a00_0000]);
        // subs r1, r1, #1
        let second = block(&[0xe251_1001]);
        // ldr r2, [r3]; subs r1, r1, #1
        let third = block(&[0xe593_2000, 0xe251_1001]);
        let pieces = [
            piece(&first, ENTERED, &[Some(1), Some(2)]),
            piece(&second, Start::Inner, &[None]),
            piece(&third, Start::Inner, &[None]),
        ];
        let (live, behind) = liveness(&pieces);
        assert_eq!(live, [ALL, 0, ALL]);
        assert_eq!(behind, [ALL; 3]);
        let (_, behind) = liveness(&[
            piece(&first, ENTERED, &[Some(1)]),
            piece(&second, Start::Inner, &[None]),
        ]);
        assert_eq!(behind, [0, ALL]);
    }

    #[test]
    fn a_flag_is_delayed_if_another_instruction_replaces_it() {
        let cases: [(&[u32], &[u8]); 6] = [
            // cmp r0, r1; ldr r2, [r3]; cmp r2, #0
            (&[0xe150_0001, 0xe593_2000, 0xe352_0000], &[0, ALL, 0, 0]),
            // cmp r0, r1; ldr r0, [r3]; cmp r0, #0. The runtime sees the old R0.
            (&[0xe150_0001, 0xe593_0000, 0xe350_0000], &[0, ALL, 0, 0]),
            // cmp r0, r1; ldr r0, [r3]; ldr r2, [r3]; cmp r0, #0
            (
                &[0xe150_0001, 0xe593_0000, 0xe593_2000, 0xe350_0000],
                &[0; 5],
            ),
            // cmp r0, r1; ldr r2, [r3]; movs r2, #0, which keeps C and V
            (&[0xe150_0001, 0xe593_2000, 0xe3b0_2000], &[0, N | Z, 0, 0]),
            // cmp r0, r1; cmpne r0, #0
            (&[0xe150_0001, 0x1350_0000], &[0; 3]),
            // cmp r0, r1; bx lr
            (&[0xe150_0001, 0xe12f_ff1e], &[0; 3]),
        ];
        for (words, expected) in cases {
            assert_eq!(missing_in_block(words), expected, "{words:x?}");
        }
    }

    #[test]
    fn a_carry_can_come_from_its_origin() {
        // cmp r0, r1; ldr r2, [r3]; and then ...; cmp r2, #0
        let with = |word: u32| {
            let words = [0xe150_0001, 0xe593_2000, word, 0xe352_0000];
            missing_in_block(&words)[1]
        };
        assert_eq!(with(0xe0a2_2003), ALL); // adc r2, r2, r3
        assert_eq!(with(0xe1a0_2062), N | Z | V); // mov r2, r2, rrx
        assert_eq!(with(0xe0a2_2063), N | Z | V); // adc r2, r2, r3, rrx
        // subs r0, r0, #1; ldr r2, [r3]; adc r2, r2, r3; cmp r2, #0
        let words = [0xe250_0001, 0xe593_2000, 0xe0a2_2003, 0xe352_0000];
        assert_eq!(missing_in_block(&words)[1], N | Z | V);
    }

    #[test]
    fn a_condition_needs_one_comparison() {
        // ...; ldr r2, [r3]; mov r2, r4 under a condition; cmp r2, #0
        let of = |first: u32, condition: u32| {
            let select = condition << 28 | 0x01a0_2004;
            missing_in_block(&[first, 0xe593_2000, select, 0xe352_0000])[1]
        };
        const NE: u32 = 0b0001;
        const CS: u32 = 0b0010;
        const GT: u32 = 0b1100;
        // subs r0, r0, #1
        assert_eq!(of(0xe250_0001, NE), ALL);
        assert_eq!(of(0xe250_0001, CS), N | Z | V);
        assert_eq!(of(0xe250_0001, GT), C);
        // cmp r0, #1; cmp r0, #0
        assert_eq!(of(0xe350_0001, GT), ALL);
        assert_eq!(of(0xe350_0000, GT), ALL);
    }

    /// The last iteration has the flags for the next one, but the code in front of the loop
    /// does not.
    #[test]
    fn a_loop_relies_on_its_last_iteration() {
        // mov r0, #0
        let outside = block(&[0xe3a0_0000]);
        let of = |words: &[u32]| {
            let body = block(words);
            let with_first = [
                piece(&outside, ENTERED, &[Some(1)]),
                piece(&body, ENTERED, &[Some(2), Some(3)]),
                piece(&body, Start::Repeated, &[Some(2), Some(3)]),
                piece(&outside, ENTERED, &[None]),
            ];
            let found = plan(&with_first);
            let without = [
                piece(&outside, ENTERED, &[Some(1)]),
                piece(&body, ENTERED, &[Some(1), Some(2)]),
                piece(&outside, ENTERED, &[None]),
            ];
            let stores_all = missing(&plan(&without), &without, 1);
            assert_eq!(stores_all, vec![0; words.len() + 1]);
            let pending = found.sources(2, 0).missing();
            assert_eq!(found.stored_on_way(1, Some(2)), 0);
            assert_eq!(found.stored_on_way(2, Some(2)), 0);
            assert_eq!(found.stored_on_way(2, Some(3)), pending);
            missing(&found, &with_first, 2)
        };
        // ldr r2, [r1]; cmp r2, r3; bne
        let words = [0xe591_2000, 0xe152_0003, 0x1a00_0000];
        assert_eq!(of(&words), [ALL, 0, ALL, ALL]);
        // add r0, r0, #1; ldr r2, [r1]; cmp r0, r3; bne: R0 changes too early
        let words = [0xe280_0001, 0xe591_2000, 0xe150_0003, 0x1a00_0000];
        assert_eq!(of(&words), [0; 5]);
        // add r0, r0, #1; ldr r2, [r1]; cmp r0, #0; bne: C and V are constants
        let words = [0xe280_0001, 0xe591_2000, 0xe350_0000, 0x1a00_0000];
        assert_eq!(of(&words), [C | V, C | V, 0, C | V, C | V]);
    }

    /// Behind a check, only flags that nothing reads can be elsewhere.
    #[test]
    fn a_check_relies_on_the_code_in_front_of_it() {
        // cmp r0, #1; bne
        let first = block(&[0xe350_0001, 0x1a00_0000]);
        let of = |words: &[u32]| {
            let second = block(words);
            let pieces = [
                piece(&first, ENTERED, &[Some(1), None]),
                piece(&second, Start::Checked, &[None]),
            ];
            let found = plan(&pieces);
            assert!(!found.needs_origins(1));
            assert_eq!(missing(&found, &pieces, 1), vec![0; words.len() + 1]);
            let start = found.start(1).missing();
            assert_eq!(found.has_own_check(1), start != 0);
            assert_eq!(found.stored_on_way(0, Some(1)), 0);
            (start, found.stored_on_way(0, None))
        };
        // cmp r0, #2
        assert_eq!(of(&[0xe350_0002]), (ALL, ALL));
        // movs r0, #2 keeps C and V for the code behind the region.
        assert_eq!(of(&[0xe3b0_0002]), (N | Z, N | Z));
        // ldr r2, [r3]; cmp r0, #2: the runtime needs them.
        assert_eq!(of(&[0xe593_2000, 0xe350_0002]), (0, 0));
        // adc r2, r2, #0; cmp r0, #2
        assert_eq!(of(&[0xe2a2_2000, 0xe350_0002]), (N | Z | V, N | Z | V));
    }

    /// Of two ways back to the start, only the common origins remain.
    #[test]
    fn ways_back_share_their_origins() {
        // ldr r2, [r4]; cmp r0, #1; beq
        let first = block(&[0xe594_2000, 0xe350_0001, 0x0a00_0000]);
        let of = |second: &Block| {
            let pieces = [
                piece(&first, Start::Repeated, &[Some(1), Some(0)]),
                piece(second, Start::Inner, &[None, Some(0)]),
            ];
            let found = plan(&pieces);
            (missing(&found, &pieces, 0), missing(&found, &pieces, 1))
        };
        // cmp r1, #1; bne
        let other = block(&[0xe351_0001, 0x1a00_0000]);
        assert_eq!(of(&other), (vec![0; 4], vec![0; 3]));
        // cmp r0, #1; bne
        let same = block(&[0xe350_0001, 0x1a00_0000]);
        assert_eq!(of(&same), (vec![ALL, 0, ALL, ALL], vec![0, ALL, ALL]));
    }

    /// The code stores what the next piece does not expect elsewhere.
    #[test]
    fn a_join_leaves_the_common_origins() {
        // cmp r0, #1; beq
        let first = block(&[0xe350_0001, 0x0a00_0000]);
        // ldr r2, [r3]; cmp r2, #0
        let last = block(&[0xe593_2000, 0xe352_0000]);
        let of = |second: u32| {
            let second = block(&[second]);
            let pieces = [
                piece(&first, ENTERED, &[Some(1), Some(2)]),
                piece(&second, Start::Inner, &[Some(2)]),
                piece(&last, Start::Inner, &[None]),
            ];
            let found = plan(&pieces);
            let stored = [(0, 1), (0, 2), (1, 2)].map(|(a, b)| found.stored_on_way(a, Some(b)));
            (missing(&found, &pieces, 2), stored)
        };
        // mov r5, #0
        assert_eq!(of(0xe3a0_5000), (vec![ALL, 0, 0], [0; 3]));
        // cmp r0, #2 stores its flags, and the first comparison does so on the way to
        // the last piece.
        assert_eq!(of(0xe350_0002), (vec![0; 3], [0, ALL, 0]));
    }
}
