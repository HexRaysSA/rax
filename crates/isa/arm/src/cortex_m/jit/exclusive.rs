//! Exclusive accesses that native code performs without the monitor.
//!
//! Usually only register instructions execute between an LDREX and the STREX
//! that belongs to it. Both then act like one compare-and-swap at the STREX: if
//! the memory still holds the loaded value, the load could as well have happened
//! there, and otherwise another writer has cleared the reservation. The LDREX
//! only loads, and its reservation is *deferred*: the loaded value stays in a
//! register and the monitor is clear.
//!
//! An instruction that depends on the monitor, or that can leave the region,
//! needs the reservation. Native code makes it in front of such an instruction,
//! or on the edge to it if control also gets there without the reservation.

use std::collections::{BTreeMap, BTreeSet};

use super::kind::Kind;
use super::plan::{Insn, Loc, Mode, Plan, flow};

/// What an LDREX reserves: `size` bytes at `R[n] + offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Reserved {
    pub n: u8,
    pub offset: u16,
    pub size: u8,
}

/// The deferred reservations of a region.
#[derive(Debug, Default)]
pub(super) struct Deferrals {
    /// The LDREX instructions that only load.
    loads: BTreeSet<Loc>,
    /// The STREX instructions that control only reaches with the deferred
    /// reservation of the same bytes.
    stores: BTreeSet<Loc>,
    /// The instructions in front of which a reservation is made.
    before: BTreeMap<Loc, Reserved>,
    /// The edges on which a reservation is made, by the first or the last
    /// instruction of a conditional run and the location control goes to.
    between: BTreeMap<(Loc, Loc), Reserved>,
}

impl Deferrals {
    /// Finds the reservations to defer in `plan`, whose blocks are known.
    pub fn find(plan: &Plan, mode: Mode) -> Self {
        let mut found = Deferrals::default();
        let loads: Vec<(Loc, Reserved)> = plan
            .insns
            .iter()
            .filter_map(|(&loc, insn)| match insn.kind {
                Kind::LoadExclusive { t, n, offset, size } if insn.cond.is_none() && t != n => {
                    Some((loc, Reserved { n, offset, size }))
                }
                _ => None,
            })
            .collect();
        if loads.is_empty() {
            return found;
        }
        let paths = Paths::new(plan, mode);
        for (load, reserved) in loads {
            found.defer(&paths, load, reserved);
        }
        found
    }

    /// Whether the instruction at `loc` is an LDREX that only loads.
    pub fn defers(&self, loc: Loc) -> bool {
        self.loads.contains(&loc)
    }

    /// Whether the instruction at `loc` is a STREX with a deferred reservation.
    pub fn completes(&self, loc: Loc) -> bool {
        self.stores.contains(&loc)
    }

    /// The reservation to make in front of the instruction at `loc`.
    pub fn before(&self, loc: Loc) -> Option<Reserved> {
        self.before.get(&loc).copied()
    }

    /// The reservation to make where control goes from `loc` to `target`.
    pub fn between(&self, loc: Loc, target: Loc) -> Option<Reserved> {
        self.between.get(&(loc, target)).copied()
    }

    /// Defers the reservation of the LDREX at `load` if a STREX profits.
    fn defer(&mut self, paths: &Paths, load: Loc, reserved: Reserved) {
        let held = paths.with_reservation(load, reserved);
        let mut stores = Vec::new();
        let mut before = Vec::new();
        let mut between = Vec::new();
        for (&loc, &stays) in &held {
            if stays {
                for target in paths.successors(loc) {
                    let kept = held.contains_key(&target) || paths.clears(target);
                    if !kept || paths.plan.checks_limit(loc, target) {
                        between.push(((loc, target), reserved));
                        between.push(((paths.last(loc), target), reserved));
                    }
                }
            } else if paths.stored(loc) == Some(reserved) {
                stores.push(loc);
            } else if !paths.clears(loc) {
                before.push((loc, reserved));
            }
        }
        if !stores.is_empty() {
            self.loads.insert(load);
            self.stores.extend(stores);
            self.before.extend(before);
            self.between.extend(between);
        }
    }
}

/// The control flow of a region. Its nodes are the instructions, with every
/// conditional run as one node at its first instruction.
struct Paths<'a> {
    plan: &'a Plan,
    mode: Mode,
    predecessors: BTreeMap<Loc, Vec<Loc>>,
}

impl<'a> Paths<'a> {
    fn new(plan: &'a Plan, mode: Mode) -> Self {
        let mut paths = Paths {
            plan,
            mode,
            predecessors: BTreeMap::new(),
        };
        let mut inside = BTreeSet::new();
        for &head in plan.runs.keys() {
            inside.extend(paths.node(head).skip(1).map(|(loc, _)| loc));
        }
        for &loc in plan.insns.keys().filter(|loc| !inside.contains(loc)) {
            for target in paths.successors(loc) {
                paths.predecessors.entry(target).or_default().push(loc);
            }
        }
        paths
    }

    /// The instructions of the node at `loc`.
    fn node(&self, loc: Loc) -> impl Iterator<Item = (Loc, Insn)> + use<'a> {
        let plan = self.plan;
        let length = plan.runs.get(&loc).copied().unwrap_or(1);
        std::iter::successors(Some(loc), |loc| plan.insns.get(loc).map(|insn| insn.next))
            .take(length)
            .filter_map(|loc| plan.insns.get(&loc).map(|&insn| (loc, insn)))
    }

    /// The last instruction of the node at `loc`.
    fn last(&self, loc: Loc) -> Loc {
        self.node(loc).last().map_or(loc, |(last, _)| last)
    }

    /// Where control can go from the node at `loc`, without the targets of
    /// returns and computed jumps.
    fn successors(&self, loc: Loc) -> impl Iterator<Item = Loc> + use<> {
        let mut next = None;
        let mut target = None;
        for (_, insn) in self.node(loc) {
            let flow = flow(&insn.kind);
            next = (flow.falls || insn.cond.is_some()).then_some(insn.next);
            target = flow.target.map(|pc| Loc { pc, it: 0 });
        }
        next.into_iter().chain(target)
    }

    /// The bytes that the instruction at `loc` stores if they are reserved.
    /// `None` if it is not a STREX that always executes.
    fn stored(&self, loc: Loc) -> Option<Reserved> {
        let insn = self.plan.insns.get(&loc)?;
        match insn.kind {
            Kind::StoreExclusive {
                n, offset, size, ..
            } if insn.cond.is_none() => Some(Reserved { n, offset, size }),
            _ => None,
        }
    }

    /// Whether the instruction at `loc` is a CLREX that always executes.
    fn clears(&self, loc: Loc) -> bool {
        self.plan
            .insns
            .get(&loc)
            .is_some_and(|insn| insn.kind == Kind::ClearExclusive && insn.cond.is_none())
    }

    /// Whether a reservation of memory at `R[n]` can stay deferred until after
    /// the node at `loc`.
    fn passes(&self, loc: Loc, n: u8) -> bool {
        self.node(loc).all(|(_, insn)| {
            let branches = matches!(
                insn.kind,
                Kind::Branch { .. } | Kind::BranchCond { .. } | Kind::CompareBranch { .. }
            );
            (branches && insn.cond.is_none()) || only_uses_registers(&insn.kind, n, self.mode)
        })
    }

    /// The nodes that control only reaches from the LDREX at `load`, with its
    /// reservation still deferred, and whether it stays deferred after them.
    fn with_reservation(&self, load: Loc, reserved: Reserved) -> BTreeMap<Loc, bool> {
        let mut held = BTreeMap::from([(load, true)]);
        // Control only goes to a lower location with a check of the instruction
        // limit, at which it can leave the region.
        for &loc in self.plan.insns.range(load..).map(|(loc, _)| loc).skip(1) {
            let Some(predecessors) = self.predecessors.get(&loc) else {
                continue;
            };
            let entered = loc == self.plan.entry || self.plan.is_return_site(loc);
            let reached = predecessors.iter().all(|from| {
                !self.plan.checks_limit(*from, loc) && held.get(from).is_some_and(|&stays| stays)
            });
            if reached && !entered {
                held.insert(loc, self.passes(loc, reserved.n));
            }
        }
        held
    }
}

/// Whether `kind` neither accesses memory nor writes `R[n]`, and always
/// completes in native code.
fn only_uses_registers(kind: &Kind, n: u8, mode: Mode) -> bool {
    let written = match *kind {
        Kind::Nop | Kind::Yield | Kind::It(_) | Kind::Barrier | Kind::MsrApsr { .. } => {
            [None, None]
        }
        Kind::Alu { d, .. } => [d, None],
        Kind::Div { .. } if mode.divide_trap => return false,
        Kind::Const { d, .. }
        | Kind::Movt { d, .. }
        | Kind::ShiftReg { d, .. }
        | Kind::Mul { d, .. }
        | Kind::MulAcc { d, .. }
        | Kind::Div { d, .. }
        | Kind::BitField { d, .. }
        | Kind::BitInsert { d, .. }
        | Kind::Extend { d, .. }
        | Kind::Unary { d, .. }
        | Kind::Saturate { d, .. }
        | Kind::Saturate16 { d, .. }
        | Kind::SaturatingAdd { d, .. }
        | Kind::Parallel { d, .. }
        | Kind::Select { d, .. }
        | Kind::Pack { d, .. }
        | Kind::HalfMul { d, .. }
        | Kind::WideMul { d, .. }
        | Kind::HighMul { d, .. }
        | Kind::AbsDiffSum { d, .. }
        | Kind::Mrs { d, .. } => [Some(d), None],
        Kind::LongMul { lo, hi, .. } | Kind::HalfMulLong { lo, hi, .. } => [Some(lo), Some(hi)],
        _ => return false,
    };
    !written.contains(&Some(n))
}
