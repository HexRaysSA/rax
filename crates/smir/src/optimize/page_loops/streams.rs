//! The accesses of a loop that can use translations from before an iteration.

use std::collections::BTreeSet;

use super::PageLoopRules;
use super::forms::{Form, Values};
use crate::hash::FastHashMap;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{Address, BlockId, GuestAddr, VReg};
use crate::ir::{SmirBlock, SmirFunction};
use crate::optimize::analysis::accesses::{host_access, ordinary_access};
use crate::optimize::analysis::graph::{Graph, Structure};
use crate::optimize::local::facts::Facts;
use crate::optimize::local::guest::Guest;

/// Accesses at a constant distance from one another in every iteration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stream {
    /// Registers whose sum, each shifted left by the second number, is the
    /// address at the start of an iteration.
    pub terms: Vec<(VReg, u32)>,
    /// Distance of the first byte from that sum.
    pub low: i64,
    pub span: u32,
    /// Some of the accesses write, so the translation has to be one for writes.
    pub writes: bool,
    /// Change of the address in an iteration, at least and at most. The two do
    /// not have different signs.
    pub step: (i64, i64),
    /// A register that no instruction of the loop writes and that is the base of
    /// every access.
    pub base: Option<VReg>,
    /// Alignment that the guard has to check, with
    /// [`checks_alignment`](PageLoopRules::checks_alignment).
    pub alignment: Option<Alignment>,
}

/// The sum of the registers of a stream plus `distance` is a multiple of `bytes`,
/// a power of two. The step of the stream is one as well.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alignment {
    pub bytes: u8,
    pub distance: i64,
}

impl Alignment {
    /// What an access needs whose addresses are `form`, if one condition for the
    /// first iteration is enough for all of them.
    fn of(bytes: u8, form: &Form, step: (i64, i64)) -> Option<Self> {
        let is_constant = form.low == form.high && step.0 == step.1;
        let keeps_alignment = step.0 % i64::from(bytes) == 0;
        (is_constant && keeps_alignment).then_some(Self {
            bytes,
            distance: form.low,
        })
    }

    /// The condition for both, if one of the two contains the other.
    pub(in crate::optimize) fn and(self, other: Self) -> Option<Self> {
        let distance = self.distance.wrapping_sub(other.distance);
        let common = i64::from(self.bytes.min(other.bytes));
        let larger = if self.bytes < other.bytes {
            other
        } else {
            self
        };
        (distance % common == 0).then_some(larger)
    }
}

/// A memory access in a loop.
struct Access<'a> {
    block: usize,
    position: usize,
    address: &'a Address,
    form: Form,
    bytes: i64,
    /// The instruction writes these bytes, maybe with another access.
    writes: bool,
    /// Alignment that the instruction needs, or 1.
    alignment: u8,
}

/// A loop that gets a second copy.
pub(super) struct Candidate {
    pub header: BlockId,
    /// Blocks in the order of the function.
    pub blocks: Vec<BlockId>,
    pub operations: usize,
    pub streams: Vec<Stream>,
    /// Block, position and stream of the accesses.
    pub accesses: Vec<(BlockId, usize, usize)>,
}

/// The address and size of an access that can use a translation of a guard, and
/// whether it writes.
fn access_of(op: &SmirOp) -> Option<(&Address, u32, bool)> {
    match &op.kind {
        OpKind::ArmHostAccess(access) => host_access(access),
        kind => ordinary_access(kind),
    }
}

/// Whether the instruction at `pc` writes at `address`. Native code can execute the
/// load and the store of such an instruction with one translation.
fn instruction_writes(block: &SmirBlock, pc: GuestAddr, address: &Address) -> bool {
    let operations = block.ops.iter().filter(|op| op.guest_pc == pc);
    operations
        .filter_map(access_of)
        .any(|(written, _, writes)| writes && written == address)
}

/// The register that `address` starts from, if it names one.
fn base_of(address: &Address) -> Option<VReg> {
    match *address {
        Address::Direct(base)
        | Address::BaseOffset { base, .. }
        | Address::BaseIndexScale {
            base: Some(base), ..
        } => Some(base),
        _ => None,
    }
}

/// Finds the streams of one loop.
pub(super) struct Finder<'a> {
    func: &'a SmirFunction,
    graph: &'a Graph,
    header: usize,
    /// Blocks so that every one comes after its predecessors, except the header.
    order: Vec<usize>,
    guest: Guest,
}

impl<'a> Finder<'a> {
    /// `None` when the natural loop with this header contains another loop.
    pub(super) fn new(
        func: &'a SmirFunction,
        graph: &'a Graph,
        structure: &Structure,
        header: usize,
        guest: Guest,
    ) -> Option<Self> {
        let body: BTreeSet<usize> = structure
            .loop_body(graph, header)
            .into_iter()
            .map(|block| block as usize)
            .collect();
        let mut order = vec![header];
        let mut placed = BTreeSet::from([header]);
        while order.len() < body.len() {
            let next = body.iter().copied().find(|&block| {
                let is_placed = |pred: &u32| placed.contains(&(*pred as usize));
                !placed.contains(&block) && graph.predecessors(block).iter().all(is_placed)
            })?;
            placed.insert(next);
            order.push(next);
        }
        Some(Self {
            func,
            graph,
            header,
            order,
            guest,
        })
    }

    fn successors(&self, block: usize) -> impl Iterator<Item = usize> {
        let successors = self.graph.successors(block).iter();
        successors.map(|&next| next as usize)
    }

    /// Whether every iteration that completes runs `block`.
    fn always_runs(&self, block: usize) -> bool {
        if block == self.header {
            return true;
        }
        let mut reached = BTreeSet::from([self.header]);
        for &next in &self.order {
            if next == block || !reached.contains(&next) {
                continue;
            }
            if self.successors(next).any(|next| next == self.header) {
                return false;
            }
            reached.extend(self.successors(next));
        }
        true
    }

    /// The accesses, and the values of the registers at the end of an iteration.
    fn follow(&self, rules: &PageLoopRules) -> (Vec<Access<'a>>, Values) {
        let mut entries: FastHashMap<usize, Values> = FastHashMap::default();
        entries.insert(self.header, Values::default());
        let mut accesses = Vec::new();
        let mut end: Option<Values> = None;
        let join = |place: Option<&mut Values>, values: &Values| match place {
            Some(known) => {
                known.meet(values);
                None
            }
            None => Some(values.clone()),
        };
        let mut facts = Facts::default();
        for &index in &self.order {
            let Some(mut values) = entries.remove(&index) else {
                continue;
            };
            facts.clear();
            values.tell(&mut facts);
            let mut checked = None;
            for (position, op) in self.func.blocks[index].ops.iter().enumerate() {
                if let OpKind::X86CheckAlignment { addr, alignment } = &op.kind {
                    checked = Some((op.guest_pc, addr, *alignment));
                }
                if let Some((address, bytes, _)) = access_of(op)
                    && (rules.can_use)(self.func.blocks[index].id, position)
                    && let Some(form) = values.address(address)
                {
                    let alignment = match checked {
                        Some((pc, addr, alignment))
                            if rules.checks_alignment && pc == op.guest_pc && addr == address =>
                        {
                            alignment
                        }
                        _ => 1,
                    };
                    accesses.push(Access {
                        block: index,
                        position,
                        address,
                        form,
                        bytes: i64::from(bytes),
                        writes: instruction_writes(&self.func.blocks[index], op.guest_pc, address),
                        alignment,
                    });
                }
                values.step(op, &mut facts, self.guest);
            }
            for next in self.successors(index) {
                if next == self.header {
                    if let Some(first) = join(end.as_mut(), &values) {
                        end = Some(first);
                    }
                } else if self.order.contains(&next)
                    && let Some(first) = join(entries.get_mut(&next), &values)
                {
                    entries.insert(next, first);
                }
            }
        }
        (accesses, end.unwrap_or_default())
    }

    /// The registers of an address with their shifts, and the step of their sum.
    fn terms(
        form: &Form,
        end: &Values,
        rules: &PageLoopRules,
    ) -> Option<(Vec<(VReg, u32)>, (i64, i64))> {
        let mut terms = Vec::new();
        let mut step = (0i64, 0i64);
        for &(register, coefficient) in &form.terms {
            if !matches!(coefficient, 1 | 2 | 4 | 8) {
                return None;
            }
            let (low, high) = end.read(register)?.distance_from(register)?;
            step.0 = step.0.checked_add(low.checked_mul(coefficient)?)?;
            step.1 = step.1.checked_add(high.checked_mul(coefficient)?)?;
            terms.push((register, coefficient.trailing_zeros()));
        }
        let is_small = step.0 >= -rules.step && step.1 <= rules.step;
        let has_direction = step.0 >= 0 || step.1 <= 0;
        (is_small && has_direction).then_some((terms, step))
    }

    pub(super) fn candidate(&self, rules: &PageLoopRules) -> Option<Candidate> {
        let (accesses, end) = self.follow(rules);
        // Only accesses of every iteration make a stream: the page of another
        // one may never get a translation. Then others join it.
        let (always, sometimes): (Vec<Access>, Vec<Access>) = accesses
            .into_iter()
            .partition(|access| self.always_runs(access.block));
        let mut streams: Vec<Stream> = Vec::new();
        let mut members = Vec::new();
        for (access, may_open) in always
            .iter()
            .map(|access| (access, true))
            .chain(sometimes.iter().map(|access| (access, false)))
        {
            let Some((terms, step)) = Self::terms(&access.form, &end, rules) else {
                continue;
            };
            // A moving range that is large leaves its page soon.
            let limit = if step == (0, 0) {
                rules.fixed_span
            } else {
                rules.span
            };
            let first = access.form.low;
            let Some(last) = access.form.high.checked_add(access.bytes) else {
                continue;
            };
            let base = base_of(access.address).filter(|&base| !end.writes(base));
            let alignment = match access.alignment {
                0 | 1 => None,
                bytes => match Alignment::of(bytes, &access.form, step) {
                    None => continue,
                    known => known,
                },
            };
            let joined = streams.iter_mut().enumerate().find_map(|(index, stream)| {
                let low = stream.low.min(first);
                let high = (stream.low + i64::from(stream.span)).max(last);
                let fits = high.checked_sub(low).is_some_and(|span| span <= limit);
                let writes = stream.writes || access.writes;
                let has_terms = stream.terms.len() == terms.len()
                    && terms.iter().all(|term| stream.terms.contains(term));
                if !has_terms || !fits || !may_open && writes != stream.writes {
                    return None;
                }
                let alignment = match (stream.alignment, alignment) {
                    (Some(known), Some(needed)) => Some(known.and(needed)?),
                    // The loop may never get to this access.
                    (None, Some(_)) if !may_open => return None,
                    (known, needed) => known.or(needed),
                };
                stream.alignment = alignment;
                stream.low = low;
                stream.span = (high - low) as u32;
                stream.writes = writes;
                stream.base = stream.base.filter(|&known| Some(known) == base);
                Some(index)
            });
            let stream = match joined {
                Some(index) => index,
                None => {
                    let span = last.checked_sub(first).filter(|&span| span <= limit);
                    let Some(span) = span else {
                        continue;
                    };
                    if !may_open || streams.len() == rules.streams {
                        continue;
                    }
                    streams.push(Stream {
                        terms,
                        low: first,
                        span: span as u32,
                        writes: access.writes,
                        step,
                        base,
                        alignment,
                    });
                    streams.len() - 1
                }
            };
            members.push((self.func.blocks[access.block].id, access.position, stream));
        }
        if streams.is_empty() {
            return None;
        }
        let mut indices = self.order.clone();
        indices.sort_unstable();
        let blocks = || indices.iter().map(|&index| &self.func.blocks[index]);
        Some(Candidate {
            header: self.func.blocks[self.header].id,
            blocks: blocks().map(|block| block.id).collect(),
            operations: blocks().map(|block| block.ops.len()).sum(),
            streams,
            accesses: members,
        })
    }
}
