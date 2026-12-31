//! Accesses that expect the page of an earlier one.
//!
//! The fields of a structure, the slots of a stack frame and the elements that
//! a loop visits one by one have the same base registers, and most of them are
//! on the page of the access before. Such accesses form a stream. It keeps the
//! last page that one of them found in the translation table, so that the
//! others only compare it with their own. An access on another page searches
//! the table outside of the usual path and gives its page to the stream.
//!
//! An address that can be anywhere, like the one of a list element, takes no
//! part in this, because the host would often mispredict the comparison.
//!
//! The page of a stream is valid for any address, because a region only leaves
//! or enters another one while the table stays as it is. `RegionFrame` clears
//! all streams with every change of the table.
use super::form::Node;
use super::values::{Id, Step, Value};
use super::*;

/// Streams of loads, and as many of stores.
const STREAMS_OF_KIND: usize = 8;
/// Cells of a stream: the address of its page, and the distance from guest to
/// host addresses on it.
pub(super) const STREAM_STRIDE: usize = 2;
pub(super) const STREAM_CELLS: usize = 2 * STREAMS_OF_KIND * STREAM_STRIDE;
/// Page address of a stream without a page. No access is as close to it as to
/// its own page.
pub(super) const NO_PAGE: u64 = 1 << 32;

/// Base registers of an address.
const TERMS: usize = 3;
/// Greatest shift of an index in an address.
const SHIFT: u64 = 3;
/// Greatest distance between two accesses with the same base registers that
/// expect the same page.
const REACH: u32 = PAGE / 4;
/// Greatest step of a base register between two iterations of a loop.
const STEP: u32 = PAGE / 4;

/// Stream of an access.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stream {
    index: u8,
    /// The base registers are new, so the access searches the table at once.
    pub(super) leads: bool,
    /// The value with the distance, if a check in front of the loop has found
    /// the page of all accesses. See `loops`.
    pub(super) known: Option<Id>,
}

impl Stream {
    /// Cells with the address of the page and with the distance.
    pub(super) fn cells(self) -> [usize; 2] {
        let first = STREAMS + usize::from(self.index) * STREAM_STRIDE;
        [first, first + 1]
    }
}

/// First stream for this kind of access. Load-locked instructions have none.
fn first_stream(access: PageAccess) -> usize {
    usize::from(access == PageAccess::Write) * STREAMS_OF_KIND
}

/// Cells with the page addresses of all streams for loads or for stores.
pub(super) fn page_cells(access: PageAccess) -> impl Iterator<Item = usize> {
    let first = STREAMS + first_stream(access) * STREAM_STRIDE;
    (first..first + STREAMS_OF_KIND * STREAM_STRIDE).step_by(STREAM_STRIDE)
}

/// Sum of shifted registers and a constant. The address of an aligned vector
/// has no low bits any more, which this sum still has.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Base {
    /// Register cells with their shifts, in ascending order.
    pub(super) terms: Vec<(usize, u64)>,
    pub(super) offset: u32,
}

impl Base {
    /// None if the address has other parts.
    pub(super) fn of(packet: &Packet, address: Id) -> Option<Self> {
        let mut base = Self::default();
        base.add(packet, address, 0)?;
        base.terms.sort_unstable();
        Some(base)
    }

    fn add(&mut self, packet: &Packet, id: Id, shift: u64) -> Option<()> {
        let Step::Value(value) = packet.steps[id as usize] else {
            return None;
        };
        let constant = |id: Id| match packet.steps[id as usize] {
            Step::Value(Value::Constant(value)) => Some(value),
            _ => None,
        };
        match value {
            Value::Constant(value) => {
                self.offset = self.offset.wrapping_add((value as u32) << shift);
            }
            Value::Home(cell) if cell < CONTROL + 32 => {
                if self.terms.len() == TERMS {
                    return None;
                }
                self.terms.push((cell, shift));
            }
            Value::Binary(Add, _, a, b) => {
                self.add(packet, a, shift)?;
                self.add(packet, b, shift)?;
            }
            Value::Binary(Sub, _, a, b) => {
                let offset = (constant(b)? as u32) << shift;
                self.add(packet, a, shift)?;
                self.offset = self.offset.wrapping_sub(offset);
            }
            Value::Binary(Shl, _, a, b) => {
                let shift = shift.checked_add(constant(b)?)?;
                if shift > SHIFT {
                    return None;
                }
                self.add(packet, a, shift)?;
            }
            // The address of an aligned vector.
            Value::Binary(And, _, a, b) => {
                let low = !(constant(b)? as u32);
                if low >= STEP || !(low + 1).is_power_of_two() {
                    return None;
                }
                self.add(packet, a, shift)?;
            }
            Value::Field {
                source,
                lsb: 0,
                bits: 32,
                signed: false,
            } => self.add(packet, source, shift)?,
            _ => return None,
        }
        Some(())
    }

    /// Whether both probably have the same page.
    fn is_near(&self, other: &Self) -> bool {
        let distance = self.offset.wrapping_sub(other.offset) as i32;
        self.terms == other.terms
            && if self.terms.is_empty() {
                self.offset / PAGE == other.offset / PAGE
            } else {
                distance.unsigned_abs() < REACH
            }
    }
}

/// Whether the packet gives the register a value next to its old one.
fn moves_little(packet: &Packet, cell: usize) -> bool {
    fn is_near(packet: &Packet, id: Id, cell: usize) -> bool {
        const MODIFIERS: std::ops::Range<usize> = CONTROL + 6..CONTROL + 8;
        let is_step = |id: Id| match packet.steps[id as usize] {
            Step::Value(Value::Constant(value)) => (value as i32).unsigned_abs() <= STEP,
            Step::Value(Value::Home(step)) => MODIFIERS.contains(&step),
            _ => false,
        };
        let Step::Value(value) = packet.steps[id as usize] else {
            return false;
        };
        match value {
            Value::Home(home) => home == cell,
            Value::Binary(Add | Sub, _, a, b) => is_step(b) && is_near(packet, a, cell),
            // The step at the end of a circular buffer leads to its start.
            Value::Select(_, a, b) => is_near(packet, a, cell) && is_near(packet, b, cell),
            Value::Field {
                source,
                lsb: 0,
                bits: 32,
                signed: false,
            } => is_near(packet, source, cell),
            _ => false,
        }
    }
    let written = packet.registers.iter().find(|&&(to, _)| to == cell);
    written.is_none_or(|&(_, id)| is_near(packet, id, cell))
}

/// Accesses of one kind with the same base registers.
struct Group {
    base: Base,
    access: PageAccess,
    /// Innermost loop of the last access, if the registers still have the
    /// values that it used or values next to them.
    last: Option<Option<usize>>,
    /// Packet and step of each access, and whether it leads.
    accesses: Vec<(usize, usize, bool)>,
    /// Searches that do not take place, weighted by their loops.
    gain: u32,
}

/// Choose the streams of a region and the accesses that use them.
pub(super) fn assign(nodes: &mut [Node], index: &HashMap<u32, usize>) {
    let loops = form::loops(nodes, index);
    let weights = form::weights(nodes.len(), &loops);
    let innermost = |node: usize| {
        (0..loops.len())
            .filter(|&index| loops[index].contains(&node))
            .min_by_key(|&index| loops[index].len())
    };
    let mut steady: HashMap<(usize, usize), bool> = HashMap::new();
    let mut groups: Vec<Group> = Vec::new();
    for (at, node) in nodes.iter().enumerate() {
        let Some(packet) = &node.packet else {
            continue;
        };
        let surrounding = innermost(at);
        for (step, translation) in packet.steps.iter().enumerate() {
            let Step::Translate { address, probe, .. } = *translation else {
                continue;
            };
            if probe.access == PageAccess::Locked {
                continue;
            }
            let Some(base) = Base::of(packet, address) else {
                continue;
            };
            let same = |group: &Group| group.access == probe.access && group.base.is_near(&base);
            let group = match groups.iter().position(same) {
                Some(group) => &mut groups[group],
                None => {
                    groups.push(Group {
                        base,
                        access: probe.access,
                        last: None,
                        accesses: Vec::new(),
                        gain: 0,
                    });
                    groups.last_mut().expect("new group")
                }
            };
            let repeats = surrounding.is_some_and(|number| {
                group.base.terms.iter().all(|&(cell, _)| {
                    *steady.entry((number, cell)).or_insert_with(|| {
                        nodes[loops[number].clone()]
                            .iter()
                            .filter_map(|node| node.packet.as_ref())
                            .all(|packet| moves_little(packet, cell))
                    })
                })
            });
            let leads = !repeats && group.last != Some(surrounding);
            group.last = Some(surrounding);
            group.accesses.push((at, step, leads));
            if !leads {
                group.gain += weights[at];
            }
        }
        for group in groups.iter_mut().filter(|group| group.last.is_some()) {
            let steady = |&(cell, _): &(usize, u64)| moves_little(packet, cell);
            if !group.base.terms.iter().all(steady) {
                group.last = None;
            }
        }
    }

    groups.retain(|group| group.gain != 0);
    groups.sort_by_key(|group| std::cmp::Reverse(group.gain));
    let mut used = [0; 2];
    for group in &groups {
        let count = &mut used[usize::from(group.access == PageAccess::Write)];
        if *count == STREAMS_OF_KIND {
            continue;
        }
        let index = first_stream(group.access) + *count;
        *count += 1;
        for (number, &(node, step, leads)) in group.accesses.iter().enumerate() {
            // Without an access behind it, nobody needs the page.
            let next = group.accesses.get(number + 1);
            if leads && next.is_none_or(|&(_, _, leads)| leads) {
                continue;
            }
            let packet = nodes[node].packet.as_mut().expect("packet with an access");
            let Step::Translate { stream, .. } = &mut packet.steps[step] else {
                unreachable!("an access of a stream is a translation");
            };
            *stream = Some(Stream {
                index: index as u8,
                leads,
                known: None,
            });
        }
    }
}
