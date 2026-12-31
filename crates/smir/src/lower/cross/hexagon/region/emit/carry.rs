//! Register cells whose values stay in temporary registers from one packet of a
//! block to the next.
//!
//! A commit stores every result in its cell, so a register that still has the
//! value is only a copy. The next packet reads it there instead of waiting for
//! the store. Only cells that a later packet of the block reads keep their
//! registers, and only while no value of a packet needs these.
//!
//! The owner of the frame can enter a block at any packet. A packet that
//! expects copies therefore has an entry of its own, which loads them.
use super::*;

/// Cells that later packets of the block read before one of them writes them,
/// and how many packets later the first one does.
pub(in super::super) type Wanted = HashMap<usize, u32>;

/// A temporary register and the cell that it has a copy of.
pub(in super::super) type CellCopy = (Phys, usize);

/// Distance of the next use of a copy that the current packet does not read.
/// It is behind all of its own values.
const LATER: u32 = 1 << 30;

/// Additional distance of a cell that its loop does not write. To load it again
/// takes an instruction, but nothing waits for a store of the iteration before.
const UNCHANGED: u32 = 4;

fn writes(packet: &Packet, cell: usize) -> bool {
    packet.registers.iter().any(|&(to, _)| to == cell)
}

/// What a packet and those behind it want. `first` is the distance of a cell
/// that the packet reads itself.
fn wanted_from(
    packet: &Packet,
    behind: &Wanted,
    pins: &HashMap<usize, Phys>,
    first: impl Fn(usize) -> u32,
) -> Wanted {
    let mut wanted: Wanted = (behind.iter())
        .filter(|&(&cell, _)| !writes(packet, cell))
        .map(|(&cell, &distance)| (cell, distance + 1))
        .collect();
    for (step, _) in (packet.steps.iter().zip(packet.live())).filter(|&(_, live)| live) {
        if let Step::Value(Value::Home(cell)) = step
            && !pins.contains_key(cell)
        {
            wanted.insert(*cell, first(*cell));
        }
    }
    wanted
}

/// What the packets behind each one want. A block starts at every head.
pub(in super::super) fn wanted<'a>(
    packets: impl Iterator<Item = Option<&'a Packet>>,
    heads: &[bool],
    pins: &HashMap<usize, Phys>,
) -> Vec<Wanted> {
    let packets: Vec<_> = packets.collect();
    let mut all = vec![Wanted::new(); packets.len()];
    for index in (1..packets.len()).rev() {
        if let Some(packet) = packets[index].filter(|_| !heads[index]) {
            all[index - 1] = wanted_from(packet, &all[index], pins, |_| 0);
        }
    }
    all
}

/// Copies that packets have when they start again behind the last of them, and
/// what the packets behind each one want.
pub(in super::super) fn wanted_in_loop<M: Machine>(
    packets: &[Packet],
    pins: &HashMap<usize, Phys>,
) -> (Vec<CellCopy>, Vec<Wanted>) {
    let first = |cell: usize| match packets.iter().any(|packet| writes(packet, cell)) {
        true => 0,
        false => UNCHANGED,
    };
    let walk = |last: &Wanted| {
        let mut all = vec![last.clone(); packets.len()];
        for index in (1..packets.len()).rev() {
            all[index - 1] = wanted_from(&packets[index], &all[index], pins, first);
        }
        let start = wanted_from(&packets[0], &all[0], pins, first);
        (all, start)
    };
    let (_, mut wanted) = walk(&Wanted::new());
    let mut cells: Vec<_> = wanted.iter().map(|(&cell, &uses)| (uses, cell)).collect();
    cells.sort_unstable();
    let registers = M::TEMPORARIES.iter().rev().copied();
    let copies: Vec<CellCopy> = registers
        .zip(cells.into_iter().map(|(_, cell)| cell))
        .collect();
    wanted.retain(|cell, _| copies.iter().any(|(_, other)| other == cell));
    let (all, _) = walk(&wanted);
    (copies, all)
}

/// Bring copies into the registers where the next packet expects them.
pub(in super::super) fn arrange<M: Machine>(
    machine: &mut M,
    found: &[CellCopy],
    expected: &[CellCopy],
) {
    let place = |cell: usize| found.iter().find(|&&(_, other)| other == cell);
    let (mut moves, mut missing) = (Vec::new(), Vec::new());
    for &(register, cell) in expected {
        match place(cell) {
            Some(&(from, _)) if from == register => {}
            Some(&(from, _)) => moves.push((register, from)),
            None => missing.push((register, cell)),
        }
    }
    assign(machine, moves);
    for (register, cell) in missing {
        machine.load_cell(register, cell);
    }
}

/// Parallel assignment of registers, as (destination, source).
pub(super) fn assign<M: Machine>(machine: &mut M, mut moves: Vec<(Phys, Phys)>) {
    while !moves.is_empty() {
        let free = moves
            .iter()
            .position(|&(to, _)| moves.iter().all(|&(_, from)| from != to));
        if let Some(index) = free {
            let (to, from) = moves.swap_remove(index);
            machine.copy(to, from);
        } else {
            // Only cycles are left. Break one with the scratch register.
            let (_, from) = moves[0];
            machine.copy(M::SCRATCH, from);
            for entry in &mut moves {
                if entry.1 == from {
                    entry.1 = M::SCRATCH;
                }
            }
        }
    }
}

impl<M: Machine> Emission<'_, M> {
    /// Take over the copies that the packet in front of this one left.
    pub(super) fn receive(&mut self, copies: &[CellCopy]) {
        for &(register, cell) in copies {
            let reads =
                |step: &Step| matches!(step, Step::Value(Value::Home(home)) if *home == cell);
            let steps = self.packet.steps.iter();
            let value = (steps.enumerate())
                .find(|&(id, step)| reads(step) && !self.uses[id].is_empty())
                .map(|(id, _)| id);
            match value {
                Some(id) => {
                    self.register[id] = Some(register);
                    self.holder[usize::from(register)] = Some(id as Id);
                }
                None => self.copies[usize::from(register)] = Some(cell),
            }
        }
    }

    /// Position of the next use of a register whose value the packet does not
    /// need any more.
    pub(super) fn idle_until(&self, register: Phys) -> u32 {
        self.copied(register)
            .and_then(|cell| self.wanted.get(&cell))
            .map_or(u32::MAX, |distance| LATER + distance)
    }

    /// The cell that the register has a copy of at the entry of the packet.
    fn copied(&self, register: Phys) -> Option<usize> {
        match self.holder[usize::from(register)] {
            Some(id) => match self.packet.steps[id as usize] {
                Step::Value(Value::Home(cell)) => Some(cell),
                _ => None,
            },
            None => self.copies[usize::from(register)],
        }
    }

    /// Copies behind the commit that a later packet wants.
    pub(in super::super) fn copies(&self) -> Vec<CellCopy> {
        let registers = &self.packet.registers;
        let mut copies: Vec<CellCopy> = Vec::new();
        for &register in M::TEMPORARIES {
            let holder = self.holder[usize::from(register)];
            let results = registers
                .iter()
                .filter(|&&(_, id)| Some(id) == holder)
                .map(|&(cell, _)| cell);
            let written = |cell: &usize| registers.iter().any(|(to, _)| to == cell);
            let old = self.copied(register).filter(|cell| !written(cell));
            let nearest = results
                .chain(old)
                .filter(|cell| copies.iter().all(|(_, other)| other != cell))
                .filter_map(|cell| Some((*self.wanted.get(&cell)?, cell)))
                .min();
            copies.extend(nearest.map(|(_, cell)| (register, cell)));
        }
        copies
    }
}
