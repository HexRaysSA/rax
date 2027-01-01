//! Host vector registers for the values of a kernel. The code is straight, so
//! the uses of every value are known. A value without operands is computed in
//! front of its first use and can be computed again. Such values leave their
//! registers first, and so do values that the frame already holds. There is
//! no other way to spill. x86 instructions can take one operand from the
//! frame, which needs no register if it has no other use.
use super::{Instruction, Kernel, Machine, NONE, Node, Op, Place, V, host};
use std::ops::Range;

/// Places of the operands that an operation does not have.
const NOWHERE: [Place; 3] = [Place::Register(0); 3];

struct Assignment<'a> {
    nodes: &'a [Node],
    machine: Machine,
    /// Frame cells of a block.
    size: usize,
    /// Positions of the uses, the next one last.
    uses: Vec<Vec<u32>>,
    place: Vec<Option<u8>>,
    /// Frame cell with a copy of the value.
    home: Vec<Option<usize>>,
    /// Values in registers.
    held: Vec<V>,
    free: Vec<u8>,
    code: Vec<Instruction>,
}

/// Whether the value can be computed again. Another processor can change guest
/// memory between two loads.
fn is_leaf(node: &Node) -> bool {
    node.from[0] == NONE && !matches!(node.op, Op::Fetch(_))
}

fn overlap(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

impl Assignment<'_> {
    /// Take a register from the value that is needed last, if none is free.
    fn take(&mut self, keep: &[V]) -> Option<u8> {
        if let Some(register) = self.free.pop() {
            return Some(register);
        }
        let victim = (0..self.held.len())
            .filter(|&index| {
                let id = self.held[index];
                let again = is_leaf(&self.nodes[id as usize]) || self.home[id as usize].is_some();
                again && !keep.contains(&id)
            })
            .max_by_key(|&index| self.uses[self.held[index] as usize].last().copied())?;
        let id = self.held.swap_remove(victim);
        self.place[id as usize].take()
    }

    /// Take a register for the result of a node. If the instruction overwrites one of its
    /// operands, that register is best, and another operand must keep its own.
    fn take_result(&mut self, node: &Node, from: &[Place; 3]) -> Option<u8> {
        if let Some(index) = host::overwritten_operand(node.op, self.machine) {
            let is_operand = |register: &u8| from.contains(&Place::Register(*register));
            let overwritten = |register: &u8| from[index] == Place::Register(*register);
            let best = self.free.iter().position(overwritten);
            let best = best.or_else(|| self.free.iter().rposition(|free| !is_operand(free)));
            if let Some(best) = best {
                return Some(self.free.remove(best));
            }
        }
        self.take(&[])
    }

    fn hold(&mut self, id: V, register: u8) {
        self.place[id as usize] = Some(register);
        self.held.push(id);
    }

    /// Frame cell of a value that is not in a register and has its last use.
    fn in_frame(&self, id: V) -> Option<usize> {
        let id = id as usize;
        if self.place[id].is_some() || self.uses[id].len() > 1 {
            return None;
        }
        match self.nodes[id].op {
            Op::Load(cell) => Some(cell),
            _ => self.home[id],
        }
    }

    /// Find the operands of a node or bring them into registers.
    fn operands(&mut self, node: &Node) -> Option<[Place; 3]> {
        let mut places = NOWHERE;
        for (index, &id) in node.from.iter().enumerate() {
            if id == NONE {
                break;
            }
            let once = node.from.iter().filter(|&&other| other == id).count() == 1;
            if once
                && host::memory_operand(node.op, self.size, self.machine) == Some(index)
                && let Some(cell) = self.in_frame(id)
            {
                places[index] = Place::Cell(cell);
                continue;
            }
            let register = match self.place[id as usize] {
                Some(register) => register,
                None => {
                    let source = &self.nodes[id as usize];
                    let op = if is_leaf(source) {
                        source.op
                    } else {
                        Op::Load(self.home[id as usize]?)
                    };
                    let register = self.take(&node.from)?;
                    self.hold(id, register);
                    self.code.push(Instruction {
                        op,
                        to: register,
                        from: NOWHERE,
                    });
                    register
                }
            };
            places[index] = Place::Register(register);
        }
        Some(places)
    }

    /// The node with the operand from the frame in the place where the host
    /// can read it.
    fn commuted(&self, node: &Node) -> Node {
        let mut node = *node;
        let [first, second, _] = node.from;
        if host::commutes(node.op)
            && self.in_frame(first).is_some()
            && self.in_frame(second).is_none()
        {
            node.from.swap(0, 1);
        }
        node
    }

    /// Free the operands that the node at `at` uses last.
    fn release(&mut self, node: &Node, at: u32) {
        for &id in node.from.iter().filter(|&&id| id != NONE) {
            let uses = &mut self.uses[id as usize];
            if uses.last() == Some(&at) {
                uses.pop();
            }
            if uses.is_empty()
                && let Some(register) = self.place[id as usize].take()
            {
                self.free.push(register);
                self.held.retain(|&other| other != id);
            }
        }
    }

    /// Note that a store replaces what `cell` had. None if a value is only
    /// there.
    fn store(&mut self, cell: usize, value: V) -> Option<()> {
        for id in 0..self.nodes.len() {
            if self.home[id] == Some(cell) {
                if self.place[id].is_none() && !self.uses[id].is_empty() {
                    return None;
                }
                self.home[id] = None;
            }
        }
        self.home[value as usize] = Some(cell);
        Some(())
    }
}

impl Kernel {
    /// Append a node behind the ones that it needs.
    fn visit(&self, id: V, done: &mut [bool], order: &mut Vec<V>) {
        let mut pending = vec![(id, 0)];
        while let Some((id, operand)) = pending.pop() {
            let node = &self.nodes[id as usize];
            if done[id as usize] || is_leaf(node) {
                continue;
            }
            match node.from.get(operand).filter(|&&from| from != NONE) {
                Some(&from) => pending.extend([(id, operand + 1), (from, 0)]),
                None => {
                    done[id as usize] = true;
                    order.push(id);
                }
            }
        }
    }

    /// Nodes that need a register, in the order of the stores that need them. A
    /// node that reads cells stays in front of the stores that replace these,
    /// and all loads from guest memory in front of the stores to it, which can
    /// have the same address.
    fn schedule(&self) -> Vec<V> {
        let mut order = Vec::with_capacity(self.nodes.len());
        let mut done = vec![false; self.nodes.len()];
        let used = self.used();
        for (at, node) in self.nodes.iter().enumerate() {
            let cells = match node.op {
                Op::Store(cell) => cell..cell + self.cells(),
                Op::Write(_) => 0..0,
                _ => continue,
            };
            for (reader, node) in self.nodes[..at].iter().enumerate() {
                let reads = |&id: &V| {
                    id != NONE
                        && self
                            .loaded(self.nodes[id as usize].op)
                            .is_some_and(|read| overlap(&read, &cells))
                };
                let first = match node.op {
                    Op::Fetch(_) => cells.is_empty(),
                    _ => node.from.iter().any(reads),
                };
                if used[reader] && !done[reader] && first {
                    self.visit(reader as V, &mut done, &mut order);
                }
            }
            self.visit(at as V, &mut done, &mut order);
        }
        order
    }

    /// Nodes that need a register, as the code computes them. A network that
    /// crosses many blocks needs fewer registers in this order. None if a leaf
    /// has a use behind a store that replaces its cells.
    fn natural(&self) -> Option<Vec<V>> {
        let used = self.used();
        let mut replaced: Vec<Range<usize>> = Vec::new();
        let mut writes = false;
        let mut order = Vec::with_capacity(self.nodes.len());
        for (at, node) in self.nodes.iter().enumerate() {
            if !used[at] || is_leaf(node) {
                continue;
            }
            for &id in node.from.iter().filter(|&&id| id != NONE) {
                let read = self.loaded(self.nodes[id as usize].op);
                if read.is_some_and(|read| replaced.iter().any(|cells| overlap(cells, &read))) {
                    return None;
                }
            }
            match node.op {
                Op::Store(cell) => replaced.push(cell..cell + self.cells()),
                Op::Write(_) => writes = true,
                Op::Fetch(_) if writes => return None,
                _ => {}
            }
            order.push(at as V);
        }
        Some(order)
    }

    /// Whether a store needs each node.
    fn used(&self) -> Vec<bool> {
        let mut used = vec![false; self.nodes.len()];
        for (at, node) in self.nodes.iter().enumerate().rev() {
            if used[at] || matches!(node.op, Op::Store(_) | Op::Write(_)) {
                used[at] = true;
                for &id in node.from.iter().filter(|&&id| id != NONE) {
                    used[id as usize] = true;
                }
            }
        }
        used
    }

    /// Assign registers. None if there are too few.
    pub(super) fn assign(&self, registers: &[u8]) -> Option<Vec<Instruction>> {
        let natural = |kernel: &Self| kernel.assign_in(&kernel.natural()?, registers);
        self.assign_in(&self.schedule(), registers)
            .or_else(|| natural(self))
    }

    /// Assign registers for the nodes in this order.
    fn assign_in(&self, order: &[V], registers: &[u8]) -> Option<Vec<Instruction>> {
        let nodes = &self.nodes;
        let mut uses: Vec<Vec<u32>> = vec![Vec::new(); nodes.len()];
        for (at, &id) in order.iter().enumerate().rev() {
            for &from in nodes[id as usize].from.iter().filter(|&&id| id != NONE) {
                let uses = &mut uses[from as usize];
                if uses.last() != Some(&(at as u32)) {
                    uses.push(at as u32);
                }
            }
        }
        let mut state = Assignment {
            nodes,
            machine: self.machine,
            size: self.size,
            uses,
            place: vec![None; nodes.len()],
            home: vec![None; nodes.len()],
            held: Vec::new(),
            free: registers.iter().rev().copied().collect(),
            code: Vec::with_capacity(nodes.len()),
        };
        for (at, &id) in order.iter().enumerate() {
            let node = &state.commuted(&nodes[id as usize]);
            let from = state.operands(node)?;
            if let Op::Store(cell) = node.op {
                state.store(cell, node.from[0])?;
            }
            state.release(node, at as u32);
            let to = if matches!(node.op, Op::Store(_) | Op::Write(_)) {
                0
            } else {
                let register = state.take_result(node, &from)?;
                state.hold(id, register);
                register
            };
            state.code.push(Instruction {
                op: node.op,
                to,
                from,
            });
        }
        Some(state.code)
    }
}
