//! Host vector registers for the values of a kernel. The code is straight, so
//! the uses of every value are known. A value without operands is computed in
//! front of its first use and can be computed again. Such values leave their
//! registers first, and there is no other way to spill.
use super::{Instruction, Kernel, NONE, Node, Op, V};

struct Assignment<'a> {
    nodes: &'a [Node],
    /// Positions of the uses, the next one last.
    uses: Vec<Vec<u32>>,
    place: Vec<Option<u8>>,
    /// Values in registers.
    held: Vec<V>,
    free: Vec<u8>,
    code: Vec<Instruction>,
}

fn is_leaf(node: &Node) -> bool {
    node.from[0] == NONE
}

impl Assignment<'_> {
    /// Take a register from the leaf that is needed last, if none is free.
    fn take(&mut self, keep: &[V]) -> Option<u8> {
        if let Some(register) = self.free.pop() {
            return Some(register);
        }
        let victim = (0..self.held.len())
            .filter(|&index| {
                let id = self.held[index];
                is_leaf(&self.nodes[id as usize]) && !keep.contains(&id)
            })
            .max_by_key(|&index| self.uses[self.held[index] as usize].last().copied())?;
        let id = self.held.swap_remove(victim);
        self.place[id as usize].take()
    }

    fn hold(&mut self, id: V, register: u8) {
        self.place[id as usize] = Some(register);
        self.held.push(id);
    }

    /// Bring the operands of a node into registers.
    fn operands(&mut self, node: &Node) -> Option<[u8; 3]> {
        let mut registers = [0; 3];
        for (index, &id) in node.from.iter().enumerate() {
            if id == NONE {
                break;
            }
            registers[index] = match self.place[id as usize] {
                Some(register) => register,
                None => {
                    let register = self.take(&node.from)?;
                    self.hold(id, register);
                    self.code.push(Instruction {
                        op: self.nodes[id as usize].op,
                        to: register,
                        from: [0; 3],
                    });
                    register
                }
            };
        }
        Some(registers)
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
}

impl Kernel {
    /// Assign registers. None if there are too few.
    pub(super) fn assign(&self, registers: &[u8]) -> Option<Vec<Instruction>> {
        let nodes = &self.nodes;
        let mut uses: Vec<Vec<u32>> = vec![Vec::new(); nodes.len()];
        for (at, node) in nodes.iter().enumerate().rev() {
            if !matches!(node.op, Op::Store(_)) && uses[at].is_empty() {
                continue;
            }
            for &id in node.from.iter().filter(|&&id| id != NONE) {
                let uses = &mut uses[id as usize];
                if uses.last() != Some(&(at as u32)) {
                    uses.push(at as u32);
                }
            }
        }
        let mut state = Assignment {
            nodes,
            uses,
            place: vec![None; nodes.len()],
            held: Vec::new(),
            free: registers.iter().rev().copied().collect(),
            code: Vec::with_capacity(nodes.len()),
        };
        for (at, node) in nodes.iter().enumerate() {
            let store = matches!(node.op, Op::Store(_));
            if is_leaf(node) || (!store && state.uses[at].is_empty()) {
                continue;
            }
            let from = state.operands(node)?;
            state.release(node, at as u32);
            let to = if store {
                0
            } else {
                let register = state.take(&[])?;
                state.hold(at as V, register);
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
