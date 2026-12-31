//! Decisions about a packet before its code is emitted: which values are part
//! of the instructions that use them, and in which order the others follow.
use super::*;

/// The second operand of an instruction that shifts it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shifted {
    /// The shift, which has no instruction of its own.
    pub(super) shift: Id,
    pub(super) other: Id,
    pub(super) source: Id,
    pub(super) count: u8,
}

impl Packet {
    fn constant(&self, id: Id) -> Option<u64> {
        match self.steps[id as usize] {
            Step::Value(Value::Constant(value)) => Some(value),
            _ => None,
        }
    }

    /// Flags for a value as a condition, and what they say if it is not zero.
    pub(super) fn condition(&self, id: Id) -> (Flags, Condition) {
        match value_of(&self.steps[id as usize]) {
            Some(Value::Compare(condition, width, a, b)) => {
                return (Flags::Compare(width, a, b), condition);
            }
            Some(Value::Field {
                source,
                lsb,
                bits: 1,
                signed: false,
            }) => return (Flags::Bit(source, lsb), Condition::Ne),
            Some(Value::Binary(Xor, _, bit, one)) if self.constant(one) == Some(1) => {
                if let (flags @ Flags::Bit(..), Condition::Ne) = self.condition(bit) {
                    return (flags, Condition::Eq);
                }
            }
            _ => {}
        }
        (Flags::Zero(id), Condition::Ne)
    }

    /// Whether the machines can test the value without computing it.
    fn is_test(&self, id: Id) -> bool {
        !matches!(self.condition(id).0, Flags::Zero(_))
    }

    /// Results of a selection if a condition holds and if it does not. None if
    /// the selection depends on something else.
    pub(super) fn selected(&self, value: Value, condition: Id) -> Option<(Id, Id)> {
        let Value::Select(own, a, b) = value else {
            return None;
        };
        let ((flags, holds), (other, wanted)) = (self.condition(own), self.condition(condition));
        if flags != other {
            None
        } else if holds == wanted {
            Some((a, b))
        } else {
            (inverted(holds) == Some(wanted)).then_some((b, a))
        }
    }

    /// Operands of an operation that can shift one of them to the left.
    pub(super) fn shifted<M: Machine>(&self, value: Value) -> Option<Shifted> {
        let Value::Binary(op @ (Add | Sub | And | Or | Xor), width, a, b) = value else {
            return None;
        };
        let shift = |id: Id, other: Id| {
            let Value::Binary(Shl, from, source, count) = value_of(&self.steps[id as usize])?
            else {
                return None;
            };
            let count = self.constant(count)?;
            let size = if width == W32 { 32 } else { 64 };
            let fits = (1..size).contains(&count) && (from == width || width == W32);
            // An immediate operand needs no register.
            let immediate =
                (self.constant(other)).is_some_and(|value| M::encodable(op, width, value));
            (fits && !immediate).then_some(Shifted {
                shift: id,
                other,
                source,
                count: count as u8,
            })
        };
        shift(b, a).or_else(|| {
            let commutes = !matches!(op, Sub);
            commutes.then(|| shift(a, b)).flatten()
        })
    }
}

impl<M: Machine> Emission<'_, M> {
    /// Find the values that have no instruction of their own: tests that only
    /// feed branches and selections, and shifts with one use.
    pub(super) fn fold(&mut self) {
        let packet = self.packet;
        let count = packet.steps.len();
        // Uses of each value, and those that only ask whether it is zero.
        let mut uses = vec![0u32; count];
        let mut tests = vec![0u32; count];
        for store in &packet.stores {
            match *store {
                Store::Scalar { host, value, .. } => {
                    uses[host as usize] += 1;
                    uses[value as usize] += 1;
                }
                Store::Line { host, .. } => uses[host as usize] += 1,
                Store::Elements { .. } => {}
            }
        }
        for host in packet.kernels.iter().flat_map(simd::Kernel::hosts) {
            uses[host as usize] += 1;
        }
        for &(_, id) in &packet.registers {
            uses[id as usize] += 1;
        }
        packet.flow.visit(&mut |id, test| {
            let counts = if test { &mut tests } else { &mut uses };
            counts[id as usize] += 1;
        });
        // Every use of a value is behind it.
        for index in (0..count).rev() {
            if !self.live[index] {
                continue;
            }
            self.folded[index] = uses[index] == 0 && packet.is_test(index as Id);
            if self.folded[index]
                && let Some(Value::Binary(Xor, _, bit, _)) = value_of(&packet.steps[index])
            {
                tests[bit as usize] += 1;
                continue;
            }
            operands(&packet.steps[index], |id, test| {
                let counts = if test { &mut tests } else { &mut uses };
                counts[id as usize] += 1;
            });
        }
        if !M::SHIFTED_OPERANDS {
            return;
        }
        for (index, step) in packet.steps.iter().enumerate() {
            if self.live[index]
                && !self.folded[index]
                && let Some(value) = value_of(step)
                && let Some(Shifted { shift, .. }) = packet.shifted::<M>(value)
                && uses[shift as usize] == 1
                && tests[shift as usize] == 0
            {
                self.folded[shift as usize] = true;
            }
        }
    }

    /// Order the steps with code. Values that no exit needs move behind the
    /// last one. From there on nothing needs the old values of the registers
    /// that the packet writes, so they can be computed in these registers.
    pub(super) fn schedule(&mut self) {
        let steps = &self.packet.steps;
        let last = steps.iter().rposition(can_exit);
        let behind = last.map_or(0, |last| last + 1);
        let mut early = vec![false; steps.len()];
        for index in (0..behind).rev() {
            let step = &steps[index];
            early[index] |= !matches!(step, Step::Value(_));
            if early[index] && self.live[index] {
                operands(step, |id, _| early[id as usize] = true);
            }
        }
        let load = last.map_or(Vec::new(), |last| self.end_of_load(last, &early));
        let front = (0..behind).filter(|&index| early[index]);
        let others = (0..steps.len()).filter(|index| !early[*index] && !load.contains(index));
        let order = front.chain(load.iter().copied()).chain(others);
        self.order = order
            .filter(|&index| self.live[index] && !self.folded[index])
            .collect();
        for (rank, &index) in self.order.iter().enumerate() {
            self.rank[index] = rank as u32;
        }
    }

    /// Steps that one load covers besides the translation of its address: the
    /// load itself, and the selection between its result and the old value of
    /// the register, if nothing behind needs that one.
    fn end_of_load(&self, translate: usize, early: &[bool]) -> Vec<usize> {
        let steps = &self.packet.steps;
        let fetch = translate + 1;
        let (Step::Translate { enabled, .. }, Some(Step::Fetch { host, .. })) =
            (&steps[translate], steps.get(fetch))
        else {
            return Vec::new();
        };
        if *host as usize != translate {
            return Vec::new();
        }
        let kept = |index: usize| {
            let value = value_of(&steps[index])?;
            let (loaded, old) = self.packet.selected(value, (*enabled)?)?;
            (loaded as usize == fetch && self.live[index]).then_some((index, old))
        };
        let Some((select, old)) = (fetch + 1..steps.len()).find_map(kept) else {
            return vec![fetch];
        };
        let mut needed = false;
        for (index, step) in steps.iter().enumerate() {
            if self.live[index] && !early[index] && index != select {
                operands(step, |id, _| needed |= id == old);
            }
        }
        let is_old = matches!(steps[old as usize], Step::Value(Value::Home(_)));
        if needed || !is_old {
            vec![fetch]
        } else {
            vec![fetch, select]
        }
    }
}
