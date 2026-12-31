//! Register assignment and code of one packet. Guest registers stay in their
//! cells or pinned registers until the commit. Every exit before the commit
//! therefore leaves the state of the packet entry.
use super::super::*;
use super::float::FloatCode;
use super::machine::{Label, Machine, Operand, Phys, Test};
use super::values::{Elements, Id, Lock, Step, Store, Value, effect, inputs, inverted};
use super::{
    EXPECTED, LENT, LENT_MASK, MISS, Need, Probe, RESERVED_BYTES, RESERVED_HOST, SPILL, SPILL_CELLS,
};
use OpWidth::{W32, W64};
use std::collections::HashMap;

pub(super) mod carry;
mod elements;
mod loads;
mod pages;
mod plan;

use carry::{CellCopy, Wanted};
use loads::Forward;
use pages::Search;
use plan::Shifted;

/// Where a packet continues.
#[derive(Clone, Debug)]
pub(super) enum Flow {
    Constant(u32),
    /// An address in a register. The packet compares it with the predicted
    /// ones, which are all in the region.
    Value {
        target: Id,
        predicted: Vec<u32>,
    },
    /// Leave the region, because the packet changed the mode of the processor.
    /// See `RegionExit::Switch`.
    Switch {
        target: Id,
        trap: bool,
    },
    Select(Id, Box<Flow>, Box<Flow>),
}

/// Recorded packet with its architectural results.
#[derive(Clone, Debug)]
pub(super) struct Packet {
    pub(super) steps: Vec<Step>,
    pub(super) stores: Vec<Store>,
    /// New value of each changed register cell.
    pub(super) registers: Vec<(usize, Id)>,
    /// Vector operations behind all steps.
    pub(super) kernels: Vec<simd::Kernel>,
    /// Vector and vector predicate results that the commit copies, as
    /// (register, source) cells.
    pub(super) lines: Vec<(usize, usize)>,
    /// Registers with a vector result that is computed in their lines.
    pub(super) placed: Vec<usize>,
    /// Registers that count shifts of vectors or select lanes, and whether they
    /// select their order.
    pub(super) amounts: Vec<(usize, bool)>,
    pub(super) flow: Flow,
    pub(super) lock: Option<Lock>,
    /// The vCPU can do the accesses of the packet (`LENT`).
    pub(super) single: bool,
}

impl Flow {
    /// Whether the region can end in another mode of the processor.
    pub(super) fn switches(&self) -> bool {
        match self {
            Self::Constant(_) | Self::Value { .. } => false,
            Self::Switch { .. } => true,
            Self::Select(_, first, second) => first.switches() || second.switches(),
        }
    }
}

impl Packet {
    /// End a native reservation if one of the stores touches its bytes. The
    /// vCPU executes the packet if that depends on byte enables.
    pub(super) fn guard_reservation(&mut self) {
        fn push(steps: &mut Vec<Step>, step: Step) -> Id {
            steps.push(step);
            steps.len() as Id - 1
        }
        let steps = &mut self.steps;
        if self.lock.is_some() || self.stores.is_empty() {
            return;
        }
        let reserved = push(steps, Step::Value(Value::Home(RESERVED_HOST)));
        let zero = push(steps, Step::Value(Value::Constant(0)));
        let mut kept = reserved;
        for store in &self.stores {
            let (host, enabled, bytes, masked) = match *store {
                Store::Scalar {
                    host,
                    enabled,
                    bytes,
                    ..
                } => (host, enabled, bytes, false),
                Store::Line {
                    host,
                    enabled,
                    mask,
                    ..
                } => (host, enabled, 128, mask.is_some()),
                Store::Elements { .. } => {
                    push(steps, Step::Guard(reserved));
                    continue;
                }
            };
            // The distance from the first range to the second one is below
            // the length of the first one if they overlap.
            let count = push(steps, Step::Value(Value::Home(RESERVED_BYTES)));
            let bytes = push(steps, Step::Value(Value::Constant(bytes.into())));
            for (from, to, length) in [(host, reserved, bytes), (reserved, host, count)] {
                let distance = push(steps, Step::Value(Value::Binary(Sub, W64, to, from)));
                let overlap = Value::Compare(Condition::Ult, W64, distance, length);
                let mut overlap = push(steps, Step::Value(overlap));
                if let Some(enabled) = enabled {
                    // Host address zero stands for a disabled access.
                    let both = Value::Binary(And, W32, overlap, enabled);
                    overlap = push(steps, Step::Value(both));
                }
                if masked {
                    push(steps, Step::Guard(overlap));
                } else {
                    kept = push(steps, Step::Value(Value::Select(overlap, zero, kept)));
                }
            }
        }
        if kept != reserved {
            self.registers.push((RESERVED_HOST, kept));
        }
    }

    /// Which steps have an effect or a value that something needs.
    pub(super) fn live(&self) -> Vec<bool> {
        let mut live = vec![false; self.steps.len()];
        let mut pending: Vec<Id> = Vec::new();
        for (index, step) in self.steps.iter().enumerate() {
            if effect(step) {
                live[index] = true;
                operands(step, |id, _| pending.push(id));
            }
        }
        for store in &self.stores {
            match *store {
                Store::Scalar { host, value, .. } => pending.extend([host, value]),
                Store::Line { host, .. } => pending.push(host),
                Store::Elements { .. } => {}
            }
        }
        pending.extend(self.kernels.iter().flat_map(simd::Kernel::hosts));
        pending.extend(self.registers.iter().map(|&(_, id)| id));
        self.flow.visit(&mut |id, _| pending.push(id));
        while let Some(id) = pending.pop() {
            if !std::mem::replace(&mut live[id as usize], true) {
                operands(&self.steps[id as usize], |id, _| pending.push(id));
            }
        }
        live
    }

    pub(super) fn loops(&self) -> usize {
        let is_loop = |step: &&Step| matches!(step, Step::Loop { .. });
        self.steps.iter().filter(is_loop).count()
    }

    /// Elements of its gather or scatter.
    pub(super) fn elements(&self) -> Option<Elements> {
        self.steps.iter().find_map(|step| match step {
            Step::Gather { elements, .. } | Step::Locate(elements) => Some(*elements),
            _ => None,
        })
    }
}

/// Whether the step can leave the packet.
pub(super) fn can_exit(step: &Step) -> bool {
    match step {
        Step::Translate { stream, .. } => stream.is_none_or(|stream| stream.known.is_none()),
        Step::Guard(_)
        | Step::Exclude(_)
        | Step::Confine { .. }
        | Step::Gather { .. }
        | Step::Locate(_) => true,
        _ => false,
    }
}

/// Code that a packet only reaches when it leaves the region early, or for a
/// special number.
pub(super) enum Cold {
    /// The address is in a register that the stub saves for the vCPU.
    Miss {
        label: Label,
        address: Phys,
        need: Need,
        /// See `super::Miss`.
        first: bool,
    },
    Bail {
        label: Label,
    },
    Search(Search),
    Forward(Forward),
    /// Rest of an operation, which returns to its packet.
    Float(FloatCode),
}

/// Where an exit of a packet continues instead of leaving the region.
#[derive(Clone, Copy)]
pub(super) enum Rescue {
    Nowhere,
    /// The same packet in the loop itself takes the exits that do not name an
    /// access.
    Packet(Label),
    /// The loop takes all exits of the check in front of it.
    Loop(Label),
}

/// Destinations outside of the packet.
pub(super) trait Links {
    fn destination<M: Machine>(&mut self, machine: &mut M, pc: u32) -> Label;
    /// Leave for the address in the NEXT_PC cell.
    fn leave<M: Machine>(&mut self, machine: &mut M);
    /// The same in another mode of the processor, without a link.
    fn switch<M: Machine>(&mut self, machine: &mut M, trap: bool);
}

/// Condition of a branch.
enum Decision {
    Flags(Condition),
    Test(Test),
    /// The host flags hold the condition from the last step to the branch.
    Held,
}

/// What the condition flags of the host describe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Flags {
    /// The value compared with zero.
    Zero(Id),
    Bit(Id, u8),
    Compare(OpWidth, Id, Id),
}

/// Use of the host flags for the branch of the packet. Only the first one can
/// use them, because the tests of the others change them.
struct Hold {
    free: bool,
    condition: Option<Id>,
}

enum Prepared {
    Constant(u32),
    Value(Phys, Vec<u32>),
    Switch(Phys, bool),
    Select(Decision, Box<Prepared>, Box<Prepared>),
}

pub(super) struct Emission<'a, M: Machine> {
    machine: &'a mut M,
    packet: &'a Packet,
    /// Packets from this one to the end of its block, which the block has
    /// already taken from the budget.
    charged: u32,
    pins: &'a HashMap<usize, Phys>,
    /// Remaining positions that use each value.
    uses: Vec<Vec<u32>>,
    live: Vec<bool>,
    /// Values that are part of the instructions that use them.
    folded: Vec<bool>,
    /// Steps with code of their own in the order of this code, and the place
    /// of each one in it.
    order: Vec<usize>,
    rank: Vec<u32>,
    /// Pinned register that receives the value at its definition.
    direct: Vec<Option<Phys>>,
    register: Vec<Option<Phys>>,
    slot: Vec<Option<usize>>,
    holder: [Option<Id>; 32],
    /// Cells with a copy in a register that no value of the packet has.
    copies: [Option<usize>; 32],
    wanted: &'a Wanted,
    locked: u32,
    position: u32,
    /// The last value of each spill cell in use.
    spilled: Vec<Id>,
    flags: Option<Flags>,
    /// The condition of `Decision::Held`.
    held: Condition,
    /// No later step of the packet is a `Step::Exclude`.
    exclusive: bool,
    pub(super) rescue: Rescue,
    pub(super) cold: Vec<Cold>,
    /// The function of the region that calls `system::request`, if a packet
    /// needs it.
    pub(super) request: Option<Label>,
}

fn value_of(step: &Step) -> Option<Value> {
    match step {
        Step::Value(value) => Some(*value),
        _ => None,
    }
}

impl Flow {
    fn visit(&self, visit: &mut impl FnMut(Id, bool)) {
        match self {
            Flow::Constant(_) => {}
            Flow::Value { target, .. } | Flow::Switch { target, .. } => visit(*target, false),
            Flow::Select(condition, a, b) => {
                visit(*condition, true);
                a.visit(visit);
                b.visit(visit);
            }
        }
    }
}

/// Visit the inputs of a step. The flag marks a use as a condition.
fn operands(step: &Step, mut visit: impl FnMut(Id, bool)) {
    match *step {
        Step::Value(Value::Select(condition, a, b)) => {
            visit(condition, true);
            visit(a, false);
            visit(b, false);
        }
        Step::Guard(condition) | Step::Exclude(condition) => visit(condition, true),
        Step::Confine {
            outside, address, ..
        } => {
            visit(outside, true);
            visit(address, false);
        }
        Step::Translate {
            address,
            enabled,
            stream,
            ..
        } => {
            visit(address, false);
            if let Some(distance) = stream.and_then(|stream| stream.known) {
                visit(distance, false);
            }
            if let Some(enabled) = enabled {
                visit(enabled, true);
            }
        }
        // A disabled access has host address zero.
        Step::Fetch { host, .. } | Step::FetchLine { host, .. } => visit(host, false),
        _ => inputs(step, |id| visit(id, false)),
    }
}

impl<'a, M: Machine> Emission<'a, M> {
    pub(super) fn new(
        machine: &'a mut M,
        packet: &'a Packet,
        charged: u32,
        pins: &'a HashMap<usize, Phys>,
        copies: &[CellCopy],
        wanted: &'a Wanted,
    ) -> Self {
        let count = packet.steps.len();
        let mut this = Self {
            machine,
            packet,
            charged,
            pins,
            uses: vec![Vec::new(); count],
            live: packet.live(),
            folded: vec![false; count],
            order: Vec::new(),
            rank: vec![0; count],
            direct: vec![None; count],
            register: vec![None; count],
            slot: vec![None; count],
            holder: [None; 32],
            copies: [None; 32],
            wanted,
            locked: 0,
            position: 0,
            spilled: Vec::new(),
            flags: None,
            held: Condition::Ne,
            exclusive: false,
            rescue: Rescue::Nowhere,
            cold: Vec::new(),
            request: None,
        };
        this.fold();
        this.schedule();
        this.note_uses();
        this.choose_direct();
        this.receive(copies);
        this
    }

    fn commit_position(&self) -> u32 {
        (self.packet.steps.len() + self.packet.stores.len()) as u32
    }

    fn note_uses(&mut self) {
        let packet = self.packet;
        for rank in 0..self.order.len() {
            let step = &packet.steps[self.order[rank]];
            operands(step, |id, _| self.note(id, rank as u32));
        }
        for host in packet.kernels.iter().flat_map(simd::Kernel::hosts) {
            self.note(host, packet.steps.len() as u32);
        }
        for (index, store) in packet.stores.iter().enumerate() {
            let position = (packet.steps.len() + index) as u32;
            match *store {
                Store::Scalar { host, value, .. } => {
                    self.note(host, position);
                    self.note(value, position);
                }
                Store::Line { host, .. } => self.note(host, position),
                Store::Elements { .. } => {}
            }
        }
        let commit = self.commit_position();
        for &(_, id) in &packet.registers {
            self.note(id, commit);
        }
        packet.flow.visit(&mut |id, _| self.note(id, commit + 1));
    }

    /// Record a use, or the uses of the operands of a folded value.
    fn note(&mut self, id: Id, position: u32) {
        if self.folded[id as usize] {
            let step = &self.packet.steps[id as usize];
            operands(step, |operand, _| self.note(operand, position));
        } else {
            let uses = &mut self.uses[id as usize];
            if uses.last() != Some(&position) {
                uses.push(position);
            }
        }
    }

    /// Compute a result in the pinned register itself if the old register
    /// value is not needed any more and no early exit follows.
    fn choose_direct(&mut self) {
        let packet = self.packet;
        let exits = |&index: &usize| can_exit(&packet.steps[index]);
        let last = self.order.iter().rposition(exits);
        let first = last.map_or(0, |last| last + 1);
        for &(cell, id) in &packet.registers {
            let index = id as usize;
            let Some(&pin) = self.pins.get(&cell) else {
                continue;
            };
            let computed = match &packet.steps[index] {
                Step::Value(Value::Constant(_) | Value::Home(_)) => false,
                Step::Value(_) | Step::Fetch { .. } | Step::Row { .. } | Step::Cell(_) => true,
                Step::Forward { .. } | Step::Float { .. } | Step::Request { .. } => true,
                _ => false,
            };
            let rank = self.rank[index];
            if !computed || (rank as usize) < first || self.direct[index].is_some() {
                continue;
            }
            let old_needed = packet.steps.iter().enumerate().any(|(old, step)| {
                matches!(step, Step::Value(Value::Home(home)) if *home == cell)
                    && self.uses[old].last().is_some_and(|&last| last > rank)
            });
            if !old_needed {
                self.direct[index] = Some(pin);
            }
        }
    }

    fn next_use(&self, id: Id, after: u32) -> Option<u32> {
        self.uses[id as usize]
            .iter()
            .copied()
            .find(|&position| position >= after)
    }

    fn rematerializable(&self, id: Id) -> bool {
        matches!(
            self.packet.steps[id as usize],
            Step::Value(Value::Constant(_) | Value::Home(_))
        )
    }

    /// Give the value a spill cell, which can be the one of a value without
    /// further uses.
    fn spill_slot(&mut self, id: Id) -> Option<usize> {
        let dead = |&owner: &Id| self.next_use(owner, self.position).is_none();
        let index = match self.spilled.iter().position(dead) {
            Some(index) => {
                let owner = std::mem::replace(&mut self.spilled[index], id);
                self.slot[owner as usize] = None;
                index
            }
            None if self.spilled.len() == SPILL_CELLS => return None,
            None => {
                self.spilled.push(id);
                self.spilled.len() - 1
            }
        };
        self.slot[id as usize] = Some(SPILL + index);
        Some(SPILL + index)
    }

    /// Empty a temporary register and keep a copy of a value that is live.
    fn evict(&mut self, register: Phys, from: u32) -> Option<()> {
        self.copies[usize::from(register)] = None;
        let Some(id) = self.holder[usize::from(register)].take() else {
            return Some(());
        };
        self.register[id as usize] = None;
        if self.next_use(id, from).is_some()
            && !self.rematerializable(id)
            && self.slot[id as usize].is_none()
        {
            let slot = self.spill_slot(id)?;
            self.machine.store_cell(slot, register);
        }
        Some(())
    }

    /// Take a temporary register. `reuse` allows the register of an operand
    /// that has its last use in this step.
    fn take(&mut self, reuse: bool) -> Option<Phys> {
        let mut best: Option<(u32, Phys)> = None;
        for &register in M::TEMPORARIES {
            let locked = self.locked & 1 << register != 0;
            let distance = match self.holder[usize::from(register)] {
                None if locked => continue,
                None => self.idle_until(register),
                Some(id) if locked => {
                    if !reuse || self.next_use(id, self.position + 1).is_some() {
                        continue;
                    }
                    self.idle_until(register)
                }
                // The current step may still have to fetch this operand.
                Some(id) => self
                    .next_use(id, self.position)
                    .unwrap_or_else(|| self.idle_until(register)),
            };
            if best.is_none_or(|(other, _)| distance > other) {
                best = Some((distance, register));
            }
        }
        let (_, register) = best?;
        let locked = self.locked & 1 << register != 0;
        self.evict(register, self.position + u32::from(locked))?;
        Some(register)
    }

    /// Bring a value into a register for the current step.
    fn get(&mut self, id: Id) -> Option<Phys> {
        let index = id as usize;
        let value = value_of(&self.packet.steps[index]);
        if let Some(Value::Home(cell)) = value
            && let Some(&pin) = self.pins.get(&cell)
        {
            return Some(pin);
        }
        if let Some(register) = self.register[index] {
            if (register as usize) < 32 {
                self.locked |= 1 << register;
            }
            return Some(register);
        }
        let register = self.take(false)?;
        match value {
            Some(Value::Constant(value)) => self.machine.constant(register, value),
            Some(Value::Home(cell)) if self.slot[index].is_none() => {
                self.machine.load_cell(register, cell)
            }
            _ => self.machine.load_cell(register, self.slot[index]?),
        }
        self.holder[usize::from(register)] = Some(id);
        self.register[index] = Some(register);
        self.locked |= 1 << register;
        Some(register)
    }

    /// Register for the result of the current step.
    fn define(&mut self, id: Id, reuse: bool) -> Option<Phys> {
        if let Some(pin) = self.direct[id as usize] {
            self.register[id as usize] = Some(pin);
            return Some(pin);
        }
        let register = self.take(reuse)?;
        self.holder[usize::from(register)] = Some(id);
        self.register[id as usize] = Some(register);
        self.locked |= 1 << register;
        Some(register)
    }

    fn constant(&self, id: Id) -> Option<u64> {
        match value_of(&self.packet.steps[id as usize]) {
            Some(Value::Constant(value)) => Some(value),
            _ => None,
        }
    }

    /// The value in a register that nothing changes, which is the zero
    /// register of the machine for zero.
    fn source(&mut self, id: Id) -> Option<Phys> {
        match (self.constant(id), M::ZERO) {
            (Some(0), Some(zero)) => Some(zero),
            _ => self.get(id),
        }
    }

    fn compare(&mut self, condition: Condition, width: OpWidth, a: Id, b: Id) -> Option<Test> {
        let a = self.get(a)?;
        let b = match self.constant(b) {
            Some(value) => Operand::Constant(value),
            None => Operand::Register(self.get(b)?),
        };
        Some(Test::Compare(condition, width, a, b))
    }

    /// Bring the operands of a condition into registers.
    fn test(&mut self, id: Id) -> Option<Test> {
        if !self.folded[id as usize] {
            return Some(Test::NotZero(self.get(id)?));
        }
        match value_of(&self.packet.steps[id as usize])? {
            Value::Compare(condition, width, a, b) => self.compare(condition, width, a, b),
            Value::Field { source, lsb, .. } => Some(Test::Bit(self.get(source)?, lsb)),
            Value::Binary(Xor, _, bit, _) => self.test(bit)?.negated(),
            _ => None,
        }
    }

    /// Flags for a condition, and the condition that they have if it holds.
    /// A value with a register can be tested for zero, but the flags that it
    /// was computed from are as good.
    fn flags_of(&self, id: Id) -> (Flags, Condition) {
        let (flags, condition) = self.packet.condition(id);
        if self.folded[id as usize] || self.flags == Some(flags) {
            (flags, condition)
        } else {
            (Flags::Zero(id), Condition::Ne)
        }
    }

    /// Set the host flags for a condition, unless they are already.
    fn set_flags(&mut self, id: Id) -> Option<Condition> {
        let (flags, condition) = self.flags_of(id);
        if self.flags != Some(flags) {
            let test = self.test(id)?;
            self.machine.set_flags(test);
            self.flags = Some(flags);
        }
        Some(condition)
    }

    /// Prepare a branch that follows without a change of the flags.
    fn decide(&mut self, id: Id) -> Option<Decision> {
        let (flags, _) = self.flags_of(id);
        let compare = matches!(flags, Flags::Compare(..));
        Some(if compare || self.flags == Some(flags) {
            Decision::Flags(self.set_flags(id)?)
        } else {
            Decision::Test(self.test(id)?)
        })
    }

    /// Whether the flags stay behind the code of a step.
    fn keeps_flags(step: &Step) -> bool {
        match step {
            Step::Value(
                Value::Constant(_) | Value::Home(_) | Value::Compare(..) | Value::Select(..),
            ) => true,
            Step::Value(_) | Step::Row { .. } => M::KEEPS_FLAGS,
            Step::Cell(_) | Step::Put(..) | Step::Fetch { enabled: None, .. } => true,
            // `jump_if` notes the change.
            Step::Guard(_) | Step::Exclude(_) | Step::Confine { .. } => true,
            _ => false,
        }
    }

    fn binary(&mut self, id: Id, value: Value) -> Option<()> {
        let Value::Binary(op, width, a, b) = value else {
            return None;
        };
        let shifted = self.packet.shifted::<M>(value);
        let (a, b) = match (shifted, self.constant(b)) {
            (Some(shifted), _) if self.folded[shifted.shift as usize] => {
                let a = self.source(shifted.other)?;
                let b = self.get(shifted.source)?;
                (a, Operand::Shifted(b, shifted.count))
            }
            (_, Some(value)) if M::encodable(op, width, value) => {
                (self.get(a)?, Operand::Constant(value))
            }
            _ => (self.source(a)?, Operand::Register(self.source(b)?)),
        };
        let dst = self.define(id, true)?;
        self.machine.binary(op, width, dst, a, b);
        Some(())
    }

    fn value(&mut self, id: Id, value: Value) -> Option<()> {
        match value {
            Value::Constant(_) | Value::Home(_) => {}
            Value::Budget => {
                let dst = self.define(id, false)?;
                self.machine.budget(dst, self.charged);
            }
            Value::Binary(..) => self.binary(id, value)?,
            Value::Compare(condition, width, a, b) => {
                let flags = Flags::Compare(width, a, b);
                if self.flags != Some(flags) {
                    let test = self.compare(condition, width, a, b)?;
                    self.machine.set_flags(test);
                    self.flags = Some(flags);
                }
                let dst = self.define(id, true)?;
                self.machine.truth(dst, condition);
            }
            Value::Select(condition, a, b) => {
                let condition = self.set_flags(condition)?;
                let (a, b) = (self.source(a)?, self.source(b)?);
                let dst = self.define(id, true)?;
                self.machine.select(dst, condition, a, b);
            }
            Value::CountZeros(leading, width, a) => {
                let a = self.get(a)?;
                let dst = self.define(id, true)?;
                self.machine.count_zeros(dst, leading, width, a);
            }
            Value::ByteReverse(width, a) => {
                let a = self.get(a)?;
                let dst = self.define(id, true)?;
                self.machine.byte_reverse(dst, width, a);
            }
            Value::BitReverse(width, a) => {
                let a = self.get(a)?;
                let dst = self.define(id, true)?;
                self.machine.bit_reverse(dst, width, a);
            }
            Value::Field {
                source,
                lsb,
                bits,
                signed,
            } => {
                let a = self.get(source)?;
                let dst = self.define(id, true)?;
                self.machine.field(dst, a, lsb, bits, signed);
            }
        }
        Some(())
    }

    /// Where the packet leaves because of the access of this step.
    fn miss(&mut self, address: Phys, need: Need) -> Label {
        if let Rescue::Loop(label) = self.rescue {
            return label;
        }
        let label = self.machine.label();
        self.cold.push(Cold::Miss {
            label,
            address,
            need,
            first: self.exclusive,
        });
        label
    }

    /// Where the packet leaves for another reason.
    fn bail(&mut self) -> Label {
        if let Rescue::Loop(label) | Rescue::Packet(label) = self.rescue {
            return label;
        }
        let label = self.machine.label();
        self.cold.push(Cold::Bail { label });
        label
    }

    fn step(&mut self, id: Id, step: &Step) -> Option<()> {
        match *step {
            Step::Value(value) => self.value(id, value)?,
            Step::Cell(cell) => {
                let dst = self.define(id, true)?;
                self.machine.load_cell(dst, cell);
            }
            Step::Row { base, mask, index } => {
                let index = self.get(index)?;
                let dst = self.define(id, true)?;
                self.machine.row(dst, base, mask, index);
            }
            Step::Put(cell, value) => {
                let value = self.source(value)?;
                self.machine.store_cell(cell, value);
            }
            Step::Loop { ref body, count } => {
                for &register in M::LOOP_REGISTERS {
                    self.evict(register, self.position)?;
                }
                self.machine.replay(body, count)?;
            }
            Step::Vectors(ref kernel) => self.machine.vectors(kernel, &[])?,
            Step::CopyLine { to, from } => self.machine.copy_line(to, from),
            Step::Fence => self.machine.fence(),
            Step::Float {
                op,
                operands: [a, b, c],
                status,
            } => {
                let operands = [self.get(a)?, self.get(b)?, self.get(c)?];
                let status = match status {
                    Some(status) => Some(self.get(status)?),
                    None => None,
                };
                let dst = self.define(id, true)?;
                let code = FloatCode {
                    op,
                    operands,
                    status,
                    special: self.machine.label(),
                    slow: self.machine.label(),
                    done: self.machine.label(),
                };
                self.machine.float(dst, &code);
                self.cold.push(Cold::Float(code));
            }
            Step::Request {
                number,
                operands: [a, b],
            } => {
                let operands = [self.get(a)?, self.get(b)?];
                let dst = self.define(id, true)?;
                let function = *self.request.get_or_insert_with(|| self.machine.label());
                self.machine.request(dst, number, operands, function);
            }
            Step::Guard(condition) | Step::Exclude(condition) => {
                let decision = self.decide(condition)?;
                let label = self.bail();
                self.jump_if(&decision, true, label);
            }
            Step::Translate {
                address,
                enabled,
                probe,
                stream,
            } => {
                let decision = match enabled {
                    Some(enabled) => Some(self.decide(enabled)?),
                    None => None,
                };
                let address = self.get(address)?;
                let known = self.known_page(stream)?;
                let dst = self.define(id, false)?;
                let skip = self.machine.label();
                if let Some(decision) = decision {
                    self.machine.constant(dst, 0);
                    self.jump_if(&decision, false, skip);
                }
                if self.packet.single {
                    let search = self.machine.label();
                    let miss = self.miss(address, Need::Page(probe));
                    self.machine.load_cell(dst, LENT + usize::from(probe.slot));
                    self.machine.jump_if(Test::NotZero(dst), false, search);
                    let expected = Operand::Constant(EXPECTED);
                    let exit = Test::Compare(Condition::Eq, W64, dst, expected);
                    self.machine.jump_if(exit, true, miss);
                    self.machine.jump(skip);
                    self.machine.bind(search);
                }
                let distance = match known {
                    Some(distance) => distance,
                    None => self.page(dst, address, probe, stream),
                };
                // The check in front of a loop only finds pages.
                if !self.uses[id as usize].is_empty() {
                    self.machine.host_address(dst, address, distance);
                }
                self.machine.bind(skip);
            }
            Step::Fetch {
                host,
                enabled,
                bytes,
            } => {
                let host = self.get(host)?;
                let dst = self.define(id, true)?;
                self.machine.fetch(dst, host, bytes, enabled.is_some());
            }
            Step::Forward { .. } => self.forward(id, step)?,
            Step::FetchLine { host, enabled, to } => {
                let host = self.get(host)?;
                self.machine.fetch_line(host, to, enabled.is_some());
            }
            Step::Confine {
                outside,
                address,
                scatter,
            } => {
                let decision = self.decide(outside)?;
                let address = self.get(address)?;
                let label = self.miss(address, Need::Range { scatter });
                self.jump_if(&decision, true, label);
            }
            Step::Gather { ref elements, to } => self.gather(elements, to)?,
            Step::Locate(ref elements) => self.locate(elements)?,
        }
        Some(())
    }

    /// Keep a condition in registers that the commit does not change.
    fn stable(&mut self, register: Phys) -> Option<Phys> {
        if M::TEMPORARIES.contains(&register) {
            return Some(register);
        }
        // A value that was computed in the pinned register stays there.
        let changed = self.packet.registers.iter().any(|&(cell, id)| {
            self.pins.get(&cell) == Some(&register) && self.location(id) != Some(register)
        });
        if !changed {
            return Some(register);
        }
        let copy = self.take(false)?;
        self.locked |= 1 << copy;
        self.machine.copy(copy, register);
        Some(copy)
    }

    fn prepare(&mut self, flow: &Flow, hold: &mut Hold) -> Option<Prepared> {
        let first = std::mem::take(&mut hold.free);
        Some(match flow {
            Flow::Constant(pc) => Prepared::Constant(*pc),
            Flow::Value { target, predicted } => {
                let register = self.get(*target)?;
                Prepared::Value(self.stable(register)?, predicted.clone())
            }
            Flow::Switch { target, trap } => {
                let register = self.get(*target)?;
                Prepared::Switch(self.stable(register)?, *trap)
            }
            Flow::Select(condition, a, b) => {
                let before = self.locked;
                let (flags, _) = self.flags_of(*condition);
                let current = self.flags == Some(flags);
                let decision = if first && (current || matches!(flags, Flags::Compare(..))) {
                    if !current {
                        self.test(*condition)?;
                    }
                    hold.condition = Some(*condition);
                    Decision::Held
                } else {
                    Decision::Test(match self.test(*condition)? {
                        Test::NotZero(register) => Test::NotZero(self.stable(register)?),
                        Test::Zero(register) => Test::Zero(self.stable(register)?),
                        Test::Bit(register, bit) => Test::Bit(self.stable(register)?, bit),
                        Test::ClearBit(register, bit) => {
                            Test::ClearBit(self.stable(register)?, bit)
                        }
                        Test::Compare(..) => {
                            let dst = self.take(false)?;
                            let condition = self.set_flags(*condition)?;
                            self.machine.truth(dst, condition);
                            // The operands are not needed any more. A store
                            // at the end of two loops needs their registers.
                            self.locked = before | 1 << dst;
                            Test::NotZero(dst)
                        }
                    })
                };
                let a = self.prepare(a, hold)?;
                let b = self.prepare(b, hold)?;
                Prepared::Select(decision, Box::new(a), Box::new(b))
            }
        })
    }

    /// Emit the whole packet. `next` is the address of the packet whose code
    /// follows directly. None if the packet exceeds a limit of the region.
    pub(super) fn emit(&mut self, links: &mut impl Links, next: Option<u32>) -> Option<()> {
        let packet = self.packet;
        let order = std::mem::take(&mut self.order);
        let excludes = |step: &Step| matches!(step, Step::Exclude(_));
        let last_exclusion = packet.steps.iter().rposition(excludes);
        let mut rank = 0;
        while let Some(&index) = order.get(rank) {
            let step = &packet.steps[index];
            self.exclusive = last_exclusion.is_none_or(|last| last < index);
            self.position = rank as u32;
            self.locked = 0;
            if let Some(load) = self.find_load(&order[rank..]) {
                self.load(&load)?;
                rank += load.steps;
                continue;
            }
            self.step(index as Id, step)?;
            if !Self::keeps_flags(step) {
                self.flags = None;
            }
            rank += 1;
        }
        self.position = packet.steps.len() as u32;
        for kernel in &packet.kernels {
            self.locked = 0;
            let mut hosts: Vec<(Id, Phys)> = Vec::new();
            for host in kernel.hosts() {
                if hosts.iter().all(|&(known, _)| known != host) {
                    hosts.push((host, self.get(host)?));
                }
            }
            self.machine.vectors(kernel, &hosts)?;
            self.flags = None;
        }

        // Evaluate the branch from entry values. Its registers stay locked
        // until the branch itself.
        self.locked = 0;
        let keep_flags = packet.stores.iter().all(|store| match store {
            Store::Scalar { enabled, .. } => enabled.is_none() || M::KEEPS_FLAGS,
            Store::Line { enabled, mask, .. } => {
                mask.is_none() && (enabled.is_none() || M::KEEPS_FLAGS)
            }
            Store::Elements { .. } => false,
        });
        let mut hold = Hold {
            free: keep_flags,
            condition: None,
        };
        let prepared = self.prepare(&packet.flow, &mut hold)?;
        if let Some(condition) = hold.condition {
            self.held = self.set_flags(condition)?;
        }
        let branch = self.locked;

        for (index, store) in packet.stores.iter().enumerate() {
            self.position = (packet.steps.len() + index) as u32;
            self.locked = branch;
            match *store {
                Store::Scalar {
                    host,
                    value,
                    enabled,
                    bytes,
                    release,
                } => {
                    let host = self.get(host)?;
                    let value = self.source(value)?;
                    if release {
                        self.machine.fence();
                    }
                    self.machine.store(host, value, bytes, enabled.is_some());
                }
                Store::Line {
                    host,
                    from,
                    mask,
                    enabled,
                } => {
                    let host = self.get(host)?;
                    self.machine.store_line(host, from, mask, enabled.is_some());
                    if let Some(mask) = mask.filter(|_| packet.single) {
                        self.machine.copy_line(LENT_MASK, mask);
                    }
                }
                Store::Elements { ref elements, from } => self.scatter(elements, from)?,
            }
        }
        for &(to, from) in &packet.lines {
            self.machine.copy_line(to, from);
        }
        self.position = self.commit_position();
        self.commit()?;
        self.transfer(&prepared, links, next);
        Some(())
    }

    fn commit(&mut self) -> Option<()> {
        let packet = self.packet;
        let written = |cell: usize| packet.registers.iter().any(|&(to, _)| to == cell);
        // Save entry values of register cells that this commit overwrites.
        for &(_, id) in &packet.registers {
            if let Some(Value::Home(cell)) = value_of(&packet.steps[id as usize])
                && !self.pins.contains_key(&cell)
                && self.register[id as usize].is_none()
                && self.slot[id as usize].is_none()
                && written(cell)
            {
                let slot = self.spill_slot(id)?;
                self.machine.load_cell(M::SCRATCH, cell);
                self.machine.store_cell(slot, M::SCRATCH);
            }
        }
        for &(cell, id) in &packet.registers {
            if self.pins.contains_key(&cell) {
                continue;
            }
            let source = match (self.location(id), self.constant(id), M::ZERO) {
                (Some(register), _, _) => register,
                (None, Some(0), Some(zero)) => zero,
                _ => {
                    self.fill(M::SCRATCH, id)?;
                    M::SCRATCH
                }
            };
            self.machine.store_cell(cell, source);
        }

        // Parallel assignment of the pinned registers.
        let mut moves = Vec::new();
        let mut fills = Vec::new();
        for &(cell, id) in &packet.registers {
            let Some(&pin) = self.pins.get(&cell) else {
                continue;
            };
            match self.location(id) {
                Some(source) if source == pin => {}
                Some(source) => moves.push((pin, source)),
                None => fills.push((pin, id)),
            }
        }
        carry::assign(self.machine, moves);
        for (pin, id) in fills {
            self.fill(pin, id)?;
        }
        Some(())
    }

    fn location(&self, id: Id) -> Option<Phys> {
        if let Some(Value::Home(cell)) = value_of(&self.packet.steps[id as usize])
            && let Some(&pin) = self.pins.get(&cell)
        {
            return Some(pin);
        }
        self.register[id as usize]
    }

    fn fill(&mut self, register: Phys, id: Id) -> Option<()> {
        let index = id as usize;
        match (value_of(&self.packet.steps[index]), self.slot[index]) {
            (Some(Value::Constant(value)), _) => self.machine.constant(register, value),
            (_, Some(slot)) => self.machine.load_cell(register, slot),
            (Some(Value::Home(cell)), None) => self.machine.load_cell(register, cell),
            _ => return None,
        }
        Some(())
    }

    fn jump_if(&mut self, condition: &Decision, sense: bool, label: Label) {
        match *condition {
            Decision::Flags(condition) => self.machine.jump_flags(condition, sense, label),
            Decision::Held => self.machine.jump_flags(self.held, sense, label),
            Decision::Test(test) => {
                self.machine.jump_if(test, sense, label);
                if !M::KEEPS_FLAGS {
                    self.flags = None;
                }
            }
        }
    }

    fn transfer(&mut self, flow: &Prepared, links: &mut impl Links, next: Option<u32>) {
        match flow {
            Prepared::Constant(pc) => {
                if Some(*pc) != next {
                    let label = links.destination(self.machine, *pc);
                    self.machine.jump(label);
                }
            }
            Prepared::Value(register, predicted) => {
                for &pc in predicted {
                    let label = links.destination(self.machine, pc);
                    let test =
                        Test::Compare(Condition::Eq, W32, *register, Operand::Constant(pc.into()));
                    self.machine.jump_if(test, true, label);
                }
                self.machine.store_cell(NEXT_PC, *register);
                links.leave(self.machine);
            }
            Prepared::Switch(register, trap) => {
                self.machine.store_cell(NEXT_PC, *register);
                links.switch(self.machine, *trap);
            }
            Prepared::Select(condition, a, b) => match (&**a, &**b) {
                (Prepared::Constant(taken), other) if Some(*taken) != next => {
                    let label = links.destination(self.machine, *taken);
                    self.jump_if(condition, true, label);
                    self.transfer(other, links, next);
                }
                (other, Prepared::Constant(taken)) => {
                    let label = links.destination(self.machine, *taken);
                    self.jump_if(condition, false, label);
                    self.transfer(other, links, next);
                }
                // The code of the next packet follows the other way out.
                (Prepared::Constant(_), other) => {
                    let label = self.machine.label();
                    self.jump_if(condition, true, label);
                    self.transfer(other, links, None);
                    self.machine.bind(label);
                }
                (first, second) => {
                    let label = self.machine.label();
                    self.jump_if(condition, false, label);
                    self.transfer(first, links, None);
                    self.machine.bind(label);
                    self.transfer(second, links, next);
                }
            },
        }
    }
}

/// Emit code that is not part of the usual path. An exit continues at
/// `epilogue` with the number of its cause. `function` is the one that all
/// floating point operations of the region call.
pub(super) fn cold<M: Machine>(
    machine: &mut M,
    stub: Cold,
    epilogue: Label,
    function: &mut Option<Label>,
    mut number: impl FnMut(Option<(Need, bool)>) -> u32,
) {
    match stub {
        Cold::Miss {
            label,
            address,
            need,
            first,
        } => {
            machine.bind(label);
            machine.store_cell(MISS, address);
            machine.exit(number(Some((need, first))), epilogue);
        }
        Cold::Bail { label } => {
            machine.bind(label);
            machine.exit(number(None), epilogue);
        }
        Cold::Search(search) => search.emit(machine),
        Cold::Forward(forward) => forward.emit(machine),
        Cold::Float(code) => {
            let function = *function.get_or_insert_with(|| machine.label());
            machine.float_slow(&code, function);
        }
    }
}
