//! Register assignment and code of one packet. Guest registers stay in their
//! cells or pinned registers until the commit. Every exit before the commit
//! therefore leaves the state of the packet entry.
use super::super::*;
use super::machine::{Label, Machine, Operand, Phys, Probe, Test};
use super::values::{Id, Lock, Step, Store, Value, effect, inputs};
use super::{MISS, Need, RESERVED_BYTES, RESERVED_HOST, SPILL, SPILL_CELLS};
use OpWidth::{W32, W64};
use std::collections::HashMap;

mod elements;

/// Where a packet continues.
#[derive(Clone, Debug)]
pub(super) enum Flow {
    Constant(u32),
    Value(Id),
    Select(Id, Box<Flow>, Box<Flow>),
}

/// Recorded packet with its architectural results.
#[derive(Clone, Debug)]
pub(super) struct Packet {
    pub(super) steps: Vec<Step>,
    pub(super) stores: Vec<Store>,
    /// New value of each changed register cell.
    pub(super) registers: Vec<(usize, Id)>,
    /// Vector and vector predicate results, as (register, source) cells.
    pub(super) lines: Vec<(usize, usize)>,
    pub(super) flow: Flow,
    pub(super) lock: Option<Lock>,
}

impl Packet {
    /// Leave the packet to the vCPU if one of its stores touches the bytes
    /// of a native reservation.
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
        for store in &self.stores {
            let Store::Scalar {
                host,
                enabled,
                bytes,
                ..
            } = *store
            else {
                push(steps, Step::Guard(reserved));
                continue;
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
                push(steps, Step::Guard(overlap));
            }
        }
    }

    pub(super) fn loops(&self) -> usize {
        let is_loop = |step: &&Step| matches!(step, Step::Loop { .. });
        self.steps.iter().filter(is_loop).count()
    }
}

/// Code that a packet only reaches when it leaves the region early.
pub(super) enum Cold {
    /// The address is in a register that the stub saves for the vCPU.
    Miss {
        label: Label,
        address: Phys,
        need: Need,
    },
    Bail {
        label: Label,
    },
}

/// Destinations outside of the packet.
pub(super) trait Links {
    fn destination<M: Machine>(&mut self, machine: &mut M, pc: u32) -> Label;
    /// Predicted targets of an indirect transfer.
    fn candidates(&self, value: Option<Value>) -> Vec<u32>;
    /// Leave for the address in the NEXT_PC cell.
    fn leave<M: Machine>(&mut self, machine: &mut M);
}

enum Decision {
    /// The host flags hold the comparison until the branch.
    Flags(Condition),
    Test(Test),
}

/// Use of the host flags for a comparison. Only the first branch of a packet
/// can use them, because the tests of the others change them.
struct Flags {
    free: bool,
    set: Option<(Condition, OpWidth, Phys, Operand)>,
}

enum Prepared {
    Constant(u32),
    Value(Phys, Vec<u32>),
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
    /// Comparisons that only feed branches or selections.
    tests: Vec<bool>,
    /// Pinned register that receives the value at its definition.
    direct: Vec<Option<Phys>>,
    register: Vec<Option<Phys>>,
    slot: Vec<Option<usize>>,
    holder: [Option<Id>; 32],
    locked: u32,
    position: u32,
    slots: usize,
    pub(super) cold: Vec<Cold>,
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
            Flow::Value(id) => visit(*id, false),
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
        Step::Guard(condition) => visit(condition, true),
        Step::Confine {
            outside, address, ..
        } => {
            visit(outside, true);
            visit(address, false);
        }
        Step::Translate {
            address, enabled, ..
        } => {
            visit(address, false);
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
    ) -> Self {
        let count = packet.steps.len();
        let mut this = Self {
            machine,
            packet,
            charged,
            pins,
            uses: vec![Vec::new(); count],
            live: vec![false; count],
            tests: vec![false; count],
            direct: vec![None; count],
            register: vec![None; count],
            slot: vec![None; count],
            holder: [None; 32],
            locked: 0,
            position: 0,
            slots: 0,
            cold: Vec::new(),
        };
        this.analyze();
        this.choose_direct();
        this
    }

    fn commit_position(&self) -> u32 {
        (self.packet.steps.len() + self.packet.stores.len()) as u32
    }

    fn analyze(&mut self) {
        let packet = self.packet;
        let mut pending: Vec<Id> = Vec::new();
        for (index, step) in packet.steps.iter().enumerate() {
            if effect(step) {
                self.live[index] = true;
                operands(step, |id, _| pending.push(id));
            }
        }
        for store in &packet.stores {
            match *store {
                Store::Scalar { host, value, .. } => pending.extend([host, value]),
                Store::Line { host, .. } => pending.push(host),
                Store::Elements { .. } => {}
            }
        }
        pending.extend(packet.registers.iter().map(|&(_, id)| id));
        packet.flow.visit(&mut |id, _| pending.push(id));
        while let Some(id) = pending.pop() {
            if !std::mem::replace(&mut self.live[id as usize], true) {
                operands(&packet.steps[id as usize], |id, _| pending.push(id));
            }
        }

        // A condition stays a condition only if nothing needs its value.
        let foldable = |id: Id| {
            matches!(
                packet.steps[id as usize],
                Step::Value(
                    Value::Compare(..)
                        | Value::Field {
                            bits: 1,
                            signed: false,
                            ..
                        }
                )
            )
        };
        let mut as_value = vec![false; packet.steps.len()];
        for (index, step) in packet.steps.iter().enumerate() {
            if self.live[index] {
                operands(step, |id, test| as_value[id as usize] |= !test);
            }
        }
        for store in &packet.stores {
            if let Store::Scalar { host, value, .. } = *store {
                as_value[host as usize] = true;
                as_value[value as usize] = true;
            }
        }
        for &(_, id) in &packet.registers {
            as_value[id as usize] = true;
        }
        packet
            .flow
            .visit(&mut |id, test| as_value[id as usize] |= !test);
        for id in 0..packet.steps.len() {
            self.tests[id] = self.live[id] && !as_value[id] && foldable(id as Id);
        }

        for (index, step) in packet.steps.iter().enumerate() {
            if self.live[index] && !self.tests[index] {
                operands(step, |id, _| self.note(id, index as u32));
            }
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

    /// Record a use, or the uses of the operands of a folded condition.
    fn note(&mut self, id: Id, position: u32) {
        if self.tests[id as usize] {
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
        let last_exit = packet
            .steps
            .iter()
            .rposition(|step| {
                matches!(
                    step,
                    Step::Guard(_)
                        | Step::Translate { .. }
                        | Step::Confine { .. }
                        | Step::Gather { .. }
                        | Step::Locate(_)
                )
            })
            .map_or(-1, |index| index as i64);
        for &(cell, id) in &packet.registers {
            let index = id as usize;
            let Some(&pin) = self.pins.get(&cell) else {
                continue;
            };
            let computed = match &packet.steps[index] {
                Step::Value(Value::Constant(_) | Value::Home(_)) => false,
                Step::Value(_) | Step::Fetch { .. } | Step::Row { .. } | Step::Cell(_) => true,
                _ => false,
            };
            if !computed || i64::from(id) <= last_exit || self.direct[index].is_some() {
                continue;
            }
            let old_needed = packet.steps.iter().enumerate().any(|(old, step)| {
                matches!(step, Step::Value(Value::Home(home)) if *home == cell)
                    && self.uses[old].last().is_some_and(|&last| last > id)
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

    fn spill_slot(&mut self) -> Option<usize> {
        if self.slots == SPILL_CELLS {
            return None;
        }
        self.slots += 1;
        Some(SPILL + self.slots - 1)
    }

    /// Empty a temporary register and keep a copy of a value that is live.
    fn evict(&mut self, register: Phys, from: u32) -> Option<()> {
        let Some(id) = self.holder[usize::from(register)].take() else {
            return Some(());
        };
        self.register[id as usize] = None;
        if self.next_use(id, from).is_some()
            && !self.rematerializable(id)
            && self.slot[id as usize].is_none()
        {
            let slot = self.spill_slot()?;
            self.machine.store_cell(slot, register);
            self.slot[id as usize] = Some(slot);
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
                None => u32::MAX,
                Some(id) if locked => {
                    if !reuse || self.next_use(id, self.position + 1).is_some() {
                        continue;
                    }
                    u32::MAX
                }
                // The current step may still have to fetch this operand.
                Some(id) => self.next_use(id, self.position).unwrap_or(u32::MAX),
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

    fn test(&mut self, id: Id) -> Option<Test> {
        if !self.tests[id as usize] {
            return Some(Test::NotZero(self.get(id)?));
        }
        match value_of(&self.packet.steps[id as usize])? {
            Value::Compare(condition, width, a, b) => {
                let a = self.get(a)?;
                let b = match self.constant(b) {
                    Some(value) => Operand::Constant(value),
                    None => Operand::Register(self.get(b)?),
                };
                Some(Test::Compare(condition, width, a, b))
            }
            Value::Field { source, lsb, .. } => Some(Test::Bit(self.get(source)?, lsb)),
            _ => None,
        }
    }

    fn value(&mut self, id: Id, value: Value) -> Option<()> {
        match value {
            Value::Constant(_) | Value::Home(_) => {}
            Value::Budget => {
                let dst = self.define(id, false)?;
                self.machine.budget(dst, self.charged);
            }
            Value::Binary(op, width, a, b) => {
                let a = self.get(a)?;
                let b = match self.constant(b) {
                    Some(value) if M::encodable(op, width, value) => Operand::Constant(value),
                    _ => Operand::Register(self.get(b)?),
                };
                let dst = self.define(id, true)?;
                self.machine.binary(op, width, dst, a, b);
            }
            Value::Compare(condition, width, a, b) => {
                let a = self.get(a)?;
                let b = match self.constant(b) {
                    Some(value) => Operand::Constant(value),
                    None => Operand::Register(self.get(b)?),
                };
                let dst = self.define(id, true)?;
                self.machine
                    .truth(dst, Test::Compare(condition, width, a, b));
            }
            Value::Select(condition, a, b) => {
                let test = self.test(condition)?;
                let (a, b) = (self.get(a)?, self.get(b)?);
                let dst = self.define(id, true)?;
                self.machine.select(dst, test, a, b);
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
                let value = self.get(value)?;
                self.machine.store_cell(cell, value);
            }
            Step::Loop { ref body, count } => {
                for &register in M::LOOP_REGISTERS {
                    self.evict(register, self.position)?;
                }
                self.machine.replay(body, count)?;
            }
            Step::Vectors(ref kernel) => self.machine.vectors(kernel)?,
            Step::CopyLine { to, from } => self.machine.copy_line(to, from),
            Step::Fence => self.machine.fence(),
            Step::Guard(condition) => {
                let test = self.test(condition)?;
                let label = self.machine.label();
                self.machine.jump_if(test, true, label);
                self.cold.push(Cold::Bail { label });
            }
            Step::Translate {
                address,
                enabled,
                access,
                bytes,
                aligned,
            } => {
                let test = match enabled {
                    Some(enabled) => Some(self.test(enabled)?),
                    None => None,
                };
                let address = self.get(address)?;
                let dst = self.define(id, false)?;
                let skip = self.machine.label();
                if let Some(test) = test {
                    self.machine.constant(dst, 0);
                    self.machine.jump_if(test, false, skip);
                }
                let probe = Probe {
                    access,
                    bytes,
                    aligned,
                };
                let miss = self.machine.label();
                self.machine.translate(dst, address, probe, miss);
                self.machine.bind(skip);
                self.cold.push(Cold::Miss {
                    label: miss,
                    address,
                    need: probe.need(),
                });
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
            Step::FetchLine { host, enabled, to } => {
                let host = self.get(host)?;
                self.machine.fetch_line(host, to, enabled.is_some());
            }
            Step::Confine {
                outside,
                address,
                scatter,
            } => {
                let test = self.test(outside)?;
                let address = self.get(address)?;
                let label = self.machine.label();
                self.machine.jump_if(test, true, label);
                self.cold.push(Cold::Miss {
                    label,
                    address,
                    need: Need::Range { scatter },
                });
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
        let committed = self
            .packet
            .registers
            .iter()
            .any(|(cell, _)| self.pins.get(cell) == Some(&register));
        if !committed {
            return Some(register);
        }
        let copy = self.take(false)?;
        self.locked |= 1 << copy;
        self.machine.copy(copy, register);
        Some(copy)
    }

    fn prepare(&mut self, flow: &Flow, flags: &mut Flags, links: &impl Links) -> Option<Prepared> {
        let first = std::mem::take(&mut flags.free);
        Some(match flow {
            Flow::Constant(pc) => Prepared::Constant(*pc),
            Flow::Value(id) => {
                let candidates = links.candidates(value_of(&self.packet.steps[*id as usize]));
                let register = self.get(*id)?;
                Prepared::Value(self.stable(register)?, candidates)
            }
            Flow::Select(condition, a, b) => {
                let before = self.locked;
                let prepared = match self.test(*condition)? {
                    Test::NotZero(register) => {
                        Decision::Test(Test::NotZero(self.stable(register)?))
                    }
                    Test::Bit(register, bit) => {
                        Decision::Test(Test::Bit(self.stable(register)?, bit))
                    }
                    Test::Compare(condition, width, x, y) => {
                        if first {
                            flags.set = Some((condition, width, x, y));
                            Decision::Flags(condition)
                        } else {
                            let dst = self.take(false)?;
                            self.machine
                                .truth(dst, Test::Compare(condition, width, x, y));
                            // The operands are not needed any more. A store
                            // at the end of two loops needs their registers.
                            self.locked = before | 1 << dst;
                            Decision::Test(Test::NotZero(dst))
                        }
                    }
                };
                let a = self.prepare(a, flags, links)?;
                let b = self.prepare(b, flags, links)?;
                Prepared::Select(prepared, Box::new(a), Box::new(b))
            }
        })
    }

    /// Emit the whole packet. `next` is the address of the packet whose code
    /// follows directly. None if the packet exceeds a limit of the region.
    pub(super) fn emit(&mut self, links: &mut impl Links, next: Option<u32>) -> Option<()> {
        let packet = self.packet;
        for (index, step) in packet.steps.iter().enumerate() {
            if !self.live[index] || self.tests[index] {
                continue;
            }
            self.position = index as u32;
            self.locked = 0;
            self.step(index as Id, step)?;
        }

        // Evaluate the branch from entry values. Its registers stay locked
        // until the branch itself.
        self.position = packet.steps.len() as u32;
        self.locked = 0;
        let simple = packet.stores.iter().all(|store| {
            matches!(
                store,
                Store::Scalar { enabled: None, .. }
                    | Store::Line {
                        enabled: None,
                        mask: None,
                        ..
                    }
            )
        });
        let mut flags = Flags {
            free: simple,
            set: None,
        };
        let prepared = self.prepare(&packet.flow, &mut flags, links)?;
        if let Some((condition, width, a, b)) = flags.set {
            self.machine.compare(condition, width, a, b);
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
                    let value = match (self.constant(value), M::ZERO) {
                        (Some(0), Some(zero)) => zero,
                        _ => self.get(value)?,
                    };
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
                let slot = self.spill_slot()?;
                self.machine.load_cell(M::SCRATCH, cell);
                self.machine.store_cell(slot, M::SCRATCH);
                self.slot[id as usize] = Some(slot);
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
        while !moves.is_empty() {
            let free = moves
                .iter()
                .position(|&(to, _)| moves.iter().all(|&(_, from)| from != to));
            if let Some(index) = free {
                let (to, from) = moves.swap_remove(index);
                self.machine.copy(to, from);
            } else {
                // Only cycles are left. Break one with the scratch register.
                let (_, from) = moves[0];
                self.machine.copy(M::SCRATCH, from);
                for entry in &mut moves {
                    if entry.1 == from {
                        entry.1 = M::SCRATCH;
                    }
                }
            }
        }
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
            Decision::Test(test) => self.machine.jump_if(test, sense, label),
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
            Prepared::Value(register, candidates) => {
                for &pc in candidates {
                    let label = links.destination(self.machine, pc);
                    let test =
                        Test::Compare(Condition::Eq, W32, *register, Operand::Constant(pc.into()));
                    self.machine.jump_if(test, true, label);
                }
                self.machine.store_cell(NEXT_PC, *register);
                links.leave(self.machine);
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

/// Emit the exits of the packets, which continue at `bail` with the cause.
pub(super) fn cold<M: Machine>(
    machine: &mut M,
    stub: Cold,
    epilogue: Label,
    mut number: impl FnMut(Option<Need>) -> u32,
) {
    match stub {
        Cold::Miss {
            label,
            address,
            need,
        } => {
            machine.bind(label);
            machine.store_cell(MISS, address);
            machine.exit(number(Some(need)), epilogue);
        }
        Cold::Bail { label } => {
            machine.bind(label);
            machine.exit(number(None), epilogue);
        }
    }
}
