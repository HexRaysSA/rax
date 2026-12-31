//! Loads that are the only use of their host address. The host adds the
//! distance between host and guest addresses in the load itself.
use super::super::streams::Stream;
use super::*;

/// A load and the steps that its code covers.
pub(super) struct Load {
    address: Id,
    enabled: Option<Id>,
    probe: Probe,
    stream: Option<Stream>,
    fetch: Id,
    /// A selection between the loaded value and the old value of its pinned
    /// register, which a disabled load leaves alone.
    kept: Option<(Id, Phys)>,
    pub(super) steps: usize,
}

/// Rest of a load that has bytes of the store in front of it.
pub(in super::super) struct Forward {
    label: Label,
    done: Label,
    dst: Phys,
    /// Bytes from the start of the wider access to that of the other one.
    distance: Phys,
    stored: Phys,
    /// Host address of the store, if it is zero for two disabled accesses.
    disabled: Option<Phys>,
    bytes: u32,
    size: u32,
}

impl Forward {
    pub(super) fn emit(&self, machine: &mut impl Machine) {
        let (dst, shift) = (self.dst, Operand::Register(self.distance));
        machine.bind(self.label);
        if let Some(host) = self.disabled {
            machine.jump_if(Test::Zero(host), true, self.done);
        }
        // From bytes to bits.
        let (distance, three) = (self.distance, Operand::Constant(3));
        machine.binary(Shl, W64, distance, distance, three);
        if self.bytes <= self.size {
            machine.binary(Shr, W64, dst, self.stored, shift);
            machine.field(dst, dst, 0, (8 * self.bytes) as u8, false);
        } else {
            // Turn the bytes of the store to the low end and replace them.
            let stored = Operand::Register(self.stored);
            let width = Operand::Constant((8 * self.size).into());
            for (op, operand) in [
                (Ror, shift),
                (Xor, stored),
                (Shr, width),
                (Shl, width),
                (Xor, stored),
                (Rol, shift),
            ] {
                machine.binary(op, W64, dst, dst, operand);
            }
        }
        machine.jump(self.done);
    }
}

impl<M: Machine> Emission<'_, M> {
    /// Emit a `Step::Forward`.
    pub(super) fn forward(&mut self, id: Id, step: &Step) -> Option<()> {
        let Step::Forward {
            data,
            load,
            store,
            stored,
            bytes,
            size,
            optional,
        } = *step
        else {
            return None;
        };
        let (data, load, store) = (self.get(data)?, self.get(load)?, self.get(store)?);
        let stored = self.get(stored)?;
        let distance = self.take(false)?;
        self.locked |= 1 << distance;
        let dst = self.define(id, true)?;
        // The address of a store stays in its register, because the store
        // itself follows.
        let (first, second) = if bytes <= size {
            (store, load)
        } else {
            (load, store)
        };
        self.machine
            .binary(Sub, W64, distance, second, Operand::Register(first));
        self.machine.copy(dst, data);
        let (label, done) = (self.machine.label(), self.machine.label());
        let wider = Operand::Constant(bytes.max(size).into());
        let overlap = Test::Compare(Condition::Ult, W64, distance, wider);
        self.machine.jump_if(overlap, true, label);
        self.machine.bind(done);
        self.cold.push(Cold::Forward(Forward {
            label,
            done,
            dst,
            distance,
            stored,
            disabled: optional.then_some(store),
            bytes,
            size,
        }));
        Some(())
    }

    /// The load that begins with the first of these steps.
    pub(super) fn find_load(&self, order: &[usize]) -> Option<Load> {
        if self.packet.single {
            return None;
        }
        let steps = &self.packet.steps;
        let (&first, &second) = (order.first()?, order.get(1)?);
        let Step::Translate {
            address,
            enabled,
            probe,
            stream,
        } = steps[first]
        else {
            return None;
        };
        let Step::Fetch { host, .. } = steps[second] else {
            return None;
        };
        if host as usize != first || self.uses[first].len() != 1 {
            return None;
        }
        let kept = (order.get(2)).and_then(|&third| self.kept_register(third, second, enabled?));
        Some(Load {
            address,
            enabled,
            probe,
            stream,
            fetch: second as Id,
            kept,
            steps: if kept.is_some() { 3 } else { 2 },
        })
    }

    fn kept_register(&self, step: usize, fetch: usize, enabled: Id) -> Option<(Id, Phys)> {
        let value = value_of(&self.packet.steps[step])?;
        let (loaded, old) = self.packet.selected(value, enabled)?;
        let register = self.direct[step]?;
        let keeps = matches!(
            self.packet.steps[old as usize],
            Step::Value(Value::Home(cell)) if self.pins.get(&cell) == Some(&register)
        );
        let once = self.uses[fetch].len() == 1;
        (loaded as usize == fetch && keeps && once).then_some((step as Id, register))
    }

    pub(super) fn load(&mut self, load: &Load) -> Option<()> {
        let decision = match load.enabled {
            Some(enabled) => Some(self.decide(enabled)?),
            None => None,
        };
        let address = self.get(load.address)?;
        let known = self.known_page(load.stream)?;
        let host = match known {
            Some(_) => None,
            None => Some(self.take(false)?),
        };
        self.locked |= host.map_or(0, |host| 1 << host);
        let dst = match (load.kept, &decision) {
            (Some((id, register)), _) => {
                self.register[id as usize] = Some(register);
                register
            }
            (None, None) => self.define(load.fetch, true)?,
            (None, Some(_)) => {
                // A miss may follow the zero, and needs the old registers.
                self.direct[load.fetch as usize] = None;
                let dst = self.define(load.fetch, false)?;
                self.machine.constant(dst, 0);
                dst
            }
        };
        let skip = self.machine.label();
        if let Some(decision) = decision {
            self.jump_if(&decision, false, skip);
        }
        // Without a search, nothing needs the old value of the destination.
        let scratch = host.unwrap_or(dst);
        let distance = match known {
            Some(distance) => distance,
            None => self.page(scratch, address, load.probe, load.stream),
        };
        self.machine
            .fetch_near(dst, scratch, address, distance, load.probe.bytes);
        self.machine.bind(skip);
        self.flags = None;
        Some(())
    }
}
