//! Loads that are the only use of their host address. The host adds the
//! distance between host and guest addresses in the load itself.
use super::*;

/// A load and the steps that its code covers.
pub(super) struct Load {
    address: Id,
    enabled: Option<Id>,
    probe: Probe,
    fetch: Id,
    /// A selection between the loaded value and the old value of its pinned
    /// register, which a disabled load leaves alone.
    kept: Option<(Id, Phys)>,
    pub(super) steps: usize,
}

impl<M: Machine> Emission<'_, M> {
    /// The load that begins with the first of these steps.
    pub(super) fn find_load(&self, order: &[usize]) -> Option<Load> {
        let steps = &self.packet.steps;
        let (&first, &second) = (order.first()?, order.get(1)?);
        let Step::Translate {
            address,
            enabled,
            access,
            bytes,
            aligned,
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
            probe: Probe {
                access,
                bytes,
                aligned,
            },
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
        let host = self.take(false)?;
        self.locked |= 1 << host;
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
        let miss = self.machine.label();
        self.machine
            .translate_and_fetch(dst, host, address, load.probe, miss);
        self.machine.bind(skip);
        self.cold.push(Cold::Miss {
            label: miss,
            address,
            need: load.probe.need(),
        });
        self.flags = None;
        Some(())
    }
}
