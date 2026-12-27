//! Host pages of the accesses of a packet.
use super::super::machine::{Place, Recent};
use super::super::streams::Stream;
use super::*;

/// Search of the translation table for an access that is not on the page of
/// its stream.
pub(in super::super) struct Search {
    label: Label,
    /// The access continues here with its page in the stream.
    found: Label,
    miss: Label,
    scratch: Phys,
    address: Phys,
    probe: Probe,
    recent: Recent,
}

impl<M: Machine> Emission<'_, M> {
    fn recent(&self, stream: Stream) -> Recent {
        let place = |cell: usize| match self.pins.get(&cell) {
            Some(&register) => Place::Register(register),
            None => Place::Cell(cell),
        };
        let [page, distance] = stream.cells().map(place);
        Recent { page, distance }
    }

    /// Find the page of an access, or leave the packet if the table does not
    /// have it. Returns the register with the distance from guest to host
    /// addresses, which the next operation of the machine has to use.
    pub(super) fn page(
        &mut self,
        scratch: Phys,
        address: Phys,
        probe: Probe,
        stream: Option<Stream>,
    ) -> Phys {
        let miss = self.machine.label();
        self.miss(miss, address, Need::Page(probe));
        let Some(stream) = stream else {
            return self.machine.find_page(scratch, address, probe, miss);
        };
        let recent = self.recent(stream);
        if stream.leads {
            let distance = self.machine.find_page(scratch, address, probe, miss);
            self.machine.keep_page(recent, distance);
            return distance;
        }
        let (label, found) = (self.machine.label(), self.machine.label());
        let distance = self
            .machine
            .recall_page(scratch, address, probe, recent, label);
        self.machine.bind(found);
        self.cold.push(Cold::Search(Search {
            label,
            found,
            miss,
            scratch,
            address,
            probe,
            recent,
        }));
        distance
    }
}

impl Search {
    pub(super) fn emit(&self, machine: &mut impl Machine) {
        machine.bind(self.label);
        let distance = machine.find_page(self.scratch, self.address, self.probe, self.miss);
        machine.keep_page(self.recent, distance);
        machine.jump(self.found);
    }
}
