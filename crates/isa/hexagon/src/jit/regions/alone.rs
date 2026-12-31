//! Packets that run alone in native code.
//!
//! An access can need more than the page table of the frame has (`accesses`),
//! and so can the elements of a gather or a scatter (`elements`). The packet
//! then runs once more, in a region that stops behind it. The vCPU does all of
//! its accesses, so that they keep their order, and stores what the packet
//! left before any other packet runs.
use super::accesses::Access;
use super::elements::{Elements, Scatter};
use super::*;

/// Result of a packet that was tried alone.
pub(super) enum Alone {
    /// It has retired. If the value is true, the regions have to look at the
    /// memory again before they continue.
    Retired(bool),
    /// It has this exception.
    Refused(Error),
    /// This access is the first one that the packet cannot do in native code.
    Missed(Miss),
}

/// What the vCPU did for a packet.
#[derive(Default)]
pub(super) struct Supplies {
    pub(super) accesses: Vec<Access>,
    pub(super) elements: bool,
    pub(super) scatter: Option<Scatter>,
}

pub(super) enum Served {
    Yes,
    Refused(Error),
    No,
}

impl HexagonVcpu {
    /// Execute the packet at `at`, which has just stopped at an access that
    /// `install` refused. None if it needs the vCPU for another reason. Unless
    /// the packet retires, no register and no memory has changed.
    pub(super) fn run_alone(
        &mut self,
        regions: &mut Regions,
        at: Position,
        miss: Miss,
    ) -> Option<Alone> {
        match miss.need {
            Need::Page(probe) if probe.purpose == Purpose::Exclusive => {}
            // The stores of the vCPU only know the monitor.
            _ => self.keep_reservation(regions),
        }
        let mut supplies = Supplies::default();
        regions.space.frame.expect_accesses();
        let result = self.attempt_alone(regions, at, miss, &mut supplies);
        regions.space.frame.end_service();
        let pc = match result? {
            Ok(pc) => pc,
            Err(reason) => return Some(reason),
        };
        self.regs.set_pc(pc);
        let is_marked = |access: &Access| access.is_marked(self, regions);
        let marked = supplies.accesses.iter().any(is_marked);
        let mut changed = self.store_accesses(regions, &supplies.accesses);
        if let Some(scatter) = &supplies.scatter {
            let data = regions.space.frame.deferred_elements();
            let stored = self.store_elements(regions, scatter, &data);
            // `serve_elements` has tested the same bytes in the same map.
            changed |= stored.expect("writable elements");
        }
        self.retire_native(regions, 1, false);
        self.exchange_interrupts(regions);
        let stats = &mut self.jit.stats;
        stats.marked_stores += u64::from(marked);
        stats.served_accesses += u64::from(!supplies.accesses.is_empty());
        stats.served_elements += u64::from(supplies.elements);
        Some(Alone::Retired(changed))
    }

    /// Run the packet until it retires, and return the next PC.
    fn attempt_alone(
        &mut self,
        regions: &mut Regions,
        at: Position,
        miss: Miss,
        supplies: &mut Supplies,
    ) -> Option<std::result::Result<u32, Alone>> {
        // An access in front of this one can have had an entry. The packet then
        // stops at both of them again, in their order.
        let is_later = matches!(miss.need, Need::Page(probe) if probe.slot != 0);
        if !is_later {
            match self.supply(regions, at, miss, supplies)? {
                Served::Yes => {}
                Served::Refused(error) => return Some(Err(Alone::Refused(error))),
                Served::No => return Some(Err(Alone::Missed(miss))),
            }
        }
        let single = self.locate_single(regions, at)?;
        // It stops at each of its accesses, and also if the range of a gather
        // or a scatter is missing.
        for _ in 0..=MISSES {
            self.stage(regions, single.region);
            let (last, retired, exit) = regions.run(single, 1)?;
            let (index, miss) = match exit {
                RegionExit::Leave { pc } | RegionExit::Budget { pc } => return Some(Ok(pc)),
                RegionExit::Packet { index, miss } => (index, miss),
                RegionExit::Switch { .. } => unreachable!("traps and returns have no access"),
            };
            if retired != 0 {
                return Some(Ok(regions.region(last).pc(index)));
            }
            let miss = miss?;
            let is_range = matches!(miss.need, Need::Range { .. });
            if is_range && self.install(regions, miss).is_some() {
                continue;
            }
            match self.supply(regions, single, miss, supplies)? {
                Served::Yes => {}
                Served::Refused(error) => return Some(Err(Alone::Refused(error))),
                Served::No => return Some(Err(Alone::Missed(miss))),
            }
        }
        None
    }

    /// Do the access that the packet at `at` has just stopped at.
    pub(super) fn supply(
        &mut self,
        regions: &mut Regions,
        at: Position,
        miss: Miss,
        supplies: &mut Supplies,
    ) -> Option<Served> {
        let Need::Page(probe) = miss.need else {
            return Some(Served::No);
        };
        // `refusal` knows when a locked access has an exception.
        let locked = probe.purpose == Purpose::Exclusive;
        if locked && probe.access != PageAccess::Write {
            return Some(Served::No);
        }
        let result = if probe.purpose == Purpose::Element {
            self.serve_elements(regions, at)?.map(|elements| {
                supplies.elements = true;
                match elements {
                    Elements::Loaded(data) => regions.space.frame.supply_elements(&data),
                    Elements::Scatter(scatter) => {
                        regions.space.frame.defer_elements();
                        supplies.scatter = Some(scatter);
                    }
                }
            })
        } else {
            let access = self.serve_access(regions, miss.address, probe, &supplies.accesses)?;
            access.map(|access| supplies.accesses.push(access))
        };
        match result {
            Ok(()) => Some(Served::Yes),
            Err(_) if locked => Some(Served::No),
            Err(error) if miss.first => Some(Served::Refused(error)),
            Err(_) => None,
        }
    }

    /// Find or compile a region that can stop behind this packet.
    fn locate_single(&mut self, regions: &mut Regions, at: Position) -> Option<Position> {
        let compiled = regions.compiled[at.region].as_ref()?;
        if compiled.tail {
            return Some(at);
        }
        let pc = compiled.region.pc(at.packet);
        let place = (pc, compiled.host(pc));
        if let Some(&Slot::Compiled(tail)) = regions.tails.get(&place) {
            match self.check_region(regions, tail.region) {
                Check::Current => return Some(tail),
                Check::Absent => return None,
                Check::Changed => {}
            }
        }
        if regions.compiled.len() >= CAPACITY {
            return None;
        }
        let tail = self.compile_region(regions, pc, Some(1))?;
        self.jit.stats.tails += 1;
        Some(regions.insert(self, tail))
    }
}
