//! Finds the memory accesses that often leave the last page of their base register, see
//! [`page_changes`](rax_smir::runtime::page_changes).

use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::runtime::page_changes::{CHANGES_PER_REPORT, ChangeCosts, ScatteredAccesses};

use super::Jit;
use super::exit::Place;

/// Arrivals with which an address is compiled at the next one.
const COMPILED_NEXT: u32 = u32::MAX / 2;

const CHANGE_COSTS: ChangeCosts = ChangeCosts {
    insns_per_change: if cfg!(target_arch = "aarch64") {
        64
    } else {
        28
    },
    changes_per_compiled_insn: 1024,
};

pub(super) fn no_scattered_accesses() -> ScatteredAccesses {
    ScatteredAccesses::new(CHANGE_COSTS)
}

impl Jit {
    /// Takes the report that native code has left in `registers`, if there is one, when
    /// the processor has executed `instructions`. Regions with accesses that turn out to
    /// be scattered are compiled again where they are reached the next time.
    pub(super) fn take_page_report(&mut self, registers: &mut Aarch64GuestRegs, instructions: u64) {
        // Native code goes on counting after its report.
        let changes = CHANGES_PER_REPORT.wrapping_sub(registers.page_changes_left);
        if changes < CHANGES_PER_REPORT {
            return;
        }
        registers.page_changes_left = CHANGES_PER_REPORT;
        let key = registers.page_change_pc;
        let Place::Inside { region } = Place::from_pc(key) else {
            return;
        };
        let Some(info) = self.regions[region].exits.get(&key) else {
            return;
        };
        let access = u64::from(info.loc.pc);
        let compared = self.regions.iter().map(|region| &region.compared);
        if self
            .scattered
            .report(access, changes, instructions, compared)
        {
            self.forget_regions_that_compare(access);
        }
    }

    /// Makes the next arrivals compile the regions again that compare the page of the
    /// instruction at `access`.
    fn forget_regions_that_compare(&mut self, access: u64) {
        for entry in self.entries.values_mut() {
            let region = entry.region.map(|index| &self.regions[index]);
            if region.is_some_and(|region| region.compared.has(access)) {
                entry.region = None;
                // The code has not changed.
                entry.compilations -= 1;
                entry.arrivals = COMPILED_NEXT;
            }
        }
        for region in &mut self.regions {
            if region.compared.has(access) {
                region.compared = Default::default();
            }
        }
        self.links.clear();
    }
}
