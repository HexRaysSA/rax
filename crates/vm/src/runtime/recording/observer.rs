//! What a recording gets from a machine besides the path of its CPUs: their
//! registers, their loads and stores, and everything else that changes the
//! memory.
//!
//! The memory of a machine has physical addresses. The recording learns where
//! the pages of the virtual addresses are, see
//! [`rax_record::session::Translation`]. Devices store on their own, and so does
//! a CPU that delivers an exception or marks a translation as used.

use std::sync::Arc;

use rax_core::attempt::{AttemptLog, Frame, PAGE_BITS, Tables};
use rax_core::error::Result;
use rax_memory::atomic_ram;
use rax_memory::log::{Access, AccessLog, Contents, Part};
use rax_memory::reservations::MemoryDomain;
use rax_record::arch::Isa;
use rax_record::session::{self, Extent, Step, Translation, delivered, flushed, stored};
use vm_memory::{GuestMemory, GuestMemoryMmap, GuestMemoryRegion};

use super::{begin, is_active, log, system_registers, tell_changes_in, tell_notice};
use crate::vcpu::{RetirementRun, VCpu};
use rax_devices::bus::MmioRange;

/// The parts of a recorded machine that its CPUs share.
#[derive(Debug)]
pub(in crate::runtime) struct Observer {
    isa: Isa,
    /// Number of register cells that the recording has.
    cells: usize,
    has_memory: bool,
    memory: Arc<GuestMemoryMmap>,
    domain: Arc<MemoryDomain>,
    ram: Ram,
}

/// The physical addresses at which a CPU finds memory and no device, as
/// half-open ranges.
#[derive(Debug, Default, PartialEq, Eq)]
struct Ram(Vec<(u64, u64)>);

impl Ram {
    fn new(memory: &GuestMemoryMmap, holes: &[MmioRange]) -> Self {
        let regions = memory.iter().map(|region| {
            let start = region.start_addr().0;
            (start, start.saturating_add(region.len()))
        });
        let mut ranges: Vec<(u64, u64)> = regions.collect();
        for hole in holes {
            let end = hole.base.saturating_add(hole.len);
            let parts = ranges
                .into_iter()
                .flat_map(|(start, last)| [(start, last.min(hole.base)), (start.max(end), last)]);
            ranges = parts.filter(|part| part.0 < part.1).collect();
        }
        Self(ranges)
    }

    /// Whether all of a page is memory.
    fn has_page(&self, number: u64) -> bool {
        let start = number << PAGE_BITS;
        let last = start | ((1 << PAGE_BITS) - 1);
        let mut ranges = self.0.iter();
        ranges.any(|range| range.0 <= start && last < range.1)
    }
}

/// How a CPU translates addresses now.
struct View<'a> {
    cpu: &'a dyn VCpu,
    ram: &'a Ram,
}

impl Translation for View<'_> {
    fn tables(&self) -> Option<Tables> {
        self.cpu.domain()?.tables
    }

    fn find(&self, address: u64) -> Option<Frame> {
        let frame = self.cpu.find_frame(address)?;
        Some(Frame {
            is_device: frame.is_device || !self.ram.has_page(frame.number),
            ..frame
        })
    }
}

/// The devices have no contents that a checkpoint could keep.
impl session::GuestMemory for Observer {
    fn extents(&self) -> Vec<Extent> {
        let ranges = self.ram.0.iter();
        let extent = |&(start, end): &(u64, u64)| Extent {
            start,
            end,
            is_zero: false,
        };
        ranges.map(extent).collect()
    }

    fn read(&self, address: u64, bytes: &mut [u8]) -> bool {
        atomic_ram::read_bytes_relaxed(&self.memory, address, bytes).is_ok()
    }
}

/// Calls `use_bytes` with the bytes of an access in the order of the memory.
fn with_bytes(access: &Access<'_>, use_bytes: impl FnOnce(&[u8])) {
    match access.contents {
        Contents::Word { size, value } => use_bytes(&value.to_le_bytes()[..size.into()]),
        Contents::Bytes(bytes) => use_bytes(bytes),
    }
}

fn length(access: &Access<'_>) -> u64 {
    match access.contents {
        Contents::Word { size, .. } => size.into(),
        Contents::Bytes(bytes) => bytes.len() as u64,
    }
}

impl Observer {
    /// For a machine whose devices answer at the addresses `holes`, also where
    /// it has memory. The recording has a number of register cells, and possibly
    /// the memory. Only if the CPUs take turns, it can tell in which order they
    /// and the devices store.
    pub fn new(
        isa: Isa,
        (cells, has_memory): (usize, bool),
        takes_turns: bool,
        memory: Arc<GuestMemoryMmap>,
        holes: &[MmioRange],
    ) -> Self {
        let domain = MemoryDomain::for_memory(&memory);
        domain.device_journal().set(has_memory && takes_turns);
        Self {
            isa,
            cells,
            has_memory,
            ram: Ram::new(&memory, holes),
            domain,
            memory,
        }
    }

    pub fn isa(&self) -> Isa {
        self.isa
    }

    /// Makes `cpu` describe its instructions, or lets it run at full speed. The
    /// log of its accesses stays on while the CPU does not run, because it can
    /// finish a transfer from a port then.
    pub fn watch(&self, cpu: &mut dyn VCpu, is_on: bool) -> Result<()> {
        let attempts = log(cpu)?;
        attempts.watch_registers(self.cells);
        attempts.set(is_on);
        if let Some(accesses) = cpu.access_log().filter(|_| self.has_memory) {
            accesses.set(is_on);
        }
        if !is_active() {
            self.domain.device_journal().set(false);
        }
        Ok(())
    }

    /// Reports what `cpu` has stored since its last instruction, while it did not
    /// run.
    pub fn collect(&self, cpu: &mut dyn VCpu) {
        let Some(log) = cpu.access_log().filter(|_| self.has_memory) else {
            return;
        };
        if log.is_empty() && log.flushes().is_empty() {
            return;
        }
        let mut accesses = std::mem::take(log);
        let view = View {
            cpu,
            ram: &self.ram,
        };
        flushed(accesses.flushes());
        for part in [Part::Before, Part::Instruction, Part::After] {
            deliver(&mut accesses, part, &view);
        }
        accesses.clear();
        if let Some(log) = cpu.access_log() {
            *log = accesses;
        }
    }

    /// Reports what devices have stored since the last call.
    pub fn collect_transfers(&self) {
        for (address, length) in self.domain.device_journal().take() {
            stored(address, length, |bytes| {
                atomic_ram::read_bytes_relaxed(&self.memory, address, bytes).is_ok()
            });
        }
    }

    /// Reports the step of the CPU with this `number`, which has ended with `run`
    /// or with an error.
    pub fn report(
        &self,
        cpu: &mut dyn VCpu,
        number: usize,
        run: Option<&RetirementRun>,
    ) -> Result<()> {
        let attempts = log(cpu)?;
        if self.cells == 0 && !self.has_memory && !attempts.has_news() {
            if let Some(attempt) = attempts.last()
                && let Some((step, outcome)) = begin(self.isa, attempt, run)
            {
                step.end(outcome);
            }
            attempts.clear();
            return Ok(());
        }
        // The CPU answers questions while its logs are read.
        let mut attempts = std::mem::take(attempts);
        let mut accesses = cpu.access_log().map(std::mem::take).unwrap_or_default();
        let is_due = self.report_step(cpu, number, (&mut attempts, &mut accesses), run);
        attempts.clear();
        accesses.clear();
        *log(cpu)? = attempts;
        if let Some(log) = cpu.access_log() {
            *log = accesses;
        }
        self.collect_transfers();
        if is_due {
            // Everything that has changed the memory is reported now.
            session::checkpoint(self, || {
                let state = cpu.get_state();
                state.map_or_else(|_| Vec::new(), |state| system_registers::describe(&state))
            });
        }
        Ok(())
    }

    /// Returns whether the recording needs a checkpoint after this step.
    fn report_step(
        &self,
        cpu: &dyn VCpu,
        number: usize,
        (attempts, accesses): (&mut AttemptLog, &mut AccessLog),
        run: Option<&RetirementRun>,
    ) -> bool {
        let view = View {
            cpu,
            ram: &self.ram,
        };
        let notices = attempts.take_notices();
        let (first, last) = notices.split_at(notices.partition_point(|notice| !notice.0));
        deliver(accesses, Part::Before, &view);
        first
            .iter()
            .for_each(|(_, notice)| tell_notice(number, notice));
        let attempt = attempts.last();
        let is_due = match attempt.and_then(|attempt| begin(self.isa, attempt, run)) {
            Some((mut step, outcome)) => {
                self.report_state(&mut step, attempts, accesses, &view);
                step.settle(outcome, accesses.flushes(), &view)
            }
            None => {
                flushed(accesses.flushes());
                false
            }
        };
        deliver(accesses, Part::After, &view);
        last.iter()
            .for_each(|(_, notice)| tell_notice(number, notice));
        tell_changes_in(attempts, number);
        is_due
    }

    /// Reports the registers and the accesses of an instruction.
    fn report_state(
        &self,
        step: &mut Step,
        attempts: &AttemptLog,
        accesses: &mut AccessLog,
        view: &View<'_>,
    ) {
        if step.needs_translations() {
            let has_stored = accesses
                .accesses(Part::Instruction)
                .any(|access| access.is_write);
            step.find_pages(has_stored, view);
            if let Some(attempt) = attempts.last() {
                step.use_code(attempt.address, attempt.length.into(), view);
            }
            for entry in accesses.table_entries(Part::Instruction) {
                with_bytes(&entry, |bytes| step.stored(entry.address, bytes));
            }
            for access in accesses.accesses(Part::Instruction) {
                step.use_pages(access.is_write, access.address, length(&access), view);
            }
        }
        step.before(|cells| cells.copy_from_slice(attempts.registers_before()));
        if step.needs_accesses() {
            for access in accesses.accesses(Part::Instruction) {
                let (is_write, address) = (access.is_write, access.address);
                match access.contents {
                    Contents::Word { size, value } => step.word(is_write, address, size, value),
                    Contents::Bytes(bytes) => step.bytes(is_write, address, bytes),
                }
            }
        }
        step.after(|cells| match attempts.registers_after() {
            Some(registers) => cells.copy_from_slice(registers),
            None => {
                view.cpu.read_registers(cells);
            }
        });
    }
}

/// Reports what a CPU has stored without an instruction.
fn deliver(accesses: &mut AccessLog, part: Part, view: &View<'_>) {
    for entry in accesses.table_entries(part) {
        with_bytes(&entry, |bytes| {
            stored(entry.address, bytes.len() as u64, |now| {
                now.copy_from_slice(bytes);
                true
            });
        });
    }
    for access in accesses.accesses(part).filter(|access| access.is_write) {
        with_bytes(&access, |bytes| delivered(access.address, bytes, view));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_memory::GuestAddress;

    #[test]
    fn devices_cover_memory() {
        let regions = [
            (GuestAddress(0), 0x10_0000),
            (GuestAddress(0x20_0000), 0x3000),
        ];
        let memory = GuestMemoryMmap::from_ranges(&regions).unwrap();
        let hole = |base, len| MmioRange { base, len };
        let ram = Ram::new(&memory, &[]);
        assert_eq!(ram.0, [(0, 0x10_0000), (0x20_0000, 0x20_3000)]);
        let holes = [
            hole(0xa_0000, 0x2_0000),
            hole(0xf_f800, 0x10_1000),
            hole(0x20_2000, 0x1_0000),
            hole(0xfee0_0000, 0x1000),
        ];
        let ram = Ram::new(&memory, &holes);
        let expected = [(0, 0xa_0000), (0xc_0000, 0xf_f800), (0x20_0800, 0x20_2000)];
        assert_eq!(ram.0, expected);
        let has_page = |number| ram.has_page(number);
        assert!(has_page(0) && has_page(0x9f) && has_page(0xfe) && has_page(0x201));
        // A device has a part of these.
        assert!(!has_page(0xa0) && !has_page(0xff) && !has_page(0x200) && !has_page(0x202));
        assert!(!has_page(0xf_ffff_ffff_ffff));
    }
}
