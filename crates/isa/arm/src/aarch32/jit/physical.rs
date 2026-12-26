//! Guest RAM as the regions of a machine CPU use it.
//!
//! [`PhysicalPages`] gives the host addresses of whole RAM pages and tells
//! which pages with compiled code were written. Stores of the CPU and of
//! devices report themselves through
//! [`rax_memory::reservations::write`], so an embedding that writes guest
//! memory in another way has to call [`PhysicalPages::recheck`].
//!
//! CPUs in parallel store directly under the rules of
//! [`Monitor::begin_direct_stores`]. A CPU that compiles code first marks the
//! page and then takes the pointers to it from the others. They look at the
//! mark after their monitor has admitted a page, so either they see it or the
//! CPU waits for them.

use super::{CodeChanges, PAGE_SIZE};
use rax_memory::code_pages::CodePageDirectory;
use rax_memory::reservations::{self, MemoryDomain, Monitor};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};
use vm_memory::{GuestAddress, GuestMemory, GuestMemoryMmap, GuestMemoryRegion};

struct CodePage {
    host: usize,
    /// The write epoch up to which stores were reported.
    epoch: u64,
}

/// The RAM pages of one CPU and the code it compiled from them.
pub struct PhysicalPages {
    memory: Arc<GuestMemoryMmap>,
    directory: Arc<CodePageDirectory>,
    domain: Arc<MemoryDomain>,
    /// The monitor of the CPU, if it announces its direct stores.
    monitor: Option<Monitor>,
    code: HashMap<u64, CodePage>,
    /// The directory's epoch at the last query.
    epoch: u64,
    recheck: bool,
}

impl PhysicalPages {
    pub fn new(memory: Arc<GuestMemoryMmap>) -> Self {
        let directory = CodePageDirectory::for_memory(&memory);
        let domain = MemoryDomain::for_memory(&memory);
        PhysicalPages {
            epoch: directory.smc_epoch(),
            memory,
            directory,
            domain,
            monitor: None,
            code: HashMap::new(),
            recheck: false,
        }
    }

    /// The pages of a CPU that stores directly only between
    /// [`Monitor::begin_direct_stores`] and [`Monitor::end_direct_stores`] of
    /// its `monitor`, and that drops the addresses which
    /// [`begin_direct_stores`](Monitor::begin_direct_stores) declares invalid.
    pub fn for_monitor(memory: Arc<GuestMemoryMmap>, monitor: Monitor) -> Self {
        let mut pages = Self::new(memory);
        pages.monitor = Some(monitor);
        pages
    }

    /// The host address of the RAM page at `physical`, if all of it is RAM.
    pub fn readable(&self, physical: u64) -> Option<*mut u8> {
        let region = self.memory.find_region(GuestAddress(physical))?;
        let offset = physical - region.start_addr().0;
        if region.len() - offset < PAGE_SIZE as u64 {
            return None;
        }
        // SAFETY: `offset` is inside the mapping of the region.
        Some(unsafe { region.as_ptr().add(offset as usize) })
    }

    /// Whether other CPUs can access the memory.
    pub fn is_shared(&self) -> bool {
        !self.domain.has_single_monitor()
    }

    /// Whether nothing but this CPU observes stores to RAM. Several CPUs with
    /// the same memory have to report their stores to each other, and an
    /// observer of the memory needs every store.
    pub fn has_private_stores(&self) -> bool {
        !reservations::write_watches_active() && !self.is_shared()
    }

    /// The host address of the RAM page at `physical`, if stores to it have
    /// no effect outside it. Stores to compiled code do.
    pub fn writable(&self, physical: u64) -> Option<*mut u8> {
        if self.code.contains_key(&physical) {
            return None;
        }
        let host = self.readable(physical)?;
        (self.has_private_stores() || self.admits_shared_stores(host as usize)).then_some(host)
    }

    /// Whether no other CPU needs a report of stores to the page at `host`.
    fn admits_shared_stores(&self, host: usize) -> bool {
        let is_admitted = self
            .monitor
            .as_ref()
            .is_some_and(|monitor| monitor.admits_direct_stores(host));
        // Pairs with the fence in `Self::track` of another CPU.
        fence(Ordering::SeqCst);
        is_admitted && !self.directory.is_code_page(host)
    }

    /// Copies the RAM page at `physical`.
    pub fn read(&self, physical: u64, bytes: &mut [u8; PAGE_SIZE]) -> bool {
        use vm_memory::Bytes;
        self.readable(physical).is_some()
            && self
                .memory
                .read_slice(bytes, GuestAddress(physical))
                .is_ok()
    }

    /// Compiled code now depends on the page at `physical`.
    pub fn track(&mut self, physical: u64) {
        let Some(host) = self.readable(physical) else {
            return;
        };
        let host = host as usize;
        // Another CPU or a device can have written the page after its code was
        // read and before this point. The next query reports the page.
        let epoch = self.directory.mark_code_page(host, None).wrapping_sub(1);
        self.epoch = self.epoch.wrapping_sub(1);
        if self.is_shared() {
            // Pairs with the fence in `Self::admits_shared_stores`.
            fence(Ordering::SeqCst);
            if let Some(monitor) = &self.monitor {
                monitor.end_direct_stores_to(physical);
            }
        }
        if self
            .code
            .insert(physical, CodePage { host, epoch })
            .is_some()
        {
            self.directory.unmark_code_page(host);
        }
    }

    /// No compiled code depends on the page any more.
    pub fn untrack(&mut self, physical: u64) {
        if let Some(page) = self.code.remove(&physical) {
            self.directory.unmark_code_page(page.host);
        }
    }

    /// Has the next [`Self::changes`] report every page with compiled code.
    pub fn recheck(&mut self) {
        self.recheck = true;
    }

    /// The pages with compiled code that were written since the last call.
    pub fn changes(&mut self) -> CodeChanges {
        if std::mem::take(&mut self.recheck) {
            return CodeChanges::Ranges(vec![(0, u64::MAX)]);
        }
        let epoch = self.directory.smc_epoch();
        if epoch == self.epoch {
            return CodeChanges::None;
        }
        self.epoch = epoch;
        let mut ranges = Vec::new();
        for (&physical, page) in &mut self.code {
            let written = self.directory.page_write_epoch(page.host);
            if written != page.epoch {
                page.epoch = written;
                ranges.push((physical, PAGE_SIZE as u64));
            }
        }
        if ranges.is_empty() {
            CodeChanges::None
        } else {
            CodeChanges::Ranges(ranges)
        }
    }
}

impl Drop for PhysicalPages {
    fn drop(&mut self) {
        for page in self.code.values() {
            self.directory.unmark_code_page(page.host);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x5000_0000;

    fn memory() -> Arc<GuestMemoryMmap> {
        Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(BASE), 0x3800)]).unwrap())
    }

    #[test]
    fn only_whole_pages_have_a_host_address() {
        let pages = PhysicalPages::new(memory());
        assert!(pages.readable(BASE + 0x2000).is_some());
        assert!(pages.readable(BASE + 0x3000).is_none());
        assert!(pages.readable(BASE - 0x1000).is_none());
    }

    #[test]
    fn stores_to_tracked_pages_are_reported_once() {
        let memory = memory();
        let monitor = MemoryDomain::for_memory(&memory).register();
        let mut pages = PhysicalPages::new(memory.clone());
        assert!(pages.writable(BASE).is_some());
        pages.track(BASE);
        assert!(pages.writable(BASE).is_none());
        assert!(pages.writable(BASE + 0x1000).is_some());
        let expected = CodeChanges::Ranges(vec![(BASE, PAGE_SIZE as u64)]);
        assert_eq!(pages.changes(), expected, "a new page is compared once");
        reservations::write(&memory, BASE + 0x1000, &[1]).unwrap();
        assert_eq!(pages.changes(), CodeChanges::None);
        reservations::write(&memory, BASE + 8, &[1]).unwrap();
        assert_eq!(pages.changes(), expected);
        assert_eq!(pages.changes(), CodeChanges::None);
        pages.untrack(BASE);
        reservations::write(&memory, BASE + 8, &[2]).unwrap();
        assert_eq!(pages.changes(), CodeChanges::None);
        let second = MemoryDomain::for_memory(&memory).register();
        assert!(pages.writable(BASE).is_none(), "two CPUs share the memory");
        drop((monitor, second));
    }

    #[test]
    fn code_is_compared_again_after_its_page_is_marked() {
        // Several CPUs, and one CPU beside a device.
        for cpus in [2, 1] {
            let memory = memory();
            let domain = MemoryDomain::for_memory(&memory);
            let monitors: Vec<_> = (0..cpus).map(|_| domain.register()).collect();
            let device = reservations::DeviceMemory::new(memory.clone());
            let mut pages = PhysicalPages::new(memory.clone());
            assert_eq!(pages.is_shared(), cpus == 2);
            let changed = CodeChanges::Ranges(vec![(BASE, PAGE_SIZE as u64)]);
            for _ in 0..2 {
                // The store comes too early for the mark to report it.
                device.write(BASE + 8, &[1]).unwrap();
                pages.track(BASE);
                assert_eq!(pages.changes(), changed);
                assert_eq!(pages.changes(), CodeChanges::None);
                device.write(BASE + 8, &[2]).unwrap();
                assert_eq!(pages.changes(), changed);
                pages.untrack(BASE);
            }
            drop(monitors);
        }
    }

    #[test]
    fn a_cpu_that_compiles_a_page_takes_it_from_the_others() {
        let memory = memory();
        let domain = MemoryDomain::for_memory(&memory);
        let (first, second) = (domain.register(), domain.register());
        let storing = PhysicalPages::for_monitor(memory.clone(), first.clone());
        let mut compiling = PhysicalPages::for_monitor(memory.clone(), second);
        // Write watches of other tests end all direct stores of the process.
        let writable = |pages: &PhysicalPages, page: u64| {
            while reservations::write_watches_active() {
                std::thread::yield_now();
            }
            pages.writable(page).is_some()
        };
        assert!(!writable(&storing, BASE), "no direct stores were announced");
        first.begin_direct_stores();
        assert!(writable(&storing, BASE));
        std::thread::scope(|scope| {
            let compiler = scope.spawn(|| {
                compiling.track(BASE);
                compiling
            });
            while writable(&storing, BASE) {
                std::thread::yield_now();
            }
            // The store happens before the compiler goes on.
            let host = storing.readable(BASE).unwrap();
            // SAFETY: the page is mapped and `host` is aligned to 4 KiB.
            let word = unsafe { std::sync::atomic::AtomicU32::from_ptr(host.cast()) };
            word.store(7, Ordering::Relaxed);
            first.end_direct_stores();
            let mut compiling = compiler.join().unwrap();
            let changed = CodeChanges::Ranges(vec![(BASE, PAGE_SIZE as u64)]);
            assert_eq!(compiling.changes(), changed);
            // The mark refuses the page after its mode allows direct stores.
            assert!(first.begin_direct_stores());
            for _ in 0..600 {
                first.write(&memory, BASE + 4, &[1]).unwrap();
                assert!(!writable(&storing, BASE));
            }
            assert!(writable(&storing, BASE + 0x1000));
            assert_eq!(compiling.changes(), changed);
            compiling.untrack(BASE);
            assert!(writable(&storing, BASE));
            first.end_direct_stores();
        });
    }
}
