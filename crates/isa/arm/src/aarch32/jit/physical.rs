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
//!
//! The TCMs of a CPU and the ROM of its board are no RAM of the machine. No
//! device and no other CPU accesses them, and [`PrivatePage`] describes their
//! pages.

use super::{CodeChanges, PAGE_SIZE};
use crate::aarch32::memory::tcm::TcmState;
use rax_memory::code_pages::CodePageDirectory;
use rax_memory::reservations::{self, MemoryDomain, Monitor};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};
use vm_memory::{GuestAddress, GuestMemory, GuestMemoryMmap, GuestMemoryRegion};

/// The first identity of a [`PrivatePage`]. Physical addresses have 40 bits at
/// most.
const PRIVATE_PAGES: u64 = 1 << 40;
/// Distance between the identities of two private memories.
const PRIVATE_MEMORY_SIZE: u64 = 1 << 32;

/// A page of memory that only the CPU accesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrivatePage {
    identity: u64,
    host: *mut u8,
    is_writable: bool,
}

impl PrivatePage {
    fn new(memory: u64, offset: u32, host: *mut u8, is_writable: bool) -> Self {
        PrivatePage {
            identity: PRIVATE_PAGES + memory * PRIVATE_MEMORY_SIZE + u64::from(offset),
            host,
            is_writable,
        }
    }

    /// The page of the TCM that serves instruction fetches or data accesses
    /// at the modified virtual address `address`. It is valid while
    /// [`TcmState::sram_addresses`] has the same value.
    pub fn of_tcm(tcm: &mut TcmState, address: u32, is_fetch: bool) -> Option<Self> {
        let data = if is_fetch {
            None
        } else {
            tcm.dtcm.host_page(address)
        };
        let (memory, (offset, host)) = match data {
            Some(page) => (0, page),
            None => (1, tcm.itcm.host_page(address)?),
        };
        Some(Self::new(memory, offset, host, true))
    }

    /// The page at `offset` in the ROM `image`, if the image has all of it.
    /// It is valid until the image moves.
    pub fn of_rom(image: &[u8], offset: usize) -> Option<Self> {
        let page = image.get(offset..offset + PAGE_SIZE)?;
        Some(Self::new(2, offset as u32, page.as_ptr().cast_mut(), false))
    }
}

/// The memory behind a guest page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backing {
    /// RAM of the machine at this physical address.
    Ram(u64),
    Private(PrivatePage),
}

impl Backing {
    /// A number that no other page has.
    pub fn identity(&self) -> u64 {
        match self {
            Backing::Ram(physical) => *physical,
            Backing::Private(page) => page.identity,
        }
    }
}

struct CodePage {
    host: usize,
    /// The write epoch up to which stores were reported.
    epoch: u64,
}

/// The private pages with compiled code.
#[derive(Default)]
struct PrivateCode {
    pages: HashSet<u64>,
    /// The number of writes to private memory at the last query.
    writes: u64,
    has_changed: bool,
}

/// The RAM pages of one CPU and the code it compiled from them.
pub struct PhysicalPages {
    memory: Arc<GuestMemoryMmap>,
    directory: Arc<CodePageDirectory>,
    domain: Arc<MemoryDomain>,
    /// The monitor of the CPU, if it announces its direct stores.
    monitor: Option<Monitor>,
    code: HashMap<u64, CodePage>,
    private_code: PrivateCode,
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
            private_code: PrivateCode::default(),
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

    /// The host address of a page for loads or for stores. Stores to a page
    /// with compiled code or to ROM have none.
    pub fn host(&self, page: Backing, write: bool) -> Option<*mut u8> {
        match page {
            Backing::Ram(physical) if write => self.writable(physical),
            Backing::Ram(physical) => self.readable(physical),
            Backing::Private(page) => {
                let has_code = self.private_code.pages.contains(&page.identity);
                (!write || page.is_writable && !has_code).then_some(page.host)
            }
        }
    }

    /// Whether loads or stores of the CPU anywhere in the page have no effect
    /// besides that on the memory and on compiled code.
    pub fn is_ram(&self, page: Backing, write: bool) -> bool {
        match page {
            Backing::Ram(physical) => self.readable(physical).is_some(),
            Backing::Private(page) => !write || page.is_writable,
        }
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

    /// Copies a page.
    pub fn read(&self, page: Backing, bytes: &mut [u8; PAGE_SIZE]) -> bool {
        use vm_memory::Bytes;
        match page {
            Backing::Ram(physical) => {
                self.readable(physical).is_some()
                    && self
                        .memory
                        .read_slice(bytes, GuestAddress(physical))
                        .is_ok()
            }
            Backing::Private(page) => {
                // SAFETY: The owner of the memory has just made `page` from
                // a borrow of all its bytes, and only the thread of the CPU
                // accesses them.
                *bytes = unsafe { page.host.cast::<[u8; PAGE_SIZE]>().read() };
                true
            }
        }
    }

    /// Compiled code now depends on the page with this
    /// [identity](Backing::identity).
    pub fn track(&mut self, identity: u64) {
        if identity >= PRIVATE_PAGES {
            self.private_code.pages.insert(identity);
            return;
        }
        let physical = identity;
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
    pub fn untrack(&mut self, identity: u64) {
        self.private_code.pages.remove(&identity);
        if let Some(page) = self.code.remove(&identity) {
            self.directory.unmark_code_page(page.host);
        }
    }

    /// Notes how often the interpreter has written private memory. If it has
    /// since the last call, the next [`Self::changes`] report the private
    /// pages with compiled code.
    pub fn follow_private_writes(&mut self, writes: u64) {
        self.private_code.has_changed |= self.private_code.writes != writes;
        self.private_code.writes = writes;
    }

    /// Has the next [`Self::changes`] report every page with compiled code.
    pub fn recheck(&mut self) {
        self.recheck = true;
    }

    /// The pages with compiled code that were written since the last call.
    pub fn changes(&mut self) -> CodeChanges {
        let has_private_change = std::mem::take(&mut self.private_code.has_changed);
        if std::mem::take(&mut self.recheck) {
            return CodeChanges::Ranges(vec![(0, u64::MAX)]);
        }
        let epoch = self.directory.smc_epoch();
        if epoch == self.epoch && !has_private_change {
            return CodeChanges::None;
        }
        let mut ranges = Vec::new();
        if has_private_change {
            let pages = self.private_code.pages.iter();
            ranges.extend(pages.map(|&identity| (identity, PAGE_SIZE as u64)));
        }
        if epoch != self.epoch {
            self.epoch = epoch;
            for (&physical, page) in &mut self.code {
                let written = self.directory.page_write_epoch(page.host);
                if written != page.epoch {
                    page.epoch = written;
                    ranges.push((physical, PAGE_SIZE as u64));
                }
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
    fn private_pages_follow_the_count_of_writes() {
        let mut pages = PhysicalPages::new(memory());
        let mut tcm = TcmState::default();
        assert_eq!(PrivatePage::of_tcm(&mut tcm, 0x8000, true), None);
        tcm.itcm.write_region_reg(0x8001);
        tcm.dtcm.write_region_reg(0x1_0001);
        let code = PrivatePage::of_tcm(&mut tcm, 0x9004, true).unwrap();
        let data = PrivatePage::of_tcm(&mut tcm, 0x1_1000, false).unwrap();
        assert_eq!(PrivatePage::of_tcm(&mut tcm, 0x1_1000, true), None);
        assert_eq!(PrivatePage::of_tcm(&mut tcm, 0x9ffc, false), Some(code));
        let [code, data] = [code, data].map(Backing::Private);
        assert_ne!(code.identity(), data.identity());

        assert!(tcm.try_write_data(0x9ffc, &[1, 2, 3, 4]));
        let mut bytes = [0; PAGE_SIZE];
        assert!(pages.read(code, &mut bytes));
        assert_eq!(bytes[0xffc..], [1, 2, 3, 4]);

        assert!(pages.host(code, true).is_some());
        pages.track(code.identity());
        assert_eq!(pages.host(code, true), None);
        assert!(pages.host(code, false).is_some());
        assert!(pages.host(data, true).is_some());
        let changed = CodeChanges::Ranges(vec![(code.identity(), PAGE_SIZE as u64)]);
        pages.follow_private_writes(tcm.writes());
        assert_eq!(pages.changes(), changed);
        assert_eq!(pages.changes(), CodeChanges::None);
        pages.follow_private_writes(tcm.writes());
        assert_eq!(pages.changes(), CodeChanges::None);
        assert!(tcm.try_write_data(0x1_0000, &[1]));
        pages.follow_private_writes(tcm.writes());
        assert_eq!(pages.changes(), changed, "the count has no address");
        pages.untrack(code.identity());
        assert!(pages.host(code, true).is_some());
        assert!(tcm.try_write_data(0x9000, &[1]));
        pages.follow_private_writes(tcm.writes());
        assert_eq!(pages.changes(), CodeChanges::None);
    }

    #[test]
    fn a_rom_has_pages_for_loads_only() {
        let pages = PhysicalPages::new(memory());
        let image = vec![7; 2 * PAGE_SIZE + 5];
        let page = PrivatePage::of_rom(&image, PAGE_SIZE).unwrap();
        let page = Backing::Private(page);
        let host = image.as_ptr().wrapping_add(PAGE_SIZE);
        assert_eq!(pages.host(page, false), Some(host.cast_mut()));
        assert_eq!(pages.host(page, true), None);
        assert!(pages.is_ram(page, false) && !pages.is_ram(page, true));
        assert_eq!(PrivatePage::of_rom(&image, 2 * PAGE_SIZE), None);
        assert_eq!(PrivatePage::of_rom(&[], 0), None);
    }

    #[test]
    fn stores_to_tracked_pages_are_reported_once() {
        let memory = memory();
        let monitor = MemoryDomain::for_memory(&memory).register();
        let mut pages = PhysicalPages::new(memory.clone());
        assert!(pages.writable(BASE).is_some());
        pages.track(BASE);
        assert!(pages.writable(BASE).is_none());
        assert!(pages.is_ram(Backing::Ram(BASE), true));
        assert!(!pages.is_ram(Backing::Ram(BASE - 0x1000), false));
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
