//! Rules under which native code may use host pointers into guest RAM.

use std::cell::Cell;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, OnceLock};

use rax_memory::atomic_ram::contiguous_host_ptr;
use rax_memory::code_pages::CodePageDirectory;
use rax_memory::reservations::{Monitor, VcpuKick, preflight_read, preflight_write};
use vm_memory::{GuestMemory, GuestMemoryMmap, GuestMemoryRegion};

pub(in crate::riscv) const PAGE_SIZE: usize = 4096;

/// Code pages that the hart's native code depends on, and the accesses of
/// devices that wait until the time of their instruction is known.
#[derive(Default)]
pub(in crate::riscv) struct NativeMemory {
    /// Looked up when a page is watched or a store pointer is handed out.
    directory: OnceLock<Arc<CodePageDirectory>>,
    watched: Vec<usize>,
    /// Where the monitor reports that store pointers became invalid.
    kick: Option<Arc<VcpuKick>>,
    deferring: bool,
    deferred: Cell<bool>,
    /// The current instruction can access devices although native code runs.
    pub admits_devices: bool,
}

impl NativeMemory {
    /// Refuse the access if native code is running, and record the refusal.
    pub fn defers(&self) -> bool {
        let defers = self.deferring && !self.admits_devices;
        if defers {
            self.deferred.set(true);
        }
        defers
    }

    pub fn set_deferring(&mut self, on: bool) {
        self.deferring = on;
        self.deferred.set(false);
    }

    pub fn take_deferred(&mut self) -> bool {
        self.deferred.take()
    }

    /// Let native code use store pointers until [`Monitor::end_direct_stores`].
    /// Returns whether earlier ones are invalid.
    pub fn begin_stores(&mut self, exclusive: &Monitor, kick: &Arc<VcpuKick>) -> bool {
        let is_known = self
            .kick
            .as_ref()
            .is_some_and(|known| Arc::ptr_eq(known, kick));
        if !is_known {
            exclusive.set_store_kick(kick.clone());
            self.kick = Some(kick.clone());
        }
        exclusive.begin_direct_stores()
    }

    fn directory(&self, memory: &GuestMemoryMmap) -> &CodePageDirectory {
        self.directory
            .get_or_init(|| CodePageDirectory::for_memory(memory))
    }

    /// The host address of the RAM page at `page`, if every byte of it can be
    /// read, or written without telling anyone.
    ///
    /// A direct store is not observed by reservations, write watches or code
    /// caches. The monitor of the hart refuses pages that need reports for the
    /// first two, and takes pointers back when that changes. A page with the
    /// source of native code is refused here, and [`Self::watch`] takes it from
    /// the harts that already have a pointer to it.
    pub fn host_page(
        &self,
        memory: &GuestMemoryMmap,
        exclusive: &Monitor,
        page: u64,
        write: bool,
    ) -> Option<*mut u8> {
        if page & (PAGE_SIZE as u64 - 1) != 0 {
            return None;
        }
        let admitted = if write {
            preflight_write(memory, page, PAGE_SIZE)
        } else {
            preflight_read(memory, page, PAGE_SIZE)
        };
        admitted.ok()?;
        let host = contiguous_host_ptr(memory, page, PAGE_SIZE)?;
        let is_direct = !write
            || exclusive.admits_direct_stores(host as usize)
                && !self.directory(memory).is_code_page(host as usize);
        is_direct.then_some(host)
    }

    /// Have every store to the page at `host_page` reported in [`Self::epoch`]
    /// from now on. The own pointers of the hart can become invalid as well.
    pub fn watch(&mut self, memory: &GuestMemoryMmap, exclusive: &Monitor, host_page: *const u8) {
        self.directory(memory)
            .mark_code_page(host_page as usize, None);
        self.watched.push(host_page as usize);
        if !exclusive.domain().has_several_monitors() {
            return;
        }
        // Another hart either finds the mark in `Self::host_page` or has a pointer
        // that this takes back.
        if let Some(address) = guest_address(memory, host_page as usize) {
            exclusive.end_direct_stores_to(address);
        }
    }

    pub fn unwatch(&mut self, host_page: *const u8) {
        let position = self
            .watched
            .iter()
            .position(|&watched| watched == host_page as usize);
        if let (Some(position), Some(directory)) = (position, self.directory.get()) {
            self.watched.swap_remove(position);
            directory.unmark_code_page(host_page as usize);
        }
    }

    /// Changes when a watched page was written.
    pub fn epoch(&self) -> u64 {
        self.directory
            .get()
            .map_or(0, |directory| directory.smc_epoch())
    }

    /// The word with [`Self::epoch`]. The directory does not learn of the stores
    /// of processors that have another view of the memory.
    pub fn epoch_counter(&self, exclusive: &Monitor) -> Option<&AtomicU64> {
        let directory = self.directory.get()?;
        let is_complete = !exclusive.domain().has_monitors_of_other_views();
        is_complete.then(|| directory.smc_epoch_counter())
    }
}

/// Address in `memory` of the byte at `host`.
fn guest_address(memory: &GuestMemoryMmap, host: usize) -> Option<u64> {
    memory.iter().find_map(|region| {
        let offset = host.checked_sub(region.as_ptr() as usize)? as u64;
        (offset < region.len()).then(|| region.start_addr().0 + offset)
    })
}

impl Drop for NativeMemory {
    fn drop(&mut self) {
        if let Some(directory) = self.directory.get() {
            for &host_page in &self.watched {
                directory.unmark_code_page(host_page);
            }
        }
    }
}
