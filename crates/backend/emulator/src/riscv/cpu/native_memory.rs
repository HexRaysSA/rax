//! Rules under which native code may use host pointers into guest RAM.

use std::cell::Cell;
use std::sync::{Arc, OnceLock};

use rax_memory::atomic_ram::contiguous_host_ptr;
use rax_memory::code_pages::CodePageDirectory;
use rax_memory::reservations::{Monitor, VcpuKick, preflight_read, preflight_write};
use vm_memory::GuestMemoryMmap;

pub(in crate::riscv) const PAGE_SIZE: usize = 4096;

/// Code pages that the hart's native code depends on, and the accesses that
/// native code must leave to the interpreter.
#[derive(Default)]
pub(in crate::riscv) struct NativeMemory {
    /// Looked up when a page is watched or a store pointer is handed out.
    directory: OnceLock<Arc<CodePageDirectory>>,
    watched: Vec<usize>,
    /// Where the monitor reports that store pointers became invalid.
    kick: Option<Arc<VcpuKick>>,
    deferring: bool,
    deferred: Cell<bool>,
}

impl NativeMemory {
    /// Refuse the access if native code is running, and record the refusal.
    pub fn defers(&self) -> bool {
        if self.deferring {
            self.deferred.set(true);
        }
        self.deferring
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
    /// source of native code is refused here. Another hart can compile code
    /// from a page that this hart already has a pointer to, and learns of the
    /// stores by comparing the source after its next `FENCE.I`.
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

    pub fn watch(&mut self, memory: &GuestMemoryMmap, host_page: *const u8) {
        self.directory(memory)
            .mark_code_page(host_page as usize, None);
        self.watched.push(host_page as usize);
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
