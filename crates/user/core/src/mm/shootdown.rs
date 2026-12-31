//! Changes of the address space while other CPUs run in it.
//!
//! CPUs keep host pointers of pages and compiled code, and use them without a
//! look at the page table. A system call that takes a page or an access away
//! must not return before that is over, as Linux waits for the interprocessor
//! interrupts of its TLB shootdown: another thread that learns about the call
//! through memory would otherwise still see the old page.
//!
//! A change first alters the page table under the mapping lock. It then notes
//! what it has taken away, and calls the CPUs that can have it, see
//! [`HeldPages`]. After the lock is released, [`AddressSpace::complete`] waits
//! for their answers. CPUs that are not in the guest compare
//! [`AddressSpace::mapping_epoch`] and [`AddressSpace::code_epoch`] before they
//! enter it again.

use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::sync::{Arc, MutexGuard, PoisonError, Weak};

use rax_core::sync::{VcpuKick, kick_bits};

use super::held_pages::HeldPages;
use super::pagetable::{PTE_COW, PTE_TRACK_PRIVATE, PTE_VALID};
use super::{AddressSpace, Perms};

/// The accesses that a CPU can keep for a page with this entry, so that it does
/// not ask the address space again.
///
/// - A page that is shared until its first write gets another frame then, so a
///   CPU asks for it at each access.
/// - Stores to code and to pages with a pending private copy are recorded.
#[inline]
pub(super) fn direct_accesses(entry: u64) -> Perms {
    if entry & PTE_VALID == 0 {
        return Perms::empty();
    }
    let mut accesses = Perms::from_bits_truncate(entry as u8 & Perms::all().bits());
    if entry & PTE_COW != 0 {
        accesses &= Perms::EXEC;
    }
    if accesses.contains(Perms::EXEC) || entry & PTE_TRACK_PRIVATE != 0 {
        accesses -= Perms::WRITE;
    }
    accesses
}

/// The accesses that a change of page-table entries has ended: those that CPUs
/// have kept, and stores that they have asked for one by one.
#[derive(Clone, Copy, Debug, Default)]
#[must_use]
pub(super) struct Shootdown {
    ended: Perms,
    /// What the change has requested from running CPUs.
    requests: u32,
}

impl Shootdown {
    /// Notes that the page of `entry` was removed or got another frame.
    pub(super) fn note_removed(&mut self, entry: u64) {
        self.ended |= direct_accesses(entry);
    }

    /// Replaces the entry in `slot` by what `update` makes of it, unless that is
    /// `None`, and notes the change.
    pub(super) fn note_update(&mut self, slot: &AtomicU64, update: impl Fn(u64) -> Option<u64>) {
        if let Ok(old) = slot.fetch_update(Ordering::AcqRel, Ordering::Acquire, &update)
            && let Some(new) = update(old)
        {
            self.note_changed(old, new);
        }
    }

    /// Notes that a page with `old` has the entry `new` now.
    fn note_changed(&mut self, old: u64, new: u64) {
        self.ended |= direct_accesses(old) - direct_accesses(new);
        // A CPU asks for each store to code and to a tracked page, but it can be
        // between the answer to the old entry and the store.
        let write = u64::from(Perms::WRITE.bits());
        let ends_stores = new & write == 0 || new & !old & PTE_TRACK_PRIVATE != 0;
        if old & PTE_VALID != 0 && old & write != 0 && ends_stores {
            self.ended |= Perms::WRITE;
        }
    }

    /// Whether code could have run in one of the pages, and cannot any more.
    fn has_code(self) -> bool {
        self.ended.contains(Perms::EXEC)
    }
}

impl std::ops::BitOrAssign for Shootdown {
    fn bitor_assign(&mut self, other: Self) {
        self.ended |= other.ended;
        self.requests |= other.requests;
    }
}

/// A CPU that executes in the address space.
pub(super) struct SpaceCpu {
    kick: Weak<VcpuKick>,
    /// Whether the CPU can run while the address space changes.
    is_called: bool,
    /// Absent if the CPU does not tell which pages it uses.
    held: Option<Arc<HeldPages>>,
}

impl AddressSpace {
    fn cpus(&self) -> MutexGuard<'_, Vec<SpaceCpu>> {
        self.inner
            .cpus
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// A handle for the CPU with this kick alone. It notes the pages that the
    /// CPU gets from it, so that changes of other pages do not concern the CPU.
    /// Every address that the CPU uses has to come from this handle.
    pub fn for_cpu(&self, kick: &Arc<VcpuKick>) -> Self {
        let held = Arc::new(HeldPages::new());
        let mut cpus = self.cpus();
        cpus.retain(|cpu| cpu.kick.strong_count() > 0);
        cpus.push(SpaceCpu {
            kick: Arc::downgrade(kick),
            is_called: false,
            held: Some(held.clone()),
        });
        drop(cpus);
        AddressSpace {
            inner: self.inner.clone(),
            held: Some(held),
        }
    }

    /// Request answers through `kick` when mappings or code change while the CPU
    /// runs, see [`VcpuKick`]. A CPU without this runs only while nothing
    /// changes.
    pub fn register_kick(&self, kick: &Arc<VcpuKick>) {
        let mut cpus = self.cpus();
        cpus.retain(|cpu| cpu.kick.strong_count() > 0);
        let mut known = cpus.iter_mut();
        match known.find(|cpu| cpu.kick.as_ptr() == Arc::as_ptr(kick)) {
            Some(cpu) => cpu.is_called = true,
            None => cpus.push(SpaceCpu {
                kick: Arc::downgrade(kick),
                is_called: true,
                held: None,
            }),
        }
    }

    /// A number that changes whenever a populated page was removed or moved, lost
    /// the right to be written, or lost another access that
    /// [`Self::jit_ram_page_host_ptr`] had admitted. A CPU can keep the pointers of
    /// these functions between runs while the number stays the same. The number
    /// of a handle [for a CPU](Self::for_cpu) stays the same when the change
    /// does not concern this CPU.
    pub fn mapping_epoch(&self) -> u64 {
        let epoch = match &self.held {
            Some(held) => held.epoch(),
            None => self.inner.mapping_epoch.load(Ordering::Acquire),
        };
        // Stores that nobody observes are admitted without a monitor.
        epoch << 1 | u64::from(self.observes_stores())
    }

    /// The word with [`Self::code_epoch`], for generated code that compares it.
    /// It misses the changes that [`Self::has_shared_code`] is about.
    pub fn code_epoch_counter(&self) -> &AtomicU64 {
        &self.inner.epoch
    }

    /// Notes that the CPU of this handle is about to look up the page at
    /// `address`.
    #[inline]
    pub(super) fn note_held(&self, address: u64) {
        if let Some(held) = &self.held {
            held.note(address);
        }
    }

    /// States that the CPU of this handle has dropped every address that it got
    /// from the handle.
    pub fn forget_held_pages(&self) {
        if let Some(held) = &self.held {
            held.clear();
        }
    }

    /// Record what `change` has ended in `[start, start + len)`, for CPUs that
    /// enter the guest from now on, and call those that run. This precedes the
    /// release of the frames: a CPU that saw the old number has pinned the
    /// reclamation epoch before.
    pub(super) fn publish(&self, change: &mut Shootdown, start: u64, len: u64) {
        if change.ended.is_empty() {
            return;
        }
        let has_code = change.has_code();
        self.inner.mapping_epoch.fetch_add(1, Ordering::AcqRel);
        if has_code {
            self.record_code_change(start, len);
        }
        let requests = if has_code {
            kick_bits::TLB | kick_bits::SMC
        } else {
            kick_bits::TLB
        };
        // Pairs with the barrier of `HeldPages::note`.
        fence(Ordering::SeqCst);
        self.cpus().retain(|cpu| {
            let Some(kick) = cpu.kick.upgrade() else {
                return false;
            };
            let is_concerned = match &cpu.held {
                // Compiled code runs without a look at its page.
                Some(held) if has_code => {
                    held.revoke_all();
                    true
                }
                Some(held) => held.revoke(start, len),
                None => true,
            };
            if is_concerned && cpu.is_called {
                kick.raise(requests);
                change.requests |= requests;
            }
            true
        });
    }

    /// Return when no CPU uses what `change` has ended. The caller holds no
    /// lock of this address space, because running CPUs can need it before they
    /// answer.
    pub(super) fn complete(&self, change: Shootdown) {
        if change.requests != 0 {
            self.ebr_domain().synchronize(change.requests);
        }
    }

    /// Let each running CPU pass a memory barrier, as `membarrier` requires it.
    /// With `code`, they also execute what was stored to code before.
    pub fn synchronize_cpus(&self, code: bool) {
        if code && self.has_shared_code() {
            // Nobody has reported the stores through another mapping.
            self.record_code_change(0, self.va_limit());
        }
        self.interrupt_cpus(if code {
            kick_bits::SMC
        } else {
            // A CPU looks at its reservations then and keeps its pointers.
            kick_bits::STORES
        });
    }

    /// Raise `requests` in every CPU, and wait for those in the guest.
    pub(super) fn interrupt_cpus(&self, requests: u32) {
        self.request(requests);
        self.ebr_domain().synchronize(requests);
    }

    /// Raise `requests` in every CPU of the address space that can run.
    pub(super) fn request(&self, requests: u32) {
        for cpu in self.cpus().iter().filter(|cpu| cpu.is_called) {
            if let Some(kick) = cpu.kick.upgrade() {
                kick.raise(requests);
            }
        }
    }
}
