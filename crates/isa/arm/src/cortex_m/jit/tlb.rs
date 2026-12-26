//! Host addresses of guest RAM pages for the inline accesses of native code.
//!
//! There is no address translation, so an entry only says that a page is plain
//! RAM. Entries for writes exist only for pages without compiled code and
//! without an exclusive reservation; a store to any other page takes the slow
//! path, which invalidates both.

use std::sync::OnceLock;

use rax_smir::abi::aarch64::{A64_FAST_TLB_MASK, A64_FAST_TLB_SIZE, A64FastTlbEntry};

/// One direct-mapped table.
pub(super) struct Table(Box<[A64FastTlbEntry; A64_FAST_TLB_SIZE]>);

impl Table {
    fn new() -> Self {
        Table(Box::new([A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE]))
    }

    fn slot(&mut self, page: u32) -> &mut A64FastTlbEntry {
        &mut self.0[(u64::from(page >> 12) & A64_FAST_TLB_MASK) as usize]
    }

    /// Maps the page at guest address `page` to `host`.
    pub fn insert(&mut self, page: u32, host: *mut u8) {
        debug_assert_eq!(page & 0xFFF, 0);
        *self.slot(page) = A64FastTlbEntry {
            vpage_tag: u64::from(page),
            host_addend: (host as u64).wrapping_sub(u64::from(page)),
        };
    }

    /// The host address of guest `address` if its page is mapped.
    pub fn host(&mut self, address: u32) -> Option<*mut u8> {
        let page = address & !0xFFF;
        let entry = self.slot(page);
        (entry.vpage_tag == u64::from(page))
            .then(|| entry.host_addend.wrapping_add(u64::from(address)) as *mut u8)
    }

    /// Drops the entry of the page at guest address `page`.
    pub fn remove(&mut self, page: u32) {
        let slot = self.slot(page);
        if slot.vpage_tag == u64::from(page) {
            *slot = A64FastTlbEntry::INVALID;
        }
    }

    pub fn clear(&mut self) {
        self.0.fill(A64FastTlbEntry::INVALID);
    }

    /// The table address native code probes.
    pub fn address(&self) -> u64 {
        self.0.as_ptr() as u64
    }
}

/// The address of a table without pages, with which every access takes the slow
/// path.
pub(super) fn no_pages() -> u64 {
    static NONE: OnceLock<Table> = OnceLock::new();
    NONE.get_or_init(Table::new).address()
}

pub(super) struct Tlb {
    pub read: Table,
    pub write: Table,
}

impl Tlb {
    pub fn new() -> Self {
        Tlb {
            read: Table::new(),
            write: Table::new(),
        }
    }

    pub fn clear(&mut self) {
        self.read.clear();
        self.write.clear();
    }
}
