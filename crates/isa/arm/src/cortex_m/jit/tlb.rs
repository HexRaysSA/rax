//! Host addresses of guest RAM pages for the inline accesses of native code.
//!
//! There is no address translation, so an entry only says that a page is plain
//! RAM. Entries for writes exist only for pages without compiled code and
//! without an exclusive reservation; a store to any other page takes the slow
//! path, which invalidates both.

use std::sync::OnceLock;

use rax_smir::abi::aarch64::A64FastTlbEntry;
use rax_smir::abi::aarch64::recent_pages::A64FastTlbTable;

/// One direct-mapped table, with the last page of each base register.
pub(super) struct Table(Box<A64FastTlbTable>);

impl Table {
    fn new() -> Self {
        Table(Box::new(A64FastTlbTable::EMPTY))
    }

    /// Maps the page at guest address `page` to `host`.
    pub fn insert(&mut self, page: u32, host: *mut u8) {
        debug_assert_eq!(page & 0xFFF, 0);
        self.0.insert(A64FastTlbEntry {
            vpage_tag: u64::from(page),
            host_addend: (host as u64).wrapping_sub(u64::from(page)),
        });
    }

    /// The host address of guest `address` if the table has an entry for its page.
    pub fn host(&self, address: u32) -> Option<*mut u8> {
        let address = u64::from(address);
        let entry = self.0.entry(address);
        (entry.vpage_tag == address & !0xFFF)
            .then(|| entry.host_addend.wrapping_add(address) as *mut u8)
    }

    /// Drops the page at guest address `page`.
    pub fn remove(&mut self, page: u32) {
        self.0.remove(page.into());
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// The table address native code probes.
    pub fn address(&self) -> u64 {
        self.0.address()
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
