//! Kinds and records of guest memory accesses for those who observe them.

use rax_core::stops::StopRanges;

/// Intent of a guest memory access, used by `VCpu::translate_addr` to select
/// the correct permission check when walking translation structures, and to tag
/// recorded accesses ([`MemRecord`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MemAccess {
    /// Data read.
    Read,
    /// Data write.
    Write,
    /// Instruction fetch.
    Exec,
}

/// A single recorded guest memory access, surfaced to embedders via per-access
/// memory hooks. Produced by backends that implement `VCpu::set_mem_recording`
/// and collected through `VCpu::drain_mem_records`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemRecord {
    /// Kind of access: [`MemAccess::Read`], [`MemAccess::Write`], or
    /// [`MemAccess::Exec`] (instruction fetch).
    pub access: MemAccess,
    /// Guest virtual/linear address of the access.
    pub addr: u64,
    /// Access width in bytes.
    pub size: u8,
    /// The value read or written, little-endian, truncated to 64 bits (the low
    /// 8 bytes for wider vector accesses; 0 for fetches).
    pub value: u64,
    /// Address of the instruction that performed the access, when the backend
    /// knows it. Instruction-fetch records carry the fetch address. Backends
    /// that do not track RIP per access report zero.
    pub rip: u64,
}

/// The accesses that somebody observes, by the address of their first byte.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemWatch {
    /// Loads and stores.
    pub data: StopRanges,
    /// Instruction fetches.
    pub fetches: StopRanges,
}

impl MemWatch {
    /// Whether an access of the kind `access` at `address` has to be recorded.
    pub fn records(&self, access: MemAccess, address: u64) -> bool {
        match access {
            MemAccess::Read | MemAccess::Write => self.data.contains(address),
            MemAccess::Exec => self.fetches.contains(address),
        }
    }

    /// Whether a load or store that begins in the page at `page` can have to be
    /// recorded.
    pub fn has_data_in_page(&self, page: u64) -> bool {
        self.data.meets(page, page | 0xFFF)
    }

    /// Whether a load or store that begins between the addresses `first` and
    /// `last` can have to be recorded.
    pub fn has_data_in(&self, first: u64, last: u64) -> bool {
        self.data.meets(first, last)
    }

    /// Whether an instruction fetch in the page at `page` can have to be
    /// recorded.
    pub fn has_fetches_in_page(&self, page: u64) -> bool {
        self.fetches.meets(page, page | 0xFFF)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_watch_separates_data_from_fetches() {
        let watch = MemWatch {
            data: StopRanges::new([(0x1FF8, 0x2003)]),
            fetches: StopRanges::of_addresses([0x5000]),
        };
        for access in [MemAccess::Read, MemAccess::Write] {
            assert!(!watch.records(access, 0x1FF7));
            assert!(watch.records(access, 0x1FF8));
            assert!(watch.records(access, 0x2003));
            assert!(!watch.records(access, 0x2004));
            assert!(!watch.records(access, 0x5000));
        }
        assert!(watch.records(MemAccess::Exec, 0x5000));
        assert!(!watch.records(MemAccess::Exec, 0x2000));
        let pages = [0x0000, 0x1000, 0x2000, 0x3000, 0x5000];
        assert_eq!(
            pages.map(|page| watch.has_data_in_page(page)),
            [false, true, true, false, false]
        );
        assert_eq!(
            pages.map(|page| watch.has_fetches_in_page(page)),
            [false, false, false, false, true]
        );
        assert!(watch.has_data_in(0x1FF0, 0x1FF8));
        assert!(!watch.has_data_in(0x1FF0, 0x1FF7));
        assert!(!watch.has_data_in(0x2004, 0x2FFF));
    }
}
