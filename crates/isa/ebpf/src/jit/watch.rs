//! Stores to compiled instructions.

use rax_model_ebpf::EbpfMemFault;
use rax_model_ebpf::decode::{AtomicKind, EbpfMemWidth};
use rax_state::Endian;

use crate::memory::{EbpfMemory, MemoryView};

/// Whether `len` bytes at `address` touch one of the guest byte ranges
/// `[start, end)`, which are ascending and disjoint.
pub(super) fn overlaps(ranges: &[(u64, u64)], address: u64, len: usize) -> bool {
    let end = address.saturating_add(len as u64);
    let following = ranges.partition_point(|&(_, range_end)| range_end <= address);
    ranges.get(following).is_some_and(|&(start, _)| start < end)
}

/// Forwards to a memory and records stores to compiled instructions.
pub(super) struct WatchedMemory<'a> {
    inner: &'a mut dyn EbpfMemory,
    /// Compiled guest ranges, ascending and disjoint.
    code: &'a [(u64, u64)],
    /// Whether a store overlapped `code`.
    pub code_written: bool,
}

impl<'a> WatchedMemory<'a> {
    pub fn new(inner: &'a mut dyn EbpfMemory, code: &'a [(u64, u64)]) -> Self {
        Self {
            inner,
            code,
            code_written: false,
        }
    }

    fn record(&mut self, address: u64, len: usize) {
        self.code_written |= overlaps(self.code, address, len);
    }
}

impl EbpfMemory for WatchedMemory<'_> {
    fn fetch_bytes(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), EbpfMemFault> {
        self.inner.fetch_bytes(addr, buf)
    }

    fn atomic(
        &mut self,
        addr: u64,
        width: EbpfMemWidth,
        endian: Endian,
        kind: AtomicKind,
        operand: u64,
        expected: u64,
    ) -> Result<u64, EbpfMemFault> {
        self.record(addr, width.bytes());
        self.inner
            .atomic(addr, width, endian, kind, operand, expected)
    }

    fn read_bytes(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), EbpfMemFault> {
        self.inner.read_bytes(addr, buf)
    }

    fn write_bytes(&mut self, addr: u64, data: &[u8]) -> Result<(), EbpfMemFault> {
        self.record(addr, data.len());
        self.inner.write_bytes(addr, data)
    }

    fn load(
        &mut self,
        addr: u64,
        width: EbpfMemWidth,
        sign_extend: bool,
        endian: Endian,
    ) -> Result<u64, EbpfMemFault> {
        self.inner.load(addr, width, sign_extend, endian)
    }

    fn store(
        &mut self,
        addr: u64,
        val: u64,
        width: EbpfMemWidth,
        endian: Endian,
    ) -> Result<(), EbpfMemFault> {
        self.record(addr, width.bytes());
        self.inner.store(addr, val, width, endian)
    }

    fn native_view(&mut self, view: &mut MemoryView) -> bool {
        self.inner.native_view(view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_memory::{GuestAddress, GuestMemoryMmap};

    #[test]
    fn overlap_uses_half_open_ranges() {
        let ranges = [(8, 24), (40, 48), (u64::MAX - 7, u64::MAX)];
        for (address, len, expected) in [
            (0, 8, false),
            (0, 9, true),
            (16, 1, true),
            (23, 1, true),
            (24, 16, false),
            (24, 17, true),
            (47, 8, true),
            (48, 8, false),
            (u64::MAX - 7, 8, true),
        ] {
            assert_eq!(overlaps(&ranges, address, len), expected, "{address:#x}");
        }
        assert!(!overlaps(&[], 0, 8));
    }

    #[test]
    fn stores_to_code_are_recorded() {
        let mut memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x1000)]).unwrap();
        let code = [(0x100, 0x110)];
        let mut watched = WatchedMemory::new(&mut memory, &code);
        let little = Endian::Little;
        watched.store(0x110, 1, EbpfMemWidth::B8, little).unwrap();
        watched.write_bytes(0xf8, &[0; 8]).unwrap();
        watched
            .load(0x100, EbpfMemWidth::B8, false, little)
            .unwrap();
        assert!(!watched.code_written);
        let add = AtomicKind::Add { fetch: false };
        watched
            .atomic(0x108, EbpfMemWidth::B8, little, add, 1, 0)
            .unwrap();
        assert!(watched.code_written);
    }
}
