//! Guest memory behind the byte helpers of the extension state.
//!
//! The stores of an instruction reach memory together when all its operations
//! have completed, so an instruction that faults late has written nothing.

use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::abi::aarch64::x86_guest::{
    X86A64ExtState, X86A64ProbeBytes, X86A64ReadBytes, X86A64WriteBytes,
};
use rax_smir::ir::memory::{MemoryError, SmirMemory};
use rax_smir::ir::types::{AtomicOp, FenceKind, GuestAddr, MemWidth, MemoryOrder};

/// Largest access of the byte helpers.
const MAX_ACCESS: usize = 64;

/// Bytes that one call of the write helper stores.
pub(super) struct Store {
    address: GuestAddr,
    length: usize,
    bytes: [u8; MAX_ACCESS],
}

impl Store {
    /// Whether `data` begins where the store ends and fits into it.
    fn can_append(&self, address: GuestAddr, data: &[u8]) -> bool {
        self.address.wrapping_add(self.length as u64) == address
            && self.length + data.len() <= MAX_ACCESS
    }

    fn append(&mut self, data: &[u8]) {
        self.bytes[self.length..][..data.len()].copy_from_slice(data);
        self.length += data.len();
    }

    fn overlaps(&self, address: GuestAddr, length: usize) -> bool {
        address.wrapping_sub(self.address) < self.length as u64
            || self.address.wrapping_sub(address) < length as u64
    }
}

pub(super) struct ByteHelperMemory<'a> {
    state: *mut Aarch64GuestRegs,
    read: u64,
    write: u64,
    probe: u64,
    stores: &'a mut Vec<Store>,
}

// SAFETY: `SmirMemory` requires `Send`, but the value lives only for one call of
// `execute` and never leaves its thread.
unsafe impl Send for ByteHelperMemory<'_> {}

impl<'a> ByteHelperMemory<'a> {
    /// Memory of the region that `state` belongs to. `stores` is a buffer
    /// without meaningful contents.
    ///
    /// # Safety
    ///
    /// `state` and the helper pointers of `ext` must stay valid while the result
    /// is in use, and no reference to `state` or `ext` may be live during a call
    /// of its methods.
    pub(super) unsafe fn new(
        state: *mut Aarch64GuestRegs,
        ext: &X86A64ExtState,
        stores: &'a mut Vec<Store>,
    ) -> Self {
        stores.clear();
        Self {
            state,
            read: ext.read_bytes_fn,
            write: ext.write_bytes_fn,
            probe: ext.probe_bytes_fn,
            stores,
        }
    }

    /// Perform all stores. Returns false, and performs none of them, if one is
    /// refused.
    pub(super) fn commit(self) -> bool {
        if self.stores.len() > 1 {
            let is_refused = |store: &Store| self.probe(store.address, store.length, true).is_err();
            if self.stores.iter().any(is_refused) {
                return false;
            }
        }
        // SAFETY: the extension state holds valid helper pointers.
        let write: X86A64WriteBytes = unsafe { core::mem::transmute(self.write) };
        self.stores.iter().all(|store| {
            let bytes = store.bytes.as_ptr();
            // SAFETY: the helper reads `length` bytes, at most those of `bytes`.
            unsafe { write(self.state, store.address, bytes, store.length as u64) != 0 }
        })
    }

    fn refused(&self, addr: GuestAddr, write: bool) -> MemoryError {
        MemoryError::AccessViolation { addr, write }
    }
}

impl SmirMemory for ByteHelperMemory<'_> {
    fn read(&mut self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), MemoryError> {
        // No instruction reads what it has stored.
        if self.stores.iter().any(|it| it.overlaps(addr, buf.len())) {
            return Err(self.refused(addr, false));
        }
        // SAFETY: the extension state holds valid helper pointers.
        let read: X86A64ReadBytes = unsafe { core::mem::transmute(self.read) };
        let mut addr = addr;
        for chunk in buf.chunks_mut(MAX_ACCESS) {
            // SAFETY: the helper writes at most `chunk.len()` bytes.
            let done = unsafe { read(self.state, addr, chunk.as_mut_ptr(), chunk.len() as u64) };
            if done == 0 {
                return Err(self.refused(addr, false));
            }
            addr = addr.wrapping_add(chunk.len() as u64);
        }
        Ok(())
    }

    fn write(&mut self, addr: GuestAddr, data: &[u8]) -> Result<(), MemoryError> {
        let mut addr = addr;
        for chunk in data.chunks(MAX_ACCESS) {
            match self.stores.last_mut() {
                Some(last) if last.can_append(addr, chunk) => last.append(chunk),
                _ => {
                    let mut store = Store {
                        address: addr,
                        length: 0,
                        bytes: [0; MAX_ACCESS],
                    };
                    store.append(chunk);
                    self.stores.push(store);
                }
            }
            addr = addr.wrapping_add(chunk.len() as u64);
        }
        Ok(())
    }

    fn probe(&self, addr: GuestAddr, size: usize, write: bool) -> Result<(), MemoryError> {
        // SAFETY: the extension state holds valid helper pointers.
        let probe: X86A64ProbeBytes = unsafe { core::mem::transmute(self.probe) };
        // SAFETY: the helper only checks the range.
        if unsafe { probe(self.state, addr, size as u64, u64::from(write)) } == 0 {
            return Err(self.refused(addr, write));
        }
        Ok(())
    }

    fn atomic_load(
        &mut self,
        addr: GuestAddr,
        _size: MemWidth,
        _order: MemoryOrder,
    ) -> Result<u64, MemoryError> {
        // The byte helpers cannot perform atomic accesses.
        Err(self.refused(addr, false))
    }

    fn atomic_store(
        &mut self,
        addr: GuestAddr,
        _value: u64,
        _size: MemWidth,
        _order: MemoryOrder,
    ) -> Result<(), MemoryError> {
        Err(self.refused(addr, true))
    }

    fn compare_and_swap(
        &mut self,
        addr: GuestAddr,
        _expected: u64,
        _new: u64,
        _size: MemWidth,
        _success_order: MemoryOrder,
        _failure_order: MemoryOrder,
    ) -> Result<(u64, bool), MemoryError> {
        Err(self.refused(addr, true))
    }

    fn atomic_rmw(
        &mut self,
        addr: GuestAddr,
        _op: AtomicOp,
        _operand: u64,
        _size: MemWidth,
        _order: MemoryOrder,
    ) -> Result<u64, MemoryError> {
        Err(self.refused(addr, true))
    }

    fn load_exclusive(&mut self, addr: GuestAddr, _size: MemWidth) -> Result<u64, MemoryError> {
        Err(self.refused(addr, false))
    }

    fn store_exclusive(
        &mut self,
        addr: GuestAddr,
        _value: u64,
        _size: MemWidth,
    ) -> Result<bool, MemoryError> {
        Err(self.refused(addr, true))
    }

    fn clear_exclusive(&mut self) {}

    fn fence(&mut self, _kind: FenceKind) {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }
}
