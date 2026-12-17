//! RISC-V RAM RMWs share the same locks as tracked writes and exclusive rights.
use super::{Monitor, preflight_read, preflight_write};
use crate::isa::riscv::memory::{AtomicOp, MemError, MemResult};
use vm_memory::GuestMemoryMmap;

impl Monitor {
    pub(crate) fn atomic(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        size: u8,
        operation: AtomicOp,
    ) -> MemResult<u128> {
        operation.validate(address, size)?;
        let length = usize::from(size);
        let fault = |_| MemError::OutOfBounds {
            addr: address,
            size: length,
        };
        // Admission cannot perform a device callback or mutate RAM. Both
        // permissions apply even when a Zacas comparison later misses.
        preflight_read(memory, address, length).map_err(fault)?;
        preflight_write(memory, address, length).map_err(fault)?;
        let wakes = {
            let mut domain = self.domain.lock();
            let mut bytes = [0; 16];
            super::atomic_ram::read_bytes_relaxed(memory, address, &mut bytes[..length])
                .map_err(fault)?;
            let old = u128::from_le_bytes(bytes);
            let mut wakes = Vec::new();
            if let Some(new) = operation.replacement(old, size) {
                self.domain
                    .invalidate_collecting(&mut domain, address, length, &mut wakes);
                super::atomic_ram::write_bytes_relaxed(
                    memory,
                    address,
                    &new.to_le_bytes()[..length],
                )
                .map_err(fault)?;
            }
            (old, wakes)
        };
        super::notify_invalidated_kicks(wakes.1);
        crate::vm::memory::code_pages::CodePageDirectory::for_memory(memory)
            .notify_write_memory(memory, address, length, None);
        Ok(wakes.0)
    }
}
