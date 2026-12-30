//! Guest RAM as a device uses it.
//!
//! A device that transfers data on its own runs beside the processors. Its
//! stores have to reach everybody who observes RAM: exclusive monitors, write
//! watches and the processors that compiled code from the replaced bytes.
//! [`DeviceMemory`] is the one place that does all of this for device models.

use std::sync::Arc;

use vm_memory::{GuestMemoryError, GuestMemoryMmap};

use super::MemoryDomain;
use crate::atomic_ram;

/// The RAM that a device model reads and writes.
///
/// It keeps the monitors of the memory, whose lookup takes a lock and an
/// allocation, so a device should create it once and not for every transfer.
#[derive(Clone, Debug)]
pub struct DeviceMemory {
    memory: Arc<GuestMemoryMmap>,
    domain: Arc<MemoryDomain>,
}

impl DeviceMemory {
    /// `memory` must have the same regions as the memory of the processors, or
    /// they do not learn of replaced code. A Hexagon board with VTCM adds a
    /// region to the memory that it passes to its processors.
    pub fn new(memory: Arc<GuestMemoryMmap>) -> Self {
        DeviceMemory {
            domain: MemoryDomain::for_memory(&memory),
            memory,
        }
    }

    /// Copy guest RAM at `address` to `bytes`.
    pub fn read(&self, address: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryError> {
        atomic_ram::read_bytes_relaxed(&self.memory, address, bytes)
    }

    /// Copy `bytes` to guest RAM at `address`, and report the store after the
    /// bytes are in RAM. Nothing is stored if a part of the range is no RAM.
    ///
    /// Stores of one thread become visible in their order, so a guest that sees
    /// the completion entry of a request also sees the data. Its architecture
    /// can still require a barrier for that.
    ///
    /// Reporting does not call into device models. The caller can hold the lock
    /// of its device.
    pub fn write(&self, address: u64, bytes: &[u8]) -> Result<(), GuestMemoryError> {
        self.domain.write(&self.memory, address, bytes)?;
        self.domain.device_journal().add(address, bytes.len());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::VcpuKick;
    use super::super::write_watch::gate::with_watches;
    use super::*;
    use crate::code_pages::CodePageDirectory;
    use rax_core::sync::kick::kick_bits;
    use vm_memory::{GuestAddress, GuestMemory, GuestMemoryRegion};

    const PAGE: usize = 4096;

    /// Two pages, a gap and one page.
    fn memory() -> Arc<GuestMemoryMmap> {
        let ranges = [(GuestAddress(0), 2 * PAGE), (GuestAddress(0x1_0000), PAGE)];
        Arc::new(GuestMemoryMmap::from_ranges(&ranges).unwrap())
    }

    fn host(memory: &GuestMemoryMmap, address: u64) -> usize {
        let region = memory.find_region(GuestAddress(address)).unwrap();
        region.as_ptr() as usize + (address - region.start_addr().0) as usize
    }

    #[test]
    fn a_transfer_reports_the_code_pages_that_it_replaces() {
        let memory = memory();
        let device = DeviceMemory::new(memory.clone());
        let directory = CodePageDirectory::for_memory(&memory);
        let kick = Arc::new(VcpuKick::new());
        directory.register_kick(&kick);
        let second = host(&memory, PAGE as u64);
        directory.mark_code_page(second, Some(&kick));

        let epoch = directory.page_write_epoch(second);
        device.write(0, &[1; PAGE]).unwrap();
        assert_eq!(directory.page_write_epoch(second), epoch);
        assert_eq!(kick.peek(), 0);

        // The last byte of the transfer is the first one of the code page.
        device.write(1, &[2; PAGE]).unwrap();
        assert_eq!(directory.page_write_epoch(second), epoch + 1);
        let requests = kick_bits::SMC | kick_bits::TLB;
        assert_eq!(kick.take(requests), requests);
        let mut bytes = [0; 2];
        device.read(PAGE as u64, &mut bytes).unwrap();
        assert_eq!(bytes, [2, 0]);

        // A transfer that leaves RAM changes and reports nothing.
        assert!(device.write(PAGE as u64, &[3; PAGE + 1]).is_err());
        assert_eq!(kick.peek(), 0);
        device.read(PAGE as u64, &mut bytes).unwrap();
        assert_eq!(bytes, [2, 0]);
        directory.unmark_code_page(second);
    }

    #[test]
    fn a_transfer_ends_reservations_and_is_seen_by_write_watches() {
        let _gate = with_watches();
        let memory = memory();
        let device = DeviceMemory::new(memory.clone());
        let domain = MemoryDomain::for_memory(&memory);
        let monitor = domain.register();
        let watch = domain.watch_writes(0x100, 8).unwrap();
        monitor.read_exclusive(&memory, 0x100, 4).unwrap();
        assert!(watch.snapshot().unwrap().is_none());
        device.write(0x104, &[0]).unwrap();
        assert!(!monitor.write_exclusive(&memory, 0x100, &[1; 4]).unwrap());
        assert!(watch.snapshot().unwrap().is_some());
    }

    #[test]
    fn the_journal_has_every_transfer() {
        let memory = memory();
        let device = DeviceMemory::new(memory.clone());
        let domain = MemoryDomain::for_memory(&memory);
        domain.device_journal().set(true);
        device.write(0x100, &[1; 4]).unwrap();
        assert!(device.write(2 * PAGE as u64 - 1, &[1; 4]).is_err());
        // A store of a processor is not one of a device.
        domain.write(&memory, 0x200, &[1; 4]).unwrap();
        device.write(0x1_0000, &[1]).unwrap();
        let ranges = domain.device_journal().take();
        assert_eq!(ranges, [(0x100, 4), (0x1_0000, 1)]);
        domain.device_journal().set(false);
    }

    #[test]
    fn a_restored_checkpoint_reports_the_code_pages_that_it_changes() {
        let memory = memory();
        let directory = CodePageDirectory::for_memory(&memory);
        let kick = Arc::new(VcpuKick::new());
        directory.register_kick(&kick);
        let page = host(&memory, 0x1_0000);
        directory.mark_code_page(page, Some(&kick));
        let epoch = directory.page_write_epoch(page);
        let domain = MemoryDomain::for_memory(&memory);

        domain.freeze().write(0x1_0000, &[0; PAGE]).unwrap();
        assert_eq!(directory.page_write_epoch(page), epoch, "same bytes");
        domain.freeze().write(0, &[1; PAGE]).unwrap();
        assert_eq!(directory.page_write_epoch(page), epoch, "another page");
        domain.freeze().write(0x1_0000, &[1; PAGE]).unwrap();
        assert_eq!(directory.page_write_epoch(page), epoch + 1);
        assert_ne!(kick.peek() & kick_bits::SMC, 0);
        directory.unmark_code_page(page);
    }

    #[test]
    fn a_processor_is_not_kicked_for_its_own_stores() {
        let memory = memory();
        let directory = CodePageDirectory::for_memory(&memory);
        let kicks = [VcpuKick::new(), VcpuKick::new()].map(Arc::new);
        for kick in &kicks {
            directory.register_kick(kick);
        }
        let page = host(&memory, 0);
        directory.mark_code_page(page, None);
        kicks[0].take_all();
        kicks[1].take_all();
        let epoch = directory.page_write_epoch(page);
        MemoryDomain::for_memory(&memory)
            .write_from(&memory, 8, &[1], Some(&kicks[0]))
            .unwrap();
        assert_eq!(directory.page_write_epoch(page), epoch + 1);
        assert_eq!(kicks[0].peek(), 0);
        assert_ne!(kicks[1].peek() & kick_bits::SMC, 0);
        directory.unmark_code_page(page);
    }
}
