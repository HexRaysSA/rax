//! Guest RAM behind the memory interfaces of the bus-master device models.
//!
//! [`DeviceMemory`] tells processors when a transfer replaces compiled code or
//! reserved bytes. A machine that connects a device model to guest RAM uses it
//! instead of an adapter of its own, which could omit these reports.

use rax_memory::reservations::DeviceMemory;

use crate::{audio::ac97, network::e1000, usb::uhci, virtio};

macro_rules! implement_bus_master_memory {
    ($($interface:path),*) => {$(
        impl $interface for DeviceMemory {
            fn read(&self, gpa: u64, buf: &mut [u8]) -> bool {
                DeviceMemory::read(self, gpa, buf).is_ok()
            }

            fn write(&mut self, gpa: u64, buf: &[u8]) -> bool {
                DeviceMemory::write(self, gpa, buf).is_ok()
            }
        }
    )*};
}

implement_bus_master_memory!(ac97::Mem, e1000::Mem, uhci::Mem, virtio::Mem);

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rax_core::sync::kick::{VcpuKick, kick_bits};
    use rax_memory::code_pages::CodePageDirectory;
    use vm_memory::{GuestAddress, GuestMemory, GuestMemoryMmap, GuestMemoryRegion};

    use super::*;

    /// Whether `transfer` replaces the code page at 0x1000 and reports it.
    fn reports_replaced_code(transfer: impl FnOnce(&mut DeviceMemory)) -> bool {
        let ranges = [(GuestAddress(0), 0x4000)];
        let memory = Arc::new(GuestMemoryMmap::from_ranges(&ranges).unwrap());
        let directory = CodePageDirectory::for_memory(&memory);
        let kick = Arc::new(VcpuKick::new());
        directory.register_kick(&kick);
        let ram = memory.find_region(GuestAddress(0)).unwrap();
        directory.mark_code_page(ram.as_ptr() as usize + 0x1000, Some(&kick));
        let mut device = DeviceMemory::new(memory.clone());
        transfer(&mut device);
        let mut bytes = [0; 4];
        device.read(0x1000, &mut bytes).unwrap();
        assert_ne!(bytes, [0; 4], "the transfer did not reach the page");
        kick.peek() & kick_bits::SMC != 0
    }

    #[test]
    fn every_bus_master_interface_reports_replaced_code() {
        assert!(reports_replaced_code(|memory| {
            assert!(ac97::Mem::write(memory, 0xFFE, &[1; 8]));
        }));
        assert!(reports_replaced_code(|memory| {
            assert!(e1000::Mem::write(memory, 0xFFE, &[1; 8]));
        }));
        assert!(reports_replaced_code(|memory| {
            assert!(uhci::Mem::write(memory, 0xFFE, &[1; 8]));
        }));
        assert!(reports_replaced_code(|memory| {
            assert!(virtio::Mem::write(memory, 0xFFE, &[1; 8]));
        }));
    }
}
