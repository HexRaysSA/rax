//! Bus ownership, port and MMIO dispatch, and the adapters that connect device
//! models to them.
use super::*;

pub(super) mod bus_owner;
pub(super) mod mmio;
pub mod pci;
pub(super) mod port_io;

pub(super) const SERIAL_BASE: u16 = 0x3f8;
pub(super) const PL011_MMIO_LEN: u64 = 0x1000;

/// Physical aperture diverted from RAM to PCI BAR-mapped MMIO when the optional
/// PCI devices are attached. Chosen high (just below the IOAPIC/HPET/LAPIC fixed
/// MMIO at 0xFEC00000+) so it sits above the guest's RAM and per-CPU overflow
/// window, and inside the 32-bit PCI memory window the kernel advertises.
pub(super) const PCI_MMIO_AP_BASE: u64 = 0xFC00_0000;
pub(super) const PCI_MMIO_AP_END: u64 = 0xFE00_0000;

/// Guest-memory DMA adapter for the PCI device models (e.g. the NVMe/AHCI
/// admin/command queues). Wraps the guest RAM mmap behind the device models'
/// `virtio::Mem` trait so a bus-master device can read/write guest physical
/// memory; the same mmap the CPU sees, so DMA is coherent.
pub(super) struct GuestDmaMem(pub(super) Arc<vm_memory::GuestMemoryMmap>);

impl crate::devices::virtio::Mem for GuestDmaMem {
    fn read(&self, gpa: u64, buf: &mut [u8]) -> bool {
        crate::memory::atomic_ram::read_bytes_relaxed(&self.0, gpa, buf).is_ok()
    }
    fn write(&mut self, gpa: u64, buf: &[u8]) -> bool {
        crate::memory::reservations::write(&self.0, gpa, buf).is_ok()
    }
}

/// AC'97 has two separate I/O BARs (the 16-bit codec mixer "NAM" and the
/// bus-master "NABM" register blocks). The PCI bridge maps one handler per BAR,
/// so the device is shared behind an Arc<Mutex<Ac97>> and exposed through two
/// thin window adapters that receive BAR-relative offsets.
type SharedAc97 = Arc<std::sync::Mutex<crate::devices::ac97::Ac97>>;

/// BAR0 window: the 16-bit codec mixer (NAM). The bus dispatches byte-wise, so
/// each access maps to the appropriate byte of the 16-bit mixer register.
struct Ac97NamWindow(SharedAc97);
impl IoDevice for Ac97NamWindow {
    fn read(&mut self, off: u16) -> u8 {
        match self.0.lock() {
            Ok(d) => {
                let word = d.mixer_read(off & !1);
                if off & 1 == 0 {
                    word as u8
                } else {
                    (word >> 8) as u8
                }
            }
            Err(_) => 0xff,
        }
    }
    fn write(&mut self, off: u16, value: u8) {
        if let Ok(mut d) = self.0.lock() {
            let reg = off & !1;
            let cur = d.mixer_read(reg);
            let new = if off & 1 == 0 {
                (cur & 0xFF00) | u16::from(value)
            } else {
                (cur & 0x00FF) | (u16::from(value) << 8)
            };
            d.mixer_write(reg, new);
        }
    }
}

/// BAR1 window: the bus-master register block (NABM).
struct Ac97NabmWindow(SharedAc97);
impl IoDevice for Ac97NabmWindow {
    fn read(&mut self, off: u16) -> u8 {
        self.0.lock().map(|d| d.nabm_read_u8(off)).unwrap_or(0xff)
    }
    fn write(&mut self, off: u16, value: u8) {
        if let Ok(mut d) = self.0.lock() {
            d.nabm_write_u8(off, value);
        }
    }
}

/// Wrapper to make Pit implement IoDevice via shared reference
pub(super) struct PitDevice {
    pit: Arc<std::sync::Mutex<Pit>>,
}

impl PitDevice {
    pub(super) fn new(pit: Arc<std::sync::Mutex<Pit>>) -> Self {
        PitDevice { pit }
    }
}

impl IoDevice for PitDevice {
    fn read(&mut self, port: u16) -> u8 {
        if let Ok(mut pit) = self.pit.lock() {
            pit.read(port)
        } else {
            0xFF
        }
    }

    fn write(&mut self, port: u16, value: u8) {
        if let Ok(mut pit) = self.pit.lock() {
            pit.write(port, value);
        }
    }
}
