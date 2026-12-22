//! Adapters between the BAR windows, guest RAM and the PCI device models.

use std::sync::{Arc, Mutex};

use vm_memory::GuestMemoryMmap;

use rax_devices::audio::ac97::Ac97;
use rax_devices::bus::{IoDevice, MmioDevice};
use rax_devices::storage::io_pool::IoPoolHandle;
use rax_devices::storage::{ahci, nvme};
use rax_devices::virtio::Mem;

/// Guest-memory DMA adapter for the PCI device models (e.g. the NVMe/AHCI
/// admin/command queues). Wraps the guest RAM mmap behind the device models'
/// `virtio::Mem` trait so a bus-master device can read/write guest physical
/// memory; the same mmap the CPU sees, so DMA is coherent.
pub(crate) struct GuestDmaMem(pub(crate) Arc<GuestMemoryMmap>);

impl Mem for GuestDmaMem {
    fn read(&self, gpa: u64, buf: &mut [u8]) -> bool {
        crate::memory::atomic_ram::read_bytes_relaxed(&self.0, gpa, buf).is_ok()
    }
    fn write(&mut self, gpa: u64, buf: &[u8]) -> bool {
        crate::memory::reservations::write(&self.0, gpa, buf).is_ok()
    }
}

/// NVMe registers. A doorbell write goes to the I/O workers when they run in
/// parallel, so the vCPU does not wait for the queued commands.
pub(super) struct AsyncNvmeMmio {
    pub(super) dev: Arc<Mutex<nvme::NvmeController<GuestDmaMem>>>,
    pub(super) io_pool: Arc<Mutex<Option<IoPoolHandle>>>,
}

impl MmioDevice for AsyncNvmeMmio {
    fn read(&mut self, addr: u64, data: &mut [u8]) {
        if let Ok(mut guard) = self.dev.lock() {
            guard.read(addr, data);
        }
    }

    fn write(&mut self, addr: u64, data: &[u8]) {
        let pool = self
            .io_pool
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .filter(|p| p.is_parallel());
        if let Some(pool) = pool {
            if addr >= nvme::REG_DOORBELL_BASE && (addr & 3) == 0 && data.len() == 4 {
                let value = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
                let needs_run = match self.dev.lock() {
                    Ok(mut guard) => guard.write_doorbell_deferred(addr, value),
                    Err(_) => false,
                };
                if needs_run {
                    let dev = self.dev.clone();
                    pool.submit(move || {
                        if let Ok(mut guard) = dev.lock() {
                            guard.process_pending_queues();
                        }
                    });
                }
                return;
            }
        }
        if let Ok(mut guard) = self.dev.lock() {
            guard.write(addr, data);
        }
    }
}

/// AHCI registers. A command-issue write goes to the I/O workers like an NVMe
/// doorbell.
pub(super) struct AsyncAhciMmio {
    pub(super) dev: Arc<Mutex<ahci::AhciController<GuestDmaMem>>>,
    pub(super) io_pool: Arc<Mutex<Option<IoPoolHandle>>>,
}

impl MmioDevice for AsyncAhciMmio {
    fn read(&mut self, addr: u64, data: &mut [u8]) {
        if let Ok(mut guard) = self.dev.lock() {
            guard.read(addr, data);
        }
    }

    fn write(&mut self, addr: u64, data: &[u8]) {
        let pool = self
            .io_pool
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .filter(|p| p.is_parallel());
        if let Some(pool) = pool {
            if addr == ahci::PORT_BASE + ahci::PX_CI && data.len() == 4 {
                let value = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
                let needs_run = match self.dev.lock() {
                    Ok(mut guard) => guard.queue_port_ci(value),
                    Err(_) => false,
                };
                if needs_run {
                    let dev = self.dev.clone();
                    pool.submit(move || {
                        if let Ok(mut guard) = dev.lock() {
                            guard.process_pending_commands();
                        }
                    });
                }
                return;
            }
        }
        if let Ok(mut guard) = self.dev.lock() {
            guard.write(addr, data);
        }
    }
}

/// AC'97 has two separate I/O BARs (the 16-bit codec mixer "NAM" and the
/// bus-master "NABM" register blocks). The PCI bridge maps one handler per BAR,
/// so the device is shared behind an Arc<Mutex<Ac97>> and exposed through two
/// thin window adapters that receive BAR-relative offsets.
type SharedAc97 = Arc<Mutex<Ac97>>;

/// BAR0 window: the 16-bit codec mixer (NAM). The bus dispatches byte-wise, so
/// each access maps to the appropriate byte of the 16-bit mixer register.
pub(super) struct Ac97NamWindow(pub(super) SharedAc97);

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
pub(super) struct Ac97NabmWindow(pub(super) SharedAc97);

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
