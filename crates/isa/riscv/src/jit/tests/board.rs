//! Guest memory with supervisor translation, protected code and one device.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use rax_model_riscv::memory::{DeviceEffect, DeviceMoment};
use rax_model_riscv::{FlatMemory, MemError, MemResult, Memory, cause};

/// Base of the device registers.
pub const DEVICE: u64 = 0x1000_0000;
const DEVICE_LEN: u64 = 0x1000;
/// `instret` of the accessing instruction.
pub const COUNTER: u64 = DEVICE + 0x800;
/// Stores change the level of the machine external interrupt to bit 0.
pub const INTERRUPT: u64 = DEVICE + 0x808;
/// Accesses need the embedder.
pub const REQUEST: u64 = DEVICE + 0x810;
const MEIP: u64 = 1 << cause::INT_M_EXTERNAL;

/// Device state and controls that a test uses from outside the hart.
#[derive(Debug, Default)]
pub struct Controls {
    /// Offset and value of every device store.
    pub device_writes: Mutex<Vec<(u64, Vec<u8>)>>,
    /// Number of device loads. The value read is the number of earlier loads.
    pub device_reads: AtomicU64,
    /// Accesses refused because native code ran.
    pub deferrals: AtomicU64,
    /// End of the executable memory that refuses stores.
    pub protected_end: AtomicU64,
    /// Let native code access the device.
    pub admits: AtomicBool,
    /// Value of [`COUNTER`]. An embedder sets it before each step.
    pub instret: AtomicU64,
    pub interrupt: AtomicBool,
    /// Number of accesses of [`REQUEST`] that the embedder has not seen.
    pub requests: AtomicU64,
}

#[derive(Debug)]
pub struct Board {
    ram: FlatMemory,
    executable: Range<u64>,
    sv39: bool,
    defers: bool,
    deferred: AtomicBool,
    /// The level of the interrupt before an instruction that native code
    /// executes on the device.
    admitted: Option<bool>,
    controls: Arc<Controls>,
}

impl Board {
    /// RAM of `len` bytes at `base` that is executable in `executable`.
    pub fn new(base: u64, len: usize, executable: Range<u64>, sv39: bool) -> Self {
        Self {
            ram: FlatMemory::new(base, len),
            executable,
            sv39,
            defers: false,
            deferred: AtomicBool::new(false),
            admitted: None,
            controls: Arc::default(),
        }
    }

    pub fn controls(&self) -> Arc<Controls> {
        Arc::clone(&self.controls)
    }

    fn is_device(address: u64) -> bool {
        (DEVICE..DEVICE + DEVICE_LEN).contains(&address)
    }

    /// Whether the access must wait until native code has returned.
    fn defer(&self) -> bool {
        let defers = self.defers && self.admitted.is_none();
        if defers {
            self.deferred.store(true, Ordering::Relaxed);
            self.controls.deferrals.fetch_add(1, Ordering::Relaxed);
        }
        defers
    }

    fn check_fetch(&self, address: u64) -> MemResult<()> {
        if self.executable.contains(&address) {
            Ok(())
        } else {
            Err(refused(address, 2))
        }
    }

    fn is_protected(&self, address: u64) -> bool {
        address < self.controls.protected_end.load(Ordering::Relaxed)
            && address.wrapping_add(64) > self.executable.start
    }
}

fn refused(addr: u64, size: usize) -> MemError {
    MemError::OutOfBounds { addr, size }
}

impl Memory for Board {
    fn read(&self, address: u64, buffer: &mut [u8]) -> MemResult<()> {
        if !Self::is_device(address) {
            return self.ram.read(address, buffer);
        }
        if self.defer() {
            return Err(refused(address, buffer.len()));
        }
        let reads = self.controls.device_reads.fetch_add(1, Ordering::Relaxed);
        if address == REQUEST {
            self.controls.requests.fetch_add(1, Ordering::Relaxed);
        }
        let value = if address == COUNTER {
            self.controls.instret.load(Ordering::Relaxed)
        } else {
            reads
        };
        for (byte, value) in buffer.iter_mut().zip(value.to_le_bytes()) {
            *byte = value;
        }
        Ok(())
    }

    fn write(&mut self, address: u64, data: &[u8]) -> MemResult<()> {
        if self.is_protected(address) {
            return Err(refused(address, data.len()));
        }
        if !Self::is_device(address) {
            return self.ram.write(address, data);
        }
        if self.defer() {
            return Err(refused(address, data.len()));
        }
        match address {
            INTERRUPT => {
                let level = data[0] & 1 != 0;
                self.controls.interrupt.store(level, Ordering::Relaxed);
            }
            REQUEST => {
                self.controls.requests.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
        self.controls
            .device_writes
            .lock()
            .unwrap()
            .push((address - DEVICE, data.to_vec()));
        Ok(())
    }

    fn probe(&self, address: u64, size: usize, write: bool) -> MemResult<()> {
        if write && self.is_protected(address) {
            return Err(refused(address, size));
        }
        if Self::is_device(address) {
            return Ok(());
        }
        self.ram.probe(address, size, write)
    }

    fn supports_sv39(&self) -> bool {
        self.sv39
    }

    fn read_translated_fetch(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        self.check_fetch(address)?;
        self.ram.read(address, bytes)
    }

    fn fetch_u16(&self, address: u64) -> MemResult<u16> {
        self.check_fetch(address)?;
        self.ram.read_u16(address)
    }

    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        if write && self.is_protected(page) {
            return None;
        }
        self.ram.jit_ram_page_host_ptr(page, write)
    }

    fn defer_device_access(&mut self, on: bool) {
        self.defers = on;
    }

    fn take_deferred_access(&mut self) -> bool {
        self.deferred.swap(false, Ordering::Relaxed)
    }

    fn begin_device_access(&mut self, moment: &DeviceMoment) -> bool {
        if !self.controls.admits.load(Ordering::Relaxed) {
            return false;
        }
        self.controls
            .instret
            .store(moment.instret, Ordering::Relaxed);
        self.admitted = Some(self.controls.interrupt.load(Ordering::Relaxed));
        true
    }

    fn end_device_access(&mut self) -> DeviceEffect {
        let before = self.admitted.take();
        let level = self.controls.interrupt.load(Ordering::Relaxed);
        let line = |changed: bool| if changed { MEIP } else { 0 };
        DeviceEffect {
            asserted: line(level && before == Some(false)),
            deasserted: line(!level && before == Some(true)),
            ends_slice: self.controls.requests.load(Ordering::Relaxed) != 0,
        }
    }

    fn watch_code_page(&mut self, host_page: *const u8) {
        self.ram.watch_code_page(host_page);
    }

    fn unwatch_code_page(&mut self, host_page: *const u8) {
        self.ram.unwatch_code_page(host_page);
    }

    fn code_epoch(&self) -> u64 {
        self.ram.code_epoch()
    }

    fn code_epoch_counter(&self) -> Option<&AtomicU64> {
        self.ram.code_epoch_counter()
    }
}
