//! Guest memory as the hart sees it: RAM and device windows for a machine
//! hart, a translated address space for a process hart.

use std::cell::Cell;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use rax_core::error::{GuestMemoryFault, MemoryAccessKind};
use rax_isa_riscv::memory::{AtomicOp, DeviceEffect, DeviceMoment};
use rax_isa_riscv::{MemError, MemResult, Memory};
use rax_memory::FlatTranslation;
use rax_memory::reservations::{Monitor, VcpuKick};
use vm_memory::{GuestAddress, GuestMemory, GuestMemoryMmap};

use super::native_memory::{NativeMemory, PAGE_SIZE};
use super::reservations::overlaps_uart;
use super::{EventSink, PendingEvent};
use crate::riscv::platform::{Access, Platform, UART_BASE, UART_LEN};

/// 16550 Line Status Register offset and the "ready to transmit" bits.
const LSR_OFFSET: u64 = 5;
const LSR_THRE_TEMT: u8 = 0x60;

/// Guest memory bridge: RAM via [`GuestMemoryMmap`], with the UART window
/// intercepted.
pub(super) struct GuestBridge {
    mem: Arc<GuestMemoryMmap>,
    exclusive: Monitor,
    pending: EventSink,
    tohost_addr: Arc<Mutex<Option<u64>>>,
    /// The bare-metal machine's UART window and HTIF `tohost` port. An
    /// embedder that owns the whole address space
    /// ([`RiscVVcpu::new_embedded`](super::RiscVVcpu::new_embedded)) sees
    /// ordinary guest memory there instead.
    devices_enabled: bool,
    platform: Option<Arc<Platform>>,
    hart: u32,
    native: NativeMemory,
    /// The controllers at the instruction that native code executes on a device.
    access: Option<Access>,
    /// That instruction produced an event.
    has_event: Cell<bool>,
}

impl std::fmt::Debug for GuestBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuestBridge").finish()
    }
}

#[inline]
pub(super) fn in_uart(addr: u64) -> bool {
    addr >= UART_BASE && addr < UART_BASE + UART_LEN
}

impl GuestBridge {
    pub fn new(
        mem: Arc<GuestMemoryMmap>,
        exclusive: Monitor,
        pending: EventSink,
        tohost_addr: Arc<Mutex<Option<u64>>>,
        devices_enabled: bool,
        platform: Option<Arc<Platform>>,
        hart: u32,
    ) -> Self {
        Self {
            mem,
            exclusive,
            pending,
            tohost_addr,
            devices_enabled,
            platform,
            hart,
            native: NativeMemory::default(),
            access: None,
            has_event: Cell::new(false),
        }
    }

    fn push_event(&self, event: PendingEvent) {
        self.has_event.set(true);
        self.pending.lock().unwrap().push_back(event);
    }

    /// Counter value for the current instruction if the clock does not contain
    /// the retirement before it yet.
    fn ticks(&self) -> Option<u64> {
        self.access.as_ref().map(|access| access.ticks)
    }

    #[inline]
    fn is_uart(&self, addr: u64) -> bool {
        self.devices_enabled && in_uart(addr)
    }

    fn is_tohost(&self, addr: u64) -> bool {
        self.devices_enabled && *self.tohost_addr.lock().unwrap() == Some(addr)
    }

    /// Whether a store must wait because native code is running and the store
    /// produces an event.
    fn defers_tohost(&self, addr: u64) -> bool {
        self.is_tohost(addr) && self.native.defers()
    }

    fn publish_tohost(&self, addr: u64, data: &[u8]) {
        if self.is_tohost(addr) {
            let mut raw = [0u8; 8];
            let len = data.len().min(raw.len());
            raw[..len].copy_from_slice(&data[..len]);
            let value = u64::from_le_bytes(raw);
            let event = if value == 1 {
                Some(PendingEvent::Shutdown)
            } else if value & 1 == 1 {
                Some(PendingEvent::Failure {
                    reason: format!("riscv tohost failure: value={value:#x} test={}", value >> 1),
                    halt: false,
                })
            } else if value != 0 {
                Some(PendingEvent::Failure {
                    reason: format!("unsupported riscv tohost value: {value:#x}"),
                    halt: false,
                })
            } else {
                None
            };
            if let Some(event) = event {
                self.push_event(event);
            }
        }
    }

    fn in_platform(&self, address: u64, size: usize) -> bool {
        self.platform
            .as_ref()
            .is_some_and(|platform| platform.claims(address, size))
    }

    fn has_platform_uart(&self) -> bool {
        self.devices_enabled
            && self
                .platform
                .as_ref()
                .is_some_and(|platform| platform.plic_enabled())
    }

    fn check_implicit_ram(&self, addr: u64, size: usize) -> MemResult<()> {
        if (self.devices_enabled && overlaps_uart(addr, size)) || self.in_platform(addr, size) {
            return Err(MemError::OutOfBounds { addr, size });
        }
        Ok(())
    }

    fn check_uart_window(&self, addr: u64, size: usize) -> MemResult<()> {
        if self.has_platform_uart()
            && overlaps_uart(addr, size)
            && (addr < UART_BASE
                || u128::from(addr) + size as u128 > u128::from(UART_BASE + UART_LEN))
        {
            return Err(MemError::OutOfBounds { addr, size });
        }
        Ok(())
    }
}

impl Memory for GuestBridge {
    fn probe_cache_block(&self, address: u64, size: usize, zero: bool) -> MemResult<()> {
        use rax_memory::reservations::{preflight_read, preflight_write};
        self.check_implicit_ram(address, size)?;
        let admission = if zero {
            preflight_write(&self.mem, address, size)
        } else {
            preflight_read(&self.mem, address, size)
                .or_else(|_| preflight_write(&self.mem, address, size))
        };
        admission.map_err(|_| MemError::OutOfBounds {
            addr: address,
            size,
        })
    }

    fn supports_sv39(&self) -> bool {
        self.platform
            .as_ref()
            .is_some_and(|platform| platform.sv39_enabled())
    }

    fn read_page_table_entry(&self, address: u64) -> MemResult<u64> {
        let mut bytes = [0; 8];
        self.read_translated_fetch(address, &mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn compare_exchange_page_table_entry(
        &mut self,
        address: u64,
        expected: u64,
        replacement: u64,
    ) -> MemResult<bool> {
        self.check_implicit_ram(address, 8)?;
        let old = self.exclusive.atomic(
            &self.mem,
            address,
            8,
            AtomicOp::CompareExchange {
                expected: expected.into(),
                replacement: replacement.into(),
            },
        )?;
        Ok(old == u128::from(expected))
    }

    fn read_translated_fetch(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        let size = bytes.len();
        let fault = |_| MemError::OutOfBounds {
            addr: address,
            size,
        };
        self.check_implicit_ram(address, size)?;
        self.exclusive
            .read_protected(&self.mem, address, bytes)
            .map_err(fault)
    }

    fn atomic(&mut self, address: u64, size: u8, operation: AtomicOp) -> MemResult<u128> {
        operation.validate(address, size)?;
        if (self.devices_enabled && overlaps_uart(address, usize::from(size)))
            || self.in_platform(address, usize::from(size))
            || self.defers_tohost(address)
        {
            return Err(MemError::OutOfBounds {
                addr: address,
                size: usize::from(size),
            });
        }
        let old = rax_isa_riscv::memory::shared::atomic(
            &self.mem,
            &self.exclusive,
            address,
            size,
            operation,
        )?;
        if let Some(new) = operation.replacement(old, size) {
            // The event describes this committed transaction, outside RAM locks.
            self.publish_tohost(address, &new.to_le_bytes()[..usize::from(size)]);
        }
        Ok(old)
    }

    fn load_reserved(&mut self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        if (self.devices_enabled && overlaps_uart(addr, buf.len()))
            || self.in_platform(addr, buf.len())
        {
            self.exclusive.clear();
            return Err(MemError::OutOfBounds {
                addr,
                size: buf.len(),
            });
        }
        rax_isa_riscv::memory::shared::load(&self.mem, &self.exclusive, addr, buf)
    }

    fn store_conditional(&mut self, addr: u64, data: &[u8], eligible: bool) -> MemResult<bool> {
        if (self.devices_enabled && overlaps_uart(addr, data.len()))
            || self.in_platform(addr, data.len())
        {
            self.exclusive.clear();
            return Err(MemError::OutOfBounds {
                addr,
                size: data.len(),
            });
        }
        if self.defers_tohost(addr) {
            return Err(MemError::OutOfBounds {
                addr,
                size: data.len(),
            });
        }
        let stored =
            rax_isa_riscv::memory::shared::store(&self.mem, &self.exclusive, addr, data, eligible)?;
        if stored {
            self.publish_tohost(addr, data);
        }
        Ok(stored)
    }

    fn clear_reservation(&mut self) {
        self.exclusive.clear();
    }

    fn probe(&self, addr: u64, size: usize, _write: bool) -> MemResult<()> {
        self.check_uart_window(addr, size)?;
        if self.in_platform(addr, size) {
            return self
                .platform
                .as_ref()
                .ok_or(MemError::OutOfBounds { addr, size })?
                .probe(addr, size);
        }
        if self.is_uart(addr) || self.mem.check_range(GuestAddress(addr), size) {
            Ok(())
        } else {
            Err(MemError::OutOfBounds { addr, size })
        }
    }

    fn read(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        let size = buf.len();
        self.check_uart_window(addr, size)?;
        let in_platform = self.in_platform(addr, size);
        if (in_platform || self.is_uart(addr)) && self.native.defers() {
            return Err(MemError::OutOfBounds { addr, size });
        }
        if in_platform {
            return self
                .platform
                .as_ref()
                .ok_or(MemError::OutOfBounds { addr, size })?
                .read_at(addr, buf, self.ticks());
        }
        if self.is_uart(addr) {
            if let Some(platform) = &self.platform
                && platform.read_uart(addr, buf)?
            {
                return Ok(());
            }
            for (i, b) in buf.iter_mut().enumerate() {
                let off = (addr + i as u64) - UART_BASE;
                *b = if off == LSR_OFFSET { LSR_THRE_TEMT } else { 0 };
            }
            return Ok(());
        }
        self.exclusive
            .read(&self.mem, addr, buf)
            .map_err(|_| MemError::OutOfBounds { addr, size })
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> MemResult<()> {
        let size = data.len();
        self.check_uart_window(addr, size)?;
        let in_platform = self.in_platform(addr, size);
        if (in_platform || self.is_uart(addr) || self.is_tohost(addr)) && self.native.defers() {
            return Err(MemError::OutOfBounds { addr, size });
        }
        if in_platform {
            return self
                .platform
                .as_ref()
                .ok_or(MemError::OutOfBounds { addr, size })?
                .write_at(addr, data, self.ticks());
        }
        if self.is_uart(addr) {
            self.push_event(PendingEvent::MmioWrite {
                addr,
                data: data.to_vec(),
            });
            return Ok(());
        }
        self.exclusive
            .write(&self.mem, addr, data)
            .map_err(|_| MemError::OutOfBounds { addr, size })?;
        self.publish_tohost(addr, data);
        Ok(())
    }

    fn fetch_u16(&self, addr: u64) -> MemResult<u16> {
        if self.in_platform(addr, 2) || self.has_platform_uart() && overlaps_uart(addr, 2) {
            return Err(MemError::OutOfBounds { addr, size: 2 });
        }
        let mut bytes = [0; 2];
        self.read(addr, &mut bytes)?;
        Ok(u16::from_le_bytes(bytes))
    }

    fn probe_fetch(&self, addr: u64) -> MemResult<u16> {
        self.check_implicit_ram(addr, 2)?;
        let mut bytes = [0; 2];
        self.exclusive
            .read(&self.mem, addr, &mut bytes)
            .map_err(|_| MemError::OutOfBounds { addr, size: 2 })?;
        Ok(u16::from_le_bytes(bytes))
    }

    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        self.check_implicit_ram(page, PAGE_SIZE).ok()?;
        let holds_tohost = || {
            self.devices_enabled
                && self
                    .tohost_addr
                    .lock()
                    .unwrap()
                    .is_some_and(|tohost| tohost.wrapping_sub(page) < PAGE_SIZE as u64)
        };
        if write && holds_tohost() {
            return None;
        }
        self.native
            .host_page(&self.mem, &self.exclusive, page, write)
    }

    fn defer_device_access(&mut self, on: bool) {
        self.native.set_deferring(on);
    }

    fn take_deferred_access(&mut self) -> bool {
        self.native.take_deferred()
    }

    fn begin_device_access(&mut self, moment: &DeviceMoment) -> bool {
        if let Some(platform) = &self.platform {
            self.access = platform.begin_access(self.hart, moment.unpublished);
            if self.access.is_none() {
                return false;
            }
        }
        self.has_event.set(false);
        self.native.admits_devices = true;
        true
    }

    fn end_device_access(&mut self) -> DeviceEffect {
        self.native.admits_devices = false;
        let mut effect = match (&self.platform, self.access.take()) {
            (Some(platform), Some(access)) => platform.end_access(self.hart, &access),
            _ => DeviceEffect::default(),
        };
        // The hart reports the event before it executes another instruction.
        effect.ends_slice |= self.has_event.get();
        effect
    }

    fn watch_code_page(&mut self, host_page: *const u8) {
        self.native.watch(&self.mem, &self.exclusive, host_page);
    }

    fn unwatch_code_page(&mut self, host_page: *const u8) {
        self.native.unwatch(host_page);
    }

    fn code_epoch(&self) -> u64 {
        self.native.epoch()
    }

    fn code_epoch_counter(&self) -> Option<&AtomicU64> {
        self.native.epoch_counter(&self.exclusive)
    }

    fn time_after(&self, retired: u64) -> Option<u64> {
        self.platform.as_ref()?.time_after(retired)
    }

    fn begin_direct_stores(&mut self, kick: &Arc<VcpuKick>) -> bool {
        self.native.begin_stores(&self.exclusive, kick)
    }

    fn end_direct_stores(&mut self) {
        self.exclusive.end_direct_stores();
    }

    fn take_store_revocation(&mut self) -> bool {
        self.exclusive.take_revocation()
    }

    fn shared_with_harts(&self) -> bool {
        !self.exclusive.domain().has_single_monitor()
    }
}

/// [`Memory`] for a user-mode hart: every access is translated and
/// permission-checked one 4 KiB page at a time, and the precise first
/// inaccessible byte of a failed access is recorded for the vCPU.
pub(super) struct UserBridge {
    pub(super) mem: Arc<GuestMemoryMmap>,
    pub(super) exclusive: Monitor,
    pub(super) translation: Arc<dyn FlatTranslation>,
    pub(super) last_fault: Arc<Mutex<Option<GuestMemoryFault>>>,
    native: NativeMemory,
}

impl std::fmt::Debug for UserBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UserBridge").finish()
    }
}

impl UserBridge {
    pub fn new(
        mem: Arc<GuestMemoryMmap>,
        exclusive: Monitor,
        translation: Arc<dyn FlatTranslation>,
        last_fault: Arc<Mutex<Option<GuestMemoryFault>>>,
    ) -> Self {
        Self {
            mem,
            exclusive,
            translation,
            last_fault,
            native: NativeMemory::default(),
        }
    }

    pub(super) fn fail(&self, fault: GuestMemoryFault, size: usize) -> MemError {
        *self.last_fault.lock().unwrap() = Some(fault);
        MemError::OutOfBounds {
            addr: fault.address,
            size,
        }
    }

    /// Translates each page of `[addr, addr + len)` and calls `f` with its
    /// guest-memory address and byte range within the access.
    fn pages(
        &self,
        addr: u64,
        len: usize,
        access: MemoryAccessKind,
        mut f: impl FnMut(u64, std::ops::Range<usize>) -> MemResult<()>,
    ) -> MemResult<()> {
        let mut done = 0usize;
        while done < len {
            let linear = addr.wrapping_add(done as u64);
            let chunk = ((0x1000 - (linear & 0xFFF)) as usize).min(len - done);
            let target = self
                .translation
                .translate(linear, access)
                .map_err(|fault| self.fail(fault, len - done))?;
            f(target, done..done + chunk)?;
            done += chunk;
        }
        Ok(())
    }

    fn load(&self, addr: u64, buf: &mut [u8], access: MemoryAccessKind) -> MemResult<()> {
        let len = buf.len();
        self.pages(addr, len, access, |target, range| {
            self.exclusive
                .read(&self.mem, target, &mut buf[range.clone()])
                .map_err(|_| {
                    self.fail(
                        GuestMemoryFault::unmapped(target, range.end - range.start, access),
                        len - range.start,
                    )
                })
        })
    }
}

impl Memory for UserBridge {
    fn atomic(&mut self, address: u64, size: u8, operation: AtomicOp) -> MemResult<u128> {
        operation.validate(address, size)?;
        let physical = self.atomic_address(address, usize::from(size))?;
        rax_isa_riscv::memory::shared::atomic(&self.mem, &self.exclusive, physical, size, operation)
            .map_err(|_| {
                self.fail(
                    GuestMemoryFault::unmapped(address, usize::from(size), MemoryAccessKind::Write),
                    usize::from(size),
                )
            })
    }

    fn load_reserved(&mut self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        let result = self
            .reserved_address(addr, buf.len(), MemoryAccessKind::Read)
            .and_then(|physical| {
                rax_isa_riscv::memory::shared::load(&self.mem, &self.exclusive, physical, buf)
            });
        if result.is_err() {
            self.exclusive.clear();
        }
        result
    }

    fn store_conditional(&mut self, addr: u64, data: &[u8], eligible: bool) -> MemResult<bool> {
        let result = self
            .reserved_address(addr, data.len(), MemoryAccessKind::Write)
            .and_then(|physical| {
                rax_isa_riscv::memory::shared::store(
                    &self.mem,
                    &self.exclusive,
                    physical,
                    data,
                    eligible,
                )
            });
        if result.is_err() {
            self.exclusive.clear();
        }
        result
    }

    fn clear_reservation(&mut self) {
        self.exclusive.clear();
    }

    fn probe(&self, addr: u64, size: usize, write: bool) -> MemResult<()> {
        let access = if write {
            MemoryAccessKind::Write
        } else {
            MemoryAccessKind::Read
        };
        self.pages(addr, size, access, |target, range| {
            if self
                .mem
                .check_range(GuestAddress(target), range.end - range.start)
            {
                Ok(())
            } else {
                Err(self.fail(
                    GuestMemoryFault::unmapped(target, range.end - range.start, access),
                    size - range.start,
                ))
            }
        })
    }

    fn read(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        self.load(addr, buf, MemoryAccessKind::Read)
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> MemResult<()> {
        // A store that faults on a later page publishes nothing.
        self.probe(addr, data.len(), true)?;
        let len = data.len();
        self.pages(addr, len, MemoryAccessKind::Write, |target, range| {
            self.exclusive
                .write(&self.mem, target, &data[range.clone()])
                .map_err(|_| {
                    self.fail(
                        GuestMemoryFault::unmapped(
                            target,
                            range.end - range.start,
                            MemoryAccessKind::Write,
                        ),
                        len - range.start,
                    )
                })
        })
    }

    fn fetch_u16(&self, addr: u64) -> MemResult<u16> {
        let mut parcel = [0u8; 2];
        self.load(addr, &mut parcel, MemoryAccessKind::Fetch)?;
        Ok(u16::from_le_bytes(parcel))
    }

    fn probe_fetch(&self, addr: u64) -> MemResult<u16> {
        let refused = MemError::OutOfBounds { addr, size: 2 };
        let mut parcel = [0u8; 2];
        for (offset, byte) in parcel.iter_mut().enumerate() {
            let linear = addr.wrapping_add(offset as u64);
            let target = self
                .translation
                .translate(linear, MemoryAccessKind::Fetch)
                .map_err(|_| refused)?;
            self.exclusive
                .read(&self.mem, target, std::slice::from_mut(byte))
                .map_err(|_| refused)?;
        }
        Ok(u16::from_le_bytes(parcel))
    }

    /// Pointers of a native slice end with it. The embedder does not change the
    /// translation while the hart executes. A page that only stores can access
    /// has none, because AMOs would read it.
    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        let translate = |access| self.translation.translate(page, access).ok();
        let physical = translate(MemoryAccessKind::Read)?;
        if write && translate(MemoryAccessKind::Write)? != physical {
            return None;
        }
        self.native
            .host_page(&self.mem, &self.exclusive, physical, write)
    }

    fn begin_direct_stores(&mut self, kick: &Arc<VcpuKick>) -> bool {
        self.native.begin_stores(&self.exclusive, kick)
    }

    fn end_direct_stores(&mut self) {
        self.exclusive.end_direct_stores();
    }

    fn take_store_revocation(&mut self) -> bool {
        self.exclusive.take_revocation()
    }

    fn watch_code_page(&mut self, host_page: *const u8) {
        self.native.watch(&self.mem, &self.exclusive, host_page);
    }

    fn unwatch_code_page(&mut self, host_page: *const u8) {
        self.native.unwatch(host_page);
    }

    fn code_epoch(&self) -> u64 {
        self.native.epoch()
    }

    fn code_epoch_counter(&self) -> Option<&AtomicU64> {
        self.native.epoch_counter(&self.exclusive)
    }

    fn shared_with_harts(&self) -> bool {
        !self.exclusive.domain().has_single_monitor()
    }
}
