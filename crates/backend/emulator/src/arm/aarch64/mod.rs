//! AArch64 vCPU: drives the software [`rax_isa_arm::aarch64::AArch64Cpu`]
//! system emulator over guest memory and maps its exits onto [`VcpuExit`].
//!
//! Guest memory is bridged through [`GuestBridge`], an [`ArmMemory`] over the
//! VMM's [`GuestMemoryMmap`] with two device windows intercepted:
//!
//! - the GICv3 distributor/redistributor frames are routed into the CPU's
//!   shared [`Gic`] model (the same instance the ICC system registers act on),
//! - the PL011 window is serviced synchronously against the VMM's shared
//!   [`Pl011`] device, so console TX appears immediately and RX state is the
//!   one the VMM feeds from the host terminal. After every UART access the
//!   bridge re-mirrors the UART interrupt level onto GIC SPI 33.
//!
//! PSCI calls (the device tree advertises `method = "hvc"`) surface as
//! [`CpuExit::Hvc`]/[`CpuExit::Smc`] and are implemented here.
//!
//! [`Aarch64Vcpu::new_user`] builds a process-level (user-mode) vCPU for
//! embedders that implement the operating system themselves: it executes at
//! EL0, translates every access through a [`FlatTranslation`] that enforces
//! page permissions, and reports `SVC` as [`VcpuExit::SystemCall`] and other
//! synchronous exceptions as [`Error::GuestEvent`] instead of taking them to
//! EL1 (see [`A64UserTrap`]).

mod bridge;
mod checkpoint;
pub mod cluster;
mod exclusive;
mod psci;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use tracing::debug;
use vm_memory::{Bytes, GuestAddress, GuestMemory, GuestMemoryMmap, GuestMemoryRegion};

use rax_contracts::{MemAccess, MemRecord, MemWatch, OwnerChanges, StopRanges, VCpu, VcpuExit};
use rax_core::attempt::AttemptLog;
use rax_core::error::{Error, GuestMemoryFault, MemoryAccessKind, MemoryFaultKind, Result};
use rax_core::sync::{VcpuKick, kick_bits};
use rax_devices::interrupt::gic::Gic;
use rax_devices::serial::pl011::{Pl011, Pl011MmioDevice};
use rax_isa_arm::aarch64::cpu::Aarch64ClusterCoherency;
use rax_isa_arm::aarch64::{AArch64Config, AArch64Cpu};
use rax_memory::FlatTranslation;
use rax_memory::log::AccessLog;
use rax_memory::reservations::OpenedGranule;
use rax_model_arm::common::cpu::{AccessType, ArmCpu, ArmError, CpuExit};
use rax_model_arm::common::memory::{ArmMemory, MemResult, MemoryError, MmioHandler};
use rax_platform::arm_virt::{
    AARCH64_GICD_BASE, AARCH64_GICR_HIGH_BASE, AARCH64_UART_BASE as UART_BASE, AARCH64_UART_IRQ,
    GICD_SIZE, GICR_SIZE_PER_CPU as GICR_SIZE, UART_SIZE, aarch64_redist_frame,
    aarch64_redist_regions,
};
use rax_state::snapshot::CpuState;

/// Instructions executed per `run()` call before yielding to the VMM loop
/// (console polling, checkpoint hotkeys). ~1-2ms of guest time.
const BATCH: u32 = 65_536;

/// What an atomic operation does to its location.
const READ_WRITE: [MemoryAccessKind; 2] = [MemoryAccessKind::Read, MemoryAccessKind::Write];

/// Boot-debug physical watchpoint (RAX_WATCH=hex PA): the bridge flags a hit,
/// the run loop attributes it to the guest PC.
static WATCH_HIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn watch_addr() -> Option<u64> {
    static ADDR: OnceLock<Option<u64>> = OnceLock::new();
    *ADDR.get_or_init(|| {
        std::env::var("RAX_WATCH")
            .ok()
            .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok())
    })
}

/// Boot-debug register tracer (RAX_TRACE_REG=reg:start:end, decimal): logs
/// every change of X<reg> within the instruction-count window.
fn trace_reg() -> Option<(u8, u64, u64)> {
    static CFG: OnceLock<Option<(u8, u64, u64)>> = OnceLock::new();
    *CFG.get_or_init(|| {
        let s = std::env::var("RAX_TRACE_REG").ok()?;
        let mut it = s.split(':');
        Some((
            it.next()?.parse().ok()?,
            it.next()?.parse().ok()?,
            it.next()?.parse().ok()?,
        ))
    })
}

/// Shared parts the bridge needs that only exist after construction.
#[derive(Default)]
struct LateBound {
    gic: OnceLock<Arc<Mutex<Gic>>>,
    uart: OnceLock<Arc<Mutex<Pl011>>>,
}

/// Instruction-scoped memory observation shared by the vCPU and its memory
/// bridge. The C API enables it only while memory hooks are active and drains
/// it after every step, so the enabled buffer is bounded by one instruction.
#[derive(Default)]
struct MemRecorder {
    enabled: AtomicBool,
    /// The accesses to record, or all of them without a watch.
    watch: Mutex<Option<Arc<MemWatch>>>,
    /// Called when an access in the watch has been recorded, which ends the run
    /// behind the instruction.
    kick: OnceLock<Arc<VcpuKick>>,
    records: Mutex<Vec<MemRecord>>,
}

/// The request that ends a run behind a watched access.
const WATCHED_ACCESS: u32 = kick_bits::DEBUG;

impl MemRecorder {
    fn watch(&self) -> Option<Arc<MemWatch>> {
        self.watch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Whether the memory records every access, so that all instructions have to
    /// be interpreted.
    fn records_everything(&self) -> bool {
        self.enabled.load(Ordering::Relaxed) && self.watch().is_none()
    }

    /// Whether an access of the kind `access` in the page at `page` can have to
    /// be recorded.
    fn observes_page(&self, page: u64, access: MemoryAccessKind) -> bool {
        self.enabled.load(Ordering::Relaxed)
            && self.watch().is_none_or(|watch| match access {
                MemoryAccessKind::Fetch => watch.has_fetches_in_page(page),
                MemoryAccessKind::Read | MemoryAccessKind::Write => watch.has_data_in_page(page),
            })
    }

    fn record(&self, access: MemAccess, addr: u64, bytes: &[u8]) {
        if !self.enabled.load(Ordering::Relaxed) {
            return;
        }
        if let Some(watch) = self.watch() {
            if !watch.records(access, addr) {
                return;
            }
            if let Some(kick) = self.kick.get() {
                kick.raise(WATCHED_ACCESS);
            }
        }
        let mut low = [0u8; 8];
        let copied = bytes.len().min(low.len());
        low[..copied].copy_from_slice(&bytes[..copied]);
        if let Ok(mut records) = self.records.lock() {
            records.push(MemRecord {
                access,
                addr,
                size: bytes.len().min(u8::MAX as usize) as u8,
                value: if access == MemAccess::Exec {
                    0
                } else {
                    u64::from_le_bytes(low)
                },
                rip: 0,
            });
        }
    }

    /// Record the accesses in `watch`, all accesses, or none. Returns whether
    /// that is a change.
    fn set(&self, enabled: bool, watch: Option<Arc<MemWatch>>) -> bool {
        let was_enabled = self.enabled.swap(enabled, Ordering::Relaxed);
        let mut current = self
            .watch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let is_new = was_enabled != enabled || *current != watch;
        *current = watch;
        drop(current);
        if !enabled {
            if let Ok(mut records) = self.records.lock() {
                records.clear();
            }
        }
        is_new
    }

    fn drain(&self, out: &mut Vec<MemRecord>) {
        if let Ok(mut records) = self.records.lock() {
            out.append(&mut records);
        }
    }
}

/// Guest memory bridge: RAM via [`GuestMemoryMmap`], GIC and UART windows
/// intercepted.
struct GuestBridge {
    cluster: Option<Arc<cluster::ArmCluster>>,
    mem: Arc<GuestMemoryMmap>,
    late: Arc<LateBound>,
    recorder: Arc<MemRecorder>,
    /// Full-machine construction owns fixed UART/GIC windows; an instruction
    /// embedder owns its complete address space through explicit mappings.
    devices_enabled: bool,
    gic_cpus: u8,
    gic_high_base: u64,
    /// User mode: every access is translated and permission-checked here,
    /// one page at a time, before guest memory is touched.
    translation: Option<Arc<dyn FlatTranslation>>,
    /// The registry holds only weak references. Keep one directory alive
    /// across all stores, including interpreter-only parallel boots.
    code_pages: Arc<rax_memory::code_pages::CodePageDirectory>,
    /// Local exclusive monitor: (address, size) of the open reservation.
    exclusive: rax_memory::reservations::Monitor,
}

impl std::fmt::Debug for GuestBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuestBridge").finish()
    }
}

#[inline]
fn in_window(addr: u64, base: u64, size: u64) -> bool {
    addr >= base && addr < base + size
}

impl GuestBridge {
    /// Recompute the PL011's level-triggered SPI after a UART access.
    fn sync_uart_irq(&self) {
        let (Some(gic), Some(uart)) = (self.late.gic.get(), self.late.uart.get()) else {
            return;
        };
        let level = uart.lock().map(|u| u.irq_pending()).unwrap_or(false);
        if let Ok(mut gic) = gic.lock() {
            gic.set_spi_level(AARCH64_UART_IRQ, level);
        }
    }

    fn read_redist(&self, gic: &Gic, address: u64) -> u32 {
        let Some((cpu, offset)) = aarch64_redist_frame(address, self.gic_cpus, self.gic_high_base)
        else {
            return 0;
        };
        let mut value = gic.read_redist(cpu, offset);
        if offset == 8 {
            // IHI0069H12.11.37: Last terminates each contiguous series of
            // redistributor pages. The board can split that series at UART.
            let low_frames =
                aarch64_redist_regions(self.gic_cpus, self.gic_high_base)[0].1 / GICR_SIZE;
            let last = cpu as u64 + 1 == low_frames || cpu + 1 == usize::from(self.gic_cpus);
            value = (value & !16) | (u32::from(last) << 4);
        }
        value
    }

    fn gic_read(&self, addr: u64, buf: &mut [u8]) {
        let Some(gic) = self.late.gic.get() else {
            buf.fill(0);
            return;
        };
        let Ok(gic) = gic.lock() else {
            buf.fill(0);
            return;
        };
        // Serve arbitrary widths out of the 32-bit register file.
        for (i, b) in buf.iter_mut().enumerate() {
            let byte_addr = addr + i as u64;
            let reg_addr = byte_addr & !0x3;
            let lane = (byte_addr & 0x3) as usize;
            let value = if in_window(reg_addr, AARCH64_GICD_BASE, GICD_SIZE) {
                gic.read_dist(reg_addr - AARCH64_GICD_BASE)
            } else {
                self.read_redist(&gic, reg_addr)
            };
            *b = value.to_le_bytes()[lane];
        }
    }

    fn gic_write(&self, addr: u64, data: &[u8]) {
        let Some(gic) = self.late.gic.get() else {
            return;
        };
        let Ok(mut gic) = gic.lock() else {
            return;
        };
        // Fold writes into whole 32-bit registers (read-modify-write for
        // partial widths).
        let mut offset = 0usize;
        while offset < data.len() {
            let byte_addr = addr + offset as u64;
            let reg_addr = byte_addr & !0x3;
            let lane = (byte_addr & 0x3) as usize;
            let take = (4 - lane).min(data.len() - offset);

            let dist = in_window(reg_addr, AARCH64_GICD_BASE, GICD_SIZE);
            let mut value = if dist {
                gic.read_dist(reg_addr - AARCH64_GICD_BASE)
            } else {
                self.read_redist(&gic, reg_addr)
            };
            let mut bytes = value.to_le_bytes();
            bytes[lane..lane + take].copy_from_slice(&data[offset..offset + take]);
            value = u32::from_le_bytes(bytes);

            if dist {
                gic.write_dist(reg_addr - AARCH64_GICD_BASE, value);
            } else {
                if let Some((cpu, offset)) =
                    aarch64_redist_frame(reg_addr, self.gic_cpus, self.gic_high_base)
                {
                    gic.write_redist(cpu, offset, value);
                }
            }
            offset += take;
        }
    }

    fn failed_address(addr: u64, error: vm_memory::GuestMemoryError) -> u64 {
        match error {
            vm_memory::GuestMemoryError::PartialBuffer { completed, .. } => {
                addr.saturating_add(completed as u64)
            }
            vm_memory::GuestMemoryError::InvalidGuestAddress(address) => address.0,
            _ => addr,
        }
    }

    fn devices_enabled_for_range(&self, addr: u64, len: usize) -> bool {
        if !self.devices_enabled {
            return false;
        }
        let Some(end) = addr.checked_add(len as u64) else {
            return true;
        };
        let overlaps =
            |base: u64, size: u64| size != 0 && base < end && addr < base.saturating_add(size);
        overlaps(UART_BASE, UART_SIZE)
            || overlaps(AARCH64_GICD_BASE, GICD_SIZE)
            || aarch64_redist_regions(self.gic_cpus, self.gic_high_base)
                .into_iter()
                .any(|(base, size)| overlaps(base, size))
    }

    fn read_unrecorded(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        if self.devices_enabled && in_window(addr, UART_BASE, UART_SIZE) {
            if let Some(uart) = self.late.uart.get() {
                let mut dev = Pl011MmioDevice::new(UART_BASE, uart.clone());
                rax_devices::bus::MmioDevice::read(&mut dev, addr, buf);
            } else {
                buf.fill(0);
            }
            self.sync_uart_irq();
            return Ok(());
        }
        if self.devices_enabled
            && (in_window(addr, AARCH64_GICD_BASE, GICD_SIZE)
                || aarch64_redist_frame(addr, self.gic_cpus, self.gic_high_base).is_some())
        {
            self.gic_read(addr, buf);
            return Ok(());
        }
        rax_memory::atomic_ram::read_bytes_relaxed(&self.mem, addr, buf).map_err(|error| {
            MemoryError::Unmapped {
                addr: Self::failed_address(addr, error),
                access: AccessType::Read,
                size: buf.len(),
            }
        })
    }
}

impl ArmMemory for GuestBridge {
    fn has_device_in_page(&self, page: u64) -> bool {
        self.devices_enabled_for_range(page, 4096)
    }

    fn has_allocation_tags(&self) -> bool {
        false
    }

    /// A record has the value of at most eight bytes.
    fn has_single_quadword(&self, addr: u64) -> bool {
        !self.recorder.enabled.load(Ordering::Relaxed) && !self.devices_enabled_for_range(addr, 16)
    }

    fn send_event(&self) -> std::result::Result<(), ArmError> {
        if let Some(cluster) = &self.cluster {
            cluster
                .broadcast_event()
                .map_err(|error| ArmError::Internal(error.to_string()))?;
        }
        Ok(())
    }

    fn read(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        match self.translation.as_deref() {
            Some(translation) => self.user_read(translation, addr, buf, MemoryAccessKind::Read)?,
            None => self.read_unrecorded(addr, buf)?,
        }
        self.recorder.record(MemAccess::Read, addr, buf);
        Ok(())
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> MemResult<()> {
        if let Some(translation) = self.translation.as_deref() {
            self.user_write(translation, addr, data)?;
            self.recorder.record(MemAccess::Write, addr, data);
            return Ok(());
        }
        // Boot-debug physical watchpoint (set RAX_WATCH=hexaddr).
        if let Some(w) = watch_addr() {
            if addr < w + 8 && addr + data.len() as u64 > w {
                WATCH_HIT.store(true, Ordering::Relaxed);
                debug!(addr = format!("{addr:#x}"), ?data, "watch: store");
            }
        }
        if self.devices_enabled && in_window(addr, UART_BASE, UART_SIZE) {
            if let Some(uart) = self.late.uart.get() {
                let mut dev = Pl011MmioDevice::new(UART_BASE, uart.clone());
                rax_devices::bus::MmioDevice::write(&mut dev, addr, data);
            }
            self.sync_uart_irq();
            self.recorder.record(MemAccess::Write, addr, data);
            return Ok(());
        }
        if self.devices_enabled
            && (in_window(addr, AARCH64_GICD_BASE, GICD_SIZE)
                || aarch64_redist_frame(addr, self.gic_cpus, self.gic_high_base).is_some())
        {
            self.gic_write(addr, data);
            self.recorder.record(MemAccess::Write, addr, data);
            return Ok(());
        }
        // Preflight all ordinary RAM before an ordinary crossing store. Do not
        // publish its first bytes if a later region is missing.
        let mut done = 0usize;
        while done < data.len() {
            let current = addr.checked_add(done as u64).ok_or(MemoryError::Unmapped {
                addr,
                size: data.len(),
                access: AccessType::Write,
            })?;
            let region =
                self.mem
                    .find_region(GuestAddress(current))
                    .ok_or(MemoryError::Unmapped {
                        addr: current,
                        size: data.len() - done,
                        access: AccessType::Write,
                    })?;
            let available = region.len() - (current - region.start_addr().0);
            done += (available as usize).min(data.len() - done);
        }
        self.exclusive
            .domain()
            .write(&self.mem, addr, data)
            .map_err(|error| MemoryError::Unmapped {
                addr: Self::failed_address(addr, error),
                access: AccessType::Write,
                size: data.len(),
            })?;
        self.recorder.record(MemAccess::Write, addr, data);
        Ok(())
    }

    fn fetch(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        if let Some(translation) = self.translation.as_deref() {
            self.user_read(translation, addr, buf, MemoryAccessKind::Fetch)?;
            self.recorder.record(MemAccess::Exec, addr, buf);
            return Ok(());
        }
        self.read_unrecorded(addr, buf)
            .map_err(|error| match error {
                MemoryError::Unmapped { addr, size, .. } => MemoryError::Unmapped {
                    addr,
                    size,
                    access: AccessType::InstructionFetch,
                },
                other => other,
            })?;
        self.recorder.record(MemAccess::Exec, addr, buf);
        Ok(())
    }

    fn jit_ram_snapshot(&self, addr: u64, buf: &mut [u8]) -> bool {
        if self.recorder.records_everything() {
            return false;
        }
        if let Some(translation) = self.translation.as_deref() {
            let fetched = self.user_read(translation, addr, buf, MemoryAccessKind::Fetch);
            return fetched.is_ok();
        }
        if self.devices_enabled {
            let Some(end) = addr.checked_add(buf.len() as u64) else {
                return false;
            };
            let overlaps =
                |base: u64, size: u64| size != 0 && base < end && addr < base.saturating_add(size);
            if overlaps(UART_BASE, UART_SIZE)
                || overlaps(AARCH64_GICD_BASE, GICD_SIZE)
                || aarch64_redist_regions(self.gic_cpus, self.gic_high_base)
                    .into_iter()
                    .any(|(base, size)| overlaps(base, size))
            {
                return false;
            }
        }
        rax_memory::atomic_ram::read_bytes_relaxed(&self.mem, addr, buf).is_ok()
    }

    fn jit_ram_page_host_ptr(&self, phys_page: u64, write: bool) -> Option<*mut u8> {
        self.host_page(
            phys_page,
            if write {
                MemoryAccessKind::Write
            } else {
                MemoryAccessKind::Read
            },
        )
    }

    fn jit_code_page_host_ptr(&self, phys_page: u64) -> Option<*mut u8> {
        self.host_page(phys_page, MemoryAccessKind::Fetch)
    }

    fn has_page_reservation(&self, page: u64) -> bool {
        self.host_page(page, MemoryAccessKind::Read)
            .is_some_and(|host| self.exclusive.domain().has_page_reservation(host as usize))
    }

    fn readmit_direct_stores(&mut self, page: u64) {
        if let Some(host) = self.host_page(page, MemoryAccessKind::Read) {
            self.exclusive.readmit_direct_stores(host as usize);
        }
    }

    fn open_granule(&mut self, addr: u64) -> Option<OpenedGranule> {
        // `host_page` refuses stores to a page with a reservation, which the granule has.
        let host = self.host_page(addr & !0xFFF, MemoryAccessKind::Read)?;
        if self.code_pages.is_code_page(host as usize) {
            return None;
        }
        let physical = self.exclusive_physical(addr, 1, MemoryAccessKind::Write);
        self.exclusive.open_granule(physical.ok()?)
    }

    fn adopt_open_granule(&mut self, addr: u64, size: u8, version: u64) -> bool {
        let physical = self.exclusive_physical(addr, usize::from(size), MemoryAccessKind::Read);
        physical.is_ok_and(|physical| self.exclusive.adopt_open_granule(physical, size, version))
    }

    /// Answers for the pages with watched addresses, which have no host pointer.
    /// The interpreter makes the watched accesses.
    fn jit_admits_access(&self, addr: u64, len: usize, write: bool) -> Option<bool> {
        if !self.recorder.enabled.load(Ordering::Relaxed) {
            return None;
        }
        let watch = self.recorder.watch()?;
        if !watch.has_data_in_page(addr & !0xFFF) {
            return None;
        }
        let kind = if write {
            MemoryAccessKind::Write
        } else {
            MemoryAccessKind::Read
        };
        let last = addr.saturating_add((len as u64).saturating_sub(1));
        Some(!watch.has_data_in(addr, last) && self.atomic_host_ptr(addr, len, &[kind]).is_some())
    }

    fn atomic_load_le(
        &self,
        addr: u64,
        width: usize,
        order: std::sync::atomic::Ordering,
    ) -> MemResult<u64> {
        if !self.recorder.enabled.load(Ordering::Relaxed)
            && let Some(ptr) = self.atomic_host_ptr(addr, width, &[MemoryAccessKind::Read])
        {
            return Ok(unsafe {
                rax_memory::atomic_ram::atomic_load_le_ptr(ptr as *const u8, width, order)
            });
        }
        let mut buf = [0u8; 8];
        self.read(addr, &mut buf[..width])?;
        if matches!(order, Ordering::Acquire | Ordering::SeqCst) {
            std::sync::atomic::fence(order);
        }
        Ok(u64::from_le_bytes(buf))
    }

    fn atomic_store_le(
        &mut self,
        addr: u64,
        width: usize,
        value: u64,
        order: std::sync::atomic::Ordering,
    ) -> MemResult<()> {
        if !rax_memory::reservations::write_watches_active()
            && let Some(ptr) = self.atomic_host_ptr(addr, width, &[MemoryAccessKind::Write])
        {
            self.exclusive
                .domain()
                .with_coherent_host_write(ptr as usize, width, || unsafe {
                    rax_memory::atomic_ram::atomic_store_le_ptr(ptr, width, value, order);
                });
            self.code_pages.notify_write_host(ptr as usize, width, None);
            self.recorder
                .record(MemAccess::Write, addr, &value.to_le_bytes()[..width]);
            return Ok(());
        }
        if matches!(order, Ordering::Release | Ordering::SeqCst) {
            std::sync::atomic::fence(order);
        }
        self.write(addr, &value.to_le_bytes()[..width])?;
        if order == Ordering::SeqCst {
            std::sync::atomic::fence(Ordering::SeqCst);
        }
        Ok(())
    }

    fn atomic_rmw_le(
        &mut self,
        addr: u64,
        width: usize,
        op: rax_memory::atomic_ram::RamAtomicOp,
        operand: u64,
        order: std::sync::atomic::Ordering,
    ) -> MemResult<u64> {
        if !rax_memory::reservations::write_watches_active()
            && let Some(ptr) = self.atomic_host_ptr(addr, width, &READ_WRITE)
        {
            let old =
                self.exclusive
                    .domain()
                    .with_coherent_host_write(ptr as usize, width, || unsafe {
                        rax_memory::atomic_ram::atomic_rmw_le_ptr(ptr, width, op, operand, order)
                    });
            let new = op.apply(old, operand, width);
            self.code_pages.notify_write_host(ptr as usize, width, None);
            self.recorder
                .record(MemAccess::Read, addr, &old.to_le_bytes()[..width]);
            self.recorder
                .record(MemAccess::Write, addr, &new.to_le_bytes()[..width]);
            return Ok(old);
        }
        let physical = self.exclusive_physical(addr, width, MemoryAccessKind::Write)?;
        let _stripe = rax_memory::atomic_ram::lock_split_stripes(physical as usize, width);
        let mut buf = [0u8; 8];
        self.read(addr, &mut buf[..width])?;
        let old = u64::from_le_bytes(buf);
        let new = op.apply(old, operand, width);
        self.write(addr, &new.to_le_bytes()[..width])?;
        std::sync::atomic::fence(Ordering::SeqCst);
        Ok(old)
    }

    fn atomic_cas_le(
        &mut self,
        addr: u64,
        width: usize,
        expected: u64,
        replacement: u64,
        order: std::sync::atomic::Ordering,
    ) -> MemResult<(u64, bool)> {
        if !rax_memory::reservations::write_watches_active()
            && let Some(ptr) = self.atomic_host_ptr(addr, width, &READ_WRITE)
        {
            let fail = match order {
                Ordering::Release | Ordering::Relaxed => Ordering::Relaxed,
                Ordering::Acquire | Ordering::AcqRel => Ordering::Acquire,
                _ => Ordering::SeqCst,
            };
            let (old, ok) =
                self.exclusive
                    .domain()
                    .with_coherent_host_write(ptr as usize, width, || unsafe {
                        rax_memory::atomic_ram::atomic_cas_le_ptr(
                            ptr,
                            width,
                            expected,
                            replacement,
                            order,
                            fail,
                        )
                    });
            if ok {
                self.code_pages.notify_write_host(ptr as usize, width, None);
            }
            self.recorder
                .record(MemAccess::Read, addr, &old.to_le_bytes()[..width]);
            if ok {
                self.recorder
                    .record(MemAccess::Write, addr, &replacement.to_le_bytes()[..width]);
            }
            return Ok((old, ok));
        }
        let physical = self.exclusive_physical(addr, width, MemoryAccessKind::Write)?;
        let _stripe = rax_memory::atomic_ram::lock_split_stripes(physical as usize, width);
        let mut buf = [0u8; 8];
        self.read(addr, &mut buf[..width])?;
        let mask = if width == 8 {
            u64::MAX
        } else {
            (1u64 << (width * 8)) - 1
        };
        let old = u64::from_le_bytes(buf) & mask;
        let ok = old == (expected & mask);
        if ok {
            self.write(addr, &replacement.to_le_bytes()[..width])?;
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        Ok((old, ok))
    }

    fn atomic_cas_pair_le(
        &mut self,
        addr: u64,
        elsize: usize,
        expected: (u64, u64),
        replacement: (u64, u64),
        order: std::sync::atomic::Ordering,
    ) -> MemResult<((u64, u64), bool)> {
        let total = elsize * 2;
        if !rax_memory::reservations::write_watches_active()
            && let Some(ptr) = self.atomic_host_ptr(addr, total, &READ_WRITE)
        {
            let ((old_lo, old_hi), ok) =
                self.exclusive
                    .domain()
                    .with_coherent_host_write(ptr as usize, total, || {
                        if elsize == 4 {
                            let exp64 =
                                (expected.0 & 0xFFFF_FFFF) | ((expected.1 & 0xFFFF_FFFF) << 32);
                            let rep64 = (replacement.0 & 0xFFFF_FFFF)
                                | ((replacement.1 & 0xFFFF_FFFF) << 32);
                            let fail = match order {
                                Ordering::Release | Ordering::Relaxed => Ordering::Relaxed,
                                Ordering::Acquire | Ordering::AcqRel => Ordering::Acquire,
                                _ => Ordering::SeqCst,
                            };
                            let (old64, ok) = unsafe {
                                rax_memory::atomic_ram::atomic_cas_le_ptr(
                                    ptr, 8, exp64, rep64, order, fail,
                                )
                            };
                            ((old64 & 0xFFFF_FFFF, old64 >> 32), ok)
                        } else {
                            unsafe {
                                rax_memory::atomic_ram::atomic_cas_128_le_ptr(
                                    ptr,
                                    expected,
                                    replacement,
                                )
                            }
                        }
                    });
            if ok {
                self.code_pages.notify_write_host(ptr as usize, total, None);
            }
            return Ok(((old_lo, old_hi), ok));
        }
        let physical = self.exclusive_physical(addr, total, MemoryAccessKind::Write)?;
        let _stripe = rax_memory::atomic_ram::lock_split_stripes(physical as usize, total);
        let mut buf = [0u8; 16];
        self.read(addr, &mut buf[..total])?;
        let (old_lo, old_hi) = if elsize == 4 {
            (
                u64::from(u32::from_le_bytes(buf[0..4].try_into().unwrap())),
                u64::from(u32::from_le_bytes(buf[4..8].try_into().unwrap())),
            )
        } else {
            (
                u64::from_le_bytes(buf[0..8].try_into().unwrap()),
                u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            )
        };
        let exp = if elsize == 4 {
            (expected.0 & 0xFFFF_FFFF, expected.1 & 0xFFFF_FFFF)
        } else {
            expected
        };
        let ok = (old_lo, old_hi) == exp;
        if ok {
            if elsize == 4 {
                buf[0..4].copy_from_slice(&(replacement.0 as u32).to_le_bytes());
                buf[4..8].copy_from_slice(&(replacement.1 as u32).to_le_bytes());
            } else {
                buf[0..8].copy_from_slice(&replacement.0.to_le_bytes());
                buf[8..16].copy_from_slice(&replacement.1.to_le_bytes());
            }
            self.write(addr, &buf[..total])?;
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        Ok(((old_lo, old_hi), ok))
    }

    fn mark_exclusive(&mut self, addr: u64, size: u8) {
        self.exclusive.mark(addr, size);
    }
    fn check_exclusive(&mut self, addr: u64, size: u8) -> bool {
        self.exclusive.check(addr, size)
    }
    fn clear_exclusive(&mut self) {
        self.exclusive.clear();
    }

    fn read_exclusive(&mut self, addr: u64, size: usize) -> MemResult<Vec<u8>> {
        let physical = self.exclusive_physical(addr, size, MemoryAccessKind::Read)?;
        let data = self
            .exclusive
            .read_exclusive(&self.mem, physical, size)
            .map_err(|error| MemoryError::Unmapped {
                addr: Self::failed_address(addr, error),
                access: AccessType::Read,
                size,
            })?;
        self.recorder.record(MemAccess::Read, addr, &data);
        Ok(data)
    }
    fn write_exclusive(&mut self, addr: u64, data: &[u8]) -> MemResult<bool> {
        let physical = self.exclusive_physical(addr, data.len(), MemoryAccessKind::Write)?;
        let written = self
            .exclusive
            .write_exclusive(&self.mem, physical, data)
            .map_err(|error| MemoryError::Unmapped {
                addr: Self::failed_address(addr, error),
                access: AccessType::Write,
                size: data.len(),
            })?;
        if written {
            self.recorder.record(MemAccess::Write, addr, data);
        }
        Ok(written)
    }

    fn requires_alignment(&self) -> bool {
        // AArch64 permits unaligned accesses to normal memory when SCTLR.A=0
        // (the kernel relies on this, e.g. unaligned u64 loads while scanning
        // the FDT). Alignment-checked instruction forms enforce their own
        // rules in the CPU.
        false
    }

    fn register_mmio(&mut self, _base: u64, _size: u64, _handler: Box<dyn MmioHandler>) {
        // Device windows are fixed for this machine.
    }

    fn unregister_mmio(&mut self, _base: u64) {}
}

/// `ESR_ELx.EC` for an exception with an unknown reason (UNDEFINED
/// instructions, including EL1-only system registers and `HVC`/`SMC`/`HLT`
/// executed at EL0).
pub const A64_EC_UNKNOWN: u8 = 0x00;
/// `ESR_ELx.EC` for a `BRK` instruction executed in AArch64 state.
pub const A64_EC_BRK: u8 = 0x3C;
/// `ESR_ELx.EC` for an AArch32 `BKPT`, including Thumb after a width handoff.
pub const A64_EC_BKPT32: u8 = 0x38;

/// An EL0 event a user-mode vCPU ([`Aarch64Vcpu::new_user`]) reported to its
/// embedder instead of taking it to EL1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum A64UserTrap {
    /// `SVC #imm` at `pc` executed; the PC is the following instruction, the
    /// preferred return address of the exception.
    Svc { imm: u16, pc: u64 },
    /// ARM/Thumb SVC after a checked mixed-width state restore.
    Aarch32Svc { imm: u32, pc: u64, len: u8 },
    /// A synchronous exception raised by the instruction at `pc`, which did
    /// not retire: the PC is `pc`, the preferred return address. `ec` and
    /// `iss` are the `ESR_EL1` fields an EL1 handler would receive
    /// (including [`A64_EC_BRK`], [`A64_EC_BKPT32`], authentication failures,
    /// and [`A64_EC_UNKNOWN`]).
    Exception { ec: u8, iss: u32, pc: u64 },
}

/// Per-vCPU user-mode state.
struct A64User {
    /// The translation the memory bridge applies, for debugger-style
    /// [`VCpu::translate_addr`] queries.
    translation: Arc<dyn FlatTranslation>,
    trap: Option<A64UserTrap>,
    /// Instructions the core counted as executed that the user-mode contract
    /// reports as not retired (an exception-raising `BRK`, `HVC`, `SMC`, or
    /// `HLT`); subtracted from [`VCpu::instruction_count`].
    not_retired: u64,
}

/// AArch64 vCPU backed by the software system emulator.
pub struct Aarch64Vcpu {
    id: u32,
    cpu: AArch64Cpu,
    late: Arc<LateBound>,
    recorder: Arc<MemRecorder>,
    /// Total instructions executed (also read for snapshot bookkeeping).
    insn_count: Arc<AtomicU64>,
    /// Steps in batches that entered an exception instead of retiring.
    exception_entries: u64,
    /// Addresses that a batch of the embedder does not run over.
    stop_ranges: Arc<StopRanges>,
    /// Whether the embedder can have changed the memory since native code was
    /// compared with it.
    has_owner_changes: bool,
    /// Last heartbeat log (wall clock).
    last_heartbeat: rax_core::time::Instant,
    heartbeat_offset: std::time::Duration,
    /// Last value seen by the register tracer.
    trace_reg_last: u64,
    shutdown: bool,
    /// C API instruction execution reports faults instead of entering guest vectors.
    fault_exits: bool,
    /// Process-level execution at EL0 ([`Aarch64Vcpu::new_user`]).
    user: Option<A64User>,
    cluster: Option<Arc<cluster::ArmCluster>>,
    powered_off: bool,
    physical_memory: Arc<GuestMemoryMmap>,
    exclusive: rax_memory::reservations::Monitor,
    checkpoint_activation: Option<checkpoint::PendingActivation>,
}

impl Aarch64Vcpu {
    pub fn new(id: u32, mem: Arc<GuestMemoryMmap>) -> Self {
        Self::with_machine_devices(id, mem, true)
    }

    fn with_machine_devices(id: u32, mem: Arc<GuestMemoryMmap>, devices_enabled: bool) -> Self {
        Self::build(
            id,
            mem,
            devices_enabled,
            None,
            AArch64Config::default(),
            None,
        )
    }

    fn build(
        id: u32,
        mem: Arc<GuestMemoryMmap>,
        devices_enabled: bool,
        translation: Option<Arc<dyn FlatTranslation>>,
        config: AArch64Config,
        binding: Option<(Arc<cluster::ArmCluster>, Arc<AtomicBool>)>,
    ) -> Self {
        let late = Arc::new(LateBound::default());
        let recorder = Arc::new(MemRecorder::default());
        let physical_memory = mem.clone();
        let monitor = rax_memory::reservations::MemoryDomain::for_memory(&mem).register();
        let gic_cpus = binding.as_ref().map_or(1, |(cluster, _)| cluster.count());
        let gic_high_base = binding
            .as_ref()
            .map_or(AARCH64_GICR_HIGH_BASE, |(cluster, _)| {
                cluster.high_redist_base
            });
        let bridge = GuestBridge {
            code_pages: rax_memory::code_pages::CodePageDirectory::for_memory(&mem),
            cluster: binding.as_ref().map(|(cluster, _)| cluster.clone()),
            mem,
            late: late.clone(),
            recorder: recorder.clone(),
            devices_enabled,
            gic_cpus,
            gic_high_base,
            translation,
            exclusive: monitor.clone(),
        };
        let mut cpu = AArch64Cpu::new_with_cpu_id(config, Box::new(bridge), id);
        // The recorder is new, so it has no other kick.
        let _ = recorder.kick.set(cpu.kick().clone());
        if devices_enabled {
            if let Some(clock) = rax_core::timing::TimingContext::current() {
                cpu.bind_system_counter(clock);
            }
        }
        if let Some((platform, line)) = &binding {
            cpu.bind_platform_gic(platform.gic.clone(), id as usize, line.clone());
            // new_in_cluster validates the CPU index before this private build.
            cpu.bind_event_register(platform.event_handle(id).expect("validated cluster CPU"));
            monitor.bind_wfe(cpu.event_register_handle(), cpu.kick().clone());
            cpu.bind_cluster_coherency(platform.coherency());
            cpu.configure_nonsecure_reset();
        }
        // The CPU owns the GIC; hand the bridge a reference to the same
        // instance so MMIO and ICC system registers agree.
        if let Some(gic) = cpu.gic_handle() {
            let _ = late.gic.set(gic);
        }
        Aarch64Vcpu {
            id,
            cpu,
            late,
            recorder,
            insn_count: Arc::new(AtomicU64::new(0)),
            exception_entries: 0,
            stop_ranges: Arc::default(),
            has_owner_changes: true,
            last_heartbeat: rax_core::time::Instant::now(),
            heartbeat_offset: std::time::Duration::ZERO,
            trace_reg_last: 0,
            shutdown: false,
            fault_exits: !devices_enabled,
            user: None,
            cluster: binding.map(|(cluster, _)| cluster),
            powered_off: false,
            physical_memory,
            exclusive: monitor,
            checkpoint_activation: None,
        }
    }

    pub fn new_in_cluster(
        id: u32,
        mem: Arc<GuestMemoryMmap>,
        cluster: Arc<cluster::ArmCluster>,
    ) -> Result<Self> {
        if id >= u32::from(cluster.count()) {
            return Err(Error::InvalidConfig(
                "AArch64 CPU id exceeds configured topology".into(),
            ));
        }
        let line = cluster
            .gic
            .lock()
            .map_err(|_| Error::Emulator("GIC lock poisoned".into()))?
            .irq_line(id as usize)
            .ok_or_else(|| Error::InvalidConfig("missing CPU IRQ binding".into()))?;
        let kick_cluster = cluster.clone();
        let mut cpu = Self::build(
            id,
            mem,
            true,
            None,
            AArch64Config::default(),
            Some((cluster, line)),
        );
        kick_cluster.register_kick(id, cpu.cpu.kick().clone());
        cpu.powered_off = id != 0;
        Ok(cpu)
    }

    /// Instruction-level engine for embedders without a guest exception handler.
    /// The ordinary constructor retains full-machine architectural delivery.
    pub fn new_micro(id: u32, mem: Arc<GuestMemoryMmap>) -> Self {
        Self::with_machine_devices(id, mem, false)
    }

    /// Process-level (user-mode) engine: the core executes at EL0 (`EL0t`)
    /// with the Linux `execve` PSTATE, and every load, store, and instruction
    /// fetch is translated and permission-checked by `translation`, whose
    /// results index `mem`. There is no interrupt controller and no device
    /// window. `SVC` retires and returns [`VcpuExit::SystemCall`]; `BRK` and
    /// UNDEFINED instructions return [`Error::GuestEvent`] without retiring;
    /// a translation fault returns [`Error::GuestAccess`]. Each records an
    /// [`A64UserTrap`] (except the memory fault) for
    /// [`Aarch64Vcpu::take_user_trap`].
    pub fn new_user(
        id: u32,
        mem: Arc<GuestMemoryMmap>,
        translation: Arc<dyn FlatTranslation>,
    ) -> Self {
        let config = AArch64Config {
            // No interrupt controller: user mode has no asynchronous
            // interrupts, and the GIC would be locked on every step.
            gic_config: None,
            ..AArch64Config::default()
        };
        let mut vcpu = Self::build(id, mem, false, Some(translation.clone()), config, None);
        vcpu.cpu.enter_el0();
        vcpu.user = Some(A64User {
            translation,
            trap: None,
            not_retired: 0,
        });
        vcpu
    }

    /// Makes this vCPU of an embedder PE `index` of the PEs that share
    /// `coherency`. PEs on one memory have to, because native code of a PE alone
    /// takes nobody else's stores and maintenance instructions into account.
    pub fn join_peers(&mut self, coherency: Arc<Aarch64ClusterCoherency>, index: usize) {
        self.cpu.join_cluster(coherency, index);
    }

    /// Whether this vCPU executes at EL0 for a user-mode embedder.
    pub fn user_mode_enabled(&self) -> bool {
        self.user.is_some()
    }

    /// Actual entries into a single-instruction native PAuth region. Zero on
    /// hosts/builds without AArch64 native execution; never counts compilation.
    pub fn native_pauth_entry_count(&self) -> u64 {
        self.cpu.native_pauth_entry_count()
    }

    /// Whether a native region has instructions of the physical page `page`.
    #[cfg(all(
        feature = "test-instrumentation",
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub fn has_native_code_of(&self, page: u64) -> bool {
        self.cpu.has_native_code_of(page)
    }

    /// Removes and returns the event that ended the last user-mode step.
    pub fn take_user_trap(&mut self) -> Option<A64UserTrap> {
        self.user.as_mut().and_then(|user| user.trap.take())
    }

    /// Boot-debug heartbeat: where is the guest and how fast is it going?
    fn heartbeat(&mut self) {
        if self
            .last_heartbeat
            .elapsed()
            .saturating_add(self.heartbeat_offset)
            >= std::time::Duration::from_secs(2)
        {
            debug!(
                insns = self.cpu.instruction_count(),
                pc = format!("{:#x}", self.cpu.get_pc()),
                el = self.cpu.current_el(),
                lr = format!("{:#x}", self.cpu.get_lr()),
                x0 = format!("{:#x}", self.cpu.get_gpr(0)),
                x1 = format!("{:#x}", self.cpu.get_gpr(1)),
                x2 = format!("{:#x}", self.cpu.get_gpr(2)),
                x3 = format!("{:#x}", self.cpu.get_gpr(3)),
                "aarch64 emulator heartbeat"
            );
            self.last_heartbeat = rax_core::time::Instant::now();
            self.heartbeat_offset = std::time::Duration::ZERO;
        }
    }

    /// Mirror the UART interrupt level into the GIC. Called at batch
    /// boundaries to pick up console input queued by the VMM.
    fn sync_uart_irq(&self) {
        let (Some(gic), Some(uart)) = (self.late.gic.get(), self.late.uart.get()) else {
            return;
        };
        let level = uart.lock().map(|u| u.irq_pending()).unwrap_or(false);
        if let Ok(mut gic) = gic.lock() {
            gic.set_spi_level(AARCH64_UART_IRQ, level);
        }
    }
}

mod stepping;

mod vcpu;

#[cfg(test)]
mod user_tests;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vm_memory::{GuestAddress, GuestMemoryMmap};

    use super::*;
    use rax_contracts::VcpuExit;
    use rax_model_arm::common::cpu::ArmCpu;
    use rax_state::snapshot::{Aarch64Registers, Aarch64SystemRegisters, CpuState};

    fn test_vcpu() -> Aarch64Vcpu {
        let mem =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
        Aarch64Vcpu::new(0, mem)
    }

    #[test]
    fn fault_exit_preserves_system_delivery_for_other_events() {
        for micro in [false, true] {
            let mem = Arc::new(
                GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap(),
            );
            let mut vcpu = if micro {
                Aarch64Vcpu::new_micro(0, mem)
            } else {
                Aarch64Vcpu::new(0, mem)
            };
            // SVC still enters the architectural vector in either mode.
            write_insns(&mut vcpu, &[0xd400_0001]);
            assert!(vcpu.step_insn().unwrap().is_none());
            assert_eq!(vcpu.cpu.get_pc(), 0x200);
        }
    }

    #[test]
    fn ordinary_machine_delivers_unmapped_fault_to_guest() {
        let mut vcpu = test_vcpu();
        write_insns(&mut vcpu, &[0xf940_0020]); // LDR X0,[X1]
        vcpu.cpu.set_gpr(1, 0x200_0000);
        assert!(vcpu.step_insn().unwrap().is_none());
        assert_eq!(vcpu.cpu.get_pc(), 0x200);
    }

    fn write_insns(vcpu: &mut Aarch64Vcpu, insns: &[u32]) {
        for (i, insn) in insns.iter().enumerate() {
            vcpu.cpu
                .write_memory((i * 4) as u64, &insn.to_le_bytes())
                .unwrap();
        }
    }

    fn encode_mrs(rt: u8, op0: u8, op1: u8, crn: u8, crm: u8, op2: u8) -> u32 {
        (0x354 << 22)
            | (1 << 21)
            | ((op0 as u32) << 19)
            | ((op1 as u32) << 16)
            | ((crn as u32) << 12)
            | ((crm as u32) << 8)
            | ((op2 as u32) << 5)
            | rt as u32
    }

    fn encode_msr(rt: u8, op0: u8, op1: u8, crn: u8, crm: u8, op2: u8) -> u32 {
        (0x354 << 22)
            | ((op0 as u32) << 19)
            | ((op1 as u32) << 16)
            | ((crn as u32) << 12)
            | ((crm as u32) << 8)
            | ((op2 as u32) << 5)
            | rt as u32
    }

    fn hlt() -> u32 {
        0xd440_0000
    }

    fn tpidr_el0(rt: u8) -> u32 {
        encode_mrs(rt, 3, 3, 13, 0, 2)
    }

    fn tpidrro_el0(rt: u8) -> u32 {
        encode_mrs(rt, 3, 3, 13, 0, 3)
    }

    fn msr_tpidr_el0(rt: u8) -> u32 {
        encode_msr(rt, 3, 3, 13, 0, 2)
    }

    #[test]
    fn set_state_round_trips_modeled_sregs() {
        let mut vcpu = test_vcpu();
        let mut regs = Aarch64Registers::default();
        regs.pc = 0x1000;
        regs.sp = 0x8000;
        regs.x[0] = 0x1234;
        regs.v[0] = [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210];
        regs.v[31] = [0xa5a5_a5a5_a5a5_a5a5, 0x5a5a_5a5a_5a5a_5a5a];
        regs.fpcr = 1 << 24;
        regs.fpsr = 1 << 27;

        let mut sregs = Aarch64SystemRegisters::default();
        sregs.sctlr_el1 = 0x2;
        sregs.tcr_el1 = 0x8080_3518;
        sregs.ttbr0_el1 = 0x4000_0000;
        sregs.ttbr1_el1 = 0xffff_0000_4000_0000;
        sregs.mair_el1 = 0xff00_0400;
        sregs.vbar_el1 = 0xffff_0000_0000_0000;
        sregs.esr_el1 = 0x9600_0004;
        sregs.far_el1 = 0xdead_beef_cafe_babe;
        sregs.elr_el1 = 0xffff_0000_0000_1000;
        sregs.spsr_el1 = 0x3c5;
        sregs.sp_el0 = 0x7000;
        sregs.sp_el1 = regs.sp;
        sregs.tpidr_el0 = 0x1111_2222_3333_4444;
        sregs.tpidr_el1 = 0x5555_6666_7777_8888;
        sregs.tpidrro_el0 = 0x9999_aaaa_bbbb_cccc;
        sregs.cntp_ctl_el0 = 0x3;
        sregs.cntp_cval_el0 = 0x1234_5678_9abc_def0;
        sregs.cntv_ctl_el0 = 0x1;
        sregs.cntv_cval_el0 = 0x0fed_cba9_8765_4321;

        vcpu.set_state(&CpuState::aarch64(regs, sregs.clone()))
            .unwrap();

        let CpuState::Aarch64(state) = vcpu.get_state().unwrap() else {
            panic!("expected aarch64 state");
        };

        assert_eq!(state.regs.x[0], 0x1234);
        assert_eq!(state.regs.pc, 0x1000);
        assert_eq!(state.regs.sp, 0x8000);
        assert_eq!(
            state.regs.v[0],
            [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210]
        );
        assert_eq!(
            state.regs.v[31],
            [0xa5a5_a5a5_a5a5_a5a5, 0x5a5a_5a5a_5a5a_5a5a]
        );
        assert_eq!(state.regs.fpcr, 1 << 24);
        assert_eq!(state.regs.fpsr, 1 << 27);
        assert_eq!(state.sregs.sctlr_el1, sregs.sctlr_el1);
        assert_eq!(state.sregs.tcr_el1, sregs.tcr_el1);
        assert_eq!(state.sregs.ttbr0_el1, sregs.ttbr0_el1);
        assert_eq!(state.sregs.ttbr1_el1, sregs.ttbr1_el1);
        assert_eq!(state.sregs.mair_el1, sregs.mair_el1);
        assert_eq!(state.sregs.vbar_el1, sregs.vbar_el1);
        assert_eq!(state.sregs.esr_el1, sregs.esr_el1);
        assert_eq!(state.sregs.far_el1, sregs.far_el1);
        assert_eq!(state.sregs.elr_el1, sregs.elr_el1);
        assert_eq!(state.sregs.spsr_el1, sregs.spsr_el1);
        assert_eq!(state.sregs.sp_el0, sregs.sp_el0);
        assert_eq!(state.sregs.sp_el1, sregs.sp_el1);
        assert_eq!(state.sregs.tpidr_el0, sregs.tpidr_el0);
        assert_eq!(state.sregs.tpidr_el1, sregs.tpidr_el1);
        assert_eq!(state.sregs.tpidrro_el0, sregs.tpidrro_el0);
        assert_eq!(state.sregs.cntp_ctl_el0, sregs.cntp_ctl_el0);
        assert_eq!(state.sregs.cntp_cval_el0, sregs.cntp_cval_el0);
        assert_eq!(state.sregs.cntv_ctl_el0, sregs.cntv_ctl_el0);
        assert_eq!(state.sregs.cntv_cval_el0, sregs.cntv_cval_el0);
    }

    #[test]
    fn seeded_thread_id_registers_are_guest_visible() {
        let mut vcpu = test_vcpu();
        write_insns(&mut vcpu, &[tpidr_el0(5), tpidrro_el0(6), hlt()]);

        let regs = Aarch64Registers::default();
        let mut sregs = Aarch64SystemRegisters::default();
        sregs.tpidr_el0 = 0x1111_2222_3333_4444;
        sregs.tpidrro_el0 = 0x5555_6666_7777_8888;
        vcpu.set_state(&CpuState::aarch64(regs, sregs)).unwrap();

        assert!(matches!(vcpu.run().unwrap(), VcpuExit::Shutdown));
        let CpuState::Aarch64(state) = vcpu.get_state().unwrap() else {
            panic!("expected aarch64 state");
        };
        assert_eq!(state.regs.x[5], 0x1111_2222_3333_4444);
        assert_eq!(state.regs.x[6], 0x5555_6666_7777_8888);
    }

    #[test]
    fn guest_thread_id_writes_are_reflected_in_state() {
        let mut vcpu = test_vcpu();
        write_insns(&mut vcpu, &[msr_tpidr_el0(1), tpidr_el0(2), hlt()]);

        let mut regs = Aarch64Registers::default();
        regs.x[1] = 0xfeed_face_cafe_beef;
        vcpu.set_state(&CpuState::aarch64(regs, Aarch64SystemRegisters::default()))
            .unwrap();

        assert!(matches!(vcpu.run().unwrap(), VcpuExit::Shutdown));
        let CpuState::Aarch64(state) = vcpu.get_state().unwrap() else {
            panic!("expected aarch64 state");
        };
        assert_eq!(state.regs.x[2], 0xfeed_face_cafe_beef);
        assert_eq!(state.sregs.tpidr_el0, 0xfeed_face_cafe_beef);
    }
}
