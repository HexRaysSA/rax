//! The functions native code calls: the slow paths of memory accesses and the
//! exclusive accesses.
//!
//! A helper that returns `ok == 0` makes native code leave the region before
//! the instruction. If the access faulted, [`Context::fault`] says how;
//! otherwise the runtime executes the instruction ([`super::call`]).

use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, Ordering};

use rax_model_arm::common::cpu::AccessType;
use rax_smir::abi::aarch64::A64LoadRet;
use rax_smir::abi::aarch64::exclusive_monitor::A64FrameMonitor;

use super::tlb::Tlb;
use crate::cortex_m::cpu::CortexMCpu;
use crate::cortex_m::execute::Fault;

/// What the helpers need while native code runs. The register file holds its
/// address.
pub(super) struct Context {
    pub cpu: *mut CortexMCpu,
    pub tlb: *mut Tlb,
    /// Whether native code may write RAM without telling the memory object.
    pub direct_writes: bool,
    /// The run is compared with the interpreter afterwards: every write goes
    /// into the log, and other effects are left to the interpreter.
    pub verify: bool,
    /// The fault of a refused access.
    pub fault: Option<Fault>,
    /// Whether the monitor holds a reservation that native code does not know
    /// of, because the STREX that needs it was refused.
    pub reserved: bool,
}

const REFUSED: A64LoadRet = A64LoadRet { value: 0, ok: 0 };

fn loaded(value: u32) -> A64LoadRet {
    A64LoadRet {
        value: u64::from(value),
        ok: 1,
    }
}

/// The bytes of the longest register list.
const LIST_SIZE: u32 = 64;

/// Set in the address of an access that uses the monitor. No page of the inline
/// TLB matches such an address.
pub(super) const EXCLUSIVE_BIT: u64 = 1 << 61;

/// The guest address of an access. Native code computes addresses in 64 bits,
/// so an address can be up to 33 bits long or negative and wraps here. `None`
/// for the poisoned address of an access that is not aligned.
fn guest_address(address: u64) -> Option<u32> {
    let negative = address >> 33 == u64::MAX >> 33;
    (address >> 62 == 0 || negative).then_some(address as u32)
}

/// Whether the access at `address` uses the monitor. The addresses of exclusive
/// accesses are computed in 32 bits, so they are not negative.
fn uses_monitor(address: u64) -> bool {
    address >> 61 == 1
}

/// The guest address of an exclusive access, `None` if it is not aligned.
fn exclusive_address(address: u64) -> Option<u32> {
    guest_address(address & !EXCLUSIVE_BIT)
}

/// Replaces `expected` at `host` with `new` and returns the previous value.
///
/// # Safety
///
/// `host` must be valid for reads and writes of `size` bytes, which is 1, 2 or
/// 4, and a multiple of `size`. Other threads may only access these bytes
/// atomically.
unsafe fn swap_at(host: *mut u8, expected: u32, new: u32, size: u64) -> u32 {
    // SAFETY: Guaranteed by the caller.
    unsafe {
        match size {
            1 => {
                let (Ok(old) | Err(old)) = AtomicU8::from_ptr(host).compare_exchange(
                    expected as u8,
                    new as u8,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
                old.into()
            }
            2 => {
                let (Ok(old) | Err(old)) = AtomicU16::from_ptr(host.cast()).compare_exchange(
                    expected as u16,
                    new as u16,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
                old.into()
            }
            _ => {
                let (Ok(old) | Err(old)) = AtomicU32::from_ptr(host.cast()).compare_exchange(
                    expected,
                    new,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
                old
            }
        }
    }
}

impl Context {
    /// The CPU.
    ///
    /// # Safety
    ///
    /// Native code must be running for this context, and no other reference
    /// to the CPU may be in use.
    unsafe fn cpu(&mut self) -> &mut CortexMCpu {
        // SAFETY: The caller of `Region::enter` gives up its references for
        // the duration of the call.
        unsafe { &mut *self.cpu }
    }

    /// The host page of the guest page at `page` if it is plain RAM.
    ///
    /// # Safety
    ///
    /// As for [`Self::cpu`].
    unsafe fn ram_page(&mut self, page: u32) -> Option<*mut u8> {
        // SAFETY: Guaranteed by the caller.
        let cpu = unsafe { self.cpu() };
        cpu.memory.jit_ram_page_host_ptr(u64::from(page), false)
    }

    /// Whether `size` bytes at `address` are plain RAM, whose accesses have no
    /// side effects and do not fail.
    ///
    /// # Safety
    ///
    /// As for [`Self::cpu`].
    unsafe fn is_ram(&mut self, address: u32, size: u32) -> bool {
        let Some(last) = address.checked_add(size - 1) else {
            return false;
        };
        // SAFETY: Guaranteed by the caller.
        unsafe {
            self.ram_page(address & !0xFFF).is_some()
                && (address >> 12 == last >> 12 || self.ram_page(last & !0xFFF).is_some())
        }
    }

    /// Lets native code read the page of `address` directly.
    ///
    /// # Safety
    ///
    /// As for [`Self::cpu`].
    unsafe fn map_for_reads(&mut self, address: u32) {
        let page = address & !0xFFF;
        // SAFETY: Guaranteed by the caller.
        if let Some(host) = unsafe { self.ram_page(page) } {
            // SAFETY: The tables outlive the native call, which only reads
            // them between the helpers.
            unsafe { (*self.tlb).read.insert(page, host) };
        }
    }

    /// Lets native code write the page of `address` directly, if nothing
    /// depends on the writes.
    ///
    /// # Safety
    ///
    /// As for [`Self::cpu`].
    unsafe fn map_for_writes(&mut self, address: u32) {
        let page = address & !0xFFF;
        if !self.direct_writes {
            return;
        }
        // SAFETY: Guaranteed by the caller.
        let cpu = unsafe { self.cpu() };
        if cpu.code.is_code_page(page) {
            return;
        }
        if let Some(host) = cpu.memory.jit_ram_page_host_ptr(u64::from(page), true) {
            // SAFETY: As in `map_for_reads`.
            unsafe { (*self.tlb).write.insert(page, host) };
        }
    }

    /// Whether native code may write `bytes` at `address`. The writes that
    /// change compiled code are left to the runtime, after which the region is
    /// compiled again.
    ///
    /// # Safety
    ///
    /// As for [`Self::cpu`].
    unsafe fn admits_write(&mut self, address: u32, bytes: &[u8]) -> bool {
        // SAFETY: Guaranteed by the caller.
        unsafe {
            !self.cpu().changes_code(address, bytes)
                && (!self.verify || self.is_ram(address, bytes.len() as u32))
        }
    }

    /// [`Self::admits_write`] for `bytes` of a register list, more of which can
    /// follow. The runtime would repeat the write if a later one were refused,
    /// so there must be no compiled code in reach of the list unless a repeated
    /// write has no effect.
    ///
    /// # Safety
    ///
    /// As for [`Self::cpu`].
    unsafe fn admits_list_write(&mut self, address: u32, bytes: &[u8]) -> bool {
        let size = bytes.len() as u32;
        // SAFETY: Guaranteed by the caller.
        unsafe {
            if self.cpu().code.covers(address, LIST_SIZE) {
                !self.cpu().changes_code(address, bytes) && self.is_ram(address, size)
            } else {
                !self.verify || self.is_ram(address, size)
            }
        }
    }

    /// # Safety
    ///
    /// As for [`Self::cpu`].
    unsafe fn read(&mut self, address: u32, size: u32) -> Option<u32> {
        // SAFETY: Guaranteed by the caller.
        let cpu = unsafe { self.cpu() };
        let mut bytes = [0u8; 4];
        cpu.memory
            .read(u64::from(address), &mut bytes[..size as usize])
            .ok()?;
        Some(u32::from_le_bytes(bytes))
    }

    /// # Safety
    ///
    /// As for [`Self::cpu`].
    unsafe fn write(&mut self, address: u32, size: u32, value: u32) -> bool {
        // SAFETY: Guaranteed by the caller.
        let cpu = unsafe { self.cpu() };
        let bytes = value.to_le_bytes();
        let bytes = &bytes[..size as usize];
        cpu.before_write(address, bytes);
        cpu.memory.write(u64::from(address), bytes).is_ok()
    }

    /// Loads `size` bytes and reserves them. The stores to their page have to
    /// reach the monitor from now on. If other processors use the memory, it
    /// can take back all pointers for stores.
    ///
    /// # Safety
    ///
    /// As for [`Self::cpu`].
    unsafe fn reserve(&mut self, address: u32, size: usize) -> Option<u32> {
        // SAFETY: Guaranteed by the caller, and as in `map_for_reads`.
        let (memory, table) = unsafe { (&mut (*self.cpu).memory, &mut (*self.tlb).write) };
        table.remove(address & !0xFFF);
        let bytes = memory.read_exclusive(u64::from(address), size);
        if memory.take_store_revocation() {
            table.clear();
        }
        let bytes = bytes.ok()?;
        let mut word = [0u8; 4];
        word[..bytes.len()].copy_from_slice(&bytes);
        Some(u32::from_le_bytes(word))
    }

    fn bus_fault(&mut self, address: u32, access: AccessType) {
        self.fault = Some(Fault::Bus { address, access });
    }

    /// [`guest_address`], or the fault of an access that is not aligned.
    fn aligned_address(&mut self, address: u64) -> Option<u32> {
        let guest = guest_address(address);
        if guest.is_none() {
            self.fault = Some(Fault::Unaligned {
                address: address as u32,
            });
        }
        guest
    }

    /// The guest address of an exclusive access that this run may perform. The
    /// comparison of a verified run cannot restore the monitor.
    fn exclusive_operand(&mut self, address: u64) -> Option<u32> {
        self.aligned_address(address & !EXCLUSIVE_BIT)
            .filter(|_| !self.verify)
    }
}

/// Loads `size` bytes. A signed load is refused unless it reads plain RAM,
/// because the instruction may execute again. An access that uses the monitor
/// clears it.
///
/// # Safety
///
/// Only native code calls this, with the context of the running region.
pub(super) unsafe extern "C" fn load(
    context: *mut Context,
    address: u64,
    size: u32,
    signed: u32,
) -> A64LoadRet {
    // SAFETY: Native code passes the context it was entered with, and nothing
    // else accesses it during the call.
    let context = unsafe { &mut *context };
    let clears_monitor = uses_monitor(address);
    let address = if clears_monitor {
        address & !EXCLUSIVE_BIT
    } else {
        address
    };
    let Some(address) = context.aligned_address(address) else {
        return REFUSED;
    };
    // SAFETY: This is a call from native code.
    unsafe {
        if (context.verify || signed != 0) && !context.is_ram(address, size) {
            return REFUSED;
        }
        let Some(value) = context.read(address, size) else {
            context.bus_fault(address, AccessType::Read);
            return REFUSED;
        };
        if clears_monitor {
            context.cpu().memory.clear_exclusive();
        }
        context.map_for_reads(address);
        let shift = 32 - 8 * size;
        let value = if signed != 0 {
            i64::from((value << shift) as i32 >> shift) as u64
        } else {
            u64::from(value)
        };
        A64LoadRet { value, ok: 1 }
    }
}

/// Stores the low `size` bytes of `value`.
///
/// # Safety
///
/// As for [`load`].
pub(super) unsafe extern "C" fn store(
    context: *mut Context,
    address: u64,
    value: u64,
    size: u32,
) -> u64 {
    // SAFETY: As in `load`.
    let context = unsafe { &mut *context };
    let Some(address) = context.aligned_address(address) else {
        return 0;
    };
    // SAFETY: This is a call from native code.
    unsafe {
        if !context.admits_write(address, &(value as u32).to_le_bytes()[..size as usize]) {
            return 0;
        }
        if !context.write(address, size, value as u32) {
            context.bus_fault(address, AccessType::Write);
            return 0;
        }
        context.map_for_writes(address);
    }
    1
}

/// Loads two words, the first one first. A fault of the second one leaves both
/// registers unchanged.
///
/// # Safety
///
/// As for [`load`]. `first` and `second` must be writable.
pub(super) unsafe extern "C" fn load_pair(
    context: *mut Context,
    address: u64,
    size: u64,
    first: *mut u64,
    second: *mut u64,
) -> u64 {
    debug_assert_eq!(size, 4);
    // SAFETY: As in `load`.
    let context = unsafe { &mut *context };
    let Some(address) = context.aligned_address(address) else {
        return 0;
    };
    let next = address.wrapping_add(4);
    // SAFETY: As in `load`.
    unsafe {
        if context.verify && !context.is_ram(address, 8) {
            return 0;
        }
        let Some(low) = context.read(address, 4) else {
            context.bus_fault(address, AccessType::Read);
            return 0;
        };
        let Some(high) = context.read(next, 4) else {
            context.bus_fault(next, AccessType::Read);
            return 0;
        };
        // SAFETY: Native code passes the addresses of two of its own slots.
        *first = u64::from(low);
        *second = u64::from(high);
        context.map_for_reads(address);
    }
    1
}

/// Stores two words, the first one first.
///
/// # Safety
///
/// As for [`load`].
pub(super) unsafe extern "C" fn store_pair(
    context: *mut Context,
    address: u64,
    first: u64,
    second: u64,
    size: u64,
) -> u64 {
    debug_assert_eq!(size, 4);
    // SAFETY: As in `load`.
    let context = unsafe { &mut *context };
    let Some(address) = context.aligned_address(address) else {
        return 0;
    };
    let both = u64::from(first as u32) | second << 32;
    // SAFETY: This is a call from native code.
    unsafe {
        if !context.admits_list_write(address, &both.to_le_bytes()) {
            return 0;
        }
        for (address, value) in [(address, first), (address.wrapping_add(4), second)] {
            if !context.write(address, 4, value as u32) {
                context.bus_fault(address, AccessType::Write);
                return 0;
            }
        }
        context.map_for_writes(address);
    }
    1
}

/// LDREX and its narrow forms.
///
/// # Safety
///
/// As for [`load`].
pub(super) unsafe extern "C" fn load_exclusive(
    context: *mut Context,
    address: u64,
    size: u64,
) -> A64LoadRet {
    // SAFETY: As in `load`.
    let context = unsafe { &mut *context };
    let Some(address) = context.exclusive_operand(address) else {
        return REFUSED;
    };
    // SAFETY: This is a call from native code.
    match unsafe { context.reserve(address, size as usize) } {
        Some(value) => loaded(value),
        None => {
            context.bus_fault(address, AccessType::Read);
            REFUSED
        }
    }
}

/// STREX and its narrow forms. The value is the status register. `size` may have
/// [`A64FrameMonitor::OPEN_GRANULE`], which has no meaning here: the addresses of
/// exclusive accesses match no page.
///
/// # Safety
///
/// As for [`load`].
pub(super) unsafe extern "C" fn store_exclusive(
    context: *mut Context,
    address: u64,
    value: u64,
    size: u64,
) -> A64LoadRet {
    // SAFETY: As in `load`.
    let context = unsafe { &mut *context };
    let Some(address) = context.exclusive_operand(address) else {
        return REFUSED;
    };
    let bytes = (value as u32).to_le_bytes();
    let bytes = &bytes[..(size & !A64FrameMonitor::OPEN_GRANULE) as usize];
    // SAFETY: This is a call from native code.
    let result = unsafe {
        if !context.admits_write(address, bytes) {
            return REFUSED;
        }
        context
            .cpu()
            .memory
            .write_exclusive(u64::from(address), bytes)
    };
    match result {
        Ok(written) => loaded(u32::from(!written)),
        Err(_) => {
            context.bus_fault(address, AccessType::Write);
            REFUSED
        }
    }
}

/// Stores `new` for a STREX whose LDREX loaded `expected` without a reservation,
/// if memory still holds that value. With [`EXCLUSIVE_BIT`] in the address,
/// makes the reservation under the same condition instead. The result is the
/// value in memory, which differs from `expected` if nothing was done.
///
/// # Safety
///
/// As for [`load`].
pub(super) unsafe extern "C" fn compare_and_swap(
    context: *mut Context,
    address: u64,
    expected: u64,
    new: u64,
    size: u64,
    _order: u64,
) -> A64LoadRet {
    // SAFETY: As in `load`.
    let context = unsafe { &mut *context };
    let only_reserves = uses_monitor(address);
    let Some(address) = exclusive_address(address).filter(|a| u64::from(*a) % size == 0) else {
        return REFUSED;
    };
    let (expected, new) = (expected as u32, new as u32);
    // SAFETY: This is a call from native code.
    unsafe {
        if !only_reserves && context.direct_writes {
            // The reservation below would keep a page that has no entry yet from
            // getting one.
            if (*context.tlb).write.host(address).is_none() {
                context.map_for_writes(address);
            }
            if let Some(host) = (*context.tlb).write.host(address) {
                // SAFETY: A mapped page is guest RAM, which outlives the native
                // call and which other threads only access atomically. The
                // aligned access does not cross its end.
                return loaded(swap_at(host, expected, new, size));
            }
        }
        let Some(found) = context.reserve(address, size as usize) else {
            return REFUSED;
        };
        if found != expected {
            context.cpu().memory.clear_exclusive();
            return loaded(found);
        }
        if only_reserves {
            return loaded(found);
        }
        let bytes = new.to_le_bytes();
        let bytes = &bytes[..size as usize];
        if !context.admits_write(address, bytes) {
            context.reserved = true;
            return REFUSED;
        }
        let cpu = context.cpu();
        cpu.before_write(address, bytes);
        match cpu.memory.write_exclusive(u64::from(address), bytes) {
            Ok(true) => {
                context.map_for_writes(address);
                loaded(expected)
            }
            // Another processor stored after the reservation.
            Ok(false) => loaded(!expected),
            Err(_) => {
                context.bus_fault(address, AccessType::Write);
                REFUSED
            }
        }
    }
}

/// CLREX.
///
/// # Safety
///
/// As for [`load`].
pub(super) unsafe extern "C" fn clear_exclusive(context: *mut Context) {
    // SAFETY: As in `load`.
    unsafe { (*context).cpu().memory.clear_exclusive() };
}
