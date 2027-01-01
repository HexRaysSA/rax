//! Guest memory callbacks of native code.
//!
//! A callback declines an access that faults, that reaches a device or that
//! writes to a page with translated code. Native code then hands the instruction
//! to the interpreter, which performs the access exactly once.

use std::sync::atomic::{Ordering, fence};

use rax_smir::abi::aarch64::x86_guest::{
    X86_HOST_ADDRESS_ALIGNED, X86_HOST_ADDRESS_WRITE, X86A64ExtState, X86A64HelperOp,
    X86A64OpHelper,
};
use rax_smir::abi::aarch64::{A64_FAST_TLB_SIZE, A64FastTlbEntry, Aarch64GuestRegs};
use rax_smir_interpreter::runtime::x86_aarch64_op_helper;

use super::context::{CLOSED_TLB, running};
use crate::cpu::X86_64Vcpu;
use crate::flags;

/// Largest access of the byte callbacks.
const MAX_BYTES: usize = 64;

/// Result of a scalar load in X0 and X1.
#[repr(C)]
pub(super) struct LoadResult {
    value: u64,
    ok: u64,
}

impl LoadResult {
    const DECLINED: Self = Self { value: 0, ok: 0 };
}

fn sign_extend(value: u64, size: u32) -> u64 {
    let shift = 64 - 8 * size;
    ((value << shift) as i64 >> shift) as u64
}

impl X86_64Vcpu {
    pub(super) fn jit_is_page_crossing(address: u64, size: usize) -> bool {
        (address & 0xFFF) as usize + size > 0x1000
    }

    /// Whether the interpreter has to perform the access because it might
    /// fault for its alignment.
    fn jit_access_may_misalign(&self, address: u64, size: usize) -> bool {
        address & (size as u64 - 1) != 0 && self.jit_checks_alignment()
    }

    fn jit_load(&mut self, address: u64, size: u32) -> Option<u64> {
        let address = self.jit_normalize_linear(address);
        if !matches!(size, 1 | 2 | 4 | 8) || self.jit_access_may_misalign(address, size as usize) {
            return None;
        }
        let fast = self
            .mmu
            .read_plain_ram_scalar_fast(address, size, &self.sregs, true);
        if fast.is_some() {
            return fast;
        }
        if !self
            .mmu
            .read_range_is_plain_ram(address, size as usize, &self.sregs)
        {
            return None;
        }
        self.read_mem(address, size as u8).ok()
    }

    /// Whether `size` bytes at a normalized address are RAM without translated
    /// code that the guest may write.
    pub(super) fn jit_is_plain_write(&mut self, address: u64, size: usize) -> bool {
        let Some(last) = address.checked_add(size as u64 - 1) else {
            return false;
        };
        !self.mmu.is_code_page(address)
            && !self.mmu.is_code_page(last)
            && self
                .mmu
                .write_range_is_plain_ram(address, size, &self.sregs)
    }

    fn jit_store(&mut self, address: u64, value: u64, size: u32) -> Option<()> {
        let address = self.jit_normalize_linear(address);
        if !matches!(size, 1 | 2 | 4 | 8)
            || self.jit_access_may_misalign(address, size as usize)
            || self.mmu.is_code_page(address)
            || !self.jit_log_write(address, size as usize)
        {
            return None;
        }
        let fast = self
            .mmu
            .write_plain_ram_scalar_fast(address, value, size, &self.sregs, true);
        if fast.is_some() {
            return fast;
        }
        // The first page of a crossing store must not change if the second one
        // refuses it.
        if !self.jit_is_plain_write(address, size as usize) {
            return None;
        }
        self.write_mem(address, value, size as u8).ok()
    }

    fn jit_read_bytes(&mut self, address: u64, bytes: &mut [u8]) -> Option<()> {
        let address = self.jit_normalize_linear(address);
        // The size does not tell how the instruction checks its alignment.
        if self.jit_checks_alignment()
            || !self
                .mmu
                .read_range_is_plain_ram(address, bytes.len(), &self.sregs)
        {
            return None;
        }
        self.mmu.read(address, bytes, &self.sregs).ok()?;
        if !Self::jit_is_page_crossing(address, bytes.len()) {
            self.jit_populate_read_tlb(address);
        }
        Some(())
    }

    fn jit_write_bytes(&mut self, address: u64, bytes: &[u8]) -> Option<()> {
        let address = self.jit_normalize_linear(address);
        if self.jit_checks_alignment()
            || !self.jit_is_plain_write(address, bytes.len())
            || !self.jit_log_write(address, bytes.len())
        {
            return None;
        }
        self.mmu.write(address, bytes, &self.sregs).ok()?;
        if !Self::jit_is_page_crossing(address, bytes.len()) {
            self.jit_populate_write_tlb(address);
        }
        Some(())
    }

    /// Let native code read the page of `address` without a callback.
    pub(super) fn jit_populate_read_tlb(&mut self, address: u64) {
        let address = self.jit_normalize_linear(address);
        let access = crate::memory::AccessType::Read;
        if let Ok(physical) = self.mmu.translate(address, access, &self.sregs) {
            self.mmu.populate_jit_read_tlb(address, physical);
        }
    }

    /// Let native code write the page of `address` without a callback.
    pub(super) fn jit_populate_write_tlb(&mut self, address: u64) {
        let address = self.jit_normalize_linear(address);
        let access = crate::memory::AccessType::Write;
        if let Ok(physical) = self.mmu.translate(address, access, &self.sregs) {
            self.mmu.populate_jit_write_tlb(address, physical);
        }
    }

    /// Host address of an operand in one page that native code can read.
    fn jit_host_read_address(&mut self, ext: &X86A64ExtState, address: u64) -> Option<u64> {
        let table = self.jit_open_table(ext, 0)?;
        self.jit_populate_read_tlb(address);
        // SAFETY: `table` is a table of `ext`.
        unsafe { fast_tlb_address(table, address) }
    }

    /// Host address of `size` bytes in one page that native code can write.
    fn jit_host_write_address(
        &mut self,
        ext: &X86A64ExtState,
        address: u64,
        size: usize,
    ) -> Option<u64> {
        let table = self.jit_open_table(ext, 1)?;
        if self.mmu.is_code_page(address) || !self.jit_log_write(address, size) {
            return None;
        }
        self.jit_populate_write_tlb(address);
        // SAFETY: `table` is a table of `ext`.
        unsafe { fast_tlb_address(table, address) }
    }

    /// The fast TLB that native code uses for reads (0) or writes (1), unless the
    /// runtime has to see each access.
    fn jit_open_table(&self, ext: &X86A64ExtState, access: usize) -> Option<u64> {
        let ac = usize::from(self.regs.rflags & flags::bits::AC != 0);
        let table = ext.tlbs_by_ac[ac][access];
        (table != CLOSED_TLB.address()).then_some(table)
    }

    /// Order an access of a callback like the native access that it replaces.
    fn jit_order_access(&self, ordering: Ordering) {
        if self.mmu.host_ordering().is_software() {
            fence(ordering);
        }
    }
}

/// Host address of a normalized guest address, if the fast TLB at `table` has its
/// page.
///
/// # Safety
///
/// `table` is a fast TLB of the running vCPU.
unsafe fn fast_tlb_address(table: u64, address: u64) -> Option<u64> {
    let index = (address >> 12) as usize % A64_FAST_TLB_SIZE;
    // SAFETY: a fast TLB has `A64_FAST_TLB_SIZE` entries, and only the thread of
    // its vCPU uses it.
    let entry = unsafe { *(table as *const A64FastTlbEntry).add(index) };
    (entry.vpage_tag == address & !0xFFF).then(|| address.wrapping_add(entry.host_addend))
}

/// Loads `size` bytes, extended to 64 bits.
///
/// # Safety
///
/// `state` is the register state of a region that this thread is running.
pub(super) unsafe extern "C" fn rax_x86_a64_load(
    state: *mut Aarch64GuestRegs,
    address: u64,
    size: u32,
    signed: u32,
) -> LoadResult {
    // SAFETY: see the function contract.
    let cpu = unsafe { vcpu(state) };
    let Some(value) = cpu.jit_load(address, size) else {
        return LoadResult::DECLINED;
    };
    cpu.jit_order_access(Ordering::Acquire);
    LoadResult {
        value: if signed != 0 {
            sign_extend(value, size)
        } else {
            value
        },
        ok: 1,
    }
}

/// Stores the low `size` bytes of `value`. Returns zero if nothing was stored.
///
/// # Safety
///
/// As for [`rax_x86_a64_load`].
pub(super) unsafe extern "C" fn rax_x86_a64_store(
    state: *mut Aarch64GuestRegs,
    address: u64,
    value: u64,
    size: u32,
) -> u64 {
    // SAFETY: see the function contract.
    let cpu = unsafe { vcpu(state) };
    cpu.jit_order_access(Ordering::Release);
    u64::from(cpu.jit_store(address, value, size).is_some())
}

/// The vCPU that a native region belongs to, with what [`running`] takes over.
///
/// # Safety
///
/// The contract of [`running`] applies.
unsafe fn vcpu<'a>(state: *mut Aarch64GuestRegs) -> &'a mut X86_64Vcpu {
    // SAFETY: see the function contract. The reference to the context ends here.
    unsafe { running(state) }.0
}

/// Implements [`X86A64ReadBytes`](rax_smir::abi::aarch64::x86_guest::X86A64ReadBytes).
///
/// # Safety
///
/// `state` is the register state of a region that this thread is running, and
/// `destination` is valid for writes of `size` bytes outside the vCPU.
pub(super) unsafe extern "C" fn rax_x86_a64_read_bytes(
    state: *mut Aarch64GuestRegs,
    address: u64,
    destination: *mut u8,
    size: u64,
) -> u64 {
    let mut bytes = [0; MAX_BYTES];
    let Some(bytes) = bytes.get_mut(..size as usize).filter(|b| !b.is_empty()) else {
        return 0;
    };
    // SAFETY: see the function contract.
    let cpu = unsafe { vcpu(state) };
    #[cfg(test)]
    {
        cpu.jit_vector_calls += 1;
    }
    if cpu.jit_read_bytes(address, bytes).is_none() {
        return 0;
    }
    cpu.jit_order_access(Ordering::Acquire);
    // SAFETY: the caller guarantees `size` writable bytes at `destination`,
    // which `bytes`, a local array, cannot overlap.
    unsafe { destination.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
    1
}

/// Implements [`X86A64WriteBytes`](rax_smir::abi::aarch64::x86_guest::X86A64WriteBytes).
///
/// # Safety
///
/// `state` is the register state of a region that this thread is running, and
/// `source` is valid for reads of `size` bytes outside the vCPU.
pub(super) unsafe extern "C" fn rax_x86_a64_write_bytes(
    state: *mut Aarch64GuestRegs,
    address: u64,
    source: *const u8,
    size: u64,
) -> u64 {
    let mut bytes = [0; MAX_BYTES];
    let Some(bytes) = bytes.get_mut(..size as usize).filter(|b| !b.is_empty()) else {
        return 0;
    };
    // SAFETY: the caller guarantees `size` readable bytes at `source`, which
    // `bytes`, a local array, cannot overlap.
    unsafe { source.copy_to_nonoverlapping(bytes.as_mut_ptr(), bytes.len()) };
    // SAFETY: see the function contract.
    let cpu = unsafe { vcpu(state) };
    #[cfg(test)]
    {
        cpu.jit_vector_calls += 1;
    }
    cpu.jit_order_access(Ordering::Release);
    u64::from(cpu.jit_write_bytes(address, bytes).is_some())
}

/// Implements [`X86A64ProbeBytes`](rax_smir::abi::aarch64::x86_guest::X86A64ProbeBytes).
///
/// # Safety
///
/// `state` is the register state of a region that this thread is running.
pub(super) unsafe extern "C" fn rax_x86_a64_probe_bytes(
    state: *mut Aarch64GuestRegs,
    address: u64,
    size: u64,
    write: u64,
) -> u64 {
    if size == 0 || size > MAX_BYTES as u64 {
        return 0;
    }
    // SAFETY: see the function contract.
    let cpu = unsafe { vcpu(state) };
    let address = cpu.jit_normalize_linear(address);
    let size = size as usize;
    u64::from(if write != 0 {
        cpu.jit_is_plain_write(address, size)
    } else {
        cpu.mmu.read_range_is_plain_ram(address, size, &cpu.sregs)
    })
}

/// Implements [`X86A64HostAddress`](rax_smir::abi::aarch64::x86_guest::X86A64HostAddress).
///
/// # Safety
///
/// `state` is the register state of a region that this thread is running.
pub(super) unsafe extern "C" fn rax_x86_a64_host_address(
    state: *mut Aarch64GuestRegs,
    address: u64,
    size: u64,
    access: u64,
) -> u64 {
    // SAFETY: see the function contract.
    let (cpu, context) = unsafe { running(state) };
    let address = cpu.jit_normalize_linear(address);
    let misaligned = access & X86_HOST_ADDRESS_ALIGNED != 0 && address & (size - 1) != 0;
    if misaligned || X86_64Vcpu::jit_is_page_crossing(address, size as usize) {
        return 0;
    }
    let host_address = if access & X86_HOST_ADDRESS_WRITE != 0 {
        cpu.jit_host_write_address(&context.ext, address, size as usize)
    } else {
        cpu.jit_host_read_address(&context.ext, address)
    };
    host_address.unwrap_or(0)
}

/// Address of the function that executes the instructions which the vector
/// lowerer hands to a helper. It counts them if `counted` is set.
pub(super) fn operation_helper(counted: bool) -> u64 {
    let helper: X86A64OpHelper = if counted {
        rax_x86_a64_counted_op_helper
    } else {
        x86_aarch64_op_helper
    };
    helper as usize as u64
}

/// Like [`x86_aarch64_op_helper`] for a vCPU with counters.
///
/// # Safety
///
/// The contract of [`x86_aarch64_op_helper`] applies, and `state` is the register
/// state of a region that this thread is running.
unsafe extern "C" fn rax_x86_a64_counted_op_helper(
    state: *mut Aarch64GuestRegs,
    instruction: *const X86A64HelperOp,
) -> u64 {
    // SAFETY: the descriptor is live, and the reference to the vCPU ends before
    // the helper uses the state.
    unsafe {
        if let Some(first) = (*instruction).ops.first() {
            vcpu(state).jit_count_helper(first.guest_pc);
        }
        x86_aarch64_op_helper(state, instruction)
    }
}
