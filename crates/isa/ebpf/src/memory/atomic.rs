//! Indivisible guest-order transactions on shared RAM.

use std::sync::atomic::Ordering;

use rax_memory::atomic_ram::{self, RamAtomicOp};
use rax_memory::code_pages::CodePageDirectory;
use rax_memory::reservations::MemoryDomain;
use rax_state::Endian;
use vm_memory::GuestMemoryMmap;

use super::{AtomicKind, EbpfMemFault, EbpfMemWidth};

pub(super) fn shared_memory(
    memory: &GuestMemoryMmap,
    addr: u64,
    width: EbpfMemWidth,
    endian: Endian,
    kind: AtomicKind,
    operand: u64,
    expected: u64,
) -> Result<u64, EbpfMemFault> {
    let fault = || EbpfMemFault {
        addr,
        size: width.bytes(),
        write: true,
    };
    let bytes = match width {
        EbpfMemWidth::B4 => 4usize,
        EbpfMemWidth::B8 => 8usize,
        _ => return Err(fault()),
    };
    // Enforce architectural alignment & mapping bounds without a global mutex.
    if (addr as usize) & (bytes - 1) != 0 {
        return Err(fault());
    }
    let ptr = atomic_ram::contiguous_host_ptr(memory, addr, bytes).ok_or_else(fault)?;
    let domain = MemoryDomain::for_memory(memory);
    let cpd = CodePageDirectory::for_memory(memory);

    let old = if endian == Endian::Little {
        if kind == AtomicKind::Cmpxchg {
            let (old, ok) = unsafe {
                atomic_ram::atomic_cas_le_ptr(
                    ptr,
                    bytes,
                    expected,
                    operand,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
            };
            if ok {
                domain.notify_host_write(ptr as usize, bytes);
                cpd.notify_write_host(ptr as usize, bytes, None);
            }
            old
        } else {
            let op = match kind {
                AtomicKind::Add { .. } => RamAtomicOp::Add,
                AtomicKind::Or { .. } => RamAtomicOp::Or,
                AtomicKind::And { .. } => RamAtomicOp::And,
                AtomicKind::Xor { .. } => RamAtomicOp::Xor,
                AtomicKind::Xchg => RamAtomicOp::Swap,
                AtomicKind::Cmpxchg => return Err(fault()),
            };
            let old =
                unsafe { atomic_ram::atomic_rmw_le_ptr(ptr, bytes, op, operand, Ordering::SeqCst) };
            domain.notify_host_write(ptr as usize, bytes);
            cpd.notify_write_host(ptr as usize, bytes, None);
            old
        }
    } else {
        // Big-endian CAS loop over aligned host atomics (no global lock).
        let swap_endian = |v: u64| {
            if bytes == 4 {
                u64::from((v as u32).swap_bytes())
            } else {
                v.swap_bytes()
            }
        };
        let mut cur_le =
            unsafe { atomic_ram::atomic_load_le_ptr(ptr as *const u8, bytes, Ordering::SeqCst) };
        loop {
            let old_be = swap_endian(cur_le);
            if kind == AtomicKind::Cmpxchg {
                let mask = if bytes == 4 {
                    u64::from(u32::MAX)
                } else {
                    u64::MAX
                };
                if (old_be & mask) != (expected & mask) {
                    break old_be & mask;
                }
            }
            let next_be = match kind {
                AtomicKind::Add { .. } => old_be.wrapping_add(operand),
                AtomicKind::Or { .. } => old_be | operand,
                AtomicKind::And { .. } => old_be & operand,
                AtomicKind::Xor { .. } => old_be ^ operand,
                AtomicKind::Xchg | AtomicKind::Cmpxchg => operand,
            };
            let next_le = swap_endian(next_be);
            let (actual_le, ok) = unsafe {
                atomic_ram::atomic_cas_le_ptr(
                    ptr,
                    bytes,
                    cur_le,
                    next_le,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
            };
            if ok {
                domain.notify_host_write(ptr as usize, bytes);
                cpd.notify_write_host(ptr as usize, bytes, None);
                break old_be;
            }
            cur_le = actual_le;
        }
    };
    Ok(old)
}
