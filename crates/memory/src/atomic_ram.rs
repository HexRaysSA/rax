//! Data-race-free atomic guest RAM access substrate.
//!
//! Under multithreaded execution (parallel vCPUs, parallel `rax-user` threads,
//! or concurrent DMA workers), plain Rust reads/writes (`ptr::read`,
//! `ptr::write`, `ptr::copy_nonoverlapping`, and `vm-memory`'s `read_slice`/
//! `write_slice` above `size_of::<usize>()`) on shared guest RAM are undefined
//! behavior under the Rust/LLVM memory model.
//!
//! This module provides:
//! 1. **Ordinary guest loads/stores** (`read_bytes_relaxed*`, `write_bytes_relaxed*`,
//!    `read_u*_relaxed_ptr`, `write_u*_relaxed_ptr`) implemented via naturally
//!    aligned `AtomicU{8,16,32,64}` with `Ordering::Relaxed` — preserving
//!    architectural single-copy atomicity for aligned 1/2/4/8-byte accesses
//!    while compiling to plain `mov`/`ldr`/`str` instructions with zero locks.
//! 2. **Architectural atomic primitives** (`atomic_load`, `atomic_store`,
//!    `atomic_rmw`, `atomic_cas`, `atomic_cas_128`, `atomic_cmpccxadd`) using
//!    native hardware atomics (`AtomicU{8,16,32,64}`, x86-64 `lock cmpxchg16b`,
//!    AArch64 `ldaxp`/`stlxp`) on naturally aligned RAM addresses. A misaligned
//!    operation within 16 aligned bytes exchanges all of them (`quadword`). A
//!    cache-line-striped split-lock table (`SPLIT_LOCKS`, rank `MemoryStripe`)
//!    serves those that leave such a block or a region. It keeps out only the
//!    operations that use it as well.
//! 3. **Coherence hooks** integrating with `MemoryDomain` (exclusive monitors &
//!    write watches) and `CodePageDirectory` (cross-vCPU SMC invalidation).

use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Mutex, MutexGuard, OnceLock};
use vm_memory::{GuestAddress, GuestMemory, GuestMemoryError, GuestMemoryMmap, GuestMemoryRegion};

use crate::quadword::{Part, load_misaligned, store_misaligned};
pub use crate::quadword::{load_quadword, store_quadword};

const SPLIT_LOCK_STRIPES: usize = 256;

#[repr(align(64))]
struct SplitStripe(Mutex<()>);

fn split_locks() -> &'static [SplitStripe; SPLIT_LOCK_STRIPES] {
    static LOCKS: OnceLock<Box<[SplitStripe; SPLIT_LOCK_STRIPES]>> = OnceLock::new();
    LOCKS.get_or_init(|| {
        let vec: Vec<SplitStripe> = (0..SPLIT_LOCK_STRIPES)
            .map(|_| SplitStripe(Mutex::new(())))
            .collect();
        vec.into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("exact stripe count"))
    })
}

/// RAII guard locking 1 or 2 cache-line stripes in strictly ascending stripe
/// index order (immune to AB-BA deadlock).
pub struct SplitLockGuard {
    _first: MutexGuard<'static, ()>,
    _second: Option<MutexGuard<'static, ()>>,
}

/// Lock the 64-byte cache-line stripe(s) covering `[host_addr, host_addr + len)`.
///
/// Only needed for guest atomics that are in two blocks of 16 bytes or in two
/// regions, and on hosts without native 128-bit CAS.
pub fn lock_split_stripes(host_addr: usize, len: usize) -> SplitLockGuard {
    let s0 = (host_addr >> 6) & (SPLIT_LOCK_STRIPES - 1);
    let end_addr = host_addr.saturating_add(len.saturating_sub(1));
    let s1 = (end_addr >> 6) & (SPLIT_LOCK_STRIPES - 1);
    let stripes = split_locks();
    if s0 == s1 {
        let g0 = stripes[s0]
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        SplitLockGuard {
            _first: g0,
            _second: None,
        }
    } else {
        let (lo, hi) = if s0 < s1 { (s0, s1) } else { (s1, s0) };
        let g0 = stripes[lo]
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let g1 = stripes[hi]
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        SplitLockGuard {
            _first: g0,
            _second: Some(g1),
        }
    }
}

/// Supported architectural read-modify-write operations on guest RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RamAtomicOp {
    Add,
    Sub,
    Adc(bool),
    Sbb(bool),
    Neg,
    Not,
    And,
    Or,
    Xor,
    Nand,
    Swap,
    Min,
    Max,
    Umin,
    Umax,
    /// Bit test and set (`operand` = bit index modulo width*8).
    Bts,
    /// Bit test and reset (`operand` = bit index modulo width*8).
    Btr,
    /// Bit test and complement (`operand` = bit index modulo width*8).
    Btc,
}

impl RamAtomicOp {
    /// Compute the replacement value from the loaded `old` value for `width`
    /// bytes (`1 | 2 | 4 | 8`).
    #[inline]
    pub fn apply(self, old: u64, operand: u64, width: usize) -> u64 {
        let bits = (width * 8) as u32;
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let o = old & mask;
        let rhs = operand & mask;
        let res = match self {
            Self::Add => o.wrapping_add(rhs),
            Self::Sub => o.wrapping_sub(rhs),
            Self::Adc(cf) => o.wrapping_add(rhs).wrapping_add(u64::from(cf)),
            Self::Sbb(cf) => o.wrapping_sub(rhs).wrapping_sub(u64::from(cf)),
            Self::Neg => (0u64).wrapping_sub(o),
            Self::Not => !o,
            Self::And => o & rhs,
            Self::Or => o | rhs,
            Self::Xor => o ^ rhs,
            Self::Nand => !(o & rhs),
            Self::Swap => rhs,
            Self::Umin => o.min(rhs),
            Self::Umax => o.max(rhs),
            Self::Min => {
                let so = sign_extend(o, bits);
                let sr = sign_extend(rhs, bits);
                (so.min(sr) as u64) & mask
            }
            Self::Max => {
                let so = sign_extend(o, bits);
                let sr = sign_extend(rhs, bits);
                (so.max(sr) as u64) & mask
            }
            Self::Bts => o | (1u64 << ((operand as u32) & (bits - 1))),
            Self::Btr => o & !(1u64 << ((operand as u32) & (bits - 1))),
            Self::Btc => o ^ (1u64 << ((operand as u32) & (bits - 1))),
        };
        res & mask
    }
}

#[inline]
fn sign_extend(val: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((val << shift) as i64) >> shift
}

// ============================================================================
// Raw Host Pointer Relaxed Atomic Reads & Writes (Data-Race-Free)
// ============================================================================

/// Read `dst.len()` bytes from shared guest RAM at `ptr` using relaxed atomic
/// loads in the largest naturally aligned chunks (8 -> 4 -> 2 -> 1 byte).
///
/// A misaligned value of 2, 4 or 8 bytes is one load of the host, as in native
/// code. On most hosts, no other access divides it if it is in 16 aligned bytes. A
/// value of 16 bytes at a multiple of 16 is one [`load_quadword`].
///
/// # Safety
/// `[ptr, ptr + dst.len())` must point into a live mapped guest RAM allocation.
#[inline]
pub unsafe fn read_bytes_relaxed_ptr(mut ptr: *const u8, mut dst: &mut [u8]) {
    let width = dst.len();
    if matches!(width, 2 | 4 | 8) && ptr as usize % width != 0 {
        // SAFETY: The caller guarantees the range.
        let value = unsafe { load_misaligned(ptr, width) };
        dst.copy_from_slice(&value.to_le_bytes()[..width]);
        return;
    }
    if ptr as usize % 16 == 0
        && let Ok(bytes) = <&mut [u8; 16]>::try_from(&mut *dst)
    {
        // SAFETY: The caller guarantees the range, which is aligned.
        let (low, high) = unsafe { load_quadword(ptr) };
        *bytes = (u128::from(low) | u128::from(high) << 64).to_le_bytes();
        return;
    }
    while !dst.is_empty() {
        let addr = ptr as usize;
        let len = dst.len();
        if len >= 8 && (addr & 7) == 0 {
            let (words, rest) = dst.as_chunks_mut();
            for word in words {
                let v = unsafe { (&*(ptr as *const AtomicU64)).load(Ordering::Relaxed) };
                *word = v.to_ne_bytes();
                ptr = unsafe { ptr.add(8) };
            }
            dst = rest;
        } else if len >= 4 && (addr & 3) == 0 {
            let v = unsafe { (&*(ptr as *const AtomicU32)).load(Ordering::Relaxed) };
            dst[..4].copy_from_slice(&v.to_ne_bytes());
            ptr = unsafe { ptr.add(4) };
            dst = &mut dst[4..];
        } else if len >= 2 && (addr & 1) == 0 {
            let v = unsafe { (&*(ptr as *const AtomicU16)).load(Ordering::Relaxed) };
            dst[..2].copy_from_slice(&v.to_ne_bytes());
            ptr = unsafe { ptr.add(2) };
            dst = &mut dst[2..];
        } else {
            let v = unsafe { (&*(ptr as *const AtomicU8)).load(Ordering::Relaxed) };
            dst[0] = v;
            ptr = unsafe { ptr.add(1) };
            dst = &mut dst[1..];
        }
    }
}

/// Write `src.len()` bytes into shared guest RAM at `ptr` using relaxed atomic
/// stores in the largest naturally aligned chunks (8 -> 4 -> 2 -> 1 byte). A
/// misaligned value of 2, 4 or 8 bytes is one store of the host, and an aligned one
/// of 16 bytes is one [`store_quadword`], as for [`read_bytes_relaxed_ptr`].
///
/// # Safety
/// `[ptr, ptr + src.len())` must point into a live writable guest RAM allocation.
#[inline]
pub unsafe fn write_bytes_relaxed_ptr(mut ptr: *mut u8, mut src: &[u8]) {
    let width = src.len();
    if matches!(width, 2 | 4 | 8) && ptr as usize % width != 0 {
        let mut value = [0; 8];
        value[..width].copy_from_slice(src);
        // SAFETY: The caller guarantees the range.
        unsafe { store_misaligned(ptr, width, u64::from_le_bytes(value)) };
        return;
    }
    if ptr as usize % 16 == 0
        && let Ok(bytes) = <[u8; 16]>::try_from(src)
    {
        let block = u128::from_le_bytes(bytes);
        // SAFETY: The caller guarantees the range, which is aligned.
        unsafe { store_quadword(ptr, (block as u64, (block >> 64) as u64)) };
        return;
    }
    while !src.is_empty() {
        let addr = ptr as usize;
        let len = src.len();
        if len >= 8 && (addr & 7) == 0 {
            let (words, rest) = src.as_chunks();
            for word in words {
                // SAFETY: `ptr` stays 8-byte aligned, and each word of `src` has
                // its 8 bytes in the range that the caller guarantees.
                unsafe {
                    (&*(ptr as *const AtomicU64))
                        .store(u64::from_ne_bytes(*word), Ordering::Relaxed)
                };
                ptr = unsafe { ptr.add(8) };
            }
            src = rest;
        } else if len >= 4 && (addr & 3) == 0 {
            let mut buf = [0u8; 4];
            buf.copy_from_slice(&src[..4]);
            unsafe {
                (&*(ptr as *const AtomicU32)).store(u32::from_ne_bytes(buf), Ordering::Relaxed)
            };
            ptr = unsafe { ptr.add(4) };
            src = &src[4..];
        } else if len >= 2 && (addr & 1) == 0 {
            let mut buf = [0u8; 2];
            buf.copy_from_slice(&src[..2]);
            unsafe {
                (&*(ptr as *const AtomicU16)).store(u16::from_ne_bytes(buf), Ordering::Relaxed)
            };
            ptr = unsafe { ptr.add(2) };
            src = &src[2..];
        } else {
            unsafe { (&*(ptr as *const AtomicU8)).store(src[0], Ordering::Relaxed) };
            ptr = unsafe { ptr.add(1) };
            src = &src[1..];
        }
    }
}

/// Copy `len` bytes from `src` to `dst`, as [`read_bytes_relaxed_ptr`] and
/// [`write_bytes_relaxed_ptr`] access them, in no particular order.
///
/// # Safety
/// `[src, src + len)` and `[dst, dst + len)` must point into live guest RAM
/// allocations, the second one into a writable one. They must not overlap.
pub unsafe fn copy_bytes_relaxed_ptr(src: *const u8, dst: *mut u8, len: usize) {
    const BLOCK: usize = 64;
    let is_aligned = (src as usize | dst as usize) & 7 == 0;
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if is_aligned && len >= BLOCK {
        done = len - len % BLOCK;
        // SAFETY: The caller guarantees both ranges. Each register of a pair at
        // an address that is a multiple of 8 is an access of its own that no
        // other one divides (Arm ARM B2.2.1), as with a relaxed atomic. The
        // operands name everything that the code changes.
        unsafe {
            std::arch::asm!(
                "2:",
                "ldp {a}, {b}, [{src}]",
                "ldp {c}, {d}, [{src}, #16]",
                "ldp {e}, {f}, [{src}, #32]",
                "ldp {g}, {h}, [{src}, #48]",
                "add {src}, {src}, #64",
                "stp {a}, {b}, [{dst}]",
                "stp {c}, {d}, [{dst}, #16]",
                "stp {e}, {f}, [{dst}, #32]",
                "stp {g}, {h}, [{dst}, #48]",
                "add {dst}, {dst}, #64",
                "subs {left}, {left}, #64",
                "b.ne 2b",
                src = inout(reg) src => _,
                dst = inout(reg) dst => _,
                left = inout(reg) done => _,
                a = out(reg) _,
                b = out(reg) _,
                c = out(reg) _,
                d = out(reg) _,
                e = out(reg) _,
                f = out(reg) _,
                g = out(reg) _,
                h = out(reg) _,
                options(nostack),
            );
        }
    }
    while is_aligned && len - done >= 8 {
        // SAFETY: Both quadwords are in the ranges of the caller and aligned.
        unsafe {
            let word = (*src.add(done).cast::<AtomicU64>()).load(Ordering::Relaxed);
            (*dst.add(done).cast::<AtomicU64>()).store(word, Ordering::Relaxed);
        }
        done += 8;
    }
    let mut block = [0; BLOCK];
    while done < len {
        let bytes = &mut block[..BLOCK.min(len - done)];
        // SAFETY: Both parts are in the ranges of the caller.
        unsafe {
            read_bytes_relaxed_ptr(src.add(done), bytes);
            write_bytes_relaxed_ptr(dst.add(done), bytes);
        }
        done += bytes.len();
    }
}

/// Single-copy atomic relaxed read of a `u8` at `ptr`.
///
/// # Safety
/// `ptr` must point to 1 readable byte in a live guest RAM allocation.
#[inline(always)]
pub unsafe fn read_u8_relaxed_ptr(ptr: *const u8) -> u8 {
    unsafe { (&*(ptr as *const AtomicU8)).load(Ordering::Relaxed) }
}

/// Single-copy atomic relaxed write of a `u8` at `ptr`.
///
/// # Safety
/// `ptr` must point to 1 writable byte in a live guest RAM allocation.
#[inline(always)]
pub unsafe fn write_u8_relaxed_ptr(ptr: *mut u8, val: u8) {
    unsafe { (&*(ptr as *const AtomicU8)).store(val, Ordering::Relaxed) };
}

/// Data-race-free little-endian `u16` read (single-copy atomic if 2-byte aligned).
///
/// # Safety
/// `[ptr, ptr + 2)` must point to readable bytes in a live guest RAM allocation.
#[inline(always)]
pub unsafe fn read_u16_le_relaxed_ptr(ptr: *const u8) -> u16 {
    if (ptr as usize) & 1 == 0 {
        let raw = unsafe { (&*(ptr as *const AtomicU16)).load(Ordering::Relaxed) };
        u16::from_le_bytes(raw.to_ne_bytes())
    } else {
        // SAFETY: The caller guarantees the range.
        unsafe { load_misaligned(ptr, 2) as u16 }
    }
}

/// Data-race-free little-endian `u16` write (single-copy atomic if 2-byte aligned).
///
/// # Safety
/// `[ptr, ptr + 2)` must point to writable bytes in a live guest RAM allocation.
#[inline(always)]
pub unsafe fn write_u16_le_relaxed_ptr(ptr: *mut u8, val: u16) {
    if (ptr as usize) & 1 == 0 {
        let raw = u16::from_ne_bytes(val.to_le_bytes());
        unsafe { (&*(ptr as *const AtomicU16)).store(raw, Ordering::Relaxed) };
    } else {
        // SAFETY: The caller guarantees the range.
        unsafe { store_misaligned(ptr, 2, val.into()) };
    }
}

/// Data-race-free little-endian `u32` read (single-copy atomic if 4-byte aligned).
///
/// # Safety
/// `[ptr, ptr + 4)` must point to readable bytes in a live guest RAM allocation.
#[inline(always)]
pub unsafe fn read_u32_le_relaxed_ptr(ptr: *const u8) -> u32 {
    if (ptr as usize) & 3 == 0 {
        let raw = unsafe { (&*(ptr as *const AtomicU32)).load(Ordering::Relaxed) };
        u32::from_le_bytes(raw.to_ne_bytes())
    } else {
        // SAFETY: The caller guarantees the range.
        unsafe { load_misaligned(ptr, 4) as u32 }
    }
}

/// Data-race-free little-endian `u32` write (single-copy atomic if 4-byte aligned).
///
/// # Safety
/// `[ptr, ptr + 4)` must point to writable bytes in a live guest RAM allocation.
#[inline(always)]
pub unsafe fn write_u32_le_relaxed_ptr(ptr: *mut u8, val: u32) {
    if (ptr as usize) & 3 == 0 {
        let raw = u32::from_ne_bytes(val.to_le_bytes());
        unsafe { (&*(ptr as *const AtomicU32)).store(raw, Ordering::Relaxed) };
    } else {
        // SAFETY: The caller guarantees the range.
        unsafe { store_misaligned(ptr, 4, val.into()) };
    }
}

/// Data-race-free little-endian `u64` read (single-copy atomic if 8-byte aligned).
///
/// # Safety
/// `[ptr, ptr + 8)` must point to readable bytes in a live guest RAM allocation.
#[inline(always)]
pub unsafe fn read_u64_le_relaxed_ptr(ptr: *const u8) -> u64 {
    if (ptr as usize) & 7 == 0 {
        let raw = unsafe { (&*(ptr as *const AtomicU64)).load(Ordering::Relaxed) };
        u64::from_le_bytes(raw.to_ne_bytes())
    } else {
        // SAFETY: The caller guarantees the range.
        unsafe { load_misaligned(ptr, 8) }
    }
}

/// Data-race-free little-endian `u64` write (single-copy atomic if 8-byte aligned).
///
/// # Safety
/// `[ptr, ptr + 8)` must point to writable bytes in a live guest RAM allocation.
#[inline(always)]
pub unsafe fn write_u64_le_relaxed_ptr(ptr: *mut u8, val: u64) {
    if (ptr as usize) & 7 == 0 {
        let raw = u64::from_ne_bytes(val.to_le_bytes());
        unsafe { (&*(ptr as *const AtomicU64)).store(raw, Ordering::Relaxed) };
    } else {
        // SAFETY: The caller guarantees the range.
        unsafe { store_misaligned(ptr, 8, val) };
    }
}

// ============================================================================
// Raw Host Pointer Ordered Atomics, RMWs, CAS, and 128-bit CAS
// ============================================================================

/// Ordered atomic little-endian load of `width` bytes (`1 | 2 | 4 | 8`).
///
/// # Safety
/// `[ptr, ptr + width)` must point to readable bytes in a live guest RAM allocation.
pub unsafe fn atomic_load_le_ptr(ptr: *const u8, width: usize, order: Ordering) -> u64 {
    let addr = ptr as usize;
    let load_order = match order {
        Ordering::Release => Ordering::Relaxed,
        Ordering::AcqRel => Ordering::Acquire,
        other => other,
    };
    match width {
        1 => u64::from(unsafe { (&*(ptr as *const AtomicU8)).load(load_order) }),
        2 if addr & 1 == 0 => {
            let raw = unsafe { (&*(ptr as *const AtomicU16)).load(load_order) };
            u64::from(u16::from_le_bytes(raw.to_ne_bytes()))
        }
        4 if addr & 3 == 0 => {
            let raw = unsafe { (&*(ptr as *const AtomicU32)).load(load_order) };
            u64::from(u32::from_le_bytes(raw.to_ne_bytes()))
        }
        8 if addr & 7 == 0 => {
            let raw = unsafe { (&*(ptr as *const AtomicU64)).load(load_order) };
            u64::from_le_bytes(raw.to_ne_bytes())
        }
        _ => {
            let value = if let Some(part) = Part::new(ptr.cast_mut(), width) {
                // SAFETY: The caller guarantees the range, and RAM is mapped in pages.
                unsafe { part.load() }
            } else {
                let _guard = lock_split_stripes(addr, width);
                let mut buf = [0u8; 8];
                unsafe { read_bytes_relaxed_ptr(ptr, &mut buf[..width]) };
                u64::from_le_bytes(buf)
            };
            if matches!(load_order, Ordering::Acquire | Ordering::SeqCst) {
                fence(load_order);
            }
            value
        }
    }
}

/// Ordered atomic little-endian store of `width` bytes (`1 | 2 | 4 | 8`).
///
/// # Safety
/// `[ptr, ptr + width)` must point to writable bytes in a live guest RAM allocation.
pub unsafe fn atomic_store_le_ptr(ptr: *mut u8, width: usize, val: u64, order: Ordering) {
    let addr = ptr as usize;
    let store_order = match order {
        Ordering::Acquire => Ordering::Relaxed,
        Ordering::AcqRel => Ordering::Release,
        other => other,
    };
    match width {
        1 => unsafe { (&*(ptr as *const AtomicU8)).store(val as u8, store_order) },
        2 if addr & 1 == 0 => {
            let raw = u16::from_ne_bytes((val as u16).to_le_bytes());
            unsafe { (&*(ptr as *const AtomicU16)).store(raw, store_order) };
        }
        4 if addr & 3 == 0 => {
            let raw = u32::from_ne_bytes((val as u32).to_le_bytes());
            unsafe { (&*(ptr as *const AtomicU32)).store(raw, store_order) };
        }
        8 if addr & 7 == 0 => {
            let raw = u64::from_ne_bytes(val.to_le_bytes());
            unsafe { (&*(ptr as *const AtomicU64)).store(raw, store_order) };
        }
        _ => {
            if matches!(store_order, Ordering::Release | Ordering::SeqCst) {
                fence(store_order);
            }
            if let Some(part) = Part::new(ptr, width) {
                // SAFETY: The caller guarantees the range, and RAM is mapped in pages.
                unsafe { part.store(val) };
            } else {
                let _guard = lock_split_stripes(addr, width);
                let bytes = val.to_le_bytes();
                unsafe { write_bytes_relaxed_ptr(ptr, &bytes[..width]) };
            }
            if store_order == Ordering::SeqCst {
                fence(Ordering::SeqCst);
            }
        }
    }
}

/// Ordered atomic little-endian read-modify-write of `width` bytes (`1 | 2 | 4 | 8`).
/// Returns the previous little-endian value (zero-extended to `u64`).
///
/// # Safety
/// `[ptr, ptr + width)` must point to writable bytes in a live guest RAM allocation.
pub unsafe fn atomic_rmw_le_ptr(
    ptr: *mut u8,
    width: usize,
    op: RamAtomicOp,
    operand: u64,
    order: Ordering,
) -> u64 {
    let addr = ptr as usize;
    let rmw_order = order;
    let fail_order = match rmw_order {
        Ordering::Release | Ordering::Relaxed => Ordering::Relaxed,
        Ordering::Acquire | Ordering::AcqRel => Ordering::Acquire,
        Ordering::SeqCst => Ordering::SeqCst,
        _ => Ordering::SeqCst,
    };

    macro_rules! native_rmw {
        ($atomic_ty:ty, $int_ty:ty) => {{
            let cell = unsafe { &*(ptr as *const $atomic_ty) };
            // Direct single-instruction fast paths on little-endian hosts.
            #[cfg(target_endian = "little")]
            match op {
                RamAtomicOp::Add => {
                    return u64::from(cell.fetch_add(operand as $int_ty, rmw_order));
                }
                RamAtomicOp::Sub => {
                    return u64::from(cell.fetch_sub(operand as $int_ty, rmw_order));
                }
                RamAtomicOp::And => {
                    return u64::from(cell.fetch_and(operand as $int_ty, rmw_order));
                }
                RamAtomicOp::Or => return u64::from(cell.fetch_or(operand as $int_ty, rmw_order)),
                RamAtomicOp::Xor => {
                    return u64::from(cell.fetch_xor(operand as $int_ty, rmw_order));
                }
                RamAtomicOp::Swap => return u64::from(cell.swap(operand as $int_ty, rmw_order)),
                _ => {}
            }
            let mut cur_ne = cell.load(Ordering::Relaxed);
            loop {
                let cur_le = <$int_ty>::from_le_bytes(cur_ne.to_ne_bytes());
                let next_le = op.apply(u64::from(cur_le), operand, width) as $int_ty;
                let next_ne = <$int_ty>::from_ne_bytes(next_le.to_le_bytes());
                match cell.compare_exchange_weak(cur_ne, next_ne, rmw_order, fail_order) {
                    Ok(_) => return u64::from(cur_le),
                    Err(actual) => cur_ne = actual,
                }
            }
        }};
    }

    match width {
        1 => native_rmw!(AtomicU8, u8),
        2 if addr & 1 == 0 => native_rmw!(AtomicU16, u16),
        4 if addr & 3 == 0 => native_rmw!(AtomicU32, u32),
        8 if addr & 7 == 0 => native_rmw!(AtomicU64, u64),
        _ => {
            if let Some(part) = Part::new(ptr, width) {
                let change = |old| Some(op.apply(old, operand, width));
                // SAFETY: The caller guarantees the range, and RAM is mapped in pages.
                return unsafe { part.update(change).0 };
            }
            let _guard = lock_split_stripes(addr, width);
            let mut buf = [0u8; 8];
            unsafe { read_bytes_relaxed_ptr(ptr, &mut buf[..width]) };
            let old = u64::from_le_bytes(buf);
            let new = op.apply(old, operand, width);
            let new_bytes = new.to_le_bytes();
            unsafe { write_bytes_relaxed_ptr(ptr, &new_bytes[..width]) };
            fence(Ordering::SeqCst);
            old
        }
    }
}

/// Ordered atomic little-endian compare-and-swap of `width` bytes (`1 | 2 | 4 | 8`).
/// Returns `(old_value, succeeded)`.
///
/// # Safety
/// `[ptr, ptr + width)` must point to writable bytes in a live guest RAM allocation.
pub unsafe fn atomic_cas_le_ptr(
    ptr: *mut u8,
    width: usize,
    expected: u64,
    replacement: u64,
    success: Ordering,
    failure: Ordering,
) -> (u64, bool) {
    let addr = ptr as usize;
    let fail_order = match failure {
        Ordering::Release => Ordering::Relaxed,
        Ordering::AcqRel => Ordering::Acquire,
        other => other,
    };

    macro_rules! native_cas {
        ($atomic_ty:ty, $int_ty:ty) => {{
            let cell = unsafe { &*(ptr as *const $atomic_ty) };
            let exp_ne = <$int_ty>::from_ne_bytes((expected as $int_ty).to_le_bytes());
            let rep_ne = <$int_ty>::from_ne_bytes((replacement as $int_ty).to_le_bytes());
            match cell.compare_exchange(exp_ne, rep_ne, success, fail_order) {
                Ok(prev_ne) => {
                    let prev_le = <$int_ty>::from_le_bytes(prev_ne.to_ne_bytes());
                    (u64::from(prev_le), true)
                }
                Err(actual_ne) => {
                    let actual_le = <$int_ty>::from_le_bytes(actual_ne.to_ne_bytes());
                    (u64::from(actual_le), false)
                }
            }
        }};
    }

    match width {
        1 => native_cas!(AtomicU8, u8),
        2 if addr & 1 == 0 => native_cas!(AtomicU16, u16),
        4 if addr & 3 == 0 => native_cas!(AtomicU32, u32),
        8 if addr & 7 == 0 => native_cas!(AtomicU64, u64),
        _ => {
            let mask = if width == 8 {
                u64::MAX
            } else {
                (1u64 << (width * 8)) - 1
            };
            if let Some(part) = Part::new(ptr, width) {
                let change = |old| (old == expected & mask).then_some(replacement);
                // SAFETY: The caller guarantees the range, and RAM is mapped in pages.
                return unsafe { part.update(change) };
            }
            let _guard = lock_split_stripes(addr, width);
            let mut buf = [0u8; 8];
            unsafe { read_bytes_relaxed_ptr(ptr, &mut buf[..width]) };
            let old = u64::from_le_bytes(buf);
            if (old & mask) == (expected & mask) {
                let bytes = replacement.to_le_bytes();
                unsafe { write_bytes_relaxed_ptr(ptr, &bytes[..width]) };
                fence(Ordering::SeqCst);
                (old & mask, true)
            } else {
                fence(Ordering::SeqCst);
                (old & mask, false)
            }
        }
    }
}

/// Ordered atomic 128-bit little-endian compare-and-swap (`CMPXCHG16B`, `CASP`, `AMOCAS.Q`).
/// `expected` and `replacement` are `(lo_u64, hi_u64)`.
/// Returns `((old_lo, old_hi), succeeded)`.
///
/// Uses native hardware `lock cmpxchg16b` (x86-64 CPUs that have it, also in a build
/// for older ones) or `ldaxp`/`stlxp` (AArch64) when 16-byte aligned, falling back to
/// [`lock_split_stripes`] when unaligned or on other hosts.
///
/// # Safety
/// `[ptr, ptr + 16)` must point to writable bytes in a live guest RAM allocation.
pub unsafe fn atomic_cas_128_le_ptr(
    ptr: *mut u8,
    expected: (u64, u64),
    replacement: (u64, u64),
) -> ((u64, u64), bool) {
    let addr = ptr as usize;

    #[cfg(target_arch = "x86_64")]
    if addr & 15 == 0 && crate::quadword::host_exchanges_blocks() {
        let mut lo = expected.0;
        let mut hi = expected.1;
        let success: u8;
        // RBX cannot be named as an operand, so the code exchanges its value for
        // that of RSI around the instruction. The compiler can still choose RBX
        // for an operand of the class `reg`. The pointer is read between the
        // exchanges and therefore needs a register with a name.
        // SAFETY: The CPU has the instruction. ptr is 16-byte aligned and points to 16
        // writable RAM bytes.
        unsafe {
            core::arch::asm!(
                "xchg rbx, rsi",
                "lock cmpxchg16b [rdi]",
                "xchg rbx, rsi",
                "sete {ok}",
                in("rdi") ptr,
                in("rsi") replacement.0,
                in("rcx") replacement.1,
                inout("rax") lo,
                inout("rdx") hi,
                ok = out(reg_byte) success,
                options(nostack),
            );
        }
        return ((lo, hi), success != 0);
    }

    #[cfg(target_arch = "aarch64")]
    if addr & 15 == 0 {
        let mut old_lo: u64;
        let mut old_hi: u64;
        let mut ok: u32;
        // The two registers of LDAXP are certain to be from one access only if the
        // STLXP succeeds, so a failed comparison stores the old values.
        // SAFETY: ptr is 16-byte aligned and points to 16 writable RAM bytes.
        unsafe {
            core::arch::asm!(
                "1:",
                "ldaxp {old_lo}, {old_hi}, [{ptr}]",
                "cmp {old_lo}, {exp_lo}",
                "ccmp {old_hi}, {exp_hi}, #0, eq",
                "csel {new_lo}, {rep_lo}, {old_lo}, eq",
                "csel {new_hi}, {rep_hi}, {old_hi}, eq",
                "cset {ok:w}, eq",
                "stlxp {status:w}, {new_lo}, {new_hi}, [{ptr}]",
                "cbnz {status:w}, 1b",
                ptr = in(reg) ptr,
                exp_lo = in(reg) expected.0,
                exp_hi = in(reg) expected.1,
                rep_lo = in(reg) replacement.0,
                rep_hi = in(reg) replacement.1,
                old_lo = out(reg) old_lo,
                old_hi = out(reg) old_hi,
                new_lo = out(reg) _,
                new_hi = out(reg) _,
                status = out(reg) _,
                ok = out(reg) ok,
                options(nostack),
            );
        }
        return ((old_lo, old_hi), ok != 0);
    }

    // Fallback: unaligned or host without native 128-bit CAS.
    let _guard = lock_split_stripes(addr, 16);
    let mut buf = [0u8; 16];
    unsafe { read_bytes_relaxed_ptr(ptr, &mut buf) };
    let old_lo = u64::from_le_bytes(buf[0..8].try_into().unwrap());
    let old_hi = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    if (old_lo, old_hi) == expected {
        let mut new_buf = [0u8; 16];
        new_buf[0..8].copy_from_slice(&replacement.0.to_le_bytes());
        new_buf[8..16].copy_from_slice(&replacement.1.to_le_bytes());
        unsafe { write_bytes_relaxed_ptr(ptr, &new_buf) };
        fence(Ordering::SeqCst);
        ((old_lo, old_hi), true)
    } else {
        fence(Ordering::SeqCst);
        ((old_lo, old_hi), false)
    }
}

/// Atomic conditional-add loop (used by x86-64 `CMPccXADD`).
///
/// Calls `predicate(old_le)` to determine whether to add `addend` or store `old`
/// back, retrying atomically via CAS on aligned 32/64-bit addresses or under
/// [`lock_split_stripes`] when unaligned. Returns `(old_le, matched)`.
///
/// # Safety
/// `[ptr, ptr + width)` must point to writable bytes in a live guest RAM allocation.
pub unsafe fn atomic_cond_add_le_ptr<F>(
    ptr: *mut u8,
    width: usize,
    addend: u64,
    order: Ordering,
    mut predicate: F,
) -> (u64, bool)
where
    F: FnMut(u64) -> bool,
{
    let addr = ptr as usize;
    let fail_order = match order {
        Ordering::Release | Ordering::Relaxed => Ordering::Relaxed,
        Ordering::Acquire | Ordering::AcqRel => Ordering::Acquire,
        Ordering::SeqCst => Ordering::SeqCst,
        _ => Ordering::SeqCst,
    };

    macro_rules! native_loop {
        ($atomic_ty:ty, $int_ty:ty) => {{
            let cell = unsafe { &*(ptr as *const $atomic_ty) };
            let mut cur_ne = cell.load(Ordering::Relaxed);
            loop {
                let cur_le = <$int_ty>::from_le_bytes(cur_ne.to_ne_bytes());
                let matched = predicate(u64::from(cur_le));
                let next_le = if matched {
                    cur_le.wrapping_add(addend as $int_ty)
                } else {
                    cur_le
                };
                let next_ne = <$int_ty>::from_ne_bytes(next_le.to_le_bytes());
                match cell.compare_exchange_weak(cur_ne, next_ne, order, fail_order) {
                    Ok(_) => return (u64::from(cur_le), matched),
                    Err(actual) => cur_ne = actual,
                }
            }
        }};
    }

    match width {
        4 if addr & 3 == 0 => native_loop!(AtomicU32, u32),
        8 if addr & 7 == 0 => native_loop!(AtomicU64, u64),
        _ => {
            if let Some(part) = Part::new(ptr, width) {
                let change = |old: u64| predicate(old).then(|| old.wrapping_add(addend));
                // SAFETY: The caller guarantees the range, and RAM is mapped in pages.
                return unsafe { part.update(change) };
            }
            let _guard = lock_split_stripes(addr, width);
            let mut buf = [0u8; 8];
            unsafe { read_bytes_relaxed_ptr(ptr, &mut buf[..width]) };
            let old = u64::from_le_bytes(buf);
            let matched = predicate(old);
            let next = if matched {
                let mask = if width == 8 {
                    u64::MAX
                } else {
                    (1u64 << (width * 8)) - 1
                };
                old.wrapping_add(addend) & mask
            } else {
                old
            };
            let bytes = next.to_le_bytes();
            unsafe { write_bytes_relaxed_ptr(ptr, &bytes[..width]) };
            fence(Ordering::SeqCst);
            (old, matched)
        }
    }
}

// ============================================================================
// GuestMemoryMmap Wrappers (Multi-Region Safe, Data-Race-Free)
// ============================================================================

/// Read `dst` from `memory` at `address` using data-race-free relaxed atomics.
pub fn read_bytes_relaxed(
    memory: &GuestMemoryMmap,
    address: u64,
    dst: &mut [u8],
) -> Result<(), GuestMemoryError> {
    let mut done = 0usize;
    while done < dst.len() {
        let current = address
            .checked_add(done as u64)
            .ok_or(GuestMemoryError::InvalidGuestAddress(GuestAddress(address)))?;
        let region = memory
            .find_region(GuestAddress(current))
            .ok_or(GuestMemoryError::InvalidGuestAddress(GuestAddress(current)))?;
        let offset = (current - region.start_addr().0) as usize;
        let count = (region.len() as usize - offset).min(dst.len() - done);
        // The Windows mapping callback commits the entire span before raw access.
        #[cfg(windows)]
        region.get_slice(vm_memory::MemoryRegionAddress(offset as u64), count)?;
        let ptr = unsafe { region.as_ptr().add(offset) } as *const u8;
        unsafe { read_bytes_relaxed_ptr(ptr, &mut dst[done..done + count]) };
        done += count;
    }
    Ok(())
}

/// Write `src` into `memory` at `address` using data-race-free relaxed atomics.
///
/// Note: callers that must also invalidate software exclusive monitors or SMC
/// code pages should use `reservations::write` / `write_guest_memory` or call
/// `CodePageDirectory::notify_write_memory` directly.
pub fn write_bytes_relaxed(
    memory: &GuestMemoryMmap,
    address: u64,
    src: &[u8],
) -> Result<(), GuestMemoryError> {
    let mut done = 0usize;
    while done < src.len() {
        let current = address
            .checked_add(done as u64)
            .ok_or(GuestMemoryError::InvalidGuestAddress(GuestAddress(address)))?;
        let region = memory
            .find_region(GuestAddress(current))
            .ok_or(GuestMemoryError::InvalidGuestAddress(GuestAddress(current)))?;
        let offset = (current - region.start_addr().0) as usize;
        let count = (region.len() as usize - offset).min(src.len() - done);
        // The Windows mapping callback commits the entire span before raw access.
        #[cfg(windows)]
        region.get_slice(vm_memory::MemoryRegionAddress(offset as u64), count)?;
        let ptr = unsafe { region.as_ptr().add(offset) };
        unsafe { write_bytes_relaxed_ptr(ptr, &src[done..done + count]) };
        done += count;
    }
    Ok(())
}

/// Resolve a contiguous writable host pointer for `[address, address + len)` if
/// the entire span lies inside a single `GuestMemoryMmap` region.
#[inline]
pub fn contiguous_host_ptr(memory: &GuestMemoryMmap, address: u64, len: usize) -> Option<*mut u8> {
    if len == 0 {
        return None;
    }
    let region = memory.find_region(GuestAddress(address))?;
    let offset = address - region.start_addr().0;
    if (len as u64) <= region.len() - offset {
        #[cfg(windows)]
        region
            .get_slice(vm_memory::MemoryRegionAddress(offset), len)
            .ok()?;
        Some(unsafe { region.as_ptr().add(offset as usize) })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn atomic_rmw_and_cas_aligned_and_unaligned_under_contention() {
        let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap());

        // Test both 8-byte aligned (offset 64) and cross-cache-line unaligned (offset 61).
        for offset in [64u64, 61u64] {
            write_bytes_relaxed(&mem, offset, &0u64.to_le_bytes()).unwrap();
            let barrier = Arc::new(std::sync::Barrier::new(4));
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let m = mem.clone();
                    let b = barrier.clone();
                    std::thread::spawn(move || {
                        let ptr = contiguous_host_ptr(&m, offset, 8).unwrap();
                        b.wait();
                        for _ in 0..500 {
                            unsafe {
                                atomic_rmw_le_ptr(ptr, 8, RamAtomicOp::Add, 1, Ordering::SeqCst);
                            }
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
            let mut out = [0u8; 8];
            read_bytes_relaxed(&mem, offset, &mut out).unwrap();
            assert_eq!(u64::from_le_bytes(out), 2000, "offset={offset}");
        }
    }

    #[test]
    fn atomic_cas_128_aligned_and_unaligned_under_contention() {
        let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap());

        for offset in [128u64, 121u64] {
            write_bytes_relaxed(&mem, offset, &[0u8; 16]).unwrap();
            let barrier = Arc::new(std::sync::Barrier::new(4));
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let m = mem.clone();
                    let b = barrier.clone();
                    std::thread::spawn(move || {
                        let ptr = contiguous_host_ptr(&m, offset, 16).unwrap();
                        b.wait();
                        for _ in 0..300 {
                            let mut cur_lo = 0u64;
                            let mut cur_hi = 0u64;
                            loop {
                                let ((actual_lo, actual_hi), ok) = unsafe {
                                    atomic_cas_128_le_ptr(
                                        ptr,
                                        (cur_lo, cur_hi),
                                        (cur_lo.wrapping_add(1), cur_hi.wrapping_add(2)),
                                    )
                                };
                                if ok {
                                    break;
                                }
                                cur_lo = actual_lo;
                                cur_hi = actual_hi;
                            }
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
            let mut out = [0u8; 16];
            read_bytes_relaxed(&mem, offset, &mut out).unwrap();
            let lo = u64::from_le_bytes(out[0..8].try_into().unwrap());
            let hi = u64::from_le_bytes(out[8..16].try_into().unwrap());
            assert_eq!(lo, 1200, "offset={offset}");
            assert_eq!(hi, 2400, "offset={offset}");
        }
    }

    #[test]
    fn blocks_of_each_length_and_alignment_change_only_their_range() {
        const DESTINATION: u64 = 512;
        let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap();
        let pointer = |offset| contiguous_host_ptr(&memory, offset, 1).unwrap();
        let source: [u8; 400] = std::array::from_fn(|index| (index % 251) as u8 + 1);
        for (from, to) in (0..8).flat_map(|from| (0..8).map(move |to| (from, to))) {
            for length in (0..24).chain([63, 64, 65, 127, 128, 200, 329]) {
                let place = format!("{length} bytes from {from} to {to}");
                let bytes = &source[..length];
                let mut expected = [0; 512];
                expected[to..][..length].copy_from_slice(bytes);
                let mut loaded = vec![0; length];
                write_bytes_relaxed(&memory, 0, &[0; 1024]).unwrap();
                // SAFETY: Both ranges are in the memory, and they end before
                // the other one.
                unsafe {
                    write_bytes_relaxed_ptr(pointer(from as u64), bytes);
                    read_bytes_relaxed_ptr(pointer(from as u64), &mut loaded);
                    copy_bytes_relaxed_ptr(
                        pointer(from as u64),
                        pointer(DESTINATION + to as u64),
                        length,
                    );
                }
                assert_eq!(loaded, bytes, "{place}");
                let mut copy = [0; 512];
                read_bytes_relaxed(&memory, DESTINATION, &mut copy).unwrap();
                assert_eq!(copy, expected, "{place}");
            }
        }
    }
}
