//! Misaligned accesses to guest RAM within 16 aligned bytes.
//!
//! An AArch64 CPU with `FEAT_LSE2` performs each load, store and atomic operation of up to
//! 8 bytes that stays in such a block as one access (Arm ARM B2.2.1), and x86-64 processors
//! do that in a whole cache line (Intel SDM volume 3A, section 10.1.1). The atomic types of
//! Rust need natural alignment. A lock around several accesses keeps out only those that
//! take it as well, not aligned atomic operations and native code of other CPUs.
//!
//! A change of a [`Part`] is therefore a compare-and-swap of its whole block. A pair of
//! 64-bit registers is a whole block, which [`load_quadword`] and [`store_quadword`] transfer.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::atomic_ram::atomic_cas_128_le_ptr;

const BLOCK: usize = 16;

/// Whether [`atomic_cas_128_le_ptr`] is one access to an aligned block.
///
/// On x86-64 the CPU decides, whatever features the build allows: native code of a guest
/// uses `CMPXCHG16B` if the CPU has it, and no lock keeps that out.
#[inline]
pub(crate) fn host_exchanges_blocks() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("cmpxchg16b");
    #[cfg(not(target_arch = "x86_64"))]
    cfg!(all(target_arch = "aarch64", target_endian = "little"))
}

/// Low and high half of a block.
type Halves = (u64, u64);

/// A location of 2, 4 or 8 bytes in one block. It need not be aligned itself.
#[derive(Clone, Copy)]
pub(crate) struct Part {
    address: *mut u8,
    width: usize,
}

impl Part {
    /// Returns `None` if the location is in two blocks, or if the host cannot exchange a
    /// block.
    pub(crate) fn new(address: *mut u8, width: usize) -> Option<Self> {
        let fits = address as usize % BLOCK + width <= BLOCK;
        let is_part = matches!(width, 2 | 4 | 8) && fits && host_exchanges_blocks();
        is_part.then_some(Self { address, width })
    }

    fn offset(self) -> usize {
        self.address as usize % BLOCK
    }

    fn block(self) -> *mut u8 {
        self.address.wrapping_sub(self.offset())
    }

    fn mask(self) -> u64 {
        u64::MAX >> (64 - 8 * self.width)
    }

    fn value(self, (low, high): Halves) -> u64 {
        let block = u128::from(low) | u128::from(high) << 64;
        (block >> (8 * self.offset())) as u64 & self.mask()
    }

    fn with_value(self, (low, high): Halves, value: u64) -> Halves {
        let place = |value: u64| u128::from(value) << (8 * self.offset());
        let block = u128::from(low) | u128::from(high) << 64;
        let block = block & !place(self.mask()) | place(value & self.mask());
        (block as u64, (block >> 64) as u64)
    }

    /// Replace the value by the result of `change`, if it returns one, as one access with
    /// acquire and release semantics. `change` can run several times. Returns the old value
    /// and whether there was a new one.
    ///
    /// # Safety
    /// The block of the location is in live guest RAM that the host can write.
    pub(crate) unsafe fn update(self, mut change: impl FnMut(u64) -> Option<u64>) -> (u64, bool) {
        let half = |offset| {
            // SAFETY: The caller guarantees the block, and its halves are aligned.
            let half = unsafe { &*self.block().add(offset).cast::<AtomicU64>() };
            half.load(Ordering::Relaxed)
        };
        let mut old = (half(0), half(8));
        loop {
            let value = self.value(old);
            let new = change(value);
            // Without a new value, the exchange shows that the halves belong together.
            let block = new.map_or(old, |new| self.with_value(old, new));
            // SAFETY: The caller guarantees the block, which is aligned.
            let (seen, stored) = unsafe { atomic_cas_128_le_ptr(self.block(), old, block) };
            if stored {
                return (value, new.is_some());
            }
            old = seen;
        }
    }

    /// Load the value as one access.
    ///
    /// # Safety
    /// As for [`Self::update`]. Hosts with `FEAT_LSE2` or AVX do not write.
    pub(crate) unsafe fn load(self) -> u64 {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("lse2") {
            // SAFETY: The caller guarantees the location.
            return unsafe { load_misaligned(self.address, self.width) };
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx") {
            // SAFETY: The caller guarantees the block, which is aligned, and the host has
            // AVX.
            return self.value(unsafe { load_with_avx(self.block()) });
        }
        // SAFETY: The caller guarantees the block.
        unsafe { self.update(|_| None).0 }
    }

    /// Store the low bytes of `value` as one access.
    ///
    /// # Safety
    /// As for [`Self::update`].
    pub(crate) unsafe fn store(self, value: u64) {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("lse2") {
            // SAFETY: The caller guarantees the location.
            return unsafe { store_misaligned(self.address, self.width, value) };
        }
        // SAFETY: The caller guarantees the block.
        unsafe { self.update(|_| Some(value)) };
    }
}

/// Load the low and high half of an aligned block. That is one access on hosts with
/// `FEAT_LSE2` or AVX, and one for each half on others.
///
/// # Safety
/// `address` is a multiple of 16, and the block is in live guest RAM.
#[inline]
pub unsafe fn load_quadword(address: *const u8) -> Halves {
    debug_assert!(address as usize % BLOCK == 0);
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        let low: u64;
        let high: u64;
        // SAFETY: The caller guarantees the block. The instruction changes nothing but its
        // results.
        unsafe {
            std::arch::asm!(
                "ldp {low}, {high}, [{address}]",
                low = out(reg) low,
                high = out(reg) high,
                address = in(reg) address,
                options(nostack, readonly, preserves_flags),
            );
        }
        (low, high)
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx") {
            // SAFETY: The caller guarantees the block, and the host has AVX.
            return unsafe { load_with_avx(address) };
        }
        [0, 8]
            .map(|offset| {
                // SAFETY: The caller guarantees the block, and its halves are aligned.
                let half = unsafe { &*address.add(offset).cast::<AtomicU64>() };
                u64::from_le(half.load(Ordering::Relaxed))
            })
            .into()
    }
}

/// Store both halves of an aligned block, as [`load_quadword`] loads them.
///
/// # Safety
/// As for [`load_quadword`], in RAM that the host can write.
#[inline]
pub unsafe fn store_quadword(address: *mut u8, (low, high): Halves) {
    debug_assert!(address as usize % BLOCK == 0);
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    // SAFETY: The caller guarantees the block. The instruction changes nothing else.
    unsafe {
        std::arch::asm!(
            "stp {low}, {high}, [{address}]",
            low = in(reg) low,
            high = in(reg) high,
            address = in(reg) address,
            options(nostack, preserves_flags),
        );
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx") {
            use std::arch::x86_64::_mm_set_epi64x;

            // SAFETY: Every x86-64 processor has SSE2. The caller guarantees the block, which
            // is aligned. The instruction changes nothing else.
            unsafe {
                std::arch::asm!(
                    "vmovdqa [{address}], {block}",
                    block = in(xmm_reg) _mm_set_epi64x(high as i64, low as i64),
                    address = in(reg) address,
                    options(nostack, preserves_flags),
                );
            }
            return;
        }
        for (offset, value) in [(0, low), (8, high)] {
            // SAFETY: The caller guarantees the block, and its halves are aligned.
            let half = unsafe { &*address.add(offset).cast::<AtomicU64>() };
            half.store(value.to_le(), Ordering::Relaxed);
        }
    }
}

/// Load an aligned block with `VMOVDQA`, which is one access on processors with AVX (Intel
/// SDM volume 3A, section 10.1.1).
///
/// # Safety
/// `address` is a multiple of 16, the block is in live guest RAM, and the host has AVX.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn load_with_avx(address: *const u8) -> Halves {
    use std::arch::x86_64::{__m128i, _mm_cvtsi128_si64, _mm_unpackhi_epi64};

    let block: __m128i;
    // SAFETY: The caller guarantees the block and AVX. The instruction changes nothing but
    // its result.
    unsafe {
        std::arch::asm!(
            "vmovdqa {block}, [{address}]",
            block = out(xmm_reg) block,
            address = in(reg) address,
            options(nostack, readonly, preserves_flags),
        );
    }
    // SAFETY: Every x86-64 processor has SSE2.
    unsafe {
        let high = _mm_unpackhi_epi64(block, block);
        (
            _mm_cvtsi128_si64(block) as u64,
            _mm_cvtsi128_si64(high) as u64,
        )
    }
}

/// Load 2, 4 or 8 bytes with one instruction of the host, as native code does for an
/// ordinary load. The host decides from the address whether that is one access.
///
/// # Safety
/// `width` bytes at `address` are in live guest RAM.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
#[inline]
pub(crate) unsafe fn load_misaligned(address: *const u8, width: usize) -> u64 {
    macro_rules! load {
        ($instruction:literal) => {{
            let value: u64;
            // SAFETY: The caller guarantees the location. The instruction changes nothing
            // but its result.
            unsafe {
                std::arch::asm!(
                    $instruction,
                    value = out(reg) value,
                    address = in(reg) address,
                    options(nostack, readonly, preserves_flags),
                );
            }
            value
        }};
    }
    #[cfg(target_arch = "aarch64")]
    return match width {
        2 => load!("ldrh {value:w}, [{address}]"),
        4 => load!("ldr {value:w}, [{address}]"),
        _ => load!("ldr {value}, [{address}]"),
    };
    #[cfg(target_arch = "x86_64")]
    return match width {
        2 => load!("movzx {value:e}, word ptr [{address}]"),
        4 => load!("mov {value:e}, dword ptr [{address}]"),
        _ => load!("mov {value}, qword ptr [{address}]"),
    };
}

/// Store the low 2, 4 or 8 bytes of `value` with one instruction of the host.
///
/// # Safety
/// `width` bytes at `address` are in live guest RAM that the host can write.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
#[inline]
pub(crate) unsafe fn store_misaligned(address: *mut u8, width: usize, value: u64) {
    macro_rules! store {
        ($instruction:literal) => {{
            // SAFETY: The caller guarantees the location. The instruction changes nothing
            // else.
            unsafe {
                std::arch::asm!(
                    $instruction,
                    value = in(reg) value,
                    address = in(reg) address,
                    options(nostack, preserves_flags),
                );
            }
        }};
    }
    #[cfg(target_arch = "aarch64")]
    match width {
        2 => store!("strh {value:w}, [{address}]"),
        4 => store!("str {value:w}, [{address}]"),
        _ => store!("str {value}, [{address}]"),
    }
    #[cfg(target_arch = "x86_64")]
    match width {
        2 => store!("mov word ptr [{address}], {value:x}"),
        4 => store!("mov dword ptr [{address}], {value:e}"),
        _ => store!("mov qword ptr [{address}], {value}"),
    }
}

/// Load 2, 4 or 8 bytes of a host without suitable instructions.
///
/// # Safety
/// `width` bytes at `address` are in live guest RAM.
#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
)))]
pub(crate) unsafe fn load_misaligned(address: *const u8, width: usize) -> u64 {
    // SAFETY: The caller guarantees the location.
    let byte = |index| unsafe { crate::atomic_ram::read_u8_relaxed_ptr(address.add(index)) };
    (0..width).fold(0, |value, index| {
        value | u64::from(byte(index)) << (8 * index)
    })
}

/// Store the low 2, 4 or 8 bytes of `value` on a host without suitable instructions.
///
/// # Safety
/// `width` bytes at `address` are in live guest RAM that the host can write.
#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
)))]
pub(crate) unsafe fn store_misaligned(address: *mut u8, width: usize, value: u64) {
    for (index, byte) in value.to_le_bytes()[..width].iter().enumerate() {
        // SAFETY: The caller guarantees the location.
        unsafe { crate::atomic_ram::write_u8_relaxed_ptr(address.add(index), *byte) };
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use vm_memory::{GuestAddress, GuestMemoryMmap};

    use super::*;
    use crate::atomic_ram::{
        RamAtomicOp, atomic_cas_le_ptr, atomic_cond_add_le_ptr, atomic_load_le_ptr,
        atomic_rmw_le_ptr, atomic_store_le_ptr, contiguous_host_ptr, read_bytes_relaxed_ptr,
        read_u16_le_relaxed_ptr, read_u32_le_relaxed_ptr, read_u64_le_relaxed_ptr,
        write_bytes_relaxed_ptr, write_u16_le_relaxed_ptr, write_u32_le_relaxed_ptr,
        write_u64_le_relaxed_ptr,
    };

    /// Below 65,536, so that the sum of a counter with 2 bytes has no carry.
    const ROUNDS: u64 = 60_000;

    /// RAM, and the address of an aligned block in it.
    fn ram() -> (GuestMemoryMmap, usize) {
        let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap();
        let block = contiguous_host_ptr(&memory, 64, BLOCK).unwrap() as usize;
        (memory, block)
    }

    fn cell(address: usize) -> &'static AtomicU64 {
        assert_eq!(address % 8, 0);
        // SAFETY: The tests keep their memory until all threads have ended.
        unsafe { &*(address as *const AtomicU64) }
    }

    /// Ends the other thread, also after a failure.
    struct Done<'a>(&'a AtomicBool);

    impl Drop for Done<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    /// Call `disturb` in another thread until `run` has returned. Returns the number of
    /// calls.
    fn while_another_thread(disturb: impl Fn(u64) + Sync, run: impl FnOnce()) -> u64 {
        let is_done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let other = scope.spawn(|| {
                let mut calls = 0;
                while !is_done.load(Ordering::Relaxed) {
                    disturb(calls);
                    calls += 1;
                }
                calls
            });
            let done = Done(&is_done);
            run();
            drop(done);
            other.join().unwrap()
        })
    }

    /// An atomic operation that adds 1 to a little-endian value.
    type Increment = fn(*mut u8, usize);

    const INCREMENTS: [(&str, Increment); 3] = [
        ("read-modify-write", |address, width| {
            // SAFETY: The tests use addresses in their memory.
            unsafe { atomic_rmw_le_ptr(address, width, RamAtomicOp::Add, 1, Ordering::SeqCst) };
        }),
        ("compare-and-swap", |address, width| {
            let order = Ordering::SeqCst;
            let mut old = 0;
            loop {
                // SAFETY: As above.
                let (seen, stored) =
                    unsafe { atomic_cas_le_ptr(address, width, old, old + 1, order, order) };
                if stored {
                    return;
                }
                old = seen;
            }
        }),
        ("conditional add", |address, width| {
            // SAFETY: As above.
            unsafe { atomic_cond_add_le_ptr(address, width, 1, Ordering::SeqCst, |_| true) };
        }),
    ];

    /// The misaligned operation counts in its first two bytes, and an aligned one of another
    /// thread in the bytes behind them, which are part of the misaligned value as well.
    #[test]
    fn misaligned_and_aligned_changes_do_not_undo_each_other() {
        // Offset and width of the first value, offset of the second one, and what its
        // thread adds to it.
        const PLACES: [(usize, usize, usize, u64); 4] = [
            (1, 4, 0, 1 << 24),
            (3, 4, 0, 1 << 40),
            (6, 4, 8, 1),
            (1, 8, 8, 1),
        ];
        for (name, increment) in INCREMENTS {
            for (offset, width, half, step) in PLACES {
                let (_memory, block) = ram();
                let others = while_another_thread(
                    |_| _ = cell(block + half).fetch_add(step, Ordering::Relaxed),
                    || (0..ROUNDS).for_each(|_| increment((block + offset) as *mut u8, width)),
                );
                let [low, high] = [0, 8].map(|half| cell(block + half).load(Ordering::Relaxed));
                let sum = u128::from(others.wrapping_mul(step)) << (8 * half);
                assert_eq!(
                    u128::from(low) | u128::from(high) << 64,
                    u128::from(ROUNDS) << (8 * offset) | sum,
                    "{name} of {width} bytes at {offset}"
                );
            }
        }
    }

    /// All ones or zero, for the numbers 0, 1, 2 and so on.
    fn alternate(number: u64) -> u64 {
        (number % 2).wrapping_neg()
    }

    /// Whether an ordinary misaligned access of the host is one access in a block.
    fn has_misaligned_accesses() -> bool {
        #[cfg(target_arch = "aarch64")]
        return std::arch::is_aarch64_feature_detected!("lse2");
        #[cfg(not(target_arch = "aarch64"))]
        cfg!(target_arch = "x86_64")
    }

    #[test]
    fn a_misaligned_load_sees_one_aligned_store() {
        for (offset, width) in [(1, 2), (1, 4), (3, 4), (2, 4)] {
            let (_memory, block) = ram();
            let address = (block + offset) as *const u8;
            let load = |number| {
                // SAFETY: The address is in the memory.
                let value = unsafe {
                    match (number % 3, Part::new(address.cast_mut(), width), width) {
                        // The way of hosts that have no other one.
                        (0, Some(part), _) => part.update(|_| None).0,
                        (1, _, 2) if has_misaligned_accesses() => {
                            read_u16_le_relaxed_ptr(address).into()
                        }
                        (1, _, 4) if has_misaligned_accesses() => {
                            read_u32_le_relaxed_ptr(address).into()
                        }
                        _ => atomic_load_le_ptr(address, width, Ordering::Acquire),
                    }
                };
                let ones = u64::MAX >> (64 - 8 * width);
                assert!([0, ones].contains(&value), "{value:#x} at {offset}");
            };
            let store = |number| cell(block).store(alternate(number), Ordering::Relaxed);
            while_another_thread(store, || (0..ROUNDS).for_each(load));
        }
    }

    #[test]
    fn an_aligned_load_sees_one_misaligned_store() {
        for (offset, width) in [(1, 2), (1, 4), (3, 4), (2, 4)] {
            let (_memory, block) = ram();
            let ones = (u64::MAX >> (64 - 8 * width)) << (8 * offset);
            let load = |_| {
                let value = cell(block).load(Ordering::Relaxed);
                assert!([0, ones].contains(&value), "{value:#x} at {offset}");
            };
            let store = |number| {
                let address = (block + offset) as *mut u8;
                let value = alternate(number);
                // SAFETY: The address is in the memory.
                unsafe {
                    match (number / 2 % 3, Part::new(address, width), width) {
                        // The way of hosts that have no other one.
                        (0, Some(part), _) => _ = part.update(|_| Some(value)),
                        (1, _, 2) if has_misaligned_accesses() => {
                            write_u16_le_relaxed_ptr(address, value as u16);
                        }
                        (1, _, 4) if has_misaligned_accesses() => {
                            write_u32_le_relaxed_ptr(address, value as u32);
                        }
                        _ => atomic_store_le_ptr(address, width, value, Ordering::Release),
                    }
                }
            };
            while_another_thread(store, || (0..ROUNDS).for_each(load));
        }
    }

    /// Whether [`load_quadword`] and [`store_quadword`] are one access.
    fn has_quadwords() -> bool {
        #[cfg(target_arch = "aarch64")]
        return std::arch::is_aarch64_feature_detected!("lse2");
        #[cfg(target_arch = "x86_64")]
        return std::arch::is_x86_feature_detected!("avx");
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        false
    }

    #[test]
    fn a_load_of_a_quadword_sees_one_store_of_it() {
        if !has_quadwords() {
            return;
        }
        let (_memory, block) = ram();
        let store = |number| {
            let half = alternate(number);
            // SAFETY: The block is in the memory.
            unsafe {
                if number / 2 % 2 == 0 {
                    store_quadword(block as *mut u8, (half, half));
                } else {
                    write_bytes_relaxed_ptr(block as *mut u8, &[half as u8; BLOCK]);
                }
            }
        };
        let load = |number| {
            let mut bytes = [0; BLOCK];
            // SAFETY: As above.
            let (low, high) = unsafe {
                if number % 2 == 0 {
                    load_quadword(block as *const u8)
                } else {
                    read_bytes_relaxed_ptr(block as *const u8, &mut bytes);
                    let value = u128::from_le_bytes(bytes);
                    (value as u64, (value >> 64) as u64)
                }
            };
            assert_eq!(low, high);
        };
        while_another_thread(store, || (0..10 * ROUNDS).for_each(load));
    }

    #[test]
    fn the_first_half_of_a_quadword_is_at_the_lower_address() {
        let (_memory, block) = ram();
        let bytes: [u8; BLOCK] = std::array::from_fn(|index| 0x81 + 3 * index as u8);
        let value = u128::from_le_bytes(bytes);
        let halves = (value as u64, (value >> 64) as u64);
        let mut copy = [0; BLOCK];
        // SAFETY: The block is in the memory, which this thread uses alone.
        unsafe {
            write_bytes_relaxed_ptr(block as *mut u8, &bytes);
            assert_eq!(load_quadword(block as *const u8), halves);
            store_quadword(block as *mut u8, (!halves.0, !halves.1));
            read_bytes_relaxed_ptr(block as *const u8, &mut copy);
        }
        assert_eq!(copy, bytes.map(|byte| !byte));
    }

    #[test]
    fn each_misaligned_access_has_the_bytes_of_its_location() {
        let (_memory, block) = ram();
        let bytes: [u8; 32] = std::array::from_fn(|index| 0x81 + 3 * index as u8);
        for (offset, width) in (0..BLOCK).flat_map(|offset| [2, 4, 8].map(|width| (offset, width)))
        {
            let place = format!("{width} bytes at {offset}");
            let address = (block + offset) as *mut u8;
            let mut value = [0; 8];
            value[..width].copy_from_slice(&bytes[offset..][..width]);
            let value = u64::from_le_bytes(value);
            // SAFETY: All bytes are in the memory, which this thread uses alone.
            let (loads, stored) = unsafe {
                write_bytes_relaxed_ptr(block as *mut u8, &bytes);
                let loads = [
                    atomic_load_le_ptr(address, width, Ordering::SeqCst),
                    atomic_rmw_le_ptr(address, width, RamAtomicOp::Not, 0, Ordering::SeqCst),
                    match width {
                        2 => u64::from(!read_u16_le_relaxed_ptr(address)),
                        4 => u64::from(!read_u32_le_relaxed_ptr(address)),
                        _ => !read_u64_le_relaxed_ptr(address),
                    },
                ];
                match width {
                    2 => write_u16_le_relaxed_ptr(address, 0x1234),
                    4 => write_u32_le_relaxed_ptr(address, 0x1234_5678),
                    _ => write_u64_le_relaxed_ptr(address, 0x1234_5678_9abc_def0),
                }
                let mut stored = [0; 32];
                read_bytes_relaxed_ptr(block as *const u8, &mut stored);
                (loads, stored)
            };
            assert_eq!(loads, [value; 3], "{place}");
            let mut expected = bytes;
            let new: u64 = match width {
                2 => 0x1234,
                4 => 0x1234_5678,
                _ => 0x1234_5678_9abc_def0,
            };
            expected[offset..][..width].copy_from_slice(&new.to_le_bytes()[..width]);
            assert_eq!(stored, expected, "{place}");
        }
    }
}
