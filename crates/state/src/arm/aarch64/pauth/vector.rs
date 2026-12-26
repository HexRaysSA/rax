//! QARMA with the 16 cells of a block in the bytes of a host vector register.
//!
//! A table lookup of the host then substitutes or permutes all cells at once.
//! The results are those of `PauthAlgorithm::compute_by_cells`.

use super::{
    INV_SHUFFLE, INV_SUB, PauthAlgorithm, PauthKey, RC, REFLECTION, SHUFFLE, SUB, SUB1, TWEAK,
    UPDATED_TWEAK_CELLS,
};

/// The bytes of a vector. Table indices are less than 16.
type Bytes = [u8; 16];

/// Rounds before the central one, at most.
const MOST_ROUNDS: usize = 5;

/// A cell for each value of a cell.
const fn cell_table(rotation: u32) -> Bytes {
    let mut table = [0; 16];
    let mut value = 0;
    while value < 16 {
        table[value] = ((value << rotation | value >> (4 - rotation)) & 15) as u8;
        value += 1;
    }
    table
}

/// The cells of `value`.
const fn cells(value: u64) -> Bytes {
    let mut bytes = [0; 16];
    let mut index = 0;
    while index < 16 {
        bytes[index] = (value >> (4 * index) & 15) as u8;
        index += 1;
    }
    bytes
}

/// The multiplication XORs three rotated copies of each cell. They come from the
/// next three rows, where a row has four cells. These are the places of the copy
/// `rows` further on if the cells are in the order `before` when they are
/// multiplied, and in the order `after` behind it.
const fn copied_from(rows: usize, before: &Bytes, after: &Bytes) -> Bytes {
    let mut places = [0; 16];
    let mut index = 0;
    while index < 16 {
        places[index] = before[(after[index] as usize + 4 * rows) & 15];
        index += 1;
    }
    places
}

/// What the update of the tweak changes in a cell of each value.
const fn update_changes() -> Bytes {
    let mut table = [0; 16];
    let mut value = 0;
    while value < 16 {
        let updated = value >> 1 | ((value ^ value >> 1) & 1) << 3;
        table[value] = (value ^ updated) as u8;
        value += 1;
    }
    table
}

/// All bits of the cells that the update of the tweak changes.
const fn updated_cells() -> Bytes {
    let mut mask = [0; 16];
    let mut index = 0;
    while index < UPDATED_TWEAK_CELLS.len() {
        mask[UPDATED_TWEAK_CELLS[index]] = 15;
        index += 1;
    }
    mask
}

const IN_ORDER: Bytes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

static ROTATE_1: Bytes = cell_table(1);
static ROTATE_2: Bytes = cell_table(2);
/// A permutation followed by the multiplication.
static MIX: [Bytes; 3] = [
    copied_from(1, &SHUFFLE, &IN_ORDER),
    copied_from(2, &SHUFFLE, &IN_ORDER),
    copied_from(3, &SHUFFLE, &IN_ORDER),
];
/// The multiplication followed by the inverse permutation.
static UNMIX: [Bytes; 3] = [
    copied_from(1, &IN_ORDER, &INV_SHUFFLE),
    copied_from(2, &IN_ORDER, &INV_SHUFFLE),
    copied_from(3, &IN_ORDER, &INV_SHUFFLE),
];
static UPDATE_CHANGES: Bytes = update_changes();
static UPDATED_CELLS: Bytes = updated_cells();
static ROUND_CONSTANTS: [Bytes; MOST_ROUNDS] = [
    cells(RC[0]),
    cells(RC[1]),
    cells(RC[2]),
    cells(RC[3]),
    cells(RC[4]),
];
static REFLECTED_CONSTANTS: [Bytes; MOST_ROUNDS] = [
    cells(RC[0] ^ REFLECTION),
    cells(RC[1] ^ REFLECTION),
    cells(RC[2] ^ REFLECTION),
    cells(RC[3] ^ REFLECTION),
    cells(RC[4] ^ REFLECTION),
];

/// A host vector register with one cell in each byte.
///
/// # Safety
///
/// Every function needs the extension of the host that [`compute`] is called
/// with.
trait Cells: Copy {
    unsafe fn load(bytes: &Bytes) -> Self;
    unsafe fn from_block(block: u64) -> Self;
    unsafe fn into_block(self) -> u64;
    /// The bytes of `self` at `places`.
    unsafe fn select(self, places: Self) -> Self;
    unsafe fn xor(self, other: Self) -> Self;
    unsafe fn and(self, other: Self) -> Self;
}

/// XOR the copies of the cells that `places` names.
///
/// # Safety
///
/// See [`Cells`].
#[inline(always)]
unsafe fn multiply<V: Cells>(value: V, places: &[Bytes; 3]) -> V {
    // SAFETY: The caller guarantees the extension.
    unsafe {
        let once = V::load(&ROTATE_1).select(value);
        let twice = V::load(&ROTATE_2).select(value);
        let first = once.select(V::load(&places[0]));
        let second = twice.select(V::load(&places[1]));
        let third = once.select(V::load(&places[2]));
        first.xor(second).xor(third)
    }
}

/// `PauthAlgorithm::compute`.
///
/// # Safety
///
/// See [`Cells`].
#[inline(always)]
unsafe fn compute<V: Cells>(
    algorithm: PauthAlgorithm,
    data: u64,
    modifier: u64,
    key: PauthKey,
) -> u64 {
    let (rounds, forward, backward) = match algorithm {
        PauthAlgorithm::Qarma3 => (3, &SUB1, &SUB1),
        PauthAlgorithm::Qarma5 => (5, &SUB, &INV_SUB),
    };
    // SAFETY: The caller guarantees the extension.
    unsafe {
        let forward = V::load(forward);
        let backward = V::load(backward);
        let low = V::from_block(key.lo);
        let high = V::from_block(key.hi);
        let modified = V::from_block(key.hi.rotate_right(1) ^ key.hi >> 63);
        let mut tweak = V::from_block(modifier);
        let mut tweaks = [tweak; MOST_ROUNDS];
        let mut value = V::from_block(data ^ key.hi);
        for index in 0..rounds {
            tweaks[index] = tweak;
            let constant = V::load(&ROUND_CONSTANTS[index]);
            value = value.xor(low.xor(tweak)).xor(constant);
            if index != 0 {
                value = multiply(value, &MIX);
            }
            value = forward.select(value);
            let moved = tweak.select(V::load(&TWEAK));
            let changes = V::load(&UPDATE_CHANGES).select(moved);
            tweak = moved.xor(changes.and(V::load(&UPDATED_CELLS)));
        }
        value = forward.select(multiply(value.xor(modified.xor(tweak)), &MIX));
        value = multiply(value, &MIX).xor(low);
        value = backward.select(value.select(V::load(&INV_SHUFFLE)));
        value = multiply(value, &UNMIX).xor(high.xor(tweak));
        for index in (0..rounds).rev() {
            value = backward.select(value);
            if index != 0 {
                value = multiply(value, &UNMIX);
            }
            let constant = V::load(&REFLECTED_CONSTANTS[index]);
            value = value.xor(low.xor(tweaks[index])).xor(constant);
        }
        value.xor(modified).into_block()
    }
}

#[cfg(target_arch = "x86_64")]
mod host {
    use std::arch::x86_64::*;

    use super::{Bytes, Cells, PauthAlgorithm, PauthKey};

    impl Cells for __m128i {
        #[inline(always)]
        unsafe fn load(bytes: &Bytes) -> Self {
            // SAFETY: `bytes` has 16 readable bytes, and the load needs no
            // alignment.
            unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
        }

        #[inline(always)]
        unsafe fn from_block(block: u64) -> Self {
            // SAFETY: SSE2 is part of the architecture.
            unsafe {
                let even = _mm_cvtsi64_si128(block as i64);
                let odd = _mm_srli_epi16::<4>(even);
                _mm_and_si128(_mm_unpacklo_epi8(even, odd), _mm_set1_epi8(15))
            }
        }

        #[inline(always)]
        unsafe fn into_block(self) -> u64 {
            // SAFETY: The caller guarantees SSSE3.
            unsafe {
                let pairs = _mm_maddubs_epi16(self, _mm_set1_epi16(0x1001));
                _mm_cvtsi128_si64(_mm_packus_epi16(pairs, pairs)) as u64
            }
        }

        #[inline(always)]
        unsafe fn select(self, places: Self) -> Self {
            // SAFETY: The caller guarantees SSSE3.
            unsafe { _mm_shuffle_epi8(self, places) }
        }

        #[inline(always)]
        unsafe fn xor(self, other: Self) -> Self {
            // SAFETY: SSE2 is part of the architecture.
            unsafe { _mm_xor_si128(self, other) }
        }

        #[inline(always)]
        unsafe fn and(self, other: Self) -> Self {
            // SAFETY: SSE2 is part of the architecture.
            unsafe { _mm_and_si128(self, other) }
        }
    }

    #[target_feature(enable = "ssse3")]
    fn compute(algorithm: PauthAlgorithm, data: u64, modifier: u64, key: PauthKey) -> u64 {
        // SAFETY: This function has the extension.
        unsafe { super::compute::<__m128i>(algorithm, data, modifier, key) }
    }

    pub(super) fn try_compute(
        algorithm: PauthAlgorithm,
        data: u64,
        modifier: u64,
        key: PauthKey,
    ) -> Option<u64> {
        std::arch::is_x86_feature_detected!("ssse3").then(|| {
            // SAFETY: The host has SSSE3.
            unsafe { compute(algorithm, data, modifier, key) }
        })
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod host {
    use std::arch::aarch64::*;

    use super::{Bytes, Cells, PauthAlgorithm, PauthKey};

    impl Cells for uint8x16_t {
        #[inline(always)]
        unsafe fn load(bytes: &Bytes) -> Self {
            // SAFETY: `bytes` has 16 readable bytes, and the caller guarantees
            // AdvSIMD.
            unsafe { vld1q_u8(bytes.as_ptr()) }
        }

        #[inline(always)]
        unsafe fn from_block(block: u64) -> Self {
            // SAFETY: The caller guarantees AdvSIMD.
            unsafe {
                let even = vcreate_u8(block);
                let odd = vshr_n_u8::<4>(even);
                let cells = vcombine_u8(vzip1_u8(even, odd), vzip2_u8(even, odd));
                vandq_u8(cells, vdupq_n_u8(15))
            }
        }

        #[inline(always)]
        unsafe fn into_block(self) -> u64 {
            // SAFETY: The caller guarantees AdvSIMD.
            unsafe {
                let even = vuzp1q_u8(self, self);
                let odd = vshlq_n_u8::<4>(vuzp2q_u8(self, self));
                vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vorrq_u8(even, odd)))
            }
        }

        #[inline(always)]
        unsafe fn select(self, places: Self) -> Self {
            // SAFETY: The caller guarantees AdvSIMD.
            unsafe { vqtbl1q_u8(self, places) }
        }

        #[inline(always)]
        unsafe fn xor(self, other: Self) -> Self {
            // SAFETY: The caller guarantees AdvSIMD.
            unsafe { veorq_u8(self, other) }
        }

        #[inline(always)]
        unsafe fn and(self, other: Self) -> Self {
            // SAFETY: The caller guarantees AdvSIMD.
            unsafe { vandq_u8(self, other) }
        }
    }

    #[target_feature(enable = "neon")]
    fn compute(algorithm: PauthAlgorithm, data: u64, modifier: u64, key: PauthKey) -> u64 {
        // SAFETY: This function has the extension.
        unsafe { super::compute::<uint8x16_t>(algorithm, data, modifier, key) }
    }

    pub(super) fn try_compute(
        algorithm: PauthAlgorithm,
        data: u64,
        modifier: u64,
        key: PauthKey,
    ) -> Option<u64> {
        std::arch::is_aarch64_feature_detected!("neon").then(|| {
            // SAFETY: The host has AdvSIMD.
            unsafe { compute(algorithm, data, modifier, key) }
        })
    }
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
)))]
mod host {
    use super::{PauthAlgorithm, PauthKey};

    pub(super) fn try_compute(
        _algorithm: PauthAlgorithm,
        _data: u64,
        _modifier: u64,
        _key: PauthKey,
    ) -> Option<u64> {
        None
    }
}

/// `PauthAlgorithm::compute`, or `None` if the host lacks the instructions.
#[inline]
pub(super) fn try_compute(
    algorithm: PauthAlgorithm,
    data: u64,
    modifier: u64,
    key: PauthKey,
) -> Option<u64> {
    host::try_compute(algorithm, data, modifier, key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vectors_give_the_result_of_the_single_cells() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = || {
            // xorshift64
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut compared = 0;
        for round in 0..4096 {
            // Also inputs with a single bit, which show each cell on its own.
            let mut input = || match round {
                0..64 => 1 << round,
                _ => random(),
            };
            let [data, modifier, lo, hi] = [input(), input(), input(), input()];
            let key = PauthKey { lo, hi };
            for algorithm in [PauthAlgorithm::Qarma3, PauthAlgorithm::Qarma5] {
                let expected = algorithm.compute_by_cells(data, modifier, key);
                let context = format!("{algorithm:?} {data:#x} {modifier:#x} {key:x?}");
                if let Some(result) = try_compute(algorithm, data, modifier, key) {
                    assert_eq!(result, expected, "{context}");
                    compared += 1;
                }
                assert_eq!(
                    algorithm.compute(data, modifier, key),
                    expected,
                    "{context}"
                );
            }
        }
        // Every AArch64 host has AdvSIMD.
        if cfg!(all(target_arch = "aarch64", target_endian = "little")) {
            assert_eq!(compared, 2 * 4096);
        }
    }
}
