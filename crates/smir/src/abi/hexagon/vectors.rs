//! Frame representation of V and Q registers.
//!
//! A predicate bit becomes a full 0x00 or 0xff byte in the private frame. V and
//! Q values then use the same chunk index. Guest Q state remains four u32 words
//! and only uses one bit per byte.

/// Cells of one V or expanded Q value.
pub(crate) const VECTOR_CELLS: usize = 16;

// Every entry to a region and every exit calls these for all of its registers.

#[inline]
pub(crate) fn load_vector(words: &[u32; 32], cells: &mut [u64]) {
    for (cell, pair) in cells.iter_mut().zip(words.chunks_exact(2)) {
        *cell = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
    }
}

#[inline]
pub(crate) fn publish_vector(cells: &[u64], words: &mut [u32; 32]) {
    for (pair, &value) in words.chunks_exact_mut(2).zip(cells) {
        pair[0] = value as u32;
        pair[1] = (value >> 32) as u32;
    }
}

#[inline]
pub(crate) fn load_predicate(words: &[u32; 4], cells: &mut [u64]) {
    let bytes = words.iter().copied().flat_map(u32::to_le_bytes);
    for (cell, byte) in cells.iter_mut().zip(bytes) {
        *cell = unpack_mask(byte);
    }
}

#[inline]
pub(crate) fn publish_predicate(cells: &[u64], words: &mut [u32; 4]) {
    for (word, group) in words.iter_mut().zip(cells.chunks_exact(4)) {
        *word = u32::from_le_bytes(std::array::from_fn(|i| pack_mask(group[i])));
    }
}

fn unpack_mask(byte: u8) -> u64 {
    u64::from_le_bytes(std::array::from_fn(|i| 0u8.wrapping_sub((byte >> i) & 1)))
}

/// Return bit 0 of every byte of an expanded predicate cell.
pub(crate) fn pack_mask(value: u64) -> u8 {
    // Fold one bit from each byte into the high byte of the product.
    let low = value & 0x0101_0101_0101_0101;
    (low.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_cells_hold_two_words_in_guest_order() {
        let words: [u32; 32] = std::array::from_fn(|i| 0x0101_0101 * i as u32);
        let mut cells = [0; VECTOR_CELLS];
        load_vector(&words, &mut cells);
        assert_eq!(cells[0], 0x0101_0101_0000_0000);
        assert_eq!(cells[15], 0x1f1f_1f1f_1e1e_1e1e);

        let mut published = [u32::MAX; 32];
        publish_vector(&cells, &mut published);
        assert_eq!(published, words);
    }

    #[test]
    fn predicate_cells_hold_one_byte_per_guest_bit() {
        let words = [0x0000_8001, 0xffff_ffff, 0, 0x8000_0000];
        let mut cells = [0; VECTOR_CELLS];
        load_predicate(&words, &mut cells);
        assert_eq!(cells[0], 0x0000_0000_0000_00ff);
        assert_eq!(cells[1], 0xff00_0000_0000_0000);
        assert_eq!(cells[2..4], [0; 2]);
        assert_eq!(cells[4..8], [u64::MAX; 4]);
        assert_eq!(cells[8..15], [0; 7]);
        assert_eq!(cells[15], 0xff00_0000_0000_0000);

        let mut published = [0x5555_5555; 4];
        publish_predicate(&cells, &mut published);
        assert_eq!(published, words);
    }
}
