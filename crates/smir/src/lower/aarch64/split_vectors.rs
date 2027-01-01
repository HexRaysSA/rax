//! Loads and stores of Q registers in two pages that are apart in the host.
//!
//! A load loads the end of the first page and the start of the second one, each as
//! large as the access, and puts the access together on the stack. Both loads are
//! aligned, so every element that is a single access of the guest is in one of them.
//! They also load bytes next to those of the access, which nobody notices.
//!
//! A store must not store such bytes, and no byte twice: another processor could
//! store to it in between. It stores the largest aligned blocks of its bytes up to
//! the end of the first page and from the start of the second one, which again
//! divide no element that is a single access.
//!
//! The code changes no flags. It uses the stack of the host below its pointer.

/// Number of SP as a base register.
const SP: u8 = 31;

/// A load or store of one or two whole Q registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SplitVectors {
    pub(super) first: u8,
    pub(super) second: Option<u8>,
    pub(super) is_load: bool,
}

fn three_registers(opcode: u32, dst: u8, left: u8, right: u8) -> u32 {
    opcode | u32::from(right) << 16 | u32::from(left) << 5 | u32::from(dst)
}

/// `add dst, left, right`, none of them SP.
fn add(dst: u8, left: u8, right: u8) -> u32 {
    three_registers(0x8b00_0000, dst, left, right)
}

/// `add dst, src, #amount` or `sub` for a negative amount. Both registers can be SP.
fn add_immediate(dst: u8, src: u8, amount: i32) -> u32 {
    let opcode = if amount < 0 { 0xd100_0000 } else { 0x9100_0000 };
    opcode | amount.unsigned_abs() << 10 | u32::from(src) << 5 | u32::from(dst)
}

/// `and dst, src, #!0xfff`
fn page_of(dst: u8, src: u8) -> u32 {
    three_registers(0x9274_cc00, dst, src, 0)
}

/// `and dst, src, #0xfff`
fn offset_in_page(dst: u8, src: u8) -> u32 {
    three_registers(0x9240_2c00, dst, src, 0)
}

/// `eor dst, src, #(1 << bits) - 1`
fn invert_low_bits(dst: u8, src: u8, bits: u32) -> u32 {
    three_registers(0xd240_0000, dst, src, 0) | (bits - 1) << 10
}

/// A load or store of `1 << size` bytes of the vector register `register` at `base`,
/// which it then moves behind them.
fn advance(size: u32, register: u8, is_load: bool, base: u8) -> u32 {
    // LDR and STR (immediate, SIMD&FP) with post-index. Q registers have the size of B
    // registers and another operation.
    let form = if size == 4 { 1 << 23 } else { size << 30 };
    0x3c00_0400
        | form
        | u32::from(is_load) << 22
        | 1 << size << 12
        | u32::from(base) << 5
        | u32::from(register)
}

impl SplitVectors {
    /// Bytes of the access.
    pub(super) fn bytes(self) -> u32 {
        if self.second.is_some() { 32 } else { 16 }
    }

    /// The word of a load or store of all registers, `offset` bytes from `base`. For
    /// two registers, the offset is a multiple of 16.
    fn transfer(self, is_load: bool, base: u8, offset: i32) -> u32 {
        let common = u32::from(is_load) << 22 | u32::from(base) << 5 | u32::from(self.first);
        match self.second {
            // LDP/STP (signed offset)
            Some(second) => {
                let scaled = (offset / 16) as u32 & 0x7f;
                0xad00_0000 | common | scaled << 15 | u32::from(second) << 10
            }
            // LDUR/STUR
            None => 0x3c80_0000 | common | (offset as u32 & 0x1ff) << 12,
        }
    }

    /// The code of the access. The registers in `scratches`, which it changes, hold the
    /// guest address of the last byte and the distances from the guest to the host
    /// addresses of the first and of the second page. A store also needs `pointer`,
    /// which has its value again at the end.
    pub(super) fn words(self, scratches: [u8; 3], pointer: u8) -> Vec<u32> {
        if self.is_load {
            self.load(scratches)
        } else {
            self.store(scratches, pointer)
        }
    }

    fn load(self, [last, first, second]: [u8; 3]) -> Vec<u32> {
        let bytes = self.bytes() as i32;
        vec![
            // The end of the first page and the start of the second one.
            add(first, first, last),
            page_of(first, first),
            add(second, second, last),
            page_of(second, second),
            // The access starts in the first part at the number of its bytes in the
            // second page, which is one more than the offset of its last byte.
            offset_in_page(last, last),
            add_immediate(SP, SP, -2 * bytes),
            self.transfer(true, first, -bytes),
            self.transfer(false, SP, 0),
            self.transfer(true, second, 0),
            self.transfer(false, SP, bytes),
            // add last, sp, last
            three_registers(0x8b20_6000, last, SP, last),
            add_immediate(last, last, 1),
            self.transfer(true, last, 0),
            add_immediate(SP, SP, 2 * bytes),
        ]
    }

    fn store(self, [last, first, second]: [u8; 3], pointer: u8) -> Vec<u32> {
        let bytes = self.bytes() as i32;
        let bits = self.bytes().ilog2();
        let mut words = vec![
            // The start of the access and that of the second page.
            add(first, first, last),
            add_immediate(first, first, 1 - bytes),
            add(second, second, last),
            page_of(second, second),
            offset_in_page(last, last),
            // str pointer, [sp, #-16]!
            0xf81f_0fe0 | u32::from(pointer),
            add_immediate(SP, SP, -bytes),
            self.transfer(false, SP, 0),
            add_immediate(pointer, SP, 0),
        ];
        // The first page ends at a multiple of every size, so its blocks grow.
        words.push(invert_low_bits(last, last, bits));
        for size in 0..bits {
            words.extend(self.block(size, last, pointer, first));
        }
        // The number of bytes in the second page.
        words.push(invert_low_bits(last, last, bits));
        words.push(add_immediate(last, last, 1));
        for size in (0..bits).rev() {
            words.extend(self.block(size, last, pointer, second));
        }
        // A pair can store the same register twice, but not load it.
        let first = Self {
            second: None,
            ..self
        };
        words.extend([
            first.transfer(true, SP, 0),
            add_immediate(SP, SP, bytes),
            // ldr pointer, [sp], #16
            0xf841_07e0 | u32::from(pointer),
        ]);
        words
    }

    /// Copy `1 << size` bytes from `from` to `to` if this bit of `count` is set.
    fn block(self, size: u32, count: u8, from: u8, to: u8) -> [u32; 3] {
        // tbz count, #size, <behind the block>
        let skip = 0x3600_0000 | size << 19 | 3 << 5 | u32::from(count);
        [
            skip,
            advance(size, self.first, true, from),
            advance(size, self.first, false, to),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAIR: SplitVectors = SplitVectors {
        first: 5,
        second: Some(9),
        is_load: false,
    };
    const SINGLE: SplitVectors = SplitVectors {
        second: None,
        ..PAIR
    };
    const SCRATCHES: [u8; 3] = [16, 17, 30];
    const POINTER: u8 = 11;

    /// The start and the size of each block that the code stores through `base`, from
    /// `start` on, if the register with the number of bytes has the value `count`.
    fn blocks(words: &[u32], base: u8, count: u32, start: u32) -> Vec<(u32, u32)> {
        let mut address = start;
        let mut blocks = Vec::new();
        for (at, &word) in words.iter().enumerate() {
            let is_post_index = word & 0x3f60_0c00 == 0x3c00_0400;
            if !is_post_index || word >> 5 & 31 != u32::from(base) {
                continue;
            }
            let size = 1 << (word >> 30) << (word >> 23 & 1) * 4;
            assert_eq!(
                word >> 12 & 0x1ff,
                size,
                "{word:#010x} moves behind its bytes"
            );
            assert_eq!(word >> 22 & 1, 0, "{word:#010x} is a store");
            // The load of the same bytes and the branch over both.
            let load = word & !(31 << 5) | 1 << 22 | u32::from(POINTER) << 5;
            assert_eq!(words[at - 1], load);
            let skip = 0x3600_0060 | size.ilog2() << 19 | u32::from(SCRATCHES[0]);
            assert_eq!(words[at - 2], skip);
            if count & size != 0 {
                blocks.push((address, size));
                address += size;
            }
        }
        blocks
    }

    /// Each byte is stored once, and an aligned element with one store.
    #[test]
    fn stores_divide_no_aligned_element() {
        for vectors in [PAIR, SINGLE] {
            let words = vectors.words(SCRATCHES, POINTER);
            let bytes = vectors.bytes();
            for before in 1..bytes {
                let behind = bytes - before;
                for (base, count, start) in [(17, before, bytes - before), (30, behind, 0)] {
                    let end = start + count;
                    let blocks = blocks(&words, base, count, start);
                    let mut next = start;
                    for &(address, size) in &blocks {
                        assert_eq!(address, next);
                        assert_eq!(address % size, 0, "{before}: alignment");
                        next = address + size;
                    }
                    assert_eq!(next, end, "{before}: bytes");
                    for size in [2, 4, 8, 16] {
                        for element in (start.next_multiple_of(size)..end).step_by(size as usize) {
                            let is_inside = |&(address, length): &(u32, u32)| {
                                address <= element && element + size <= address + length
                            };
                            let is_whole = element + size <= end;
                            assert!(!is_whole || blocks.iter().any(is_inside), "{before}");
                        }
                    }
                }
            }
        }
    }

    /// Words of LLVM MC.
    #[test]
    fn the_words_are_those_of_the_assembler() {
        assert_eq!(page_of(16, 17), 0x9274_ce30); // and x16, x17, #0xfffffffffffff000
        assert_eq!(offset_in_page(16, 17), 0x9240_2e30); // and x16, x17, #0xfff
        assert_eq!(invert_low_bits(16, 17, 5), 0xd240_1230); // eor x16, x17, #0x1f
        assert_eq!(add_immediate(SP, SP, -64), 0xd101_03ff); // sub sp, sp, #64
        assert_eq!(add_immediate(11, SP, 0), 0x9100_03eb); // mov x11, sp
        assert_eq!(advance(0, 5, true, 11), 0x3c40_1565); // ldr b5, [x11], #1
        assert_eq!(advance(3, 5, false, 17), 0xfc00_8625); // str d5, [x17], #8
        assert_eq!(advance(4, 5, true, 11), 0x3cc1_0565); // ldr q5, [x11], #16
        assert_eq!(PAIR.transfer(true, 17, -32), 0xad7f_2625); // ldp q5, q9, [x17, #-32]
        assert_eq!(SINGLE.transfer(false, SP, 16), 0x3c81_03e5); // stur q5, [sp, #16]
    }
}
