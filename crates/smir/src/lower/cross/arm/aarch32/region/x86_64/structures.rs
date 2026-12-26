//! Loads and stores of whole structures (VLD2-VLD4 and VST2-VST4).
//!
//! Memory has the elements structure by structure, and each stream of
//! elements has its own registers. The code sorts 16 bytes at a time in host
//! registers, so that a stream reaches the register file in one store and
//! gets a copy.
//!
//! The functions find the host address of the access in RAX and the vector
//! pointer in RCX. They use RDX.

use super::super::copies::View;
use super::super::simd::Structures;
use super::Emitter;
use super::asm::{RAX, RCX, RDX, Reg, mem};
use super::copies::UPPER_DOUBLEWORD;
use super::sse::{Packed, PackedShift};
use super::vector::{OTHER, UNPACK_HIGH, UNPACK_LOW, WORK, sized};

/// The first and the second 16 bytes in memory or of two streams.
const LOWER: Reg = 0;
const UPPER: Reg = 1;
const OPERAND: Reg = 2;
/// Bytes that belong between those of [`OPERAND`].
const REST: Reg = 3;

const WORD: u8 = 2;

/// Selects the elements 0, 2, 1 and 3.
const EVEN_THEN_ODD: u8 = 0b11_01_10_00;

/// A byte of a table for PSHUFB that gives zero.
const NONE: u8 = 0x80;

/// The position of byte `source` in a register that starts with byte `first`
/// and has `length` of them.
fn position_in(source: u8, first: u8, length: u8) -> u8 {
    if (first..first + length).contains(&source) {
        source - first
    } else {
        NONE
    }
}

/// Where the eight bytes of a stream are in memory, for structures of three
/// elements.
fn bytes_of_stream(stream: u8, size: u8) -> impl Iterator<Item = u8> {
    (0..8u8).map(move |byte| {
        let element = byte >> size;
        let rest = byte - (element << size);
        ((element * 3 + stream) << size) + rest
    })
}

/// The bytes of three streams in memory order. The numbers 0-7 are the bytes
/// of the first stream, 8-15 those of the second and 16-23 those of the third
/// one.
fn bytes_in_memory(size: u8) -> [u8; 24] {
    let mut order = [0; 24];
    for stream in 0..3 {
        for (byte, position) in bytes_of_stream(stream, size).enumerate() {
            order[usize::from(position)] = stream * 8 + byte as u8;
        }
    }
    order
}

impl Emitter {
    /// Loads structures from the host address `start` bytes after RAX.
    pub(super) fn load_structures(&mut self, layout: Structures, start: u32) {
        if layout.streams == 3 {
            self.load_triples(layout, start);
            return;
        }
        self.asm.movups_load(LOWER, mem(RAX, start));
        self.order_elements(LOWER, layout.size);
        if layout.bytes() == 16 {
            self.separate_halves(layout.size, LOWER);
            self.store_streams(layout, 0, LOWER);
            return;
        }
        self.asm.movups_load(UPPER, mem(RAX, start + 16));
        self.order_elements(UPPER, layout.size);
        self.separate(layout.size, LOWER, UPPER);
        if layout.streams == 2 {
            self.store_view(layout.stream(0), LOWER, true);
            self.store_view(layout.stream(1), UPPER, true);
            return;
        }
        // The registers have the streams 0 and 2, and 1 and 3.
        self.separate(layout.size, LOWER, UPPER);
        self.store_streams(layout, 0, LOWER);
        self.store_streams(layout, 2, UPPER);
    }

    /// Stores structures at the host address `start` bytes after RAX.
    pub(super) fn store_structures(&mut self, layout: Structures, start: u32) {
        let interleave = sized(UNPACK_LOW, layout.size);
        if layout.streams == 3 {
            self.store_triples(layout, start);
            return;
        }
        if layout.streams == 4 {
            // Pairs of the streams 0 and 2, and of 1 and 3.
            self.load_low(LOWER, layout.stream(0));
            self.load_low(OPERAND, layout.stream(2));
            self.asm.packed(interleave, LOWER, OPERAND);
            self.load_low(OPERAND, layout.stream(1));
            self.load_low(REST, layout.stream(3));
            self.asm.packed(interleave, OPERAND, REST);
        } else {
            self.load_low(LOWER, layout.stream(0));
            self.load_low(OPERAND, layout.stream(1));
        }
        if layout.bytes() == 32 {
            self.asm.mov_xmm(UPPER, LOWER);
            self.asm
                .packed(sized(UNPACK_HIGH, layout.size), UPPER, OPERAND);
            self.order_elements(UPPER, layout.size);
            self.asm.movups_store(mem(RAX, start + 16), UPPER);
        }
        self.asm.packed(interleave, LOWER, OPERAND);
        self.order_elements(LOWER, layout.size);
        self.asm.movups_store(mem(RAX, start), LOWER);
    }

    /// Moves the even elements to the lower half of a register and the odd
    /// ones to the upper half.
    fn separate_halves(&mut self, size: u8, xmm: Reg) {
        if size == 0 {
            self.asm.mov_xmm(WORK, xmm);
            self.asm.packed_shift(PackedShift::LeftWords, xmm, 8);
            self.asm.packed_shift(PackedShift::RightWords, xmm, 8);
            self.asm.packed_shift(PackedShift::RightWords, WORK, 8);
            self.asm.packed(Packed::PackUnsignedWords, xmm, WORK);
            return;
        }
        if size != WORD {
            self.asm.shuffle_low_words(xmm, xmm, EVEN_THEN_ODD);
            self.asm.shuffle_high_words(xmm, xmm, EVEN_THEN_ODD);
        }
        self.asm.shuffle_words_32(xmm, xmm, EVEN_THEN_ODD);
    }

    /// Stores the halves of a register as `stream` and the one after it.
    fn store_streams(&mut self, layout: Structures, stream: u8, xmm: Reg) {
        let first = layout.stream(stream);
        if layout.spacing == 1 {
            let both = View { words: 4, ..first };
            self.store_view(both, xmm, true);
            return;
        }
        self.store_view(first, xmm, false);
        self.asm.shuffle_words_32(xmm, xmm, UPPER_DOUBLEWORD);
        self.store_view(layout.stream(stream + 1), xmm, false);
    }

    fn load_triples(&mut self, layout: Structures, start: u32) {
        if layout.size == WORD {
            for stream in 0..3 {
                let first = start + u32::from(stream) * 4;
                self.asm.movd_to_xmm(LOWER, mem(RAX, first));
                self.asm.insert_doubleword(LOWER, mem(RAX, first + 12), 1);
                self.order_elements(LOWER, WORD);
                self.store_view(layout.stream(stream), LOWER, true);
            }
            return;
        }
        self.asm.movups_load(LOWER, mem(RAX, start));
        self.asm.movq_load(UPPER, mem(RAX, start + 16));
        self.order_elements(LOWER, layout.size);
        self.order_elements(UPPER, layout.size);
        for stream in 0..3 {
            let mut lower = [0; 16];
            let mut upper = [0; 16];
            for (byte, source) in bytes_of_stream(stream, layout.size).enumerate() {
                lower[byte] = position_in(source, 0, 16);
                upper[byte] = position_in(source, 16, 8);
            }
            self.pick_bytes(OPERAND, LOWER, lower);
            self.pick_bytes(REST, UPPER, upper);
            self.asm.packed(Packed::Or, OPERAND, REST);
            self.store_view(layout.stream(stream), OPERAND, false);
        }
    }

    fn store_triples(&mut self, layout: Structures, start: u32) {
        if layout.size == WORD {
            for (index, byte) in layout.elements().enumerate() {
                self.asm.mov(RDX, mem(RCX, u32::from(byte)));
                self.order_bytes(RDX, 4);
                self.asm.store(mem(RAX, start + index as u32 * 4), RDX);
            }
            return;
        }
        // The first register has the streams 0 and 1.
        self.load_low(LOWER, layout.stream(0));
        self.load_low(OPERAND, layout.stream(1));
        self.asm.packed(Packed::UnpackLowQwords, LOWER, OPERAND);
        self.load_low(UPPER, layout.stream(2));
        let order = bytes_in_memory(layout.size);
        for (index, positions) in order.chunks(16).enumerate() {
            let mut lower = [0; 16];
            let mut upper = [0; 16];
            for (byte, &source) in positions.iter().enumerate() {
                lower[byte] = position_in(source, 0, 16);
                upper[byte] = position_in(source, 16, 8);
            }
            self.pick_bytes(OPERAND, LOWER, lower);
            self.pick_bytes(REST, UPPER, upper);
            self.asm.packed(Packed::Or, OPERAND, REST);
            self.order_elements(OPERAND, layout.size);
            let destination = mem(RAX, start + index as u32 * 16);
            if positions.len() == 16 {
                self.asm.movups_store(destination, OPERAND);
            } else {
                self.asm.movq_store(destination, OPERAND);
            }
        }
    }

    /// Gives each byte of `xmm` the byte of `source` with the position in
    /// `order`, or zero for [`NONE`]. Uses RDX, [`WORK`] and [`OTHER`].
    fn pick_bytes(&mut self, xmm: Reg, source: Reg, order: [u8; 16]) {
        let order = u128::from_le_bytes(order);
        let upper = (order >> 64) as u64;
        self.asm.mov_imm_64(RDX, order as u64);
        self.asm.movq_to_xmm(WORK, RDX);
        if upper != 0 {
            self.asm.mov_imm_64(RDX, upper);
            self.asm.movq_to_xmm(OTHER, RDX);
            self.asm.packed(Packed::UnpackLowQwords, WORK, OTHER);
        }
        self.asm.mov_xmm(xmm, source);
        self.asm.packed(Packed::ShuffleBytes, xmm, WORK);
    }
}
