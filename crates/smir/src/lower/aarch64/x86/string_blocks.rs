//! REP MOVS and REP STOS in blocks.
//!
//! A block has all elements up to the end of the count, the end of the source
//! page or the end of the destination page, whichever comes first. Both pages are
//! in the fast TLB, so none of the elements can fault. The registers of the guest
//! change behind each block. With descending addresses, a block begins at its last
//! element.
//!
//! A move into its own source repeats the bytes between the operands. If their
//! number is a power of two of at most 16, a register with copies of them is
//! stored. Otherwise, a block ends in front of the first element that reads what
//! an earlier one has written.
//!
//! An element that crosses the end of a page or of a segment, one that overlaps
//! itself and pages without an entry are left to the code for single elements, or
//! to the runtime if there are many elements.
//!
//! The architecture does not define the order of the accesses within a string
//! instruction (Intel SDM Vol. 3A, "Fast-String Operation and Out-of-Order
//! Stores").

use crate::ir::ops::X86StringKind;
use crate::lower::LowerError;

use super::asm::{Label, Logic, Shift, ZR};
use super::string::StringOperands;
use super::{RegionEmitter, ResolvedTsoStrategy, S0, S1, S2};

pub(super) const PAGE_OFFSET_BITS: u32 = 12;

/// Bytes of one step of the copy loop.
const STEP: u64 = 64;

/// First of the vector registers that hold the data. All of them are scratch.
const DATA: u8 = 16;

/// log2 of the size of a 128-bit register.
const QUAD: u32 = 4;

/// Branch targets around the code for blocks.
pub(super) struct BlockLabels {
    /// Decides how to go on when elements are left.
    pub again: Label,
    /// Code for one element.
    pub element: Label,
    /// Runtime call for all elements that are left.
    pub runtime: Label,
    pub done: Label,
}

/// Where to go on with a block that overlaps its source.
struct OverlapLabels {
    /// Moves the elements in any order.
    is_apart: Label,
    /// Behind the accesses of the block.
    moved: Label,
    /// The next element is not part of a block.
    refused: Label,
    runtime: Label,
}

/// Host registers of a block.
#[derive(Clone, Copy)]
struct Block {
    /// Host addresses. The copy loop advances them.
    source: Option<u8>,
    destination: u8,
    bytes: u8,
    /// log2 of the element size, which divides `bytes`.
    size: u32,
}

impl RegionEmitter<'_> {
    /// Move or store blocks while elements are left, and continue in front of the
    /// code for one element, which has to follow. More than `1 << limit_bits`
    /// elements that are in no block go to the runtime.
    pub(super) fn emit_string_blocks(
        &mut self,
        operands: &StringOperands,
        labels: &BlockLabels,
        limit_bits: u32,
    ) -> Result<(), LowerError> {
        debug_assert!(matches!(
            operands.kind,
            X86StringKind::Movs | X86StringKind::Stos
        ));
        let bytes = self.alloc_temp()?;
        let (count, size) = (operands.count, operands.size);
        let block = Block {
            source: operands.reads_source().then_some(operands.first),
            destination: operands.second,
            bytes,
            size,
        };
        let page = self.asm.label();
        let refused = self.asm.label();
        let overlaps = self.asm.label();
        let is_apart = self.asm.label();
        let moved = self.asm.label();

        self.asm.bind(labels.again);
        if operands.address_bits == 64 {
            // A count that is negative as a signed number.
            self.asm.tbnz_near(count, 63, refused);
        }
        if block.source.is_none() {
            let value = self.read(operands.accumulator, S0)?;
            self.asm.dup(DATA, value, size);
        }

        self.asm.bind(page);
        let source = block.source.map(|out| {
            let address = operands.source_address(self.options.mode32);
            (self.emit_address(&address, out), false, out)
        });
        let address = operands.destination_address(self.options.mode32);
        let destination = self.emit_address(&address, block.destination);
        let destination = (destination, true, block.destination);
        let linear = [source.map(|(linear, ..)| linear), Some(destination.0)];
        self.emit_block_size(operands, bytes, linear, labels.element);
        for (linear, write, host) in source.into_iter().chain([destination]) {
            self.emit_entry(linear, write, S2);
            self.emit_page_test(linear, 1, refused);
            self.asm.add(true, host, S2, linear);
        }
        if let Some(source) = block.source {
            self.emit_overlap_test(operands.step, block, source, overlaps);
            self.asm.bind(is_apart);
        }
        self.emit_ordered_block(operands.step, block);

        self.asm.bind(moved);
        self.emit_block_advance(operands, bytes);
        let left = self.string_count(operands);
        self.asm.cbnz(operands.address_bits == 64, left, page);
        self.asm.b(labels.done);

        if let Some(source) = block.source {
            self.asm.bind(overlaps);
            let labels = OverlapLabels {
                is_apart,
                moved,
                refused,
                runtime: labels.runtime,
            };
            self.emit_overlapping_block(operands, block, source, &labels);
        }
        self.asm.bind(refused);
        let left = self.string_count(operands);
        self.asm
            .lsr_imm(operands.address_bits == 64, S0, left, limit_bits);
        self.asm.cbnz(true, S0, labels.runtime);
        self.free_temp(bytes);
        Ok(())
    }

    /// Advance the index registers and the count behind the `bytes` of a block.
    pub(super) fn emit_block_advance(&mut self, operands: &StringOperands, bytes: u8) {
        // The distance of the next elements has the sign of the step.
        self.asm.sbfx(true, S0, operands.step, 63, 1);
        self.asm.eor(true, S1, bytes, S0);
        self.asm.sub(true, S1, S1, S0);
        let source = operands.reads_source().then_some(operands.source);
        let destination = operands.uses_destination().then_some(operands.destination);
        for index in [source, destination].into_iter().flatten() {
            self.emit_register_sum(index, S1, false, operands.address_bits);
        }
        self.asm.lsr_imm(true, S1, bytes, operands.size);
        self.emit_register_sum(operands.count, S1, true, operands.address_bits);
    }

    /// Add `value` to an index register or a count, or subtract it, with the
    /// width of the addresses. Writes `S0` and keeps `value`.
    fn emit_register_sum(&mut self, register: u8, value: u8, subtract: bool, bits: u32) {
        self.touch(register);
        let out = if bits == 16 { S0 } else { register };
        self.asm
            .addsub(bits == 64, subtract, false, out, register, value, 0);
        if bits == 16 {
            self.asm.bfxil(true, register, S0, 0, 16);
        }
    }

    /// Put the size of the next block into the register `bytes`, or branch to
    /// `element` if the next element crosses the end of a page or the last offset of
    /// a segment. The operands begin at the linear addresses `source` and
    /// `destination`. Keeps the flags, which are those of the guest.
    ///
    /// Moves and stores have refused a count that is negative as a signed number. The
    /// other strings get the size of 2^63 elements less for it, which is zero for
    /// that count.
    pub(super) fn emit_block_size(
        &mut self,
        operands: &StringOperands,
        bytes: u8,
        [source, destination]: [Option<u8>; 2],
        element: Label,
    ) {
        let asm = &mut self.asm;
        let size = operands.size;
        // Without a segment base, an index wraps at the end of a page. The linear
        // addresses of 32-bit code wrap like a 32-bit index.
        let wraps_in_page = match operands.address_bits {
            16 => false,
            32 => self.options.mode32,
            _ => true,
        };
        let page = |register| (register, PAGE_OFFSET_BITS);
        let segment = |register| (register, operands.address_bits);
        // The operands and the numbers of bits that count the bytes behind the
        // first one of the first element, or downwards those in front of its last
        // one.
        let limits = [
            destination.map(page),
            source.map(page),
            operands
                .destination_segment
                .filter(|_| !wraps_in_page && destination.is_some())
                .map(|_| segment(operands.destination)),
            operands
                .source_segment
                .filter(|_| !wraps_in_page && source.is_some())
                .map(|_| segment(operands.source)),
        ];
        if size != 0 {
            // The size of an element minus one if the string goes downwards.
            asm.lsr_imm(true, S2, operands.step, 64 - size);
        }
        for (index, (address, bits)) in limits.into_iter().flatten().enumerate() {
            let limit = if index == 0 { S0 } else { S1 };
            let mut last = address;
            if size != 0 {
                asm.add(true, limit, address, S2);
                last = limit;
            }
            let step = operands.step;
            asm.logic(true, Logic::Eor, true, limit, last, step, Shift::Asr, 63);
            asm.ubfx(true, limit, limit, 0, bits);
            if index != 0 {
                asm.minimum(S0, S1, bytes);
            }
        }
        let encoded = asm.try_addsub_imm(true, false, false, S0, S0, 1);
        debug_assert!(encoded);
        if size != 0 {
            asm.lsr_imm(true, S0, S0, size);
            asm.cbz(true, S0, element);
        }
        let count = match operands.address_bits {
            64 if operands.writes_memory() => operands.count,
            bits => {
                asm.ubfx(true, S1, operands.count, 0, bits.min(63));
                S1
            }
        };
        // Most strings end in front of the limits. With a branch, the operands
        // of the next instructions do not wait for the limits.
        let ends_first = asm.label();
        asm.sub(true, S2, S0, count);
        asm.lsl_imm(true, bytes, count, size);
        asm.tbz_near(S2, 63, ends_first);
        asm.lsl_imm(true, bytes, S0, size);
        asm.bind(ends_first);
    }

    /// Branch to `overlaps` if the order of the elements decides about the result
    /// of the block, with the distance of the operands in `S2`: if the
    /// destination is `0..bytes` bytes behind the source, or, downwards, less
    /// than `bytes` bytes away. Two linear addresses can belong to the same page
    /// of the host.
    fn emit_overlap_test(&mut self, step: u8, block: Block, source: u8, overlaps: Label) {
        let asm = &mut self.asm;
        asm.sub(true, S2, block.destination, source);
        // Negate it if both the distance and the step are negative.
        asm.logic(true, Logic::And, false, S0, S2, step, Shift::Lsl, 0);
        asm.sbfx(true, S0, S0, 63, 1);
        asm.eor(true, S2, S2, S0);
        asm.sub(true, S2, S2, S0);
        asm.sub(true, S1, S2, block.bytes);
        asm.logic(true, Logic::And, true, S1, S1, S2, Shift::Lsl, 0);
        asm.tbnz_near(S1, 63, overlaps);
    }

    /// Move or shorten a block whose operands have the distance in `S2`. If its
    /// elements repeat a few bytes, the block is stored here and the code goes on
    /// at `moved`. Otherwise it ends in front of the first element that reads
    /// what another one of the block has written, and continues at `is_apart`.
    /// Many elements go to the runtime, and those that overlap themselves to
    /// `refused`.
    fn emit_overlapping_block(
        &mut self,
        operands: &StringOperands,
        block: Block,
        source: u8,
        labels: &OverlapLabels,
    ) {
        /// log2 of the number of bytes that the runtime moves faster.
        const RUNTIME_BYTES_BITS: u32 = 9;
        /// Blocks below [`STEP`] bytes load everything in front of the first
        /// store. This is the longest one with a multiple of all element sizes.
        const LOADED_FIRST: u64 = 48;
        let size = block.size;
        let asm = &mut self.asm;
        let reads_first = asm.label();
        let shortened = asm.label();
        // A move onto itself.
        asm.cbz(true, S2, labels.is_apart);
        // Whether the destination is above the source and the string goes
        // downwards. Otherwise, the elements repeat others.
        asm.sub(true, S1, block.destination, source);
        asm.eor(true, S1, S1, operands.step);
        asm.tbnz_near(S1, 63, reads_first);

        // Powers of two up to the size of a register.
        let encoded = asm.try_addsub_imm(true, true, false, S0, S2, 1);
        debug_assert!(encoded);
        asm.logic(true, Logic::And, false, S0, S0, S2, Shift::Lsl, 0);
        asm.cbnz(true, S0, shortened);
        asm.lsr_imm(true, S0, S2, QUAD + 1);
        asm.cbnz(true, S0, shortened);
        if size != 0 {
            asm.lsr_imm(true, S0, S2, size);
            asm.cbz(true, S0, labels.refused);
        }
        self.emit_pattern(operands.step, block, source);
        let stored = Block {
            source: None,
            ..block
        };
        self.emit_ordered_block(operands.step, stored);
        self.asm.b(labels.moved);

        self.asm.bind(shortened);
        let left = self.string_count(operands);
        let asm = &mut self.asm;
        let is_64_bit = operands.address_bits == 64;
        asm.lsr_imm(is_64_bit, S0, left, RUNTIME_BYTES_BITS - size);
        asm.cbnz(true, S0, labels.runtime);
        if size == 0 {
            asm.mov(true, block.bytes, S2);
        } else {
            let elements = !((1 << size) - 1);
            let encoded = asm.try_logic_imm(true, Logic::And, block.bytes, S2, elements);
            debug_assert!(encoded);
            asm.cbz(true, block.bytes, labels.refused);
        }
        asm.b(labels.is_apart);

        asm.bind(reads_first);
        let left = self.string_count(operands);
        let asm = &mut self.asm;
        asm.lsr_imm(is_64_bit, S0, left, RUNTIME_BYTES_BITS - size);
        asm.cbnz(true, S0, labels.runtime);
        // The larger one of the distance and the longest block that loads first.
        let encoded = asm.try_addsub_imm(true, true, false, S0, S2, LOADED_FIRST);
        debug_assert!(encoded);
        asm.logic(true, Logic::And, true, S0, S0, S0, Shift::Asr, 63);
        let encoded = asm.try_addsub_imm(true, false, false, S0, S0, LOADED_FIRST);
        debug_assert!(encoded);
        if size != 0 {
            let encoded = asm.try_logic_imm(true, Logic::And, S0, S0, !((1 << size) - 1));
            debug_assert!(encoded);
        }
        asm.sub(true, S1, S0, block.bytes);
        asm.tbz_near(S1, 63, labels.is_apart);
        asm.mov(true, block.bytes, S0);
        asm.b(labels.is_apart);
    }

    /// Fill the first data register with the bytes that a block repeats whose
    /// operands have the distance in `S2`, which is 1, 2, 4, 8 or 16 and at least
    /// the element size. Cut the block to a multiple of the distance.
    fn emit_pattern(&mut self, step: u8, block: Block, source: u8) {
        let size = block.size;
        let asm = &mut self.asm;
        // Downwards, the bytes end with the first element.
        asm.movi(S0, 1 << size);
        asm.sub(true, S0, S0, S2);
        asm.logic(true, Logic::And, false, S0, S0, step, Shift::Asr, 63);
        asm.add(true, S1, source, S0);
        asm.sub(true, S0, ZR, S2);
        let bytes = block.bytes;
        asm.logic(true, Logic::And, false, bytes, bytes, S0, Shift::Lsl, 0);
        let loaded = asm.label();
        for class in size..QUAD {
            let larger = asm.label();
            asm.tbz_near(S2, class, larger);
            asm.load_copies(class, DATA, S1);
            asm.b(loaded);
            asm.bind(larger);
        }
        asm.scalar_displaced(true, QUAD, DATA, S1, 0);
        asm.bind(loaded);
    }

    /// Move or store `block` in the order of the guest's other accesses.
    fn emit_ordered_block(&mut self, step: u8, block: Block) {
        self.emit_lowest_addresses(step, block);
        let is_ordered = matches!(
            self.options.tso,
            ResolvedTsoStrategy::Relaxed | ResolvedTsoStrategy::HardwareAppleTso
        );
        if !is_ordered {
            self.asm.dmb_ish();
        }
        self.emit_block_accesses(block);
        if !is_ordered {
            self.asm.dmb_ish();
        }
    }

    /// Turn the host addresses of the first element into those of the lowest one.
    fn emit_lowest_addresses(&mut self, step: u8, block: Block) {
        let asm = &mut self.asm;
        let is_upwards = asm.label();
        asm.tbz_near(step, 63, is_upwards);
        let encoded = asm.try_addsub_imm(true, true, false, S0, block.bytes, 1 << block.size);
        debug_assert!(encoded);
        for host in block.source.into_iter().chain([block.destination]) {
            asm.sub(true, host, host, S0);
        }
        asm.bind(is_upwards);
    }

    /// Move or store the bytes of `block`. All loads of a step, and those of the
    /// last bytes, precede the stores that can overwrite their operands.
    fn emit_block_accesses(&mut self, block: Block) {
        let Block {
            source,
            destination,
            bytes,
            size,
        } = block;
        let asm = &mut self.asm;
        let done = asm.label();
        let short = asm.label();

        if let Some(source) = source {
            asm.add(true, S1, source, bytes);
        }
        asm.add(true, S2, destination, bytes);
        asm.lsr_imm(true, S0, bytes, STEP.trailing_zeros());
        asm.cbz(true, S0, short);

        // The last 64 bytes overlap the last complete step.
        let last = if source.is_some() {
            asm.pair_q(true, [DATA + 4, DATA + 5], S1, -64);
            asm.pair_q(true, [DATA + 6, DATA + 7], S1, -32);
            [[DATA + 4, DATA + 5], [DATA + 6, DATA + 7]]
        } else {
            [[DATA; 2]; 2]
        };
        let step = asm.label();
        let end = asm.label();
        let encoded = asm.try_addsub_imm(true, true, false, S0, bytes, 1);
        debug_assert!(encoded);
        asm.lsr_imm(true, S0, S0, STEP.trailing_zeros());
        asm.cbz(true, S0, end);
        asm.bind(step);
        let mut data = [[DATA; 2]; 2];
        if let Some(source) = source {
            data = [[DATA, DATA + 1], [DATA + 2, DATA + 3]];
            asm.pair_q(true, data[0], source, 0);
            asm.pair_q(true, data[1], source, 32);
        }
        asm.pair_q(false, data[0], destination, 0);
        asm.pair_q(false, data[1], destination, 32);
        for pointer in source.into_iter().chain([destination]) {
            let encoded = asm.try_addsub_imm(true, false, false, pointer, pointer, STEP);
            debug_assert!(encoded);
        }
        let encoded = asm.try_addsub_imm(true, true, false, S0, S0, 1);
        debug_assert!(encoded);
        asm.cbnz(true, S0, step);
        asm.bind(end);
        asm.pair_q(false, last[0], S2, -64);
        asm.pair_q(false, last[1], S2, -32);
        asm.b(done);

        // Two operands of half the size class, which overlap if the block is not
        // a power of two.
        asm.bind(short);
        let smaller = asm.label();
        asm.tbz_near(bytes, 5, smaller);
        if let Some(source) = source {
            asm.pair_q(true, [DATA, DATA + 1], source, 0);
            asm.pair_q(true, [DATA + 2, DATA + 3], S1, -32);
            asm.pair_q(false, [DATA, DATA + 1], destination, 0);
            asm.pair_q(false, [DATA + 2, DATA + 3], S2, -32);
        } else {
            asm.pair_q(false, [DATA; 2], destination, 0);
            asm.pair_q(false, [DATA; 2], S2, -32);
        }
        asm.b(done);
        asm.bind(smaller);

        for class in (size + 1..=QUAD).rev() {
            let smaller = asm.label();
            asm.tbz_near(bytes, class, smaller);
            let width = -(1i64 << class);
            let mut second = DATA;
            if let Some(source) = source {
                second = DATA + 1;
                asm.scalar_displaced(true, class, DATA, source, 0);
                asm.scalar_displaced(true, class, second, S1, width);
            }
            asm.scalar_displaced(false, class, DATA, destination, 0);
            asm.scalar_displaced(false, class, second, S2, width);
            asm.b(done);
            asm.bind(smaller);
        }
        // One element.
        if let Some(source) = source {
            asm.scalar_displaced(true, size, DATA, source, 0);
        }
        asm.scalar_displaced(false, size, DATA, destination, 0);
        asm.bind(done);
    }
}

/// Instructions for the size and the data registers of a block.
impl super::asm::Asm {
    /// Set `rd` to the smaller one of `rd` and `rn`, which are positive as signed
    /// numbers, without changing the flags.
    pub(super) fn minimum(&mut self, rd: u8, rn: u8, rest: u8) {
        self.sub(true, rest, rn, rd);
        self.logic(true, Logic::And, false, rest, rest, rest, Shift::Asr, 63);
        self.add(true, rd, rd, rest);
    }

    /// Fill the 128 bits of a vector register with copies of the low
    /// `8 << size` bits of `rn`.
    pub(super) fn dup(&mut self, rd: u8, rn: u8, size: u32) {
        let element = 1 << size;
        self.word(0x4e00_0c00 | (element << 16) | (u32::from(rn) << 5) | u32::from(rd));
    }

    /// Fill the 128 bits of a vector register with copies of the `1 << size`
    /// bytes at `rn`.
    fn load_copies(&mut self, size: u32, rt: u8, rn: u8) {
        self.word(0x4d40_c000 | (size << 10) | (u32::from(rn) << 5) | u32::from(rt));
    }

    /// Load or store two 128-bit registers. The displacement is a multiple of 16.
    fn pair_q(&mut self, load: bool, [rt, rt2]: [u8; 2], rn: u8, displacement: i64) {
        debug_assert!(displacement % 16 == 0 && (-1024..1024).contains(&displacement));
        self.word(
            0xad00_0000
                | (u32::from(load) << 22)
                | ((displacement >> 4) as u32 & 0x7f) << 15
                | (u32::from(rt2) << 10)
                | (u32::from(rn) << 5)
                | u32::from(rt),
        );
    }

    /// Load or store the low `1 << size` bytes of a vector register.
    fn scalar_displaced(&mut self, load: bool, size: u32, rt: u8, rn: u8, displacement: i64) {
        debug_assert!(size <= QUAD && (-256..256).contains(&displacement));
        // The size of a 128-bit register is in bit 23.
        let quad = u32::from(size == QUAD);
        self.word(
            0x3c00_0000
                | ((size & 3) << 30)
                | (quad << 23)
                | (u32::from(load) << 22)
                | ((displacement as u32 & 0x1ff) << 12)
                | (u32::from(rn) << 5)
                | u32::from(rt),
        );
    }
}
