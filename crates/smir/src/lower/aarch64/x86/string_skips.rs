//! REP LODS, and REPE and REPNE CMPS and SCAS, in blocks.
//!
//! These strings only read. A block skips elements for which the code of one element
//! would do nothing but advance the registers, and leaves the next element to that
//! code, which follows and sets the flags or loads the accumulator:
//!
//! - LODS replaces the accumulator with each element, so only the last one counts.
//! - CMPS and SCAS compare 16 bytes at a time and stop in front of the element that ends
//!   the string.
//!
//! The elements of a block are in pages of the fast TLB, so none of them can fault. A
//! block ends at the end of a page. It never has the last element of the count. The bytes
//! behind the elements of a short block are read as well if they are in the same page,
//! and do not count.
//!
//! The processors of the guest order the loads of the elements. The host does not order
//! the parts of a block, not even with TSO in hardware. A comparison could see a later
//! element as it was before a change of another processor, and an earlier one as it was
//! after it, so it has blocks only if the guest has one processor.

use crate::ir::ops::{X86RepMode, X86StringKind};
use crate::lower::LowerError;

use super::asm::{Asm, Label};
use super::string::StringOperands;
use super::string_blocks::PAGE_OFFSET_BITS;
use super::{RegionEmitter, ResolvedTsoStrategy, S0, S1, S2};

/// log2 of the bytes that a comparison handles at once.
const CHUNK_BITS: u32 = 4;
const CHUNK: u64 = 1 << CHUNK_BITS;

/// log2 of the smallest count with blocks. The code for one element is faster for
/// others.
pub(super) const SHORTEST_BITS: u32 = 3;

/// Vector registers for the operands of a comparison. All of them are scratch.
const LEFT: u8 = 16;
const RIGHT: u8 = 17;
const ACCUMULATOR: u8 = 18;

impl RegionEmitter<'_> {
    /// Whether [`Self::emit_skipped_elements`] has code for a repeated string.
    pub(super) fn skips_elements(&self, operands: &StringOperands) -> bool {
        match operands.kind {
            X86StringKind::Lods => true,
            X86StringKind::Cmps | X86StringKind::Scas => {
                self.options.tso == ResolvedTsoStrategy::Relaxed
            }
            X86StringKind::Movs | X86StringKind::Stos => false,
        }
    }

    /// Skip elements of a string with at least one element left. The code for one
    /// element, which has to follow, begins at `element`.
    pub(super) fn emit_skipped_elements(
        &mut self,
        operands: &StringOperands,
        rep: X86RepMode,
        element: Label,
    ) -> Result<(), LowerError> {
        let size = operands.size;
        let compares = operands.compares();
        let bytes = self.alloc_temp()?;
        if compares {
            self.asm.tbnz_near(operands.step, 63, element);
        }

        let mode32 = self.options.mode32;
        let source = operands.reads_source().then(|| {
            let address = operands.source_address(mode32);
            (self.emit_address(&address, operands.first), operands.first)
        });
        let destination = operands.uses_destination().then(|| {
            let address = operands.destination_address(mode32);
            let linear = self.emit_address(&address, operands.second);
            (linear, operands.second)
        });
        let linear = [source, destination].map(|operand| operand.map(|(linear, _)| linear));
        self.emit_block_size(operands, bytes, linear, element);
        // One element is left to the code behind the block. The size is negative for a
        // count of 2^63 elements.
        self.asm.subtract(bytes, bytes, 1 << size);
        self.asm.tbnz_near(bytes, 63, element);
        self.asm.cbz(true, bytes, element);
        if compares {
            let is_long = self.asm.label();
            self.asm.lsr_imm(true, S0, bytes, CHUNK_BITS);
            self.asm.cbnz(true, S0, is_long);
            for linear in linear.into_iter().flatten() {
                self.asm.branch_if_chunk_crosses(linear, element);
            }
            self.asm.bind(is_long);
        }
        for (linear, host) in [source, destination].into_iter().flatten() {
            self.emit_entry(linear, false, S2);
            self.emit_page_test(linear, 1, element);
            if compares {
                self.asm.add(true, host, S2, linear);
            }
        }
        if compares {
            if operands.kind == X86StringKind::Scas {
                let value = self.read(operands.accumulator, S0)?;
                self.asm.dup(ACCUMULATOR, value, size);
            }
            self.emit_compared_chunks(operands, rep, bytes);
        }
        self.emit_block_advance(operands, bytes);
        self.free_temp(bytes);
        Ok(())
    }

    /// Replace the size of a block in `bytes` with the number of bytes in front of the
    /// element that ends the string, if the block has it. The last chunk of a block
    /// overlaps the one in front of it unless the size is a multiple. A block of less
    /// than one chunk has readable bytes behind it.
    fn emit_compared_chunks(&mut self, operands: &StringOperands, rep: X86RepMode, bytes: u8) {
        let source = operands.reads_source().then_some(operands.first);
        let destination = operands.second;
        let until_equal = rep == X86RepMode::Repne;
        let (size, asm) = (operands.size, &mut self.asm);
        let left = if source.is_some() { LEFT } else { ACCUMULATOR };
        let load = |asm: &mut Asm, advances: bool| {
            if let Some(source) = source {
                asm.load_chunk(LEFT, source, advances);
            }
            asm.load_chunk(RIGHT, destination, advances);
        };
        let short = asm.label();
        let step = asm.label();
        let found = asm.label();
        let is_located = asm.label();
        let done = asm.label();

        asm.lsr_imm(true, S0, bytes, CHUNK_BITS);
        asm.cbz(true, S0, short);
        asm.bind(step);
        load(asm, true);
        asm.subtract(S0, S0, 1);
        asm.compare_chunks(S2, [left, RIGHT], size, until_equal);
        asm.cbnz(true, S2, found);
        asm.cbnz(true, S0, step);

        asm.ubfx(true, S1, bytes, 0, CHUNK_BITS);
        asm.cbz(true, S1, done);
        asm.subtract(S1, S1, CHUNK);
        for operand in source.into_iter().chain([destination]) {
            asm.add(true, operand, operand, S1);
        }
        load(asm, false);
        asm.compare_chunks(S2, [left, RIGHT], size, until_equal);
        asm.cbz(true, S2, done);
        asm.subtract(bytes, bytes, CHUNK);
        asm.b(is_located);

        asm.bind(short);
        load(asm, false);
        asm.compare_chunks(S2, [left, RIGHT], size, until_equal);
        asm.cbz(true, S2, done);
        asm.count_trailing_zeros(S2, S2);
        asm.lsr_imm(true, S2, S2, MASK_BITS.trailing_zeros());
        asm.minimum(bytes, S2, S0);
        asm.b(done);

        // Chunks in front of the one with the element.
        asm.bind(found);
        asm.lsr_imm(true, bytes, bytes, CHUNK_BITS);
        asm.sub(true, bytes, bytes, S0);
        asm.subtract(bytes, bytes, 1);
        asm.lsl_imm(true, bytes, bytes, CHUNK_BITS);
        asm.bind(is_located);
        asm.count_trailing_zeros(S2, S2);
        asm.lsr_imm(true, S2, S2, MASK_BITS.trailing_zeros());
        asm.add(true, bytes, bytes, S2);
        asm.bind(done);
    }
}

/// Bits that [`Asm::compare_chunks`] has for each byte.
const MASK_BITS: u32 = 4;

/// Instructions for the comparisons.
impl Asm {
    fn subtract(&mut self, rd: u8, rn: u8, value: u64) {
        let encoded = self.try_addsub_imm(true, true, false, rd, rn, value);
        debug_assert!(encoded);
    }

    /// Branch to `target` if the 16 bytes at a linear address are in two pages.
    fn branch_if_chunk_crosses(&mut self, linear: u8, target: Label) {
        let encoded = self.try_addsub_imm(true, false, false, S0, linear, CHUNK - 1);
        debug_assert!(encoded);
        self.eor(true, S0, S0, linear);
        self.tbnz_near(S0, PAGE_OFFSET_BITS, target);
    }

    /// Load 16 bytes at `rn`, and advance `rn` behind them if `advances` is set.
    fn load_chunk(&mut self, rt: u8, rn: u8, advances: bool) {
        const LDR_Q: u32 = 0x3dc0_0000;
        const LDR_Q_POST_INDEX: u32 = 0x3cc0_0400;
        let word = if advances {
            LDR_Q_POST_INDEX | (CHUNK as u32) << 12
        } else {
            LDR_Q
        };
        self.word(word | (u32::from(rn) << 5) | u32::from(rt));
    }

    /// Set `rd` to [`MASK_BITS`] bits for each byte of two vectors: ones for the elements
    /// that are equal if `until_equal` is set, or else for the others. Changes [`LEFT`].
    fn compare_chunks(&mut self, rd: u8, [left, right]: [u8; 2], size: u32, until_equal: bool) {
        const CMEQ: u32 = 0x6e20_8c00;
        const SHRN_BY_4: u32 = 0x0f0c_8400;
        const FMOV_TO_X: u32 = 0x9e66_0000;
        let result = u32::from(LEFT);
        let sources = (u32::from(right) << 16) | (u32::from(left) << 5);
        self.word(CMEQ | (size << 22) | sources | result);
        self.word(SHRN_BY_4 | (result << 5) | result);
        self.word(FMOV_TO_X | (result << 5) | u32::from(rd));
        if !until_equal {
            self.mvn(true, rd, rd);
        }
    }

    fn count_trailing_zeros(&mut self, rd: u8, rn: u8) {
        const RBIT: u32 = 0;
        const CLZ: u32 = 4;
        self.dp1(true, RBIT, rd, rn);
        self.dp1(true, CLZ, rd, rd);
    }
}
