//! The tiles of ZA for a streaming vector length of 128 bits.
//!
//! A row is a field of the CPU with the size of a vector register. The rows of tile
//! `n` of words are `n`, `n + 4`, `n + 8` and `n + 12`.

use std::mem::offset_of;

use super::builder::*;
use super::*;
use rax_smir::ir::ops::{ArmCpuField, ArmStep};

/// Rows of ZA.
const ROWS: u32 = 16;

fn row_field(row: u32) -> ArmCpuField {
    ArmCpuField {
        offset: offset_of!(AArch64Cpu, za) as u32 + 16 * row,
        bytes: 16,
    }
}

/// What a change of PSTATE.SM or PSTATE.ZA clears.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct Cleared {
    /// The vector registers. FPSR then has the value in `status`.
    pub(in super::super) vectors: bool,
    pub(in super::super) tiles: bool,
}

/// The operation that clears vector registers and ZA for the instruction `word`.
pub(in super::super) fn cleared_registers(
    word: u32,
    cleared: Cleared,
    status: u32,
) -> Option<OpKind> {
    const MSR_FPSR: u32 = 0xd51b_4420;

    let mut builder = Builder::new(word);
    let zero = if cleared.vectors {
        for register in 0..32 {
            builder.constant_in(register, 0);
        }
        0
    } else {
        builder.constant(0)
    };
    if cleared.tiles {
        builder.store_rows(zero, 0..ROWS);
    }
    if cleared.vectors {
        builder.immediate(G0, status.into());
        builder.general(MSR_FPSR | G0, RD);
    }
    sequence_operation(builder)
}

/// The operation for `ZERO` of ZA tiles or for an outer product of bytes, while both
/// PSTATE.ZA and the mode permit it.
pub(in super::super) fn tile_operation(word: u32) -> Option<OpKind> {
    let mut builder = Builder::new(word);
    if word >> 24 == 0xc0 {
        let zero = builder.constant(0);
        // Each bit of the mask stands for a tile of doublewords, which has two rows.
        builder.store_rows(zero, (0..ROWS).filter(|row| word >> (row % 8) & 1 != 0));
    } else {
        builder.outer_product();
    }
    sequence_operation(builder)
}

impl Builder {
    fn store_rows(&mut self, register: u32, rows: impl Iterator<Item = u32>) {
        for row in rows {
            self.step(ArmStep::StoreVector {
                vector: register as u8,
                field: row_field(row),
            });
        }
    }

    /// Add the outer product of two vectors, whose elements are groups of four
    /// bytes, to a tile of words, or subtract it. An inactive byte is zero.
    fn outer_product(&mut self) {
        const SDOT: u32 = 0x4e80_9400;
        const UDOT: u32 = 0x6e80_9400;
        /// The bytes of the second operand are unsigned, those of the third signed.
        const USDOT: u32 = 0x4e80_9c00;
        const WORDS: u32 = 2;

        let tile = self.field(0, 2);
        let subtracts = self.field(4, 1) != 0;
        let [left, right] = [(self.zn(), self.pg()), (self.zm(), self.field(13, 3))].map(
            |(register, predicate)| {
                let active = self.mask_of(predicate, 0);
                self.three(AND, active, register, active);
                active
            },
        );
        let is_unsigned = (self.field(24, 1) != 0, self.field(21, 1) != 0);
        let rows = [0, 1, 2, 3].map(|group| {
            // One group of the first vector and all groups of the second one.
            let group_of_left = self.duplicate(WORDS, left, group);
            let (opcode, first, second) = match is_unsigned {
                (false, false) => (SDOT, group_of_left, right),
                (true, true) => (UDOT, group_of_left, right),
                (true, false) => (USDOT, group_of_left, right),
                (false, true) => (USDOT, right, group_of_left),
            };
            let field = row_field(4 * group + tile);
            let old = group_of_left;
            let sum = if subtracts {
                let sum = self.constant(0);
                self.accumulate(opcode, sum, first, second);
                self.load_row(old, field);
                self.three(SUB | WORDS << 22, sum, old, sum);
                sum
            } else {
                let sum = self.temporary();
                self.load_row(sum, field);
                self.accumulate(opcode, sum, first, second);
                sum
            };
            (sum, field)
        });
        // An x86-64 host may have to give up before any row has changed.
        for (row, field) in rows {
            self.step(ArmStep::StoreVector {
                vector: row as u8,
                field,
            });
        }
    }

    fn load_row(&mut self, register: u32, field: ArmCpuField) {
        self.step(ArmStep::LoadVector {
            vector: register as u8,
            field,
        });
    }
}
