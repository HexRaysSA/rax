//! Integer comparisons, which set a predicate and the condition flags.

use super::builder::*;
use super::*;

const SIGNED_DOUBLEWORDS: u32 = CMGT | 3 << 22;
const UNSIGNED_DOUBLEWORDS: u32 = CMHI | 3 << 22;

/// A comparison of two elements, or the opposite of one.
#[derive(Clone, Copy)]
struct Comparison {
    /// `CMEQ`, `CMGE`, `CMGT`, `CMHS` or `CMHI`.
    opcode: u32,
    /// Compare the second operand with the first one.
    swapped: bool,
    inverted: bool,
}

impl Comparison {
    fn new(opcode: u32) -> Self {
        Self {
            opcode,
            swapped: false,
            inverted: false,
        }
    }

    fn swapped(self) -> Self {
        Self {
            swapped: true,
            ..self
        }
    }

    fn inverted(self) -> Self {
        Self {
            inverted: true,
            ..self
        }
    }
}

impl Builder {
    /// The comparisons of major opcodes 0x24 and 0x25.
    pub(super) fn integer_comparison(&mut self) -> Option<()> {
        let size = self.size();
        let zn = self.zn();
        let strict = self.field(4, 1) != 0;
        let kind = self.field(13, 3);
        let not_equal = |comparison: Comparison| {
            if strict {
                comparison.inverted()
            } else {
                comparison
            }
        };
        if self.word >> 24 == 0x25 {
            // A signed immediate.
            if self.field(21, 1) != 0 || kind & 0b010 != 0 {
                return None;
            }
            let comparison = match (kind, strict) {
                (0b000, false) => Comparison::new(CMGE),
                (0b000, true) => Comparison::new(CMGT),
                (0b001, false) => Comparison::new(CMGT).swapped(),
                (0b001, true) => Comparison::new(CMGE).swapped(),
                (0b100, _) => not_equal(Comparison::new(CMEQ)),
                _ => return None,
            };
            let immediate = (self.zm() << 27) as i32 >> 27;
            let constant = self.constant(splat(size, i64::from(immediate) as u64));
            self.compare(size, comparison, zn, constant);
            return Some(());
        }
        if self.field(21, 1) != 0 {
            let comparison = match (self.field(13, 1) != 0, strict) {
                (false, false) => Comparison::new(CMHS),
                (false, true) => Comparison::new(CMHI),
                (true, false) => Comparison::new(CMHI).swapped(),
                (true, true) => Comparison::new(CMHS).swapped(),
            };
            let constant = self.constant(splat(size, u64::from(self.field(14, 7))));
            self.compare(size, comparison, zn, constant);
            return Some(());
        }

        let greater = if strict { CMGT } else { CMGE };
        let higher = if strict { CMHI } else { CMHS };
        let zm = self.zm();
        match kind {
            0b000 => self.compare(size, Comparison::new(higher), zn, zm),
            0b100 => self.compare(size, Comparison::new(greater), zn, zm),
            0b101 => self.compare(size, not_equal(Comparison::new(CMEQ)), zn, zm),
            _ => {
                let comparison = match (kind, strict) {
                    (0b001, _) => not_equal(Comparison::new(CMEQ)),
                    (0b010, _) => Comparison::new(greater),
                    (0b110, _) => Comparison::new(higher),
                    // Less is the opposite of greater or equal.
                    (0b011, false) => Comparison::new(CMGE).inverted(),
                    (0b011, true) => Comparison::new(CMGT).inverted(),
                    (_, false) => Comparison::new(CMHS).inverted(),
                    (_, true) => Comparison::new(CMHI).inverted(),
                };
                self.compare_with_doublewords(size, comparison);
            }
        }
        Some(())
    }

    fn compare(&mut self, size: u32, comparison: Comparison, a: u32, b: u32) {
        let (first, second) = if comparison.swapped { (b, a) } else { (a, b) };
        let results = self.binary(comparison.opcode | size << 22, first, second);
        self.finish_comparison(size, results, comparison.inverted);
    }

    fn finish_comparison(&mut self, size: u32, results: u32, inverted: bool) {
        self.set_predicate(size, results, self.pg(), inverted);
        self.set_flags(size);
    }

    /// Compare each element with the doubleword of Zm at its position.
    ///
    /// The doublewords are limited to the range of the elements. Where that
    /// changes one, the comparison can give another result, which is corrected.
    fn compare_with_doublewords(&mut self, size: u32, comparison: Comparison) {
        let (zn, zm) = (self.zn(), self.zm());
        let bits = 8 << size;
        let unsigned = matches!(comparison.opcode, CMHS | CMHI);
        let largest = u64::MAX >> (if unsigned { 64 } else { 65 } - bits);
        let limit = self.constant(splat(3, largest));
        let beyond = if unsigned {
            UNSIGNED_DOUBLEWORDS
        } else {
            SIGNED_DOUBLEWORDS
        };
        // Where the doubleword is larger or smaller than all elements.
        let above = self.binary(beyond, zm, limit);
        let limited = self.copied(zm);
        self.three(BIT, limited, limit, above);
        let below = (!unsigned).then(|| {
            let limit = self.constant(splat(3, !largest));
            let below = self.binary(beyond, limit, zm);
            self.three(BIT, limited, limit, below);
            below
        });
        for size in size..3 {
            self.three(TRN1 | size << 22, limited, limited, limited);
        }

        let results = limited;
        self.three(comparison.opcode | size << 22, results, zn, limited);
        match (comparison.opcode, below) {
            (CMEQ, Some(below)) => {
                self.three(BIC, results, results, above);
                self.three(BIC, results, results, below);
            }
            (CMGE | CMHS, _) => self.three(BIC, results, results, above),
            (CMGT, Some(below)) => self.three(ORR, results, results, below),
            // No element is higher than the largest one.
            _ => {}
        }
        self.finish_comparison(size, results, comparison.inverted);
    }
}
