//! Comparisons of each element with all others: `MATCH`, `NMATCH`, `HISTCNT` and
//! `HISTSEG`.

use super::builder::*;
use super::*;

impl Builder {
    /// Compare the elements of Zn with all of Zm, and combine the results, all
    /// ones or zeros, with the instruction `combine`.
    fn compare_with_all(&mut self, size: u32, combine: u32) -> u32 {
        let sized = size << 22;
        let (zn, zm) = (self.zn(), self.zm());
        let results = self.binary(CMEQ | sized, zn, zm);
        let rotated = self.temporary();
        for index in 1..16 >> size {
            self.extract(rotated, zm, zm, index << size);
            self.three(CMEQ | sized, rotated, rotated, zn);
            self.three(combine, results, results, rotated);
        }
        results
    }

    /// `MATCH` and `NMATCH`.
    pub(super) fn character_match(&mut self) -> Option<()> {
        let size = self.size();
        if size > 1 {
            return None;
        }
        let inverted = self.field(4, 1) != 0;
        let results = self.compare_with_all(size, ORR);
        self.set_predicate(size, results, self.pg(), inverted);
        self.set_flags(size);
        Some(())
    }

    /// `HISTSEG`: the number of equal bytes.
    pub(super) fn segment_histogram(&mut self) -> Option<()> {
        if self.size() != 0 || self.field(10, 3) != 0 {
            return None;
        }
        // Each result is minus one if the bytes are equal.
        let sum = self.compare_with_all(0, ADD);
        self.two(NEG, self.zd(), sum);
        Some(())
    }

    /// `HISTCNT`: the number of active elements up to the same one that are equal
    /// to it.
    pub(super) fn histogram(&mut self) -> Option<()> {
        let size = self.size();
        if size < 2 {
            return None;
        }
        let sized = size << 22;
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        let mask = self.mask(size);
        let sum = self.binary(CMEQ | sized, zn, zm);
        let zero = self.constant(0);
        let elements = self.temporary();
        let active = self.temporary();
        for index in 1..16 >> size {
            let offset = 16 - (index << size);
            self.extract(elements, zero, zm, offset);
            self.extract(active, zero, mask, offset);
            self.three(CMEQ | sized, elements, elements, zn);
            self.three(AND, elements, elements, active);
            self.three(ADD | sized, sum, sum, elements);
        }
        self.three(AND, sum, sum, mask);
        self.two(NEG | sized, zd, sum);
        Some(())
    }
}
