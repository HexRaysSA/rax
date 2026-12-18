//! Ordered comparisons, classification, and extrema for raw floating-point bits.

use super::round::Format;
use super::{FpStatus, USR_FPINVF};
use std::cmp::Ordering;

impl Format {
    pub fn classify(self, raw: u64, mask: u64) -> u64 {
        let abs = self.magnitude(raw);
        let class = if abs == 0 {
            0
        } else if abs > self.inf {
            4
        } else if abs == self.inf {
            3
        } else if abs < (1u64 << self.fraction) {
            2
        } else {
            1
        };
        if mask & (1 << class) != 0 { 0xff } else { 0 }
    }

    pub fn compare(self, a: u64, b: u64, status: &mut FpStatus) -> Option<Ordering> {
        let x = self.magnitude(a);
        let y = self.magnitude(b);
        if x > self.inf || y > self.inf {
            if self.signaling(a) || self.signaling(b) {
                status.flags |= USR_FPINVF;
            }
            return None;
        }
        let order = match (a & self.sign != 0, b & self.sign != 0) {
            _ if x == 0 && y == 0 => Ordering::Equal,
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (true, true) => y.cmp(&x),
            (false, false) => x.cmp(&y),
        };
        Some(order)
    }

    pub fn minmax(self, a: u64, b: u64, minimum: bool, status: &mut FpStatus) -> u64 {
        match self.compare(a, b, status) {
            None if self.magnitude(a) <= self.inf => a,
            None if self.magnitude(b) <= self.inf => b,
            None => self.nan(),
            // The encodings of equal values differ only for signed zeros.
            Some(Ordering::Equal) => {
                if minimum {
                    a | b
                } else {
                    a & b
                }
            }
            Some(order) if order.is_lt() == minimum => a,
            Some(_) => b,
        }
    }
}
