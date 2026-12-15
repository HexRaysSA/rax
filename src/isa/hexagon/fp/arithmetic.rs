//! Exact addition, fused single-precision operations, and double-precision
//! partial-product assembly. V68 PRM pp. 529–532.

use super::round::{DOUBLE, Finite, Format, SINGLE};
use super::{FpStatus, HexDfOp, USR_FPINPF, USR_FPINVF, USR_FPUNFF};

impl Format {
    pub fn add(self, a: u64, b: u64, subtract: bool, status: &mut FpStatus) -> u64 {
        let b = b ^ self.sign_bit(subtract);
        let x = self.magnitude(a);
        let y = self.magnitude(b);
        if x > self.inf || y > self.inf {
            if self.signaling(a) || self.signaling(b) {
                status.flags |= USR_FPINVF;
            }
            return self.nan();
        }
        if x == self.inf || y == self.inf {
            if x == y && a != b {
                status.flags |= USR_FPINVF;
                return self.nan();
            }
            return if x == self.inf { a } else { b };
        }
        let left = self.finite(a);
        let right = self.finite(b);
        let (sum, sticky) = left.add(right);
        if sum.significand == 0 && !sticky {
            return self.zero_sum(left.negative, right.negative, status);
        }
        self.round(sum, sticky, status)
    }
}

impl FpStatus {
    /// Retain the full 48-bit product through alignment and cancellation.
    /// A missing accumulator denotes a multiply, preserving the product's
    /// signed zero without an implicit addition of positive zero.
    fn product(&mut self, a: u32, b: u32, acc: Option<u32>, subtract: bool, scale: i32) -> u32 {
        let a = u64::from(a) ^ SINGLE.sign_bit(subtract);
        let b = u64::from(b);
        let c = u64::from(acc.unwrap_or(0));
        let [x, y, z] = [a, b, c].map(|v| SINGLE.magnitude(v));
        let invalid = (x == SINGLE.inf && y == 0) || (y == SINGLE.inf && x == 0);
        if invalid || x > SINGLE.inf || y > SINGLE.inf || z > SINGLE.inf {
            if invalid || [a, b, c].into_iter().any(|v| SINGLE.signaling(v)) {
                self.flags |= USR_FPINVF;
            }
            return u32::MAX;
        }
        let negative = (a ^ b) & SINGLE.sign != 0;
        if x == SINGLE.inf || y == SINGLE.inf {
            if z == SINGLE.inf && negative != (c & SINGLE.sign != 0) {
                self.flags |= USR_FPINVF;
                return u32::MAX;
            }
            return (SINGLE.sign_bit(negative) | SINGLE.inf) as u32;
        }
        if z == SINGLE.inf {
            return c as u32;
        }

        let left = SINGLE.finite(a);
        let right = SINGLE.finite(b);
        let product = Finite {
            negative,
            significand: left.significand * right.significand,
            exponent: left.exponent + right.exponent,
        };
        let Some(_) = acc else {
            return SINGLE.round(product, false, self) as u32;
        };
        let addend = SINGLE.finite(c);
        let (mut value, sticky) = product.add(addend);
        if value.significand == 0 && !sticky {
            return SINGLE.zero_sum(negative, addend.negative, self) as u32;
        }
        value.exponent += scale;
        SINGLE.round(value, sticky, self) as u32
    }

    pub(super) fn multiply(&mut self, a: u32, b: u32) -> u32 {
        self.product(a, b, None, false, 0)
    }

    pub(crate) fn fused(&mut self, a: u32, b: u32, acc: u32, subtract: bool, lib: bool) -> u32 {
        if !lib {
            return self.product(a, b, Some(acc), subtract, 0);
        }
        // Library calls force nearest-even and discard all new exceptions.
        let result = Self::new(0).product(a, b, Some(acc), subtract, 0);
        let [x, y, z] = [a, b, acc].map(|v| SINGLE.magnitude(u64::from(v)));
        if x > SINGLE.inf || y > SINGLE.inf || z > SINGLE.inf {
            return result;
        }
        if z == 0 && true_zero_product(x, y) {
            return acc;
        }
        let opposite = ((a ^ b ^ acc) >> 31 != 0) ^ subtract;
        if z == SINGLE.inf && (x == SINGLE.inf || y == SINGLE.inf) && x != 0 && y != 0 && opposite {
            return 0;
        }
        if x < SINGLE.inf
            && y < SINGLE.inf
            && z < SINGLE.inf
            && SINGLE.magnitude(u64::from(result)) == SINGLE.inf
        {
            return result - 1;
        }
        result
    }

    pub(crate) fn scaled_fma(&mut self, a: u32, b: u32, acc: u32, scale: u8) -> u32 {
        let [x, y, z] = [a, b, acc].map(|v| SINGLE.magnitude(u64::from(v)));
        if z == 0 && true_zero_product(x, y) {
            return acc;
        }
        self.product(a, b, Some(acc), false, i32::from(scale as i8))
    }

    pub(crate) fn double_product(&mut self, op: HexDfOp, a: u64, b: u64, acc: u64) -> u64 {
        let x = DOUBLE.magnitude(a);
        let y = DOUBLE.magnitude(b);
        let subnormal = |v: u64| v != 0 && v < (1u64 << 52);
        if op == HexDfOp::DfMpyFix {
            // The denormal fixup rescales complementary operands by ±52.
            let large = |v: u64| v >> 52 >= 512 && v < DOUBLE.inf;
            let adjustment = if subnormal(x) && large(y) {
                52
            } else if subnormal(y) && large(x) {
                -52
            } else {
                return a;
            };
            let mut scaled = DOUBLE.finite(a);
            scaled.exponent += adjustment;
            return DOUBLE.round(scaled, false, self);
        }

        let sign = (a ^ b) & DOUBLE.sign;
        if x > DOUBLE.inf || y > DOUBLE.inf {
            if DOUBLE.signaling(a) || DOUBLE.signaling(b) {
                self.flags |= USR_FPINVF;
            }
            return u64::MAX;
        }
        if x == DOUBLE.inf || y == DOUBLE.inf {
            if x == 0 || y == 0 {
                self.flags |= USR_FPINVF;
                return u64::MAX;
            }
            return sign | DOUBLE.inf;
        }
        if x == 0 || y == 0 {
            return sign;
        }
        if subnormal(x) || subnormal(y) {
            // Without the separate dfmpyfix rescaling step, a nonzero
            // subnormal operand contributes only a signed sticky residual.
            // Directed rounding away from zero keeps one unit of 2^-1074.
            self.flags |= USR_FPUNFF | USR_FPINPF;
            return sign | u64::from(self.mode.outward(sign != 0));
        }

        // Products have 106 bits. The partial-product pair's low bit lies
        // 31 positions above the product's low bit. Keep both until rounding.
        let left = DOUBLE.finite(a & 0xffff_ffff_0000_0000);
        let right = DOUBLE.finite(b & 0xffff_ffff_0000_0000);
        let combined = Finite {
            negative: sign != 0,
            significand: left.significand * right.significand + (u128::from(acc) << 31),
            exponent: left.exponent + right.exponent,
        };
        DOUBLE.round(combined, false, self)
    }
}

fn true_zero_product(x: u64, y: u64) -> bool {
    (x == 0 && y < SINGLE.inf) || (y == 0 && x < SINGLE.inf)
}
