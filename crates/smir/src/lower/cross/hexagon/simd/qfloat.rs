//! QFloat arithmetic of a kernel in integer lanes of the width of a number.
//! A QFloat number is an odd signed significand above its exponent field, so
//! no host rounds to it.
//!
//! A value is counted in units of the last place of the significand. It has
//! `guard` more bits below, and the lowest one is also set if any lower bits
//! were lost. All thresholds of the rounding are multiples of half a unit, so
//! such a value rounds like the exact one.
use super::{Kernel, Shift, V};
use crate::ir::ops::{HvxBinary, HvxQFloat, HvxQInputs};
use rax_model_hexagon::fp::qfloat::{QF16, QF32, QFormat};

#[derive(Clone, Copy)]
struct Operand {
    /// Fewer than `fraction + 2` bits besides the sign.
    significand: V,
    /// Exponent field. It is one for a subnormal IEEE number.
    exponent: V,
    /// Mask of the negative IEEE numbers, whose significand is positive.
    negative: Option<V>,
}

/// A value has two bits above the fraction, and its double must fit in a lane.
fn guard(q: QFormat) -> u8 {
    q.exponent_bits as u8 - 3
}

/// Bits of the stored significand.
fn stored(q: QFormat) -> u64 {
    u64::MAX << q.exponent_bits
}

impl Kernel {
    pub(in super::super) fn qfloat(&mut self, op: HvxQFloat, a: V, b: V) -> V {
        let (kind, inputs, q) = op.details();
        let x = self.qfloat_operand(q, inputs == HvxQInputs::Ieee, a);
        let y = self.qfloat_operand(q, inputs != HvxQInputs::QFloat, b);
        match kind {
            HvxBinary::Multiply => self.qfloat_product(q, x, y),
            HvxBinary::Add => self.qfloat_sum(q, false, x, y),
            HvxBinary::Subtract => self.qfloat_sum(q, true, x, y),
        }
    }

    /// Binary32 QFloat products of the even and of the odd halfwords. They
    /// have fewer bits than the significand of the result.
    pub(in super::super) fn qfloat_widen(&mut self, inputs: HvxQInputs, a: V, b: V) -> [V; 2] {
        let x = self.qfloat_operand(QF16, inputs == HvxQInputs::Ieee, a);
        let y = self.qfloat_operand(QF16, inputs != HvxQInputs::QFloat, b);
        let flip = self.product_sign(x, y);
        // One more than the exponent of a product that fits.
        let exponent = self.add(16, x.exponent, y.exponent);
        let bias = self.fill(16, (QF32.bias - 2 * QF16.bias + 1) as u64);
        let exponent = self.add(16, exponent, bias);
        [false, true].map(|odd| {
            let product = self.products(16, odd, [true; 2], x.significand, y.significand);
            let sign = self.shr(32, true, product, 31);
            let top = self.shr(32, true, product, 2 * QF16.fraction as u8 + 1);
            let fits = self.equal(32, top, sign);
            let halved = self.shl(32, product, 9);
            let rest = self.and(halved, fits);
            let fraction = self.add(32, halved, rest);
            let exponent = if odd {
                self.odd(16, false, exponent)
            } else {
                self.even(16, false, exponent)
            };
            let exponent = self.add(32, exponent, fits);
            let packed = self.or(fraction, exponent);
            let Some(flip) = flip else {
                return packed;
            };
            let zero = self.is_zero(32, product);
            let packed = self.clear(packed, zero);
            let flip = if odd {
                self.odd(16, true, flip)
            } else {
                self.even(16, true, flip)
            };
            self.flip_fraction(QF32, packed, flip)
        })
    }

    fn qfloat_operand(&mut self, q: QFormat, ieee: bool, a: V) -> Operand {
        let bits = q.bits() as u8;
        if !ieee {
            let value = self.shr(bits, true, a, q.exponent_bits as u8 - 1);
            let one = self.fill(bits, 1);
            let field = self.fill(bits, q.exponent_mask().into());
            return Operand {
                significand: self.or(value, one),
                exponent: self.and(a, field),
                negative: None,
            };
        }
        // The greatest exponent field has no special meaning.
        let magnitude = self.magnitude(bits, a);
        let field = self.shr(bits, false, magnitude, q.fraction as u8);
        let subnormal = self.is_zero(bits, field);
        let below = self.fill(bits, (1 << q.fraction) - 1);
        let fraction = self.and(a, below);
        let hidden = self.fill(bits, 1 << q.fraction);
        let hidden = self.clear(hidden, subnormal);
        Operand {
            significand: self.or(fraction, hidden),
            exponent: self.sub(bits, field, subnormal),
            negative: Some(self.shr(bits, true, a, bits - 1)),
        }
    }

    fn product_sign(&mut self, x: Operand, y: Operand) -> Option<V> {
        match (x.negative, y.negative) {
            (Some(a), Some(b)) => Some(self.xor(a, b)),
            (a, b) => a.or(b),
        }
    }

    /// Complement the stored significand where the mask is set.
    fn flip_fraction(&mut self, q: QFormat, packed: V, flip: V) -> V {
        let stored = self.fill(q.bits() as u8, stored(q));
        let flip = self.and(flip, stored);
        self.xor(packed, flip)
    }

    /// Negate the lanes with a set mask.
    fn negate_where(&mut self, bits: u8, a: V, mask: V) -> V {
        let flipped = self.xor(a, mask);
        self.sub(bits, flipped, mask)
    }

    fn qfloat_product(&mut self, q: QFormat, x: Operand, y: Operand) -> V {
        let bits = q.bits() as u8;
        let count = q.fraction as u8 - guard(q);
        let [value, low] = self.shifted_products(bits, count, x.significand, y.significand);
        let flip = self.product_sign(x, y);
        let one = self.fill(bits, 1);
        let lost = if flip.is_some() {
            let below = self.fill(bits, (1 << count) - 1);
            let low = self.and(low, below);
            let exact = self.is_zero(bits, low);
            self.clear(one, exact)
        } else {
            // The product of two odd numbers is odd.
            one
        };
        let value = self.or(value, lost);
        let exponent = self.add(bits, x.exponent, y.exponent);
        let bias = self.fill(bits, q.bias as u64);
        let exponent = self.sub(bits, exponent, bias);
        let packed = self.round_to_qfloat(q, value, exponent, true);
        let Some(flip) = flip else {
            return packed;
        };
        let zero = self.is_zero(bits, value);
        let packed = self.clear(packed, zero);
        self.flip_fraction(q, packed, flip)
    }

    fn qfloat_sum(&mut self, q: QFormat, subtract: bool, x: Operand, y: Operand) -> V {
        let bits = q.bits() as u8;
        let mut values = [x.significand, y.significand];
        let mut flip = None;
        match (x.negative, y.negative) {
            (Some(first), Some(second)) => {
                let second = if subtract { self.not(second) } else { second };
                // Two negative numbers add as positive ones.
                flip = Some(self.and(first, second));
                let single = [self.clear(first, second), self.clear(second, first)];
                values = [0, 1].map(|n| self.negate_where(bits, values[n], single[n]));
            }
            (_, Some(second)) => {
                let second = if subtract { self.not(second) } else { second };
                values[1] = self.negate_where(bits, values[1], second);
            }
            _ if subtract => values[1] = self.negate(bits, values[1]),
            _ => {}
        }

        // The number with the greater exponent moves left at most until it is
        // normalized or until both exponents are equal. The other one moves
        // right by the rest of the distance.
        let first = self.greater(bits, true, x.exponent, y.exponent);
        let large = self.select(first, values[0], values[1]);
        let small = self.select(first, values[1], values[0]);
        let high = self.max(bits, true, x.exponent, y.exponent);
        let low = self.min(bits, true, x.exponent, y.exponent);
        let distance = self.sub(bits, high, low);
        let magnitude = self.abs(bits, large);
        let zeros = self.count_leading(bits, false, magnitude);
        let outside = self.fill(bits, u64::from(q.exponent_bits));
        let room = self.sub(bits, zeros, outside);
        let left = self.min(bits, true, room, distance);
        let right = self.sub(bits, distance, left);
        let large = self.shift_lanes(Shift::Left, bits, large, left);
        let large = self.shl(bits, large, guard(q));
        let small = self.shl(bits, small, guard(q));
        let small = self.shift_right_odd(bits, small, right);
        let value = self.add(bits, large, small);
        let exponent = self.sub(bits, high, left);

        let packed = self.round_to_qfloat(q, value, exponent, false);
        let zero = self.is_zero(bits, value);
        let packed = self.clear(packed, zero);
        match flip {
            Some(flip) => self.flip_fraction(q, packed, flip),
            None => packed,
        }
    }

    /// Round a value to an odd significand. Four units hold the candidates
    /// 4k + 1 and 4k + 3 with this exponent, and 4k + 2 with the next one.
    /// `product` states that the exponent can be outside of its field.
    fn round_to_qfloat(&mut self, q: QFormat, value: V, exponent: V, product: bool) -> V {
        let bits = q.bits() as u8;
        let stored = self.fill(bits, stored(q));
        let field = u64::from(q.exponent_mask());
        let sign = self.shr(bits, true, value, bits - 1);
        let top = self.shr(bits, true, value, q.fraction as u8 + 1 + guard(q));
        let fits = self.equal(bits, top, sign);
        // Half of the value with the next exponent is stored if it does not
        // fit, or if its exponent is one below the least.
        let mut whole = fits;
        if product {
            let below = self.fill(bits, u64::MAX);
            let below = self.equal(bits, exponent, below);
            whole = self.clear(fits, below);
        }
        // Double the others, so all have one more guard bit from here on.
        let rest = self.and(value, whole);
        let value = self.add(bits, value, rest);

        // `above` is set beyond 5/2 units and `next` beyond 3/2 units, or both
        // beyond 2 units if the exponent cannot change any more. A carry out
        // of the four units tells the result.
        let greatest = self.fill(bits, field);
        let last = self.equal(bits, exponent, greatest);
        let free = self.clear(whole, last);
        let unit = 1 << (guard(q) + 1);
        let half = self.fill(bits, unit / 2);
        let half = self.and(half, free);
        let center = self.fill(bits, 2 * unit - 1);
        let center = self.add(bits, value, center);
        let above = self.sub(bits, center, half);
        let above = self.and(above, stored);
        let next = self.add(bits, center, half);
        let next = self.and(next, stored);
        let same = self.equal(bits, above, next);
        let group = self.and(value, stored);
        let group = self.and(group, same);
        let fraction = self.add(bits, above, group);

        // Both masks are -1 where the exponent stays.
        let two = self.fill(bits, 2);
        let result = self.add(bits, exponent, two);
        let result = self.add(bits, result, whole);
        let result = self.add(bits, result, same);
        let packed = self.or(fraction, result);

        let reached = self.add(bits, exponent, fits);
        let bound = self.fill(bits, field - 1);
        let overflow = self.greater(bits, true, reached, bound);
        let least = self.and(sign, stored);
        let greatest = self.fill(bits, u64::MAX >> (65 - bits));
        let limit = self.xor(least, greatest);
        let packed = self.select(overflow, limit, packed);
        if !product {
            return packed;
        }
        let below = self.fill(bits, u64::MAX);
        let underflow = self.greater(bits, true, below, exponent);
        self.select(underflow, least, packed)
    }
}
