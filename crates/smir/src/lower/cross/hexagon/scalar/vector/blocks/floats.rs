//! IEEE arithmetic and conversions of whole vectors. A binary16 operation
//! computes in binary32, which holds every product exactly. The conversion
//! back is then the only rounding, or the second one that HVX also performs.
//! A sum with one rounding first rounds to odd. QFloat arithmetic uses
//! integer lanes, as no host rounds to these numbers.
use super::*;
use crate::ir::ops::{HvxArithmeticOp, HvxBinary, HvxConvertOp};
use crate::lower::cross::hexagon::simd::power_of_two;

fn arithmetic(k: &mut Kernel, kind: HvxBinary, a: V, b: V) -> V {
    match kind {
        HvxBinary::Add => k.float_add(a, b),
        HvxBinary::Subtract => k.float_sub(a, b),
        HvxBinary::Multiply => k.float_mul(a, b),
    }
}

/// Result of an operation on the even and on the odd binary16 lanes.
fn widening(k: &mut Kernel, kind: HvxBinary, a: V, b: V) -> [V; 2] {
    [false, true].map(|odd| {
        let (a, b) = (k.singles(odd, a), k.singles(odd, b));
        arithmetic(k, kind, a, b)
    })
}

/// Integers in the even and in the odd lanes of `bits` as signed words.
fn integers(k: &mut Kernel, bits: u8, signed: bool, a: V) -> [V; 2] {
    [k.even(bits, signed, a), k.odd(bits, signed, a)]
}

/// Add `offset` to the exponent field of binary32 lanes.
fn scale(k: &mut Kernel, a: V, exponents: V, offset: i32) -> V {
    let exponents = k.shl(32, exponents, 23);
    let offset = k.fill(32, u64::from((offset as u32) << 23));
    let exponents = k.add(32, exponents, offset);
    k.add(32, a, exponents)
}

/// Binary16 lanes from the numbers of QFloat conversions. The greatest
/// exponent has no special meaning there, and numbers beyond it yield the
/// greatest magnitude.
fn numeric_halves(k: &mut Kernel, even: V, odd: V) -> V {
    let regular = k.halves(even, odd);
    let [even, odd] = [even, odd].map(|a| {
        let magnitude = k.magnitude(32, a);
        // Round the 13 bits below the fraction of binary16 to nearest even.
        let below = k.fill(32, 0xfff);
        let one = k.fill(32, 1);
        let last = k.shr(32, false, magnitude, 13);
        let last = k.and(last, one);
        let rounded = k.add(32, magnitude, below);
        let rounded = k.add(32, rounded, last);
        let rounded = k.shr(32, false, rounded, 13);
        let bias = k.fill(32, 112 << 10);
        let half = k.sub(32, rounded, bias);
        let greatest = k.fill(32, 0x7fff);
        let half = k.min(32, true, half, greatest);
        let sign = k.fill(32, 0x8000);
        let high = k.shr(32, false, a, 16);
        let sign = k.and(high, sign);
        k.or(half, sign)
    });
    let numeric = k.merge(16, even, odd);
    let magnitude = k.magnitude(16, regular);
    let greatest = k.fill(16, 0x7bff);
    let beyond = k.greater(16, true, magnitude, greatest);
    k.select(beyond, numeric, regular)
}

/// Binary32 number of a QFloat significand with the exponent zero.
fn significand(k: &mut Kernel, a: V) -> V {
    let one = k.fill(32, 1);
    let odd = k.or(a, one);
    k.words_to_singles(odd)
}

struct Qf32 {
    significand: V,
    exponent: V,
    /// The number if its exponent field is at least one.
    normal: V,
    /// Set for all others.
    tiny: V,
}

/// The significand has 24 bits besides its sign, so binary32 holds it.
fn qf32(k: &mut Kernel, a: V) -> Qf32 {
    let value = k.shr(32, true, a, 7);
    let significand = significand(k, value);
    let field = k.fill(32, 0xff);
    let exponent = k.and(a, field);
    let normal = scale(k, significand, exponent, -150);
    let magnitude = k.magnitude(32, significand);
    let top = k.shr(32, false, magnitude, 23);
    let sum = k.add(32, top, exponent);
    let least = k.fill(32, 151);
    let tiny = k.greater(32, true, least, sum);
    Qf32 {
        significand,
        exponent,
        normal,
        tiny,
    }
}

impl<H: Host> Compiler<'_, H> {
    pub(super) fn float_blocks(&mut self, op: HvxArithmeticOp<VReg>) -> Option<()> {
        use HvxArithmeticOp::*;
        let [a, b] = op.inputs();
        let inputs = [self.vector(a)?, self.vector(b)?];
        match op {
            Half { dst, kind, .. } => self.vertical(inputs, [(dst, Vector)], |k, [a, b]| {
                let [even, odd] = widening(k, kind, a, b);
                let result = k.halves(even, odd);
                Some([k.canonical(16, result)])
            }),
            Single { dst, kind, .. } => self.vertical(inputs, [(dst, Vector)], |k, [a, b]| {
                let result = arithmetic(k, kind, a, b);
                Some([k.canonical(32, result)])
            }),
            Widen { dst, kind, .. } => {
                self.vertical(inputs, dst.map(|reg| (reg, Vector)), |k, [a, b]| {
                    Some(widening(k, kind, a, b).map(|result| k.canonical(32, result)))
                })
            }
            WidenAcc { dst, .. } => {
                let inputs = [
                    inputs[0],
                    inputs[1],
                    self.vector(dst[0])?,
                    self.vector(dst[1])?,
                ];
                let results = dst.map(|reg| (reg, Vector));
                self.vertical(inputs, results, |k, [a, b, low, high]| {
                    let [even, odd] = widening(k, HvxBinary::Multiply, a, b);
                    let sums = [k.float_add(even, low), k.float_add(odd, high)];
                    Some(sums.map(|sum| k.canonical(32, sum)))
                })
            }
            Dot {
                dst,
                accumulate: false,
                ..
            } => self.vertical(inputs, [(dst, Vector)], |k, [a, b]| {
                let [even, odd] = widening(k, HvxBinary::Multiply, a, b);
                let sum = k.float_add(even, odd);
                Some([k.canonical(32, sum)])
            }),
            Dot {
                dst,
                accumulate: true,
                ..
            } => {
                let inputs = [inputs[0], inputs[1], self.vector(dst)?];
                self.vertical(inputs, [(dst, Vector)], |k, [a, b, old]| {
                    let [even, odd] = widening(k, HvxBinary::Multiply, a, b);
                    let sum = k.add_three(old, even, odd);
                    Some([k.canonical(32, sum)])
                })
            }
            HalfAcc { dst, .. } => {
                let inputs = [inputs[0], inputs[1], self.vector(dst)?];
                self.vertical(inputs, [(dst, Vector)], |k, [a, b, old]| {
                    let products = widening(k, HvxBinary::Multiply, a, b);
                    let [even, odd] = [0, 1].map(|n| {
                        let old = k.singles(n == 1, old);
                        k.add_odd(products[n], old)
                    });
                    let result = k.halves(even, odd);
                    Some([k.canonical(16, result)])
                })
            }
            QFloat { dst, op, .. } => self.vertical(inputs, [(dst, Vector)], |k, [a, b]| {
                Some([k.qfloat(op, a, b)])
            }),
            QFloatWiden {
                dst, inputs: kind, ..
            } => self.vertical(inputs, dst.map(|reg| (reg, Vector)), |k, [a, b]| {
                Some(k.qfloat_widen(kind, a, b))
            }),
        }
    }

    pub(super) fn conversion_blocks(&mut self, op: HvxConvertOp<VReg>) -> Option<()> {
        use HvxConvertOp::*;
        match op {
            BytesToHalf { dst, src, signed } => {
                let inputs = [self.vector(src)?];
                self.vertical(inputs, dst.map(|reg| (reg, Vector)), |k, [a]| {
                    // Bytes 0 and 2 of a word are even, bytes 1 and 3 odd.
                    let [even, odd] = integers(k, 8, signed, a);
                    let [first, third] = integers(k, 16, signed, even);
                    let [second, fourth] = integers(k, 16, signed, odd);
                    Some([[first, second], [third, fourth]].map(|pair| {
                        let [even, odd] = pair.map(|words| k.words_to_singles(words));
                        k.halves(even, odd)
                    }))
                })
            }
            IntegersToHalf { dst, src, signed } => {
                let inputs = [self.vector(src)?];
                self.vertical(inputs, [(dst, Vector)], |k, [a]| {
                    let [even, odd] =
                        integers(k, 16, signed, a).map(|words| k.words_to_singles(words));
                    Some([k.halves(even, odd)])
                })
            }
            SingleToHalf { dst, src } => {
                let inputs = [self.vector(src[0])?, self.vector(src[1])?];
                self.vertical(inputs, [(dst, Vector)], |k, [a, b]| {
                    let result = k.halves(a, b);
                    Some([k.canonical(16, result)])
                })
            }
            HalfToSingle { dst, src } => {
                let inputs = [self.vector(src)?];
                self.vertical(inputs, dst.map(|reg| (reg, Vector)), |k, [a]| {
                    Some([false, true].map(|odd| {
                        let result = k.singles(odd, a);
                        k.canonical(32, result)
                    }))
                })
            }
            HalfToIntegers { dst, src, signed } => {
                let (low, high) = range(16, signed);
                let inputs = [self.vector(src)?];
                self.vertical(inputs, [(dst, Vector)], |k, [a]| {
                    let [even, odd] = [false, true].map(|odd| {
                        let single = k.singles(odd, a);
                        k.singles_to_words(single, low, high)
                    });
                    Some([k.merge(16, even, odd)])
                })
            }
            HalfToBytes { dst, src, signed } => {
                let (low, high) = range(8, signed);
                let inputs = [self.vector(src[0])?, self.vector(src[1])?];
                self.vertical(inputs, [(dst, Vector)], |k, inputs| {
                    let [first, second] = inputs.map(|a| {
                        let [even, odd] = [false, true].map(|odd| {
                            let single = k.singles(odd, a);
                            k.singles_to_words(single, low, high)
                        });
                        k.merge(8, even, odd)
                    });
                    Some([k.merge(16, first, second)])
                })
            }
            Qf16ToHalf { dst, src } => {
                let inputs = [self.vector(src)?];
                self.vertical(inputs, [(dst, Vector)], |k, [a]| {
                    let value = k.shr(16, true, a, 4);
                    let values = integers(k, 16, true, value);
                    let field = k.fill(16, 0x1f);
                    let exponent = k.and(a, field);
                    let exponents = integers(k, 16, false, exponent);
                    // The significand has 11 bits besides its sign.
                    let [even, odd] = [0, 1].map(|n| {
                        let value = significand(k, values[n]);
                        scale(k, value, exponents[n], -25)
                    });
                    Some([numeric_halves(k, even, odd)])
                })
            }
            Qf32ToSingle { dst, src } => {
                let inputs = [self.vector(src)?];
                self.vertical(inputs, [(dst, Vector)], |k, [a]| {
                    let number = qf32(k, a);
                    // 2^(exponent - 150) in two steps. Only the second one,
                    // which leaves the normal range, can round.
                    let first = k.fill(32, power_of_two(-64));
                    let bias = k.fill(32, 41);
                    let second = k.add(32, number.exponent, bias);
                    let second = k.shl(32, second, 23);
                    let small = k.float_mul(number.significand, first);
                    let small = k.float_mul(small, second);
                    Some([k.select(number.tiny, small, number.normal)])
                })
            }
            Qf32ToHalf { dst, src } => {
                let inputs = [self.vector(src[0])?, self.vector(src[1])?];
                self.vertical(inputs, [(dst, Vector)], |k, inputs| {
                    let [even, odd] = inputs.map(|a| {
                        let number = qf32(k, a);
                        // These are far below the least binary16 number.
                        let sign = k.fill(32, 1 << 31);
                        let zero = k.and(number.significand, sign);
                        k.select(number.tiny, zero, number.normal)
                    });
                    Some([numeric_halves(k, even, odd)])
                })
            }
        }
    }
}

/// Least and greatest integer of a width.
fn range(bits: u8, signed: bool) -> (u64, u64) {
    if signed {
        (u64::MAX << (bits - 1), (1 << (bits - 1)) - 1)
    } else {
        (0, (1 << bits) - 1)
    }
}
