//! Models of the operations with special cases, written from the pseudocode
//! and the tables of the Intel SDM (Vol. 2C). They share no code with the
//! evaluation of the interpreter, and the tests compare results and exception
//! flags of whole instructions.

use super::tests::{CODE, cpu, step};
use crate::cpu::X86_64Vcpu;
use crate::execute::simd::avx512::operands::get_zmm;

mod bfloat;
mod conversions;

const INVALID: u32 = 1;
const DENORMAL: u32 = 1 << 1;
const DIVIDE: u32 = 1 << 2;
const OVERFLOW: u32 = 1 << 3;
const UNDERFLOW: u32 = 1 << 4;
const PRECISION: u32 = 1 << 5;
const ALL_FLAGS: u32 = 0x3F;
const ALL_MASKED: u32 = 0x1F80;
const DENORMALS_ARE_ZEROS: u32 = 1 << 6;
const FLUSH_TO_ZERO: u32 = 1 << 15;

const HALF: Format = Format {
    exponent_bits: 5,
    fraction_bits: 10,
};
const SINGLE: Format = Format {
    exponent_bits: 8,
    fraction_bits: 23,
};
const DOUBLE: Format = Format {
    exponent_bits: 11,
    fraction_bits: 52,
};

/// A binary interchange format of IEEE 754.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Format {
    exponent_bits: u32,
    fraction_bits: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rounding {
    Nearest,
    Down,
    Up,
    Zero,
}

impl Rounding {
    /// The mode of the two control bits in MXCSR, EVEX.L'L and an immediate.
    fn from_control(control: u32) -> Self {
        [Self::Nearest, Self::Down, Self::Up, Self::Zero][control as usize & 3]
    }
}

/// How one element is computed.
#[derive(Clone, Copy, Debug)]
struct Controls {
    rounding: Rounding,
    denormals_are_zeros: bool,
    flush_to_zero: bool,
    /// The scalar form of the instruction.
    scalar: bool,
}

/// `significand * 2^exponent`.
#[derive(Clone, Copy, Debug)]
struct Exact {
    negative: bool,
    significand: u128,
    exponent: i32,
}

/// Result and exception flags of one element.
type Outcome = (u64, u32);

impl Format {
    fn bits(self) -> u32 {
        1 + self.exponent_bits + self.fraction_bits
    }

    fn sign(self) -> u64 {
        1 << (self.exponent_bits + self.fraction_bits)
    }

    fn fraction(self) -> u64 {
        (1 << self.fraction_bits) - 1
    }

    fn infinity(self) -> u64 {
        self.sign() - (1 << self.fraction_bits)
    }

    fn quiet(self) -> u64 {
        1 << (self.fraction_bits - 1)
    }

    fn indefinite(self) -> u64 {
        self.sign() | self.infinity() | self.quiet()
    }

    fn bias(self) -> i32 {
        (1 << (self.exponent_bits - 1)) - 1
    }

    /// The exponent of the last fraction bit of a subnormal number.
    fn least_exponent(self) -> i32 {
        1 - self.bias() - self.fraction_bits as i32
    }

    fn one(self) -> u64 {
        (self.bias() as u64) << self.fraction_bits
    }

    fn magnitude(self, number: u64) -> u64 {
        number & (self.sign() - 1)
    }

    fn is_negative(self, number: u64) -> bool {
        number & self.sign() != 0
    }

    fn is_nan(self, number: u64) -> bool {
        self.magnitude(number) > self.infinity()
    }

    fn is_signaling(self, number: u64) -> bool {
        self.is_nan(number) && number & self.quiet() == 0
    }

    fn is_infinite(self, number: u64) -> bool {
        self.magnitude(number) == self.infinity()
    }

    fn is_zero(self, number: u64) -> bool {
        self.magnitude(number) == 0
    }

    fn is_denormal(self, number: u64) -> bool {
        (1..=self.fraction()).contains(&self.magnitude(number))
    }

    /// The operand after DAZ, which FP16 instructions ignore.
    fn source(self, number: u64, controls: Controls) -> u64 {
        if self != HALF && controls.denormals_are_zeros && self.is_denormal(number) {
            number & self.sign()
        } else {
            number
        }
    }

    fn exact(self, number: u64) -> Exact {
        assert!(self.magnitude(number) < self.infinity());
        let field = (self.magnitude(number) >> self.fraction_bits) as i32;
        let hidden = u64::from(field != 0) << self.fraction_bits;
        Exact {
            negative: self.is_negative(number),
            significand: u128::from(number & self.fraction() | hidden),
            exponent: field.max(1) + self.least_exponent() - 1,
        }
    }

    /// Round a number other than zero. `flush` returns zeros for tiny results.
    fn encode(self, value: Exact, rounding: Rounding, flush: bool) -> Outcome {
        let sign = if value.negative { self.sign() } else { 0 };
        let precision = self.fraction_bits as i32 + 1;
        let top = 127 - value.significand.leading_zeros() as i32;
        // Round without a limit of the exponent, which decides about overflow
        // and whether the result is tiny.
        let mut unit = value.exponent + top + 1 - precision;
        let (mut significand, mut inexact) = value.in_units(unit, rounding);
        if significand >> precision != 0 {
            significand >>= 1;
            unit += 1;
        }
        let exponent = unit + precision - 1;

        if exponent > self.bias() {
            let to_infinity = match rounding {
                Rounding::Nearest => true,
                Rounding::Down => value.negative,
                Rounding::Up => !value.negative,
                Rounding::Zero => false,
            };
            let magnitude = self.infinity() - u64::from(!to_infinity);
            return (sign | magnitude, OVERFLOW | PRECISION);
        }
        if exponent < 1 - self.bias() {
            if flush {
                return (sign, UNDERFLOW | PRECISION);
            }
            (significand, inexact) = value.in_units(self.least_exponent(), rounding);
            let flags = if inexact { UNDERFLOW | PRECISION } else { 0 };
            return (sign | significand as u64, flags);
        }
        let field = (exponent + self.bias()) as u64;
        let bits = field << self.fraction_bits | significand as u64 & self.fraction();
        (sign | bits, if inexact { PRECISION } else { 0 })
    }

    /// The bits of a number that the format can represent.
    fn number(self, value: f64) -> u64 {
        let (bits, flags) = self.encode(DOUBLE.exact(value.to_bits()), Rounding::Nearest, false);
        assert_eq!(flags, 0, "{value} in {self:?}");
        bits
    }

    /// Numbers at the limits of the format and in the middle, with both signs.
    fn samples(self) -> Vec<u64> {
        let hidden = 1 << self.fraction_bits;
        let one = self.one();
        let mut samples = vec![
            0,
            1,
            self.fraction() >> 2,
            self.fraction(),
            hidden,
            hidden + 1,
            one - 1,
            one,
            one + 1,
            self.infinity() - 1,
            self.infinity(),
            self.infinity() | 1,
            self.infinity() | self.quiet() | 5,
        ];
        // An odd integer that needs every bit of FP16 and FP32.
        let odd = f64::from((1u32 << self.fraction_bits.min(30)) + 1);
        let values = [
            0.125, 0.3125, 0.5, 0.75, 1.5, 2.5, 3.0, 7.875, 90.0, 1023.5, odd,
        ];
        samples.extend(values.map(|value| self.number(value)));
        // The least units of the grids of VRNDSCALE and VREDUCE.
        samples.extend([-14, -15, -16].map(|exponent| self.number(2f64.powi(exponent))));
        samples.push(self.number(2f64.powi(-16) + 2f64.powi(-20)));
        samples.extend(samples.clone().into_iter().map(|bits| bits | self.sign()));
        samples
    }
}

impl Exact {
    /// The rounded number of units `2^unit`, and whether that lost a part.
    fn in_units(self, unit: i32, rounding: Rounding) -> (u128, bool) {
        let shift = unit - self.exponent;
        if shift <= 0 {
            return (self.significand << -shift, false);
        }
        // Everything beyond 127 bits is far below half a unit.
        let shift = shift.min(127);
        let units = self.significand >> shift;
        let rest = self.significand - (units << shift);
        let half = 1 << (shift - 1);
        let up = match rounding {
            Rounding::Nearest => rest > half || rest == half && units & 1 == 1,
            Rounding::Down => self.negative && rest != 0,
            Rounding::Up => !self.negative && rest != 0,
            Rounding::Zero => false,
        };
        (units + u128::from(up), rest != 0)
    }

    /// The largest integer that is not above the number, within a limit that
    /// exceeds the exponents of all formats.
    fn floor(self) -> i32 {
        const LIMIT: i128 = 1 << 20;
        let magnitude = if self.exponent > 20 && self.significand != 0 {
            LIMIT
        } else {
            let (units, _) = self.in_units(0, Rounding::Down);
            (units as i128).min(LIMIT)
        };
        (if self.negative { -magnitude } else { magnitude }) as i32
    }
}

fn quiet(format: Format, number: u64) -> Outcome {
    let flags = if format.is_signaling(number) {
        INVALID
    } else {
        0
    };
    (number | format.quiet(), flags)
}

/// Table 5-14 and ConvertExpDPFP.
fn exponent(format: Format, [_, source, _]: [u64; 3], _: u8, controls: Controls) -> Outcome {
    if format.is_nan(source) {
        return quiet(format, source);
    }
    let source = format.source(source, controls);
    if format.is_infinite(source) {
        return (format.infinity(), 0);
    }
    if format.is_zero(source) {
        return (format.sign() | format.infinity(), 0);
    }
    let value = format.exact(source);
    let logarithm = value.exponent + 127 - value.significand.leading_zeros() as i32;
    let flags = if format.is_denormal(source) {
        DENORMAL
    } else {
        0
    };
    (format.number(f64::from(logarithm)), flags)
}

/// Table 5-16 and getmant_fp64.
fn mantissa(format: Format, [_, source, _]: [u64; 3], imm: u8, controls: Controls) -> Outcome {
    if format.is_nan(source) {
        return quiet(format, source);
    }
    let source = format.source(source, controls);
    let negative = format.is_negative(source);
    let sign = if negative && imm & 4 == 0 {
        format.sign()
    } else {
        0
    };
    if format.is_zero(source) {
        return (sign | format.one(), 0);
    }
    if negative && imm & 8 != 0 {
        return (format.indefinite(), INVALID);
    }
    if format.is_infinite(source) {
        return (sign | format.one(), 0);
    }
    let value = format.exact(source);
    let top = 127 - value.significand.leading_zeros() as i32;
    let fraction = (value.significand as u64) << (format.fraction_bits as i32 - top) as u32;
    let is_odd = (value.exponent + top) & 1 != 0;
    let below_one = match imm & 3 {
        0 => false,
        1 => is_odd,
        2 => true,
        _ => fraction & format.quiet() != 0,
    };
    let field = format.one() - (u64::from(below_one) << format.fraction_bits);
    let flags = if format.is_denormal(source) {
        DENORMAL
    } else {
        0
    };
    (sign | field | fraction & format.fraction(), flags)
}

/// Tables 5-21 to 5-23 and RangeDP.
fn range(format: Format, [first, second, _]: [u64; 3], imm: u8, controls: Controls) -> Outcome {
    for source in [first, second] {
        if format.is_signaling(source) {
            return quiet(format, source);
        }
    }
    let one_is_nan = format.is_nan(first) || format.is_nan(second);
    let sources = [first, second].map(|source| format.source(source, controls));
    let flags = if !one_is_nan && sources.iter().any(|&source| format.is_denormal(source)) {
        DENORMAL
    } else {
        0
    };
    let [first, second] = sources;
    // Order the numbers of one sign by magnitude, and the zeros by sign.
    let order = |source: u64| {
        let magnitude = format.magnitude(source) as i64;
        let signed = if format.is_negative(source) {
            -1 - magnitude
        } else {
            magnitude
        };
        if imm & 2 == 0 {
            (signed, 0)
        } else {
            (magnitude, signed)
        }
    };
    let (low, high) = if order(first) <= order(second) {
        (first, second)
    } else {
        (second, first)
    };
    let selected = if format.is_nan(second) {
        first
    } else if format.is_nan(first) {
        second
    } else if imm & 1 == 0 {
        low
    } else {
        high
    };
    let sign = match imm >> 2 & 3 {
        0 => first & format.sign(),
        1 => selected & format.sign(),
        2 => 0,
        _ => format.sign(),
    };
    (sign | format.magnitude(selected), flags)
}

/// FIXUPIMM_DP. The second source is the table. A processor keeps the sign of a
/// denormal number that it takes as zero, and the payload of a quiet NaN is the
/// fraction of the source.
fn fixup(format: Format, [source, table, old]: [u64; 3], imm: u8, controls: Controls) -> Outcome {
    let source = if controls.denormals_are_zeros && format.magnitude(source) <= format.fraction() {
        source & format.sign()
    } else {
        source
    };
    let negative = format.is_negative(source);
    let (token, divide, invalid) = if format.is_signaling(source) {
        (1, false, imm & 1 << 4 != 0)
    } else if format.is_nan(source) {
        (0, false, false)
    } else if format.is_zero(source) {
        (2, imm & 1 != 0, imm & 1 << 1 != 0)
    } else if source == format.one() {
        (3, imm & 1 << 2 != 0, imm & 1 << 3 != 0)
    } else if format.is_infinite(source) {
        if negative {
            (4, false, imm & 1 << 5 != 0)
        } else {
            (5, false, imm & 1 << 7 != 0)
        }
    } else if negative {
        (6, false, imm & 1 << 6 != 0)
    } else {
        (7, false, false)
    };
    let infinity = format.infinity();
    let result = match table >> (4 * token) & 0xF {
        0 => old,
        1 => source,
        2 => source | infinity | format.quiet(),
        3 => format.indefinite(),
        4 => format.sign() | infinity,
        5 => infinity,
        6 => source & format.sign() | infinity,
        7 => format.sign(),
        8 => 0,
        9 => format.sign() | format.one(),
        10 => format.one(),
        11 => format.number(0.5),
        12 => format.number(90.0),
        13 => {
            let pi = DOUBLE.exact(std::f64::consts::FRAC_PI_2.to_bits());
            format.encode(pi, Rounding::Nearest, false).0
        }
        14 => infinity - 1,
        _ => format.sign() | (infinity - 1),
    };
    let flags = u32::from(divide) * DIVIDE | u32::from(invalid) * INVALID;
    (result, flags)
}

/// Tables 5-37 and 5-39. Denormal is not reported for the second source.
fn scale(format: Format, [first, second, _]: [u64; 3], _: u8, controls: Controls) -> Outcome {
    let signals = format.is_signaling(first) || format.is_signaling(second);
    let invalid = if signals { INVALID } else { 0 };
    if format.is_nan(first) {
        if !signals && format.is_infinite(second) {
            let is_positive = !format.is_negative(second);
            return (if is_positive { format.infinity() } else { 0 }, 0);
        }
        return (first | format.quiet(), invalid);
    }
    if format.is_nan(second) {
        return (second | format.quiet(), invalid);
    }

    let [first, second] = [first, second].map(|source| format.source(source, controls));
    let sign = first & format.sign();
    let denormal = if format.is_denormal(first) {
        DENORMAL
    } else {
        0
    };
    if format.is_infinite(second) {
        let grows = !format.is_negative(second);
        let is_invalid = if grows {
            format.is_zero(first)
        } else {
            format.is_infinite(first)
        };
        if is_invalid {
            return (format.indefinite(), INVALID);
        }
        let result = if grows { format.infinity() } else { 0 };
        return (sign | result, denormal);
    }
    if format.is_infinite(first) || format.is_zero(first) {
        return (first, 0);
    }
    let mut value = format.exact(first);
    value.exponent += format.exact(second).floor();
    // The text of VSCALEFPH does not list FTZ among the controls of the
    // underflow response, the text of VSCALEFSH does.
    let flush = controls.flush_to_zero && (format != HALF || controls.scalar);
    let (result, flags) = format.encode(value, controls.rounding, flush);
    (result, flags | denormal)
}

/// The rounding mode of VREDUCE and VRNDSCALE.
fn grid_rounding(imm: u8, controls: Controls) -> Rounding {
    if imm & 4 != 0 {
        controls.rounding
    } else {
        Rounding::from_control(u32::from(imm))
    }
}

/// Table 5-29 and RoundToIntegerDP.
fn round_to_grid(format: Format, [_, source, _]: [u64; 3], imm: u8, controls: Controls) -> Outcome {
    if format.is_nan(source) {
        return quiet(format, source);
    }
    let source = format.source(source, controls);
    if format.is_infinite(source) || format.is_zero(source) {
        return (source, 0);
    }
    let grid = -i32::from(imm >> 4);
    let value = format.exact(source);
    if value.exponent >= grid {
        return (source, 0);
    }
    let (units, inexact) = value.in_units(grid, grid_rounding(imm, controls));
    if !inexact {
        return (source, 0);
    }
    if units == 0 {
        let flags = if imm & 8 == 0 { PRECISION } else { 0 };
        return (source & format.sign(), flags);
    }
    let rounded = Exact {
        negative: value.negative,
        significand: units,
        exponent: grid,
    };
    let (result, flags) = format.encode(rounded, Rounding::Nearest, false);
    assert_eq!(flags, 0, "the grid is representable");
    let mut flags = if imm & 8 == 0 { PRECISION } else { 0 };
    // A tiny result is inexact here, even when SPE hides that (VRNDSCALEPH).
    if format.is_denormal(result) {
        flags |= UNDERFLOW;
    }
    (result, flags)
}

/// Table 5-27 and ReduceArgumentDP. Intel CPUs report the precision exception
/// of the subtraction only and not that of the rounding.
fn reduce(format: Format, [_, source, _]: [u64; 3], imm: u8, controls: Controls) -> Outcome {
    if format.is_nan(source) {
        return quiet(format, source);
    }
    if format.is_infinite(source) {
        return (0, 0);
    }
    let source = format.source(source, controls);
    let rounding = grid_rounding(imm, controls);
    let zero = if rounding == Rounding::Down {
        format.sign()
    } else {
        0
    };
    if format.is_zero(source) {
        return (zero, 0);
    }
    let grid = -i32::from(imm >> 4);
    let value = format.exact(source);
    if value.exponent >= grid {
        return (zero, 0);
    }
    let (units, inexact) = value.in_units(grid, rounding);
    if !inexact {
        return (zero, 0);
    }
    let shift = grid - value.exponent;
    let difference = if units == 0 {
        value
    } else if shift < 100 {
        let rounded = units << shift;
        Exact {
            negative: value.negative != (rounded > value.significand),
            significand: rounded.abs_diff(value.significand),
            exponent: value.exponent,
        }
    } else {
        // One unit less something tiny.
        assert_eq!(units, 1);
        Exact {
            negative: !value.negative,
            significand: (1 << 100) - 1,
            exponent: grid - 100,
        }
    };
    let flush = controls.flush_to_zero && format != HALF;
    let (result, flags) = format.encode(difference, rounding, flush);
    let reported = if imm & 8 == 0 { PRECISION } else { 0 };
    (result, flags & reported)
}

/// `first * second + third` in FP16. A result that is a NaN is indefinite,
/// because the callers do not compare which NaN it is.
fn half_multiply_add([first, second, third]: [u64; 3], add: bool, controls: Controls) -> Outcome {
    let format = HALF;
    let sources = [first, second, if add { third } else { 0 }];
    if sources.iter().any(|&source| format.is_nan(source)) {
        let signals = sources.iter().any(|&source| format.is_signaling(source));
        return (format.indefinite(), if signals { INVALID } else { 0 });
    }
    let product_sign = (first ^ second) & format.sign();
    let has_infinity = format.is_infinite(first) || format.is_infinite(second);
    let has_zero = format.is_zero(first) || format.is_zero(second);
    let opposes = add && format.is_infinite(third) && third & format.sign() != product_sign;
    if has_infinity && (has_zero || opposes) {
        return (format.indefinite(), INVALID);
    }
    let denormal = if sources.iter().any(|&source| format.is_denormal(source)) {
        DENORMAL
    } else {
        0
    };
    if has_infinity {
        return (product_sign | format.infinity(), denormal);
    }
    if add && format.is_infinite(third) {
        return (third, denormal);
    }

    // All exponents are at least twice the least exponent of the format.
    let unit = 2 * format.least_exponent();
    let signed = |value: Exact| {
        let magnitude = (value.significand << (value.exponent - unit)) as i128;
        if value.negative {
            -magnitude
        } else {
            magnitude
        }
    };
    let (left, right) = (format.exact(first), format.exact(second));
    let product = signed(Exact {
        negative: product_sign != 0,
        significand: left.significand * right.significand,
        exponent: left.exponent + right.exponent,
    });
    let addend = if add { signed(format.exact(third)) } else { 0 };
    let sum = product + addend;
    if sum == 0 {
        // Zeros of one sign keep it. Otherwise the rounding mode selects it.
        let keeps_sign =
            !add || has_zero && format.is_zero(third) && third & format.sign() == product_sign;
        let negative = if keeps_sign {
            product_sign != 0
        } else {
            controls.rounding == Rounding::Down
        };
        return (if negative { format.sign() } else { 0 }, denormal);
    }
    let value = Exact {
        negative: sum < 0,
        significand: sum.unsigned_abs(),
        exponent: unit,
    };
    let (result, flags) = format.encode(value, controls.rounding, false);
    (result, flags | denormal)
}

/// An instruction with registers 0 and 1 as sources and 2 as destination.
struct Encoding {
    map: u8,
    prefix: u8,
    wide: bool,
    opcode: u8,
    immediate: Option<u8>,
}

impl Encoding {
    /// `control` is EVEX.L'L, and `embedded` is EVEX.b.
    fn bytes(&self, control: u8, embedded: bool) -> Vec<u8> {
        let mut bytes = vec![
            0x62,
            0xF0 | self.map,
            u8::from(self.wide) << 7 | 0x7C | self.prefix,
            control << 5 | u8::from(embedded) << 4 | 8,
            self.opcode,
            0xC0 | 2 << 3 | 1,
        ];
        bytes.extend(self.immediate);
        bytes
    }
}

/// `element` in all elements of a quadword.
fn repeated(format: Format, element: u64) -> u64 {
    let lanes = 64 / format.bits();
    (0..lanes).fold(0, |word, lane| word | element << (lane * format.bits()))
}

/// Execute `cpu`'s instruction with a quadword in all of each source register.
fn execute(cpu: &mut X86_64Vcpu, words: [u64; 3], mxcsr: u32) -> ([u64; 8], u32) {
    for (register, word) in words.into_iter().enumerate() {
        cpu.regs.xmm[register] = [word; 2];
        cpu.regs.ymm_high[register] = [word; 2];
        cpu.regs.zmm_high[register] = [word; 4];
    }
    cpu.regs.rip = CODE;
    cpu.mxcsr = mxcsr;
    if let Err(error) = step(cpu) {
        let code = cpu.read_mem(CODE, 8).unwrap().to_le_bytes();
        panic!("{code:02x?} with {words:x?}: {error}");
    }
    (get_zmm(cpu, 2), cpu.mxcsr & ALL_FLAGS)
}

/// MXCSR values with all exceptions masked and every rounding and flush mode.
fn modes() -> impl Iterator<Item = u32> {
    (0..16).map(|mode| {
        let flush = [0, DENORMALS_ARE_ZEROS, FLUSH_TO_ZERO];
        ALL_MASKED | (mode & 3) << 13 | flush[1] * (mode >> 2 & 1) | flush[2] * (mode >> 3)
    })
}

fn controls(mxcsr: u32, rounding: u32, scalar: bool) -> Controls {
    Controls {
        rounding: Rounding::from_control(rounding),
        denormals_are_zeros: mxcsr & DENORMALS_ARE_ZEROS != 0,
        flush_to_zero: mxcsr & FLUSH_TO_ZERO != 0,
        scalar,
    }
}

/// An operation, the opcodes of its packed and its scalar form for each
/// format, and its model.
struct Operation {
    name: &'static str,
    model: fn(Format, [u64; 3], u8, Controls) -> Outcome,
    formats: &'static [Format],
    has_immediate: bool,
    /// The immediate operands of FP16 instructions have map 3 without a
    /// prefix, their other forms are in map 6.
    opcodes: fn(Format) -> [u8; 2],
    rounds: bool,
}

/// Compare the packed and the scalar form for all `operands` and MXCSR modes,
/// with and without suppression of the exceptions.
fn compare(operation: &Operation, format: Format, immediates: &[u8], operands: &[[u64; 3]]) {
    let mut executions = 0;
    for &immediate in immediates {
        for (index, opcode) in (operation.opcodes)(format).into_iter().enumerate() {
            let scalar = index == 1;
            let encoding = Encoding {
                map: match (operation.has_immediate, format == HALF) {
                    (true, _) => 3,
                    (false, true) => 6,
                    (false, false) => 2,
                },
                prefix: u8::from(!(operation.has_immediate && format == HALF)),
                wide: format == DOUBLE,
                opcode,
                immediate: operation.has_immediate.then_some(immediate),
            };
            let embedded_modes = if operation.rounds { 0..4 } else { 2..3 };
            let forms = [(2, false)]
                .into_iter()
                .chain(embedded_modes.map(|control| (control, true)));
            for (control, embedded) in forms {
                let (mut cpu, _) = cpu(&encoding.bytes(control, embedded));
                for (mode, mxcsr) in modes().enumerate() {
                    // Suppressed exceptions have the masked response.
                    let unmasked = if embedded && mode & 1 != 0 {
                        ALL_MASKED
                    } else {
                        0
                    };
                    let mxcsr = mxcsr & !unmasked;
                    let rounding = if embedded && operation.rounds {
                        u32::from(control)
                    } else {
                        mxcsr >> 13
                    };
                    let controls = controls(mxcsr, rounding, scalar);
                    for &sources in operands {
                        let words = sources.map(|source| repeated(format, source));
                        let (result, flags) = execute(&mut cpu, words, mxcsr);
                        let (element, expected_flags) =
                            (operation.model)(format, sources, immediate, controls);
                        let expected_flags = if embedded { 0 } else { expected_flags };
                        let expected = if scalar {
                            let mask = u64::MAX >> (64 - format.bits());
                            let low = words[0] & !mask | element;
                            [low, words[0], 0, 0, 0, 0, 0, 0]
                        } else {
                            [repeated(format, element); 8]
                        };
                        assert!(
                            result == expected && flags == expected_flags,
                            "{} {format:?} scalar {scalar} imm {immediate:#x} embedded {embedded} \
                             {controls:?}\nsources {sources:x?}\nresult {result:x?} {flags:#x}\n\
                             expected {expected:x?} {expected_flags:#x}",
                            operation.name
                        );
                        executions += 1;
                    }
                }
            }
        }
    }
    assert!(executions > 1000, "{executions}");
}

/// Operands of an instruction with one source.
fn single(format: Format) -> Vec<[u64; 3]> {
    let first = format.number(3.0);
    let samples = format.samples().into_iter();
    samples.map(|source| [first, source, 0]).collect()
}

fn pairs(format: Format) -> Vec<[u64; 3]> {
    let samples = format.samples();
    let pair = |first: u64| samples.iter().map(move |&second| [first, second, 0]);
    samples.iter().flat_map(|&first| pair(first)).collect()
}

/// Immediates with the fraction lengths at the limits and in the middle.
fn grid_immediates() -> Vec<u8> {
    let lengths = [0, 1, 7, 15].into_iter();
    lengths
        .flat_map(|length| (0..16).map(move |low| length << 4 | low))
        .collect()
}

#[test]
fn exponents_follow_the_table() {
    let operation = Operation {
        name: "VGETEXP",
        model: exponent,
        formats: &[HALF, SINGLE, DOUBLE],
        has_immediate: false,
        opcodes: |_| [0x42, 0x43],
        rounds: false,
    };
    for &format in operation.formats {
        compare(&operation, format, &[0], &single(format));
    }
}

#[test]
fn mantissas_follow_the_table() {
    let operation = Operation {
        name: "VGETMANT",
        model: mantissa,
        formats: &[HALF, SINGLE, DOUBLE],
        has_immediate: true,
        opcodes: |_| [0x26, 0x27],
        rounds: false,
    };
    let immediates: Vec<u8> = (0..16).collect();
    for &format in operation.formats {
        compare(&operation, format, &immediates, &single(format));
    }
}

#[test]
fn ranges_follow_the_tables() {
    let operation = Operation {
        name: "VRANGE",
        model: range,
        formats: &[SINGLE, DOUBLE],
        has_immediate: true,
        opcodes: |_| [0x50, 0x51],
        rounds: false,
    };
    let immediates: Vec<u8> = (0..16).collect();
    for &format in operation.formats {
        compare(&operation, format, &immediates, &pairs(format));
    }
}

#[test]
fn fixups_follow_the_response_table() {
    let operation = Operation {
        name: "VFIXUPIMM",
        model: fixup,
        formats: &[SINGLE, DOUBLE],
        has_immediate: true,
        opcodes: |_| [0x54, 0x55],
        rounds: false,
    };
    let immediates = [0, 1, 2, 4, 8, 0x10, 0x20, 0x40, 0x80, 0xFF];
    // Every response for every token, and different responses for the tokens.
    let mut tables: Vec<u64> = (0..16u64).map(|response| response * 0x1111_1111).collect();
    tables.push(0xFEDC_BA98);
    for &format in operation.formats {
        let samples = format.samples();
        let old = format.number(2.5);
        let mut operands = Vec::new();
        for &source in &samples {
            operands.extend(tables.iter().map(|&table| [source, table, old]));
        }
        compare(&operation, format, &immediates, &operands);
    }
}

#[test]
fn scaling_follows_the_tables() {
    let operation = Operation {
        name: "VSCALEF",
        model: scale,
        formats: &[HALF, SINGLE, DOUBLE],
        has_immediate: false,
        opcodes: |_| [0x2C, 0x2D],
        rounds: true,
    };
    for &format in operation.formats {
        let mut operands = pairs(format);
        // Scales around the least and the greatest exponent.
        let least = format.least_exponent();
        for scale in [least - 2, least - 1, least, least + 3, -least] {
            let scale = format.number(f64::from(scale));
            let samples = format.samples().into_iter();
            operands.extend(samples.map(|first| [first, scale, 0]));
        }
        compare(&operation, format, &[0], &operands);
    }
}

#[test]
fn rounding_to_a_grid_follows_the_table() {
    let operation = Operation {
        name: "VRNDSCALE",
        model: round_to_grid,
        formats: &[HALF, SINGLE, DOUBLE],
        has_immediate: true,
        opcodes: |format| {
            if format == DOUBLE {
                [0x09, 0x0B]
            } else {
                [0x08, 0x0A]
            }
        },
        rounds: false,
    };
    for &format in operation.formats {
        compare(&operation, format, &grid_immediates(), &single(format));
    }
}

#[test]
fn reductions_follow_the_table() {
    let operation = Operation {
        name: "VREDUCE",
        model: reduce,
        formats: &[HALF, SINGLE, DOUBLE],
        has_immediate: true,
        opcodes: |_| [0x56, 0x57],
        rounds: false,
    };
    for &format in operation.formats {
        compare(&operation, format, &grid_immediates(), &single(format));
    }
}

/// Suppression of the exceptions acts as if all masks of MXCSR were set, and the
/// complex products of FP16 always execute that way (Intel SDM Vol. 1, 15.6.4
/// and Vol. 2C). The masks then have no effect, not even on the flush of a tiny
/// result to zero.
#[test]
fn suppressed_exceptions_ignore_the_masks() {
    let mut instructions = 0;
    let mut failures = Vec::new();
    for index in 0..4 * 256 * 2 * 5 * 2 {
        let map = [1, 2, 3, 5, 6][(index >> 11) % 5];
        let embedded = (index >> 11) / 5 != 0;
        let encoding = Encoding {
            map,
            prefix: (index & 3) as u8,
            wide: index >> 10 & 1 != 0,
            opcode: (index >> 2) as u8,
            // Truncation, or the predicate NLE.
            immediate: (map == 3 || map == 1 && index >> 2 & 0xFF == 0xC2).then_some(3),
        };
        let is_complex = map == 6 && matches!(encoding.opcode, 0x56 | 0x57 | 0xD6 | 0xD7);
        if !embedded && !is_complex {
            continue;
        }
        let (mut cpu, _) = cpu(&encoding.bytes(2, embedded));
        if step(&mut cpu).is_err() {
            continue;
        }
        instructions += 1;
        let formats = if is_complex {
            &[HALF][..]
        } else {
            &[HALF, SINGLE, DOUBLE]
        };
        for &format in formats {
            let least = 1 << format.fraction_bits;
            let sources = [
                // Tiny results of products, sums, quotients and conversions.
                [least, format.number(0.75), 0],
                [least | 1, format.sign() | least, 0],
                [least, format.number(3.0), least],
                [1, format.one(), 1],
                [format.one(), least | 1, format.sign() | least],
                [format.infinity(), 0, format.one()],
                [format.infinity() - 1, format.infinity() - 1, 1],
            ];
            for sources in sources {
                let words = sources.map(|source| repeated(format, source));
                for mxcsr in modes() {
                    let masked = execute(&mut cpu, words, mxcsr);
                    let unmasked = execute(&mut cpu, words, mxcsr & !ALL_MASKED);
                    if unmasked != masked {
                        failures.push(format!(
                            "map {map} pp {} W {} {:02x}: {format:?} {sources:x?} {mxcsr:#x}: \
                             {:x?} instead of {:x?}",
                            encoding.prefix,
                            encoding.wide,
                            encoding.opcode,
                            (unmasked.0[0], unmasked.1),
                            (masked.0[0], masked.1)
                        ));
                    }
                }
            }
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    failures.retain(|text| seen.insert(text.split(':').next().unwrap_or_default().to_string()));
    assert!(failures.is_empty(), "{} {failures:#?}", failures.len());
    assert!(instructions > 200, "{instructions}");
}

/// VDPBF16PS, VCVTNEPS2BF16 and VCVTNE2PS2BF16 round to nearest, treat
/// subnormal numbers as zeros and neither use nor change MXCSR.
#[test]
fn bfloat_operations_ignore_mxcsr() {
    for (prefix, opcode) in [(2, 0x52), (2, 0x72), (3, 0x72)] {
        let encoding = Encoding {
            map: 2,
            prefix,
            wide: false,
            opcode,
            immediate: None,
        };
        let (mut cpu, _) = cpu(&encoding.bytes(2, false));
        // Every sample is also a pair of BF16 numbers.
        for [first, second, _] in pairs(SINGLE) {
            let words = [first, second, SINGLE.one()].map(|source| repeated(SINGLE, source));
            let mut results = modes().enumerate().map(|(mode, mxcsr)| {
                let unmasked = if mode & 1 != 0 { ALL_MASKED } else { 0 };
                execute(&mut cpu, words, mxcsr & !unmasked)
            });
            let result = results.next().unwrap();
            let name = format!("{prefix} {opcode:02x} {first:x} {second:x}");
            assert!(results.all(|other| other == result), "{name}");
            assert_eq!(result.1, 0, "{name}");
        }
    }
}

/// A complex number whose bits have the given parts.
fn complex(real: u64, imaginary: u64) -> u64 {
    (real | imaginary << 16) * 0x1_0000_0001
}

/// The parts of VFMADDCPH, VFCMADDCPH, VFMULCPH and VFCMULCPH, which round
/// after each of two fused operations.
fn complex_model(
    [first, second, old]: [[u64; 2]; 3],
    add: bool,
    conjugate: bool,
    controls: Controls,
) -> ([u64; 2], u32) {
    let mut flags = 0;
    let mut result = [0; 2];
    for part in 0..2 {
        let (product, raised) =
            half_multiply_add([first[part], second[0], old[part]], add, controls);
        flags |= raised;
        // The conjugate form subtracts for the imaginary part, the other form
        // for the real part.
        let subtracts = (part == 1) == conjugate;
        let sign = if subtracts { HALF.sign() } else { 0 };
        let (sum, raised) =
            half_multiply_add([first[1 - part] ^ sign, second[1], product], true, controls);
        flags |= raised;
        result[part] = sum;
    }
    (result, flags)
}

#[test]
fn complex_products_round_after_each_fused_operation() {
    let values = [
        0,
        HALF.sign(),
        1,
        HALF.fraction(),
        HALF.number(1.5),
        HALF.number(-2.5),
        HALF.number(1023.5),
        HALF.one() + 1,
        HALF.infinity() - 1,
        HALF.infinity(),
        HALF.sign() | HALF.infinity(),
        HALF.infinity() | HALF.quiet(),
        HALF.infinity() | 1,
    ];
    // A step that is prime to their number visits all values in all places.
    let combinations = (0..values.len().pow(4)).step_by(7);
    for (opcode, add) in [(0x56, true), (0xD6, false)] {
        for (prefix, conjugate) in [(2, false), (3, true)] {
            let encoding = Encoding {
                map: 6,
                prefix,
                wide: false,
                opcode,
                immediate: None,
            };
            for (control, embedded) in [(2, false), (0, true), (1, true), (2, true), (3, true)] {
                let (mut cpu, _) = cpu(&encoding.bytes(control, embedded));
                for (mode, mxcsr) in modes().enumerate() {
                    // These instructions execute as if all exceptions were
                    // masked, so that a clear mask has no effect.
                    let unmasked = if mode & 4 == 0 { 0 } else { ALL_MASKED };
                    let mxcsr = mxcsr & !unmasked;
                    let rounding = if embedded {
                        u32::from(control)
                    } else {
                        mxcsr >> 13
                    };
                    let controls = controls(mxcsr, rounding, false);
                    for index in combinations.clone() {
                        let value =
                            |place: u32| values[index / values.len().pow(place) % values.len()];
                        let sources = [
                            [value(0), value(1)],
                            [value(2), value(3)],
                            [value(1), value(2)],
                        ];
                        let words = sources.map(|[real, imaginary]| complex(real, imaginary));
                        let (result, flags) = execute(&mut cpu, words, mxcsr);
                        let (expected, expected_flags) =
                            complex_model(sources, add, conjugate, controls);
                        let expected_flags = if embedded { 0 } else { expected_flags };
                        let parts = [result[0] & 0xFFFF, result[0] >> 16 & 0xFFFF];
                        let agrees = (0..2).all(|part| {
                            parts[part] == expected[part]
                                || HALF.is_nan(parts[part]) && HALF.is_nan(expected[part])
                        });
                        assert!(
                            agrees && result == [result[0]; 8] && flags == expected_flags,
                            "{opcode:x} conjugate {conjugate} embedded {embedded} {controls:?}\n\
                             sources {sources:x?}\nresult {parts:x?} {flags:#x}\n\
                             expected {expected:x?} {expected_flags:#x}"
                        );
                    }
                }
            }
        }
    }
}
