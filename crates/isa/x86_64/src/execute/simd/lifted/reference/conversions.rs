//! Values and exception flags of the EVEX conversions between floating-point
//! formats and integers, for every rounding and flush mode. Intel SDM Vol. 1,
//! sections 4.8, 11.5.2 and 14.4, and the instructions in Vol. 2.

use super::{
    ALL_FLAGS, ALL_MASKED, Controls, DENORMAL, DOUBLE, Exact, Format, HALF, INVALID, Outcome,
    PRECISION, Rounding, SINGLE, controls, modes,
};
use crate::cpu::X86_64Vcpu;
use crate::execute::simd::avx512::operands::{get_zmm, set_zmm};
use crate::execute::simd::lifted::tests::{CODE, cpu, step};
use crate::execute::simd::lifted::with_operations;

/// Mandatory prefixes, encoded as in EVEX.pp.
const NONE: u8 = 0;
const P66: u8 = 1;
const F3: u8 = 2;
const F2: u8 = 3;

const PH: Element = Element::Real(HALF);
const PS: Element = Element::Real(SINGLE);
const PD: Element = Element::Real(DOUBLE);
const WORD: Element = Element::Signed(16);
const DWORD: Element = Element::Signed(32);
const QWORD: Element = Element::Signed(64);
const UWORD: Element = Element::Unsigned(16);
const UDWORD: Element = Element::Unsigned(32);
const UQWORD: Element = Element::Unsigned(64);

/// Signaling NaNs of all formats, for elements that an instruction must not
/// read, and the content of registers that it replaces or keeps.
const HOSTILE: u64 = 0xFFF0_0001_FF81_7D01;
const OTHER: u64 = 0x0123_4567_89AB_CDEF;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Element {
    Real(Format),
    Signed(u32),
    Unsigned(u32),
}

impl Element {
    fn bits(self) -> u32 {
        match self {
            Self::Real(format) => format.bits(),
            Self::Signed(bits) | Self::Unsigned(bits) => bits,
        }
    }

    fn mask(self) -> u64 {
        u64::MAX >> (64 - self.bits())
    }
}

/// Where a conversion has its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// All elements of zmm1, converted to zmm2.
    Packed,
    /// The first element of zmm1. The result has its other elements from zmm0.
    Scalar,
    /// The first element of zmm1, converted to RDX.
    ToGeneral,
    /// RCX, converted to the first element of zmm2.
    FromGeneral,
}

/// How EVEX.b changes the form with registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Embedded {
    Nothing,
    Suppression,
    Rounding,
}

#[derive(Clone, Copy, Debug)]
struct Conversion {
    map: u8,
    prefix: u8,
    wide: bool,
    opcode: u8,
    source: Element,
    target: Element,
    truncates: bool,
    shape: Shape,
    /// The operand of VCVTPS2PH, which has the destination in ModRM.rm.
    immediate: Option<u8>,
    /// Whether the opmask k1 selects the elements.
    masked: bool,
}

impl Conversion {
    fn new(
        (map, prefix, wide, opcode): (u8, u8, bool, u8),
        source: Element,
        target: Element,
        shape: Shape,
    ) -> Self {
        Self {
            map,
            prefix,
            wide,
            opcode,
            source,
            target,
            truncates: false,
            shape,
            immediate: None,
            masked: false,
        }
    }

    fn embedded(self) -> Embedded {
        match (self.source, self.target) {
            _ if self.truncates || self.immediate.is_some() => Embedded::Suppression,
            // Every result is exact.
            (Element::Signed(32) | Element::Unsigned(32), PD) => Embedded::Nothing,
            (Element::Real(from), Element::Real(to)) if from.fraction_bits < to.fraction_bits => {
                Embedded::Suppression
            }
            _ => Embedded::Rounding,
        }
    }

    /// `control` is EVEX.L'L.
    fn bytes(self, control: u8, embedded: bool) -> Vec<u8> {
        let modrm = if self.immediate.is_some() {
            0xC0 | 1 << 3 | 2
        } else {
            0xC0 | 2 << 3 | 1
        };
        let mut bytes = vec![
            0x62,
            0xF0 | self.map,
            u8::from(self.wide) << 7 | 0x7C | self.prefix,
            control << 5 | u8::from(embedded) << 4 | 8 | u8::from(self.masked),
            self.opcode,
            modrm,
        ];
        bytes.extend(self.immediate);
        bytes
    }

    fn lanes(self) -> u32 {
        match self.shape {
            Shape::Packed => 512 / self.source.bits().max(self.target.bits()),
            _ => 1,
        }
    }

    /// Result and exception flags of one element.
    fn model(self, number: u64, mut controls: Controls) -> Outcome {
        match self.immediate {
            Some(immediate) if immediate & 4 == 0 => {
                controls.rounding = Rounding::from_control(immediate.into());
            }
            _ if self.truncates => controls.rounding = Rounding::Zero,
            _ => {}
        }
        match (self.source, self.target) {
            (Element::Real(from), Element::Real(to)) => {
                let (result, flags) = resize(from, to, number, controls);
                // VCVTPH2PS does not report subnormal operands. The SDM lists
                // the exception of VCVTPH2PSX only for a broadcast operand.
                let is_silent = matches!((self.map, self.prefix, self.opcode), (2 | 6, P66, 0x13));
                let hidden = if is_silent { DENORMAL } else { 0 };
                (result, flags & !hidden)
            }
            (Element::Real(from), integer) => to_integer(from, integer, number, controls),
            (integer, Element::Real(to)) => from_integer(integer, to, number, controls),
            _ => unreachable!("one side of a conversion is a floating-point number"),
        }
    }
}

fn from_integer(from: Element, to: Format, number: u64, controls: Controls) -> Outcome {
    let (negative, magnitude) = match from {
        Element::Signed(bits) => {
            let value = (number << (64 - bits)) as i64 >> (64 - bits);
            (value < 0, value.unsigned_abs())
        }
        _ => (false, number),
    };
    if magnitude == 0 {
        return (0, 0);
    }
    let value = Exact {
        negative,
        significand: magnitude.into(),
        exponent: 0,
    };
    to.encode(value, controls.rounding, false)
}

/// Subnormal operands are not reported, and an invalid operation has no other
/// flag.
fn to_integer(from: Format, to: Element, number: u64, controls: Controls) -> Outcome {
    let number = from.source(number, controls);
    let bits = to.bits();
    let (range, indefinite) = match to {
        Element::Signed(_) => {
            let limit = 1i128 << (bits - 1);
            (-limit..limit, 1 << (bits - 1))
        }
        _ => (0..1i128 << bits, to.mask()),
    };
    if from.magnitude(number) >= from.infinity() {
        return (indefinite, INVALID);
    }
    let exact = from.exact(number);
    if exact.exponent > 64 {
        return (indefinite, INVALID);
    }
    let (magnitude, inexact) = exact.in_units(0, controls.rounding);
    let value = if exact.negative {
        -(magnitude as i128)
    } else {
        magnitude as i128
    };
    if !range.contains(&value) {
        return (indefinite, INVALID);
    }
    let flags = if inexact { PRECISION } else { 0 };
    (value as u64 & to.mask(), flags)
}

fn resize(from: Format, to: Format, number: u64, controls: Controls) -> Outcome {
    let number = from.source(number, controls);
    let sign = if from.is_negative(number) {
        to.sign()
    } else {
        0
    };
    if from.is_nan(number) {
        // The payload keeps its most significant bits.
        let payload = (number & from.fraction()) << (52 - from.fraction_bits);
        let payload = payload >> (52 - to.fraction_bits);
        let flags = if from.is_signaling(number) {
            INVALID
        } else {
            0
        };
        return (sign | to.infinity() | to.quiet() | payload, flags);
    }
    if from.is_infinite(number) {
        return (sign | to.infinity(), 0);
    }
    if from.is_zero(number) {
        return (sign, 0);
    }
    let denormal = if from.is_denormal(number) {
        DENORMAL
    } else {
        0
    };
    // FTZ does not apply to results in FP16.
    let flush = controls.flush_to_zero && to != HALF;
    let (result, flags) = to.encode(from.exact(number), controls.rounding, flush);
    (result, flags | denormal)
}

/// SplitMix64.
fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn integers(element: Element, state: &mut u64) -> Vec<u64> {
    let bits = element.bits();
    let mut result = vec![0, 1, 2, 3];
    // Powers of two, and the middle between two numbers of each format, with
    // their neighbors.
    for position in 1..bits {
        let power = 1u64 << position;
        for precision in [11, 24, 53] {
            let half_unit = power >> precision;
            result.extend([power - 1, power, power + 1]);
            result.extend([power + half_unit, power + 3 * half_unit]);
            result.extend([power + half_unit + 1, power + half_unit - 1]);
        }
    }
    result.extend((0..48).map(|_| {
        let number = random(state);
        random(state) >> (number % u64::from(bits))
    }));
    let negated: Vec<u64> = result.iter().map(|number| number.wrapping_neg()).collect();
    result.extend(negated);
    for number in &mut result {
        *number &= element.mask();
    }
    result.sort_unstable();
    result.dedup();
    result
}

/// Numbers in `format`, among them those that are next to the limits of
/// `target` and to the middle between two of its numbers.
fn numbers(format: Format, target: Element, state: &mut u64) -> Vec<u64> {
    let mut result = format.samples();
    // The exponents, without bias, of the interesting numbers.
    let mut exponents = 1 - format.bias()..format.bias() + 1;
    match target {
        Element::Real(narrow) if narrow.fraction_bits < format.fraction_bits => {
            exponents = narrow.least_exponent() - 2..narrow.bias() + 3;
            let half_unit = 1 << (format.fraction_bits - narrow.fraction_bits - 1);
            for number in narrow.samples() {
                if narrow.is_zero(number) || narrow.magnitude(number) >= narrow.infinity() {
                    continue;
                }
                let (number, _) = format.encode(narrow.exact(number), Rounding::Nearest, false);
                for number in [number, number + half_unit] {
                    result.extend([number - 1, number, number + 1]);
                }
            }
        }
        Element::Real(_) => {}
        Element::Signed(bits) | Element::Unsigned(bits) => {
            exponents = -3..(bits as i32 + 2).min(format.bias() + 1);
            // Quarters around the limits of the signed and unsigned integers.
            for limit in [bits - 1, bits] {
                for quarters in -9i128..=9 {
                    for negative in [false, true] {
                        let value = Exact {
                            negative,
                            significand: ((4i128 << limit) + quarters) as u128,
                            exponent: -2,
                        };
                        result.push(format.encode(value, Rounding::Nearest, false).0);
                        result.push(format.encode(value, Rounding::Zero, false).0);
                    }
                }
            }
        }
    }
    for _ in 0..64 {
        let bits = random(state);
        let count = (exponents.end - exponents.start) as u64;
        let exponent = exponents.start + (bits >> 32) as i32 % count as i32;
        let field = (exponent + format.bias()).max(0) as u64;
        let ends = [0, format.fraction(), format.fraction() >> 12, !0xFFF];
        let fraction = random(state) & ends[bits as usize & 3] & format.fraction();
        let sign = if bits & 4 == 0 { 0 } else { format.sign() };
        result.push(sign | field << format.fraction_bits | fraction);
    }
    result.sort_unstable();
    result.dedup();
    result
}

/// A register with `number` in element `lane`.
fn place(mut words: [u64; 8], element: Element, lane: u32, number: u64) -> [u64; 8] {
    let position = lane * element.bits();
    let word = &mut words[position as usize / 64];
    *word = *word & !(element.mask() << (position % 64)) | number << (position % 64);
    words
}

/// Execute the instruction of `cpu` and return the destination and the flags.
fn execute(
    cpu: &mut X86_64Vcpu,
    conversion: Conversion,
    lane: u32,
    number: u64,
    mxcsr: u32,
) -> ([u64; 8], u32) {
    // The element decides alone about the flags. The others are zeros if the
    // instruction converts them.
    let others = if conversion.shape == Shape::Packed && !conversion.masked {
        [0; 8]
    } else {
        [HOSTILE; 8]
    };
    let source = place(others, conversion.source, lane, number);
    // The bits behind the last element have no meaning.
    cpu.regs.k[1] = 1 << lane | u64::MAX << conversion.lanes();
    set_zmm(cpu, 0, [OTHER; 8]);
    set_zmm(cpu, 1, source);
    set_zmm(cpu, 2, [HOSTILE; 8]);
    cpu.regs.rcx = source[0];
    cpu.regs.rdx = HOSTILE;
    cpu.regs.rip = CODE;
    cpu.mxcsr = mxcsr;
    if let Err(error) = step(cpu) {
        panic!("{conversion:x?} with {number:#x}: {error}");
    }
    assert_eq!(cpu.mxcsr & !ALL_FLAGS, mxcsr);
    let result = match conversion.shape {
        Shape::ToGeneral => [cpu.regs.rdx, 0, 0, 0, 0, 0, 0, 0],
        _ => get_zmm(cpu, 2),
    };
    (result, cpu.mxcsr & ALL_FLAGS)
}

/// Compare one instruction with the model for `numbers`, all MXCSR modes and
/// both ways of the interpreter. Returns the number of executions.
fn compare(conversion: Conversion, numbers: &[u64]) -> usize {
    let embedded_controls = match conversion.embedded() {
        Embedded::Nothing => 0..0,
        Embedded::Suppression => 2..3,
        Embedded::Rounding => 0..4,
    };
    let forms = std::iter::once((2, false)).chain(embedded_controls.map(|control| (control, true)));
    let mut executions = 0;
    for (control, embedded) in forms {
        let (mut cpu, _) = cpu(&conversion.bytes(control, embedded));
        for (mode, mxcsr) in modes().enumerate() {
            // Suppressed exceptions have the masked response.
            let mxcsr = if embedded && mode & 1 != 0 {
                mxcsr & !ALL_MASKED
            } else {
                mxcsr
            };
            let rounding = if embedded && conversion.embedded() == Embedded::Rounding {
                u32::from(control)
            } else {
                mxcsr >> 13
            };
            let scalar = conversion.shape != Shape::Packed;
            let controls = controls(mxcsr, rounding, scalar);
            for (index, &number) in numbers.iter().enumerate() {
                let lane = index as u32 % conversion.lanes();
                let (element, flags) = conversion.model(number, controls);
                let others = match conversion.shape {
                    Shape::Scalar | Shape::FromGeneral => [OTHER, OTHER, 0, 0, 0, 0, 0, 0],
                    // The elements without a mask bit keep their value.
                    Shape::Packed if conversion.masked => std::array::from_fn(|word| {
                        let end = conversion.lanes() * conversion.target.bits();
                        if word as u32 * 64 < end { HOSTILE } else { 0 }
                    }),
                    Shape::Packed | Shape::ToGeneral => [0; 8],
                };
                let expected = (
                    place(others, conversion.target, lane, element),
                    if embedded { 0 } else { flags },
                );
                let direct = execute(&mut cpu, conversion, lane, number, mxcsr);
                let operations =
                    with_operations(|| execute(&mut cpu, conversion, lane, number, mxcsr));
                for (way, result) in [("default", direct), ("operations", operations)] {
                    assert!(
                        result == expected,
                        "{conversion:x?} {way} embedded {embedded} {controls:?} lane {lane}\n\
                         number {number:#x}\nresult   {result:x?}\nexpected {expected:x?}"
                    );
                    executions += 1;
                }
            }
        }
    }
    executions
}

fn compare_all(conversions: &[Conversion]) {
    let mut state = 0x4356_5426;
    for &conversion in conversions {
        let numbers = match conversion.source {
            Element::Real(format) => numbers(format, conversion.target, &mut state),
            integer => integers(integer, &mut state),
        };
        assert!(numbers.len() > 64, "{conversion:x?}: {}", numbers.len());
        let mut executions = compare(conversion, &numbers);
        if matches!(conversion.shape, Shape::Packed | Shape::Scalar) {
            let masked = Conversion {
                masked: true,
                ..conversion
            };
            executions += compare(masked, &numbers);
        }
        assert!(executions >= 32 * numbers.len());
    }
}

#[test]
fn conversions_between_formats_follow_the_definitions() {
    let packed =
        |encoding, source, target| Conversion::new(encoding, source, target, Shape::Packed);
    let scalar =
        |encoding, source, target| Conversion::new(encoding, source, target, Shape::Scalar);
    let mut conversions = vec![
        packed((1, NONE, false, 0x5A), PS, PD),
        packed((1, P66, true, 0x5A), PD, PS),
        packed((2, P66, false, 0x13), PH, PS),
        packed((5, NONE, false, 0x5A), PH, PD),
        packed((5, P66, true, 0x5A), PD, PH),
        packed((5, P66, false, 0x1D), PS, PH),
        packed((6, P66, false, 0x13), PH, PS),
        scalar((1, F3, false, 0x5A), PS, PD),
        scalar((1, F2, true, 0x5A), PD, PS),
        scalar((5, F3, false, 0x5A), PH, PD),
        scalar((5, F2, true, 0x5A), PD, PH),
        scalar((5, NONE, false, 0x1D), PS, PH),
        scalar((6, NONE, false, 0x13), PH, PS),
    ];
    // Bit 2 of the immediate operand selects the rounding mode of MXCSR.
    conversions.extend((0..8).map(|immediate| Conversion {
        immediate: Some(immediate),
        ..packed((3, P66, false, 0x1D), PS, PH)
    }));
    compare_all(&conversions);
}

#[test]
fn conversions_from_integers_follow_the_definitions() {
    let packed =
        |encoding, source, target| Conversion::new(encoding, source, target, Shape::Packed);
    let mut conversions = vec![
        packed((1, NONE, false, 0x5B), DWORD, PS),
        packed((1, NONE, true, 0x5B), QWORD, PS),
        packed((1, F3, false, 0xE6), DWORD, PD),
        packed((1, F3, true, 0xE6), QWORD, PD),
        packed((1, F3, false, 0x7A), UDWORD, PD),
        packed((1, F3, true, 0x7A), UQWORD, PD),
        packed((1, F2, false, 0x7A), UDWORD, PS),
        packed((1, F2, true, 0x7A), UQWORD, PS),
        packed((5, NONE, false, 0x5B), DWORD, PH),
        packed((5, NONE, true, 0x5B), QWORD, PH),
        packed((5, F2, false, 0x7A), UDWORD, PH),
        packed((5, F2, true, 0x7A), UQWORD, PH),
        packed((5, F3, false, 0x7D), WORD, PH),
        packed((5, F2, false, 0x7D), UWORD, PH),
    ];
    for (map, prefix, target) in [(1, F3, PS), (1, F2, PD), (5, F3, PH)] {
        for (wide, opcode, source) in [
            (false, 0x2A, DWORD),
            (true, 0x2A, QWORD),
            (false, 0x7B, UDWORD),
            (true, 0x7B, UQWORD),
        ] {
            let encoding = (map, prefix, wide, opcode);
            conversions.push(Conversion::new(
                encoding,
                source,
                target,
                Shape::FromGeneral,
            ));
        }
    }
    compare_all(&conversions);
}

#[test]
fn conversions_to_integers_follow_the_definitions() {
    // The opcode with truncation and the opcode without it.
    let mut conversions = Vec::new();
    for (map, wide, source, target, [truncating, rounding]) in [
        (1, false, PS, DWORD, [(F3, 0x5B), (P66, 0x5B)]),
        (1, true, PD, DWORD, [(P66, 0xE6), (F2, 0xE6)]),
        (1, false, PS, UDWORD, [(NONE, 0x78), (NONE, 0x79)]),
        (1, true, PD, UDWORD, [(NONE, 0x78), (NONE, 0x79)]),
        (1, false, PS, UQWORD, [(P66, 0x78), (P66, 0x79)]),
        (1, true, PD, UQWORD, [(P66, 0x78), (P66, 0x79)]),
        (1, false, PS, QWORD, [(P66, 0x7A), (P66, 0x7B)]),
        (1, true, PD, QWORD, [(P66, 0x7A), (P66, 0x7B)]),
        (5, false, PH, DWORD, [(F3, 0x5B), (P66, 0x5B)]),
        (5, false, PH, UDWORD, [(NONE, 0x78), (NONE, 0x79)]),
        (5, false, PH, UQWORD, [(P66, 0x78), (P66, 0x79)]),
        (5, false, PH, QWORD, [(P66, 0x7A), (P66, 0x7B)]),
        (5, false, PH, UWORD, [(NONE, 0x7C), (NONE, 0x7D)]),
        (5, false, PH, WORD, [(P66, 0x7C), (P66, 0x7D)]),
    ] {
        for (truncates, (prefix, opcode)) in [(true, truncating), (false, rounding)] {
            let encoding = (map, prefix, wide, opcode);
            conversions.push(Conversion {
                truncates,
                ..Conversion::new(encoding, source, target, Shape::Packed)
            });
        }
    }
    for (map, prefix, source) in [(1, F3, PS), (1, F2, PD), (5, F3, PH)] {
        for (truncates, opcode, wide, target) in [
            (true, 0x2C, false, DWORD),
            (true, 0x2C, true, QWORD),
            (false, 0x2D, false, DWORD),
            (false, 0x2D, true, QWORD),
            (true, 0x78, false, UDWORD),
            (true, 0x78, true, UQWORD),
            (false, 0x79, false, UDWORD),
            (false, 0x79, true, UQWORD),
        ] {
            let encoding = (map, prefix, wide, opcode);
            conversions.push(Conversion {
                truncates,
                ..Conversion::new(encoding, source, target, Shape::ToGeneral)
            });
        }
    }
    compare_all(&conversions);
}

/// The model itself, for values that are easy to see.
#[test]
fn the_model_rounds_at_the_limits() {
    let nearest = controls(ALL_MASKED, 0, false);
    let up = controls(ALL_MASKED, 2, false);
    let integer =
        |number: f64, target, controls| to_integer(DOUBLE, target, number.to_bits(), controls);
    assert_eq!(integer(2.5, DWORD, nearest), (2, PRECISION));
    assert_eq!(integer(2.5, DWORD, up), (3, PRECISION));
    assert_eq!(integer(-0.75, UDWORD, up), (0, PRECISION));
    assert_eq!(integer(-0.75, UDWORD, nearest), (0xFFFF_FFFF, INVALID));
    assert_eq!(
        integer(2147483647.5, DWORD, nearest),
        (0x8000_0000, INVALID)
    );
    assert_eq!(
        integer(-2147483648.5, DWORD, nearest),
        (0x8000_0000, PRECISION)
    );
    assert_eq!(integer(1e300, UQWORD, nearest), (u64::MAX, INVALID));
    assert_eq!(
        from_integer(DWORD, HALF, 65520, nearest),
        (HALF.infinity(), super::OVERFLOW | PRECISION)
    );
    assert_eq!(
        from_integer(DWORD, HALF, 65519, nearest),
        (0x7BFF, PRECISION)
    );
    assert_eq!(
        from_integer(DWORD, SINGLE, 0xFFFF_FFFF, nearest),
        ((-1f32).to_bits().into(), 0)
    );
    let narrow = |number: f64| resize(DOUBLE, SINGLE, number.to_bits(), nearest).0;
    for number in [0.1, 1e-40, -3e38, 1.000_000_059_604_645, 2e-45] {
        assert_eq!(narrow(number), u64::from((number as f32).to_bits()));
    }
}
