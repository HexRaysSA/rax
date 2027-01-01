//! Conversions of floating-point numbers to integers with operands next to the
//! limits of the integers, in every rounding mode.
//!
//! The expected results come from exact integer arithmetic and not from the
//! interpreter: a number that is out of range after the rounding gives the integer
//! indefinite value and only an invalid operation, and another one that is not
//! integral is inexact (Intel SDM Vol. 1, Sections 4.8.4, 4.9.1.1 and 4.9.1.6). The
//! exceptions of all elements accumulate.

use super::super::profile::InsnClass;
use super::census::differential::unreliable_exceptions;
use super::census::machine::{Machine, Mode};
use super::host::{HostLevel, REDUCED};
use super::random_operands::{host_name, on_level};

const INVALID: u32 = 1 << 0;
const PRECISION: u32 = 1 << 5;
const MASKS: u32 = 0x1F80;
/// Rounding control in MXCSR.
const TO_NEAREST: u32 = 0;
const DOWN: u32 = 1 << 13;
const UP: u32 = 2 << 13;
const TOWARD_ZERO: u32 = 3 << 13;

/// Register that receives the integers. The source is XMM1.
#[derive(Clone, Copy, PartialEq, Eq)]
enum To {
    Eax,
    Rax,
    Mm0,
    Xmm0,
}

/// An instruction that converts a part of XMM1.
struct Conversion {
    insn: &'static [u8],
    /// Bytes of a number and of an integer.
    from: usize,
    integer: usize,
    signed: bool,
    to: To,
}

const fn signed(insn: &'static [u8], from: usize, integer: usize, to: To) -> Conversion {
    Conversion {
        insn,
        from,
        integer,
        signed: true,
        to,
    }
}

const fn unsigned(insn: &'static [u8], from: usize, integer: usize, to: To) -> Conversion {
    Conversion {
        insn,
        from,
        integer,
        signed: false,
        to,
    }
}

/// Instructions that round as MXCSR says.
const ROUNDING: [Conversion; 22] = [
    // CVTSS2SI and CVTSD2SI.
    signed(&[0xF3, 0x0F, 0x2D, 0xC1], 4, 4, To::Eax),
    signed(&[0xF3, 0x48, 0x0F, 0x2D, 0xC1], 4, 8, To::Rax),
    signed(&[0xF2, 0x0F, 0x2D, 0xC1], 8, 4, To::Eax),
    signed(&[0xF2, 0x48, 0x0F, 0x2D, 0xC1], 8, 8, To::Rax),
    // VCVTSS2SI and VCVTSD2SI.
    signed(&[0xC5, 0xFA, 0x2D, 0xC1], 4, 4, To::Eax),
    signed(&[0xC5, 0xFB, 0x2D, 0xC1], 8, 4, To::Eax),
    // CVTPS2PI and CVTPD2PI.
    signed(&[0x0F, 0x2D, 0xC1], 4, 4, To::Mm0),
    signed(&[0x66, 0x0F, 0x2D, 0xC1], 8, 4, To::Mm0),
    // CVTPS2DQ and CVTPD2DQ.
    signed(&[0x66, 0x0F, 0x5B, 0xC1], 4, 4, To::Xmm0),
    signed(&[0xF2, 0x0F, 0xE6, 0xC1], 8, 4, To::Xmm0),
    // VCVTSS2USI and VCVTSD2USI.
    unsigned(&[0x62, 0xF1, 0x7E, 0x08, 0x79, 0xC1], 4, 4, To::Eax),
    unsigned(&[0x62, 0xF1, 0xFE, 0x08, 0x79, 0xC1], 4, 8, To::Rax),
    unsigned(&[0x62, 0xF1, 0x7F, 0x08, 0x79, 0xC1], 8, 4, To::Eax),
    unsigned(&[0x62, 0xF1, 0xFF, 0x08, 0x79, 0xC1], 8, 8, To::Rax),
    // VCVTPS2UDQ and VCVTPD2UDQ.
    unsigned(&[0x62, 0xF1, 0x7C, 0x08, 0x79, 0xC1], 4, 4, To::Xmm0),
    unsigned(&[0x62, 0xF1, 0xFC, 0x08, 0x79, 0xC1], 8, 4, To::Xmm0),
    // VCVTPS2QQ and VCVTPD2QQ.
    signed(&[0x62, 0xF1, 0x7D, 0x08, 0x7B, 0xC1], 4, 8, To::Xmm0),
    signed(&[0x62, 0xF1, 0xFD, 0x08, 0x7B, 0xC1], 8, 8, To::Xmm0),
    // VCVTPS2UQQ and VCVTPD2UQQ.
    unsigned(&[0x62, 0xF1, 0x7D, 0x08, 0x79, 0xC1], 4, 8, To::Xmm0),
    unsigned(&[0x62, 0xF1, 0xFD, 0x08, 0x79, 0xC1], 8, 8, To::Xmm0),
    // VCVTPS2DQ and VCVTPD2DQ.
    signed(&[0x62, 0xF1, 0x7D, 0x08, 0x5B, 0xC1], 4, 4, To::Xmm0),
    signed(&[0x62, 0xF1, 0xFF, 0x08, 0xE6, 0xC1], 8, 4, To::Xmm0),
];

/// The instructions that round toward zero in the same order.
const TRUNCATING: [Conversion; 22] = [
    signed(&[0xF3, 0x0F, 0x2C, 0xC1], 4, 4, To::Eax),
    signed(&[0xF3, 0x48, 0x0F, 0x2C, 0xC1], 4, 8, To::Rax),
    signed(&[0xF2, 0x0F, 0x2C, 0xC1], 8, 4, To::Eax),
    signed(&[0xF2, 0x48, 0x0F, 0x2C, 0xC1], 8, 8, To::Rax),
    signed(&[0xC5, 0xFA, 0x2C, 0xC1], 4, 4, To::Eax),
    signed(&[0xC5, 0xFB, 0x2C, 0xC1], 8, 4, To::Eax),
    signed(&[0x0F, 0x2C, 0xC1], 4, 4, To::Mm0),
    signed(&[0x66, 0x0F, 0x2C, 0xC1], 8, 4, To::Mm0),
    signed(&[0xF3, 0x0F, 0x5B, 0xC1], 4, 4, To::Xmm0),
    signed(&[0x66, 0x0F, 0xE6, 0xC1], 8, 4, To::Xmm0),
    unsigned(&[0x62, 0xF1, 0x7E, 0x08, 0x78, 0xC1], 4, 4, To::Eax),
    unsigned(&[0x62, 0xF1, 0xFE, 0x08, 0x78, 0xC1], 4, 8, To::Rax),
    unsigned(&[0x62, 0xF1, 0x7F, 0x08, 0x78, 0xC1], 8, 4, To::Eax),
    unsigned(&[0x62, 0xF1, 0xFF, 0x08, 0x78, 0xC1], 8, 8, To::Rax),
    unsigned(&[0x62, 0xF1, 0x7C, 0x08, 0x78, 0xC1], 4, 4, To::Xmm0),
    unsigned(&[0x62, 0xF1, 0xFC, 0x08, 0x78, 0xC1], 8, 4, To::Xmm0),
    signed(&[0x62, 0xF1, 0x7D, 0x08, 0x7A, 0xC1], 4, 8, To::Xmm0),
    signed(&[0x62, 0xF1, 0xFD, 0x08, 0x7A, 0xC1], 8, 8, To::Xmm0),
    unsigned(&[0x62, 0xF1, 0x7D, 0x08, 0x78, 0xC1], 4, 8, To::Xmm0),
    unsigned(&[0x62, 0xF1, 0xFD, 0x08, 0x78, 0xC1], 8, 8, To::Xmm0),
    signed(&[0x62, 0xF1, 0x7E, 0x08, 0x5B, 0xC1], 4, 4, To::Xmm0),
    signed(&[0x62, 0xF1, 0xFD, 0x08, 0xE6, 0xC1], 8, 4, To::Xmm0),
];

impl Conversion {
    fn elements(&self) -> usize {
        match self.to {
            To::Eax | To::Rax => 1,
            To::Mm0 => 2,
            To::Xmm0 => 16 / self.from.max(self.integer),
        }
    }

    /// The integer and the exceptions of one element.
    fn convert(&self, number: f64, rounding: u32) -> (u64, u32) {
        let bits = 8 * self.integer as u32;
        let ones = u64::MAX >> (64 - bits);
        let (smallest, largest, indefinite) = if self.signed {
            let half = 1_i128 << (bits - 1);
            (-half, half - 1, half as u64)
        } else {
            (0, i128::from(ones), ones)
        };
        let rounded = match rounding {
            TO_NEAREST => number.round_ties_even(),
            DOWN => number.floor(),
            UP => number.ceil(),
            _ => number.trunc(),
        };
        // `as` gives zero for a NaN and the next limit of `i128` for an infinity.
        let integer = rounded as i128;
        if number.is_nan() || !(smallest..=largest).contains(&integer) {
            return (indefinite, INVALID);
        }
        let inexact = if rounded == number { 0 } else { PRECISION };
        (integer as u64 & ones, inexact)
    }

    /// The content of the destination and the exceptions for the numbers in
    /// `elements`.
    fn expected(&self, elements: &[u64], rounding: u32) -> (Vec<u64>, u32) {
        let mut destination = vec![0; if self.to == To::Xmm0 { 2 } else { 1 }];
        let mut exceptions = 0;
        for (element, &number) in elements.iter().take(self.elements()).enumerate() {
            let value = match self.from {
                4 => f32::from_bits(number as u32).into(),
                _ => f64::from_bits(number),
            };
            let (integer, raised) = self.convert(value, rounding);
            let position = 8 * element * self.integer;
            destination[position / 64] |= integer << (position % 64);
            exceptions |= raised;
        }
        (destination, exceptions)
    }

    fn destination(&self, machine: &Machine) -> Vec<u64> {
        let regs = &machine.cpu.regs;
        match self.to {
            To::Eax | To::Rax => vec![regs.rax],
            To::Mm0 => vec![regs.mm[0]],
            To::Xmm0 => regs.xmm[0].to_vec(),
        }
    }
}

/// Numbers of `size` bytes around the limits of the integers and around small ones.
fn numbers(size: usize) -> Vec<u64> {
    let mut numbers = Vec::new();
    let encode = |value: f64| match size {
        4 => (value as f32).to_bits().into(),
        _ => value.to_bits(),
    };
    for exponent in [0, 31, 32, 63, 64] {
        let limit = 2_f64.powi(exponent);
        let center: u64 = encode(limit);
        numbers.extend((-2..=2).map(|distance| center.wrapping_add_signed(distance)));
        // Most of these sums are the limit itself if the format has too few digits.
        numbers.extend([-1.0, -0.75, -0.5, -0.25, 0.25, 0.5, 1.0].map(|part| encode(limit + part)));
    }
    let specials = if size == 4 {
        [0, 1, 0x7F80_0000, 0x7FC0_1234, 0x7F80_0001]
    } else {
        [
            0,
            1,
            0x7FF0_0000_0000_0000,
            0x7FF8_0000_0000_1234,
            0x7FF0_0000_0000_0001,
        ]
    };
    numbers.extend(specials);
    numbers.extend([1.5, 2.5, 123_456.789].map(encode));
    let sign = 1 << (8 * size - 1);
    let negative: Vec<u64> = numbers.iter().map(|number| number | sign).collect();
    numbers.extend(negative);
    numbers.sort_unstable();
    numbers.dedup();
    numbers
}

/// Returns how many of the results are invalid, inexact, and both.
fn compare(conversion: &Conversion, truncates: bool, level: Option<HostLevel>) -> [usize; 3] {
    let insn = conversion.insn;
    let mut code = insn.to_vec();
    code.push(0xF4);
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    let pc = native.load(&code);
    assert_eq!(direct.load(&code), pc);
    let region = native.cpu.jit_compile_region().unwrap().unwrap();
    let class = region.profile.class_at(pc);
    assert_eq!(class, Some(InsnClass::Native), "{insn:02x?}");

    let numbers = numbers(conversion.from);
    let unreliable = unreliable_exceptions(insn);
    let mut counts = [0; 3];
    for first in 0..numbers.len() {
        // The elements are far apart, so that often only one of them is invalid.
        let elements: Vec<u64> = (0..16 / conversion.from)
            .map(|element| numbers[(first + 17 * element) % numbers.len()])
            .collect();
        let mut source = [0; 2];
        for (element, number) in elements.iter().enumerate() {
            let position = 8 * element * conversion.from;
            source[position / 64] |= number << (position % 64);
        }
        for rounding in [TO_NEAREST, DOWN, UP, TOWARD_ZERO] {
            for machine in [&mut native, &mut direct] {
                machine.reset_cpu();
                let cpu = &mut machine.cpu;
                cpu.regs.rip = pc;
                cpu.regs.xmm[0] = [u64::MAX; 2];
                cpu.regs.xmm[1] = source;
                cpu.mxcsr = MASKS | rounding;
            }
            native.cpu.jit_run_region(&region);
            direct.cpu.step().unwrap();

            let mode = if truncates { TOWARD_ZERO } else { rounding };
            let (expected, exceptions) = conversion.expected(&elements, mode);
            let mxcsr = (MASKS | rounding | exceptions) & !unreliable;
            for (name, machine) in [("native", &native), ("interpreter", &direct)] {
                let found = (
                    conversion.destination(machine),
                    machine.cpu.mxcsr & !unreliable,
                    machine.cpu.regs.rip - pc,
                );
                assert_eq!(
                    found,
                    (expected.clone(), mxcsr, insn.len() as u64),
                    "{insn:02x?} {name} host={} source={source:#018x?} rounding={rounding:#x}",
                    host_name(level)
                );
            }
            counts[0] += usize::from(exceptions & INVALID != 0);
            counts[1] += usize::from(exceptions & PRECISION != 0);
            counts[2] += usize::from(exceptions == INVALID | PRECISION);
        }
    }
    counts
}

#[test]
fn conversions_at_the_limits_of_the_integers_are_exact() {
    for level in [None, Some(REDUCED)] {
        on_level(level, || {
            for (conversions, truncates) in [(&ROUNDING, false), (&TRUNCATING, true)] {
                for conversion in conversions {
                    let [invalid, inexact, both] = compare(conversion, truncates, level);
                    let insn = conversion.insn;
                    assert!(invalid > 0 && inexact > 0, "{insn:02x?}");
                    assert_eq!(both > 0, conversion.elements() > 1, "{insn:02x?}");
                }
            }
        });
    }
}
