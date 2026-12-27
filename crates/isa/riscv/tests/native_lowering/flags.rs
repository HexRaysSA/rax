//! Exception flags that a host with other rules or additional elements could
//! report wrongly, compared with direct execution.

use super::special_lanes::{boxed, ordinary, set_element, special};
use super::*;

const VD: u32 = 8;
const VS2: u32 = 16;
const VS1: u32 = 24;
const DYNAMIC: u32 = 7;
/// `csrr x13, fcsr`
const READ_FCSR: u32 = 0x0030_26f3;

/// Format field, bits of the significand without the leading one, and the
/// exponent field of 1.
const FORMATS: [(u32, u32, u64); 3] = [(2, 10, 15), (0, 23, 127), (1, 52, 1023)];

/// Bits of a number with this format field.
fn format_bits(format: u32) -> u32 {
    match format {
        0 => 32,
        2 => 16,
        _ => 64,
    }
}

/// An underflow is a result that is inexact and, rounded with an unbounded
/// exponent, below the smallest normal number. Hosts can test the exact value.
#[test]
fn results_next_to_the_smallest_normal_number_match_direct_execution() {
    let mut harts = Harts::new(Xlen::Rv64);
    let mut underflows = [0u32; 2];
    for (format, fraction, bias) in FORMATS {
        let (least, one) = (1u64 << fraction, bias << fraction);
        let sign = match format {
            0 => 1u64 << 31,
            2 => 1 << 15,
            _ => 1 << 63,
        };
        let operation = |funct5: u32, rs2| r_type(0x53, DYNAMIC, funct5 << 2 | format, 10, 11, rs2);
        let product = operation(0b00010, 12);
        let quotient = operation(0b00011, 12);
        let sum = |opcode| r_type(opcode, DYNAMIC, 13 << 2 | format, 10, 11, 12);
        let mut words = vec![product, quotient];
        words.extend([0x43, 0x47, 0x4b, 0x4f].map(sum));
        // Conversions from the wider formats.
        words.extend(FORMATS.iter().filter(|wide| wide.1 > fraction).map(|wide| {
            let source = wide.0;
            operation(0b01000, source)
        }));
        for word in words {
            harts.set_code(&[word, READ_FCSR]);
            let source = (word >> 20 & 31, word >> 27);
            let wide = FORMATS
                .into_iter()
                .find(|wide| source == (wide.0, 0b01000) && word & 0x7f == 0x53);
            for mode in 0..5u32 {
                for case in 0..200u64 {
                    let (above, off, negative) = (case % 4, case / 4 % 25, case >= 100);
                    let mut state = State::new();
                    state.fcsr = mode << 5;
                    let (first, second) = match wide {
                        // Up to two units of the result around its smallest
                        // normal number, in steps of an eighth.
                        Some((_, wide_fraction, wide_bias)) => {
                            let exponent = wide_bias - bias + 1;
                            let step = 1 << (wide_fraction - fraction - 3);
                            let number = (exponent << wide_fraction) + 8 * step;
                            (number - off * step + above, 0)
                        }
                        None if word == quotient => (least + above, one + off),
                        None => (least + above, one - off),
                    };
                    let first = match wide {
                        Some((0, ..)) => first | u64::from(negative) << 31,
                        Some(_) => first | u64::from(negative) << 63,
                        None => first | if negative { sign } else { 0 },
                    };
                    let bits = format_bits(format);
                    let source_bits = wide.map_or(bits, |wide| format_bits(wide.0));
                    state.f[11] = boxed(source_bits, first);
                    state.f[12] = boxed(bits, second);
                    // The smallest subnormal number moves the result past the
                    // boundary, and zero keeps the product.
                    state.f[13] = boxed(bits, (off % 3 % 2) | (off % 2 * sign));
                    let what = || format!("{word:#010x} mode {mode} f {:x?}", &state.f[11..14]);
                    let result = harts.compare(&state, 2, &what);
                    let inexact = result.fcsr & 1 != 0;
                    if inexact {
                        underflows[usize::from(result.fcsr & 2 != 0)] += 1;
                    }
                }
            }
        }
    }
    // Both sides of the boundary occur.
    assert!(
        underflows.iter().all(|&count| count > 1_000),
        "{underflows:?}"
    );
}

/// An overflow is a result that, rounded with an unbounded exponent, is above
/// the largest number. A sum that rounds to the largest number is none, also
/// when it would round to infinity in another mode.
#[test]
fn sums_next_to_the_largest_number_match_direct_execution() {
    let mut harts = Harts::new(Xlen::Rv64);
    let mut overflows = [0u32; 2];
    for (format, fraction, bias) in FORMATS {
        let bits = format_bits(format);
        let sign = 1u64 << (bits - 1);
        let largest = ((2 * bias + 1) << fraction) - 1;
        let vtype = (bits.ilog2() - 3) << 3;
        // `count` eighths of the distance between the largest numbers.
        let eighths = |count: u64| {
            count.checked_ilog2().map_or(0, |leading| {
                let exponent = 2 * bias - u64::from(fraction) - 3 + u64::from(leading);
                exponent << fraction | (count << fraction >> leading) & ((1 << fraction) - 1)
            })
        };
        let words = [
            // FADD, FSUB of the negated number, and FMADD with a factor of 1.
            r_type(0x53, DYNAMIC, format, 10, 11, 12),
            r_type(0x53, DYNAMIC, 0b00001 << 2 | format, 10, 11, 13),
            r_type(0x43, DYNAMIC, 12 << 2 | format, 10, 11, 14),
            // VFADD.VV, VFADD.VF and VFSUB.VF of the negated number.
            r_type(0x57, 0b001, 1, VD, VS1, VS2),
            r_type(0x57, 0b101, 1, VD, 12, VS2),
            r_type(0x57, 0b101, 0b000010 << 1 | 1, VD, 13, VS2),
        ];
        for word in words {
            let code = [vsetivli(128 / bits, vtype), word, READ_FCSR];
            harts.set_code(&code);
            for case in 0..5 * 2 * 3 * 20u64 {
                let (count, below) = (case % 20, case / 20 % 3);
                let negative = if case / 60 % 2 != 0 { sign } else { 0 };
                let (first, second) = (largest - below | negative, eighths(count) | negative);
                let mut state = State::new();
                state.fcsr = ((case / 120) as u32) << 5;
                state.f[11] = boxed(bits, first);
                state.f[12] = boxed(bits, second);
                state.f[13] = boxed(bits, second ^ sign);
                state.f[14] = boxed(bits, bias << fraction);
                for element in 0..128 / bits as usize {
                    set_element(&mut state, VS2, bits, element, first);
                    set_element(&mut state, VS1, bits, element, second);
                }
                let what = || format!("{word:#010x} fcsr {:#x} {first:#x} {second:#x}", state.fcsr);
                let result = harts.compare(&state, code.len() as u64, &what);
                if result.fcsr & 1 != 0 {
                    overflows[usize::from(result.fcsr & 4 != 0)] += 1;
                }
            }
        }
    }
    // Both sides of the boundary occur.
    assert!(
        overflows.iter().all(|&count| count > 1_000),
        "{overflows:?}"
    );
}

/// The host computes whole registers. Neither the elements outside the mask nor
/// the ones after `vl` add a flag, and none is lost that a scalar operation has
/// raised before.
#[test]
fn special_inactive_elements_raise_no_flag() {
    let mut random = Random::seeded(0x1a4e_0002);
    let mut harts = Harts::new(Xlen::Rv64);
    // Division of x by y with the flags it raises: none, NX, DZ, OF and NX.
    let divisions = [
        (1f64, 1f64),
        (1.0, 3.0),
        (1.0, 0.0),
        (f64::MAX, f64::MIN_POSITIVE),
    ];
    const DIVIDE: u32 = 0b00011 << 2 | 1;
    let words = vector_words();
    let float = |word: &&u32| matches!(**word >> 12 & 7, 1 | 5);
    for word in words.iter().filter(float) {
        let mut instruction = word | VD << 7;
        if !has_no_second_source(*word) {
            instruction |= VS2 << 20;
        }
        if !has_selector(*word) {
            instruction |= if word >> 12 & 7 == 5 { 9 } else { VS1 } << 15;
        }
        for (vtype, most) in vector_types() {
            let bits = 8u32 << (vtype >> 3);
            if bits < 16 || most > 8 {
                continue;
            }
            for case in 0..scaled(8) {
                let masked = case % 4 != 0;
                // The operands that all elements share are then unused as well.
                let none_active = case % 4 == 3;
                let length = 1 + random.below(u64::from(most)) as u32;
                let code = [
                    r_type(0x53, DYNAMIC, DIVIDE, 4, 5, 6),
                    vsetivli(length, vtype),
                    if masked {
                        instruction & !(1 << 25)
                    } else {
                        instruction
                    },
                    READ_FCSR,
                ];
                harts.set_code(&code);
                let mut state = State::new();
                let (x, y) = random.pick(&divisions);
                state.f[5] = x.to_bits();
                state.f[6] = y.to_bits();
                let scalar = if none_active {
                    special(&mut random, bits)
                } else {
                    ordinary(&mut random, bits)
                };
                state.f[9] = boxed(bits, scalar);
                let mask = if none_active { 0 } else { random.next() };
                state.v[0] = mask.to_le_bytes().repeat(2).try_into().unwrap();
                let widths = [bits, (2 * bits).min(64)];
                for first in [VD, VS2, VS1] {
                    let width = random.pick(&widths);
                    for element in 0..(8 * VLENB) / (width as usize / 8) {
                        let active =
                            element < length as usize && (!masked || mask >> element & 1 != 0);
                        let value = if active || random.below(3) == 0 {
                            ordinary(&mut random, width)
                        } else {
                            special(&mut random, width)
                        };
                        set_element(&mut state, first, width, element, value);
                    }
                }
                let what =
                    || format!("{code:#010x?} vtype {vtype:#x} length {length} mask {mask:#x}");
                harts.compare(&state, 4, &what);
            }
        }
    }
}
