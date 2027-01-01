//! Operands whose exact result lies at or next to a point at which rounding, a
//! flag or the format of the result changes.
//!
//! Independent random numbers almost never have an exact result, a tie, a
//! cancellation or a result at an end of the exponent range. Here every operand
//! is chosen with the ones before it in mind, and most significands have few
//! bits of one kind.

use rax_model_riscv::float::{
    F16, F32, F64, Fmt, RoundingMode, sf_add, sf_div, sf_fma, sf_mul, sf_sub,
};

use super::special_lanes::{boxed, set_element};
use super::*;

const VD: u32 = 8;
const VS2: u32 = 16;
const VS1: u32 = 24;

/// An IEEE 754 binary format.
#[derive(Clone, Copy)]
struct Format {
    bits: u32,
    /// Explicit bits of the significand.
    significand: u32,
}

impl Format {
    fn new(bits: u32) -> Self {
        let significand = match bits {
            16 => 10,
            32 => 23,
            _ => 52,
        };
        Self { bits, significand }
    }

    /// The format of a scalar instruction by its number.
    fn of_field(field: u32) -> Self {
        Self::new(match field {
            0 => 32,
            1 => 64,
            _ => 16,
        })
    }

    fn bias(self) -> i64 {
        (1 << (self.bits - self.significand - 2)) - 1
    }

    /// Exponent field of the largest numbers.
    fn largest(self) -> i64 {
        2 * self.bias()
    }

    fn exponent_of(self, number: u64) -> i64 {
        (number >> self.significand) as i64 & (self.largest() + 1)
    }

    fn sign(self, random: &mut Random) -> u64 {
        random.below(2) << (self.bits - 1)
    }

    /// An exponent field at an end of the range, at the ends of the other formats
    /// and the integers, or at the last place of one of these.
    fn exponent(self, random: &mut Random) -> i64 {
        let bias = self.bias();
        let center = random.pick(&[
            bias,
            bias,
            1,
            self.largest(),
            bias / 2,
            bias + bias / 2,
            bias - 14,
            bias - 24,
            bias - 126,
            bias - 149,
            bias + 10,
            bias + 15,
            bias + 23,
            bias + 31,
            bias + 52,
            bias + 63,
            bias + 127,
        ]);
        center + random.below(5) as i64 - 2
    }

    fn fraction(self, random: &mut Random) -> u64 {
        let mut bit = || 1u64 << random.below(self.significand.into());
        let few = [bit(), bit(), bit()];
        let value = match random.below(7) {
            0 => 0,
            1 => few[0],
            2 => few[0] | few[1],
            3 => few[0] | few[1] | few[2],
            4 => !few[0],
            // Equal bits between two places.
            5 => few[0].wrapping_sub(few[1]),
            _ => random.next(),
        };
        value & ((1 << self.significand) - 1)
    }

    /// A number with an exponent field, or the closest one.
    fn number(self, random: &mut Random, exponent: i64) -> u64 {
        let field = exponent.clamp(0, self.largest()) as u64;
        self.sign(random) | field << self.significand | self.fraction(random)
    }

    fn any_number(self, random: &mut Random) -> u64 {
        let exponent = self.exponent(random);
        self.number(random, exponent)
    }

    /// `number` or one of the numbers next to it, with any sign.
    fn neighbor(self, random: &mut Random, number: u64) -> u64 {
        let magnitude = number & (u64::MAX >> (65 - self.bits));
        let distance = random.pick(&[-1i64, 0, 0, 0, 1]);
        self.sign(random) | magnitude.saturating_add_signed(distance)
    }

    fn model(self) -> Fmt {
        match self.bits {
            16 => F16,
            32 => F32,
            _ => F64,
        }
    }

    fn product(self, a: u64, b: u64) -> u64 {
        sf_mul(self.model(), a, b, RoundingMode::Rne, &mut 0)
    }

    /// A number, or almost a square.
    fn first(self, random: &mut Random) -> u64 {
        let number = self.any_number(random);
        if random.below(4) != 0 {
            return number;
        }
        let square = self.product(number, number);
        self.neighbor(random, square)
    }

    /// Second operand of a sum, a product or a quotient, and the number to add
    /// to a product.
    fn others(self, random: &mut Random, a: u64) -> [u64; 2] {
        let places = i64::from(self.significand);
        let near = random.below(5) as i64 - 2;
        let first = self.exponent_of(a);
        let result = random.pick(&[-places, 0, 1, self.bias(), self.largest()]);
        // The smallest normal number, half of it, 1 and the largest number.
        let least = 1u64 << self.significand;
        let infinity = (self.largest() as u64 + 1) << self.significand;
        let one = (self.bias() as u64) << self.significand;
        let target = random.pick(&[least, least, least / 2, one, infinity - 1]);
        let model = self.model();
        let b = match random.below(8) {
            // Terms of a sum that overlap or barely do not.
            0 => self.number(random, first + near),
            1 => self.number(random, first - places + near),
            2 => self.number(random, result + self.bias() - first + near),
            3 => self.number(random, first + self.bias() - result + near),
            4 => self.neighbor(random, a),
            5 => self.neighbor(random, sf_div(model, target, a, RoundingMode::Rne, &mut 0)),
            6 => self.neighbor(random, sf_div(model, a, target, RoundingMode::Rne, &mut 0)),
            _ => self.any_number(random),
        };
        let product = self.product(a, b);
        let exponent = self.exponent_of(product);
        let near = random.below(5) as i64 - 2;
        let c = match random.below(7) {
            0 | 1 => self.neighbor(random, product),
            2 => self.number(random, exponent + near),
            3 => self.number(random, exponent - places + near),
            4 => self.number(random, exponent + places + near),
            5 => self.neighbor(
                random,
                sf_sub(model, target, product, RoundingMode::Rne, &mut 0),
            ),
            _ => self.any_number(random),
        };
        [b, c]
    }
}

/// The model finds every kind of result among the operands of 20000 draws.
#[test]
fn operands_near_a_change_reach_every_kind_of_result() {
    const NX: u32 = 1;
    const UF: u32 = 2;
    const OF: u32 = 4;
    // Always these operands: a tie of a quotient is so rare that others can have none.
    let mut random = Random(0x7135_0004);
    for bits in [16, 32, 64] {
        let format = Format::new(bits);
        let least = 1 << format.significand;
        // Exact results, ties, underflows, overflows and results that rounding
        // raises to the smallest normal number.
        let mut found = [[0u32; 5]; 4];
        for _ in 0..20_000 {
            let a = format.first(&mut random);
            let [b, c] = format.others(&mut random, a);
            let model = format.model();
            let compute = |operation: usize, mode, flags: &mut u32| match operation {
                0 => sf_add(model, a, b, mode, flags),
                1 => sf_mul(model, a, b, mode, flags),
                2 => sf_div(model, a, b, mode, flags),
                _ => sf_fma(model, a, b, c, mode, flags),
            };
            for (operation, found) in found.iter_mut().enumerate() {
                let mut flags = 0;
                let result = compute(operation, RoundingMode::Rne, &mut flags);
                let away = compute(operation, RoundingMode::Rmm, &mut 0);
                let magnitude = result & (u64::MAX >> (65 - bits));
                found[0] += u32::from(flags == 0 && magnitude != 0);
                found[1] += u32::from(result != away);
                found[2] += u32::from(flags & UF != 0);
                found[3] += u32::from(flags & OF != 0);
                found[4] += u32::from(flags == NX && magnitude == least);
            }
        }
        let [sums, products, quotients, fused] = found;
        // A sum below the normal range is exact.
        assert!(sums[0].min(sums[1]).min(sums[3]) > 20, "{bits} {sums:?}");
        assert!(products.iter().min() > Some(&5), "{bits} {products:?}");
        // Only quotients below the normal range are ties, and none lies so close
        // to the smallest normal number.
        assert!(
            quotients[..4].iter().min() > Some(&0),
            "{bits} {quotients:?}"
        );
        assert!(fused.iter().min() > Some(&5), "{bits} {fused:?}");
    }
}

/// `word` with other registers, some of which are the same one.
fn with_registers(random: &mut Random, word: u32) -> u32 {
    let opcode = word & 0x7f;
    let rd = random.pick(&[10, 10, 11, 12, 13]);
    let mut word = word & !(31 << 7) | rd << 7;
    if random.below(8) == 0 && opcode != 0x53 {
        // A square, and the difference from it.
        word = word & !(31 << 20) | 11 << 20;
    }
    word
}

fn check_scalars(xlen: Xlen, seed: u64, cases: usize) {
    let mut harts = Harts::new(xlen);
    let mut random = Random::seeded(seed);
    for word in scalar_float_words(xlen) {
        let source = match word >> 25 {
            // Conversions name their source format in rs2.
            0b010_0000..=0b010_0011 => word >> 20 & 3,
            funct7 => funct7 & 3,
        };
        let format = Format::of_field(source);
        for _ in 0..2 {
            let word = with_registers(&mut random, word);
            harts.set_code(&[word]);
            for _ in 0..scaled(cases) {
                let mut state = State::new();
                let a = format.first(&mut random);
                let [b, c] = format.others(&mut random, a);
                for (n, value) in [(11, a), (12, b), (13, c)] {
                    state.f[n] = boxed(format.bits, value);
                }
                let integer = format.product(a, a) >> random.below(64);
                state.x[11] = match xlen {
                    Xlen::Rv32 => integer & 0xffff_ffff,
                    Xlen::Rv64 => integer,
                };
                state.fcsr = random.pick(&[0, 1, 2, 3, 4]) << 5 | random.pick(&[0, 1, 2, 3, 4, 31]);
                let initial = state.clone();
                harts.compare(&state, 1, &|| {
                    let op = decode(word, xlen, &full_isa()).op;
                    let (fcsr, integer) = (initial.fcsr, initial.x[11]);
                    format!(
                        "{op:?} {word:#010x} fcsr {fcsr:#x} f11.. {:#x?} x11 {integer:#x}",
                        &initial.f[11..14]
                    )
                });
            }
        }
    }
}

#[test]
fn scalar_results_near_a_change_match_direct_execution_on_rv64() {
    check_scalars(Xlen::Rv64, 0x7135_0001, 40);
}

#[test]
fn scalar_results_near_a_change_match_direct_execution_on_rv32() {
    check_scalars(Xlen::Rv32, 0x7135_0002, 10);
}

/// Fill the groups of the operands with related numbers. One of them, or the
/// addend, has elements of twice the size in some states.
fn fill_groups(random: &mut Random, state: &mut State, bits: u32) {
    const GROUP_BYTES: usize = 4 * VLENB;
    let format = Format::new(bits);
    let shared = format.first(random);
    state.f[9] = boxed(bits, shared);
    let has_scalar = random.below(2) == 0;
    // Every operand takes the place of every other one.
    let mut groups = [VS1, VS2, VD];
    groups.swap(0, random.below(3) as usize);
    groups.swap(1, 1 + random.below(2) as usize);
    for element in 0..GROUP_BYTES / (bits as usize / 8) {
        let a = if has_scalar {
            shared
        } else {
            format.first(random)
        };
        let [b, c] = format.others(random, a);
        for (group, value) in groups.into_iter().zip([a, b, c]) {
            set_element(state, group, bits, element, value);
        }
    }
    if bits == 64 {
        return;
    }
    let wide = Format::new(2 * bits);
    let group = random.pick(&[0, VS2, VD]);
    if group == 0 {
        return;
    }
    for element in 0..GROUP_BYTES / (bits as usize / 4) {
        let number = wide.any_number(random);
        set_element(state, group, wide.bits, element, number);
    }
}

#[test]
fn vector_results_near_a_change_match_direct_execution() {
    let mut harts = Harts::new(Xlen::Rv64);
    let mut random = Random::seeded(0x7135_0003);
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
        let types = vector_types();
        // Groups of up to two registers, so that the wide ones have up to four.
        let types = types
            .into_iter()
            .filter(|(vtype, _)| vtype >> 3 != 0 && !matches!(vtype & 7, 2 | 3));
        for (vtype, most) in types {
            let bits = 8 << (vtype >> 3);
            for masked in [false, true] {
                let mut code = [vsetvli(10, vtype), instruction];
                if masked {
                    code[1] &= !(1 << 25);
                }
                harts.set_code(&code);
                for _ in 0..scaled(12) {
                    let mut state = State::new();
                    fill_groups(&mut random, &mut state, bits);
                    state.x[10] = match random.below(4) {
                        0 => random.below(u64::from(most) + 1),
                        _ => u64::from(most),
                    };
                    state.v[0] = random.next().to_le_bytes().repeat(2).try_into().unwrap();
                    state.fcsr = random.pick(&[0, 0, 1, 2, 3, 4]) << 5 | random.pick(&[0, 1, 5]);
                    let initial = state.clone();
                    harts.compare(&state, 2, &|| {
                        let op = decode(instruction, Xlen::Rv64, &full_isa()).op;
                        let group = |first: u32| &initial.v[first as usize..][..2];
                        format!(
                            "{op:?} {code:#010x?} vtype {vtype:#x} length {} fcsr {:#x} f9 {:#x} \
                             v8 {:02x?} v16 {:02x?} v24 {:02x?} v0 {:02x?}",
                            initial.x[10],
                            initial.fcsr,
                            initial.f[9],
                            group(VD),
                            group(VS2),
                            group(VS1),
                            initial.v[0],
                        )
                    });
                }
            }
        }
    }
}
