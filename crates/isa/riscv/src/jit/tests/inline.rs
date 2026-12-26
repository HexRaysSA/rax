//! Instruction forms and modes that need no call. The census accepts a helper
//! in its random states, so these tests name the forms.
//!
//! An x86-64 host without all extensions only compares the results.

use rax_model_riscv::{Isa, RiscVExit, Xlen, decode};
use rax_smir::optimize::OptLevel;

use super::super::helpers::calls;
use super::census::{Class, host_has_all_extensions, measure};
use super::config;
use super::walker::{CODE, DATA, Random, Sample, State, hart, place};

const SEED: u64 = 0x1_4115;
/// Random states for each form.
const STATES: usize = 16;

/// Vector types by their `SEW` and `LMUL` fields.
const M1: u64 = 0;
const M2: u64 = 1;
const M4: u64 = 2;
const M8: u64 = 3;
const MF2: u64 = 7;

/// Run `word` in random states that `change` completes. The result has to equal
/// direct execution and generated code must not call anything.
fn check(isa: Isa, word: u32, change: impl Fn(&mut Random, &mut State)) {
    let config = config(Xlen::Rv64, isa);
    let sample = Sample {
        config,
        insn: decode(word, Xlen::Rv64, &isa),
    };
    let mut random = Random::new(SEED ^ u64::from(word));
    let mut native = hart(config, SEED);
    let mut direct = hart(config, SEED);
    let initial = native.checkpoint_state();
    place(&mut direct, &sample.insn);
    for _ in 0..STATES {
        let mut state = State::typical(&mut random);
        change(&mut random, &mut state);
        let what = format!("{word:#010x} {:?} in {state:x?}", sample.insn.op);
        let (class, retired) = measure(&mut native, &initial, &state, &sample);
        assert!(retired, "{what}");
        if host_has_all_extensions() {
            assert_eq!(class, Class::Native, "{what}");
        }
        initial.clone().install_architectural(&mut direct);
        state.install(&mut direct);
        direct.set_pc(CODE);
        direct.step();
        for index in 0..32u8 {
            assert_eq!(native.x(index), direct.x(index), "x{index} {what}");
            assert_eq!(native.f(index), direct.f(index), "f{index} {what}");
            assert_eq!(native.vreg(index), direct.vreg(index), "v{index} {what}");
        }
        assert_eq!(native.fcsr(), direct.fcsr(), "fcsr {what}");
        assert_eq!(native.vcsr(), direct.vcsr(), "vcsr {what}");
        assert_eq!(native.vl(), direct.vl(), "vl {what}");
        assert_eq!(native.vtype(), direct.vtype(), "vtype {what}");
    }
}

/// `vtype` and a random length up to the largest one.
fn set_type(random: &mut Random, state: &mut State, sew: u64, lmul: u64) {
    let register = 16 >> sew;
    let most = match lmul {
        M1..=M8 => register << lmul,
        _ => register >> (8 - lmul),
    };
    state.vtype = sew << 3 | lmul;
    state.vl = if random.one_in(2) {
        most
    } else {
        1 + random.below(most)
    };
}

fn random_vectors(random: &mut Random, state: &mut State) {
    for lane in state.v.iter_mut().flat_map(|v| v.chunks_exact_mut(8)) {
        lane.copy_from_slice(&random.next().to_le_bytes());
    }
}

/// Set every element of `SEW` 16, 32 or 64 to the result of `element`.
fn fill(state: &mut State, sew: u64, mut element: impl FnMut() -> u64) {
    for lane in state
        .v
        .iter_mut()
        .flat_map(|v| v.chunks_exact_mut(1 << sew))
    {
        let bytes = element().to_le_bytes();
        lane.copy_from_slice(&bytes[..lane.len()]);
    }
}

const OPFVV: u32 = 1;

#[test]
fn classes_of_all_numbers_are_inline() {
    for (sew, significand) in [(1, 10), (2, 23), (3, 52)] {
        let sign = 1u64 << ((8 << sew) - 1);
        let infinity = sign - (1 << significand);
        let quiet = 1 << (significand - 1);
        let magnitudes = [
            0,
            1,
            (1 << significand) - 1,
            1 << significand,
            infinity - 1,
            infinity,
            infinity + 1,
            infinity + quiet - 1,
            infinity + quiet,
            sign - 1,
        ];
        for lmul in [M1, M8] {
            for unmasked in [false, true] {
                let word = op_v(0b010011, OPFVV, unmasked, 0b10000);
                check(Isa::rv64gc(), word, |random, state| {
                    set_type(random, state, sew, lmul);
                    fill(state, sew, || {
                        let magnitude = magnitudes[random.below(10) as usize];
                        magnitude | sign * random.below(2)
                    });
                });
            }
        }
    }
}

/// Estimates of normal numbers whose results are normal too.
#[test]
fn reciprocal_estimates_are_inline() {
    const RECIPROCAL_ROOT: u32 = 0b00100;
    const RECIPROCAL: u32 = 0b00101;
    for (sew, significand) in [(1, 10), (2, 23), (3, 52)] {
        let width = 8 << sew;
        let largest_exponent = (1u64 << (width - 1 - significand)) - 2;
        for form in [RECIPROCAL_ROOT, RECIPROCAL] {
            for lmul in [M1, M4] {
                for unmasked in [false, true] {
                    let word = op_v(0b010011, OPFVV, unmasked, form);
                    check(Isa::rv64gc(), word, |random, state| {
                        set_type(random, state, sew, lmul);
                        fill(state, sew, || {
                            // The reciprocals of the largest numbers are
                            // subnormal.
                            let (sign, most) = if form == RECIPROCAL {
                                (random.below(2), largest_exponent - 2)
                            } else {
                                (0, largest_exponent)
                            };
                            let exponent = [1, most, 1 + random.below(most)];
                            let exponent = exponent[random.below(3) as usize];
                            let fraction = random.next() >> (64 - significand);
                            sign << (width - 1) | exponent << significand | fraction
                        });
                    });
                }
            }
        }
    }
}

/// Results between the smallest normal and the largest finite number.
#[test]
fn rounding_to_odd_is_inline() {
    for lmul in [MF2, M1, M4] {
        for unmasked in [false, true] {
            for mode in 0..5 {
                let word = op_v(0b010010, OPFVV, unmasked, 0b10101);
                check(Isa::rv64gc(), word, |random, state| {
                    set_type(random, state, 2, lmul);
                    state.fcsr = mode << 5;
                    fill(state, 3, || {
                        let exponent = 0x3ff - 126 + 1 + random.below(252);
                        // Exact, a tie or arbitrary below the last place.
                        let below = [0, 1 << 28, random.next() >> 35][random.below(3) as usize];
                        let above = random.next() >> 12 & !((1 << 29) - 1);
                        random.below(2) << 63 | exponent << 52 | above | below
                    });
                });
            }
        }
    }
}

const OPFVF: u32 = 5;

/// Vector instructions with binary16 elements, except for `vfncvt.rod.f.f.w`,
/// on numbers from 2 up to 3 whose results are ordinary.
#[test]
fn binary16_vectors_are_inline() {
    let mut forms = Vec::new();
    // Sums, extrema, signs, comparisons, quotients, products, and the fused and
    // widening operations.
    let both = [
        0b000000, 0b000010, 0b000100, 0b000110, 0b001000, 0b001001, 0b001010, 0b011000, 0b011001,
        0b011011, 0b011100, 0b100000, 0b100100, 0b101000, 0b101001, 0b101010, 0b101011, 0b101100,
        0b101101, 0b101110, 0b101111, 0b110000, 0b110010, 0b110100, 0b110110, 0b111000, 0b111100,
        0b111101, 0b111110, 0b111111,
    ];
    for funct6 in both {
        forms.extend([(funct6, OPFVV, 16), (funct6, OPFVF, 16)]);
    }
    // Slides by one, reversed operands, and the reductions.
    for funct6 in [0b001110, 0b001111, 0b011101, 0b011111, 0b100001, 0b100111] {
        forms.push((funct6, OPFVF, 16));
    }
    for funct6 in [0b000001, 0b000011, 0b000101, 0b000111, 0b110001, 0b110011] {
        forms.push((funct6, OPFVV, 16));
    }
    // The square root and the conversions to and from integers and binary32.
    forms.push((0b010011, OPFVV, 0));
    for conversion in [0, 1, 6, 7, 8, 9, 12, 14, 15, 20] {
        forms.push((0b010010, OPFVV, conversion));
    }
    for (funct6, funct3, second) in forms {
        for lmul in [MF2, M1, M4] {
            for unmasked in [false, true] {
                let word = op_v(funct6, funct3, unmasked, second);
                check(Isa::rv64gc(), word, |random, state| {
                    set_type(random, state, 1, lmul);
                    fill_halves(random, state);
                });
            }
        }
    }
    // vfmerge.vfm, vfmv.v.f, vfmv.f.s and vfmv.s.f
    let merge = op_v(0b010111, OPFVF, false, 16);
    let splat = op_v(0b010111, OPFVF, true, 16) & !(31 << 20);
    let to_scalar = op_v(0b010000, OPFVV, true, 0);
    let from_scalar = op_v(0b010000, OPFVF, true, 16) & !(31 << 20);
    for word in [merge, splat, to_scalar, from_scalar] {
        check(Isa::rv64gc(), word, |random, state| {
            set_type(random, state, 1, M2);
            fill_halves(random, state);
        });
    }
}

/// Numbers from 2 up to 3, which are also numbers of binary32. The mask selects
/// element 0, because a reduction without elements copies a number.
fn fill_halves(random: &mut Random, state: &mut State) {
    fill(state, 1, || 0x4000 + random.below(0x0200));
    state.v[0][0] |= 1;
    state.f[16] = 0xffff_ffff_ffff_0000 | (0x4000 + random.below(0x0200));
}

/// Conversions between binary16 and integers of 8, 16 and 32 bits in the
/// rounding modes of the host. Binary16 rounds most of the integers.
#[test]
fn binary16_and_integers_convert_inline() {
    // The signed conversions, those that truncate and their `SEW` field.
    let to_integers = [(1, 1), (7, 1), (9, 1), (15, 1), (17, 0), (23, 0)];
    for (conversion, sew) in to_integers {
        for unsigned in [false, true] {
            for mode in 0..4 {
                let form = conversion - u32::from(unsigned);
                let word = op_v(0b010010, OPFVV, mode % 2 == 0, form);
                check(Isa::rv64gc(), word, |random, state| {
                    set_type(random, state, sew, M1);
                    state.fcsr = mode << 5;
                    // Up to 2^6 for bytes and up to 2^14 otherwise.
                    let exponents = if sew == 0 { 8 } else { 16 };
                    fill(state, 1, || {
                        let negative = !unsigned && random.one_in(2);
                        let exponent = random.below(exponents) as i32 - 2;
                        half(negative, exponent, random.below(1024))
                    });
                });
            }
        }
    }
    // The signed conversions, their `SEW` field and that of the integers.
    for (conversion, sew, integer) in [(11, 0, 0), (3, 1, 1), (19, 1, 2)] {
        for unsigned in [false, true] {
            for mode in 0..4 {
                let form = conversion - u32::from(unsigned);
                let word = op_v(0b010010, OPFVV, mode % 2 == 0, form);
                check(Isa::rv64gc(), word, |random, state| {
                    set_type(random, state, sew, M1);
                    state.fcsr = mode << 5;
                    fill(state, integer, || {
                        let value = random.below(32_000);
                        if unsigned || random.one_in(2) {
                            value
                        } else {
                            value.wrapping_neg()
                        }
                    });
                });
            }
        }
    }
}

/// Box the binary16 number `2^exponent * (1 + fraction / 1024)`. A subnormal
/// one has no fraction.
fn half(negative: bool, exponent: i32, fraction: u64) -> u64 {
    let magnitude = if exponent < -14 {
        1 << (exponent + 24)
    } else {
        ((exponent + 15) as u64) << 10 | fraction
    };
    0xffff_ffff_ffff_0000 | u64::from(negative) << 15 | magnitude
}

/// Many products lie halfway between two binary16 numbers, and the addend is so
/// small that binary32 would lose it.
#[test]
fn fused_binary16_operations_are_inline() {
    for opcode in [0x43, 0x47, 0x4b, 0x4f] {
        for mode in 0..4 {
            let word = 13 << 27 | 2 << 25 | 12 << 20 | 11 << 15 | 7 << 12 | 10 << 7 | opcode;
            check(Isa::rv64gc(), word, |random, state| {
                state.fcsr = mode << 5 | random.below(2) as u32;
                let exponents = [random.below(7) as i32, random.below(5) as i32];
                let factor = [0x200, 0, random.below(1024)][random.below(3) as usize];
                state.f[11] = half(random.one_in(2), exponents[0], random.below(1024));
                state.f[12] = half(random.one_in(2), exponents[1], factor);
                // Less than half of the product.
                let range = (exponents[0] + exponents[1] - 1 + 24) as u64;
                let exponent = [0, random.below(range)][random.below(2) as usize] as i32 - 24;
                state.f[13] = half(random.one_in(2), exponent, random.below(1024));
            });
        }
    }
}

/// Numbers next to and halfway between two binary16 numbers, some of which
/// differ only in the lowest bit of binary64.
#[test]
fn binary64_to_binary16_is_inline() {
    for mode in 0..4 {
        let word = 0b0100010 << 25 | 1 << 20 | 11 << 15 | 7 << 12 | 10 << 7 | 0x53;
        check(Isa::rv64gc(), word, |random, state| {
            state.fcsr = mode << 5 | random.below(2) as u32;
            let exponent = 0x3ff - 13 + random.below(28);
            let above = random.below(1023) << 42;
            let below = [0, 1 << 41, random.next() >> 22][random.below(3) as usize];
            let last = random.below(3).wrapping_sub(1);
            let magnitude = (exponent << 52 | above | below).wrapping_add(last);
            state.f[11] = random.below(2) << 63 | magnitude;
        });
    }
}

/// Vector types and lengths from registers, including those that share a
/// register with the result.
#[test]
fn vector_types_from_registers_are_inline() {
    let types = (0..0x100u64).filter(|vtype| {
        let (sew, lmul) = (vtype >> 3 & 7, vtype & 7);
        sew < 4 && lmul != 4 && (lmul < 4 || 16 >> (8 - lmul) >> sew != 0)
    });
    for vtype in types {
        for (rd, rs1, rs2) in [
            (5, 6, 7),
            (5, 5, 5),
            (0, 6, 7),
            (5, 0, 5),
            (0, 0, 7),
            (6, 6, 7),
        ] {
            let word = 0x8000_7057 | rs2 << 20 | rs1 << 15 | rd << 7;
            check(Isa::rv64gc(), word, |random, state| {
                state.x[rs1 as usize] =
                    [0, 1, random.below(200), random.next()][random.below(4) as usize];
                state.x[0] = 0;
                state.x[rs2 as usize] = vtype;
            });
        }
    }
}

/// Slides by a register and gathers in groups of every length.
#[test]
fn permutations_of_all_groups_are_inline() {
    const OPIVV: u32 = 0;
    const OPIVX: u32 = 4;
    let slide_up = op_v(0b001110, OPIVX, true, 16);
    let slide_down = op_v(0b001111, OPIVX, true, 16);
    let in_place = slide_down & !(31 << 7) | 8 << 7;
    let gather = op_v(0b001100, OPIVV, true, 16);
    let gather_one = op_v(0b001100, OPIVX, true, 16);
    let gather_16 = op_v(0b001110, OPIVV, true, 16);
    for sew in 0..4 {
        for lmul in [MF2, M1, M2, M4, M8] {
            if lmul == MF2 && sew == 3 {
                continue;
            }
            let most = if lmul == MF2 { 8 } else { 16 << lmul } >> sew;
            for word in [
                slide_up, slide_down, in_place, gather, gather_one, gather_16,
            ] {
                // The 16-bit indices for bytes would need 16 registers.
                if word == gather_16 && sew == 0 && lmul == M8 {
                    continue;
                }
                for unmasked in [false, true] {
                    let word = word & !(1 << 25) | u32::from(unmasked) << 25;
                    check(Isa::rv64gc(), word, |random, state| {
                        random_vectors(random, state);
                        set_type(random, state, sew, lmul);
                        let amounts = [0, most - 1, most, random.below(most), random.next()];
                        state.x[16] = amounts[random.below(5) as usize];
                        if random.one_in(4) {
                            return;
                        }
                        // Element numbers in and next to the group.
                        let numbers = state.v[16..24].iter_mut();
                        for bytes in numbers.flat_map(|v| v.chunks_exact_mut(1 << sew)) {
                            let number = random.below(most + 2).to_le_bytes();
                            bytes.copy_from_slice(&number[..bytes.len()]);
                        }
                    });
                }
            }
        }
    }
}

/// Groups of 128 elements, whose masks need two host registers.
#[test]
fn groups_of_128_elements_are_inline() {
    const OPIVV: u32 = 0;
    const OPMVV: u32 = 2;
    const OPIVI: u32 = 3;
    const OPIVX: u32 = 4;
    const OPMVX: u32 = 6;
    let mut words = Vec::new();
    for unmasked in [false, true] {
        // Saturating sums, differences and products.
        for funct6 in [0b100000, 0b100001, 0b100010, 0b100011, 0b100111] {
            words.push(op_v(funct6, OPIVV, unmasked, 16));
            words.push(op_v(funct6, OPIVX, unmasked, 16));
        }
        words.push(op_v(0b100001, OPIVI, unmasked, 31));
        // vmsbf.m, vmsif.m, vmsof.m and viota.m
        for form in [0b00001, 0b00011, 0b00010, 0b10000] {
            words.push(op_v(0b010100, OPMVV, unmasked, form));
        }
        // vslide1up.vx and vslide1down.vx
        words.push(op_v(0b001110, OPMVX, unmasked, 16));
        words.push(op_v(0b001111, OPMVX, unmasked, 16));
    }
    // vcompress.vm
    words.push(op_v(0b010111, OPMVV, true, 16));
    for word in words {
        for sparse in [false, true] {
            check(Isa::rv64gc(), word, |random, state| {
                set_type(random, state, 0, M8);
                random_vectors(random, state);
                if sparse {
                    // Few set bits, and few saturated elements.
                    fill(state, 3, || {
                        let bit = 1 << random.below(64);
                        [0, 0, 0, bit][random.below(4) as usize]
                    });
                }
                state.x[16] = random.next();
                state.vcsr = random.below(2);
            });
        }
    }
}

/// The products that a mask selects belong to words of all vector types.
#[test]
fn dot_products_of_bytes_are_inline() {
    let isa = Isa {
        xthead: true,
        ..Isa::rv64gc()
    };
    // Bit 0 selects a scalar first operand.
    for funct6 in [0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x27] {
        for lmul in [M1, M2, M4, M8] {
            for unmasked in [false, true] {
                let word = op_v(funct6, 6, unmasked, 16) & !0x7f | 0x0b;
                check(isa, word, |random, state| {
                    set_type(random, state, 2, lmul);
                    random_vectors(random, state);
                    state.x[16] = random.next();
                });
            }
        }
    }
}

/// `amocas.q` with memory that equals the expected value in both halves, in one
/// or in none.
#[test]
fn swaps_of_sixteen_bytes_are_inline() {
    // `rd`, `rs1` and `rs2`. A pair that begins with `x0` is zero, and the
    // address can be in either pair.
    const REGISTERS: [[usize; 3]; 10] = [
        [6, 10, 12],
        [28, 5, 30],
        [6, 10, 6],
        [10, 10, 12],
        [10, 11, 12],
        [12, 10, 10],
        [12, 11, 10],
        [0, 10, 12],
        [6, 10, 0],
        [0, 10, 0],
    ];
    let config = config(Xlen::Rv64, Isa::rv64gc());
    let mut random = Random::new(SEED);
    let mut native = hart(config, SEED);
    let mut direct = hart(config, SEED);
    let initial = native.checkpoint_state();
    for (registers, ordering) in REGISTERS.iter().flat_map(|r| (0..4).map(move |o| (r, o))) {
        let &[rd, rs1, rs2] = registers;
        let word = 0b00101 << 27
            | ordering << 25
            | (rs2 as u32) << 20
            | (rs1 as u32) << 15
            | 0b100 << 12
            | (rd as u32) << 7
            | 0x2f;
        let insn = decode(word, Xlen::Rv64, &config.isa);
        place(&mut native, &insn);
        place(&mut direct, &insn);
        for attempt in 0..9 {
            let mut state = State::typical(&mut random);
            let address = DATA + 16 * random.below(64);
            state.x[0] = 0;
            state.x[rs1] = address;
            let mut expected = [0; 2];
            if rd != 0 {
                expected.copy_from_slice(&state.x[rd..rd + 2]);
            }
            let memory = [
                expected[0] ^ (attempt & 1),
                expected[1] ^ (attempt >> 1 & 1) << 63,
            ];
            for cpu in [&mut native, &mut direct] {
                initial.clone().install_architectural(cpu);
                state.install(cpu);
                cpu.set_pc(CODE);
                cpu.write_memory(address, &memory[0].to_le_bytes()).unwrap();
                cpu.write_memory(address + 8, &memory[1].to_le_bytes())
                    .unwrap();
            }
            let what = format!("{registers:?} {word:#010x} {memory:x?} in {state:x?}");
            let before = calls();
            assert_eq!(
                native.run_jit(1, OptLevel::O2),
                RiscVExit::Continue,
                "{what}"
            );
            // The first access fills the inline TLB.
            if attempt != 0 && host_has_all_extensions() {
                assert_eq!(calls(), before, "{what}");
            }
            assert_eq!(direct.step(), RiscVExit::Continue, "{what}");
            for index in 0..32u8 {
                assert_eq!(native.x(index), direct.x(index), "x{index} {what}");
            }
            let contents = [&native, &direct].map(|cpu| {
                let mut bytes = [0; 1024];
                cpu.read_memory(DATA, &mut bytes).unwrap();
                bytes
            });
            assert!(contents[0] == contents[1], "memory of {what}");
        }
    }
}

/// Shifts by one amount and by different amounts, which only x86-64 lacks for
/// small elements.
#[test]
fn shifts_of_every_element_size_are_inline() {
    const OPIVV: u32 = 0;
    const OPIVI: u32 = 3;
    const OPIVX: u32 = 4;
    // vsll, vsrl, vsra, vnsrl and vnsra with their largest element size.
    let forms = [
        (0b100101, 3),
        (0b101000, 3),
        (0b101001, 3),
        (0b101100, 2),
        (0b101101, 2),
    ];
    for (funct6, widest) in forms {
        for funct3 in [OPIVV, OPIVX, OPIVI] {
            for sew in 0..=widest {
                for unmasked in [false, true] {
                    let word = op_v(funct6, funct3, unmasked, 16 + sew as u32);
                    check(Isa::rv64gc(), word, |random, state| {
                        set_type(random, state, sew, M1);
                        random_vectors(random, state);
                    });
                }
            }
        }
    }
}

/// OP-V word with `vs2` = 8, the `vs1`, `rs1` or immediate field `second` and
/// `vd` = 24.
fn op_v(funct6: u32, funct3: u32, unmasked: bool, second: u32) -> u32 {
    funct6 << 26
        | u32::from(unmasked) << 25
        | 8 << 20
        | second << 15
        | funct3 << 12
        | 24 << 7
        | 0x57
}

#[test]
fn every_fixed_point_rounding_mode_is_inline() {
    const OPIVV: u32 = 0;
    const OPMVV: u32 = 2;
    const OPIVI: u32 = 3;
    const OPIVX: u32 = 4;
    const OPMVX: u32 = 6;
    // Averages, rounding shifts, clips and the fractional product. The last
    // field is the largest element size.
    let mut forms = Vec::new();
    for funct6 in 0b001000..=0b001011 {
        forms.extend([(funct6, OPMVV, 3), (funct6, OPMVX, 3)]);
    }
    for (funct6, widest) in [(0b101010, 3), (0b101011, 3), (0b101110, 2), (0b101111, 2)] {
        forms.extend([OPIVV, OPIVX, OPIVI].map(|funct3| (funct6, funct3, widest)));
    }
    forms.extend([(0b100111, OPIVV, 2), (0b100111, OPIVX, 2)]);
    for (funct6, funct3, widest) in forms {
        for sew in 0..=widest {
            for vxrm in 0..4 {
                let second = if funct3 == OPIVI { 5 } else { 16 };
                let word = op_v(funct6, funct3, vxrm % 2 == 0, second);
                check(Isa::rv64gc(), word, |random, state| {
                    set_type(random, state, sew, M2);
                    random_vectors(random, state);
                    state.vcsr = vxrm << 1 | random.below(2);
                });
            }
        }
    }
}
