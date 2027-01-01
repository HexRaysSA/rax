//! Every lane operation of the builder against a scalar model, on the
//! instruction set of this host.
use super::*;
use crate::ir::ops::{HvxArithmeticOp, HvxBinary, HvxConvertOp, HvxQFloat, HvxQInputs};
use rax_model_hexagon::fp::qfloat::{QF16, QF32, QFormat};

type Line = [u8; 128];

pub(super) const RESULT: usize = 3 * LINE;
pub(super) const COUNT: usize = 4 * LINE;
/// Cell with the scalar, reduced to an offset of a line in the inputs.
pub(super) const OFFSET: usize = COUNT + 1;
const OFFSETS: usize = 257;
/// The values of a run are the same in all runs.
const SEED: u64 = 0x0f1e_2d3c_4b5a_6978;

pub(super) fn random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Random bytes mixed with the limits of all lane widths.
fn lines(state: &mut u64) -> [Line; 3] {
    const LIMITS: [u32; 8] = [
        0,
        0xffff_ffff,
        0x8000_0000,
        0x7fff_ffff,
        0x8000_8000,
        0x7fff_7fff,
        0x8080_8080,
        0x7f7f_7f7f,
    ];
    std::array::from_fn(|_| {
        let mut line = [0; 128];
        for word in line.chunks_exact_mut(4) {
            let value = match random(state) % 4 {
                0 => LIMITS[random(state) as usize % 8],
                1 => (random(state) as u32 & 0x0f0f_0f0f).wrapping_sub(0x0707_0707),
                _ => random(state) as u32,
            };
            word.copy_from_slice(&value.to_le_bytes());
        }
        line
    })
}

fn get(line: &[u8], bits: u8, index: usize) -> u64 {
    let bytes = usize::from(bits / 8);
    let mut value = [0; 8];
    value[..bytes].copy_from_slice(&line[index * bytes..][..bytes]);
    u64::from_le_bytes(value)
}

fn put(line: &mut [u8], bits: u8, index: usize, value: u64) {
    let bytes = usize::from(bits / 8);
    line[index * bytes..][..bytes].copy_from_slice(&value.to_le_bytes()[..bytes]);
}

/// Exact value of a lane.
fn number(value: u64, bits: u8, signed: bool) -> i128 {
    let shifted = value << (64 - bits);
    if signed {
        (shifted as i64 >> (64 - bits)).into()
    } else {
        (shifted >> (64 - bits)).into()
    }
}

fn limit(value: i128, bits: u8, signed: bool) -> u64 {
    let (low, high) = if signed {
        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
    } else {
        (0, (1i128 << bits) - 1)
    };
    value.clamp(low, high) as u64
}

/// The instruction sets of this host, one for each block size, and that of a host
/// without AVX.
pub(super) fn machines() -> Vec<Machine> {
    let mut machines = Vec::new();
    if cfg!(target_arch = "x86_64") && Machine::select(None).is_some() {
        machines.push(Machine::Sse);
    }
    for blocks in [128, 256, 512] {
        if let Some(machine) = Machine::select(Some(blocks))
            && !machines.contains(&machine)
        {
            machines.push(machine);
        }
    }
    machines
}

/// Run a kernel over three random lines with the scalar in [`COUNT`]. A
/// vertical one has blocks of all sizes.
fn run(
    vertical: bool,
    label: &str,
    build: impl Fn(&mut Kernel, usize, [V; 3]) -> V,
    model: impl Fn(&[Line; 3], u64, &mut Line),
) {
    run_with(vertical, label, 64, lines, build, model);
}

/// The same with a number of runs and a source of the lines.
fn run_with(
    vertical: bool,
    label: &str,
    rounds: u64,
    lines: impl Fn(&mut u64) -> [Line; 3],
    build: impl Fn(&mut Kernel, usize, [V; 3]) -> V,
    model: impl Fn(&[Line; 3], u64, &mut Line),
) {
    for machine in machines() {
        let mut kernel = Kernel::new(machine, vertical);
        for block in 0..kernel.blocks() {
            let values = [0, 1, 2].map(|line| kernel.load(line * LINE, block));
            let value = build(&mut kernel, block, values);
            kernel.store(RESULT, block, value);
        }
        let label = format!("{label} on {machine:?}");
        if vertical {
            compare(&kernel, &label, rounds, &lines, &model);
            continue;
        }
        let kernel = kernel.widened();
        let label = format!("{label} in {} blocks", kernel.blocks());
        compare(&kernel, &label, rounds, &lines, &model);
    }
}

fn compare(
    kernel: &Kernel,
    label: &str,
    rounds: u64,
    lines: impl Fn(&mut u64) -> [Line; 3],
    model: impl Fn(&[Line; 3], u64, &mut Line),
) {
    let mut code = CodeBuffer::new();
    let emitted = kernel.emit(&mut code, Hosts::default());
    assert!(emitted.is_some(), "registers of {label}");
    if cfg!(target_arch = "aarch64") {
        code.emit_u32(0xd65f_03c0);
    } else {
        code.emit_u8(0xc3);
    }
    let mapping = ExecutableMemory::new(code.as_slice()).unwrap();
    let mut state = SEED;
    for round in 0..rounds {
        let input = lines(&mut state);
        let scalar = if round < 40 {
            round
        } else {
            random(&mut state)
        };
        let mut frame = vec![0u64; COUNT + 2];
        for (cells, bytes) in frame.chunks_exact_mut(LINE).zip(&input) {
            for (cell, bytes) in cells.iter_mut().zip(bytes.chunks_exact(8)) {
                *cell = u64::from_le_bytes(bytes.try_into().unwrap());
            }
        }
        frame[COUNT] = scalar;
        frame[OFFSET] = scalar % OFFSETS as u64;
        // SAFETY: the code only accesses the four lines and the scalar of the
        // frame, and returns with all kept registers unchanged.
        unsafe { mapping.run_hexagon(&mut frame) };
        let mut expected = [0; 128];
        model(&input, scalar, &mut expected);
        for (index, cell) in frame[RESULT..RESULT + LINE].iter().enumerate() {
            let expected = u64::from_le_bytes(expected[8 * index..][..8].try_into().unwrap());
            assert_eq!(
                *cell,
                expected,
                "{label}, cell {index}, scalar {scalar:#x}, input {:x?}",
                input.map(|line| get(&line, 64, index))
            );
        }
    }
}

/// All block sizes of a vertical operation.
fn vertical(
    label: &str,
    build: impl Fn(&mut Kernel, [V; 3]) -> V,
    model: impl Fn(&[Line; 3], u64, &mut Line),
) {
    run(true, label, |k, _, values| build(k, values), &model);
}

/// A result lane that only depends on the lanes at its position.
fn lanes(
    label: &str,
    bits: u8,
    build: impl Fn(&mut Kernel, [V; 3]) -> V,
    model: impl Fn([u64; 3], u64) -> u64,
) {
    let line = |input: &[Line; 3], scalar, result: &mut Line| {
        for index in 0..1024 / usize::from(bits) {
            let values = input.each_ref().map(|line| get(line, bits, index));
            put(result, bits, index, model(values, scalar));
        }
    };
    vertical(&format!("{label} of {bits} bits"), build, line);
}

#[test]
fn arithmetic_matches_exact_numbers() {
    for bits in [8, 16, 32] {
        type Build = fn(&mut Kernel, u8, V, V) -> V;
        type Model = fn(u64, u64) -> u64;
        let modular: [(&str, Build, Model); 6] = [
            ("add", |k, w, a, b| k.add(w, a, b), u64::wrapping_add),
            ("sub", |k, w, a, b| k.sub(w, a, b), u64::wrapping_sub),
            ("mul", |k, w, a, b| k.mul(w, a, b), u64::wrapping_mul),
            (
                "negate",
                |k, w, a, _| k.negate(w, a),
                |a, _| a.wrapping_neg(),
            ),
            (
                "ones",
                |k, w, a, _| k.count_ones(w, a),
                |a, _| a.count_ones().into(),
            ),
            (
                "equal",
                |k, w, a, b| k.equal(w, a, b),
                |a, b| u64::from(a == b).wrapping_neg(),
            ),
        ];
        for (label, build, model) in modular {
            lanes(
                label,
                bits,
                |k, [a, b, _]| build(k, bits, a, b),
                |[a, b, _], _| model(a, b),
            );
        }
        lanes(
            "abs",
            bits,
            |k, [a, ..]| k.abs(bits, a),
            |[a, ..], _| number(a, bits, true).unsigned_abs() as u64,
        );
        for signed in [false, true] {
            let n = move |value| number(value, bits, signed);
            type Build = fn(&mut Kernel, u8, bool, V, V) -> V;
            type Model = fn(i128, i128) -> i128;
            let exact: [(&str, Build, Model); 7] = [
                ("min", |k, w, s, a, b| k.min(w, s, a, b), |a, b| a.min(b)),
                ("max", |k, w, s, a, b| k.max(w, s, a, b), |a, b| a.max(b)),
                (
                    "average",
                    |k, w, s, a, b| k.average(w, s, false, a, b),
                    |a, b| (a + b) >> 1,
                ),
                (
                    "rounded average",
                    |k, w, s, a, b| k.average(w, s, true, a, b),
                    |a, b| (a + b + 1) >> 1,
                ),
                (
                    "halving sub",
                    |k, w, s, a, b| k.halving_sub(w, s, a, b),
                    |a, b| (a - b) >> 1,
                ),
                (
                    "difference",
                    |k, w, s, a, b| k.difference(w, s, a, b),
                    |a, b| (a - b).abs(),
                ),
                (
                    "greater",
                    |k, w, s, a, b| k.greater(w, s, a, b),
                    |a, b| -i128::from(a > b),
                ),
            ];
            for (label, build, model) in exact {
                lanes(
                    label,
                    bits,
                    |k, [a, b, _]| build(k, bits, signed, a, b),
                    |[a, b, _], _| model(n(a), n(b)) as u64,
                );
            }
            lanes(
                "saturated add",
                bits,
                |k, [a, b, _]| k.add_sat(bits, signed, a, b),
                |[a, b, _], _| limit(n(a) + n(b), bits, signed),
            );
            lanes(
                "saturated sub",
                bits,
                |k, [a, b, _]| k.sub_sat(bits, signed, a, b),
                |[a, b, _], _| limit(n(a) - n(b), bits, signed),
            );
        }
    }
    let sum = |values: [u64; 3], _| {
        let values = values.map(|value| number(value, 32, true));
        limit(values.iter().sum(), 32, true)
    };
    lanes("three", 32, |k, [a, b, c]| k.add_three_sat(a, b, c), sum);
}

#[test]
fn leading_bits_are_counted() {
    for bits in [8, 16, 32] {
        for signs in [false, true] {
            lanes(
                "leading bits",
                bits,
                |k, [a, ..]| k.count_leading(bits, signs, a),
                |[a, ..], _| {
                    let sign = number(a, bits, true) < 0;
                    let value = if signs && sign { !a } else { a };
                    let value = value << (64 - bits);
                    let zeros = value.leading_zeros().min(bits.into());
                    u64::from(zeros) - u64::from(signs)
                },
            );
        }
    }
}

#[test]
fn shifts_use_the_whole_range_of_counts() {
    let kinds = [Shift::Left, Shift::Right(false), Shift::Right(true)];
    let shifted = |shift: Shift, bits: u8, value: u64, count: u64| match shift {
        Shift::Left => (u128::from(value) << count) as u64,
        Shift::Right(signed) => (number(value, bits, signed) >> count) as u64,
    };
    for bits in [8, 16, 32] {
        for shift in kinds {
            for count in 0..bits {
                let scalar = Scalar::Constant(count.into());
                lanes(
                    &format!("{shift:?} by {count}"),
                    bits,
                    |k, [a, ..]| k.shift(shift, bits, a, scalar),
                    |[a, ..], _| shifted(shift, bits, a, count.into()),
                );
            }
            lanes(
                &format!("{shift:?} by a scalar"),
                bits,
                |k, [a, ..]| k.shift(shift, bits, a, Scalar::Cell(COUNT)),
                |[a, ..], count| shifted(shift, bits, a, count % u64::from(bits)),
            );
            if bits == 8 {
                continue;
            }
            lanes(
                &format!("{shift:?} by lanes"),
                bits,
                |k, [a, b, _]| {
                    let limit = k.fill(bits, bits.into());
                    let count = k.min(bits, false, b, limit);
                    k.shift_lanes(shift, bits, a, count)
                },
                |[a, b, _], _| shifted(shift, bits, a, b.min(bits.into())),
            );
        }
    }
    for shift in kinds {
        lanes(
            &format!("{shift:?} by lanes"),
            64,
            |k, [a, b, _]| {
                let limit = k.fill(64, 63);
                let count = k.and(b, limit);
                k.shift_lanes(shift, 64, a, count)
            },
            |[a, b, _], _| shifted(shift, 64, a, b & 63),
        );
    }
    for count in [1, 14, 16, 63] {
        for signed in [false, true] {
            lanes(
                "shift",
                64,
                |k, [a, ..]| k.shr(64, signed, a, count),
                |[a, ..], _| (number(a, 64, signed) >> count) as u64,
            );
        }
    }
}

/// The model computes with integers, so it does not depend on the host.
#[test]
fn numbers_match_the_model() {
    type Build = fn(&mut Kernel, V, V) -> V;
    let kinds: [(HvxBinary, Build); 3] = [
        (HvxBinary::Add, |k, a, b| k.float_add(a, b)),
        (HvxBinary::Subtract, |k, a, b| k.float_sub(a, b)),
        (HvxBinary::Multiply, |k, a, b| k.float_mul(a, b)),
    ];
    for (kind, build) in kinds {
        let model = HvxArithmeticOp::Single {
            dst: (),
            src: [(); 2],
            kind,
        };
        lanes(
            "arithmetic",
            32,
            |k, [a, b, _]| {
                let result = build(k, a, b);
                k.canonical(32, result)
            },
            |[a, b, _], _| model.word(a as u32, b as u32, [0; 2])[0].into(),
        );
    }
    for odd in [false, true] {
        let model = HvxConvertOp::HalfToSingle {
            dst: [(); 2],
            src: (),
        };
        lanes(
            "binary32 numbers",
            32,
            |k, [a, ..]| {
                let result = k.singles(odd, a);
                k.canonical(32, result)
            },
            |[a, ..], _| model.word(a as u32, 0)[usize::from(odd)].into(),
        );
    }
    let model = HvxConvertOp::SingleToHalf {
        dst: (),
        src: [(); 2],
    };
    lanes(
        "binary16 numbers",
        32,
        |k, [a, b, _]| {
            let result = k.halves(a, b);
            k.canonical(16, result)
        },
        |[a, b, _], _| model.word(a as u32, b as u32)[0].into(),
    );
    for (low, high) in [(-0x8000, 0x7fff), (0, 0xffff), (-0x80, 0x7f), (0, 0xff)] {
        lanes(
            "integers",
            32,
            |k, [a, ..]| k.singles_to_words(a, low as u64, high as u64),
            |[a, ..], _| {
                let value = f32::from_bits(a as u32);
                if value.is_nan() {
                    return high as u64;
                }
                (f64::from(value).round_ties_even() as i64).clamp(low, high) as u64
            },
        );
    }
}

/// Layout of a number, and whether it is an IEEE number.
type Layout = (QFormat, bool);

const HALF: Layout = (QF16, true);
const SINGLE: Layout = (QF32, true);

/// A number with an exponent close to a given one in most cases.
fn close_number(state: &mut u64, (q, ieee): Layout, center: u64) -> u32 {
    let greatest = u64::from(q.exponent_mask());
    let exponent = match random(state) % 8 {
        0 => 0,
        1 => greatest,
        2 => random(state) % (greatest + 1),
        _ => (center % (greatest + 1) + random(state) % 28)
            .saturating_sub(14)
            .min(greatest),
    } as u32;
    let sign = random(state) as u32 & 1;
    let shift = random(state) as u32 % (q.fraction + 1);
    let ones = (1u32 << q.fraction) - 1;
    let fraction = match random(state) % 6 {
        0 => ones >> shift,
        1 => ones << shift,
        2 => 1 << shift,
        3 => random(state) as u32 >> shift,
        _ => random(state) as u32,
    } & ones;
    if ieee {
        sign << (q.bits() - 1) | exponent << q.fraction | fraction
    } else {
        let stored = sign << q.fraction
            | if sign == 1 {
                !fraction & ones
            } else {
                fraction
            };
        stored << q.exponent_bits | exponent
    }
}

/// Numbers of three layouts whose exponents are close to each other in a lane.
fn number_lines(state: &mut u64, layouts: [Layout; 3]) -> [Line; 3] {
    let mut lines = [[0; 128]; 3];
    for index in 0..64 {
        let center = random(state);
        for (line, layout) in lines.iter_mut().zip(layouts) {
            let bits = layout.0.bits() as usize;
            if index < 1024 / bits {
                let number = close_number(state, layout, center);
                put(line, bits as u8, index, number.into());
            }
        }
    }
    lines
}

/// Compare one result of an arithmetic operation with the model.
fn compare_arithmetic(
    op: HvxArithmeticOp<()>,
    part: usize,
    layouts: [Layout; 3],
    build: impl Fn(&mut Kernel, [V; 3]) -> V,
) {
    run_with(
        true,
        &format!("{op:?}, result {part}"),
        4096,
        |state| number_lines(state, layouts),
        |k, _, values| build(k, values),
        |[a, b, c], _, result| {
            for index in 0..32 {
                let [a, b, c] = [a, b, c].map(|line| get(line, 32, index) as u32);
                put(result, 32, index, op.word(a, b, [c; 2])[part].into());
            }
        },
    );
}

/// QFloat inputs of an operation as layouts.
fn qfloat_layouts(q: QFormat, inputs: HvxQInputs) -> [Layout; 3] {
    let (first, second) = match inputs {
        HvxQInputs::QFloat => (false, false),
        HvxQInputs::Ieee => (true, true),
        HvxQInputs::Mixed => (false, true),
    };
    [(q, first), (q, second), (q, false)]
}

#[test]
fn qfloat_arithmetic_matches_the_model() {
    let kinds = [HvxBinary::Add, HvxBinary::Subtract, HvxBinary::Multiply];
    let mut operations = Vec::new();
    for inputs in [HvxQInputs::QFloat, HvxQInputs::Ieee, HvxQInputs::Mixed] {
        for kind in kinds {
            operations.push(HvxQFloat::Half { kind, inputs });
            if inputs != HvxQInputs::Mixed {
                let ieee = inputs == HvxQInputs::Ieee;
                operations.push(HvxQFloat::Single { kind, ieee });
            }
        }
        for part in [0, 1] {
            let op = HvxArithmeticOp::QFloatWiden {
                dst: [(); 2],
                src: [(); 2],
                inputs,
            };
            compare_arithmetic(op, part, qfloat_layouts(QF16, inputs), |k, [a, b, _]| {
                k.qfloat_widen(inputs, a, b)[part]
            });
        }
    }
    for subtract in [false, true] {
        operations.push(HvxQFloat::MixedSingle { subtract });
    }
    for op in operations {
        let (_, inputs, q) = op.details();
        let model = HvxArithmeticOp::QFloat {
            dst: (),
            src: [(); 2],
            op,
        };
        compare_arithmetic(model, 0, qfloat_layouts(q, inputs), |k, [a, b, _]| {
            k.qfloat(op, a, b)
        });
    }
}

#[test]
fn sums_with_one_rounding_match_the_model() {
    let model = HvxArithmeticOp::Dot {
        dst: (),
        src: [(); 2],
        accumulate: true,
    };
    // The exponents of the products and of the sum have different biases, so
    // most of the last terms are far away. The others are close enough.
    let products = |k: &mut Kernel, a, b| {
        [false, true].map(|odd| {
            let (a, b) = (k.singles(odd, a), k.singles(odd, b));
            k.float_mul(a, b)
        })
    };
    for last in [HALF, SINGLE, (QF32, false)] {
        compare_arithmetic(model, 0, [HALF, HALF, last], |k, [a, b, c]| {
            let [even, odd] = products(k, a, b);
            let sum = k.add_three(c, even, odd);
            k.canonical(32, sum)
        });
    }
    let model = HvxArithmeticOp::HalfAcc {
        dst: (),
        src: [(); 2],
    };
    compare_arithmetic(model, 0, [HALF; 3], |k, [a, b, c]| {
        let products = products(k, a, b);
        let [even, odd] = [false, true].map(|odd| {
            let old = k.singles(odd, c);
            k.add_odd(products[usize::from(odd)], old)
        });
        let result = k.halves(even, odd);
        k.canonical(16, result)
    });
}

#[test]
fn right_shifts_keep_the_lost_bits() {
    for bits in [16u8, 32] {
        // Three bits less than the lane.
        let value = move |a| number(a, bits, true) >> 3;
        lanes(
            "odd shift",
            bits,
            |k, [a, b, _]| {
                let a = k.shr(bits, true, a, 3);
                let count = k.shr(bits, false, b, bits - 6);
                k.shift_right_odd(bits, a, count)
            },
            |[a, b, _], _| {
                let count = (b >> (bits - 6)).min(63);
                let shifted = value(a) >> count;
                (shifted | i128::from(shifted << count != value(a))) as u64
            },
        );
    }
}

#[test]
fn widening_operations_use_even_and_odd_lanes() {
    for bits in [8u8, 16] {
        let wide = 2 * bits;
        // Exact lanes of a pair, and a result in their place.
        let model = |f: &dyn Fn([[u64; 2]; 3]) -> u64, input: &[Line; 3], result: &mut Line| {
            for index in 0..1024 / usize::from(wide) {
                let pairs = input
                    .each_ref()
                    .map(|line| [0, 1].map(|odd| get(line, bits, 2 * index + odd)));
                put(result, wide, index, f(pairs));
            }
        };
        for odd in [false, true] {
            let part = usize::from(odd);
            for signed in [false, true] {
                vertical(
                    &format!("extension of {bits} bits"),
                    |k, [a, ..]| {
                        if odd {
                            k.odd(bits, signed, a)
                        } else {
                            k.even(bits, signed, a)
                        }
                    },
                    |input, _, result| {
                        let f = |[a, ..]: [[u64; 2]; 3]| number(a[part], bits, signed) as u64;
                        model(&f, input, result);
                    },
                );
                for other in [false, true] {
                    vertical(
                        &format!("products of {bits} bits, {signed} {other}"),
                        |k, [a, b, _]| k.products(bits, odd, [signed, other], a, b),
                        |input, _, result| {
                            let f = |[a, b, _]: [[u64; 2]; 3]| {
                                let a = number(a[part], bits, signed);
                                (a * number(b[part], bits, other)) as u64
                            };
                            model(&f, input, result);
                        },
                    );
                }
            }
            vertical(
                &format!("merge of {bits} bits"),
                |k, [a, b, _]| {
                    if odd {
                        k.merge_high(bits, a, b)
                    } else {
                        k.merge(bits, a, b)
                    }
                },
                |input, _, result| {
                    model(&|[a, b, _]| a[part] | b[part] << bits, input, result);
                },
            );
        }
        for signed in [false, true] {
            vertical(
                &format!("sums of {bits} bits"),
                |k, [a, ..]| k.pair_sums(bits, signed, a),
                |input, _, result| {
                    let f = |[a, ..]: [[u64; 2]; 3]| {
                        let [x, y] = a.map(|value| number(value, bits, signed));
                        (x + y) as u64
                    };
                    model(&f, input, result);
                },
            );
            vertical(
                &format!("dot products of {bits} bits"),
                |k, [a, b, _]| k.dot_products(bits, [signed, true], a, b),
                |input, _, result| {
                    let f = |[a, b, _]: [[u64; 2]; 3]| {
                        let term = |n: usize| number(a[n], bits, signed) * number(b[n], bits, true);
                        (term(0) + term(1)) as u64
                    };
                    model(&f, input, result);
                },
            );
        }
    }
    for signed in [[false; 2], [true; 2], [false, true], [true, false]] {
        vertical(
            &format!("byte dot products {signed:?}"),
            |k, [a, b, _]| k.byte_dot_products(signed, a, b),
            |[a, b, _], _, result| {
                for index in 0..32 {
                    let term = |n: usize| {
                        let x = number(get(a, 8, 4 * index + n), 8, signed[0]);
                        x * number(get(b, 8, 4 * index + n), 8, signed[1])
                    };
                    put(result, 32, index, (0..4).map(term).sum::<i128>() as u64);
                }
            },
        );
    }
}

#[test]
fn products_of_halfwords_and_words_keep_their_high_bits() {
    lanes(
        "high products",
        16,
        |k, [a, b, _]| k.high_products(a, b),
        |[a, b, _], _| a * b >> 16,
    );
    for round in [false, true] {
        lanes(
            "doubled products",
            16,
            |k, [a, b, _]| k.doubled_products(round, a, b),
            |[a, b, _], _| {
                let full = 2 * number(a, 16, true) * number(b, 16, true);
                limit(full + if round { 0x8000 } else { 0 }, 32, true) >> 16
            },
        );
    }
    for signed in [false, true] {
        lanes(
            "word products",
            32,
            |k, [a, b, _]| {
                let products = k.word_products(signed, a, b);
                let upper = products.map(|value| k.shr(64, false, value, 32));
                k.merge_words(upper)
            },
            |[a, b, _], _| (number(a, 32, signed) * number(b, 32, signed) >> 32) as u64,
        );
    }
    lanes(
        "saturated sum",
        32,
        |k, [a, b, _]| {
            let (a, b) = (k.extend_words(a), k.extend_words(b));
            let sums = [0, 1].map(|part| k.add(64, a[part], b[part]));
            k.saturate_words(sums)
        },
        |[a, b, _], _| limit(number(a, 32, true) + number(b, 32, true), 32, true),
    );
}

#[test]
fn lane_moves_stay_in_order() {
    /// Model of one block from the lanes of two others.
    fn moves(
        label: &str,
        bits: u8,
        build: impl Fn(&mut Kernel, [V; 3]) -> V,
        model: impl Fn(&dyn Fn(usize) -> u64, &dyn Fn(usize) -> u64, usize) -> u64,
    ) {
        let count = 128 / usize::from(bits);
        run(
            false,
            &format!("{label} of {bits} bits"),
            |k, _, values| build(k, values),
            |[a, b, _], _, result| {
                for block in 0..8 {
                    let from = |line: &Line, index| get(line, bits, block * count + index);
                    for index in 0..count {
                        let value = model(&|n| from(a, n), &|n| from(b, n), index);
                        put(result, bits, block * count + index, value);
                    }
                }
            },
        );
    }
    for bits in [8, 16, 32, 64] {
        let half = 64 / usize::from(bits);
        for high in [false, true] {
            let first = if high { half } else { 0 };
            moves(
                "zip",
                bits,
                |k, [a, b, _]| {
                    if high {
                        k.zip_high(bits, a, b)
                    } else {
                        k.zip_low(bits, a, b)
                    }
                },
                |a, b, n| {
                    if n % 2 == 0 {
                        a(first + n / 2)
                    } else {
                        b(first + n / 2)
                    }
                },
            );
            if bits == 64 {
                continue;
            }
            let odd = usize::from(high);
            moves(
                "gather",
                bits,
                |k, [a, b, _]| {
                    if high {
                        k.gather_odd(bits, a, b)
                    } else {
                        k.gather_even(bits, a, b)
                    }
                },
                |a, b, n| {
                    if n < half {
                        a(2 * n + odd)
                    } else {
                        b(2 * (n - half) + odd)
                    }
                },
            );
            if bits == 32 {
                continue;
            }
            run(
                false,
                "saturated pack",
                |k, _, [a, b, _]| k.pack_sat(bits, high, a, b),
                |[a, b, _], _, result| {
                    for index in 0..1024 / usize::from(bits) {
                        let (block, lane) = (index / (2 * half), index % (2 * half));
                        let line = if lane < half { a } else { b };
                        let wide = get(line, 2 * bits, block * half + lane % half);
                        let value = limit(number(wide, 2 * bits, true), bits, high);
                        put(result, bits, index, value);
                    }
                },
            );
        }
    }
    for first in 0..=16 {
        moves(
            &format!("extract from {first}"),
            8,
            |k, [a, b, _]| k.extract(a, b, first),
            |a, b, n| match n + usize::from(first) {
                index @ 0..16 => a(index),
                index => b(index - 16),
            },
        );
    }
    moves(
        "lookup",
        8,
        |k, [a, b, _]| k.lookup(a, b),
        |a, b, n| match b(n) {
            index @ 0..16 => a(index as usize),
            _ => 0,
        },
    );
}

#[test]
fn scalars_and_windows_come_from_their_cells() {
    for bits in [8, 16, 32, 64] {
        lanes(
            "splat",
            bits,
            |k, _| k.splat(bits, Scalar::Cell(COUNT)),
            |_, scalar| scalar,
        );
        for value in [0, 1, 0x80, u64::MAX, 0x0102_0304_0506_0708, 0x7f7f] {
            lanes("fill", bits, |k, _| k.fill(bits, value), move |_, _| value);
        }
        for byte in (0..8).step_by(usize::from(bits / 8)) {
            vertical(
                "repeat",
                |k, _| k.repeat(bits, LINE, byte),
                |input, _, result| {
                    let lane = get(&input[1], bits, usize::from(byte / (bits / 8)));
                    for index in 0..1024 / usize::from(bits) {
                        put(result, bits, index, lane);
                    }
                },
            );
        }
    }
    run(
        false,
        "window",
        |k, block, _| k.window(0, OFFSET, block),
        |input, scalar, result| {
            let start = scalar as usize % OFFSETS;
            result.copy_from_slice(&input.as_flattened()[start..start + 128]);
        },
    );
}

#[test]
fn a_load_can_extend_its_lanes() {
    if Kernel::new(machines()[0], true).neon() {
        return;
    }
    for bits in [8, 16, 32] {
        for (signed, side) in [(false, 0), (false, 1), (true, 0), (true, 1)] {
            run(
                true,
                &format!("lanes of {bits} bits, signed {signed}, half {side}"),
                |k, block, _| k.load_extended(bits, signed, LINE, side * k.blocks() + block),
                |input, _, result| {
                    let count = 512 / usize::from(bits);
                    for index in 0..count {
                        let lane = get(&input[1], bits, side * count + index);
                        put(result, 2 * bits, index, number(lane, bits, signed) as u64);
                    }
                },
            );
        }
    }
}

#[test]
fn a_kernel_with_too_many_live_values_is_refused() {
    let Some(machine) = Machine::select(None) else {
        return;
    };
    let mut kernel = Kernel::new(machine, false);
    let sums: Vec<_> = (0..40)
        .map(|n| {
            let (a, b) = (kernel.load(0, n), kernel.load(0, n + 1));
            kernel.add(8, a, b)
        })
        .collect();
    // The first result needs all sums, and the others need them again.
    let mut total = sums[0];
    for &sum in &sums[1..] {
        total = kernel.add(8, total, sum);
    }
    for (n, &sum) in sums.iter().enumerate() {
        let result = kernel.xor(total, sum);
        kernel.store(RESULT, n, result);
    }
    assert!(!kernel.fits());
    let emitted = kernel.emit(&mut CodeBuffer::new(), Hosts::default());
    assert!(emitted.is_none());
}

/// Run code over a frame.
pub(super) fn execute(kernel: &Kernel, hosts: Hosts, frame: &mut [u64]) {
    let mut code = CodeBuffer::new();
    kernel.emit(&mut code, hosts).expect("registers");
    if cfg!(target_arch = "aarch64") {
        code.emit_u32(0xd65f_03c0);
    } else {
        code.emit_u8(0xc3);
    }
    let mapping = ExecutableMemory::new(code.as_slice()).unwrap();
    // SAFETY: the code of the tests only accesses the four lines of the
    // frame, and returns with all kept registers unchanged.
    unsafe { mapping.run_hexagon(frame) };
}

/// All loads from guest memory see it as it was in front of the packet, also
/// where a store replaces the same bytes.
#[test]
fn guest_lines_are_read_before_they_are_written() {
    const LOADED: usize = LINE;
    const SUM: usize = 2 * LINE;
    const HOST: u32 = 5;
    // The first line of the frame is the guest memory.
    let frame_register = if cfg!(target_arch = "aarch64") { 0 } else { 7 };
    for machine in machines() {
        for (ordered, vertical) in [(false, true), (false, false), (true, true), (true, false)] {
            let hosts = Hosts {
                registers: &[(3, 31), (HOST, frame_register)],
                ordered,
            };
            let load = Kernel::fetch_line(machine, HOST, LOADED);
            // Each block of the sum needs the opposite block of the load.
            let mut sum = Kernel::new(machine, vertical);
            for block in 0..sum.blocks() {
                let opposite = sum.blocks() - 1 - block;
                let (a, b) = (sum.load(LOADED, opposite), sum.load(RESULT, block));
                let value = sum.add(64, a, b);
                sum.store(SUM, block, value);
            }
            let cells = sum.cells();
            let store = Kernel::write_line(machine, HOST, SUM);
            let joined = load.join(&sum).and_then(|both| both.join(&store));
            let mut joined = joined.expect("registers");
            assert_eq!(joined.cells(), sum.cells());
            assert!(joined.reads_guest() && joined.writes_guest());
            assert!(joined.hosts().all(|host| host == HOST));

            let before: Vec<u64> = (0..COUNT as u64 + 2).map(|cell| cell * cell).collect();
            let mut expected = before.clone();
            for cell in 0..LINE {
                let opposite = (LINE - cells) - cell / cells * cells + cell % cells;
                let value = before[opposite] + before[RESULT + cell];
                expected[LOADED + cell] = before[cell];
                expected[SUM + cell] = value;
                expected[cell] = value;
            }
            let mut frame = before.clone();
            execute(&joined, hosts, &mut frame);
            assert_eq!(frame, expected);

            // Without a reader, the lines stay in registers.
            joined.drop_stores(|cells| (LOADED..RESULT).contains(&cells.start));
            expected[LOADED..RESULT].copy_from_slice(&before[LOADED..RESULT]);
            let mut frame = before.clone();
            execute(&joined, hosts, &mut frame);
            assert_eq!(frame, expected);
        }
    }
}

#[test]
fn copies_of_lines_have_blocks_of_all_sizes() {
    let machine = Machine::Avx512;
    for copy in [
        Kernel::fetch_line(machine, 1, LINE),
        Kernel::write_line(machine, 1, LINE),
    ] {
        assert_eq!((copy.cells(), copy.nodes.len()), (8, 4));
        for size in [2, 4] {
            let short = copy.resized(size).expect("copy");
            assert_eq!((short.cells(), short.nodes.len()), (size, 32 / size));
            let long = short.resized(8).expect("copy");
            assert_eq!(long.nodes, copy.nodes);
        }
    }
    let mut other = Kernel::new(machine, true);
    let value = other.fill(8, 1);
    other.store(0, 0, value);
    assert!(other.resized(2).is_none());
}

/// Two kernels that share lines have the same results after they join.
#[test]
fn a_joined_kernel_keeps_the_order_of_its_accesses() {
    const SECOND: usize = LINE;
    const THIRD: usize = 2 * LINE;
    for machine in machines() {
        // The third line gets the sum of the first two.
        let mut first = Kernel::new(machine, true);
        for block in 0..first.blocks() {
            let (a, b) = (first.load(0, block), first.load(SECOND, block));
            let sum = first.add(32, a, b);
            first.store(THIRD, block, sum);
        }
        // The first line gets the sum minus itself, and the last one the
        // difference of the sum and the old second line, which then changes.
        let mut second = Kernel::new(machine, true);
        for block in 0..second.blocks() {
            let (a, sum) = (second.load(0, block), second.load(THIRD, block));
            let difference = second.sub(32, sum, a);
            second.store(0, block, difference);
        }
        let mut third = Kernel::new(machine, true);
        for block in 0..third.blocks() {
            let (b, sum) = (third.load(SECOND, block), third.load(THIRD, block));
            let difference = third.sub(32, sum, b);
            third.store(RESULT, block, difference);
            let word = third.repeat(32, 0, 4);
            third.store(SECOND, block, word);
        }
        let mut joined = first.join(&second).and_then(|both| both.join(&third));
        let joined = joined.as_mut().expect("registers");
        joined.drop_stores(|cells| (THIRD..THIRD + LINE).contains(&cells.start));
        assert!(
            joined
                .writes()
                .all(|cells| cells.start / LINE != THIRD / LINE)
        );
        let loads = joined
            .nodes
            .iter()
            .filter(|node| matches!(node.op, Op::Load(_)));
        assert_eq!(loads.count(), 2 * joined.blocks());

        let mut frame: Vec<u64> = (0..COUNT as u64 + 2)
            .map(|cell| cell << 32 | (3 * cell + 1))
            .collect();
        let before = frame.clone();
        execute(joined, Hosts::default(), &mut frame);
        assert_eq!(frame[..LINE], before[SECOND..THIRD]);
        assert_eq!(frame[RESULT..RESULT + LINE], before[..LINE]);
        assert_eq!(frame[THIRD..RESULT], before[THIRD..RESULT]);
        // The word at byte 4 of the new first line is that of the old second.
        let word = before[SECOND] >> 32;
        assert_eq!(frame[SECOND..THIRD], [word << 32 | word; LINE]);
    }
}
