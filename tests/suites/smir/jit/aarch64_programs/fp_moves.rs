//! FMOV and FCSEL: direct execution, SMIR interpretation, lowered code on
//! either host, and on AArch64 hosts the instruction itself.
//!
//! Expected results follow `aarch64_float_convert_int`,
//! `aarch64_float_arithmetic_unary` (FMOV between FP registers, `opc` = 00) and
//! `aarch64_float_move_fp_select` in `docs/architecture/arm/asl/arm_instrs.asl`.
//! A write to `V[d]` clears the register above the operand size, and a write to
//! `Vpart[d, 1]` keeps bits [63:0].

use rax::smir::ir::ops::OpKind;
use rax::smir::ir::types::{ArchReg, ArmReg, FunctionId, VReg, VecElementType};
use rax::smir::ir::{FunctionBuilder, Terminator};

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use super::expected_states::check_native;
use super::expected_states::{check, is_reserved};
use super::{CODE_ADDR, ProgramState, execute_smir, initial_state};

const ALL_ONES: [u64; 2] = [u64::MAX; 2];

/// An FMOV form between a general-purpose and an FP register.
struct GeneralMove {
    word: u32,
    name: &'static str,
    /// Bits of the general-purpose register that take part.
    integer_bits: u32,
    element_bits: u32,
    /// The doubleword of the vector register that is read or written.
    part: usize,
    to_general: bool,
}

const fn form(
    word: u32,
    name: &'static str,
    integer_bits: u32,
    element_bits: u32,
    part: usize,
    to_general: bool,
) -> GeneralMove {
    GeneralMove {
        word,
        name,
        integer_bits,
        element_bits,
        part,
        to_general,
    }
}

/// Encodings from `llvm-mc -triple=aarch64 -mattr=+fullfp16`.
const GENERAL_MOVES: &[GeneralMove] = &[
    form(0x1e26_0000, "fmov wd, sn", 32, 32, 0, true),
    form(0x1e27_0000, "fmov sd, wn", 32, 32, 0, false),
    form(0x9e66_0000, "fmov xd, dn", 64, 64, 0, true),
    form(0x9e67_0000, "fmov dd, xn", 64, 64, 0, false),
    form(0x9eae_0000, "fmov xd, vn.d[1]", 64, 64, 1, true),
    form(0x9eaf_0000, "fmov vd.d[1], xn", 64, 64, 1, false),
    form(0x1ee6_0000, "fmov wd, hn", 32, 16, 0, true),
    form(0x1ee7_0000, "fmov hd, wn", 32, 16, 0, false),
    form(0x9ee6_0000, "fmov xd, hn", 64, 16, 0, true),
    form(0x9ee7_0000, "fmov hd, xn", 64, 16, 0, false),
];

/// The `type` field of the scalar forms with the operand size it selects.
const SCALAR_TYPES: [(u32, u32); 3] = [(0b00, 32), (0b01, 64), (0b11, 16)];

fn low_bits(value: u64, bits: u32) -> u64 {
    value & (u64::MAX >> (64 - bits))
}

impl GeneralMove {
    fn expected(&self, rd: usize, rn: usize, initial: &ProgramState) -> ProgramState {
        let mut state = initial.clone();
        if self.to_general {
            // Register 31 is the zero register: the result is discarded.
            if rd != 31 {
                state.x[rd] = low_bits(initial.v[rn][self.part], self.element_bits);
            }
            return state;
        }
        let integer = if rn == 31 { 0 } else { initial.x[rn] };
        let element = low_bits(integer, self.integer_bits.min(self.element_bits));
        if self.part == 1 {
            state.v[rd][1] = element;
        } else {
            state.v[rd] = [element, 0];
        }
        state
    }
}

fn condition_holds(condition: u32, nzcv: u32) -> bool {
    let [n, z, c, v] = [31, 30, 29, 28].map(|bit| (nzcv >> bit) & 1 == 1);
    let result = match condition >> 1 {
        0b000 => z,
        0b001 => c,
        0b010 => n,
        0b011 => v,
        0b100 => c && !z,
        0b101 => n == v,
        0b110 => n == v && !z,
        _ => true,
    };
    // 0b1111 also always holds.
    if condition & 1 == 1 && condition != 0b1111 {
        !result
    } else {
        result
    }
}

/// Register patterns, each also with every bit of the destinations set.
fn initial_states(rd: usize) -> Vec<ProgramState> {
    [0, u64::MAX, 0x8080_7f7f_ffff_0001, 0x8123_abcd_4567_fedc]
        .into_iter()
        .flat_map(|pattern| {
            let distinct = initial_state(pattern);
            let mut preset = distinct.clone();
            preset.v[rd] = ALL_ONES;
            if rd < 31 {
                preset.x[rd] = u64::MAX;
            }
            [distinct, preset]
        })
        .collect()
}

#[test]
fn general_register_moves_copy_bits_and_treat_register_31_as_zero() {
    for form in GENERAL_MOVES {
        for (rd, rn) in [
            (0, 1),
            (5, 5),
            (31, 31),
            (31, 2),
            (2, 31),
            (18, 28),
            (28, 30),
            (30, 18),
        ] {
            let word = form.word | (rn << 5) | rd;
            let (rd, rn) = (rd as usize, rn as usize);
            let runs: Vec<_> = initial_states(rd)
                .into_iter()
                .map(|initial| {
                    let expected = form.expected(rd, rn, &initial);
                    (initial, expected)
                })
                .collect();
            let general = if form.to_general { rd } else { rn };
            let case = format!("{}, d={rd}, n={rn}", form.name);
            check(&[word], &runs, is_reserved(general), &case);
        }
    }
}

#[test]
fn register_moves_copy_one_element_and_clear_the_rest() {
    for (ptype, bits) in SCALAR_TYPES {
        for (rd, rn) in [(0, 1), (5, 5), (31, 30), (0, 31)] {
            let word = 0x1e20_4000 | (ptype << 22) | (rn << 5) | rd;
            let runs: Vec<_> = initial_states(rd as usize)
                .into_iter()
                .map(|initial| {
                    let mut expected = initial.clone();
                    let element = low_bits(initial.v[rn as usize][0], bits);
                    expected.v[rd as usize] = [element, 0];
                    (initial, expected)
                })
                .collect();
            let case = format!("fmov of {bits} bits, d={rd}, n={rn}");
            check(&[word], &runs, false, &case);
        }
    }
}

#[test]
fn conditional_select_reads_both_sources_before_it_writes() {
    for (ptype, bits) in SCALAR_TYPES {
        // Every equality partition of Rd, Rn and Rm.
        for (rd, rn, rm) in [
            (0, 1, 2),
            (1, 1, 2),
            (2, 1, 2),
            (0, 1, 1),
            (1, 1, 1),
            (31, 31, 0),
            (31, 30, 31),
        ] {
            for condition in 0..16 {
                let word =
                    0x1e20_0c00 | (ptype << 22) | (rm << 16) | (condition << 12) | (rn << 5) | rd;
                let runs: Vec<_> = (0..16)
                    .map(|flags| {
                        let mut initial = initial_state(0x8123_abcd_4567_fedc);
                        initial.nzcv = flags << 28;
                        // Distinct sources with bits above every operand size.
                        initial.v[rm as usize] = [0x7766_5544_3322_1100, u64::MAX];
                        initial.v[rn as usize] = [0x8899_aabb_ccdd_eeff, u64::MAX];
                        if rd != rn && rd != rm {
                            initial.v[rd as usize] = ALL_ONES;
                        }
                        let selected = if condition_holds(condition, initial.nzcv) {
                            rn
                        } else {
                            rm
                        };
                        let mut expected = initial.clone();
                        let element = low_bits(initial.v[selected as usize][0], bits);
                        expected.v[rd as usize] = [element, 0];
                        (initial, expected)
                    })
                    .collect();
                let case = format!(
                    "fcsel of {bits} bits, d={rd}, n={rn}, m={rm}, condition {condition:#06b}"
                );
                check(&[word], &runs, false, &case);
            }
        }
    }
}

struct Sequence {
    name: &'static str,
    program: &'static [u32],
    /// The specified effect of the whole program.
    effect: fn(&mut ProgramState),
}

/// The optimizer sees several moves at once here: chains through both register
/// files, a source that is overwritten between a copy and its use, and flags
/// that only an FCSEL reads.
const SEQUENCES: &[Sequence] = &[
    Sequence {
        name: "copies through both register files",
        program: &[
            0x9e67_0021, // fmov d1, x1
            0x9e66_0021, // fmov x1, d1
            0x1e60_4021, // fmov d1, d1
            0x9eaf_0021, // fmov v1.d[1], x1
            0x9eae_0022, // fmov x2, v1.d[1]
            0x9100_0443, // add x3, x2, #1
        ],
        effect: |state| {
            let value = state.x[1];
            state.v[1] = [value, value];
            state.x[2] = value;
            state.x[3] = value.wrapping_add(1);
        },
    },
    Sequence {
        name: "a source that changes after it was copied",
        program: &[
            0x9e67_0021, // fmov d1, x1
            0x9100_0421, // add x1, x1, #1
            0x9e66_0022, // fmov x2, d1
            0x1e60_4024, // fmov d4, d1
            0x9e67_0021, // fmov d1, x1
            0x9e66_0083, // fmov x3, d4
        ],
        effect: |state| {
            let before = state.x[1];
            let after = before.wrapping_add(1);
            state.x[1] = after;
            state.x[2] = before;
            state.x[3] = before;
            state.v[1] = [after, 0];
            state.v[4] = [before, 0];
        },
    },
    Sequence {
        name: "the zero register on both sides",
        program: &[
            0x9e67_03e4, // fmov d4, xzr
            0x9eaf_03e5, // fmov v5.d[1], xzr
            0x9e66_003f, // fmov xzr, d1
            0x9e66_0082, // fmov x2, d4
        ],
        effect: |state| {
            state.v[4] = [0, 0];
            state.v[5][1] = 0;
            state.x[2] = 0;
        },
    },
    Sequence {
        name: "narrow moves of a wide value",
        program: &[
            0x9e67_0021, // fmov d1, x1
            0x1e26_0021, // fmov w1, s1
            0x1ee7_0021, // fmov h1, w1
            0x1ee6_0022, // fmov w2, h1
            0x1e27_0062, // fmov s2, w3
        ],
        effect: |state| {
            state.x[1] = low_bits(state.x[1], 32);
            state.x[2] = low_bits(state.x[1], 16);
            state.v[1] = [state.x[2], 0];
            state.v[2] = [low_bits(state.x[3], 32), 0];
        },
    },
    Sequence {
        name: "flags for a select",
        program: &[
            0xeb02_003f, // cmp x1, x2
            0x1e6b_8dce, // fcsel d14, d14, d11, hi
            0x1e61_4c41, // fcsel d1, d2, d1, mi
            0x1eed_1e10, // fcsel h16, h16, h13, ne
        ],
        effect: |state| {
            let (first, second) = (state.x[1], state.x[2]);
            let difference = first.wrapping_sub(second);
            let overflow = (first as i64).checked_sub(second as i64).is_none();
            let flags = [
                (31, (difference as i64) < 0),
                (30, first == second),
                (29, first >= second),
                (28, overflow),
            ];
            state.nzcv = flags
                .into_iter()
                .fold(0, |nzcv, (bit, set)| nzcv | u32::from(set) << bit);

            let higher = if first > second { 14 } else { 11 };
            state.v[14] = [state.v[higher][0], 0];
            let minus = if (difference as i64) < 0 { 2 } else { 1 };
            state.v[1] = [state.v[minus][0], 0];
            let not_equal = if first != second { 16 } else { 13 };
            state.v[16] = [low_bits(state.v[not_equal][0], 16), 0];
        },
    },
];

#[test]
fn optimized_sequences_have_their_specified_effect() {
    for sequence in SEQUENCES {
        let runs: Vec<_> = initial_states(1)
            .into_iter()
            .flat_map(|initial| {
                // Equal operands of the comparison, which no pattern has.
                let mut equal = initial.clone();
                equal.x[2] = equal.x[1];
                [initial, equal]
            })
            .map(|initial| {
                let mut expected = initial.clone();
                (sequence.effect)(&mut expected);
                (initial, expected)
            })
            .collect();
        check(sequence.program, &runs, false, sequence.name);
    }
}

#[test]
fn one_lane_broadcasts_of_every_element_size_clear_the_rest() {
    // No instruction lifts to the 8-bit form, so build the function by hand.
    let arm = |register| VReg::Arch(ArchReg::Arm(register));
    for (elem, bits) in [
        (VecElementType::I8, 8),
        (VecElementType::I16, 16),
        (VecElementType::I32, 32),
        (VecElementType::I64, 64),
    ] {
        for source in [Some(1), None] {
            let mut builder = FunctionBuilder::new(FunctionId(0), CODE_ADDR);
            let broadcast = OpKind::VBroadcast {
                dst: arm(ArmReg::V(3)),
                scalar: source.map_or(VReg::Imm(0), |index| arm(ArmReg::X(index))),
                elem,
                lanes: 1,
            };
            builder.push_op(CODE_ADDR, broadcast);
            builder.set_terminator(Terminator::Return { values: vec![] });
            let function = builder.finish();

            let runs: Vec<_> = initial_states(3)
                .into_iter()
                .map(|initial| {
                    let mut expected = initial.clone();
                    let scalar = source.map_or(0, |index| initial.x[usize::from(index)]);
                    expected.v[3] = [low_bits(scalar, bits), 0];
                    (initial, expected)
                })
                .collect();
            let case = format!("one lane of {bits} bits from {source:?}");
            for (initial, expected) in &runs {
                assert_eq!(
                    execute_smir(&function, initial),
                    *expected,
                    "{case}: SMIR from {initial:x?}"
                );
            }
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "aarch64", target_arch = "x86_64")
            ))]
            check_native(&function, &runs, &case);
        }
    }
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod software_cpu {
    use super::super::expected_states::half_precision_config;
    use super::super::{
        AArch64Config, AArch64Cpu, ArmCpu, CpuExit, FlatMemory, MEMORY_SIZE, cpu_state, load_cpu,
    };
    use super::*;

    const ITERATIONS: u64 = 5;
    const NATIVE_BUDGET: u64 = 4096;
    /// `udf #0` behind a program. Native code ends in front of it. It would execute
    /// `brk #0`, which only enters the exception handler.
    const END: u32 = 0;

    /// Every FMOV and FCSEL size and the literal loads, in one loop.
    const LOOP: &[u32] = &[
        0x9e67_0021, // loop: fmov d1, x1
        0x9e66_0023, // fmov x3, d1
        0x9eaf_0062, // fmov v2.d[1], x3
        0x9eae_0044, // fmov x4, v2.d[1]
        0x1e27_0085, // fmov s5, w4
        0x1e26_00a6, // fmov w6, s5
        0x1ee7_00c7, // fmov h7, w6
        0x1ee6_00e8, // fmov w8, h7
        0x9ee7_0109, // fmov h9, x8
        0x9ee6_012a, // fmov x10, h9
        0x1e60_404b, // fmov d11, d2
        0x1e20_404c, // fmov s12, s2
        0x1ee0_404d, // fmov h13, h2
        0xeb14_003f, // cmp x1, x20
        0x1e6b_8dce, // fcsel d14, d14, d11, hi
        0x1e2f_ed6f, // fcsel s15, s11, s15, al
        0x1eed_1e10, // fcsel h16, h16, h13, ne
        0x5c00_00f1, // ldr d17, one
        0x9c00_0112, // ldr q18, two
        0x5800_00ab, // ldr x11, one
        0x8b0b_0021, // add x1, x1, x11
        0xd100_0694, // sub x20, x20, #1
        0xb5ff_fd54, // cbnz x20, loop
        END,
        0x89ab_cdef, // one:
        0x8123_4567,
        0x7654_3210, // two:
        0xfedc_ba98,
        0x5566_7788,
        0x1122_3344,
    ];
    const LOOP_INSTRUCTIONS: u64 = 23;

    fn cpu(config: AArch64Config, program: &[u32], state: &ProgramState, jit: bool) -> AArch64Cpu {
        let memory = FlatMemory::new(0, MEMORY_SIZE);
        let mut cpu = load_cpu(memory, config, program, state);
        cpu.set_jit_enabled(jit);
        cpu.set_jit_mem(jit);
        cpu
    }

    fn assert_same_state(actual: &AArch64Cpu, expected: &AArch64Cpu, case: &str) {
        assert_eq!(actual.get_pc(), expected.get_pc(), "{case}: PC");
        assert_eq!(cpu_state(actual), cpu_state(expected), "{case}");
    }

    fn step(cpu: &mut AArch64Cpu) {
        let exit = cpu.step().unwrap();
        assert!(matches!(exit, CpuExit::Continue), "{exit:?}");
    }

    #[test]
    fn a_loop_of_moves_and_literal_loads_stays_in_native_code() {
        for pattern in [0, u64::MAX, 0x8123_abcd_4567_fedc] {
            let mut state = initial_state(pattern);
            state.x[20] = ITERATIONS;
            let mut native = cpu(half_precision_config(), LOOP, &state, true);
            let mut direct = cpu(half_precision_config(), LOOP, &state, false);
            let retired = native.jit_try_multi_block(NATIVE_BUDGET);
            assert_eq!(retired, LOOP_INSTRUCTIONS * ITERATIONS, "{pattern:#x}");
            for _ in 0..retired {
                step(&mut direct);
            }
            assert_eq!(direct.get_pc(), CODE_ADDR + 4 * LOOP_INSTRUCTIONS);
            assert_same_state(&native, &direct, &format!("pattern {pattern:#x}"));
        }
    }

    #[test]
    fn unlifted_neighbours_stay_in_the_region() {
        // LDR S0 (literal) is not lifted. The region has another way to run it
        // and ends behind it.
        let program = [
            0x9e67_0021, // fmov d1, x1
            0x9100_0529, // add x9, x9, #1
            0x1c00_0040, // ldr s0, literal
            END,
            0xc0de_cafe,
        ];
        let state = initial_state(0x8123_abcd_4567_fedc);
        let mut native = cpu(half_precision_config(), &program, &state, true);
        let mut direct = cpu(half_precision_config(), &program, &state, false);
        assert_eq!(native.jit_try_multi_block(NATIVE_BUDGET), 3);
        assert_eq!(native.get_pc(), CODE_ADDR + 12);
        for _ in 0..3 {
            step(&mut direct);
        }
        assert_same_state(&native, &direct, "ldr s0, literal");
        assert_eq!(native.get_simd(0), 0xc0de_cafe);
    }

    #[test]
    fn a_constant_in_an_addition_does_not_cost_the_region() {
        // The optimizer moves the constant, which has no immediate encoding,
        // from X1 into the ADD.
        let program = [
            0x9e66_0001, // fmov x1, d0
            0xd282_f201, // movz x1, #0x1790
            0x8b01_0175, // add x21, x11, x1
            0x9e67_0022, // fmov d2, x1
            END,
        ];
        let state = initial_state(0x8123_abcd_4567_fedc);
        let mut native = cpu(half_precision_config(), &program, &state, true);
        assert_eq!(native.jit_try_multi_block(NATIVE_BUDGET), 4);
        assert_eq!(native.get_pc(), CODE_ADDR + 16);

        let mut expected = state;
        expected.x[1] = 0x1790;
        expected.x[21] = expected.x[11].wrapping_add(0x1790);
        expected.v[2] = [0x1790, 0];
        assert_eq!(cpu_state(&native), expected);
    }

    #[test]
    fn half_precision_moves_need_the_guest_feature() {
        type Effect = fn(&mut ProgramState);
        let to_general: Effect = |state| state.x[0] = low_bits(state.v[1][0], 16);
        let from_general: Effect = |state| state.v[0] = [low_bits(state.x[1], 16), 0];
        // The initial Z is clear, so the FCSEL also reads H1.
        let from_vector: Effect = |state| state.v[0] = [low_bits(state.v[1][0], 16), 0];
        for (word, effect) in [
            (0x1ee6_0020, to_general),   // fmov w0, h1
            (0x1ee7_0020, from_general), // fmov h0, w1
            (0x9ee6_0020, to_general),   // fmov x0, h1
            (0x9ee7_0020, from_general), // fmov h0, x1
            (0x1ee0_4020, from_vector),  // fmov h0, h1
            (0x1ee2_1c20, from_vector),  // fcsel h0, h1, h2, ne
        ] {
            let program = [0x9100_0529, word, END]; // add x9, x9, #1; word
            let state = initial_state(0x8123_abcd_4567_fedc);
            let mut expected = state.clone();
            expected.x[9] = expected.x[9].wrapping_add(1);

            let mut without = cpu(AArch64Config::v8_1(), &program, &state, true);
            assert_eq!(without.jit_try_multi_block(NATIVE_BUDGET), 1, "{word:#x}");
            assert_eq!(without.get_pc(), CODE_ADDR + 4, "{word:#x}");
            assert_eq!(cpu_state(&without), expected, "{word:#x}: native prefix");
            let result = without.step();
            assert!(
                !matches!(result, Ok(CpuExit::Continue)),
                "{word:#x}: {result:?}"
            );
            assert_eq!(cpu_state(&without).v, expected.v, "{word:#x}: undefined");

            let mut with = cpu(half_precision_config(), &program, &state, true);
            assert_eq!(with.jit_try_multi_block(NATIVE_BUDGET), 2, "{word:#x}");
            assert_eq!(with.get_pc(), CODE_ADDR + 8, "{word:#x}");
            effect(&mut expected);
            assert_eq!(cpu_state(&with), expected, "{word:#x}: native result");
        }
    }
}
